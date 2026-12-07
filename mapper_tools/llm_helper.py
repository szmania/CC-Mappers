import os
import json
import threading
from mapper_tools.shared_utils import FileLock
import hashlib
import datetime
import hashlib
import time
import asyncio
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import random # Added for random.sample in prompt builders
from typing import Optional
from collections import defaultdict

# litellm/g4f are imported lazily via _ensure_llm_libs(): importing litellm
# costs ~130 MB of RSS and g4f pulls browser automation deps. faction_fixer
# imports llm_helper at module level even in --no-llm-mode, where neither
# library is ever used.
LITELLM_AVAILABLE = None  # tri-state: None = not yet probed
G4F_AVAILABLE = None  # tri-state: None = not yet probed


def _ensure_llm_libs():
    """Imports litellm (and g4f when present) on first use. Returns True when
    litellm is importable. The probe runs at most once per process."""
    global LITELLM_AVAILABLE, G4F_AVAILABLE, litellm, g4f
    if LITELLM_AVAILABLE is not None:
        return LITELLM_AVAILABLE
    try:
        import litellm  # noqa: F401
        LITELLM_AVAILABLE = True
    except ImportError:
        LITELLM_AVAILABLE = False
    try:
        import g4f  # noqa: F401
        G4F_AVAILABLE = True
    except ImportError:
        G4F_AVAILABLE = False
    return LITELLM_AVAILABLE

from mapper_tools import shared_utils, llm_cache_schema, llm_response_models
# langgraph_agent pulls in langchain/langgraph (~85 MB RSS at import). It is only
# needed when use_langgraph_agent is enabled, so import it lazily on first use.
langgraph_agent = None


def _get_langgraph_agent():
    global langgraph_agent
    if langgraph_agent is None:
        from mapper_tools import langgraph_agent as _la
        langgraph_agent = _la
    return langgraph_agent
# Laya adapter is imported lazily inside the gate (plan jev §15.9 R1: importing this
# module must stay safe when the laya package is absent). A module-level name is
# bound on first use so the 26 call-site gates can reference it directly.
try:
    from mapper_tools import laya_decision_adapter
except Exception:  # pragma: no cover - laya modules absent is a supported state (§15.9 R1)
    laya_decision_adapter = None




def _bind_laya_adapter():
    """Binds the module-level laya_decision_adapter name once, when use_laya is on."""
    global laya_decision_adapter
    if laya_decision_adapter is None:
        from mapper_tools import laya_decision_adapter as _mod
        laya_decision_adapter = _mod
    return laya_decision_adapter
from mapper_tools import ck3_to_attila_mappings as mappings
from mapper_tools.shared_utils import timed_function
from concurrent.futures import ThreadPoolExecutor, as_completed


PROVIDERS_IGNORED = [
    "CopilotApp",
    "DeepInfra",
    "GLM",
    "OpenaiChat",
    "OperaAria",
    "Qwen",
    "TeachAnything",
    "Together"
]

# Bump this whenever prompt content changes to invalidate all cached results.
# Bump to 4: class-validation now uses two-tier category gating, partial
# corrections survive, siege types route to thematic, and the review prompt
# renders expected classes. Stale review verdicts (old failures) must re-query.
# Bump to 5: Permitted-faction annotations on candidate unit rows (table-derived
# and LLM-inferred) plus 100-char description truncation in pool detail lines.
# Bump to 6: Few-shot blocks now render in the single unit-replacement prompt
# Bump to 7: Removed hardcoded `thematic_keywords` tuple from `_build_roster_review_prompt`;
# thematic identification now driven by `CK3_MAA_TYPES_THEMATIC` / `classification_map`.
# Thematic global-pool picks flagged with `fallback_tracking.mark_fallback(element,
# 'thematic_global_pool')` for fallback review audit. Added faction subculture/heritage/
# prefix context to thematic MAA prompts (Phase 2-7).
# and the multi-faction assignment prompt (continual-learning Phase 4).
# Bump to 8: B4 prompt optimization — compact JSON schema dumps
# (separators=(',', ':') instead of indent=2), PROMPT_CACHE_BREAK markers
# placed between static and variable sections in the faction-assignment,
# multi-faction-assignment, and roster-review prompt builders, and
# _maybe_apply_prompt_caching wired into the litellm call path.
PROMPT_VERSION = "8"
# Marker splitting a prompt's static, cacheable preamble from its variable data.
# Used to place Anthropic ephemeral cache breakpoints (R15); stripped for other providers.
PROMPT_CACHE_BREAK = "\n<!-- CACHE_BREAK -->\n"
LLM_BATCH_REQUEST_INTERVAL = 1.75
# Number of cache mutations between periodic saves (throttles disk I/O).
CACHE_SAVE_INTERVAL = 20
# Maximum seconds between periodic cache saves.
CACHE_SAVE_MAX_SECONDS = 30.0
# Full atomic cache rewrites (compaction) run every Nth flush so the append-only
# file does not grow without bound from superseded entries.
CACHE_COMPACT_EVERY_SAVES = 10
# B5 debounce thresholds: flush on a large dirty backlog or a longer window.
# Explicit await save_cache() at pass boundaries guarantees the final state.
CACHE_DEBOUNCE_MAX_PENDING = 100
# M6-fix (plan jev §20.3): cap on tracked dirty keys between debounced flushes.
# Past this cap schedule_cache_save() forces an immediate flush instead of
# letting the tracking sets grow unbounded.
MAX_TRACKED_KEYS = 5000
# R1-fix (plan jev §20.6): cap on the in-memory LLM cache dict itself. M6 bounded
# the dirty/deleted tracking sets but NOT the cache dict, which holds every
# historical decision loaded from llm_cache_<tag>.jsonl plus all new entries.
# Past this cap the oldest entries (by their 'timestamp' ISO field) are evicted
# down to 90% of the cap. Eviction is memory-only: no __deleted__ tombstone is
# written, so the on-disk JSONL stays complete and a later cache miss simply
# re-queries the LLM and re-caches.
MAX_CACHE_ENTRIES = 100_000
CACHE_DEBOUNCE_INTERVAL = 60.0
# Full atomic cache rewrites (compaction) run every Nth flush so the append-only
# file does not grow without bound from superseded entries.


class _TrackedCache(dict):
    """A dict that records writes and deletions into shared dirty/deleted key sets.

    ``save_cache`` uses this to append only the entries that changed since the
    last flush. Tracking at the container level keeps the ~30 individual
    ``self.cache[key] = value`` call sites untouched.
    """

    def __init__(self, dirty_keys, deleted_keys, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._dirty_keys = dirty_keys
        self._deleted_keys = deleted_keys

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self._dirty_keys.add(key)
        self._deleted_keys.discard(key)

    def __delitem__(self, key):
        super().__delitem__(key)
        self._dirty_keys.discard(key)
        self._deleted_keys.add(key)

    def update(self, *args, **kwargs):
        incoming = dict(*args, **kwargs)
        super().update(incoming)
        for key in incoming:
            self._dirty_keys.add(key)
            self._deleted_keys.discard(key)

    def clear(self):
        for key in list(self.keys()):
            self.__delitem__(key)


def _get_response_text(message):
    """Returns the message's answer text, preferring `.content` and falling back
    to `.reasoning_content`.

    Some reasoning models (e.g. DeepSeek-R1 style models via litellm) leave
    `.content` empty and put the final answer inside `.reasoning_content`,
    often wrapped in prose around a fenced ```json block.
    """
    text = getattr(message, 'content', None)
    if not text:
        text = getattr(message, 'reasoning_content', None)
        if text:
            print("  -> NOTE: Model response had empty .content; using .reasoning_content instead.")
    return text


def _extract_json_block(text):
    """Strips prose surrounding a fenced ```json block so downstream JSON parsing
    sees only the JSON itself. Returns the text unchanged when no fence is found."""
    if not isinstance(text, str):
        return text
    match = re.search(r'```(?:json)?\s*\n(.*?)```', text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    # Truncated response: the fence was opened but never closed — take the tail.
    match = re.search(r'```(?:json)?\s*\n(.*)$', text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


class LLMHelper:
    """
    A helper class to manage interactions with a Large Language Model (LLM),
    including prompt generation, caching, and API calls.
    """
    def __init__(self, cache_dir, llm_config=None, cache_tag=None,
                 force_refresh=False, units_to_recache=None, excluded_units_set=None,
                 network_calls_enabled=True, unit_to_screen_name_map=None, use_g4f=False,
                 clear_null_cache=False, faction_culture_map=None,
                 all_units=None, unit_to_class_map=None, unit_to_land_unit_map=None,
                 force_refresh_thematic=False, unit_to_tier_map=None, unit_to_description_map=None,
                 llm_threads=1, cache_ttl_days=0, refresh_fraction=0.2, total_war_game="attila",
                 skills_paths=None, excluded_skills=None, mcp_servers_config=None, use_laya: bool = True):
        """
        Initializes the LLMHelper.

        Args:
            cache_dir (str): The directory to store cache files.
            llm_config (dict, optional): A dictionary containing 'llm_configs' and 'global_settings'.
            cache_tag (str, optional): A unique tag for the cache file. Defaults to None.
            force_refresh (bool, optional): If True, ignore existing cache. Defaults to False.
            units_to_recache (set, optional): A set of unit keys to force recache for. Defaults to None.
            excluded_units_set (set, optional): A set of globally excluded unit keys. Defaults to None.
            network_calls_enabled (bool, optional): If False, runs in cache-only mode. Defaults to True.
            unit_to_screen_name_map (dict, optional): Map of unit keys to screen names. Defaults to None.
            use_g4f (bool, optional): If True, use g4f instead of litellm. Defaults to False.
            clear_null_cache (bool, optional): If True, clear null entries from cache on load. Defaults to False.
        """
        llm_config = llm_config or {}
        self.llm_configs = llm_config.get('llm_configs', [])
        self.review_llm_configs = llm_config.get('review_llm_configs')
        self.review_llm_configs_2 = llm_config.get('review_llm_configs_2')
        self.review_llm_configs_3 = llm_config.get('review_llm_configs_3')
        self.review_llm_configs_4 = llm_config.get('review_llm_configs_4')
        self.judge_llm_configs = llm_config.get('judge_llm_configs') or self.review_llm_configs
        global_llm_settings = llm_config.get('global_settings', {})
        self.loop_on_failure = global_llm_settings.get('loop_on_failure', False)
        # Bound the failure loop so a down/rate-limited provider cannot hang a run
        # for hours; after this many full-sequence retries the call gives up and
        # procedural fallbacks take over.
        self.max_failure_loops = global_llm_settings.get('max_failure_loops', 3)
        # B12: bound total attempts and wall time per LLM request so provider
        # incidents cannot compound retries/cooldowns into 10+ minute stalls.
        self.max_total_attempts = global_llm_settings.get('max_total_attempts', 12)
        self.max_request_seconds = global_llm_settings.get('max_request_seconds', 300)
        self.max_consensus_review_rounds = global_llm_settings.get('max_consensus_review_rounds')
        # Review selection mode (D1): explicit override wins; auto = tournament only
        # when reviewer tiers 2, 3, and 4 are all configured. A lone r4 without r2/r3
        # cannot form a bracket, so it falls back to consensus with a warning.
        explicit_mode = global_llm_settings.get('review_selection_mode')
        if explicit_mode in ('consensus', 'tournament'):
            self.review_selection_mode = explicit_mode
        elif self.review_llm_configs_2 and self.review_llm_configs_3 and self.review_llm_configs_4:
            self.review_selection_mode = 'tournament'
        else:
            self.review_selection_mode = 'consensus'
        if self.review_llm_configs_4 and not (self.review_llm_configs_2 and self.review_llm_configs_3):
            print("Warning: 'review_llm_configs_4' is configured without 'review_llm_configs_2'/'review_llm_configs_3'. "
                  "Tournament mode requires all four reviewer tiers; falling back to consensus.")
        self.max_tool_calls = global_llm_settings.get('max_tool_calls')
        # Consensus strategy for multi-reviewer review passes. 'unanimous' (default)
        # requires all reviewers to agree; 'majority' (three-way only) accepts 2-of-3.
        self.consensus_strategy = global_llm_settings.get('consensus_strategy') or 'unanimous'
        self.stagger_interval = global_llm_settings.get('stagger_interval', LLM_BATCH_REQUEST_INTERVAL)
        self.g4f_fallback_config = global_llm_settings.get('g4f_fallback_config', {})
        self.use_g4f_as_last_resort = global_llm_settings.get('use_g4f_as_last_resort', False)
        self.llm_cooldowns = {}
        self.tier_consecutive_failures = defaultdict(int)
        self.randomize_tiers = global_llm_settings.get('randomize_tiers', False)
        self.cache_dir = cache_dir
        self.cache_tag = cache_tag
        self.force_refresh = force_refresh
        self.units_to_recache = units_to_recache or set()
        self.excluded_units_set = excluded_units_set or set()
        self.network_calls_enabled = network_calls_enabled
        self.unit_to_screen_name_map = unit_to_screen_name_map or {}
        self.use_g4f = use_g4f
        self.faction_culture_map = faction_culture_map or {}
        self.mcp_descriptions = {
            name: cfg.get('description')
            for name, cfg in (llm_config.get('mcp_servers') or {}).items()
            if isinstance(cfg, dict) and cfg.get('description')
        }
        # Agentic path config: skills directories and the MCP server configs
        # used by the LangGraph agent (persistent sessions, normalised names).
        self.skills_paths = skills_paths or llm_config.get('skills_paths') or []
        self.excluded_skills = excluded_skills or llm_config.get('excluded_skills') or []
        # P1 routing + playbook (plan 8.3): router is inert unless
        # global_settings.skill_routing.enabled is set; playbook load is cheap I/O.
        self.skill_router = None
        self.playbook = None
        _routing_cfg = global_llm_settings.get('skill_routing') or {}
        if _routing_cfg.get('enabled'):
            from mapper_tools.skill_router import SkillRouter
            # P1.5 instrumentation: when the router narrows the skill set, bump
            # the playbook bullets' retrieval_hits/last_hit_run so P4 TTL pruning
            # can retire never-retrieved bullets. Best-effort; never blocks routing.
            def _on_routed(skill_names, _ctx, _self=self, _tag=cache_tag, _dir=cache_dir):
                try:
                    from mapper_tools import skill_evolution
                    pb = _self.playbook or skill_evolution.load_playbook(_tag, cache_dir=_dir)
                    if pb:
                        skill_evolution.record_skill_retrieval_hits(
                            pb, skill_names, getattr(_self, '_last_run_id', '') or '')
                        _self.playbook = pb
                except Exception:
                    pass
            self.skill_router = SkillRouter(vector_client=None, config=_routing_cfg,
                                            llm_cache_tag=cache_tag, on_routed=_on_routed)
        try:
            from mapper_tools import skill_evolution
            self.playbook = skill_evolution.load_playbook(cache_tag, cache_dir=cache_dir)
        except Exception:
            self.playbook = None
        self._routed_skills_cache: dict = {}
        # Set by the pipeline at run start so P1.5 retrieval instrumentation can
        # stamp last_hit_run with the real run id (empty string when unset).
        self._last_run_id: str = ""
        self.mcp_servers_config = mcp_servers_config or llm_config.get('mcp_servers') or {}
        self.use_langgraph_agent = global_llm_settings.get('use_langgraph_agent')
        # --- Laya decision engine gate (plan jev §15.4/§15.6) ---
        # CLI --no-laya (use_laya kwarg) overrides global_settings.laya.enabled.
        self.use_laya = use_laya and bool((global_llm_settings.get('laya') or {}).get('enabled', True))
        if self.use_laya:
            try:
                _bind_laya_adapter()
                from mapper_tools.laya_config import from_llm_config
                laya_decision_adapter.configure(
                    from_llm_config(llm_config, use_laya=use_laya),
                    cache_dir=cache_dir, cache_tag=cache_tag)
            except Exception as e:
                print(f"  -> WARNING: laya unavailable ({e}); running LLM-only this run.")
                self.use_laya = False
        # --- END Laya gate ---
        self.agentic_model = global_llm_settings.get('agentic_model')
        self.all_units = all_units or set()
        self.unit_to_class_map = unit_to_class_map or {}
        self.unit_to_description_map = unit_to_description_map or {}
        # Canonical (unit-column) key -> land_units_tables key for metadata resolution.
        self.unit_to_land_unit_map = unit_to_land_unit_map or {}
        # Unit -> permitted faction screen names. Table-derived map is set by
        # faction_fixer after data loading; inferred map is filled by the
        # permission-inference pass. Table wins over inferred; never merged.
        self.unit_permitted_factions_map = {}
        self.unit_permitted_factions_inferred_map = {}

        self.unit_to_tier_map = unit_to_tier_map or {}
        # Defensive clamp (efficiency plan Step 1): bound the semaphore regardless
        # of caller so an over-provisioned llm_threads value cannot trigger
        # provider rate limits and cooldown/retry storms.
        self.llm_threads = shared_utils.clamp_llm_threads(llm_threads)
        self.total_war_game = total_war_game
        self._semaphore = asyncio.Semaphore(max(1, self.llm_threads))
        # Tracks the last model attempted by _call_llm_with_retry so that
        # per-request retry warnings in the get_* methods can name the model.
        self.last_model_used = None

        _ensure_llm_libs()
        if self.use_g4f and not G4F_AVAILABLE:
            raise ImportError("The 'g4f' library is required. Please install it using 'pip install g4f'.")
        if not self.use_g4f:
            if not LITELLM_AVAILABLE:
                raise ImportError("The 'litellm' library is required. Please install it using 'pip install litellm'.")
            if not G4F_AVAILABLE:
                print("Warning: 'g4f' library not found. Fallback functionality will be disabled.")

        os.makedirs(self.cache_dir, exist_ok=True)
        self.cache_path = self._get_cache_path()
        self.cache_lock = threading.Lock()
        self._cache_io_lock = asyncio.Lock()
        # Cache mutations are tracked so save_cache can append only what changed.
        self.dirty_keys = set() # Keys modified since last save (append-only)
        self.deleted_keys = set() # Keys removed since last save (tombstones)
        self._cache_save_count = 0
        self.cache = _TrackedCache(self.dirty_keys, self.deleted_keys) # Loaded asynchronously by the factory
        self.cache_ttl_days = cache_ttl_days
        self.refresh_fraction = refresh_fraction
        self.cache_hits = 0
        self.cache_misses = 0
        self.cache_refreshes = 0
        # Throughput counters (efficiency plan Step 1).
        self.llm_call_count = 0
        self.llm_call_seconds = 0.0
        self.llm_cooldown_events = 0
        # Throttled cache-save state: mutations are counted and flushed every
        # CACHE_SAVE_INTERVAL writes or CACHE_SAVE_MAX_SECONDS, whichever first.
        self._pending_cache_saves = 0
        self._last_cache_save = time.time()
        self._save_in_progress = False

    def _evict_cache_if_needed(self):
        """R1-fix: bounds the in-memory cache dict to MAX_CACHE_ENTRIES.

        Evicts the oldest entries by their 'timestamp' ISO field down to 90% of
        the cap (batch eviction to avoid thrashing). Keys currently in
        dirty_keys are SKIPPED (they have an unflushed write pending and will
        be evicted on a later pass after their flush). No __deleted__ tombstone
        is written: eviction is memory-only, the on-disk JSONL stays complete,
        and a later cache miss simply re-queries the LLM and re-caches.
        Non-fatal by contract: any exception is swallowed with a WARNING.
        """
        try:
            if len(self.cache) <= MAX_CACHE_ENTRIES:
                return
            target = int(MAX_CACHE_ENTRIES * 0.9)
            # Sort oldest-first by the entry's 'timestamp' ISO string; entries
            # without a timestamp sort first (treated as oldest).
            def _ts(item):
                key, entry = item
                if isinstance(entry, dict):
                    return entry.get('timestamp') or ''
                return ''
            oldest_first = sorted(self.cache.items(), key=_ts)
            evicted = 0
            for key, _entry in oldest_first:
                if len(self.cache) <= target:
                    break
                if key in self.dirty_keys:
                    continue  # unflushed write pending; evict on a later pass
                # Bypass _TrackedCache.__delitem__ so no tombstone is recorded.
                dict.__delitem__(self.cache, key)
                evicted += 1
            if evicted:
                print(f"  -> LLM cache: evicted {evicted} oldest entries (cap {MAX_CACHE_ENTRIES})")
        except Exception as e:
            print(f"  -> WARNING: LLM cache eviction failed (non-fatal): {e}")

    def schedule_cache_save(self):
        """Schedules a throttled cache save.

        Replaces per-request fire-and-forget full-file rewrites (which were O(N^2)
        disk work) with a periodic flush. Callers that need durability should
        await save_cache() directly (e.g. at the end of a pass).
        """
        self._pending_cache_saves += 1
        # M6-fix: bound the tracking sets — force a flush when they grow past the
        # cap rather than letting dirty_keys/deleted_keys grow unbounded.
        if len(self.dirty_keys) > MAX_TRACKED_KEYS:
            print(f"  -> LLM cache: {len(self.dirty_keys)} tracked keys exceed cap "
                  f"({MAX_TRACKED_KEYS}); forcing immediate flush.")
            self._pending_cache_saves = CACHE_DEBOUNCE_MAX_PENDING
        if (self._pending_cache_saves >= CACHE_DEBOUNCE_MAX_PENDING
                or (time.time() - self._last_cache_save) >= CACHE_DEBOUNCE_INTERVAL):
            self._pending_cache_saves = 0
            self._last_cache_save = time.time()
            if self._save_in_progress:
                return  # A flush is already running; it will pick up this batch.
            self._save_in_progress = True
            asyncio.create_task(self._save_cache_guarded())
        # R1-fix: bound the cache dict on the throttled write path too.
        self._evict_cache_if_needed()

    async def _save_cache_guarded(self):
        """Runs save_cache under the debounce flag, then re-arms it (B5)."""
        try:
            await self.save_cache()
        except Exception as e:
            print(f"  -> WARNING: debounced cache save failed: {e}")
        finally:
            self._save_in_progress = False


    async def _get_single_preset_assignment(self, request, time_period_context, mod_context, prompt_builder_func, response_model, tools=None, tool_executor=None):
        """
        Processes a single preset assignment request.
        This includes prompt building, LLM call with retries, response parsing, and validation.
        Returns a tuple (request_id, chosen_preset).
        chosen_preset is the validated preset key string or None if it fails.
        """
        MAX_RETRIES = 2
        chosen_preset = None
        request_id = request['id']

        for attempt in range(MAX_RETRIES):
            prompt = prompt_builder_func(request, time_period_context, mod_context, response_model, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            temp_chosen_preset = None
            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if isinstance(response_data, dict):
                    temp_chosen_preset = response_data.get("chosen_preset")
                    # NEW LOGIC: If we successfully parsed JSON and it contains the key (even if None), break
                    if "chosen_preset" in response_data:
                        # Valid JSON with explicit key - accept the value (even if None)
                        chosen_preset = temp_chosen_preset
                        break
                elif response_data is not None:
                    failure_reason = f"LLM returned unexpected data type: {type(response_data)}"
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response"
            else:
                failure_reason = "LLM call returned no content"

            # Validation (only if we have a non-null value)
            if temp_chosen_preset is not None:
                available_presets = request.get('preset_pool', [])
                if available_presets and temp_chosen_preset in available_presets:
                    chosen_preset = temp_chosen_preset
                    break  # Success, exit retry loop
                else:
                    failure_reason = f"LLM suggested invalid preset '{temp_chosen_preset}' (not in available list)"
            elif not failure_reason and response_content: # If temp_chosen_preset is None but we had valid JSON
                failure_reason = "LLM explicitly returned null for preset assignment"

            # Log failure and decide whether to retry
            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                # print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...") # Optional verbose log
                current_delay = 0.5 * (2 ** attempt) + random.uniform(0, 0.5)
                await asyncio.sleep(current_delay)  # Exponential backoff with jitter
            # else:
                # print(f"  -> ERROR: Failed to get a valid preset for request {request_id} after {MAX_RETRIES} attempts. Reason: {failure_reason}") # Optional verbose log

        # If chosen_preset is still None here, it means all retries failed.
        # The calling function will handle the None case and update cache accordingly.
        return request_id, chosen_preset

    def clear_thematic_cache(self):
        """
        Removes all cache entries related to thematic MAA classification and global thematic assignments.
        """
        if not self.cache:
            return

        cache_modified = False
        with self.cache_lock:
            keys_to_remove = [
                req_id for req_id in self.cache.keys()
                if req_id.startswith("maa_classification|") or req_id.startswith("global_thematic_assignment|")
            ]
            for req_id in keys_to_remove:
                del self.cache[req_id]
                cache_modified = True

        if cache_modified:
            print(f"LLM Cache: Cleared {len(keys_to_remove)} thematic classification and assignment entries.")
            self.schedule_cache_save()


    async def clear_unit_from_cache(self, unit_key):
        """
        Removes all cache entries that reference a specific unit key.
        This is used to clear excluded units from the cache.
        """
        if not self.cache:
            return

        cache_modified = False
        with self.cache_lock:
            # Get list of keys to remove to avoid modifying dict during iteration
            keys_to_remove = []
            for req_id, cached_entry in self.cache.items():
                if isinstance(cached_entry, dict):
                    # Check if this cache entry references the unit_key
                    chosen_unit = cached_entry.get("chosen_unit")
                    if chosen_unit == unit_key:
                        keys_to_remove.append(req_id)

            # Remove the identified keys
            for req_id in keys_to_remove:
                del self.cache[req_id]
                cache_modified = True

        if cache_modified:
            self.schedule_cache_save()

    def is_unit_in_cache(self, unit_key):
        """
        Checks if a unit key exists in any cache entry.
        Returns True if the unit is found in any cache entry, False otherwise.
        """
        if not self.cache:
            return False

        with self.cache_lock:
            for cached_entry in self.cache.values():
                if isinstance(cached_entry, dict):
                    chosen_unit = cached_entry.get("chosen_unit")
                    if chosen_unit == unit_key:
                        return True
        return False


    # --- Laya gate helpers (plan jev §15.4) ---
    # Shared by the 26 gated call sites: build the laya request, call the adapter,
    # and on should_apply() write a cache entry shaped exactly like the LLM path's
    # (plus "engine": "laya") and return it. Returns None to fall through to LLM.
    async def _laya_decide(self, decide_fn, request, validation_pool, result_field):
        """Single-decision laya gate. Returns result_data on apply, else None."""
        if not self.use_laya or not validation_pool:
            return None
        from mapper_tools import laya_decision_adapter as _laya
        decision = await decide_fn(request, self)
        if not _laya.should_apply(decision, set(validation_pool)):
            return None
        result_data = {
            result_field: decision.choice,
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "engine": "laya",
        }
        cache_key = request.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()
        # §16 Phase 1: record the resolution so the shadow/training log's
        # final_outcome flips from "pending" to "applied".
        try:
            _laya.record_resolution(request, "applied", decision.choice)
        except Exception:
            pass
        return result_data

    def _get_total_war_game_name(self):
        """Returns the display name for the Total War game."""
        if getattr(self, 'total_war_game', 'attila') == 'rome_2':
            return 'Rome 2: Total War'
        return 'Total War: Attila'
    def _get_cache_path(self):
        """Constructs the path to the cache file based on the cache_tag."""
        if not self.cache_tag:
            return None
        # Sanitize tag for filename
        safe_tag = "".join(c for c in self.cache_tag if c.isalnum() or c in ('_', '-')).rstrip()
        return os.path.join(self.cache_dir, f"llm_cache_{safe_tag}.json")

    def get_evolved_skill_sections(self) -> dict:
        """Returns {category: evolved guidance text} from the loaded playbook.

        Playbook bullets are grouped by category; only non-retired bullets are
        included. Returns an empty dict when no playbook is loaded (plan 8.3).
        """
        if not self.playbook:
            return {}
        sections: dict = {}
        for b in self.playbook.get("bullets", []):
            if b.get("retired"):
                continue
            cat = b.get("category") or "general"
            sections.setdefault(cat, []).append(b.get("text", ""))
        return {k: "\n".join(v) for k, v in sections.items() if v}

    async def get_routed_skills(self, task_context: str) -> Optional[list]:
        """P1: returns the routed skill subset for a task context, or None.

        Cached per task_context so the routed subset is built once per pass,
        not per request. Returns None when routing is disabled (caller falls
        back to discover-all via skills_paths).
        """
        if not self.skill_router:
            return None
        if task_context in self._routed_skills_cache:
            return self._routed_skills_cache[task_context]
        from mapper_tools import skill_tools
        all_skills = skill_tools.discover_skills(self.skills_paths, self.excluded_skills)
        routed = await self.skill_router.route(task_context, all_skills)
        self._routed_skills_cache[task_context] = routed
        return routed

    @classmethod
    async def create(cls, cache_dir, llm_config=None, cache_tag=None, force_refresh=False, units_to_recache=None, excluded_units_set=None, network_calls_enabled=True, unit_to_screen_name_map=None, use_g4f=False, clear_null_cache=False, faction_culture_map=None, all_units=None, unit_to_class_map=None, unit_to_land_unit_map=None, force_refresh_thematic=False, unit_to_tier_map=None, unit_to_description_map=None, llm_threads=1, cache_ttl_days=0, refresh_fraction=0.2, total_war_game="attila", skills_paths=None, excluded_skills=None, mcp_servers_config=None, use_laya: bool = True):
        """Asynchronous factory for LLMHelper."""
        self = cls(cache_dir, llm_config, cache_tag, force_refresh, units_to_recache, excluded_units_set, network_calls_enabled, unit_to_screen_name_map, use_g4f, clear_null_cache, faction_culture_map, all_units, unit_to_class_map, unit_to_land_unit_map, force_refresh_thematic, unit_to_tier_map, unit_to_description_map, llm_threads, cache_ttl_days, refresh_fraction, skills_paths, excluded_skills, mcp_servers_config, use_laya=use_laya)

        if self.units_to_recache or self.excluded_units_set:
            keys_to_remove = []
            recache_count = 0
            excluded_count = 0
            for key, value in self.cache.items():
                if isinstance(value, dict):
                    chosen_unit = value.get('chosen_unit')
                    if chosen_unit:
                        if self.units_to_recache and chosen_unit in self.units_to_recache:
                            keys_to_remove.append(key)
                            recache_count += 1
                        elif self.excluded_units_set and chosen_unit in self.excluded_units_set:
                            keys_to_remove.append(key)
                            excluded_count += 1

            if keys_to_remove:
                print(f"LLM Cache: Clearing {recache_count} entries for recache and {excluded_count} for excluded units.")
                for key in set(keys_to_remove):
                    if key in self.cache:
                        del self.cache[key]
                self.schedule_cache_save()

        # R5-fix (plan jev §20.7): bound the mature-cache LOAD path. The factory
        # assigns the fully parsed JSONL cache to self.cache before this point;
        # without this call the resident set stays at the full mature-cache size
        # until the first write triggers eviction. One call here caps it at
        # MAX_CACHE_ENTRIES from run start.
        self._evict_cache_if_needed()
        if force_refresh_thematic:
            await self.clear_thematic_cache()

        return self

    async def _load_cache_with_lock(self, clear_null_cache=False):
        """Loads the cache from a JSONL file, handling backups and validation."""
        if not self.cache_path:
            return {}

        def _parse_cache_file(path):
            """Parses a JSONL cache file and returns its content."""
            cache_data = {}
            total_lines = 0
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    for i, line in enumerate(f):
                        total_lines += 1
                        try:
                            data = json.loads(line)
                            # The new format uses content hashes as keys directly.
                            if isinstance(data, dict) and len(data) == 1:
                                key, value = next(iter(data.items()))
                                # Append-only tombstone written by save_cache when a
                                # key was deleted: drop the earlier line's entry so
                                # the deletion survives a reload. Without this the
                                # first __deleted__ line is skipped as an invalid
                                # key and the stale entry stays in the cache.
                                if key == "__deleted__":
                                    if isinstance(value, str):
                                        cache_data.pop(value, None)
                                    continue
                                if llm_cache_schema.validate_key_format(key):
                                    cache_data[key] = value
                        except (json.JSONDecodeError, KeyError, TypeError):
                            print(f"  -> Warning: Skipping corrupted or malformed line {i+1} in cache file.")
            except FileNotFoundError:
                return None, 0
            except Exception as e:
                print(f"  -> Warning: An unexpected error occurred while parsing cache file {path}: {e}")
                return {}, 0
            return cache_data, total_lines

        def _apply_clear_null_cache(cache_data):
            """Apply clear_null_cache logic to cache data."""
            if clear_null_cache and cache_data:
                original_size = len(cache_data)
                cache_data = {k: v for k, v in cache_data.items() if v}
                if len(cache_data) < original_size:
                    print(f"LLM Cache: Cleared {original_size - len(cache_data)} null/empty entries.")
            return cache_data

        async with self._cache_io_lock: # Use the new asyncio lock
            async with FileLock(self.cache_path):
                cache_data, total_lines = _parse_cache_file(self.cache_path)

                if cache_data is not None:
                    cache_data = _apply_clear_null_cache(cache_data)
                    # Compaction: if many dead lines, rewrite the file
                    if total_lines > 0 and len(cache_data) > 0 and total_lines > len(cache_data) * 1.3:
                        print(f"LLM Cache: Compacting {self.cache_path} ({total_lines} lines -> {len(cache_data)} entries).")
                        def _compact_sync():
                            try:
                                temp_path = self.cache_path + ".tmp"
                                with open(temp_path, 'w', encoding='utf-8') as f:
                                    for key, value in cache_data.items():
                                        f.write(json.dumps({key: value}) + '\n')
                                os.replace(temp_path, self.cache_path)
                            except (IOError, OSError) as e:
                                print(f"Error: Could not compact LLM cache '{self.cache_path}': {e}")
                        await asyncio.to_thread(_compact_sync)
                    return cache_data

                # Primary file not found, try backup
                print(f"Info: LLM cache file not found at '{self.cache_path}'. Trying backup...")
                backup_path = self.cache_path + '.bak'
                backup_data, _ = _parse_cache_file(backup_path)

                if backup_data is not None:
                    print("Successfully loaded cache from backup file.")
                    # Restore primary cache file from backup
                    try:
                        with open(self.cache_path, 'w', encoding='utf-8') as f:
                            for key, value in backup_data.items():
                                f.write(json.dumps({key: value}) + '\n')
                        print(f"Restored primary cache file from backup: {self.cache_path}")
                    except (IOError, OSError) as restore_error:
                        print(f"Warning: Could not restore primary cache file: {restore_error}")
                    return _apply_clear_null_cache(backup_data)

                print(f"Info: No valid cache or backup found. A new cache will be created.")
                return {}

    async def save_cache(self):
        """Flushes pending cache changes to the JSONL file (append-only).

        Only keys mutated since the last flush (tracked by ``dirty_keys``) are
        appended, plus ``__deleted__`` tombstones for removed keys. Nothing at
        all is written when no key changed, which removes the O(N) per-flush
        disk cost of the old full-file rewrite. A full atomic rewrite
        (compaction) still runs every ``CACHE_COMPACT_EVERY_SAVES`` flushes to
        reclaim space from superseded entries.
        """
        if not self.cache_path:
            return

        async with self._cache_io_lock: # Use the new asyncio lock
            async with FileLock(self.cache_path):
                # R1-fix: bound the cache dict before the flush snapshot so the
                # compaction path also sees a bounded resident set.
                self._evict_cache_if_needed()
                # Snapshot the pending work under the lock; the sets are only
                # cleared after a successful write so a failed flush retries.
                with self.cache_lock:
                    dirty_snapshot = list(self.dirty_keys)
                    deleted_snapshot = list(self.deleted_keys)
                    pending_entries = [(k, self.cache[k]) for k in dirty_snapshot if k in self.cache]
                    pending_deletes = [k for k in deleted_snapshot if k not in self.cache]

                if not pending_entries and not pending_deletes:
                    return  # Nothing changed -> no disk I/O at all.

                self._cache_save_count += 1
                compact = (self._cache_save_count % CACHE_COMPACT_EVERY_SAVES) == 0

                try:
                    if compact:
                        # Full atomic rewrite: reclaims space from stale append lines.
                        with self.cache_lock:
                            cache_copy = self.cache.copy()
                        temp_path = self.cache_path + ".tmp"
                        with open(temp_path, 'w', encoding='utf-8') as f:
                            for key, value in cache_copy.items():
                                try:
                                    f.write(json.dumps({key: value}) + '\n')
                                except TypeError as e:
                                    print(f"  -> Warning: Could not serialize cache entry for key '{key}': {e}")
                        # Atomically replace the old cache with the new one
                        os.replace(temp_path, self.cache_path)
                    else:
                        # Append-only fast path. A torn final line (interrupted
                        # previous write) would swallow the first new record, so
                        # terminate it before appending.
                        needs_newline = False
                        if os.path.exists(self.cache_path) and os.path.getsize(self.cache_path) > 0:
                            with open(self.cache_path, 'rb') as rf:
                                rf.seek(-1, os.SEEK_END)
                                needs_newline = rf.read(1) != b'\n'
                        with open(self.cache_path, 'a', encoding='utf-8') as f:
                            if needs_newline:
                                f.write('\n')
                            for key, value in pending_entries:
                                try:
                                    f.write(json.dumps({key: value}) + '\n')
                                except TypeError as e:
                                    print(f"  -> Warning: Could not serialize cache entry for key '{key}': {e}")
                            for key in pending_deletes:
                                f.write(json.dumps({"__deleted__": key}) + '\n')

                    # Write succeeded: clear only what this flush covered.
                    with self.cache_lock:
                        self.dirty_keys.difference_update(dirty_snapshot)
                        self.deleted_keys.difference_update(deleted_snapshot)
                except (IOError, OSError) as e:
                    print(f"Error: Could not save LLM cache to '{self.cache_path}': {e}")

    def get_request_hash_id(self, request: dict) -> str:
        """
        Creates a stable SHA256 hash of the request's content to use as a cache key.
        It only includes fields that are used to generate the LLM prompt, excluding
        volatile or object-based fields like XML elements.
        """
        # Define the specific keys that uniquely identify the content of a request.
        # This ensures that only changes to the prompt-generating data will change the hash.
        keys_to_hash = [
            'id', 'crossing_name', 'crossing_type',
            'faction', 'subculture', 'heritage', 'dominant_prefixes', 'prefix', 'graph_context', 'maa_type',
            'tag_name', 'rank', 'level', 'unit_role_description',
            'prioritized_candidates', 'validation_pool', 'available_levy_categories',
            'faction_name', 'available_group_keys', 'ambiguous_name', 'valid_names',
            'item_name', 'item_type', 'faction_pool', 'heritage', 'cultures', 'heritages',
            'faction_screen_name', 'faction_key', 'unit_screen_name', 'unit_key',
            'assignments', 'roster', 'local_unit_pool', 'tiered_pools',
            'land_unit_key', 'available_naval_units', 'categorized_naval_pool',
            'working_pool_details', 'semantic_matches', 'ck3_maa_definition',
            'ck3_internal_type', 'attila_classes', 'attila_roles', 'attila_max_categories',
            'slots', 'batch_type', 'candidate_pools', 'thematic_maa_types',
            'cultural_prefixes', 'dominant_prefixes', 'known_bad_units', 'maa_type_classes',
            'prefix_counts', 'has_pool',
            'factions', 'items', 'heritage_items', 'orphan_units',
            # Phase 3 pre-emptive exclusions (culture_fixer 2.7): the avoid list is
            # rendered into the prompt, so it must be part of the content hash.
            'avoid_factions',
            'rank_tag', 'override_unit', 'other_candidates',
            # Judge (tournament) request fields: the two candidate correction lists
            # and their reviewer labels, so a judge cache key changes whenever the
            # candidates it compares change.
            'judge_candidates', 'candidate_a', 'candidate_b',
            'candidate_a_label', 'candidate_b_label',
            # Faction JSON exclusion fields (attached only when non-empty, so
            # factions without bans keep byte-identical requests and cache keys).
            'json_excluded_units_core', 'json_excluded_units_maa',
            # Title influence research (plan: top-10% title coverage): the
            # shortlist items are rendered into the prompt, so the cache key
            # must reflect batch content. Coverage is deliberately EXCLUDED —
            # scores are coverage-independent; only selection uses coverage.
            'title_influence_items', 'influence_mode'
        ]

        # Create a new dictionary containing only the relevant keys from the request.
        request_content = {k: request[k] for k in keys_to_hash if k in request}

        # Canonicalize to produce a stable, order-independent representation.
        # R7-fix (plan jev §20.7): stream the canonical serialization into the
        # hash instead of materializing nested tuple copies of large request
        # structures (unit pools with 1000+ keys) on every call. Byte-identical
        # to the legacy canonicalize_for_hash() + str() + sha256() path, so
        # existing cache keys are unchanged.
        content_hash = shared_utils.canonical_hash_for_hash(request_content)

        # Include a per-pass config fingerprint so changing model / review rounds /
        # max tool calls invalidates only the affected pass.
        pass_name = self._infer_pass_name(request)
        config_fp = self._get_config_fingerprint(pass_name)

        return f"v2|{content_hash}|{config_fp}"

    def _infer_pass_name(self, request: dict) -> str:
        """Infers which LLM pass a request belongs to (e.g., 'review', 'general')."""
        req_id = request.get('id', '')
        if 'review' in req_id or 'roster_review' in req_id:
            return 'review'
        return 'general'

    def _get_config_fingerprint(self, pass_name: str = 'general') -> str:
        """Hashes the relevant LLM config for a given pass so config changes invalidate cache."""
        config_parts = []
        def _append_configs(label, cfg_list):
            for cfg in (cfg_list or []):
                config_parts.append((
                    label,
                    cfg.get('name'),
                    cfg.get('model'),
                    cfg.get('temperature'),
                    cfg.get('max_tool_calls'),
                ))

        if pass_name == 'review':
            # Fingerprint EVERY reviewer tier plus the judge tiers and the selection
            # mode, so changing any of them invalidates review cache entries. (The
            # previous r1-only fingerprint silently ignored r2/r3 changes.)
            config_parts.append(('max_consensus_review_rounds', self.max_consensus_review_rounds))
            config_parts.append(('review_selection_mode', self.review_selection_mode))
            _append_configs('r1', self.review_llm_configs)
            _append_configs('r2', self.review_llm_configs_2)
            _append_configs('r3', self.review_llm_configs_3)
            _append_configs('r4', self.review_llm_configs_4)
            _append_configs('judge', self.judge_llm_configs)
        else:
            config_parts.append(('max_tool_calls', self.max_tool_calls))
            _append_configs('general', self.llm_configs)

        config_parts.append(('prompt_version', PROMPT_VERSION))
        serialized = json.dumps(config_parts, sort_keys=True)
        return hashlib.sha256(serialized.encode('utf-8')).hexdigest()[:16]

    @staticmethod
    def dedup_in_flight(requests):
        """Removes duplicate in-flight requests so identical uncached requests launched
        in the same batch are sent to the LLM only once (R18).

        Two requests are duplicates when they share a content-hash cache_key (or, absent
        one, the same id). Returns (unique_requests, duplicates) where duplicates maps
        the kept request's id -> list of dropped duplicate request dicts; callers should
        fan the kept request's result out to each duplicate's id.
        """
        seen_keys = {}
        unique = []
        duplicates = defaultdict(list)
        for req in requests:
            key = req.get('cache_key') or req.get('id')
            if key in seen_keys:
                duplicates[seen_keys[key]].append(req)
                continue
            seen_keys[key] = req.get('id')
            unique.append(req)
        return unique, duplicates

    def filter_requests_against_cache(self, requests):
        """
        Filters a list of requests, separating them into cached and uncached lists.
        It uses the 'cache_key' if present, which should be a content hash of the request.
        """
        cached_results = {}
        uncached_requests = []

        now = time.time()
        ttl_seconds = self.cache_ttl_days * 86400 if self.cache_ttl_days else 0

        for req in requests:
            # Use the content-hashed key for cache lookups.
            cache_key = req.get('cache_key')
            if not cache_key:
                # If no cache_key, it cannot be cached. Treat as uncached.
                self.cache_misses += 1
                uncached_requests.append(req)
                continue

            if not self.force_refresh and cache_key in self.cache:
                entry = self.cache[cache_key]
                # Gradual refresh: if entry is stale, re-query a fraction of them
                if ttl_seconds > 0:
                    cached_at = entry.get('cached_at', 0) if isinstance(entry, dict) else 0
                    age = now - cached_at
                    if age > ttl_seconds:
                        # Stale entry: decide whether to refresh based on refresh_fraction
                        if random.random() < self.refresh_fraction:
                            self.cache_refreshes += 1
                            self.cache_misses += 1
                            uncached_requests.append(req)
                            continue
                # The key for the results dictionary is the original request ID for mapping back.
                self.cache_hits += 1
                cached_results[req['id']] = entry
            else:
                self.cache_misses += 1
                uncached_requests.append(req)

        # No need to manage cache modification here, as invalidation is content-based.
        return cached_results, uncached_requests, False

    def print_cache_stats(self):
        """Prints cache hit/miss/refresh statistics."""
        total = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / total * 100) if total else 0.0
        print(f"Cache stats: {self.cache_hits} hits, {self.cache_misses} misses, {self.cache_refreshes} refreshes ({hit_rate:.1f}% hit rate)")

    def log_cache_size(self):
        """M6-fix: one-line cache-dict size log for pass-boundary observability."""
        print(f"  -> LLM cache: {len(self.cache)} entries in memory")

    def print_throughput_summary(self):
        """Prints whole-run LLM throughput statistics (efficiency plan Step 1)."""
        calls = self.llm_call_count
        total_time = self.llm_call_seconds
        avg_latency = (total_time / calls) if calls else 0.0
        calls_per_min = (calls / total_time * 60.0) if total_time > 0 else 0.0
        print(f"LLM throughput: {calls} call(s), {total_time:.1f}s total, "
              f"{calls_per_min:.1f} calls/min, {avg_latency:.2f}s avg latency, "
              f"{self.llm_cooldown_events} cooldown event(s)")

    def _truncate_prompt(self, prompt, max_length):
        """
        Intelligently truncates a prompt string to be within max_length,
        focusing on lists of candidates which are the most likely cause of overflow.
        """
        # This is a heuristic, but it's better than failing.
        # It assumes the largest part of the prompt is a candidate list.
        candidate_markers = [
            "**Candidate Units (Prioritized by Cultural Relevance):**",
            "**Available Naval Transport Units:**",
            "**Available Warships (Categorized):**",
            "**List of Valid Canonical Faction Names:**",
            "**Available Subcultures:**",
            "**Available Settlement Presets (Architectural Styles):",
            "**Available Land Bridge Presets:**",
            "**Available Coastal Battle Presets:**",
            "**Available Battle Presets:**",
            "**Strictly Cultural Unit Pool (for Levies and Garrisons):**",
            "**Local Unit Pool (for General, Knights, and generic MenAtArm):**",
            "**Global Unit Pool (for Thematic Consistency):**",
            "Available Units (Global Pool):"
        ]
        # Footer markers to locate the end of the variable data. Tried in order:
        # most prompts end their candidate lists with "**Instructions:**", but the
        # roster/culture review prompts end theirs with the strict output-format
        # footer instead. Without the second marker, truncation would chop the tail
        # (Output Format + JSON Schema) and leave the model with no schema constraints.
        footer_markers = [
            "\n**Instructions:**",
            "\n**Output Format (STRICT):**",
            "**Output Format (STRICT):**",
        ]

        start_index = -1
        for marker in candidate_markers:
            start_index = prompt.find(marker)
            if start_index != -1:
                break

        # If no specific candidate marker is found, look for a generic JSON block
        if start_index == -1:
            start_index = prompt.find("```json\n")

        end_index = -1
        for marker in footer_markers:
            end_index = prompt.find(marker)
            if end_index != -1:
                break

        if start_index != -1 and end_index != -1 and start_index < end_index:
            header = prompt[:start_index]
            footer = prompt[end_index:]
            middle = prompt[start_index:end_index]

            available_space_for_middle = max_length - len(header) - len(footer)

            if available_space_for_middle < 200:  # Need some space for at least a few candidates
                # Cannot truncate meaningfully, just truncate the whole prompt at the end
                return prompt[:max_length]

            truncated_middle = middle[:available_space_for_middle]
            # Ensure we don't cut in the middle of a line
            last_newline = truncated_middle.rfind('\n')
            if last_newline != -1:
                truncated_middle = truncated_middle[:last_newline]

            return header + truncated_middle + "\n... (list truncated)\n" + footer

        # If markers not found, just truncate from the end (less ideal)
        return prompt[:max_length]

    def _permitted_factions_text(self, unit_key):
        """Renders the 'Permitted:' annotation for a candidate unit row.

        Delegates to the shared helper so the LLM prompt builders and the laya
        question templates render identical annotations (plan jev §15.3).
        """
        return shared_utils.permitted_factions_text(
            unit_key, self.unit_permitted_factions_map, self.unit_permitted_factions_inferred_map)

    def _build_tools_section(self, tools):
        """
        Renders the MCP tools portion of a prompt, clearly segregated from the
        actual task/query. Tools are grouped by MCP server (parsed from the
        'server--tool' name prefix), and each server's description from
        llm_config is included. Returns an empty string when no tools are given.
        """
        if not tools:
            return ""

        grouped = defaultdict(list)  # mcp_name -> [(tool_name, description)]
        for tool in tools:
            tool_func = tool.get('function', {})
            name = tool_func.get('name', 'N/A')
            desc = tool_func.get('description', 'No description.')
            mcp_name = name.split('--', 1)[0] if '--' in name else 'General'
            grouped[mcp_name].append((name, desc))

        lines = [
            "",
            "============================================================",
            "MCP TOOLS (reference only — NOT part of the task)",
            "============================================================",
            "You have access to the following remote MCP tools, grouped by MCP server.",
            "Use a tool only when you need extra information to answer the TASK below.",
            "",
        ]
        for mcp_name in sorted(grouped):
            lines.append(f"--- MCP Server: {mcp_name} ---")
            server_desc = self.mcp_descriptions.get(mcp_name)
            if server_desc:
                lines.append(f"(Description: {server_desc})")
            for name, desc in grouped[mcp_name]:
                lines.append(f"- **Tool:** `{name}`")
                lines.append(f"  - **Description:** {desc}")
            lines.append("")

        lines.extend([
            "============================================================",
            "TASK (your actual query/instructions begin here):",
            "============================================================",
            "",
        ])
        return "\n".join(lines) + "\n"

    def _maybe_apply_prompt_caching(self, model, prompt):
        """Splits a prompt at PROMPT_CACHE_BREAK into Anthropic cache_control content blocks (R15).

        Anthropic-family models only cache prompt prefixes when explicit ephemeral
        breakpoints are provided; other providers (OpenAI, DeepSeek) prefix-cache
        automatically, so they receive the plain string with the marker stripped.
        """
        if not prompt or PROMPT_CACHE_BREAK not in prompt:
            return prompt
        model_lower = (model or '').lower()
        if 'claude' not in model_lower and 'anthropic' not in model_lower:
            return prompt.replace(PROMPT_CACHE_BREAK, "\n")
        static_part, variable_part = prompt.split(PROMPT_CACHE_BREAK, 1)
        return [
            {"type": "text", "text": static_part, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": variable_part},
        ]

    async def _call_llm_with_retry(self, prompt, base_delay=10, use_review_config=False, review_config_choice=1, tools=None, tool_executor=None, use_judge_config=False):
        """Times the underlying LLM call and records its duration to the active
        progress bar (if any) for LLM-aware ETA estimation."""
        _t0 = time.time()
        self.llm_call_count += 1
        try:
            return await self._call_llm_with_retry_inner(
                prompt, base_delay=base_delay, use_review_config=use_review_config,
                review_config_choice=review_config_choice, tools=tools,
                tool_executor=tool_executor, use_judge_config=use_judge_config,
            )
        finally:
            self.llm_call_seconds += time.time() - _t0
            try:
                from mapper_tools import progress_bar as _pb
                bar = _pb._active_bar
                if bar is not None:
                    bar.record_llm_call("llm_call", time.time() - _t0)
            except Exception:
                pass

    async def _call_llm_with_retry_inner(self, prompt, base_delay=10, use_review_config=False, review_config_choice=1, tools=None, tool_executor=None, use_judge_config=False):
        """
        Wrapper for LLM calls with tiered fallback, retry, cooldown, and looping logic.
        Handles exponential backoff for both retries and cooldowns based on tier configuration.
        Can also handle stateful multi-step tool calling if tools are provided.
        """
        failure_loops = 0
        _ensure_llm_libs()
        # B12: hard caps so a provider incident cannot compound retries,
        # cooldowns, and failure loops into 10+ minutes per request. Exceeding
        # either cap gives up; procedural fallbacks handle the request.
        total_attempts = 0
        request_deadline = time.time() + self.max_request_seconds
        while True: # Main loop for retrying the entire process if all tiers go on cooldown
            if total_attempts >= self.max_total_attempts:
                print(f"  -> ERROR: LLM call gave up after {total_attempts} total attempt(s) (cap {self.max_total_attempts}). Procedural fallbacks will handle this request.")
                return None
            if time.time() >= request_deadline:
                print(f"  -> ERROR: LLM call gave up after exceeding the {self.max_request_seconds}s request wall-time cap. Procedural fallbacks will handle this request.")
                return None
            # --- Select config list ---
            configs_to_use = self.llm_configs
            if use_judge_config:
                # Judge pass (tournament mode): dedicated judge tiers, falling back
                # to the primary reviewer tiers when judge_llm_configs is absent.
                configs_to_use = self.judge_llm_configs or self.review_llm_configs or self.llm_configs
                print("LLM Helper: Using judge LLM configs for this request.")
            elif use_review_config:
                if review_config_choice == 2 and self.review_llm_configs_2:
                    print("LLM Helper: Using 'review_llm_configs_2' for this request.")
                    configs_to_use = self.review_llm_configs_2
                elif review_config_choice == 3 and self.review_llm_configs_3:
                    print("LLM Helper: Using 'review_llm_configs_3' for this request.")
                    configs_to_use = self.review_llm_configs_3
                elif review_config_choice == 4 and self.review_llm_configs_4:
                    print("LLM Helper: Using 'review_llm_configs_4' for this request.")
                    configs_to_use = self.review_llm_configs_4
                elif self.review_llm_configs:
                    print("LLM Helper: Using 'review_llm_configs' for this request.")
                    configs_to_use = self.review_llm_configs

            # Sort configurations by priority
            configs_to_use = sorted(configs_to_use, key=lambda c: c.get('priority', 99))

            all_tiers_on_cooldown = True

            for tier_idx, config in enumerate(configs_to_use):
                tier_name = config.get('name', f"Tier {tier_idx + 1}")
                model_name = config.get('model', 'unknown')
                self.last_model_used = model_name

                # Check cooldown
                if tier_name in self.llm_cooldowns and time.time() < self.llm_cooldowns[tier_name]:
                    continue
                all_tiers_on_cooldown = False

                total_attempts += 1  # B12: count every real tier attempt
                print(f"LLM Helper: Attempting {tier_name} (Model: {config.get('model')})")

                # --- Tool Calling Logic ---
                use_tools = tools and tool_executor and config.get('tool_calling')

                # --- Agentic path (LangGraph ReAct agent) ---
                # Chosen only when the tier opts into tool calling, tools are offered,
                # the LangGraph extras import, and the deployment enables the agent.
                # Otherwise the bespoke litellm loop below runs unchanged.
                _langgraph = _get_langgraph_agent() if (use_tools and self.use_langgraph_agent) else None
                if use_tools and _langgraph is not None and _langgraph.LANGGRAPH_AVAILABLE and self.use_langgraph_agent:
                    try:
                        print(f"  -> {tier_name}: Routing through LangGraph agent (model: {config.get('model')}).")
                        # P1: build the routed skill subset once per pass (not per
                        # request) and pass it to run_agent. Falls back to
                        # discover-all when routing is disabled.
                        _routed = await self.get_routed_skills(prompt[:2000])
                        agent_text = await _langgraph.run_agent(
                            prompt=prompt,
                            tier_config=config,
                            mcp_servers_config=self.mcp_servers_config,
                            include_mcps=config.get('include_mcps'),
                            exclude_mcps=config.get('exclude_mcps'),
                            skills_paths=self.skills_paths,
                            excluded_skills=self.excluded_skills,
                            max_tool_calls=config.get('max_tool_calls') or self.max_tool_calls or 5,
                            agentic_model=self.agentic_model,
                            routed_skills=_routed,
                            extra_sections=self.get_evolved_skill_sections(),
                        )
                        if agent_text:
                            self.tier_consecutive_failures[tier_name] = 0
                            return _extract_json_block(agent_text)
                        print(f"  -> {tier_name}: LangGraph agent returned no content; falling back to the litellm tool loop.")
                    except Exception as e:
                        print(f"  -> {tier_name}: LangGraph agent failed: {e}. Falling back to the litellm tool loop.")
                elif use_tools and self.use_langgraph_agent and (_langgraph is None or not _langgraph.LANGGRAPH_AVAILABLE):
                    # Warn once per run, not per request.
                    if not getattr(self, '_langgraph_missing_warned', False):
                        self._langgraph_missing_warned = True
                        print("Warning: use_langgraph_agent is enabled but the LangGraph extras are not installed; "
                              "falling back to the litellm tool loop. Install with: pip install \"langchain[mcp]\" langgraph langchain-openai")

                if use_tools:
                    # This path handles stateful, multi-step tool calls
                    print(f"  -> {tier_name}: Making request with {len(tools)} tools available.")
                    # B4: apply provider prompt caching (Anthropic ephemeral
                    # breakpoints at PROMPT_CACHE_BREAK; marker stripped for others).
                    cached_prompt = self._maybe_apply_prompt_caching(model_name, prompt)
                    messages = [{"role": "user", "content": cached_prompt}]
                    max_tool_calls = config.get('max_tool_calls') or self.max_tool_calls or 5

                    # Tell the LLM its tool budget so it plans calls judiciously.
                    # Each round can carry multiple tool calls in a single response,
                    # so "rounds" is the accurate unit to communicate.
                    tool_budget_note = (
                        f"\n\n**Tool Budget:** You have up to {max_tool_calls} tool-call round(s) "
                        f"in this conversation. Plan your tool usage efficiently."
                    )
                    messages[0]["content"] += tool_budget_note

                    for tool_call_attempt in range(max_tool_calls):
                        # --- ADDED: Retry loop for the API call within a tool-calling conversation turn ---
                        max_retries = config.get('max_retries', 3)
                        initial_retry_delay = config.get('initial_retry_delay') or base_delay
                        retry_backoff_factor = config.get('retry_backoff_factor') or 2
                        max_retry_delay = config.get('max_retry_delay') or 120

                        response = None
                        for attempt in range(max_retries):
                            try:
                                if self.stagger_interval > 0:
                                    await asyncio.sleep(self.stagger_interval)
                                async with self._semaphore:
                                    response = await asyncio.wait_for(
                                        litellm.acompletion(
                                            model=config.get('model'),
                                            messages=messages,
                                            tools=tools,
                                            api_base=config.get('api_base'),
                                            api_key=config.get('api_key') or "not-needed",
                                            timeout=config.get('request_timeout', 200)
                                        ),
                                        timeout=config.get('request_timeout', 200)
                                    )
                                # If successful, break the retry loop
                                break
                            except Exception as e:
                                print(f"  -> {tier_name} [{model_name}] (Tool Call Attempt {tool_call_attempt + 1}, API Call Attempt {attempt + 1}/{max_retries}) failed: {e}")
                            if attempt < max_retries:
                                delay = initial_retry_delay * (retry_backoff_factor ** attempt)
                                current_delay = min(delay, max_retry_delay) + random.uniform(0, 1)
                                # B12: stop when the request wall-time cap is hit.
                                if time.time() >= request_deadline:
                                    print(f"  -> {tier_name} [{model_name}]: request wall-time cap reached; stopping retries.")
                                    break
                                await asyncio.sleep(current_delay)

                # If we reach here, it means the tier failed (either tool-calling or single-shot)
                print(f"  -> {tier_name} [{model_name}] exhausted all retries. Setting cooldown and moving to next fallback...")
                self.tier_consecutive_failures[tier_name] += 1
                consecutive_failures = self.tier_consecutive_failures[tier_name]
                initial_cooldown = config.get('initial_cooldown') or 60
                cooldown_backoff_factor = config.get('cooldown_backoff_factor') or 2
                max_cooldown = config.get('max_cooldown') or 200
                cooldown_duration = initial_cooldown * (cooldown_backoff_factor ** (consecutive_failures - 1))
                final_cooldown = min(cooldown_duration, max_cooldown)
                self.llm_cooldowns[tier_name] = time.time() + final_cooldown
                self.llm_cooldown_events += 1
                print(f"  -> {tier_name} [{model_name}] has failed {consecutive_failures} consecutive time(s). Cooldown set for {final_cooldown:.1f} seconds.")

            # Final Fallback: g4f as last resort if enabled
            g4f_tier_name = "g4f_fallback"
            if self.use_g4f_as_last_resort and G4F_AVAILABLE and (g4f_tier_name not in self.llm_cooldowns or time.time() >= self.llm_cooldowns[g4f_tier_name]):
                all_tiers_on_cooldown = False
                print(f"\n--- CRITICAL: All configured LLM tiers failed. Attempting g4f last-resort fallback ---")
                try:
                    if self.stagger_interval > 0:
                        await asyncio.sleep(self.stagger_interval)
                    client = g4f.client.Client(verify=False)
                    async with self._semaphore:
                        # g4f's Client.chat.completions.create() is synchronous and returns
                        # a ChatCompletion directly; run it in a thread so it is awaitable.
                        response = await asyncio.wait_for(
                            asyncio.to_thread(
                                client.chat.completions.create,
                                messages=[{"role": "user", "content": self._maybe_apply_prompt_caching(model_name, prompt)}],
                                headless=True,
                                ignored=PROVIDERS_IGNORED
                            ),
                            timeout=config.get('request_timeout', 200)
                        )
                    self.tier_consecutive_failures[g4f_tier_name] = 0
                    return _extract_json_block(_get_response_text(response.choices[0].message))
                except Exception as e:
                    print(f"  -> g4f last-resort fallback failed: {e}")
                    g4f_config = self.g4f_fallback_config
                    initial_cooldown = g4f_config.get('initial_cooldown', 60)
                    cooldown_backoff_factor = g4f_config.get('cooldown_backoff_factor', 2)
                    max_cooldown = g4f_config.get('max_cooldown', 200)
                    self.tier_consecutive_failures[g4f_tier_name] += 1
                    consecutive_failures = self.tier_consecutive_failures[g4f_tier_name]
                    cooldown_duration = initial_cooldown * (cooldown_backoff_factor ** (consecutive_failures - 1))
                    final_cooldown = min(cooldown_duration, max_cooldown)
                    self.llm_cooldowns[g4f_tier_name] = time.time() + final_cooldown
                    print(f"  -> {g4f_tier_name} has failed {consecutive_failures} consecutive time(s). Cooldown set for {final_cooldown:.1f} seconds.")

            if not self.loop_on_failure:
                print("  -> ERROR: LLM call failed after all tiers and fallbacks. Looping is disabled.")
                return None

            failure_loops += 1
            if failure_loops >= self.max_failure_loops:
                print(f"  -> ERROR: LLM call failed after {failure_loops} full retry loop(s) (max_failure_loops={self.max_failure_loops}). Giving up; procedural fallbacks will handle this request.")
                return None

            if all_tiers_on_cooldown:
                active_cooldowns = {k: v for k, v in self.llm_cooldowns.items() if v > time.time()}
                if not active_cooldowns:
                    print("  -> All cooldowns expired. Retrying LLM call sequence immediately...")
                    continue
                earliest_expiry = min(active_cooldowns.values())
                wait_time = earliest_expiry - time.time()
                if wait_time > 0:
                    # B12: don't wait past the request wall-time cap.
                    if time.time() + wait_time >= request_deadline:
                        print("  -> All LLM tiers are on cooldown and the request wall-time cap would be exceeded. Giving up; procedural fallbacks will handle this request.")
                        return None
                    # Jittered wake-up: without jitter all waiting tasks sleep until the
                    # same earliest expiry and fire simultaneously, re-triggering the
                    # rate limit (thundering herd). Add up to 20% random jitter.
                    jitter = random.uniform(0, wait_time * 0.2)
                    print(f"All LLM tiers are on cooldown. Waiting for {wait_time + jitter:.1f} seconds until the next tier is available...")
                    await asyncio.sleep(wait_time + jitter)

            print("  -> Retrying LLM call sequence...")

    @timed_function("get_unit_replacement")
    async def get_unit_replacement(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets a unit replacement for a single request from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        chosen_unit = None
        request_id = request['id']

        # --- Laya gate (plan jev §15.4 #1: AFTER cache check, BEFORE MAX_RETRIES) ---
        _laya_result = await self._laya_decide(
            laya_decision_adapter.decide_unit_replacement, request,
            request.get('validation_pool'), "chosen_unit")
        if _laya_result is not None:
            return request_id, _laya_result
        # route == "review" / abstain / choice outside pool -> fall through to LLM path
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_unit_replacement_prompt(request, time_period_context, mod_context, llm_response_models.UnitReplacementResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            temp_chosen_unit = None
            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if response_data is not None:
                    if isinstance(response_data, dict):
                        temp_chosen_unit = response_data.get("chosen_unit")
                        # NEW LOGIC: If we successfully parsed JSON and it contains the key (even if None), break
                        if "chosen_unit" in response_data:
                            # Valid JSON with explicit key - accept the value (even if None)
                            chosen_unit = temp_chosen_unit
                            break
                    else:
                        failure_reason = f"LLM returned unexpected data type: {type(response_data)}"
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response"
            else:
                failure_reason = "LLM call returned no content"

            # Validation (only if we have a non-null value)
            if temp_chosen_unit is not None:
                if temp_chosen_unit in request.get('validation_pool', []):
                    chosen_unit = temp_chosen_unit
                    break
                else:
                    failure_reason = f"LLM suggested unit '{temp_chosen_unit}' which is not in the validation pool"
            elif not failure_reason and response_content: # If temp_chosen_unit is None but we had valid JSON
                failure_reason = "LLM explicitly returned null for unit replacement"

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                current_delay = 0.5 * (2 ** attempt) + random.uniform(0, 0.5)
                await asyncio.sleep(current_delay)

        result_data = {
            "chosen_unit": chosen_unit,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }

        cache_key = request.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data


    @timed_function("get_faction_to_json_group_match")
    async def get_faction_to_json_group_match(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets the best JSON cultural group key for a faction name from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        chosen_group_key = None
        request_id = request['id']

        # Check cache first
        cache_key = request.get('cache_key')
        if cache_key and not self.force_refresh:
            with self.cache_lock:
                cached_entry = self.cache.get(cache_key)
            if cached_entry is not None:
                print(f"  -> Cache hit for JSON group match request '{request_id}'. Returning cached result.")
                return request_id, cached_entry

        # --- Laya gate (plan jev §15.4 #14: faction -> JSON group match) ---
        _laya_result = await self._laya_decide(
            laya_decision_adapter.decide_faction_assignment, request,
            request.get('validation_pool'), "chosen_group_key")
        if _laya_result is not None:
            return request_id, _laya_result
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_faction_to_json_group_prompt(request, time_period_context, mod_context, llm_response_models.JSONGroupMatchResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            temp_group_key = None
            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if response_data is not None:
                    if isinstance(response_data, dict):
                        temp_group_key = response_data.get("chosen_group_key")
                        # NEW LOGIC: If we successfully parsed JSON and it contains the key (even if None), break
                        if "chosen_group_key" in response_data:
                            # Valid JSON with explicit key - accept the value (even if None)
                            chosen_group_key = temp_group_key
                            break
                    else:
                        failure_reason = f"LLM returned unexpected data type: {type(response_data)}"
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response"
            else:
                failure_reason = "LLM call returned no content"

            # Validation (only if we have a non-null value)
            valid_keys = request.get('validation_pool', [])
            if temp_group_key is not None:
                if temp_group_key in valid_keys:
                    chosen_group_key = temp_group_key
                    break
                else:
                    failure_reason = f"LLM returned invalid group key '{temp_group_key}' (not in validation pool)"
            elif not failure_reason and response_content: # If temp_group_key is None but we had valid JSON
                failure_reason = "LLM explicitly returned null for JSON group match"

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                current_delay = 0.5 * (2 ** attempt) + random.uniform(0, 0.5)
                await asyncio.sleep(current_delay)

        result_data = {
            "chosen_group_key": chosen_group_key,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }

        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data


    @timed_function("get_naval_key_assignment")
    async def get_naval_key_assignment(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets a naval key assignment for a single request from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        chosen_naval_key = None
        request_id = request['id']

        # --- Laya gate (plan jev §15.4 #13: naval key assignment) ---
        _laya_result = await self._laya_decide(
            laya_decision_adapter.decide_naval_slot, request,
            request.get('validation_pool'), "chosen_naval_key")
        if _laya_result is not None:
            return request_id, _laya_result
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_naval_key_assignment_prompt(request, time_period_context, mod_context, llm_response_models.NavalKeyAssignmentResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            temp_naval_key = None
            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if response_data is not None:
                    if isinstance(response_data, dict):
                        temp_naval_key = response_data.get("chosen_naval_key")
                        # NEW LOGIC: If we successfully parsed JSON and it contains the key (even if None), break
                        if "chosen_naval_key" in response_data:
                            # Valid JSON with explicit key - accept the value (even if None)
                            chosen_naval_key = temp_naval_key
                            break
                    else:
                        failure_reason = f"LLM returned unexpected data type: {type(response_data)}"
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response"
            else:
                failure_reason = "LLM call returned no content"

            # Validation (only if we have a non-null value)
            if temp_naval_key is not None:
                if temp_naval_key in request.get('validation_pool', []):
                    chosen_naval_key = temp_naval_key
                    break
                else:
                    failure_reason = f"LLM suggested naval key '{temp_naval_key}' which is not in the validation pool"
            elif not failure_reason and response_content: # If temp_naval_key is None but we had valid JSON
                failure_reason = "LLM explicitly returned null for naval key assignment"

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                current_delay = 2 * (2 ** attempt) + random.uniform(0, 1)
                await asyncio.sleep(current_delay)

        result_data = {
            "chosen_naval_key": chosen_naval_key,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }

        cache_key = request.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data


    @timed_function("get_faction_assignment")
    async def get_faction_assignment(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets a faction assignment for a single heritage/culture from the LLM.
        Returns a tuple of (request_id, chosen_faction).
        """
        MAX_RETRIES = 2
        chosen_faction = None
        request_id = request['id']

        # Return immediately from cache so identical requests are never re-sent.
        cache_key = request.get('cache_key')
        if cache_key and not self.force_refresh:
            with self.cache_lock:
                cached_entry = self.cache.get(cache_key)
            if cached_entry is not None:
                return request_id, cached_entry.get("chosen_faction")

        # --- Laya gate (plan jev §15.4 #3: faction assignment) ---
        _laya_result = await self._laya_decide(
            laya_decision_adapter.decide_faction_assignment, request,
            request.get('faction_pool'), "chosen_faction")
        if _laya_result is not None:
            return request_id, _laya_result.get("chosen_faction")
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_faction_assignment_prompt(request, time_period_context, mod_context, llm_response_models.FactionAssignmentResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            temp_chosen_faction = None
            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if response_data is not None:
                    if isinstance(response_data, dict):
                        temp_chosen_faction = response_data.get("chosen_faction")
                        # NEW LOGIC: If we successfully parsed JSON and it contains the key (even if None), break
                        if "chosen_faction" in response_data:
                            # Valid JSON with explicit key - accept the value (even if None)
                            chosen_faction = temp_chosen_faction
                            break
                    else:
                        failure_reason = f"LLM returned unexpected data type: {type(response_data)}"
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response"
            else:
                failure_reason = "LLM call returned no content"

            # Validation (only if we have a non-null value)
            valid_factions = request.get('faction_pool', [])
            if temp_chosen_faction is not None:
                if temp_chosen_faction in valid_factions:
                    chosen_faction = temp_chosen_faction
                    break
                else:
                    failure_reason = f"LLM returned invalid faction name '{temp_chosen_faction}' (not in faction pool)"
            elif not failure_reason and response_content: # If temp_chosen_faction is None but we had valid JSON
                failure_reason = "LLM explicitly returned null for faction assignment"

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                current_delay = 2 * (2 ** attempt) + random.uniform(0, 1)
                await asyncio.sleep(current_delay)

        # Cache the result (even a null/failure) so identical future requests are skipped.
        if cache_key:
            result_data = {
                "chosen_faction": chosen_faction,
                "timestamp": datetime.datetime.utcnow().isoformat()
            }
            with self.cache_lock:
                self.cache[cache_key] = result_data

        return request_id, chosen_faction

    async def get_batch_faction_assignments(self, batch, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets faction assignments for a batch of heritages/cultures from the LLM.
        This function orchestrates the parallel execution of individual requests.
        """
        if not self.network_calls_enabled:
            print("LLM network calls are disabled. Cannot process faction assignments.")
            return {}

        total_tasks = len(batch)
        completed_tasks = 0
        async def track_task(req):
            nonlocal completed_tasks
            res = await self.get_faction_assignment(req, time_period_context, mod_context, tools=tools, tool_executor=tool_executor)
            completed_tasks += 1
            print(f"  -> Processed faction assignment ({completed_tasks}/{total_tasks}).")
            return res

        tasks = [track_task(req) for req in batch]
        results_list = await asyncio.gather(*tasks, return_exceptions=True)

        results_by_id = {}
        results_for_cache = {}
        for i, res in enumerate(results_list):
            req = batch[i]
            human_readable_id = req['id']
            cache_key = req.get('cache_key')

            if isinstance(res, BaseException):
                print(f"  -> ERROR: A faction assignment request for '{human_readable_id}' generated an exception: {res}")
                results_by_id[human_readable_id] = {"chosen_faction": None}
            else:
                try:
                    _, chosen_faction = res
                    result_data = {
                        "chosen_faction": chosen_faction,
                        "timestamp": datetime.datetime.utcnow().isoformat()
                    }
                    results_by_id[human_readable_id] = result_data
                    if cache_key:
                        results_for_cache[cache_key] = result_data
                except (TypeError, ValueError) as e:
                    print(f"  -> ERROR: Could not unpack result for faction assignment request '{human_readable_id}': {res}. Error: {e}")
                    results_by_id[human_readable_id] = {"chosen_faction": None}
                    continue

        # Update cache with all new results from this batch, then persist to disk.
        # Awaiting the save ensures the entries survive to the next run (culture_fixer
        # has no checkpoint/resume system, so a fire-and-forget save can be lost on exit).
        if results_for_cache:
            with self.cache_lock:
                self.cache.update(results_for_cache)
            await self.save_cache()

        return results_by_id

    def _build_faction_assignment_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a detailed prompt for a faction assignment request."""
        heritage = request.get('heritage', 'N/A')
        cultures = request.get('cultures', [])
        prioritized_candidates = request.get('prioritized_candidates') # Check for this first
        faction_pool = request.get('faction_pool', [])

        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to assign the most culturally and thematically appropriate {self._get_total_war_game_name()} faction to a Crusader Kings 3 (CK3) heritage.\n\n"
        )
        # B4: static role/instructions above are cacheable across requests;
        # the heritage/culture/faction pool below is variable data.
        prompt += PROMPT_CACHE_BREAK
        prompt += f"**CK3 Heritage to Assign Faction:** {heritage}\n"
        prompt += f"**Associated CK3 Cultures in this Heritage:** {', '.join(cultures)}\n"
        prompt += f"**Current Faction Screen Name:** {request.get('faction_screen_name') or 'N/A'}\n"
        prompt += f"**Current Faction Key:** {request.get('faction_key') or 'N/A'}\n"
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"

        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        if prioritized_candidates:
            prompt += "**Candidate Factions (Prioritized by Semantic Relevance):**\n"
            prompt += "Your choice should come from this list of thematically similar factions.\n\n"
            for faction in prioritized_candidates:
                prompt += f"- {faction}\n"
        else:
            prompt += "**List of Available Attila Factions:**\n"
            if faction_pool:
                MAX_NAMES_TO_SEND = 200
                if len(faction_pool) > MAX_NAMES_TO_SEND:
                    sampled_names = random.sample(faction_pool, MAX_NAMES_TO_SEND)
                    prompt += f"(Showing a random sample of {MAX_NAMES_TO_SEND} out of {len(faction_pool)} total factions)\n"
                    for name in sorted(sampled_names):
                        prompt += f"- {name}\n"
                else:
                    for name in sorted(faction_pool):
                        prompt += f"- {name}\n"
            else:
                prompt += "None\n"

        prompt += (
            "\n**Instructions:**\n"
            "1.  Analyze the CK3 heritage and its associated cultures.\n"
            "2.  Select the single best faction from the provided list that is the closest thematic and cultural match.\n"
            "3.  Consider the historical context and the likely {self._get_total_war_game_name()} equivalent of the CK3 cultures.\n"
            "4.  IMPORTANT: The 'Default' faction is a generic fallback. Only assign a heritage to the 'Default' faction as a last resort if no other faction in the list is a remotely plausible cultural or thematic match.\n"
            "5.  You MUST choose a faction from the provided list. Do not invent a new one.\n"
            "6.  Provide your answer in a JSON block with the key 'chosen_faction'. Example: {\"chosen_faction\": \"att_fact_franks\"}\n"
            "7.  IMPORTANT: Your answer must come from the above list of factions.\n"
            "8.  If no faction is a good match, provide null. Example: {\"chosen_faction\": null}\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    def _build_multi_faction_assignment_prompt(self, request, time_period_context, mod_context, tools=None):
        """Builds a prompt assigning {self._get_total_war_game_name()} factions to multiple CK3 heritages/cultures in one call."""
        items = request.get('items', [])
        faction_pool = request.get('faction_pool', [])

        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to assign the most culturally and thematically appropriate {self._get_total_war_game_name()} faction to EACH of "
            "the Crusader Kings 3 (CK3) items (heritages or cultures) listed below.\n\n"
        )
        prompt += self._build_tools_section(tools)
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        # B4: static role/rules/subculture context above; the item list and
        # faction pool below vary per group request.
        prompt += PROMPT_CACHE_BREAK
        prompt += "**CK3 Items to Assign (id | heritage | member cultures | current faction screen name | current faction key):**\n"
        for item in items:
            cultures = ', '.join(item.get('cultures') or []) or 'N/A'
            prompt += (f"- ID: {item.get('id')} | Heritage: {item.get('heritage', 'N/A')} | Cultures: {cultures}"
                       f" | Faction Screen Name: {item.get('faction_screen_name') or 'N/A'}"
                       f" | Faction Key: {item.get('faction_key') or 'N/A'}\n")

        prompt += "\n**List of Available Attila Factions:**\n"
        if faction_pool:
            MAX_NAMES_TO_SEND = 200
            if len(faction_pool) > MAX_NAMES_TO_SEND:
                sampled_names = random.sample(faction_pool, MAX_NAMES_TO_SEND)
                prompt += f"(Showing a random sample of {MAX_NAMES_TO_SEND} out of {len(faction_pool)} total factions)\n"
                for name in sorted(sampled_names):
                    prompt += f"- {name}\n"
            else:
                for name in sorted(faction_pool):
                    prompt += f"- {name}\n"
        else:
            prompt += "None\n"

        # --- Phase 4 (few-shot): render historically confirmed assignments for the
        # items in this group. The provider is attached by the fixer (culture_fixer
        # 2.2); the scope key for each item is its faction screen name.
        _few_shot_provider = getattr(self, 'few_shot_provider', None)
        if _few_shot_provider is not None:
            try:
                from mapper_tools import reflection_passes as _rp
                _examples = []
                for item in items:
                    # Episodic memory is scoped by the FACTION screen name (see
                    # _run_culture_reflection_pass: record_assignment_outcome(memory,
                    # h_faction, ...)), so the provider is called with the item's
                    # faction screen name. Placeholder-faction items have no history
                    # and simply contribute no examples.
                    _scope = item.get('faction_screen_name') or ''
                    _examples.extend(_few_shot_provider(_scope))
                _block = _rp.format_few_shot_block(_examples[:5])
                if _block:
                    prompt += _block
            except Exception as _e:
                print(f"  -> WARNING: few-shot provider failed (non-fatal): {_e}")

        # --- Phase 3 pre-run (avoid list): render previously rejected factions so
        # the model does not re-suggest them (culture_fixer 2.7).
        _avoid_factions = request.get('avoid_factions') or []
        if _avoid_factions:
            prompt += "**Previously Rejected Assignments (do not re-suggest):**\n"
            prompt += "The following factions were rejected for these items in earlier runs. Do NOT suggest them again.\n"
            for _f in _avoid_factions[:50]:
                prompt += f"- {_f}\n"
            prompt += "\n"

        prompt += (
            "\n**Instructions:**\n"
            "1. For EACH item ID listed above, select the single best faction from the provided list that is the "
            "closest thematic and cultural match. Consider the historical context and the likely {self._get_total_war_game_name()} equivalent "
            "of the CK3 cultures.\n"
            "2. IMPORTANT: The 'Default' faction is a generic fallback. Only assign an item to 'Default' as a last "
            "resort if no other faction is a remotely plausible cultural or thematic match.\n"
            "3. You MUST choose factions from the provided list. Do not invent new ones.\n"
            "4. If no faction is a good match for an item, use null for that item.\n"
            "5. You MUST include every item ID listed above as a key in your response — do not skip any.\n"
            "\n**Output Format (STRICT):**\n"
            "- Do NOT call any tools. You already have all the information you need.\n"
            "- Respond with ONLY a single JSON object. No prose, no markdown fences, no explanation.\n"
            "- The JSON object MUST have exactly one top-level key: \"assignments\".\n"
            "- The value of \"assignments\" MUST be an object mapping each item ID (copied EXACTLY as shown above, "
            "including the '|' separators) to its chosen faction name or null.\n"
            "- Do NOT wrap the result in any other key. Do NOT return a list.\n"
            "\nCorrect response shape:\n"
            "{\"assignments\": {\"Heritage|norse\": \"att_fact_danes\", \"Culture|byzantine_heritage|greek\": null}}\n"
        )
        return prompt

    @timed_function("get_multi_faction_assignments")
    async def get_multi_faction_assignments(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Assigns {self._get_total_war_game_name()} factions to multiple CK3 heritage/culture items in a single LLM call.
        Returns (request_id, {item_id: {"chosen_faction": faction_or_None, "timestamp": ...}}).
        """
        MAX_RETRIES = 2
        request_id = request['id']
        assignments = {}
        faction_pool = set(request.get('faction_pool', []))
        item_ids = [i.get('id') for i in request.get('items', [])]

        # --- Laya gate (plan jev §15.4 #5: multi faction assignments, per-item) ---
        if self.use_laya and faction_pool:
            from mapper_tools import laya_decision_adapter as _laya
            for _item in request.get('items', []):
                _iid = _item.get('id')
                _sub = dict(request)
                _sub['id'] = f"{request_id}|{_iid}"
                _sub['heritage'] = _item.get('heritage')
                _sub['cultures'] = _item.get('cultures')
                _sub['faction_screen_name'] = _item.get('faction_screen_name')
                _sub['faction_key'] = _item.get('faction_key')
                _res = await self._laya_decide(_laya.decide_faction_assignment, _sub,
                                                faction_pool, "chosen_faction")
                if _res is not None:
                    assignments[_iid] = _res["chosen_faction"]
            if assignments and len(assignments) == len(item_ids):
                _ts = datetime.datetime.utcnow().isoformat()
                _items_results = {iid: {"chosen_faction": assignments.get(iid), "timestamp": _ts} for iid in item_ids}
                _result_data = {"assignments": _items_results, "timestamp": _ts, "engine": "laya"}
                _ck = request.get('cache_key')
                if _ck:
                    with self.cache_lock:
                        self.cache[_ck] = _result_data
                    self.schedule_cache_save()
                return request_id, _items_results
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_multi_faction_assignment_prompt(request, time_period_context, mod_context, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            failure_reason = ""
            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                raw = None
                if isinstance(response_data, dict):
                    if "assignments" in response_data:
                        raw = response_data.get("assignments")
                    else:
                        # Fallback: some models return the mapping under a different
                        # wrapper key, or as a bare {item_id: faction} object.
                        for alt_key in ("results", "factions", "data", "faction_assignments"):
                            if isinstance(response_data.get(alt_key), dict):
                                raw = response_data[alt_key]
                                break
                        if raw is None and item_ids and any(k in response_data for k in item_ids):
                            raw = response_data
                if raw is not None:
                    if isinstance(raw, dict):
                        validated = {}
                        invalid = False
                        for item_id in item_ids:
                            faction = raw.get(item_id)
                            if faction is None:
                                validated[item_id] = None
                            elif faction in faction_pool:
                                validated[item_id] = faction
                            else:
                                failure_reason = f"LLM suggested invalid faction '{faction}' for item '{item_id}'"
                                invalid = True
                                break
                        if not invalid:
                            assignments = validated
                            break
                    else:
                        failure_reason = "LLM 'assignments' value is not a dictionary."
                else:
                    failure_reason = "Could not find or parse JSON block with an 'assignments' mapping in LLM response."
            else:
                failure_reason = "LLM call returned no content."

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                await asyncio.sleep(1 * (2 ** attempt) + random.uniform(0, 1))

        timestamp = datetime.datetime.utcnow().isoformat()
        items_results = {
            item_id: {"chosen_faction": assignments.get(item_id), "timestamp": timestamp}
            for item_id in item_ids
        }
        result_data = {"assignments": items_results, "timestamp": timestamp}

        cache_key = request.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, items_results

    def _build_faction_to_json_group_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a prompt for matching a faction to a JSON cultural group key."""
        faction_name = request.get('faction_name', 'N/A')
        available_keys = request.get('available_group_keys', [])

        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to match a faction to its most appropriate cultural/thematic group from a predefined list of group keys.\n\n"
        )
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you research the faction's culture and history. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += f"**Faction Name to Match:** {faction_name}\n"

        cultures = request.get('cultures', [])
        if cultures:
            prompt += f"**Associated CK3 Cultures:** {', '.join(cultures)}\n"

        heritages = request.get('heritages', [])
        if heritages:
            prompt += f"**Associated CK3 Heritages:** {', '.join(heritages)}\n"

        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += "**Available Cultural Group Keys:**\n"
        if available_keys:
            for key in sorted(available_keys):
                prompt += f"- {key}\n"
        else:
            prompt += "None\n"

        prompt += (
            "\n**Instructions:**\n"
            "1.  Analyze the faction name and its associated CK3 Cultures and Heritages to pinpoint its true origin (e.g., a faction with 'Goidelic' heritage should map to a 'Celtic' or 'Gaelic' group rather than 'Latin').\n"
            "2.  Select the single best group key from the 'Available Cultural Group Keys' list that represents this faction's culture.\n"
            "3.  The key '*' is a global fallback and should only be chosen if no other key is remotely appropriate.\n"
            "4.  You MUST choose a key from the provided list. Do not invent a new one.\n"
            "5.  Provide your answer in a JSON block with the key 'chosen_group_key'. Example: {\"chosen_group_key\": \"North Germanic\"}\n"
            "6.  If no key is a good match, provide null. Example: {\"chosen_group_key\": null}\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    def _build_rank_assignment_prompt(self, request, time_period_context, mod_context, tools=None):
        """Builds a prompt asking the LLM which rank (1-3) a JSON-mandated override unit should occupy."""
        faction_name = request.get('faction_name', 'N/A')
        rank_tag = request.get('rank_tag', 'General')
        override_unit = request.get('override_unit', 'N/A')
        other_candidates = request.get('other_candidates', [])

        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            f"A faction's configuration mandates a specific unit for its {rank_tag} roster. "
            "Your task is to decide which rank slot (1, 2, or 3) this override unit should occupy.\n\n"
        )
        prompt += self._build_tools_section(tools)
        prompt += f"**Faction:** {faction_name}\n"
        prompt += f"**Role:** {rank_tag}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n"
        prompt += "\n**Rank Semantics:** Rank 1 is the lowest-quality slot, rank 2 is mid-tier, and rank 3 is the premier/highest-quality slot.\n"

        override_name = self.unit_to_screen_name_map.get(override_unit, 'N/A')
        override_class = self.unit_to_class_map.get(override_unit, 'N/A')
        override_tier = self.unit_to_tier_map.get(override_unit, 'N/A')
        prompt += f"\n**Mandated Override Unit:** {override_unit} (Name: {override_name}, Class: {override_class}, Tier: {override_tier})\n"

        if other_candidates:
            prompt += "\n**Other Available Candidate Units (for context, these fill the remaining ranks):**\n"
            for unit in other_candidates[:50]:
                name = self.unit_to_screen_name_map.get(unit, 'N/A')
                unit_class = self.unit_to_class_map.get(unit, 'N/A')
                tier = self.unit_to_tier_map.get(unit, 'N/A')
                prompt += f"- {unit} (Name: {name}, Class: {unit_class}, Tier: {tier})\n"

        prompt += (
            "\n**Instructions:**\n"
            "1.  The override unit is mandated by external configuration and MUST be used — you only decide its rank.\n"
            "2.  Compare the override unit's quality (tier/class) against the other candidate units.\n"
            "3.  If the override unit is the best/strongest (or the faction's signature elite), assign rank 3. "
            "If it is mid-tier, assign rank 2. If it is the weakest or a basic unit, assign rank 1.\n"
            "4.  Provide your answer in a JSON block with the key 'chosen_rank' as an integer 1, 2, or 3. Example: {\"chosen_rank\": 3}\n"
            "5.  Respond with ONLY a single JSON object. No prose, no markdown fences, no explanation.\n"
        )
        return prompt

    @timed_function("get_rank_assignment")
    async def get_rank_assignment(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets the rank (1-3) a JSON-mandated override unit should occupy, from the LLM.
        Returns a tuple of (request_id, result_data). chosen_rank is None when all retries fail.
        """
        MAX_RETRIES = 2
        chosen_rank = None
        request_id = request['id']

        # Return immediately from cache so identical requests are never re-sent.
        cache_key = request.get('cache_key')
        if cache_key and not self.force_refresh:
            with self.cache_lock:
                cached_entry = self.cache.get(cache_key)
            if cached_entry is not None:
                return request_id, cached_entry

        # --- Laya gate (plan jev §15.4 #19: rank assignment, score 1..3) ---
        if self.use_laya:
            from mapper_tools import laya_decision_adapter as _laya
            _decision = await _laya.decide_rank(request, self)
            if _decision is not None and _decision.route == "auto" and not _decision.abstain and _decision.score in (1, 2, 3):
                _laya_result = {
                    "chosen_rank": int(_decision.score),
                    "timestamp": datetime.datetime.utcnow().isoformat(),
                    "engine": "laya",
                }
                _ck = request.get('cache_key')
                if _ck:
                    with self.cache_lock:
                        self.cache[_ck] = _laya_result
                    self.schedule_cache_save()
                return request_id, _laya_result
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_rank_assignment_prompt(request, time_period_context, mod_context, llm_response_models.RankAssignmentResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            temp_rank = None
            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if response_data is not None:
                    if isinstance(response_data, dict):
                        temp_rank = response_data.get("chosen_rank")
                        if "chosen_rank" in response_data:
                            # Valid JSON with explicit key - accept the value (even if None)
                            chosen_rank = temp_rank
                            break
                    else:
                        failure_reason = f"LLM returned unexpected data type: {type(response_data)}"
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response"
            else:
                failure_reason = "LLM call returned no content"

            # Validation (only if we have a non-null value)
            if temp_rank is not None:
                try:
                    rank_int = int(temp_rank)
                except (ValueError, TypeError):
                    rank_int = None
                if rank_int in (1, 2, 3):
                    chosen_rank = rank_int
                    break
                failure_reason = f"LLM returned invalid rank '{temp_rank}' (must be an integer 1, 2, or 3)"
            elif not failure_reason and response_content:
                failure_reason = "LLM explicitly returned null for rank assignment"

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                current_delay = 1 * (2 ** attempt) + random.uniform(0, 1)
                await asyncio.sleep(current_delay)

        # Cache the result (even a null/failure) so identical future requests are skipped.
        result_data = {
            "chosen_rank": chosen_rank,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data

    @timed_function("get_levy_composition")
    async def get_levy_composition(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets a levy composition (specific units and percentages) for a single request from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        chosen_composition = None
        request_id = request['id']

        for attempt in range(MAX_RETRIES):
            prompt = self._build_levy_composition_prompt(request, time_period_context, mod_context, llm_response_models.LevyCompositionResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            temp_composition = None
            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if response_data is not None:
                    if isinstance(response_data, dict):
                        temp_composition = response_data.get("chosen_composition")
                        if "chosen_composition" in response_data:
                            chosen_composition = temp_composition
                            if chosen_composition is None:
                                break
                    else:
                        failure_reason = f"LLM returned unexpected data type: {type(response_data)}"
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response"
            else:
                failure_reason = "LLM call returned no content"

            # Validation
            if temp_composition is not None and isinstance(temp_composition, list):
                valid_composition = True
                total_percentage = 0
                validation_pool = set(request.get('validation_pool', []))

                for item in temp_composition:
                    unit_key = item.get('key')
                    percentage = item.get('percentage')
                    if not unit_key or unit_key not in validation_pool:
                        failure_reason = f"LLM suggested invalid unit key '{unit_key}'"
                        valid_composition = False
                        break
                    if not isinstance(percentage, int) or percentage < 0:
                        failure_reason = f"LLM suggested invalid percentage '{percentage}' for unit '{unit_key}'"
                        valid_composition = False
                        break
                    total_percentage += percentage

                if valid_composition and total_percentage != 100:
                    failure_reason = f"LLM suggested levy percentages sum to {total_percentage}, expected 100"
                    valid_composition = False

                if valid_composition:
                    chosen_composition = temp_composition
                    break
            elif not failure_reason and response_content:
                failure_reason = "LLM explicitly returned null for levy composition"

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                current_delay = 2 * (2 ** attempt) + random.uniform(0, 1)
                await asyncio.sleep(current_delay)

        result_data = {
            "chosen_composition": chosen_composition,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }

        cache_key = request.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data


    @timed_function("get_naval_roster")
    async def get_naval_roster(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets a naval roster for a single request from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        chosen_roster = None
        request_id = request['id']

        # --- Laya gate (plan jev §15.4 #12: naval roster, per-category choice) ---
        if self.use_laya and request.get('categorized_naval_pool'):
            from mapper_tools import laya_decision_adapter as _laya
            _decision = await _laya.decide_naval_roster(request, self)
            _pool = set(request.get('validation_pool', []))
            if (_decision is not None and _decision.route == "auto" and not _decision.abstain
                    and _decision.choice and all(s.get('naval_key') in _pool for s in _decision.choice)):
                _laya_result = {
                    "chosen_roster": _decision.choice,
                    "timestamp": datetime.datetime.utcnow().isoformat(),
                    "engine": "laya",
                }
                _ck = request.get('cache_key')
                if _ck:
                    with self.cache_lock:
                        self.cache[_ck] = _laya_result
                    self.schedule_cache_save()
                return request_id, _laya_result
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_naval_roster_prompt(request, time_period_context, mod_context, llm_response_models.NavalRosterResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            temp_roster = None
            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if response_data is not None:
                    if isinstance(response_data, dict):
                        temp_roster = response_data.get("chosen_roster")
                        # NEW LOGIC: If we successfully parsed JSON and it contains the key (even if None), break
                        if "chosen_roster" in response_data:
                            # Valid JSON with explicit key - accept the value (even if None)
                            chosen_roster = temp_roster
                            if chosen_roster is None:
                                break
                    else:
                        failure_reason = f"LLM returned unexpected data type: {type(response_data)}"
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response"
            else:
                failure_reason = "LLM call returned no content"

            # Validation (only if we have a non-null value)
            if temp_roster is not None and isinstance(temp_roster, list):
                valid_roster = True
                validation_pool = request.get('validation_pool', [])

                NAVAL_TYPES = ('warship_light', 'warship_medium', 'warship_heavy')
                type_percentage_sums = {}

                for ship in temp_roster:
                    if not isinstance(ship, dict) or 'naval_key' not in ship:
                        failure_reason = "Malformed ship object in roster"
                        valid_roster = False
                        break
                    ship_type = ship.get('type')
                    if ship_type not in NAVAL_TYPES:
                        failure_reason = f"LLM suggested invalid naval type '{ship_type}' (expected one of {', '.join(NAVAL_TYPES)})"
                        valid_roster = False
                        break
                    if ship['naval_key'] not in validation_pool:
                        failure_reason = f"LLM suggested invalid naval unit '{ship['naval_key']}'"
                        valid_roster = False
                        break
                    try:
                        percentage = int(ship.get('percentage'))
                    except (TypeError, ValueError):
                        failure_reason = f"LLM provided an invalid percentage '{ship.get('percentage')}' for ship '{ship['naval_key']}'"
                        valid_roster = False
                        break
                    if percentage < 0 or percentage > 100:
                        failure_reason = f"LLM provided an out-of-range percentage '{percentage}' for ship '{ship['naval_key']}'"
                        valid_roster = False
                        break
                    type_percentage_sums[ship_type] = type_percentage_sums.get(ship_type, 0) + percentage

                # Per-type percentage sums must each equal exactly 100 (Section 5.1).
                if valid_roster:
                    invalid_sums = {t: s for t, s in type_percentage_sums.items() if s != 100}
                    if invalid_sums:
                        failure_reason = f"LLM roster percentage sums per type must each equal 100, but got {invalid_sums}"
                        valid_roster = False
                if valid_roster:
                    chosen_roster = temp_roster
                    break
            elif not failure_reason and response_content: # If temp_roster is None but we had valid JSON
                failure_reason = "LLM explicitly returned null for naval roster"

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                current_delay = 2 * (2 ** attempt) + random.uniform(0, 1)
                await asyncio.sleep(current_delay)

        result_data = {
            "chosen_roster": chosen_roster,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }

        cache_key = request.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data

    def get_batch_mapping_updates(self, batch):
        """
        Gets mapping updates for a batch of new CK3 MAA types.
        """
        # This is a placeholder for the actual implementation.
        # In a real scenario, you would batch these requests.
        print("LLM mapping update feature is a placeholder.")
        return {}


    @timed_function("get_batch_unit_assignment")
    async def get_batch_unit_assignment(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets unit assignments for a batch of slots from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        req_id = request['id']
        result_data = {}

        # --- Laya gate (plan jev §15.4 #2: batch unit assignment, per-slot) ---
        if self.use_laya:
            from mapper_tools import laya_decision_adapter as _laya
            _laya_assignments = {}
            _remaining_slots = []
            for _slot in request.get('slots', []):
                _slot_id = _slot['slot_id']
                _slot_pool = request.get('candidate_pools', {}).get(_slot_id) or _slot.get('validation_pool') or []
                if not _slot_pool:
                    _remaining_slots.append(_slot)
                    continue
                _sub = dict(request)
                _sub['id'] = f"{req_id}|{_slot_id}"
                _sub['tag_name'] = _slot.get('tag_name')
                _sub['rank'] = _slot.get('rank')
                _sub['level'] = _slot.get('level')
                _sub['unit_role_description'] = _slot.get('description')
                _sub['validation_pool'] = _slot_pool
                _res = await self._laya_decide(_laya.decide_unit_replacement, _sub, _slot_pool, "chosen_unit")
                if _res is not None:
                    _laya_assignments[_slot_id] = _res["chosen_unit"]
                else:
                    _remaining_slots.append(_slot)
            if _laya_assignments and not _remaining_slots:
                return req_id, {
                    "assignments": _laya_assignments,
                    "timestamp": datetime.datetime.utcnow().isoformat(),
                    "status": "success",
                    "reason": "All slots handled by laya.",
                    "engine": "laya",
                }
            if _laya_assignments:
                request = dict(request)
                request['slots'] = _remaining_slots
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            result_data = {
                "assignments": {},
                "timestamp": datetime.datetime.utcnow().isoformat(),
                "status": "failure",
                "reason": "Unknown error during processing."
            }

            prompt = self._build_batch_unit_assignment_prompt(request, time_period_context, mod_context, llm_response_models.BatchUnitAssignmentResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            if not response_content:
                result_data["reason"] = "LLM call failed or returned no content."
            else:
                response_data = shared_utils.parse_llm_json_response(response_content, req_id, model_used=self.last_model_used)
                if isinstance(response_data, dict) and "assignments" in response_data:
                    assignments = response_data.get("assignments", {})
                    if isinstance(assignments, dict):
                        # Basic validation
                        valid_assignments = {}
                        all_valid = True
                        for slot_id, unit_key in assignments.items():
                            if unit_key is None or (unit_key in request['validation_pool']):
                                valid_assignments[slot_id] = unit_key
                            else:
                                all_valid = False
                                result_data["reason"] = f"LLM suggested invalid unit '{unit_key}' for slot '{slot_id}'."
                                break

                        if all_valid:
                            result_data["status"] = "success"
                            result_data["reason"] = "Successfully processed."
                            result_data["assignments"] = valid_assignments
                            break
                    else:
                        result_data["reason"] = "LLM 'assignments' key is not a dictionary."
                else:
                    result_data["reason"] = "Could not find or parse JSON block with 'assignments' key in LLM response."

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: Batch assignment failed for {req_id} on attempt {attempt + 1}{model_log}: {result_data['reason']}. Retrying...")
                await asyncio.sleep(2 * (2 ** attempt) + random.uniform(0, 1))

        return req_id, result_data

    @timed_function("get_maa_mapping")
    async def get_maa_mapping(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets a mapping for a new CK3 MAA type from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        result_data = {}
        request_id = request['id']

        # --- Laya gate (plan jev §15.4 #15: MAA mapping -> classification) ---
        _laya_result = await self._laya_decide(
            laya_decision_adapter.decide_maa_classification, request,
            {"generic", "thematic"}, "classification")
        if _laya_result is not None:
            return request_id, _laya_result
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_maa_mapping_prompt(request, time_period_context, mod_context, llm_response_models.MAAMappingResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if response_data is not None and isinstance(response_data, dict):
                    attila_class = response_data.get("attila_class")
                    attila_roles = response_data.get("attila_roles")
                    attila_max_category = response_data.get("attila_max_category")

                    # Basic validation
                    if (attila_class and isinstance(attila_roles, list) and attila_max_category and
                        attila_class in request['attila_classes'] and
                        all(role in request['attila_roles'] for role in attila_roles) and
                        attila_max_category in request['attila_max_categories']):

                        result_data = {
                            "attila_class": attila_class,
                            "attila_roles": attila_roles,
                            "attila_max_category": attila_max_category,
                            "timestamp": datetime.datetime.utcnow().isoformat()
                        }
                        cache_key = request.get('cache_key')
                        if cache_key:
                            with self.cache_lock:
                                self.cache[cache_key] = result_data
                            self.schedule_cache_save()
                        return request_id, result_data
                    else:
                        failure_reason = "LLM returned invalid or incomplete mapping data."
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response."
            else:
                failure_reason = "LLM call returned no content."

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                await asyncio.sleep(2 * (2 ** attempt) + random.uniform(0, 1))

        # If all retries fail, return None
        return request_id, None

    @timed_function("get_maa_classification")
    async def get_maa_classification(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets a classification for a new CK3 MAA type from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        result_data = {}
        request_id = request['id']

        # --- Laya gate (plan jev §15.4 #6: MAA classification, 2-option) ---
        _laya_result = await self._laya_decide(
            laya_decision_adapter.decide_maa_classification, request,
            {"generic", "thematic"}, "classification")
        if _laya_result is not None:
            return request_id, _laya_result
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_maa_classification_prompt(request, time_period_context, mod_context, llm_response_models.MAAClassificationResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if response_data is not None and isinstance(response_data, dict):
                    classification = response_data.get("classification")

                    if classification in ["generic", "thematic"]:
                        result_data = {
                            "classification": classification,
                            "timestamp": datetime.datetime.utcnow().isoformat()
                        }
                        cache_key = request.get('cache_key')
                        if cache_key:
                            with self.cache_lock:
                                self.cache[cache_key] = result_data
                            self.schedule_cache_save()
                        return request_id, result_data
                    else:
                        failure_reason = "LLM returned an invalid classification value."
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response."
            else:
                failure_reason = "LLM call returned no content."

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                await asyncio.sleep(2 * (2 ** attempt) + random.uniform(0, 1))

        # If all retries fail, return None
        return request_id, None

    @timed_function("get_multi_maa_classifications")
    async def get_multi_maa_classifications(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Classifies multiple CK3 MAA types as 'generic' or 'thematic' in a single LLM call.
        Retries ask only for the types not yet classified.
        Returns (request_id, {maa_type: "generic"|"thematic"}). Missing/invalid entries are omitted.
        """
        MAX_RETRIES = 2
        request_id = request['id']
        maa_types = request.get('maa_types', [])
        classifications = {}
        remaining_types = list(maa_types)

        # --- Laya gate (plan jev §15.4 #7: multi MAA classification, per-type) ---
        if self.use_laya:
            from mapper_tools import laya_decision_adapter as _laya
            for _mt in list(remaining_types):
                _sub = {'id': f"{request_id}|{_mt}", 'maa_type': _mt,
                        'ck3_internal_type': request.get('ck3_internal_type')}
                _res = await self._laya_decide(_laya.decide_maa_classification, _sub,
                                                {"generic", "thematic"}, "classification")
                if _res is not None:
                    classifications[_mt] = _res["classification"]
                    remaining_types.remove(_mt)
            if not remaining_types:
                return request_id, classifications
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            # Only ask for types not already classified in a previous attempt.
            attempt_request = {'id': request_id, 'maa_types': remaining_types}
            prompt = self._build_multi_maa_classification_prompt(attempt_request, time_period_context, mod_context, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            failure_reason = ""
            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                raw = None
                if isinstance(response_data, dict):
                    if "classifications" in response_data:
                        raw = response_data.get("classifications")
                    elif any(m in response_data for m in remaining_types):
                        raw = response_data  # Fallback: bare mapping of type -> classification
                if isinstance(raw, dict):
                    for maa_type in remaining_types:
                        value = raw.get(maa_type)
                        if value in ("generic", "thematic"):
                            classifications[maa_type] = value
                    missing = [m for m in remaining_types if m not in classifications]
                    if not missing:
                        break
                    failure_reason = f"LLM response missing/invalid classifications for: {', '.join(missing)}"
                    remaining_types = missing
                else:
                    failure_reason = "Could not find or parse JSON block with a 'classifications' mapping in LLM response."
            else:
                failure_reason = "LLM call returned no content."

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying missing types...")
                await asyncio.sleep(1 * (2 ** attempt) + random.uniform(0, 1))

        return request_id, classifications

    def _build_multi_maa_classification_prompt(self, request, time_period_context, mod_context, tools=None):
        """Builds a prompt classifying multiple CK3 MAA types in one call."""
        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to classify EACH of the following Crusader Kings 3 (CK3) Men-at-Arms (MAA) unit types as either 'generic' or 'thematic'.\n\n"
        )
        for maa_type in request.get('maa_types', []):
            prompt += f"- {maa_type}\n"
        prompt += f"\n**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += (
            "**Instructions:**\n"
            "1. Analyze each MAA name and its likely role based on the name.\n"
            "2. **Generic** units are common, standard military types found across many cultures (e.g., 'pikemen', 'archers', 'heavy_infantry', 'light_cavalry').\n"
            "3. **Thematic** units are culturally specific, unique, or exotic (e.g., 'war_elephants', 'cataphracts', 'huscarls', 'longbowmen', 'janissaries'). These often have strong cultural ties.\n"
            "4. Provide your answer in a single JSON block with the key 'classifications', mapping EACH listed MAA type exactly as written to either 'generic' or 'thematic'.\n"
            "5. You MUST include every listed type exactly once. Do not skip any, and do not add others.\n"
            "Example: {\"classifications\": {\"pikemen\": \"generic\", \"war_elephants\": \"thematic\"}}\n"
            "Your response must contain nothing but the JSON block.\n"
        )
        return prompt

    def _build_maa_classification_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a prompt for classifying a CK3 MAA type."""
        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to classify a Crusader Kings 3 (CK3) Men-at-Arms (MAA) unit type as either 'generic' or 'thematic'.\n\n"
        )
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += f"**CK3 MAA Definition Name:** {request['maa_type']}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += (
            "**Instructions:**\n"
            "1.  Analyze the MAA name and its likely role based on the name.\n"
            "2.  **Generic** units are common, standard military types found across many cultures (e.g., 'pikemen', 'archers', 'heavy_infantry', 'light_cavalry').\n"
            "3.  **Thematic** units are culturally specific, unique, or exotic (e.g., 'war_elephants', 'cataphracts', 'huscarls', 'longbowmen', 'janissaries'). These often have strong cultural ties.\n"
            "4.  Provide your answer in a single JSON block with the key 'classification'. The value must be either 'generic' or 'thematic'.\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Example for a common unit: {\"classification\": \"generic\"}\n"
        prompt += "Example for a unique unit: {\"classification\": \"thematic\"}\n"
        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    def _build_batch_unit_assignment_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a detailed prompt for a batch unit assignment request."""
        prompt = f"You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'. Your task is to select the best possible unit replacements for multiple empty slots in a faction's roster.\n\n"
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += f"**Faction:** {request.get('faction', 'N/A')}\n"
        prompt += f"**Subculture:** {request.get('subculture', 'N/A')}\n"
        if request.get('heritage'):
            prompt += f"**Heritage:** {request.get('heritage')}\n"
        if request.get('dominant_prefixes'):
            prompt += f"**Dominant Cultural Prefixes:** {', '.join(request.get('dominant_prefixes'))}\n"
        if request.get('prefix'):
            prompt += f"**Cultural Unit Prefix:** {request.get('prefix')}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += (
            shared_utils.UNIT_ROLE_DEFINITIONS
        )

        # --- Phase 4: dynamic few-shot examples from historically successful
        # assignments for THIS faction (set externally as llm_helper.few_shot_provider,
        # a callable faction_name -> list of example dicts). Off the hot path: the
        # provider is expected to read a cached in-memory structure.
        _few_shot_provider = getattr(self, 'few_shot_provider', None)
        if _few_shot_provider is not None:
            try:
                from mapper_tools import reflection_passes as _rp
                _examples = _few_shot_provider(request.get('faction_name', ''))
                _block = _rp.format_few_shot_block(_examples)
                if _block:
                    prompt += _block
            except Exception as _e:
                print(f"  -> WARNING: few-shot provider failed (non-fatal): {_e}")

        prompt += "**Slots to Fill:**\n"
        prompt += "You must provide a unit assignment for each of the following `slot_id`s. Use the role definitions above to guide your choices.\n"
        slots_to_fill = {s['slot_id']: s['description'] for s in request.get('slots', [])}
        prompt += f"```json\n{json.dumps(slots_to_fill, indent=2)}\n```\n\n"

        prompt += "**Candidate Unit Pools:**\n"
        prompt += "Use the correctly labeled pool for each slot. For MenAtArm, use the pool with the matching `slot_id`. For other roles, use the 'shared' pool.\n"

        pools = request.get('candidate_pools', {})
        for pool_name, unit_list in pools.items():
            prompt += f"\n--- Pool: '{pool_name}' ---\n"
            if unit_list:
                # Limit display to avoid excessive length, but the LLM knows all are available
                displayed_units = unit_list[:100]
                for unit in displayed_units:
                    tier = self.unit_to_tier_map.get(unit, 'N/A')
                    name = self.unit_to_screen_name_map.get(unit, 'N/A')
                    unit_class = self.unit_to_class_map.get(unit, 'N/A')
                    desc = self.unit_to_description_map.get(unit, '')
                    short_desc = (desc[:50] + '...') if len(desc) > 50 else desc
                    desc_text = f" | Desc: {short_desc}" if short_desc else ""
                    prompt += f"- {unit} (Tier: {tier}, Class: {unit_class}, Name: {name}{desc_text}{self._permitted_factions_text(unit)})\n"
                if len(unit_list) > 100:
                    prompt += f"... and {len(unit_list) - 100} more units in this pool.\n"
            else:
                prompt += "None\n"

        prompt += "\n**Instructions:**\n"
        prompt += "1. For each `slot_id` in the 'Slots to Fill' list, select the best unit from the appropriate candidate pool.\n"
        prompt += "2. **Prefix Guidance**: If a 'Cultural Unit Prefix' is provided, you MUST strongly prefer units that start with that prefix.\n"
        prompt += "3. **Quality Guidance**: Use the numerical `Tier` provided for each unit. Low numbers (e.g., Tier 1) are for levies/garrisons, while high numbers (e.g., Tier 3) are for generals/knights.\n"
        prompt += "4. Provide your answer in a single JSON block with the key 'assignments'. The value should be a dictionary mapping each `slot_id` to your chosen `unit_key`.\n"
        prompt += "5. IMPORTANT: Every `slot_id` from the request must be a key in your response.\n"
        prompt += "6. If no unit is suitable for a specific slot, use `null` as the value for that `slot_id`.\n"
        prompt += "Example Response:\n"
        prompt += "```json\n{\n  \"assignments\": {\n    \"General|1|\": \"att_rom_praeventores\",\n    \"MenAtArm|pikemen|\": \"att_rom_lanciarii_seniores\",\n    \"Levies|Melee Infantry|\": null\n  }\n}\n```\n"

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    def _build_maa_mapping_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a detailed prompt for a CK3 MAA to Attila mapping request."""
        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to map a new Crusader Kings 3 (CK3) Men-at-Arms (MAA) unit type to its equivalent {self._get_total_war_game_name()} attributes.\n\n"
        )
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += f"**CK3 MAA Definition Name:** {request['ck3_maa_definition']}\n"
        prompt += f"**CK3 Internal Type:** {request['ck3_internal_type']}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += "**Available Attila Unit Classes:**\n"
        prompt += f"```json\n{json.dumps(sorted(request['attila_classes']), indent=2)}\n```\n\n"

        prompt += "**Available Attila Unit Roles:**\n"
        prompt += f"```json\n{json.dumps(sorted(request['attila_roles']), indent=2)}\n```\n\n"

        prompt += "**Available Attila 'max' Categories:**\n"
        prompt += f"```json\n{json.dumps(sorted(request['attila_max_categories']), indent=2)}\n```\n\n"

        prompt += (
            "**Instructions:**\n"
            "1.  Analyze the CK3 MAA name and its internal type (e.g., 'heavy_infantry', 'skirmishers').\n"
            "2.  From the provided lists, select the single most appropriate 'attila_class', one or more 'attila_roles', and the single best 'attila_max_category'.\n"
            "3.  The 'attila_max_category' should correspond to the unit's general type (e.g., 'CAVALRY' for horse units, 'INFANTRY' for foot soldiers).\n"
            "4.  Provide your answer in a single JSON block with the keys 'attila_class', 'attila_roles', and 'attila_max_category'.\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Example: {\"attila_class\": \"inf_spr\", \"attila_roles\": [\"heavy_infantry\", \"spear_infantry\"], \"attila_max_category\": \"INFANTRY\"}\n"
        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    @timed_function("get_roster_review")
    async def get_roster_review(self, request, time_period_context, mod_context, unit_to_tier_map=None, review_config_choice=1, tools=None, tool_executor=None):
        """
        Gets a roster review for a single request from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        original_req_id = request['id']
        # Modify request ID for caching if in consensus mode. Do NOT mutate the
        # original request in place, or the id accumulates |r1|r2|r3... across
        # consensus rounds / outer passes.
        # Suffix the cache id/key whenever the requested reviewer tier actually
        # exists (any N, not just r2) so each reviewer keeps its own cache entry.
        tier_exists = review_config_choice == 1 or bool({
            2: self.review_llm_configs_2,
            3: self.review_llm_configs_3,
            4: self.review_llm_configs_4,
        }.get(review_config_choice))
        req_id = f"{original_req_id}|r{review_config_choice}" if tier_exists else original_req_id
        request_for_cache = dict(request)
        request_for_cache['id'] = req_id
        # Make the cache key reviewer-specific so each reviewer has its own
        # cache entry. Without this, all reviewers share one cache_key and
        # reviewer 2/3 would return reviewer 1's cached result, breaking
        # independent consensus.
        if request_for_cache.get('cache_key'):
            request_for_cache['cache_key'] = f"{request_for_cache['cache_key']}|r{review_config_choice}"

        result_data = {}

        # Retry rounds bypass the cache read: the orchestrator attaches
        # retry_context (reviewer suggestions / previous errors) only on
        # re-queues, and the cache key does not include retry_context, so a
        # cache hit here would silently return the round-1 answer and the
        # feedback prompt would never reach the LLM (the no-op-retry bug).
        # The final cache write below still runs, so latest answer wins.
        is_retry_round = 'retry_context' in request
        if is_retry_round:
            print(f"  -> Retry round for '{req_id}': bypassing cache to re-query with feedback.")
        else:
            # Check cache first using the modified key
            cached_results, uncached_requests, cache_modified = self.filter_requests_against_cache([request_for_cache])
            if cache_modified:
                self.schedule_cache_save()

            if cached_results:
                print(f"  -> Found valid cached result for review request '{req_id}'.")
                return original_req_id, cached_results[req_id]

        # Invalid suggestions collected by a failed attempt, fed into the next
        # attempt's prompt via retry_context. Without this the retry re-sends an
        # identical prompt, which at low temperature reproduces the same errors.
        previous_invalid = None

        for attempt in range(MAX_RETRIES):
            # Initialize result_data with a default failure state for each attempt
            result_data = {
                "corrections": [],
                "timestamp": datetime.datetime.utcnow().isoformat(),
                "status": "failure",
                "reason": "Unknown error during processing.",
                "invalid_suggestions": []
            }

            tools = request.get('tools')
            prompt_request = request
            if previous_invalid:
                # Feed the previous attempt's invalid suggestions back into the
                # prompt. Shallow copy: `request` is shared with the orchestrator
                # (and sibling reviewers), so the feedback must not leak into it.
                # MERGE with any orchestrator-provided retry_context (reviewer
                # suggestions) instead of clobbering it: the consensus prompt
                # block needs those suggestions on internal retries too.
                prompt_request = dict(request)
                prompt_request['retry_context'] = {**request.get('retry_context', {}), 'previous_errors': previous_invalid}
            prompt = self._build_roster_review_prompt(prompt_request, time_period_context, mod_context, llm_response_models.RosterReviewResponse, unit_to_tier_map=unit_to_tier_map, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, use_review_config=True,
                                                               review_config_choice=review_config_choice, tools=tools,
                                                               tool_executor=tool_executor)

            if not response_content:
                result_data["reason"] = "LLM call failed or returned no content."
            else:
                response_data = shared_utils.parse_llm_json_response(response_content, req_id, model_used=self.last_model_used)
                raw = None
                if isinstance(response_data, dict):
                    if "corrections" in response_data:
                        raw = response_data.get("corrections")
                    else:
                        for alt_key in ("results", "data", "review", "changes"):
                            if isinstance(response_data.get(alt_key), list):
                                raw = response_data[alt_key]
                                break
                elif isinstance(response_data, list):
                    raw = response_data

                if raw is not None and isinstance(raw, list):
                    corrections = raw

                    # Basic validation of corrections
                    valid_corrections = []
                    invalid_suggestions_list = []
                    has_invalid_suggestion = False

                    # NEW: Cultural prefix signature for validating replacement suggestions
                    # (prevents swapping one foreign unit for another from a polluted pool).
                    cultural_prefixes = set(request.get('cultural_prefixes') or [])
                    _thematic_types = set(request.get('thematic_maa_types', []) or [])
                    # NEW: Expected {self._get_total_war_game_name()} classes per MAA type (for class validation).
                    maa_type_classes = request.get('maa_type_classes') or {}

                    if isinstance(corrections, list):
                        for item in corrections:
                            if isinstance(item, dict) and 'tag' in item and 'identifier' in item and 'current_unit' in item and 'suggested_unit' in item:
                                suggested_unit = item['suggested_unit']
                                tag = item['tag']

                                # --- NEW: Validate that suggested_unit is not null or empty ---
                                if not suggested_unit:
                                    has_invalid_suggestion = True
                                    invalid_suggestions_list.append({
                                        'tag': tag, 'identifier': item['identifier'], 'current_unit': item['current_unit'],
                                        'suggested_unit': suggested_unit, 'error': "LLM correction provided a null or empty 'suggested_unit'."
                                    })
                                    continue
                                # --- END NEW ---

                                # NEW: Validate 'type' for MenAtArm
                                if tag == 'MenAtArm' and 'type' not in item:
                                    # Try to recover the type from the original request
                                    original_maa_item = None
                                    req_identifier = item.get('identifier')
                                    if req_identifier and 'MenAtArm' in request.get('roster', {}):
                                        for maa_item in request['roster']['MenAtArm']:
                                            if maa_item.get('identifier') == req_identifier:
                                                original_maa_item = maa_item
                                                break

                                    if original_maa_item and 'type' in original_maa_item:
                                        item['type'] = original_maa_item['type']
                                        req_id_str = req_identifier.get('__review_id__') if isinstance(req_identifier, dict) else req_identifier
                                        print(f"  -> INFO: Recovered missing 'type' ('{item['type']}') for MenAtArm correction on review_id {req_id_str}.")
                                    else:
                                        has_invalid_suggestion = True
                                        invalid_suggestions_list.append({
                                            'tag': tag, 'identifier': item['identifier'], 'current_unit': item['current_unit'],
                                            'suggested_unit': suggested_unit, 'error': "Correction for MenAtArm is missing the required 'type' field and it could not be recovered."
                                        })
                                        continue

                                # --- NEW: Self-Correction Fuzzy Matching ---
                                corrected_unit = suggested_unit
                                is_generic_tag = tag in ['General', 'Knights', 'Levies', 'Garrison']
                                strictly_cultural_tag = tag in ['Levies', 'Garrison']
                                local_pool = set(request.get('local_unit_pool', []))
                                strictly_cultural_pool = set()
                                if len(request.get('tiered_pools', [])) > 0: strictly_cultural_pool.update(request['tiered_pools'][0])
                                if len(request.get('tiered_pools', [])) > 1: strictly_cultural_pool.update(request['tiered_pools'][1])

                                validation_pool_for_tag = strictly_cultural_pool if strictly_cultural_tag else local_pool

                                if suggested_unit not in self.all_units:
                                    # Fuzzy match against the entire unit pool
                                    match, score = shared_utils.find_best_fuzzy_match(suggested_unit, self.all_units, threshold=0.9)
                                    if match:
                                        print(f"  -> SELF-CORRECTION [{self.last_model_used or 'unknown'}]: LLM suggested non-existent unit '{suggested_unit}'. Fuzzy matched to '{match}' (score: {score:.2f}).")
                                        corrected_unit = match
                                    else:
                                        has_invalid_suggestion = True
                                        invalid_suggestions_list.append({
                                            'tag': tag, 'identifier': item['identifier'], 'current_unit': item['current_unit'],
                                            'suggested_unit': suggested_unit, 'error': 'Unit does not exist and could not be fuzzy matched.'
                                        })
                                        continue

                                if corrected_unit in self.excluded_units_set:
                                    has_invalid_suggestion = True
                                    invalid_suggestions_list.append({
                                        'tag': tag, 'identifier': item['identifier'], 'current_unit': item['current_unit'],
                                        'suggested_unit': corrected_unit, 'error': 'Unit is globally excluded.'
                                    })
                                    continue

                                # --- NEW: Faction JSON exclusion validation (review-pipeline parity) ---
                                # Rejects suggestions present in the request's tag-applicable JSON
                                # exclusion set (core tags / non-thematic MAA; thematic exempt). This
                                # mainly catches fuzzy-match self-corrections landing on banned units,
                                # since the pools themselves are pre-filtered by the orchestrator.
                                _json_core_banned = request.get('json_excluded_units_core') or []
                                _json_maa_banned = request.get('json_excluded_units_maa') or {}
                                _is_thematic_maa = tag == 'MenAtArm' and item.get('type') in _thematic_types
                                if not _is_thematic_maa:
                                    if tag == 'MenAtArm':
                                        _json_banned_set = _json_maa_banned.get(item.get('type'), [])
                                    else:
                                        _json_banned_set = _json_core_banned
                                    if _json_banned_set and corrected_unit in _json_banned_set:
                                        has_invalid_suggestion = True
                                        invalid_suggestions_list.append({
                                            'tag': tag, 'identifier': item['identifier'], 'current_unit': item['current_unit'],
                                            'suggested_unit': corrected_unit, 'error': 'Unit is banned by faction JSON exclusion config (never suggest list).'
                                        })
                                        continue

                                if is_generic_tag and corrected_unit not in validation_pool_for_tag:
                                    # Try to fuzzy match against the correct pool
                                    match, score = shared_utils.find_best_fuzzy_match(corrected_unit, validation_pool_for_tag, threshold=0.9)
                                    if match:
                                        print(f"  -> SELF-CORRECTION [{self.last_model_used or 'unknown'}]: LLM suggested unit '{corrected_unit}' outside of its role's pool. Fuzzy matched to '{match}' within the correct pool.")
                                        corrected_unit = match
                                    else:
                                        has_invalid_suggestion = True
                                        invalid_suggestions_list.append({
                                            'tag': tag, 'identifier': item['identifier'], 'current_unit': item['current_unit'],
                                            'suggested_unit': corrected_unit, 'error': f"Unit is not in the faction's required pool for a '{tag}' role and could not be fuzzy matched."
                                        })
                                        continue

                                # --- NEW: Cultural prefix validation for General/Knights and non-thematic MenAtArm ---
                                # Rejects replacement suggestions that would swap one foreign unit for another
                                # (e.g. BRIT_marca -> cha_mus_berber_jinetes in a Norse faction).
                                _is_thematic_maa = tag == 'MenAtArm' and item.get('type') in _thematic_types
                                if cultural_prefixes and tag in ['General', 'Knights', 'MenAtArm'] and not _is_thematic_maa:
                                    if not shared_utils.is_unit_prefix_acceptable(corrected_unit, cultural_prefixes):
                                        prefixed_pool = {u for u in validation_pool_for_tag if shared_utils.is_unit_prefix_acceptable(u, cultural_prefixes)}
                                        match, score = shared_utils.find_best_fuzzy_match(corrected_unit, prefixed_pool, threshold=0.9)
                                        if match:
                                            print(f"  -> SELF-CORRECTION [{self.last_model_used or 'unknown'}]: LLM suggested unit '{corrected_unit}' with a foreign cultural prefix. Fuzzy matched to '{match}' within the culturally prefixed pool.")
                                            corrected_unit = match
                                        else:
                                            has_invalid_suggestion = True
                                            invalid_suggestions_list.append({
                                                'tag': tag, 'identifier': item['identifier'], 'current_unit': item['current_unit'],
                                                'suggested_unit': corrected_unit, 'error': "Suggested unit's key prefix does not match the faction's cultural prefix distribution, and no culturally prefixed alternative could be fuzzy matched."
                                            })
                                            continue

                                # --- NEW: Class validation for non-thematic MenAtArm ---
                                # Rejects replacements whose Attila class does not fit the
                                # MAA type (e.g. cavalry suggested for a 'heavy_infantry' slot).
                                if tag == 'MenAtArm' and not _is_thematic_maa:
                                    expected_classes = maa_type_classes.get(item.get('type'))
                                    suggested_class = self.unit_to_class_map.get(corrected_unit)
                                    if expected_classes and suggested_class and suggested_class not in expected_classes:
                                        # Two-tier gating: try exact-class fuzzy rematch first; if that fails,
                                        # accept same-category different-class (cav_mel vs cav_shk is fine).
                                        # Only CROSS-category (cavalry vs infantry vs artillery vs elephant vs
                                        # commander) is a hard reject.
                                        class_pool = {u for u in validation_pool_for_tag if self.unit_to_class_map.get(u) in expected_classes}
                                        match, score = shared_utils.find_best_fuzzy_match(corrected_unit, class_pool, threshold=0.9)
                                        if match:
                                            print(f"  -> SELF-CORRECTION [{self.last_model_used or 'unknown'}]: LLM suggested unit '{corrected_unit}' (class '{suggested_class}') for MenAtArm type '{item.get('type')}'. Fuzzy matched to '{match}' with a fitting class.")
                                            corrected_unit = match
                                        else:
                                            suggested_category = shared_utils.get_class_category(suggested_class)
                                            expected_categories = {shared_utils.get_class_category(c) for c in expected_classes}
                                            if suggested_category in expected_categories:
                                                print(f"  -> Class category match [{self.last_model_used or 'unknown'}]: '{corrected_unit}' (class '{suggested_class}') accepted for MenAtArm type '{item.get('type')}' (same category as expected: {', '.join(expected_classes)}).")
                                            else:
                                                has_invalid_suggestion = True
                                                invalid_suggestions_list.append({
                                                    'tag': tag, 'identifier': item['identifier'], 'current_unit': item['current_unit'],
                                                    'suggested_unit': corrected_unit, 'error': f"Suggested unit's class '{suggested_class}' does not fit MenAtArm type '{item.get('type')}' (expected one of: {', '.join(expected_classes)})."
                                                })
                                                continue

                                # If correction was made, update the item
                                item['suggested_unit'] = corrected_unit
                                valid_corrections.append(item)
                            else:
                                has_invalid_suggestion = True
                                if isinstance(item, dict):
                                    invalid_suggestions_list.append({
                                        'tag': item.get('tag', 'N/A'), 'identifier': item.get('identifier', {}),
                                        'current_unit': item.get('current_unit', 'N/A'), 'suggested_unit': item.get('suggested_unit', 'N/A'),
                                        'error': f'Malformed correction item: {item}'
                                    })
                                else:
                                    invalid_suggestions_list.append({
                                        'tag': 'N/A', 'identifier': {},
                                        'current_unit': 'N/A', 'suggested_unit': 'N/A',
                                        'error': f'Correction item is not a dictionary: {item}'
                                    })

                        if has_invalid_suggestion and not valid_corrections:
                            # All-or-nothing failure: nothing usable survived -> retry with feedback.
                            result_data["reason"] = "LLM suggested one or more invalid units or provided malformed correction items."
                            result_data["invalid_suggestions"] = invalid_suggestions_list
                            # Remember this attempt's errors so the next attempt's
                            # prompt carries them (see retry_context below).
                            previous_invalid = invalid_suggestions_list
                            # Log every rejection, so a reviewer later excluded from
                            # consensus ("review ... was invalid") is diagnosable here
                            # rather than only by re-running the model.
                            print(f"  -> Reviewer {review_config_choice} for faction '{request.get('faction', 'N/A')}': rejected {len(invalid_suggestions_list)} suggestion(s), kept {len(valid_corrections)} valid one(s).")
                            for inv in invalid_suggestions_list:
                                print(f"       - REJECTED tag={inv.get('tag')} current='{inv.get('current_unit')}' suggested='{inv.get('suggested_unit')}': {inv.get('error')}")
                        else:
                            # Partial survival: keep valid corrections even when some items were
                            # invalid. One bad suggestion must not discard the whole response.
                            result_data["status"] = "success"
                            result_data["reason"] = "Successfully processed."
                            result_data["corrections"] = valid_corrections
                            if has_invalid_suggestion:
                                result_data["invalid_suggestions"] = invalid_suggestions_list
                                print(f"  -> Reviewer {review_config_choice} for faction '{request.get('faction', 'N/A')}': rejected {len(invalid_suggestions_list)} suggestion(s), kept {len(valid_corrections)} valid one(s).")
                                for inv in invalid_suggestions_list:
                                    print(f"       - REJECTED tag={inv.get('tag')} current='{inv.get('current_unit')}' suggested='{inv.get('suggested_unit')}': {inv.get('error')}")
                            # Log what this reviewer actually proposed, so the consensus
                            # stage's agreed-upon corrections can be traced to a source.
                            if valid_corrections:
                                print(f"  -> Reviewer {review_config_choice} for faction '{request.get('faction', 'N/A')}': proposed {len(valid_corrections)} correction(s):")
                                for corr in valid_corrections:
                                    corr_type = f" type={corr.get('type')}" if corr.get('type') else ""
                                    # PROPOSED = validated suggestion that PASSED all checks; the reason
                                    # describes the CURRENT unit being replaced, not the suggestion.
                                    print(f"       - PROPOSED tag={corr.get('tag')}{corr_type}: replace '{corr.get('current_unit')}' with '{corr.get('suggested_unit')}' (reason: {corr.get('reason', 'no reason given')})")
                            else:
                                print(f"  -> Reviewer {review_config_choice} for faction '{request.get('faction', 'N/A')}': no corrections proposed.")
                            break # Success, exit retry loop
                else:
                    if raw is not None:
                        result_data["reason"] = "LLM response 'corrections' value is not a list."
                    elif response_data is not None:
                        result_data["reason"] = f"LLM returned unexpected data type or missing key: {type(response_data)}"
                    else:
                        result_data["reason"] = "Could not find or parse JSON block in LLM review response."

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: Roster review failed for {req_id} on attempt {attempt + 1}{model_log}: {result_data['reason']}. Retrying...")
                current_delay = 2 * (2 ** attempt) + random.uniform(0, 1)
                await asyncio.sleep(current_delay)

        # All attempts are exhausted and still no usable answer: log why, naming each
        # distinct rejection reason, so the orchestrator's "review ... was invalid"
        # consensus log is not a dead end.
        if result_data.get("status") != "success":
            print(f"  -> Reviewer {review_config_choice} for faction '{request.get('faction', 'N/A')}' produced NO valid corrections after {MAX_RETRIES} attempt(s): {result_data.get('reason')}")
            for reason in sorted({inv.get('error', 'unknown') for inv in result_data.get('invalid_suggestions', [])}):
                print(f"       - because: {reason}")

        # Cache the final result, whether success or failure. Use the
        # reviewer-suffixed key (request_for_cache) so the write matches the
        # read: the read path looks up 'cache_key|r{N}', so writing the bare
        # key would make every review cache entry unfindable (all re-queries).
        cache_key = request_for_cache.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return original_req_id, result_data

    @timed_function("get_culture_review")
    async def get_culture_review(self, request, time_period_context, mod_context, review_config_choice=1, tools=None, tool_executor=None):
        """
        Gets a culture-to-faction assignment review for a single request from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        original_req_id = request['id']
        # Modify request ID for caching if in consensus mode. Do NOT mutate the
        # original request in place, or the id accumulates |r1|r2|r3... across
        # consensus rounds / outer passes.
        # Suffix the cache id/key whenever the requested reviewer tier actually
        # exists (any N, not just r2) so each reviewer keeps its own cache entry.
        tier_exists = review_config_choice == 1 or bool({
            2: self.review_llm_configs_2,
            3: self.review_llm_configs_3,
            4: self.review_llm_configs_4,
        }.get(review_config_choice))
        req_id = f"{original_req_id}|r{review_config_choice}" if tier_exists else original_req_id
        request_for_cache = dict(request)
        request_for_cache['id'] = req_id
        # Make the cache key reviewer-specific so each reviewer has its own
        # cache entry. Without this, all reviewers share one cache_key and
        # reviewer 2/3 would return reviewer 1's cached result, breaking
        # independent consensus.
        if request_for_cache.get('cache_key'):
            request_for_cache['cache_key'] = f"{request_for_cache['cache_key']}|r{review_config_choice}"

        result_data = {}

        # Retry rounds bypass the cache read: the orchestrator attaches
        # retry_context (reviewer suggestions) only on re-queues, and the cache
        # key does not include retry_context, so a cache hit here would silently
        # return the round-1 answer and the feedback prompt would never reach
        # the LLM (the no-op-retry bug). The final cache write still runs.
        is_retry_round = 'retry_context' in request
        if is_retry_round:
            print(f"  -> Retry round for '{req_id}': bypassing cache to re-query with feedback.")
        else:
            # Check cache first using the modified key
            cached_results, _, cache_modified = self.filter_requests_against_cache([request_for_cache])
            if cache_modified:
                self.schedule_cache_save()

            if cached_results:
                print(f"  -> Found valid cached result for culture review request '{req_id}'.")
                return original_req_id, cached_results[req_id]

        for attempt in range(MAX_RETRIES):
            result_data = {
                "corrections": [],
                "timestamp": datetime.datetime.utcnow().isoformat(),
                "status": "failure",
                "reason": "Unknown error during processing."
            }

            prompt = self._build_culture_review_prompt(request, time_period_context, mod_context, llm_response_models.CultureReviewResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, use_review_config=True,
                                                               review_config_choice=review_config_choice, tools=tools,
                                                               tool_executor=tool_executor)

            if not response_content:
                result_data["reason"] = "LLM call failed or returned no content."
            else:
                response_data = shared_utils.parse_llm_json_response(response_content, req_id, model_used=self.last_model_used)
                raw = None
                if isinstance(response_data, dict):
                    if "corrections" in response_data:
                        raw = response_data.get("corrections")
                    else:
                        for alt_key in ("results", "data", "review", "changes"):
                            if isinstance(response_data.get(alt_key), list):
                                raw = response_data[alt_key]
                                break
                elif isinstance(response_data, list):
                    raw = response_data

                if raw is not None and isinstance(raw, list):
                    corrections = raw
                    # Basic validation and self-correction of corrections
                    valid_corrections = []
                    has_invalid_suggestion = False
                    faction_pool = set(request.get('faction_pool', []))

                    for item in corrections:
                        if not isinstance(item, dict) or 'heritage_name' not in item or 'current_faction' not in item or 'suggested_faction' not in item:
                            has_invalid_suggestion = True
                            result_data["reason"] = f"LLM provided malformed correction item: {item}"
                            continue  # Partial survival: skip the bad item, keep the rest

                        suggested_faction = item['suggested_faction']
                        if suggested_faction not in faction_pool:
                            match, score = shared_utils.find_best_fuzzy_match(suggested_faction, faction_pool, threshold=0.9)
                            if match:
                                print(f"  -> SELF-CORRECTION [{self.last_model_used or 'unknown'}]: LLM suggested invalid faction '{suggested_faction}'. Fuzzy matched to '{match}' (score: {score:.2f}).")
                                item['suggested_faction'] = match
                            else:
                                has_invalid_suggestion = True
                                result_data["reason"] = f"LLM suggested invalid faction '{suggested_faction}' that could not be fuzzy matched."
                                continue  # Partial survival: skip the bad item, keep the rest

                        valid_corrections.append(item)

                    if not has_invalid_suggestion or valid_corrections:
                        # Partial survival: keep valid corrections even when some items were
                        # invalid. One bad suggestion must not discard the whole response.
                        result_data["status"] = "success"
                        result_data["reason"] = "Successfully processed."
                        result_data["corrections"] = valid_corrections
                        break # Success

                elif raw is not None:
                    result_data["reason"] = "LLM response 'corrections' value is not a list."
                else:
                    result_data["reason"] = "Could not find or parse JSON block with a 'corrections' list in LLM review response."

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: Culture review failed for {req_id} on attempt {attempt + 1}{model_log}: {result_data['reason']}. Retrying...")
                await asyncio.sleep(2 * (2 ** attempt) + random.uniform(0, 1))

        # Cache the final result, whether success or failure. Use the
        # reviewer-suffixed key (request_for_cache) so the write matches the
        # read: the read path looks up 'cache_key|r{N}', so writing the bare
        # key would make every review cache entry unfindable (all re-queries).
        cache_key = request_for_cache.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return original_req_id, result_data


    def _build_culture_review_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a detailed prompt for a batched culture-faction review request.

        Static content (role, rules, output schema) is emitted FIRST and variable
        data (assignments, faction pool, retry feedback) LAST, so provider-side
        prefix/prompt caching can hit on the shared preamble across requests.
        """
        # Support both the batched shape ('heritage_items') and the legacy single
        # shape ('assignments') so older cached requests still render.
        if 'heritage_items' in request:
            assignments = request['heritage_items']
        else:
            assignments = request.get('assignments', [])
        faction_pool = request['faction_pool']

        # --- Static preamble (cache-friendly) ---
        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'. "
            "Your task is to review a list of Crusader Kings 3 (CK3) culture-to-{self._get_total_war_game_name()} faction assignments for thematic and cultural consistency.\n\n"
        )

        prompt += (
            """**Review Rules:**
1.  **Analyze each heritage and culture.** The assigned {self._get_total_war_game_name()} faction should be the closest possible cultural and thematic match.
2.  **Heritage Faction:** The `heritage_faction` should represent the most common or dominant culture within that heritage.
3.  **Culture Faction:** The `faction` for each culture should be a good match for that specific culture. It can be the same as the heritage faction or a more specific one if available.
4.  **Consistency:** Factions should be consistent. For example, all Norse cultures should generally be assigned to Viking/Norse factions, not Greek factions.
5.  **Do Not Change Correct Assignments:** If an assignment is already correct, do not suggest a change for it.

**Output Format (STRICT):**
- Do NOT call any tools. You already have all the information you need in this prompt.
- Respond with ONLY a single JSON object. No prose, no markdown fences, no explanation.
- The object MUST contain exactly one top-level key: `corrections`, which is a list of objects.
- Each object in the list represents one assignment that needs to be changed and must have the following keys:
  - `heritage_name`: The name of the heritage containing the item to change.
  - `culture_name`: (Optional) The name of the specific culture to change. If omitted, you are changing the `heritage_faction`.
  - `current_faction`: The faction currently assigned.
  - `suggested_faction`: The new, correct faction name from the 'Available Attila Factions' list.
  - `reason`: A brief explanation for the change.

Example for changing a heritage faction:
`{"heritage_name": "byzantine_heritage", "current_faction": "att_fact_franks", "suggested_faction": "att_fact_ere", "reason": "Franks are not culturally appropriate for Byzantine heritage."}`

Example for changing a specific culture's faction:
`{"heritage_name": "west_germanic_heritage", "culture_name": "saxon", "current_faction": "att_fact_goths", "suggested_faction": "att_fact_saxons", "reason": "A more specific Saxon faction is available."}`

If no corrections are needed, provide an empty list: `{\"corrections\": []}`.
"""
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema)}\n```\n"

        prompt += f"\n**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"

        # R15: Anthropic prompt-caching breakpoint — the static preamble above is
        # identical across all group requests in a run, so providers that cache prefixes
        # pay for it once. `_maybe_apply_prompt_caching` splits here for Anthropic models.
        prompt += PROMPT_CACHE_BREAK

        # --- Variable data (last, so the static prefix above can be cached) ---
        # Consensus feedback: only the disputed items are re-embedded (not the
        # full faction pool) to keep retry prompts small.
        if 'retry_context' in request:
            prompt += "**Feedback on Previous Round:**\n"
            prompt += "You are in a consensus loop with another model. You disagreed on the last round. Please review both sets of suggestions and try to reach a consensus.\n"

            r1_suggestions = request['retry_context'].get('reviewer1_suggestions', [])
            r2_suggestions = request['retry_context'].get('reviewer2_suggestions', [])

            prompt += "\n**Reviewer 1's Suggestions:**\n"
            prompt += f"```json\n{json.dumps(r1_suggestions)}\n```\n"

            prompt += "\n**Reviewer 2's Suggestions:**\n"
            prompt += f"```json\n{json.dumps(r2_suggestions)}\n```\n"

            prompt += "Your goal is to produce a list of corrections that you both can agree on. Re-evaluate your positions based on the other model's suggestions.\n\n"

        prompt += "**Assignments to Review:**\n"
        prompt += "The assignments are provided as a JSON list. Each entry is a CK3 heritage with its member cultures and their assigned {self._get_total_war_game_name()} factions.\n"
        prompt += f"```json\n{json.dumps(assignments)}\n```\n\n"

        prompt += "**List of All Available Attila Factions:**\n"
        # Cap the pool to keep the prompt small; the full pool is rarely needed.
        # Quality guard (R14): ALWAYS include the heritages' current factions (and any
        # semantic prioritized candidates) so the LLM can never be told to pick from a
        # list that hides the correct alternative faction. Then fill up to the cap with a
        # DETERMINISTIC stride sample of the sorted pool — the pool section then renders
        # identically across all group requests in a run, so provider prompt caching
        # pays for it once instead of per group (random.sample would differ per call).
        MAX_FACTIONS_TO_SEND = 100
        must_include = set()
        for item in assignments:
            if isinstance(item, dict):
                hf = item.get('heritage_faction')
                if hf:
                    must_include.add(hf)
                for c in (item.get('cultures') or []):
                    if isinstance(c, dict) and c.get('faction'):
                        must_include.add(c['faction'])
        for cand in (request.get('prioritized_candidates') or []):
            if isinstance(cand, list):
                must_include.update(cand)
            elif isinstance(cand, str):
                must_include.add(cand)
        must_include &= set(faction_pool)

        if len(faction_pool) > MAX_FACTIONS_TO_SEND:
            sorted_pool = sorted(faction_pool)
            stride = max(1, len(sorted_pool) // MAX_FACTIONS_TO_SEND)
            sampled_factions = sorted_pool[::stride][:MAX_FACTIONS_TO_SEND]
            sampled_factions = sorted(set(sampled_factions) | must_include)
            prompt += f"(Showing {len(sampled_factions)} of {len(faction_pool)} total factions: a deterministic sample plus every currently assigned faction)\n"
            prompt += f"```json\n{json.dumps(sampled_factions)}\n```\n\n"
        else:
            prompt += f"```json\n{json.dumps(sorted(faction_pool))}\n```\n\n"

        return prompt


    def _build_review_judge_prompt(self, request, time_period_context, mod_context):
        """Builds the tournament judge prompt comparing two candidate correction lists.

        Static preamble (judge role, comparison rules, strict output format) is
        emitted FIRST so provider-side prompt caching can hit on the shared prefix;
        the variable section (task context + both candidates) follows PROMPT_CACHE_BREAK.
        """
        # --- Static preamble (cache-friendly) ---
        prompt = (
            "You are an impartial JUDGE for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Two independent reviewer models were each asked to review the same roster/culture assignments "
            "and propose corrections. Your task is to compare their two candidate correction lists and "
            "decide which candidate is better.\n\n"
            "**Comparison Rules:**\n"
            "1.  Prefer the candidate that correctly resolves the flagged problems (e.g., units listed under "
            "'KNOWN BAD UNITS', role/class mismatches, cultural/geographical mismatches).\n"
            "2.  Fewer WRONG changes beats more changes. A candidate that proposes many risky or unnecessary "
            "changes is worse than one that proposes only clearly-correct changes.\n"
            "3.  Empty-vs-nonempty pairs are pre-resolved upstream, so an empty candidate list ('no changes "
            "proposed') should not normally appear. If one does, prefer the non-empty candidate unless its "
            "corrections are clearly wrong or unnecessary.\n"
            "4.  Judge the substance of the corrections (are the suggested units/factions appropriate?), not "
            "the wording of the reasons.\n"
            "5.  If both candidates are equally good (or equally bad), answer 'tie'.\n\n"
            "**Output Format (STRICT):**\n"
            "- Respond with ONLY a single JSON object. No prose, no markdown fences, no explanation.\n"
            "- The object MUST have exactly two keys: \"winner\" and \"reason\".\n"
            "- \"winner\" MUST be exactly one of: \"A\", \"B\", or \"tie\".\n"
            "- \"reason\" is a brief one-sentence explanation of your decision.\n"
            "Correct response shape: {\"winner\": \"A\", \"reason\": "
            "\"Candidate A correctly fixes the cultural mismatch; B misses it.\"}\n\n"
        )
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n"
        prompt += PROMPT_CACHE_BREAK

        # --- Variable section ---
        task_context = request.get('judge_task_context') or 'Review of faction roster / culture assignments.'
        prompt += f"**Task Context:** {task_context}\n\n"

        candidate_a = request.get('candidate_a') or []
        candidate_b = request.get('candidate_b') or []
        label_a = request.get('candidate_a_label') or 'Reviewer A'
        label_b = request.get('candidate_b_label') or 'Reviewer B'

        prompt += f"**Candidate A (from {label_a}) corrections:**\n"
        prompt += f"```json\n{json.dumps(candidate_a, indent=2)}\n```\n\n"
        prompt += f"**Candidate B (from {label_b}) corrections:**\n"
        prompt += f"```json\n{json.dumps(candidate_b, indent=2)}\n```\n\n"
        prompt += "Which candidate is better? Respond with the strict JSON object described above.\n"
        return prompt

    @timed_function("get_review_judgement")
    async def get_review_judgement(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Asks the judge LLM to pick the better of two candidate correction lists.
        Returns a tuple of (request_id, result_data) where result_data contains
        'winner' ('A' | 'B' | 'tie' | None) and 'reason'. None winner = judge failed.
        """
        MAX_RETRIES = 2
        request_id = request['id']
        winner = None
        reason = ""

        # Cache-first: judge requests are content-hashed including both candidates.
        cache_key = request.get('cache_key')
        if cache_key and not self.force_refresh:
            with self.cache_lock:
                cached_entry = self.cache.get(cache_key)
            if cached_entry is not None:
                print(f"  -> Found valid cached result for judge request '{request_id}'.")
                return request_id, cached_entry

        for attempt in range(MAX_RETRIES):
            failure_reason = ""
            prompt = self._build_review_judge_prompt(request, time_period_context, mod_context)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor,
                                                               use_judge_config=True)

            if not response_content:
                failure_reason = "LLM call failed or returned no content."
            else:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if isinstance(response_data, dict):
                    temp_winner = response_data.get("winner")
                    if temp_winner in ("A", "B", "tie"):
                        winner = temp_winner
                        reason = response_data.get("reason", "") or ""
                        break
                    failure_reason = f"LLM returned invalid winner value '{temp_winner}' (expected A, B, or tie)."
                else:
                    failure_reason = "Could not find or parse JSON block in judge response."

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: Judge failed for {request_id} on attempt {attempt + 1}{model_log}: {failure_reason}. Retrying...")
                await asyncio.sleep(1 * (2 ** attempt) + random.uniform(0, 1))

        result_data = {
            "winner": winner,
            "reason": reason,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }

        # Cache the result (success or failure) so identical judge requests are skipped.
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data

    def _build_unit_replacement_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a detailed prompt for a single unit replacement request."""
        prompt = f"You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'. Your task is to select the best possible unit replacement.\n\n"
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += f"**Faction:** {request.get('faction', 'N/A')}\n"
        prompt += f"**Subculture:** {request.get('subculture', 'N/A')}\n"
        if request.get('heritage'):
            prompt += f"**Heritage:** {request.get('heritage')}\n"
        if request.get('dominant_prefixes'):
            prompt += f"**Dominant Cultural Prefixes:** {', '.join(request.get('dominant_prefixes'))}\n"
        if request.get('prefix'):
            prompt += f"**Cultural Unit Prefix:** {request.get('prefix')}\n"
        if request.get('graph_context'):
            prompt += f"**Relational Context:** {request.get('graph_context')}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += (
            shared_utils.UNIT_ROLE_DEFINITIONS
        )

        # --- Phase 4: dynamic few-shot examples from historically successful
        # assignments for THIS faction (set externally as llm_helper.few_shot_provider,
        # a callable faction_name -> list of example dicts). Mirrors the batch
        # assignment prompt; the provider reads a cached in-memory structure.
        _few_shot_provider = getattr(self, 'few_shot_provider', None)
        if _few_shot_provider is not None:
            try:
                from mapper_tools import reflection_passes as _rp
                _examples = _few_shot_provider(request.get('faction', ''))
                _block = _rp.format_few_shot_block(_examples)
                if _block:
                    prompt += _block
            except Exception as _e:
                print(f"  -> WARNING: few-shot provider failed (non-fatal): {_e}")
        if request.get('maa_type'):
            prompt += f"**Unit Role to Fill:** Men-at-Arms, specifically '{request.get('maa_type', 'N/A')}'\n"
            prompt += f"**Expected Attila Unit Classes:** {request.get('expected_attila_classes', 'N/A')}\n\n"
        else:
            prompt += f"**Unit Role to Fill:** {request.get('tag_name', 'N/A')} (Rank: {request.get('rank', 'N/A')}, Level: {request.get('level', 'N/A')})\n\n"

        prompt += "**Candidate Units (Prioritized by Cultural Relevance):**\n"
        prompt += "Your choice should come from the highest-priority tier (e.g., 'Tier 1') that contains a suitable unit. The tiers represent cultural closeness, from the faction's own units to those of its broader culture.\n\n"

        MAX_CANDIDATES_PER_TIER = 30
        prioritized_candidates = request.get('prioritized_candidates', {})
        if prioritized_candidates:
            for tier_name, unit_list in prioritized_candidates.items():
                prompt += f"--- {tier_name} ---\n"
                if unit_list:
                    displayed_units = unit_list[:MAX_CANDIDATES_PER_TIER]
                    for unit in displayed_units:
                        tier = self.unit_to_tier_map.get(unit, 'N/A')
                        name = self.unit_to_screen_name_map.get(unit, 'N/A')
                        unit_class = self.unit_to_class_map.get(unit, 'N/A')
                        desc = self.unit_to_description_map.get(unit, '')
                        short_desc = (desc[:50] + '...') if len(desc) > 50 else desc
                        desc_text = f" | Desc: {short_desc}" if short_desc else ""
                        prompt += f"- {unit} (Tier: {tier}, Class: {unit_class}, Name: {name}{desc_text}{self._permitted_factions_text(unit)})\n"
                    if len(unit_list) > MAX_CANDIDATES_PER_TIER:
                        prompt += f"... and {len(unit_list) - MAX_CANDIDATES_PER_TIER} more units in this tier.\n"
                else:
                    prompt += "None\n"
                prompt += "\n"
        else:
            prompt += "No candidate units available.\n"

        prompt += "\n**Instructions:**\n"
        prompt += "1. Analyze the faction, role, and prioritized candidate units.\n"
        prompt += "2. Select the single best unit from the provided lists. Prioritize higher cultural tiers (e.g., 'Tier 0' or 'Tier 1').\n"
        prompt += "3. **Prefix Guidance**: If a 'Cultural Unit Prefix' is provided, you MUST strongly prefer units that start with that prefix, as they are the most culturally appropriate.\n"
        prompt += "4. **Semantic Guidance**: If 'Tier 0: Semantic Search Results' is present, these are high-confidence suggestions from a vector database. You should strongly prefer a unit from this tier if it fits the role.\n"
        prompt += "5. **Quality Guidance**: For quality, use the numerical `Tier` provided in parentheses for each unit: low numbers (e.g., Tier 1) are for levies/garrisons, while high numbers (e.g., Tier 3) are for generals/knights.\n"
        prompt += "6. Provide your answer in a JSON block with the key 'chosen_unit'. Example: {\"chosen_unit\": \"att_inf_frankish_axemen\"}\n"
        prompt += "7. IMPORTANT: Your answer must come from the above list of units.\n"
        prompt += "8. If no unit is suitable at all, provide null. Example: {\"chosen_unit\": null}\n"

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    def _build_levy_composition_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a detailed prompt for generating a levy composition with specific unit keys."""
        faction_name = request.get('faction', 'N/A')
        subculture = request.get('subculture', 'N/A')

        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'. "
            "Your task is to design a culturally and thematically appropriate levy roster for a faction by selecting specific unit keys.\n\n"
        )
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += f"**Faction:** {faction_name}\n"
        prompt += f"**Subculture:** {subculture}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += "**Candidate Units (Prioritized by Cultural Relevance):**\n"
        prompt += "Levies represent peasant conscripts. You MUST select LOW-QUALITY, poorly-equipped units (e.g., basic spearmen, light infantry, peasants). Elite units, knights, or professional soldiers are forbidden.\n\n"

        prioritized_candidates = request.get('prioritized_candidates', {})
        if prioritized_candidates:
            for tier_name, unit_list in prioritized_candidates.items():
                prompt += f"--- {tier_name} ---\n"
                if unit_list:
                    for unit in unit_list:
                        name = self.unit_to_screen_name_map.get(unit, 'N/A')
                        desc = self.unit_to_description_map.get(unit, '')
                        desc_text = f" | Desc: {desc}" if desc else ""
                        prompt += f"- {unit} ({name}{desc_text})\n"
                else:
                    prompt += "None\n"
                prompt += "\n"
        else:
            prompt += "No candidate units available.\n"

        prompt += (
            "\n**Instructions:**\n"
            "1.  Analyze the faction's cultural context and the candidate units.\n"
            "2.  **CRITICAL RULE:** Ensure all selected units are culturally and geographically appropriate. For example, a 'Slavic' faction should NOT have 'Arab Camel' units. You MUST reject any units that are a clear mismatch.\n"
            "3.  Select 3 to 5 unique unit keys from the provided lists to form a balanced levy roster (e.g., some spearmen, some archers, some light melee).\n"
            "4.  Assign an integer percentage to each selected unit. The percentages MUST sum to exactly 100.\n"
            "5.  Prioritize units from higher cultural tiers (e.g., 'Tier 1') and with a low numerical tier (e.g., Tier 1) that fit the 'low-quality conscript' role.\n"
            "6.  Provide your answer in a JSON block with the key 'chosen_composition' as a list of objects.\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Example: {\"chosen_composition\": [{\"key\": \"att_west_levy_spearmen\", \"percentage\": 40}, {\"key\": \"att_west_peasants\", \"percentage\": 60}]}\n"
        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    def _build_roster_review_prompt(self, request, time_period_context, mod_context, response_model, unit_to_tier_map=None, tools=None):
        """Builds a detailed prompt for a single roster review request."""
        faction_name = request['faction']
        roster = request['roster']
        local_pool = request['local_unit_pool']
        tiered_pools = request.get('tiered_pools', [])
        prefix = request.get('prefix')

        # Build the strictly cultural pool from the first two tiers (faction-specific and subculture-specific)
        strictly_cultural_pool = set()
        if len(tiered_pools) > 0:
            strictly_cultural_pool.update(tiered_pools[0])
        if len(tiered_pools) > 1:
            strictly_cultural_pool.update(tiered_pools[1])

        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'. "
            "Your task is to review a faction's military roster for cultural and thematic consistency and suggest improvements. "
            "You must follow the rules provided precisely.\n\n"
        )

        # NEW: Add feedback section for retry attempts
        if 'retry_context' in request and request['retry_context'].get('previous_errors'):
            prompt += "**Feedback on Your Previous Attempt:**\n"
            prompt += "The following issues were found in your last response. Please correct them in this attempt:\n"
            for error in request['retry_context']['previous_errors']:
                error_reason = error.get('error', 'No specific reason provided.')
                # NEW: Handle generic vs specific errors
                if 'tag' in error and 'current_unit' in error:
                    tag = error.get('tag', 'N/A')
                    current_unit = error.get('current_unit', 'N/A')
                    suggested_unit = error.get('suggested_unit', 'N/A')
                    prompt += f"- You suggested '{suggested_unit}' for the unit '{current_unit}' (tag: '{tag}'). This was incorrect. Reason: {error_reason}\n"
                else:
                    # Generic error
                    prompt += f"- {error_reason}\n"
            prompt += "Please adhere strictly to the provided unit pools and rules in this new attempt. Do not suggest units that are not in the specified pools or do not exist.\n\n"

        # Consensus feedback: when the orchestrator re-queues a disagreement, it
        # attaches each reviewer's suggestions for the disputed items. Render them
        # (mirrors the culture builder) so the reviewers can converge instead of
        # re-deciding blind. previous_errors above still renders when present.
        if 'retry_context' in request and any(
                request['retry_context'].get(f'reviewer{n}_suggestions')
                for n in (1, 2, 3)):
            prompt += "**Reviewer Suggestions (Consensus):**\n"
            prompt += "You are in a consensus loop with other models. You disagreed on the last round. Review the suggestions below and try to reach a consensus.\n"
            for n in (1, 2, 3):
                suggestions = request['retry_context'].get(f'reviewer{n}_suggestions')
                if suggestions:
                    prompt += f"\n**Reviewer {n}'s Suggestions:**\n"
                    prompt += f"```json\n{json.dumps(suggestions)}\n```\n"
            prompt += "Your goal is to produce corrections the reviewers can agree on. Re-evaluate your position based on the other models' suggestions.\n\n"
        # END NEW

        prompt += f"**Faction to Review:** {faction_name}\n"
        prompt += f"**Cultural/Heritage Context:** {request.get('subculture', 'N/A')}\n"
        if prefix:
            prompt += f"**Cultural Unit Prefix:** {prefix}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"

        # Add bad example to guide the LLM
        prompt += """**Example of a Bad Roster and Desired Correction:**
Consider a Frankish faction with these incorrect `MenAtArm` and `Levies` assignments:
```json
{
  "MenAtArm": [
    {
      "current_unit": "att_fact_visigoths_royal_lancers",
      "identifier": {"__review_id__": "201"},
      "type": "heavy_infantry"
    }
  ],
  "Levies": [
    {"current_unit": "att_cantaber_arqueros", "identifier": {"__review_id__": "101"}}
  ]
}
```
The correct correction JSON should be:
```json
{
  "corrections": [
    {
      "tag": "MenAtArm",
      "identifier": {"__review_id__": "201"},
      "type": "heavy_infantry",
      "current_unit": "att_fact_visigoths_royal_lancers",
      "suggested_unit": "att_fact_franks_royal_anstrutiones",
      "reason": "Role mismatch. Replaced cavalry with a culturally appropriate heavy infantry unit."
    },
    {
      "tag": "Levies",
      "identifier": {"__review_id__": "101"},
      "current_unit": "att_cantaber_arqueros",
      "suggested_unit": "att_west_levy_spearmen",
      "reason": "Cultural mismatch. Replace Iberian unit with culturally appropriate Frankish levy."
    }
  ]
}
```
Always follow this pattern for corrections, ensuring cultural appropriateness.\n\n"""

        # B4: static review rules / bad-example above; the roster and pools
        # below are variable data per faction request.
        prompt += PROMPT_CACHE_BREAK

        prompt += "**Faction Roster:**\n"
        prompt += f"```json\n{json.dumps(roster, indent=2)}\n```\n\n"

        # NEW: Deterministically flagged known-bad units (mechanical pre-filter).
        # These units were flagged by hard rules (cultural prefix mismatch, MenAtArm
        # role/class mismatch, forbidden conscript-slot units, quality band); the LLM
        # must replace every one.
        known_bad = request.get('known_bad_units', [])
        if known_bad:
            cultural_prefixes = request.get('cultural_prefixes', [])
            dominant_prefixes = request.get('dominant_prefixes', [])
            dominant_note = f" The faction's DOMINANT cultural prefixes are: {', '.join(dominant_prefixes)}." if dominant_prefixes else ""
            prefix_note = f" Acceptable cultural prefixes (valid for replacements): {', '.join(cultural_prefixes)}." if cultural_prefixes else ""
            prompt += "**KNOWN BAD UNITS (MUST REPLACE):**\n"
            prompt += (
                "The following roster units were mechanically flagged because they violate hard rules; the "
                "specific violation is given per unit. For prefix mismatches, the unit lacks the faction's "
                f"dominant cultural prefix and likely comes from a foreign culture.{dominant_note}{prefix_note}\n"
                "You MUST include a correction for EVERY unit in this list, replacing it with an appropriate unit "
                "from the correct pool specified in the rules below. Prefer replacements carrying a dominant "
                "cultural prefix. Do NOT leave any of these unchanged, and do NOT replace one with another unit "
                "that violates the same rules.\n"
            )
            for kb in known_bad:
                reason_text = '; '.join(kb.get('reasons', []))
                prompt += f"- tag: `{kb.get('tag')}`, identifier: {json.dumps(kb.get('identifier'))}, current_unit: `{kb.get('current_unit')}` | reason: {reason_text}\n"
            prompt += "\n"

        prompt += (
            """**Review Rules & Unit Role Definitions:**
1.  **Analyze each unit based on its tag and role:**
    - `General`: The commander's elite bodyguard. It MUST be one of the BEST heavy cavalry or elite infantry units available in the 'Local Unit Pool'.
    - `Knights`: The faction's premier, noble heavy cavalry or elite infantry. They MUST be a top-tier unit from the 'Local Unit Pool'.
    - `Levies`: Peasant conscripts. They MUST be LOW-QUALITY units from the 'Strictly Cultural Unit Pool'. **Elite units, knights, or professional soldiers are absolutely forbidden. Culturally and geographically inappropriate units (e.g., desert units for a European faction) are also forbidden. IT IS A CRITICAL FAILURE IF YOU DO NOT CORRECT THIS.** Siege engines are also forbidden.
    - `Garrison`: Defensive troops. They MUST be mid-to-low quality units from the 'Strictly Cultural Unit Pool'. There MUST be a clear progression in quality. Elite units are forbidden. **Culturally and geographically inappropriate units are also forbidden. IT IS A CRITICAL FAILURE IF YOU DO NOT CORRECT THIS.**
    - `MenAtArm` (Generic): Professional soldiers. They MUST be culturally appropriate units from the 'Local Unit Pool' that fit the role.
    - `MenAtArm` (Thematic/Exotic): An EXCEPTION. They MUST be the BEST THEMATIC MATCH from the ENTIRE `Global Unit Pool`, even if not in the local pool.

2.  **Cultural Consistency:** For all tags EXCEPT thematic/exotic Men-At-Arms, the suggested unit MUST exist in the 'Local Unit Pool'. For `Levies` and `Garrison`, they MUST exist in the more restrictive 'Strictly Cultural Unit Pool'. If a unit is not in the correct pool, it is culturally inappropriate and MUST be replaced. FAILURE TO ENFORCE THIS RULE IS A CRITICAL ERROR.

3.  **Geographical Sanity Check:** You MUST identify and correct obvious geographical mismatches. For example, a Slavic or Norse faction should not have camel riders or desert units. A Middle Eastern faction should not have Viking raiders. This is a critical part of your review.

4.  **Do Not Change Correct Units:** If a unit assignment is already correct, do not suggest a change.

5.  **Unit Diversity:** Ensure units are unique where appropriate (`General`, `Knights`, `Levies`, `Garrison` slots). Replace duplicates.

6.  **Prefix Enforcement:** If a 'Cultural Unit Prefix' is provided, all non-thematic units SHOULD match it. If a unit does not match, it MUST be replaced with one that does.
"""
        )

        # --- Thematic/Exotic MAA exemption section ---
        thematic_maa_types = request.get('thematic_maa_types', [])
        if thematic_maa_types:
            prompt += "**THEMATIC/EXOTIC MenAtArm Types (EXEMPT from Local/Cultural/Prefix Rules):**\n"
            prompt += "The following MenAtArm 'type' values are THEMATIC/EXOTIC and are EXEMPT from the Local Unit Pool, Strictly Cultural Pool, Geographical Sanity, and Prefix rules:\n"
            for t in thematic_maa_types:
                prompt += f"- {t}\n"
            prompt += (
                "For these types ONLY, you should select the single best canonical/exotic unit for that specific type "
                "(e.g. war_elephants -> an actual elephant unit, cataphracts -> a cataphract unit), EVEN IF it comes from "
                "outside the faction's local/cultural pools. Do NOT replace a thematic type with a culturally-local unit "
                "just to satisfy the cultural/prefix rules. Generic (non-listed) MenAtArm types are still fully subject to "
                "all cultural, geographical, and prefix rules.\n\n"
            )

        # D1: Render expected {self._get_total_war_game_name()} classes per MenAtArm type so the model can
        # comply on the first attempt instead of guessing and getting rejected.
        maa_type_classes = request.get('maa_type_classes') or {}
        if maa_type_classes:
            prompt += "**MenAtArm Expected Attila Classes:**\n"
            prompt += "When suggesting a replacement for a MenAtArm type, the unit's Attila class MUST be one of the listed classes (or the same broad category).\n"
            for maa_type, classes in sorted(maa_type_classes.items()):
                prompt += f"- MenAtArm '{maa_type}' expects Attila class(es): {', '.join(classes)}\n"
            prompt += "\n"

        # NEW: Faction JSON-excluded units (never suggest list). Rendered only when the
        # faction has bans; capped so prefix bans cannot blow up the prompt.
        _json_core_banned = request.get('json_excluded_units_core') or []
        _json_maa_banned = request.get('json_excluded_units_maa') or {}
        _banned_union = sorted(set(_json_core_banned) | {u for s in _json_maa_banned.values() for u in s})
        if _banned_union:
            prompt += "**Faction JSON-Excluded Units (never suggest):**\n"
            prompt += "The following units are banned by this faction's JSON exclusion config. NEVER suggest any of them as a replacement.\n"
            MAX_BANNED_LIST = 50
            for unit_key in _banned_union[:MAX_BANNED_LIST]:
                prompt += f"- {unit_key}\n"
            if len(_banned_union) > MAX_BANNED_LIST:
                prompt += f"... and {len(_banned_union) - MAX_BANNED_LIST} more banned units.\n"
            prompt += "\n"
        prompt += "**Strictly Cultural Unit Pool (for Levies and Garrisons):**\n"
        prompt += "For `Levies` and `Garrison` roles, you MUST select units from this list. FAILURE TO USE UNITS FROM THIS POOL FOR LEVIES/GARRISONS IS A CRITICAL ERROR. Each unit is listed with its numerical quality Tier (1 is lowest, 3 is highest).\n"
        # Format with tier, class, name, and truncated description for token efficiency
        pool_with_details = []
        for unit in sorted(list(strictly_cultural_pool)):
            details = []
            if unit_to_tier_map:
                details.append(f"Tier: {unit_to_tier_map.get(unit, 'N/A')}")
            unit_class = self.unit_to_class_map.get(unit, 'N/A')
            if unit_class != 'N/A':
                details.append(f"Class: {unit_class}")
            screen_name = self.unit_to_screen_name_map.get(unit)
            if screen_name:
                details.append(f"Name: {screen_name}")
            desc = self.unit_to_description_map.get(unit)
            if desc:
                short_desc = (desc[:50] + '...') if len(desc) > 50 else desc
                details.append(f"Desc: {short_desc}")
            permitted = self._permitted_factions_text(unit)
            if permitted:
                details.append(permitted.lstrip(' |'))
            pool_with_details.append(f"{unit} ({' | '.join(details)})")
        pool_with_tiers = pool_with_details
        prompt += f"```\n{json.dumps(pool_with_tiers, indent=2)}\n```\n\n"

        prompt += "**Local Unit Pool (for General, Knights, and generic MenAtArm):**\n"
        prompt += "Each unit is listed with its numerical quality Tier (1 is lowest, 3 is highest).\n"
        # Format with tier, class, name, and truncated description for token efficiency
        local_pool_with_details = []
        for unit in sorted(list(local_pool)):
            details = []
            if unit_to_tier_map:
                details.append(f"Tier: {unit_to_tier_map.get(unit, 'N/A')}")
            unit_class = self.unit_to_class_map.get(unit, 'N/A')
            if unit_class != 'N/A':
                details.append(f"Class: {unit_class}")
            screen_name = self.unit_to_screen_name_map.get(unit)
            if screen_name:
                details.append(f"Name: {screen_name}")
            desc = self.unit_to_description_map.get(unit)
            if desc:
                short_desc = (desc[:50] + '...') if len(desc) > 50 else desc
                details.append(f"Desc: {short_desc}")
            permitted = self._permitted_factions_text(unit)
            if permitted:
                details.append(permitted.lstrip(' |'))
            local_pool_with_details.append(f"{unit} ({' | '.join(details)})")
        local_pool_with_tiers = local_pool_with_details
        prompt += f"```\n{json.dumps(local_pool_with_tiers, indent=2)}\n```\n\n"

        prompt += "**Global Unit Pool (for Thematic Consistency):**\n"
        # Provide a concrete list of known thematic/exotic units so the LLM can pick real keys
        # for thematic MAA types (elephants, camels, cataphracts, siege engines, etc.).
        thematic_candidates = []
        if thematic_maa_types and self.all_units:
            # Phase 6: classification-driven gate. The authoritative thematic set is
            # CK3_MAA_TYPES_THEMATIC (plus any LLM-classified thematic types already in
            # thematic_maa_types); the old hardcoded keyword tuple is removed so the
            # prompt gate can never diverge from the classification map.
            _thematic_set = set(mappings.CK3_MAA_TYPES_THEMATIC) | set(thematic_maa_types or [])
            # Normalize once (not per unit): 646+ thematic types x thousands of units
            # would otherwise re-lowercase every type inside the loop.
            _thematic_tokens = [t.lower().replace('_', ' ') for t in _thematic_set]
            _thematic_class_gate = {'elph', 'art_siege'}
            for unit in sorted(self.all_units):
                unit_class = self.unit_to_class_map.get(unit, '')
                unit_name = self.unit_to_screen_name_map.get(unit, unit)
                # A unit qualifies if its class is a known thematic class OR its key/name
                # matches one of the authoritative thematic MAA type names.
                _u = unit.lower().replace('_', ' ')
                _n = unit_name.lower().replace('_', ' ')
                if unit_class in _thematic_class_gate or any(
                    tok in _u or tok in _n for tok in _thematic_tokens
                ):
                    name = self.unit_to_screen_name_map.get(unit, 'N/A')
                    thematic_candidates.append(f"{unit} (Name: {name})")
            MAX_THEMATIC_LIST = 200
            if len(thematic_candidates) > MAX_THEMATIC_LIST:
                thematic_candidates = thematic_candidates[:MAX_THEMATIC_LIST]
        if thematic_candidates:
            prompt += "The following is a list of known thematic/exotic units (elephants, camels, cataphracts, siege engines, etc.) from the global unit pool. Use these when filling THEMATIC MenAtArm types:\n"
            for entry in thematic_candidates:
                prompt += f"- {entry}\n"
            prompt += "\n"
        else:
            prompt += f"A complete list of all {len(self.all_units)} available units in the game is available for your reference.\n\n"

        prompt += (
            "**Output Format (STRICT):**\n"
            "- Do NOT call any tools. You already have all the information you need in this prompt.\n"
            "- Respond with ONLY a single JSON object. No prose, no markdown fences, no explanation.\n"
            "- The JSON object MUST have exactly one top-level key: `corrections`, which is a list of objects.\n"
            "- Each object in the list represents one unit that needs to be changed and must have the following keys:\n"
            "  - `tag`: The XML tag of the unit (e.g., 'MenAtArm', 'General').\n"
            "  - `identifier`: The exact `identifier` object provided for that unit in the input roster. This is crucial for mapping.\n"
            "  - `current_unit`: The unit key currently assigned.\n"
            "  - `suggested_unit`: The new unit key you are suggesting as a replacement.\n"
            "  - `reason`: A brief explanation for the change (e.g., 'Cultural mismatch.', 'Better thematic fit available.').\n"
            "  - **For `MenAtArm` corrections, you MUST also include the `type` key from the input roster.**\n"
            "If no corrections are needed, provide an empty list: `{\"corrections\": []}`.\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        return prompt

    def _build_naval_key_assignment_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a detailed prompt for a single naval key assignment request."""
        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to select the best possible naval transport unit for a given land unit.\n\n"
        )
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += f"**Faction:** {request.get('faction', 'N/A')}\n"
        prompt += f"**Subculture:** {request.get('subculture', 'N/A')}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"
        prompt += f"**Land Unit to Find Transport For:** {request.get('land_unit_key', 'N/A')}\n"
        prompt += f"**Role of Land Unit:** {request.get('unit_role_description', 'N/A')}\n\n"

        prompt += "**Available Naval Transport Units:**\n"
        available_units = request.get('available_naval_units', [])
        if available_units:
            for unit in sorted(available_units):
                tier = self.unit_to_tier_map.get(unit, 'N/A')
                name = self.unit_to_screen_name_map.get(unit, 'N/A')
                desc = self.unit_to_description_map.get(unit, '')
                desc_text = f" | Desc: {desc}" if desc else ""
                prompt += f"- {unit} (Tier: {tier}, Name: {name}{desc_text})\n"
        else:
            prompt += ("None\n"
            "4.  IMPORTANT: Your answer must come from the above list of naval transport units.\n"
            "5.  If no unit is suitable, provide null. Example: {\"chosen_naval_key\": null}\n"
                       )
        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    def _build_naval_roster_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a detailed prompt for generating a naval roster."""
        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to create a culturally and thematically appropriate naval warship roster for a faction.\n\n"
        )
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += f"**Faction:** {request.get('faction', 'N/A')}\n"
        prompt += f"**Subculture:** {request.get('subculture', 'N/A')}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += "**Available Warships (Categorized):**\n"
        categorized_pool = request.get('categorized_naval_pool', {})
        if categorized_pool:
            for category, units in categorized_pool.items():
                prompt += f"--- {category.replace('_', ' ').title()} ---\n"
                for unit in sorted(units):
                    tier = self.unit_to_tier_map.get(unit, 'N/A')
                    name = self.unit_to_screen_name_map.get(unit, 'N/A')
                    desc = self.unit_to_description_map.get(unit, '')
                    desc_text = f" | Desc: {desc}" if desc else ""
                    prompt += f"- {unit} (Tier: {tier}, Name: {name}{desc_text})\n"
                prompt += "\n"
        else:
            prompt += ( "No warships available.\n"
            "5.  The `category` and `class` values must be taken from the ship's data. You can infer this from the unit names (e.g., 'att_shp_hvy_ram_a' is heavy, ramming ship).\n"
            "6.  If no suitable roster can be created, provide null. Example: {\"chosen_roster\": null}\n"
                        )
        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += (
            "\n**Roster Rules:**\n"
            "1. Each ship's `type` MUST be exactly one of `warship_light`, `warship_medium`, or `warship_heavy`. "
            "Choose the type that matches the ship's size (`light_ship` -> `warship_light`, `medium_ship` -> `warship_medium`, `heavy_ship` -> `warship_heavy`).\n"
            "2. Include at least one light, one medium, and one heavy ship when the pool allows it.\n"
            "3. Each ship MUST carry a `percentage` (integer 0-100). The percentages of all ships of the SAME `type` MUST sum to exactly 100. "
            "For example, if you include two `warship_light` ships, their percentages could be 60 and 40.\n"
            "4. `category` and `class` must come from the ship's data (`category` like 'light_ship'; `class` lowercase, e.g. 'assault', 'missile').\n"
            "5. `naval_key` must come from the provided pool.\n"
        )
        prompt += "Example: {\"chosen_roster\": [{\"type\": \"warship_light\", \"category\": \"light_ship\", \"class\": \"assault\", \"naval_key\": \"att_shp_lt_assault_a\", \"percentage\": 100}, {\"type\": \"warship_medium\", \"category\": \"medium_ship\", \"class\": \"missile\", \"naval_key\": \"att_shp_med_missile_a\", \"percentage\": 100}]}\n"
        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    @timed_function("get_fuzzy_match_review")
    async def get_fuzzy_match_review(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets a review of fuzzy matches from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        request_id = request['id']
        result_data = {}

        # --- Laya gate (plan jev §15.4 #26: fuzzy match review, per-item noul) ---
        if self.use_laya:
            from mapper_tools import laya_decision_adapter as _laya
            _reviews = []
            for _item in request.get('matches_to_review', []):
                _sub = dict(request)
                _sub['id'] = f"{request_id}|{_item.get('faction_name')}"
                _sub['current_unit'] = _item.get('faction_name')
                _sub['suggested_unit'] = _item.get('suggested_group_key')
                _decision = await _laya.decide_review_prescreen(_sub, self)
                if _decision is not None and _decision.route == "auto" and not _decision.abstain:
                    _reviews.append({
                        'faction_name': _item.get('faction_name'),
                        'suggested_group_key': _item.get('suggested_group_key'),
                        'is_correct': bool((_decision.noul or 0) >= 0.5),
                    })
            if _reviews:
                result_data = {"reviews": _reviews, "timestamp": datetime.datetime.utcnow().isoformat(), "engine": "laya"}
                _ck = request.get('cache_key')
                if _ck:
                    with self.cache_lock:
                        self.cache[_ck] = result_data
                    self.schedule_cache_save()
                return request_id, result_data
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_fuzzy_match_review_prompt(request, time_period_context, mod_context, llm_response_models.FuzzyMatchReviewResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            failure_reason = ""
            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if isinstance(response_data, dict) and "reviews" in response_data:
                    reviews = response_data.get("reviews", [])
                    if isinstance(reviews, list):
                        result_data = {"reviews": reviews, "timestamp": datetime.datetime.utcnow().isoformat()}
                        # Basic validation
                        if all(isinstance(r, dict) and 'faction_name' in r and 'suggested_group_key' in r and 'is_correct' in r for r in reviews):
                            break # Success
                        else:
                            failure_reason = "One or more review objects are malformed."
                    else:
                        failure_reason = "LLM response 'reviews' key is not a list."
                else:
                    failure_reason = "Could not find or parse JSON block with 'reviews' key in LLM review response."
            else:
                failure_reason = "LLM call failed or returned no content."

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: Fuzzy match review failed for batch on attempt {attempt + 1}{model_log}: {failure_reason}. Retrying...")
                await asyncio.sleep(2 * (2 ** attempt) + random.uniform(0, 1))

        # Cache the final result, whether success or failure
        cache_key = request.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data

    def _build_fuzzy_match_review_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a prompt for reviewing fuzzy matches."""
        matches_to_review = request.get('matches_to_review', [])

        prompt = (
            "You are an expert linguist and historian assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to review automated fuzzy string matches and determine if they are culturally and thematically correct. Be strict and reject uncertain matches.\n\n"
        )
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += "**Matches to Review:**\n"
        prompt += "For each item, decide if the 'Suggested Group Key' is a correct cultural mapping for the 'Faction Name'.\n"
        prompt += "For example, 'Roman' for 'romans' is correct, but 'Roman' for 'romania' is incorrect.\n"
        prompt += f"```json\n{json.dumps(matches_to_review, indent=2)}\n```\n\n"

        prompt += (
            "**Instructions:**\n"
            "1.  For each item in the list, evaluate if the `suggested_group_key` is a good cultural and thematic match for the `faction_name`.\n"
            "2.  Be strict. Reject any matches that are ambiguous or incorrect (e.g., 'Roman' vs 'Romanian', 'Suebi' vs 'Serbian').\n"
            "3.  Provide your answer in a JSON block with the key 'reviews'. The value should be a list of objects, one for each item you reviewed.\n"
            "4.  Each review object MUST contain `faction_name`, `suggested_group_key`, and `is_correct` (a boolean).\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt


    def _build_faction_name_match_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a detailed prompt for matching an ambiguous faction name to a valid one."""
        ambiguous_name = request.get('ambiguous_name', 'N/A')
        valid_names = request.get('valid_names', [])

        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'. "
            "Your task is to match an ambiguous or potentially misspelled faction name to the correct canonical name from a provided list. "
            "You must follow the rules provided precisely.\n\n"
        )
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += f"**Ambiguous Faction Name to Match:** {ambiguous_name}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += "**List of Valid Canonical Faction Names:**\n"
        if valid_names:
            # Limit the number of names sent to the LLM to prevent excessively long prompts
            MAX_NAMES_TO_SEND = 200
            if len(valid_names) > MAX_NAMES_TO_SEND:
                # If there are too many, send a random sample
                sampled_names = random.sample(valid_names, MAX_NAMES_TO_SEND)
                prompt += f"(Showing a random sample of {MAX_NAMES_TO_SEND} out of {len(valid_names)} total names)\n"
                for name in sorted(sampled_names):
                    prompt += f"- {name}\n"
            else:
                for name in sorted(valid_names):
                    prompt += f"- {name}\n"
        else:
            prompt += "None\n"

        prompt += (
            "\n**Instructions:**\n"
            "1.  Analyze the ambiguous name and the list of valid names.\n"
            "2.  Find the single best match in the 'Valid Canonical Faction Names' list that corresponds to the 'Ambiguous Faction Name'.\n"
            "3.  Consider variations in spelling, word order, and abbreviations.\n"
            "4.  Note: Multiple different ambiguous names can be mapped to the same canonical faction name if they represent the same entity.\n"
            "5.  If you are confident in a match, provide it exactly as it appears in the list.\n"
            "6.  If there is no good match, or you are uncertain, respond with null.\n"
            "7.  Provide your answer in a JSON block with the key 'best_match'. Example: {\"best_match\": \"Frankish\"}\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    # NEW: Subculture assignment prompt
    def _build_subculture_assignment_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a detailed prompt for assigning a subculture to a faction."""
        faction_name = request.get('faction', 'N/A')
        available_subcultures = request.get('available_subcultures', [])

        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'. "
            "Your task is to assign the most culturally and thematically appropriate subculture to a faction. "
            "You must follow the rules provided precisely.\n\n"
        )
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += f"**Faction to Assign Subculture:** {faction_name}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += "**Available Subcultures:**\n"
        if available_subcultures:
            for subculture in sorted(available_subcultures):
                prompt += f"- {subculture}\n"
        else:
            prompt += "None (This indicates a problem, please choose a generic subculture like 'roman' or 'barbarian').\n"

        prompt += (
            "\n**Instructions:**\n"
            "1.  Analyze the faction's name and the time period context.\n"
            "2.  Select the single best subculture from the 'Available Subcultures' list that is the closest thematic and cultural match for the faction.\n"
            "3.  You MUST choose a subculture from the provided list. Do not invent a new one. If no match is perfect, choose the most plausible option.\n"
            "4.  Provide your answer in a JSON block with the key 'chosen_subculture'. Example: {\"chosen_subculture\": \"roman\"}\n"
            "5.  You MUST NOT return null. Always select the best possible fit from the list.\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    # NEW: Settlement assignment prompt
    def _build_settlement_assignment_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a detailed prompt for assigning a settlement preset to a faction."""
        faction_name = request.get('faction_name', 'N/A')
        subculture = request.get('subculture', 'N/A')
        preset_pool = request.get('preset_pool', [])

        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'. "
            "Your task is to assign the most culturally and thematically appropriate settlement architectural style to a faction. "
            "You must follow the rules provided precisely.\n\n"
        )
        prompt += f"**Faction to Assign Settlement Style:** {faction_name}\n"
        prompt += f"**Cultural Context (Subculture):** {subculture}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"

        prompt += "**Available Settlement Presets (Architectural Styles):\n"
        if preset_pool:
            # Show a limited, representative sample to the LLM to avoid huge prompts
            sample_size = 100
            if len(preset_pool) > sample_size:
                prompt += f"(Showing a sample of {sample_size} out of {len(preset_pool)} total presets)\n"
                sample_pool = preset_pool[:sample_size]
            else:
                sample_pool = preset_pool

            for preset in sorted(sample_pool):
                prompt += f"- {preset}\n"
        else:
            prompt += "None\n"

        prompt += (
            "\n**Instructions:**\n"
            "1.  Analyze the faction's name, cultural context, and the available presets.\n"
            "2.  The presets represent different architectural styles (e.g., 'att_western_city_...', 'att_nordic_town_...', 'att_desert_village_...').\n"
            "3.  Select the single best preset from the 'Available Settlement Presets' list that is the closest architectural and cultural match for the faction.\n"
            "4.  You MUST choose a preset from the provided list. Do not invent a new one. If no match is perfect, choose the most plausible option.\n"
            "5.  Provide your answer in a JSON block with the key 'chosen_preset'. Example: {\"chosen_preset\": \"att_western_city_a_minor\"}\n"
            "6.  You MUST NOT return null. Always select the best possible fit from the list.\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    def _terrain_section_blocks(self, section):
        """Renders the terrain fixer's section-scoped few-shot and 'Previously
        Rejected' prompt blocks (Phase 4 render + Phase 3 pre-run, plan 3.3/3.8).

        The terrain fixer attaches ``terrain_few_shot_providers`` — a dict mapping
        section name (e.g. 'historic_buildings') to a callable returning a few-shot
        block — plus optional request-carried 'avoid_block' text. Both are additive
        hooks: when absent (faction fixer, culture fixer, old callers) this returns
        an empty string and the prompt is byte-identical to before.
        """
        blocks = ""
        providers = getattr(self, 'terrain_few_shot_providers', None) or {}
        provider = providers.get(section)
        if provider:
            try:
                rendered = provider()
                if isinstance(rendered, list):
                    # Raw example dicts from reflection_passes.get_few_shot_examples:
                    # render them here with the section label.
                    from mapper_tools import reflection_passes as _rp
                    rendered = _rp.format_few_shot_block(rendered, label="this section")
                blocks += rendered or ""
            except Exception as _e:
                print(f"  -> WARNING: terrain few-shot provider failed (non-fatal): {_e}")
        invalid = getattr(self, 'terrain_invalid_presets', None) or {}
        failed = getattr(self, 'terrain_failed_slots', None) or {}
        _inv_set = invalid.get(section) or set()
        _fail_set = failed.get(section) or set()
        if _inv_set:
            lines = ["**Previously Rejected — do not re-suggest:**",
                     "The following presets were rejected for this section in earlier runs. Do NOT suggest them again."]
            lines += [f"- {p}" for p in sorted(_inv_set)[:50]]
            if len(_inv_set) > 50:
                lines.append(f"... and {len(_inv_set) - 50} more rejected presets.")
            blocks += "\n".join(lines) + "\n\n"
        if _fail_set:
            blocks += ("**Previously Failed Slots (do not exclude — may be legitimate fallbacks, but prefer other choices):**\n"
                       + "\n".join(f"- {s}" for s in sorted(_fail_set)[:30]) + "\n\n")
        return blocks

    def _terrain_invalid_for(self, section):
        """Phase 3 pre-run (3.8): known-invalid preset keys for a terrain section.

        Reads ``terrain_invalid_presets`` attached by the terrain fixer. Returns an
        empty set when absent so every caller can filter unconditionally.
        """
        invalid = getattr(self, 'terrain_invalid_presets', None) or {}
        return invalid.get(section) or set()

    def _build_multi_settlement_assignment_prompt(self, request, time_period_context, mod_context, tools=None):
        """Builds a prompt assigning architectural-style presets to multiple factions in one call."""
        factions = request.get('factions', [])
        preset_pool = request.get('preset_pool', [])

        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to assign the most culturally and thematically appropriate settlement architectural "
            "style preset to EACH of the factions listed below.\n\n"
        )
        prompt += self._build_tools_section(tools)
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += self._terrain_section_blocks("settlements")
        prompt += "**Factions to Assign (each with its cultural subculture):**\n"
        for fitem in factions:
            prompt += f"- Faction: {fitem.get('faction_name', 'N/A')} (Subculture: {fitem.get('subculture') or 'N/A'})\n"

        prompt += "\n**Available Settlement Presets (Architectural Styles):**\n"
        sample = preset_pool[:100]
        if len(preset_pool) > 100:
            prompt += f"(Showing a sample of 100 out of {len(preset_pool)} total presets)\n"
        for preset in sorted(sample):
            prompt += f"- {preset}\n"

        prompt += (
            "\n**Instructions:**\n"
            "1. For EACH faction listed above, select the single best preset from the 'Available Settlement Presets' "
            "list that is the closest architectural and cultural match (e.g., 'att_western_...' for Western European "
            "factions, 'att_nordic_...' for Norse, 'att_sassanid_'/'att_desert_...' for Middle Eastern).\n"
            "2. You MUST choose a preset from the provided list. Do not invent a new one.\n"
            "3. If no preset is a plausible fit for a faction, use null for that faction.\n"
            "4. Provide your answer in a single JSON block with the key 'assignments', mapping each faction name to its chosen preset.\n"
            "Example: {\"assignments\": {\"Franks\": \"att_western_city_a_major\", \"Nords\": null}}\n"
            "Your response must contain nothing but the JSON block.\n"
        )
        return prompt

    @timed_function("get_multi_settlement_assignments")
    async def get_multi_settlement_assignments(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Assigns settlement presets to multiple factions in a single LLM call.
        Returns (request_id, result_data) where result_data['assignments'] maps
        faction_name -> chosen preset (or None).
        """
        MAX_RETRIES = 2
        request_id = request['id']
        assignments = {}
        preset_pool = set(request.get('preset_pool', []))
        faction_names = [f.get('faction_name') for f in request.get('factions', [])]

        for attempt in range(MAX_RETRIES):
            prompt = self._build_multi_settlement_assignment_prompt(request, time_period_context, mod_context, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            failure_reason = ""
            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if isinstance(response_data, dict) and "assignments" in response_data:
                    raw = response_data.get("assignments") or {}
                    if isinstance(raw, dict):
                        validated = {}
                        invalid = False
                        for fname in faction_names:
                            preset = raw.get(fname)
                            if preset is None:
                                validated[fname] = None
                            elif preset in preset_pool:
                                validated[fname] = preset
                            else:
                                failure_reason = f"LLM suggested invalid preset '{preset}' for '{fname}'"
                                invalid = True
                                break
                        if not invalid:
                            assignments = validated
                            break
                    else:
                        failure_reason = "LLM 'assignments' key is not a dictionary."
                else:
                    failure_reason = "Could not find or parse JSON block with 'assignments' key in LLM response."
            else:
                failure_reason = "LLM call returned no content."

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                await asyncio.sleep(1 * (2 ** attempt) + random.uniform(0, 1))

        result_data = {
            "assignments": assignments or {f: None for f in faction_names},
            "timestamp": datetime.datetime.utcnow().isoformat()
        }

        cache_key = request.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data

    def _build_land_bridge_assignment_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a prompt for assigning a land bridge preset to a CK3 adjacency."""
        crossing_name = request.get('crossing_name', 'N/A')
        crossing_type = request.get('crossing_type', 'N/A')
        preset_pool = request.get('preset_pool', [])
        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to select the most thematically appropriate battle map preset for a land crossing.\n\n"
        )
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += (
            f"**Crossing Name:** {crossing_name}\n"
            f"**Crossing Type:** {crossing_type} (e.g., strait, river_large)\n"
            f"**Time Period Context:** {time_period_context}\n"
        )
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"
        prompt += self._terrain_section_blocks("land_bridges")
        prompt += "**Available Land Bridge Presets:**\n"
        prompt += f"{'- ' + '\\n- '.join(sorted(preset_pool))}\n\n"
        prompt += (
            "**Instructions:**\n"
            "1. Analyze the crossing's name and type.\n"
            "2. Select the single best preset from the 'Available Land Bridge Presets' list that is the closest thematic match.\n"
            "3. Provide your answer in a JSON block with the key 'chosen_preset'. Example: {\"chosen_preset\": \"land_bridge_strait_a\"}\n"
            "4. You MUST choose a preset from the provided list. Do not invent a new one.\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    def _build_coastal_battle_assignment_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a prompt for assigning a coastal battle preset to a CK3 sea adjacency."""
        crossing_name = request.get('crossing_name', 'N/A')
        preset_pool = request.get('preset_pool', [])
        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to select the most thematically appropriate battle map preset for a sea crossing or coastal region.\n\n"
        )
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += (
            f"**Crossing/Region Name:** {crossing_name}\n"
            f"**Time Period Context:** {time_period_context}\n"
        )
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"
        prompt += self._terrain_section_blocks("coastal_battles")
        prompt += "**Available Coastal Battle Presets:**\n"
        prompt += f"{'- ' + '\\n- '.join(sorted(preset_pool))}\n\n"
        prompt += (
            "**Instructions:**\n"
            "1. Analyze the region's name.\n"
            "2. Select the single best preset from the 'Available Coastal Battle Presets' list that is the closest thematic match.\n"
            "3. Provide your answer in a JSON block with the key 'chosen_preset'. Example: {\"chosen_preset\": \"coastal_battle_mediterranean_a\"}\n"
            "4. You MUST choose a preset from the provided list. Do not invent a new one.\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    def _build_building_assignment_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a prompt for assigning a battle preset to a CK3 building."""
        building_key = request.get('id', 'N/A')
        preset_pool = request.get('preset_pool', [])
        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to select the most thematically appropriate battle map preset for a unique CK3 building.\n\n"
        )
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += (
            f"**CK3 Building Key:** {building_key}\n"
            f"**Time Period Context:** {time_period_context}\n"
        )
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"
        prompt += self._terrain_section_blocks("historic_buildings")
        prompt += "**Available Battle Presets:**\n"
        prompt += f"(Showing a sample of 100 out of {len(preset_pool)} total presets)\n"
        prompt += f"{'- ' + '\\n- '.join(sorted(random.sample(preset_pool, min(100, len(preset_pool)))))}\n\n"
        prompt += (
            "**Instructions:**\n"
            "1. Analyze the building's key (e.g., 'wonder_pyramids_giza', 'building_cathedral_canterbury').\n"
            "2. Select the single best preset from the 'Available Battle Presets' list that is the closest thematic match.\n"
            "3. Provide your answer in a JSON block with the key 'chosen_preset'. Example: {\"chosen_preset\": \"preset_wonder_pyramids\"}\n"
            "4. You MUST choose a preset from the provided list. Do not invent a new one.\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    def _build_terrain_assignment_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a prompt for assigning a battle preset to a CK3 terrain type."""
        terrain_key = request.get('id', 'N/A')
        preset_pool = request.get('preset_pool', [])
        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to select the most thematically appropriate battle map preset for a CK3 terrain type.\n\n"
        )
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += (
            f"**CK3 Terrain Type:** {terrain_key}\n"
            f"**Time Period Context:** {time_period_context}\n"
        )
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"
        prompt += self._terrain_section_blocks("normal_terrains")
        prompt += "**Available Battle Presets:**\n"
        prompt += f"(Showing a sample of 100 out of {len(preset_pool)} total presets)\n"
        prompt += f"{'- ' + '\\n- '.join(sorted(random.sample(preset_pool, min(100, len(preset_pool)))))}\n\n"
        prompt += (
            "**Instructions:**\n"
            "1. Analyze the terrain's type (e.g., 'plains', 'forest', 'desert_mountains').\n"
            "2. Select the single best preset from the 'Available Battle Presets' list that is the closest thematic match.\n"
            "3. Provide your answer in a JSON block with the key 'chosen_preset'. Example: {\"chosen_preset\": \"preset_grassland_1\"}\n"
            "4. You MUST choose a preset from the provided list. Do not invent a new one.\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    async def get_faction_name_match(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets a faction name match for a single request from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        best_match = None
        request_id = request['id']

        # --- Laya gate (plan jev §15.4 #18: faction name match, fuzzy prefilter <= 20) ---
        if self.use_laya and request.get('valid_names') and len(request.get('valid_names', [])) <= 20:
            _laya_result = await self._laya_decide(
                laya_decision_adapter.decide_name_match, request,
                request.get('valid_names'), "best_match")
            if _laya_result is not None:
                return request_id, _laya_result
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_faction_name_match_prompt(request, time_period_context, mod_context, llm_response_models.FactionMatchResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            temp_match = None
            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if response_data is not None:
                    if isinstance(response_data, dict):
                        temp_match = response_data.get("best_match")
                        # NEW LOGIC: If we successfully parsed JSON and it contains the key (even if None), break
                        if "best_match" in response_data:
                            # Valid JSON with explicit key - accept the value (even if None)
                            best_match = temp_match
                            break
                    else:
                        failure_reason = f"LLM returned unexpected data type: {type(response_data)}"
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response"
            else:
                failure_reason = "LLM call returned no content"

            # Validation (only if we have a non-null value)
            valid_names = request.get('valid_names', [])
            if temp_match is not None:
                if temp_match in valid_names:
                    best_match = temp_match
                    break
                else:
                    failure_reason = f"LLM returned invalid faction name '{temp_match}' (not in valid names list)"
            elif not failure_reason and response_content: # If temp_match is None but we had valid JSON
                failure_reason = "LLM explicitly returned null for faction name match"

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                current_delay = 2 * (2 ** attempt) + random.uniform(0, 1)
                await asyncio.sleep(current_delay)

        result_data = {
            "best_match": best_match,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }

        cache_key = request.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data

    async def get_subculture_assignment(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets a subculture assignment for a single request from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_SUBCULTURE_RETRIES = 3
        chosen_subculture = None
        # --- Laya gate (plan jev §15.4 #9: subculture assignment) ---
        _laya_result = await self._laya_decide(
            laya_decision_adapter.decide_subculture, request,
            request.get('validation_pool'), "chosen_subculture")
        if _laya_result is not None:
            return request['id'], _laya_result
        # --- END Laya gate ---

        for attempt in range(MAX_SUBCULTURE_RETRIES):
            prompt = self._build_subculture_assignment_prompt(request, time_period_context, mod_context, response_model=llm_response_models.SubcultureResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            temp_chosen_subculture = None
            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request['id'], model_used=self.last_model_used)
                if response_data is not None:
                    if isinstance(response_data, dict):
                        temp_chosen_subculture = response_data.get("chosen_subculture")
                        # NEW LOGIC: If we successfully parsed JSON and it contains the key (even if None), break
                        if "chosen_subculture" in response_data:
                            # Valid JSON with explicit key - accept the value (even if None)
                            chosen_subculture = temp_chosen_subculture
                            break
                    else:
                        failure_reason = f"LLM returned unexpected data type: {type(response_data)}"
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response"
            else:
                failure_reason = "LLM call returned no content"

            # Validation (only if we have a non-null value)
            if temp_chosen_subculture is not None:
                available_subcultures = request.get('validation_pool', [])
                if available_subcultures and temp_chosen_subculture in available_subcultures:
                    chosen_subculture = temp_chosen_subculture
                    print(f"  -> SUCCESS: LLM assigned subculture '{chosen_subculture}' for request {request['id']} on attempt {attempt + 1}.")
                    break  # Success, exit retry loop
                else:
                    failure_reason = f"LLM suggested invalid subculture '{temp_chosen_subculture}' (not in available list)"
            elif not failure_reason and response_content: # If temp_chosen_subculture is None but we had valid JSON
                failure_reason = "LLM explicitly returned null for subculture assignment"

            # Log failure and decide whether to retry
            if attempt < MAX_SUBCULTURE_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request['id']} on attempt {attempt + 1}{model_log}. Retrying...")
                current_delay = 2 * (2 ** attempt) + random.uniform(0, 1)
                await asyncio.sleep(current_delay)  # Exponential backoff with jitter
            else:
                print(f"  -> ERROR: Failed to get a valid subculture for request {request['id']} after {MAX_SUBCULTURE_RETRIES} attempts. Reason: {failure_reason}")

        result_data = {
            "chosen_subculture": chosen_subculture,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }

        cache_key = request.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request['id'], result_data

    def _build_multi_subculture_assignment_prompt(self, request, time_period_context, mod_context, tools=None):
        """Builds a prompt assigning subcultures to multiple factions in one call (R13).

        Static content (role, rules, subculture list) is emitted FIRST and variable
        data (faction list) LAST, so provider-side prompt caching can hit on the
        shared preamble across group requests.
        """
        factions = request.get('factions', [])
        available_subcultures = request.get('available_subcultures', [])

        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'. "
            "Your task is to assign the most culturally and thematically appropriate subculture to EACH "
            "of the factions listed below.\n\n"
            "**Rules:**\n"
            "1.  Analyze each faction's name and the time period context.\n"
            "2.  Select the single best subculture from the 'Available Subcultures' list that is the "
            "closest thematic and cultural match for that faction.\n"
            "3.  You MUST choose a subculture from the provided list. Do not invent a new one. If no match "
            "is perfect, choose the most plausible option.\n"
            "4.  You MUST NOT return null. Always select the best possible fit from the list.\n"
        )

        prompt += "\n**Available Subcultures:**\n"
        if available_subcultures:
            for subculture in sorted(available_subcultures):
                prompt += f"- {subculture}\n"
        else:
            prompt += "None (This indicates a problem, please choose a generic subculture like 'roman' or 'barbarian').\n"

        prompt += f"\n**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n"

        prompt += f"{PROMPT_CACHE_BREAK}"
        prompt += "\n**Factions to Assign (id | faction name):**\n"
        for fitem in factions:
            prompt += f"- ID: {fitem.get('id', 'N/A')} | Faction: {fitem.get('faction', 'N/A')}\n"

        prompt += (
            "\n**Output Format (STRICT):**\n"
            "- Do NOT call any tools. You already have all the information you need.\n"
            "- Respond with ONLY a single JSON object. No prose, no markdown fences, no explanation.\n"
            "- The JSON object MUST have exactly one top-level key: \"assignments\".\n"
            "- The value of \"assignments\" MUST be an object mapping each faction name (copied EXACTLY as "
            "shown above) to its chosen subculture.\n"
            "- Do NOT wrap the result in any other key. Do NOT return a list.\n"
            "\nCorrect response shape:\n"
            "{\"assignments\": {\"Franks\": \"frankish\", \"Nords\": \"norse\"}}\n"
        )
        return prompt

    @timed_function("get_multi_subculture_assignments")
    async def get_multi_subculture_assignments(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Assigns subcultures to multiple factions in a single LLM call (R13).
        Returns (request_id, result_data) where result_data['assignments'] maps
        faction_name -> chosen subculture (or None when the group call failed).
        """
        MAX_RETRIES = 2
        request_id = request['id']
        assignments = {}
        available_subcultures = set(request.get('available_subcultures', []))
        faction_names = [f.get('faction') for f in request.get('factions', [])]

        # --- Laya gate (plan jev §15.4 #10: multi subculture assignments, per-faction) ---
        if self.use_laya and available_subcultures:
            from mapper_tools import laya_decision_adapter as _laya
            for _fitem in request.get('factions', []):
                _fname = _fitem.get('faction')
                _sub = dict(request)
                _sub['id'] = f"{request_id}|{_fname}"
                _sub['faction'] = _fname
                _sub['validation_pool'] = list(available_subcultures)
                _res = await self._laya_decide(_laya.decide_subculture, _sub,
                                                available_subcultures, "chosen_subculture")
                if _res is not None:
                    assignments[_fname] = _res["chosen_subculture"]
            if assignments and len(assignments) == len(faction_names):
                _ts = datetime.datetime.utcnow().isoformat()
                _result_data = {"assignments": assignments, "timestamp": _ts, "engine": "laya"}
                _ck = request.get('cache_key')
                if _ck:
                    with self.cache_lock:
                        self.cache[_ck] = _result_data
                    self.schedule_cache_save()
                return request_id, _result_data
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_multi_subculture_assignment_prompt(request, time_period_context, mod_context, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            failure_reason = ""
            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                raw = None
                if isinstance(response_data, dict):
                    if "assignments" in response_data:
                        raw = response_data.get("assignments") or {}
                    else:
                        # Fallback: some models return the mapping under a different
                        # wrapper key, or as a bare {faction: subculture} object.
                        for alt_key in ("results", "subcultures", "data"):
                            if isinstance(response_data.get(alt_key), dict):
                                raw = response_data[alt_key]
                                break
                        if raw is None and faction_names and any(k in response_data for k in faction_names):
                            raw = response_data
                if isinstance(raw, dict):
                    validated = {}
                    invalid = False
                    for fname in faction_names:
                        subculture = raw.get(fname)
                        if subculture in available_subcultures:
                            validated[fname] = subculture
                        else:
                            failure_reason = f"LLM suggested invalid subculture '{subculture}' for faction '{fname}'"
                            invalid = True
                            break
                    if not invalid:
                        assignments = validated
                        break
                else:
                    failure_reason = "Could not find or parse JSON block with an 'assignments' mapping in LLM response."
            else:
                failure_reason = "LLM call returned no content."

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                await asyncio.sleep(1 * (2 ** attempt) + random.uniform(0, 1))

        timestamp = datetime.datetime.utcnow().isoformat()
        result_data = {
            "assignments": assignments,
            "timestamp": timestamp
        }

        cache_key = request.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data

    async def get_batch_preset_assignments(self, batch, time_period_context, mod_context, prompt_builder_func, response_model, llm_threads=1, tools=None, tool_executor=None):
        """
        A generic, parallel function to get preset assignments for a batch of requests.
        It processes requests concurrently using asyncio.gather.
        """
        if not self.network_calls_enabled:
            print("LLM network calls are disabled. Cannot process preset assignments.")
            return {}

        # Filter requests against cache
        cached_results_full, uncached_requests, cache_modified = self.filter_requests_against_cache(batch)
        if cache_modified:
            self.schedule_cache_save()

        # Initialize results with cached entries, keeping the full dictionary structure.
        results = cached_results_full

        # If all requests were cached, return immediately
        # --- Laya gate (plan jev §15.4 #11: batch preset assignments, per-request) ---
        # Covers all 5 preset sections (#22-#26) since they funnel through this method.
        if self.use_laya:
            from mapper_tools import laya_decision_adapter as _laya
            _laya_applied = {}
            _remaining = []
            for _req in uncached_requests:
                _pool = _req.get('preset_pool', [])
                if not _pool:
                    _remaining.append(_req)
                    continue
                _res = await self._laya_decide(_laya.decide_preset, _req, _pool, "chosen_preset")
                if _res is not None:
                    _laya_applied[_req['id']] = _res
                    _ck = _req.get('cache_key')
                    if _ck:
                        with self.cache_lock:
                            self.cache[_ck] = _res
                else:
                    _remaining.append(_req)
            if _laya_applied:
                results.update(_laya_applied)
                self.schedule_cache_save()
                uncached_requests = _remaining
                if not uncached_requests:
                    return results
        # --- END Laya gate ---

        if not uncached_requests:
            return results

        print(f"  -> Found {len(results)} valid cached results. {len(uncached_requests)} requests require LLM call.")

        # Process uncached requests in parallel
        network_results = {}
        if uncached_requests:
            print(f"  -> Submitting {len(uncached_requests)} preset assignment requests to LLM...")

            total_tasks = len(uncached_requests)
            completed_tasks = 0
            async def track_task(req):
                nonlocal completed_tasks
                res = await self._get_single_preset_assignment(req, time_period_context, mod_context, prompt_builder_func, response_model, tools=tools, tool_executor=tool_executor)
                completed_tasks += 1
                print(f"  -> Processed preset assignment request ({completed_tasks}/{total_tasks}).")
                return res

            tasks = [
                track_task(req)
                for req in uncached_requests
            ]

            results_list = await asyncio.gather(*tasks, return_exceptions=True)

            network_results_list = []
            for i, res in enumerate(results_list):
                req_id = uncached_requests[i]['id']
                if isinstance(res, BaseException):
                    print(f"  -> ERROR: A preset assignment request for '{req_id}' generated an exception: {res}")
                    # Use the original request ID for the result list
                    network_results_list.append((req_id, {"chosen_preset": None, "timestamp": datetime.datetime.utcnow().isoformat()}))
                else:
                    try:
                        req_id_from_future, chosen_preset = res
                        result_dict = {
                            "chosen_preset": chosen_preset,
                            "timestamp": datetime.datetime.utcnow().isoformat()
                        }
                        network_results_list.append((req_id_from_future, result_dict))
                    except (TypeError, ValueError) as e:
                        print(f"  -> ERROR: Could not unpack result for preset assignment request '{req_id}': {res}. Error: {e}")
                        network_results_list.append((req_id, {"chosen_preset": None, "timestamp": datetime.datetime.utcnow().isoformat()}))
                        continue

            # Convert list of tuples to dictionary keyed by request ID
            network_results_by_id = dict(network_results_list)

            # Update cache using the correct cache_key
            if network_results_by_id:
                request_map = {req['id']: req for req in uncached_requests}
                with self.cache_lock:
                    for req_id, result_data in network_results_by_id.items():
                        original_req = request_map.get(req_id)
                        if original_req and original_req.get('cache_key'):
                            self.cache[original_req['cache_key']] = result_data
                self.schedule_cache_save()

        # Merge cached and network results (keyed by request ID)
        results.update(network_results_by_id)
        return results

    async def get_batch_settlement_assignments(self, batch, time_period_context, mod_context, llm_threads=1, tools=None, tool_executor=None):
        """
        Gets settlement assignments for a batch of requests from the LLM.
        """
        llm_results = await self.get_batch_preset_assignments(batch, time_period_context, mod_context, self._build_settlement_assignment_prompt, llm_response_models.PresetResponse, llm_threads, tools=tools, tool_executor=tool_executor)

        final_results = {}
        for req_id, result_data in llm_results.items():
            chosen_preset = result_data.get("chosen_preset")
            final_results[req_id] = {
                "chosen_preset": chosen_preset,
                "confidence_score": 5 if chosen_preset else 0
            }

        return final_results

    async def get_batch_land_bridge_assignments(self, batch, time_period_context, mod_context, llm_threads=1, tools=None, tool_executor=None):
        """Gets land bridge assignments for a batch of requests from the LLM."""
        return await self.get_batch_preset_assignments(batch, time_period_context, mod_context, self._build_land_bridge_assignment_prompt, llm_response_models.PresetResponse, llm_threads, tools=tools, tool_executor=tool_executor)

    async def get_batch_coastal_battle_assignments(self, batch, time_period_context, mod_context, llm_threads=1, tools=None, tool_executor=None):
        """Gets coastal battle assignments for a batch of requests from the LLM."""
        return await self.get_batch_preset_assignments(batch, time_period_context, mod_context, self._build_coastal_battle_assignment_prompt, llm_response_models.PresetResponse, llm_threads, tools=tools, tool_executor=tool_executor)

    async def get_batch_building_assignments(self, batch, time_period_context, mod_context, llm_threads=1, tools=None, tool_executor=None):
        """Gets historic building assignments for a batch of requests from the LLM."""
        return await self.get_batch_preset_assignments(batch, time_period_context, mod_context, self._build_building_assignment_prompt, llm_response_models.PresetResponse, llm_threads, tools=tools, tool_executor=tool_executor)

    async def get_batch_terrain_assignments(self, batch, time_period_context, mod_context, llm_threads=1, tools=None, tool_executor=None):
        """Gets normal terrain assignments for a batch of requests from the LLM."""
        return await self.get_batch_preset_assignments(batch, time_period_context, mod_context, self._build_terrain_assignment_prompt, llm_response_models.PresetResponse, llm_threads, tools=tools, tool_executor=tool_executor)



    @timed_function("get_culture_heritage_faction_match")
    async def get_culture_heritage_faction_match(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets the best faction match for a culture or heritage from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        chosen_faction = None
        request_id = request['id']

        # --- Laya gate (plan jev §15.4 #20: culture/heritage -> faction match) ---
        _laya_result = await self._laya_decide(
            laya_decision_adapter.decide_faction_assignment, request,
            request.get('validation_pool') or request.get('faction_pool'), "chosen_faction")
        if _laya_result is not None:
            return request_id, _laya_result
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_culture_heritage_faction_match_prompt(request, time_period_context, mod_context, llm_response_models.FactionAssignmentResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            temp_match = None
            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if response_data is not None:
                    if isinstance(response_data, dict):
                        temp_match = response_data.get("chosen_faction")
                        # Valid JSON with explicit key - accept the value (even if None)
                        if "chosen_faction" in response_data:
                            chosen_faction = temp_match
                            break
                    else:
                        failure_reason = f"LLM returned unexpected data type: {type(response_data)}"
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response"
            else:
                failure_reason = "LLM call returned no content"

            # Validation (only if we have a non-null value)
            valid_factions = request.get('validation_pool', [])
            if temp_match is not None:
                if temp_match in valid_factions:
                    chosen_faction = temp_match
                    break
                else:
                    failure_reason = f"LLM returned invalid faction key '{temp_match}' (not in validation pool)"
            elif not failure_reason and response_content: # If temp_match is None but we had valid JSON
                failure_reason = "LLM explicitly returned null for match"

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                current_delay = 0.5 * (2 ** attempt) + random.uniform(0, 0.5)
                await asyncio.sleep(current_delay)

        result_data = {
            "chosen_faction": chosen_faction,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }

        cache_key = request.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data

    def _build_culture_heritage_faction_match_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a prompt for matching a CK3 culture/heritage to an {self._get_total_war_game_name()} faction key."""
        item_name = request.get('item_name', 'N/A')
        item_type = request.get('item_type', 'item') # 'culture' or 'heritage'
        faction_pool = request.get('faction_pool', [])

        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            f"Your task is to match a Crusader Kings 3 (CK3) {item_type} to its most appropriate {self._get_total_war_game_name()} faction key from a provided list.\n\n"
        )
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += f"**CK3 {item_type.title()} Name to Match:** {item_name}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += "**Available Faction Keys (those with units):**\n"
        if faction_pool:
            # Limit display to avoid excessively long prompts
            MAX_TO_SEND = 300
            if len(faction_pool) > MAX_TO_SEND:
                sampled = random.sample(faction_pool, MAX_TO_SEND)
                prompt += f"(Showing a random sample of {MAX_TO_SEND} out of {len(faction_pool)} total keys)\n"
                for key in sorted(sampled):
                    prompt += f"- {key}\n"
            else:
                for key in sorted(faction_pool):
                    prompt += f"- {key}\n"
        else:
            prompt += "None\n"

        prompt += (
            "\n**Instructions:**\n"
            f"1. Analyze the {item_type} name and the time period context.\n"
            "2. Select the single best faction key from the provided list that is the closest thematic and cultural match.\n"
            "3. You MUST choose a key from the provided list. Do not invent a new one.\n"
            "4. Provide your answer in a JSON block with the key 'chosen_faction'. Example: {\"chosen_faction\": \"att_fact_franks\"}.\n"
            "5. If no key is a good match, provide null. Example: {\"chosen_faction\": null}.\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    @timed_function("get_semantic_faction_matches")
    async def get_semantic_faction_matches(self, request, time_period_context, mod_context, tools,
                                           tool_executor):
        """
        Gets up to 5 most similar populated factions for an empty faction from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        similar_factions = []
        request_id = request['id']

        # --- Laya gate (plan jev §15.4 #25: semantic faction matches, per populated faction) ---
        if self.use_laya:
            from mapper_tools import laya_decision_adapter as _laya
            _pool = [f.get('name') for f in request.get('populated_factions', []) if f.get('name')]
            if _pool:
                _sub = dict(request)
                _sub['id'] = f"{request_id}|semantic"
                _sub['faction_pool'] = _pool
                _res = await self._laya_decide(_laya.decide_faction_assignment, _sub, _pool, "similar_factions")
                if _res is not None:
                    return request_id, {"similar_factions": _res["similar_factions"],
                                        "timestamp": datetime.datetime.utcnow().isoformat(), "engine": "laya"}
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_semantic_faction_match_prompt(request, time_period_context, mod_context, llm_response_models.SemanticFactionMatchResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            temp_matches = None
            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if response_data is not None:
                    if isinstance(response_data, dict):
                        temp_matches = response_data.get("similar_factions")
                        if "similar_factions" in response_data:
                            similar_factions = temp_matches if isinstance(temp_matches, list) else []
                            break
                    else:
                        failure_reason = f"LLM returned unexpected data type: {type(response_data)}"
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response"
            else:
                failure_reason = "LLM call returned no content"

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                current_delay = 2 * (2 ** attempt) + random.uniform(0, 1)
                await asyncio.sleep(current_delay)

        result_data = {
            "similar_factions": similar_factions,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }

        cache_key = request.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data

    def _build_semantic_faction_match_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a prompt for finding similar factions based on culture and heritage."""
        faction_name = request.get('faction_name', 'N/A')
        subculture = request.get('subculture', 'N/A')
        heritage = request.get('heritage', 'N/A')
        populated_factions = request.get('populated_factions', [])

        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to find up to 5 culturally and thematically similar factions to a target faction.\n\n"
        )
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += f"**Target Faction:** {faction_name}\n"
        prompt += f"**Subculture:** {subculture}\n"
        prompt += f"**Heritage:** {heritage}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += "**Available Populated Factions:**\n"
        for f in populated_factions:
            prompt += f"- {f['name']} (Subculture: {f.get('subculture', 'N/A')}, Heritage: {f.get('heritage', 'N/A')})\n"

        prompt += (
            "\n**Instructions:**\n"
            "1. Analyze the target faction's name, subculture, and heritage.\n"
            "2. Select at least 1 and up to 5 best matches from the 'Available Populated Factions' list that are the closest thematic and cultural matches.\n"
            "3. Prioritize matches with the same heritage, then the same subculture.\n"
            "4. Provide your answer in a JSON block with the key 'similar_factions' as a list of names.\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Example: {\"similar_factions\": [\"Frankish\", \"Saxon\", \"Lombard\", \"Gothic\", \"Alamanni\"]}\n"
        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt


    @timed_function("get_cultural_prefix_inference")
    async def get_cultural_prefix_inference(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Infers 1-10 culturally appropriate unit-key prefixes for a faction that lacks a
        deterministic prefix signature. The LLM may only choose from the candidate list
        provided in the request. Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        request_id = request['id']
        chosen_prefixes = []

        # Check cache first
        cache_key = request.get('cache_key')
        if cache_key and not self.force_refresh:
            with self.cache_lock:
                cached_entry = self.cache.get(cache_key)
            if cached_entry is not None:
                return request_id, cached_entry

        candidate_prefixes = set(request.get('validation_pool', []))
        candidate_by_lower = {p.lower(): p for p in candidate_prefixes}

        # --- Laya gate (plan jev §15.4 #16: cultural prefix inference) ---
        if self.use_laya and candidate_prefixes:
            from mapper_tools import laya_decision_adapter as _laya
            _decision = await _laya.decide_prefixes(request, self)
            if _decision is not None and _decision.route == "auto" and not _decision.abstain and _decision.choice:
                _valid = []
                _seen = set()
                for _p in _decision.choice:
                    if not isinstance(_p, str):
                        continue
                    _resolved = _p if _p in candidate_prefixes else candidate_by_lower.get(_p.lower())
                    if _resolved and _resolved not in _seen:
                        _seen.add(_resolved)
                        _valid.append(_resolved)
                    if len(_valid) >= 10:
                        break
                if _valid:
                    _laya_result = {"chosen_prefixes": _valid,
                                    "timestamp": datetime.datetime.utcnow().isoformat(), "engine": "laya"}
                    _ck = request.get('cache_key')
                    if _ck:
                        with self.cache_lock:
                            self.cache[_ck] = _laya_result
                        self.schedule_cache_save()
                    return request_id, _laya_result
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_cultural_prefix_inference_prompt(request, time_period_context, mod_context, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            temp_prefixes = None
            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if response_data is not None:
                    if isinstance(response_data, dict):
                        temp_prefixes = response_data.get("chosen_prefixes")
                        if "chosen_prefixes" in response_data:
                            # Validate: non-empty list; resolve case-insensitively against
                            # the candidate list, dedupe, and cap at 10.
                            if isinstance(temp_prefixes, list) and temp_prefixes:
                                valid = []
                                seen = set()
                                for p in temp_prefixes:
                                    if not isinstance(p, str):
                                        continue
                                    resolved = p if p in candidate_prefixes else candidate_by_lower.get(p.lower())
                                    if resolved and resolved not in seen:
                                        seen.add(resolved)
                                        valid.append(resolved)
                                    if len(valid) >= 10:
                                        break
                                if valid:
                                    chosen_prefixes = valid
                                    break
                                failure_reason = "LLM chose no valid prefixes from the candidate list"
                            elif not isinstance(temp_prefixes, list):
                                failure_reason = "LLM 'chosen_prefixes' value is not a list."
                            else:
                                failure_reason = "LLM returned an empty prefix list."
                        else:
                            failure_reason = "Could not find 'chosen_prefixes' key in LLM response."
                    else:
                        failure_reason = f"LLM returned unexpected data type: {type(response_data)}"
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response"
            else:
                failure_reason = "LLM call returned no content"

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                await asyncio.sleep(1 * (2 ** attempt) + random.uniform(0, 1))

        result_data = {
            "chosen_prefixes": chosen_prefixes,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }

        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data

    def _build_cultural_prefix_inference_prompt(self, request, time_period_context, mod_context, tools=None):
        """Builds a prompt for inferring a faction's cultural unit-key prefixes."""
        faction_name = request.get('faction_name', 'N/A')
        subculture = request.get('subculture')
        heritage = request.get('heritage')
        prefix_counts = request.get('prefix_counts', {})
        has_pool = request.get('has_pool', True)

        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to identify the culturally appropriate unit-key prefixes for a faction, choosing ONLY from the provided candidate list.\n\n"
        )
        prompt += self._build_tools_section(tools)
        prompt += f"**Faction Name:** {faction_name}\n"
        if subculture:
            prompt += f"**Subculture:** {subculture}\n"
        if heritage:
            prompt += f"**Heritage:** {heritage}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        if has_pool:
            prompt += (
                "**Candidate Unit-Key Prefixes (from this faction's unit pool, with occurrence counts):**\n"
                "The counts show how many of the faction's pool units carry each prefix. Prefixes of different "
                "depths are listed (e.g. 'cha_vik_' is more specific than 'cha_'); prefer the most specific "
                "prefix that matches the faction's culture.\n"
            )
        else:
            prompt += (
                "**Candidate Unit-Key Prefixes (from the entire game, with global occurrence counts):**\n"
                "This faction currently has NO culturally linked unit pool. Choose the prefixes that best match "
                "its cultural identity based on its name, subculture, and heritage. Prefixes of different depths "
                "are listed (e.g. 'cha_vik_' is more specific than 'cha_'); prefer specific cultural prefixes "
                "over generic game-wide ones.\n"
            )
        if prefix_counts:
            for prefix in sorted(prefix_counts.keys()):
                prompt += f"- {prefix} ({prefix_counts[prefix]})\n"
        else:
            prompt += "None\n"

        prompt += (
            "\n**Instructions:**\n"
            "1.  Analyze the faction's cultural identity from its name, subculture, and heritage.\n"
            "2.  Select between 1 and 10 prefixes from the candidate list that best represent this faction's culture.\n"
            "3.  Prefer specific cultural prefixes (e.g. 'cha_vik_' for Norse/Viking) over broad game-wide ones.\n"
            "4.  You MUST choose only from the provided list. Do not invent prefixes.\n"
            "5.  Provide your answer in a JSON block with the key 'chosen_prefixes' as a list of prefix strings.\n"
            "Example: {\"chosen_prefixes\": [\"cha_vik_\", \"nor_\"]}\n"
            "Your response must contain nothing but the JSON block.\n"
        )
        return prompt


    def _build_multi_cultural_prefix_inference_prompt(self, request, time_period_context, mod_context, tools=None):
        """Builds a prompt inferring cultural unit-key prefixes for multiple factions in one call."""
        factions = request.get('factions', [])

        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to identify the culturally appropriate unit-key prefixes for EACH faction listed below, "
            "choosing ONLY from that faction's provided candidate list.\n\n"
        )
        prompt += self._build_tools_section(tools)
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        for fitem in factions:
            f_name = fitem.get('faction_name', 'N/A')
            prompt += f"\n=== Faction: {f_name} ===\n"
            if fitem.get('subculture'):
                prompt += f"**Subculture:** {fitem.get('subculture')}\n"
            if fitem.get('heritage'):
                prompt += f"**Heritage:** {fitem.get('heritage')}\n"
            if fitem.get('has_pool', True):
                prompt += "**Candidate Unit-Key Prefixes (from this faction's unit pool, with occurrence counts):**\n"
            else:
                prompt += "**Candidate Unit-Key Prefixes (from the entire game, with global occurrence counts):**\n"
            prefix_counts = fitem.get('prefix_counts', {})
            if prefix_counts:
                for prefix in sorted(prefix_counts.keys()):
                    prompt += f"- {prefix} ({prefix_counts[prefix]})\n"
            else:
                prompt += "None\n"

        prompt += (
            "\n**Instructions:**\n"
            "1.  For EACH faction above, analyze its cultural identity from its name, subculture, and heritage.\n"
            "2.  Select between 1 and 10 prefixes from that faction's candidate list that best represent its culture.\n"
            "3.  Prefer specific cultural prefixes (e.g. 'cha_vik_' for Norse/Viking) over broad game-wide ones.\n"
            "4.  You MUST choose only from each faction's provided list. Do not invent prefixes.\n"
            "5.  Provide your answer in a single JSON block with the key 'assignments', mapping EACH faction name "
            "exactly as written to its list of chosen prefix strings.\n"
            "Example: {\"assignments\": {\"Franks\": [\"att_fact_franks_\"], \"Nords\": [\"cha_vik_\", \"nor_\"]}}\n"
            "Your response must contain nothing but the JSON block.\n"
        )
        return prompt

    @timed_function("get_multi_cultural_prefix_inference")
    async def get_multi_cultural_prefix_inference(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Infers cultural unit-key prefixes for multiple factions in a single LLM call.
        Returns (request_id, {faction_name: [prefixes]}). Invalid/unknown entries are omitted.
        """
        MAX_RETRIES = 2
        request_id = request['id']
        factions = request.get('factions', [])
        faction_names = [f.get('faction_name') for f in factions]
        # Per-faction candidate sets, for validating each faction's chosen prefixes.
        candidate_by_faction = {f.get('faction_name'): set(f.get('prefix_counts', {}).keys()) for f in factions}
        assignments = {}

        cache_key = request.get('cache_key')
        if cache_key and not self.force_refresh:
            with self.cache_lock:
                cached_entry = self.cache.get(cache_key)
            if cached_entry is not None:
                return request_id, cached_entry

        # --- Laya gate (plan jev §15.4 #17: multi prefix inference, per-faction) ---
        if self.use_laya:
            from mapper_tools import laya_decision_adapter as _laya
            for _fitem in factions:
                _fname = _fitem.get('faction_name')
                _cands = candidate_by_faction.get(_fname, set())
                if not _cands:
                    continue
                _sub = dict(_fitem)
                _sub['id'] = f"{request_id}|{_fname}"
                _sub['validation_pool'] = list(_cands)
                _decision = await _laya.decide_prefixes(_sub, self)
                if _decision is not None and _decision.route == "auto" and not _decision.abstain and _decision.choice:
                    _cand_lower = {p.lower(): p for p in _cands}
                    _valid = []
                    _seen = set()
                    for _p in _decision.choice:
                        if not isinstance(_p, str):
                            continue
                        _resolved = _p if _p in _cands else _cand_lower.get(_p.lower())
                        if _resolved and _resolved not in _seen:
                            _seen.add(_resolved)
                            _valid.append(_resolved)
                        if len(_valid) >= 10:
                            break
                    if _valid:
                        assignments[_fname] = _valid
            if assignments and len(assignments) == len(faction_names):
                _result_data = {"assignments": assignments,
                                "timestamp": datetime.datetime.utcnow().isoformat(), "engine": "laya"}
                _ck = request.get('cache_key')
                if _ck:
                    with self.cache_lock:
                        self.cache[_ck] = _result_data
                    self.schedule_cache_save()
                return request_id, _result_data
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_multi_cultural_prefix_inference_prompt(request, time_period_context, mod_context, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            failure_reason = ""
            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                raw = None
                if isinstance(response_data, dict):
                    if "assignments" in response_data:
                        raw = response_data.get("assignments")
                    elif any(fn in response_data for fn in faction_names):
                        raw = response_data  # Fallback: bare mapping of faction -> prefixes
                if isinstance(raw, dict):
                    validated = {}
                    for f_name in faction_names:
                        chosen = raw.get(f_name)
                        if not isinstance(chosen, list):
                            continue
                        candidates = candidate_by_faction.get(f_name, set())
                        candidates_lower = {p.lower(): p for p in candidates}
                        valid = []
                        seen = set()
                        for p in chosen:
                            if not isinstance(p, str):
                                continue
                            resolved = p if p in candidates else candidates_lower.get(p.lower())
                            if resolved and resolved not in seen:
                                seen.add(resolved)
                                valid.append(resolved)
                            if len(valid) >= 10:
                                break
                        if valid:
                            validated[f_name] = valid
                    assignments = validated
                    break
                failure_reason = "Could not find or parse JSON block with an 'assignments' mapping in LLM response."
            else:
                failure_reason = "LLM call returned no content."

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                await asyncio.sleep(1 * (2 ** attempt) + random.uniform(0, 1))

        result_data = {
            "assignments": assignments,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data

    @timed_function("get_pool_curation")
    async def get_pool_curation(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets a list of units to remove from a working pool from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        units_to_remove = []
        request_id = request['id']

        # --- Laya gate (plan jev §15.4 #8: pool curation, per-unit noul) ---
        if self.use_laya and request.get('working_pool_details'):
            from mapper_tools import laya_decision_adapter as _laya
            _decision = await _laya.decide_pool_curation(request, self)
            if _decision is not None and _decision.route == "auto" and not _decision.abstain:
                _laya_result = {"units_to_remove": _decision.choice or [],
                                "timestamp": datetime.datetime.utcnow().isoformat(), "engine": "laya"}
                _ck = request.get('cache_key')
                if _ck:
                    with self.cache_lock:
                        self.cache[_ck] = _laya_result
                    self.schedule_cache_save()
                return request_id, _laya_result
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_pool_curation_prompt(request, time_period_context, mod_context, llm_response_models.PoolCurationResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            temp_list = None
            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if response_data is not None and isinstance(response_data, dict):
                    temp_list = response_data.get("units_to_remove")
                    if "units_to_remove" in response_data:
                        units_to_remove = temp_list if isinstance(temp_list, list) else []
                        break
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response"
            else:
                failure_reason = "LLM call returned no content"

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                await asyncio.sleep(1 * (2 ** attempt) + random.uniform(0, 1))

        result_data = {
            "units_to_remove": units_to_remove,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }

        cache_key = request.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data

    def _build_pool_curation_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a prompt for curating/pruning a faction's working unit pool."""
        faction_names = request.get('faction_names', [request.get('faction_name', 'N/A')])
        subculture = request.get('subculture', 'N/A')
        heritage = request.get('heritage', 'N/A')
        working_pool_details = request.get('working_pool_details', [])

        prompt = (
            "You are a military historian and an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to review a list of potential units for a group of related factions and identify any that are thematically or culturally inappropriate.\n\n"
        )
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += f"**Faction(s) to Review:** {', '.join(faction_names)}\n"
        prompt += f"**Cultural Context:** Subculture: {subculture}, Heritage: {heritage}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += "**Unit Pool to Review:**\n"
        prompt += "The following is a list of units being considered for this faction's army. Please identify any that do not fit.\n"
        MAX_POOL_DETAILS = 300
        if len(working_pool_details) > MAX_POOL_DETAILS:
            prompt += f"(Showing a sample of {MAX_POOL_DETAILS} out of {len(working_pool_details)} total units)\n"
            working_pool_details = working_pool_details[:MAX_POOL_DETAILS]
        for unit_details in working_pool_details:
            prompt += f"- {unit_details}\n"

        prompt += (
            "\n**Instructions:**\n"
            "1.  Analyze the cultural identity based on the faction name(s), subculture, and heritage.\n"
            "2.  Review each unit in the list. Identify units that are clear cultural or thematic mismatches (e.g., Roman Legionaries for a Viking faction, desert camels for a Scottish faction, fantasy units in a historical context).\n"
            "3.  Return a JSON list of the `unit_keys` for only the units that should be **removed** from the pool.\n"
            "4.  Provide your answer in a JSON block with the key 'units_to_remove'.\n"
            "Example: {\"units_to_remove\": [\"att_rom_legio_comitatenses\", \"att_nom_camel_raiders\"]}\n"
            "5.  If all units in the pool are appropriate, return an empty list: {\"units_to_remove\": []}\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    @timed_function("get_pool_generation")
    async def get_pool_generation(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Gets a curated list of units from a semantically relevant pool from the LLM.
        Returns a tuple of (request_id, result_data).
        """
        MAX_RETRIES = 2
        generated_pool = []
        request_id = request['id']

        for attempt in range(MAX_RETRIES):
            prompt = self._build_pool_generation_prompt(request, time_period_context, mod_context, llm_response_models.PoolGenerationResponse, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            temp_list = None
            failure_reason = ""

            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                if response_data is not None and isinstance(response_data, dict):
                    temp_list = response_data.get("generated_pool")
                    if "generated_pool" in response_data:
                        generated_pool = temp_list if isinstance(temp_list, list) else []
                        break
                else:
                    failure_reason = "Could not find or parse JSON block in LLM response"
            else:
                failure_reason = "LLM call returned no content"

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                await asyncio.sleep(1 * (2 ** attempt) + random.uniform(0, 1))

        result_data = {
            "generated_pool": generated_pool,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }

        cache_key = request.get('cache_key')
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, result_data

    def _build_pool_generation_prompt(self, request, time_period_context, mod_context, response_model, tools=None):
        """Builds a prompt for generating a curated unit pool from a list of semantic matches."""
        faction_name = request.get('faction_name', 'N/A')
        subculture = request.get('subculture', 'N/A')
        heritage = request.get('heritage', 'N/A')
        semantic_matches = request.get('semantic_matches', [])

        prompt = (
            "You are a military historian and an expert game designer for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to create a cohesive and balanced army roster for a faction from a pre-filtered list of thematically similar units.\n\n"
        )
        if tools:
            prompt += "**Available Tools:**\n"
            prompt += "You have access to the following tools to help you gather more information. To use a tool, respond with a tool call in the specified format.\n\n"
            for tool in tools:
                tool_func = tool.get('function', {})
                prompt += f"- **Tool:** `{tool_func.get('name', 'N/A')}`\n"
                prompt += f"  - **Description:** {tool_func.get('description', 'No description.')}\n"
            prompt += "\n"
        prompt += f"**Faction to Build Roster For:** {faction_name}\n"
        prompt += f"**Cultural Context:** Subculture: {subculture}, Heritage: {heritage}\n"
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += "**Candidate Units (Pre-filtered by Semantic Similarity):**\n"
        prompt += "The following units have been identified as thematically relevant. Your job is to select the best 20-30 to form a complete roster.\n"
        for unit_details in semantic_matches:
            prompt += f"- {unit_details}\n"

        prompt += (
            "\n**Instructions:**\n"
            "1.  Analyze the faction's cultural identity and the provided list of candidate units.\n"
            "2.  Select between 20 and 30 of the best units to create a balanced and culturally authentic army. The roster should include a mix of infantry (spears, swords, axes), cavalry (melee, shock, ranged), and ranged units (archers, skirmishers).\n"
            "3.  Prioritize units that are most iconic or representative of the faction's culture.\n"
            "4.  Return a JSON list of the `unit_keys` for the units you have selected for the final pool.\n"
            "5.  Provide your answer in a JSON block with the key 'generated_pool'.\n"
            "Example: {\"generated_pool\": [\"att_fact_franks_royal_anstrutiones\", \"att_fact_franks_francisca_heba\", \"att_west_levy_spearmen\"]}\n"
            "6.  If you cannot form a reasonable roster from the provided units, return an empty list: {\"generated_pool\": []}\n"
        )

        schema = response_model.model_json_schema()
        prompt += f"\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"

        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt


    @timed_function("get_unit_permission_inference")
    async def get_unit_permission_inference(self, request, time_period_context, mod_context, tools=None, tool_executor=None):
        """
        Infers which factions could field a batch of orphan units (no table permissions).
        STRICT output: {"assignments": {unit_key: [factions] | null}}. Fail-closed: a unit
        the LLM is unsure about gets null (no entry in the returned map). Caps at 5 factions
        per unit. MAX_RETRIES=2. Returns (request_id, {unit_key: [screen names]}).
        """
        MAX_RETRIES = 2
        request_id = request['id']
        unit_keys = request.get('orphan_units', [])
        faction_pool = set(request.get('faction_pool', []))

        # Cache-first: identical orphan batches are content-hashed by the orchestrator.
        cache_key = request.get('cache_key')
        if cache_key and not self.force_refresh:
            with self.cache_lock:
                cached_entry = self.cache.get(cache_key)
            if cached_entry is not None:
                return request_id, cached_entry.get('assignments') or {}

        assignments = {}
        # --- Laya gate (plan jev §15.4 #21: unit permission inference, per-orphan noul) ---
        if self.use_laya and unit_keys and faction_pool:
            from mapper_tools import laya_decision_adapter as _laya
            for _uk in unit_keys:
                _sub = dict(request)
                _sub['id'] = f"{request_id}|{_uk}"
                _sub['current_unit'] = _uk
                _sub['suggested_unit'] = _uk
                _decision = await _laya.decide_review_prescreen(_sub, self)
                if _decision is not None and _decision.route == "auto" and not _decision.abstain and ( _decision.noul or 0) >= 0.5:
                    assignments[_uk] = sorted(faction_pool)[:5]
            if assignments:
                _result_data = {"assignments": assignments,
                                "timestamp": datetime.datetime.utcnow().isoformat(), "engine": "laya"}
                _ck = request.get('cache_key')
                if _ck:
                    with self.cache_lock:
                        self.cache[_ck] = _result_data
                    self.schedule_cache_save()
                return request_id, assignments
        # --- END Laya gate ---

        for attempt in range(MAX_RETRIES):
            prompt = self._build_unit_permission_inference_prompt(request, time_period_context, mod_context, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)

            failure_reason = ""
            if response_content:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                raw = None
                if isinstance(response_data, dict):
                    if "assignments" in response_data:
                        raw = response_data.get("assignments") or {}
                    elif any(u in response_data for u in unit_keys):
                        raw = response_data  # Fallback: bare mapping of unit -> factions
                if isinstance(raw, dict):
                    validated = {}
                    for unit_key in unit_keys:
                        factions = raw.get(unit_key)
                        if not isinstance(factions, list):
                            continue  # null / missing / malformed -> fail-closed, omitted
                        known = [f for f in factions if f in faction_pool]
                        if known:
                            validated[unit_key] = known[:5]
                    assignments = validated
                    break
                failure_reason = "Could not find or parse JSON block with an 'assignments' mapping in LLM response."
            else:
                failure_reason = "LLM call returned no content."

            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                await asyncio.sleep(1 * (2 ** attempt) + random.uniform(0, 1))

        result_data = {
            "assignments": assignments,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()

        return request_id, assignments

    def _build_unit_permission_inference_prompt(self, request, time_period_context, mod_context, tools=None):
        """Builds a prompt inferring permitted factions for a batch of orphan units."""
        orphan_units = request.get('orphan_units', [])
        faction_pool = request.get('faction_pool', [])

        prompt = (
            "You are an expert assistant for the {self._get_total_war_game_name()} modding tool 'Crusader Conflicts'.\n"
            "Your task is to infer which {self._get_total_war_game_name()} factions could historically and thematically field each of the\n"
            "units listed below. These units have NO faction-permission data in the game tables, so your inference\n"
            "fills that gap.\n\n"
        )
        prompt += self._build_tools_section(tools)
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"

        prompt += "**Units to Infer (key | screen name | class | tier | description):**\n"
        for unit_key in orphan_units:
            name = self.unit_to_screen_name_map.get(unit_key, 'N/A')
            unit_class = self.unit_to_class_map.get(unit_key, 'N/A')
            tier = self.unit_to_tier_map.get(unit_key, 'N/A')
            desc = self.unit_to_description_map.get(unit_key, '')
            short_desc = (desc[:50] + '...') if len(desc) > 50 else desc
            desc_text = f" | {short_desc}" if short_desc else ""
            prompt += f"- {unit_key} | {name} | {unit_class} | {tier}{desc_text}\n"

        prompt += "\n**Available Faction Screen Names (choose ONLY from this list):**\n"
        for faction in sorted(faction_pool):
            prompt += f"- {faction}\n"

        prompt += (
            "\n**Instructions:**\n"
            "1.  For EACH unit key listed above, infer the factions that could plausibly field it based on its\n"
            "    name, class, and description (e.g., a 'Roman Legionaries' unit belongs to Roman factions).\n"
            "2.  Choose ONLY from the 'Available Faction Screen Names' list. Do not invent faction names.\n"
            "3.  List between 1 and 5 factions per unit, most plausible first.\n"
            "4.  FAIL-CLOSED: if you are unsure about a unit, use null for it. Never guess.\n"
            "5.  Provide your answer in a single JSON block with the key 'assignments', mapping EACH unit key\n"
            "    exactly as written to its list of faction screen names or null.\n"
            "Example: {\"assignments\": {\"att_rom_legio\": [\"Roman Empire\", \"Western Roman Empire\"], \"att_ger_warband\": null}}\n"
            "Your response must contain nothing but the JSON block.\n"
        )
        return prompt

    # ------------------------------------------------------------------
    # Title influence research (plan: top-10% title coverage, §9.3-§9.4)
    # ------------------------------------------------------------------

    def _build_title_influence_prompt(self, request, time_period_context, mod_context, tools=None):
        """Builds the title-influence research prompt.

        Static rubric first, PROMPT_CACHE_BREAK, then the variable title lines
        (so provider-side prompt caching hits on the shared preamble), and the
        MCP tools section so the model can research each title's historical,
        cultural, religious, and economic significance.
        """
        prompt = (
            "You are a medieval historian researching Crusader Kings 3 (CK3) landed titles for the "
            "modding tool 'Crusader Conflicts'.\n\n"
            "**Influence Rubric (score each title 0-100):**\n"
            "- 90-100: Profound historical weight (imperial capitals, holy cities of major faiths, "
            "the most significant trade republics, e.g. Rome, Constantinople, Jerusalem, Venice).\n"
            "- 70-89: Major regional significance (crusader states of great importance, premier "
            "cultural centers, sites of unique wonders, decisive major battlefields).\n"
            "- 40-69: Notable but secondary significance (important duchies/kingdoms, regional "
            "religious or economic centers).\n"
            "- 10-39: Minor significance (ordinary counties, small duchies, generic realms).\n"
            "- 0-9: No special significance.\n\n"
            "Score dimensions: historical weight, cultural importance, religious importance, "
            "and economic importance. Use the MCP tools below to research titles you are unsure "
            "about; do not guess when research is possible.\n\n"
            "**Significance tags (choose exactly one per title):** holy_city, major_trade_republic, "
            "imperial_capital, crusader_state, cultural_center, major_battlefield, unique_wonder, none.\n\n"
            "**Output Format (STRICT):**\n"
            "- Respond with ONLY a single JSON object. No prose, no markdown fences, no explanation.\n"
            "- The object MUST have exactly one top-level key: \"scores\", a list of objects.\n"
            "- Each object MUST have: \"title_key\" (copied EXACTLY as given), \"score\" (integer 0-100), "
            "\"tag\" (one of the tags above), and \"rationale\" (one short sentence).\n"
            "- You MUST include every title listed below exactly once. Do not skip or add titles.\n"
            "Example: {\"scores\": [{\"title_key\": \"k_jerusalem\", \"score\": 98, "
            "\"tag\": \"holy_city\", "
            "\"rationale\": \"Holiest city of Christianity and the objective of the Crusades.\"}]}\n\n"
        )
        prompt += self._build_tools_section(tools)
        prompt += f"**Time Period Context:** {time_period_context}\n"
        if mod_context:
            prompt += f"**Attila Mods Context:** {mod_context}\n\n"
        else:
            prompt += "\n"
        prompt += PROMPT_CACHE_BREAK
        prompt += "**Titles to Research (key | tier | name | capital | ai_priority | de-jure descendants):**\n"
        for item in request.get('title_influence_items', []):
            prompt += (f"- {item.get('title_key', 'N/A')} | {item.get('tier', 'N/A')} | "
                       f"{item.get('name', 'N/A')} | capital={item.get('capital', False)} | "
                       f"ai_priority={item.get('ai_priority')} | "
                       f"descendants={item.get('descendants', 0)}\n")
        schema = llm_response_models.TitleInfluenceBatchResponse.model_json_schema()
        prompt += "\n**JSON Output Schema:**\n"
        prompt += "You MUST provide your answer in a JSON object that conforms to the following schema:\n"
        prompt += f"```json\n{json.dumps(schema, separators=(',', ':'))}\n```\n"
        prompt += "Your response must contain nothing but the JSON block.\n"
        return prompt

    @timed_function("get_title_influence_scores")
    async def get_title_influence_scores(self, request, time_period_context, mod_context,
                                         tools=None, tool_executor=None):
        """Researches influence scores for a batch of titles via the LLM.

        Returns ``(request_id, {title_key: {'score': int, 'tag': str, 'rationale': str}})``.
        Validation: score clamped 0-100, tag in the allowed set, title must be
        in the batch's validation set, no duplicates. Results are cached via
        the content-hashed cache key (``title_influence_items`` is hashed, so
        keys are coverage-independent).
        """
        MAX_RETRIES = 2
        request_id = request['id']
        items = request.get('title_influence_items', [])
        valid_keys = {item.get('title_key') for item in items}
        allowed_tags = set(llm_response_models.TITLE_INFLUENCE_TAGS)
        scores = {}

        # Cache-first: identical batches are content-hashed by the orchestrator.
        cache_key = request.get('cache_key')
        if cache_key and not self.force_refresh:
            with self.cache_lock:
                cached_entry = self.cache.get(cache_key)
            if cached_entry is not None:
                return request_id, cached_entry.get('scores') or {}

        for attempt in range(MAX_RETRIES):
            failure_reason = ""
            prompt = self._build_title_influence_prompt(request, time_period_context, mod_context, tools=tools)
            response_content = await self._call_llm_with_retry(prompt, tools=tools, tool_executor=tool_executor)
            if not response_content:
                failure_reason = "LLM call failed or returned no content."
            else:
                response_data = shared_utils.parse_llm_json_response(response_content, request_id, model_used=self.last_model_used)
                raw = None
                if isinstance(response_data, dict):
                    raw = response_data.get("scores")
                elif isinstance(response_data, list):
                    raw = response_data
                if isinstance(raw, list):
                    validated = {}
                    for entry in raw:
                        if not isinstance(entry, dict):
                            continue
                        title_key = entry.get('title_key')
                        if title_key not in valid_keys or title_key in validated:
                            continue  # unknown or duplicate title -> drop
                        try:
                            score = max(0, min(100, int(entry.get('score'))))
                        except (TypeError, ValueError):
                            continue
                        tag = entry.get('tag')
                        if tag not in allowed_tags:
                            continue
                        validated[title_key] = {
                            'score': score,
                            'tag': tag,
                            'rationale': str(entry.get('rationale') or ''),
                        }
                    if validated:
                        scores = validated
                        break
                    failure_reason = "LLM returned no valid influence scores."
                else:
                    failure_reason = "Could not find or parse JSON block with a 'scores' list in LLM response."
            if attempt < MAX_RETRIES - 1:
                model_log = f" [{self.last_model_used}]" if self.last_model_used else ""
                print(f"  -> WARNING: {failure_reason} for title influence request {request_id} on attempt {attempt + 1}{model_log}. Retrying...")
                await asyncio.sleep(1 * (2 ** attempt) + random.uniform(0, 1))

        result_data = {
            "scores": scores,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }
        if cache_key:
            with self.cache_lock:
                self.cache[cache_key] = result_data
            self.schedule_cache_save()
        return request_id, scores