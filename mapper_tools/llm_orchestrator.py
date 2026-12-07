from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import xml.etree.ElementTree as ET
import random
import sys
import argparse
import hashlib
import datetime
import uuid
import base64
import asyncio
from typing import Optional, Dict, Any, List
import json



# R6-fix (plan jev §20.7): memoized sorted-pool cache so identical unit pools
# share ONE sorted list object across all faction review requests instead of a
# fresh sorted(list(...)) copy per faction. Keyed by frozenset of the pool.
_sorted_pool_cache = {}


def _sorted_pool_shared(pool):
    """Returns a shared sorted list for `pool`, memoized by its contents."""
    if not pool:
        return []
    key = frozenset(pool)
    cached = _sorted_pool_cache.get(key)
    if cached is None:
        cached = sorted(pool)
        _sorted_pool_cache[key] = cached
    return cached


def _get_debug_args():
    """Parses sys.argv to get debug settings without interfering with the main parser."""
    debug_parser = argparse.ArgumentParser(add_help=False)
    debug_parser.add_argument("--debug-tag")
    debug_parser.add_argument("--debug-maa-type")
    debug_parser.add_argument("--debug-faction")
    args, _ = debug_parser.parse_known_args()
    if args.debug_tag:
        return {
            "tag": args.debug_tag,
            "maa_type": args.debug_maa_type,
            "faction": args.debug_faction
        }
    return None

# --- NEW: Constants for LLM processing ---
CACHE_SAVE_INTERVAL = 20 # Save cache periodically

from mapper_tools import faction_xml_utils, llm_cache_schema, llm_response_models
from mapper_tools import unit_selector
from mapper_tools import faction_json_utils
from mapper_tools import shared_utils
from mapper_tools import ck3_to_attila_mappings as mappings
from mapper_tools.llm_helper import LLMHelper
from mapper_tools.shared_utils import timed_function
import re


def _find_review_element(faction_element, correction):
    """Finds the XML element a roster review correction targets.

    Prefers the __review_id__ XPath lookup, but falls back to matching by
    tag + current_unit (+ type for MenAtArm) when the LLM omits or
    invalidates the __review_id__. If the exact current_unit does not match,
    falls back to matching by type (for MenAtArm) and then fuzzy matching on
    the current_unit so corrections are not silently dropped.
    """
    tag = correction.get('tag')
    current_unit = correction.get('current_unit')
    if not tag:
        return None

    candidates = [el for el in faction_element.iter() if el.tag == tag]
    if not candidates:
        return None

    # 1. Exact match on current_unit (+ type for MenAtArm)
    if current_unit:
        for el in candidates:
            if el.get('key') != current_unit:
                continue
            if tag == 'MenAtArm' and correction.get('type') and el.get('type') != correction.get('type'):
                continue
            return el

    # 2. For MenAtArm, match by type only (type is a stable identifier)
    if tag == 'MenAtArm' and correction.get('type'):
        for el in candidates:
            if el.get('type') == correction.get('type'):
                return el

    # 3. Fuzzy match on current_unit as a last resort
    if current_unit:
        keys = [el.get('key') for el in candidates if el.get('key')]
        if keys:
            best_key, score = shared_utils.find_best_fuzzy_match(current_unit, keys, threshold=0.8)
            if best_key:
                for el in candidates:
                    if el.get('key') == best_key:
                        return el

    return None



# --- Consensus-key helpers (comparison only; application always uses the
# --- ORIGINAL correction dicts so __review_id__ / fallback lookups keep working).

# Essential keys for a valid roster correction consensus (comparison only).
ROSTER_CONSENSUS_KEYS = ('tag', 'identifier', 'current_unit', 'suggested_unit', 'type')
# Essential keys for a valid culture correction consensus (comparison only).
CULTURE_CONSENSUS_KEYS = ('heritage_name', 'culture_name', 'current_faction', 'suggested_faction')


def _normalize_correction_identifier(identifier):
    """
    Normalises a correction's `identifier` field for consensus comparison.

    The LLM returns identifiers as dicts, JSON strings, or single-element lists
    even when they denote the same slot. This reduces those representations to
    the underlying dict (or returns the value unchanged when it is none of the
    known shapes). Reduction to `__review_id__` happens only in the comparison
    key, never in the stored correction.
    """
    if isinstance(identifier, str):
        try:
            identifier = json.loads(identifier)
        except (json.JSONDecodeError, ValueError):
            return identifier
    if isinstance(identifier, list):
        return identifier[0] if identifier else None
    return identifier


def _review_id_of(item):
    """Extracts the normalised `__review_id__` string from a correction/roster item, or None."""
    if not isinstance(item, dict):
        return None
    ident = _normalize_correction_identifier(item.get('identifier'))
    if isinstance(ident, dict):
        rid = ident.get('__review_id__')
        return str(rid) if rid is not None else None
    return None


def _correction_consensus_key(c, keys):
    """
    Builds a stable consensus-comparison key for a correction dict, or None for non-dicts.

    The `identifier` is normalised and reduced to its `__review_id__` string when
    available (falling back to the JSON of the dict). Unit/faction values are
    `.strip()`-ed only - unit keys are case-sensitive and must never be case-folded.
    """
    if not isinstance(c, dict):
        return None
    normalized = {}
    for k in keys:
        v = c.get(k)
        if k == 'identifier':
            ident = _normalize_correction_identifier(v)
            if isinstance(ident, dict):
                rid = ident.get('__review_id__')
                normalized[k] = str(rid) if rid is not None else json.dumps(ident, sort_keys=True)
            else:
                normalized[k] = ident
        elif isinstance(v, str):
            normalized[k] = v.strip()
        else:
            normalized[k] = v
    return json.dumps(normalized, sort_keys=True)


def _collect_consensus_sets(corrections_lists, keys):
    """
    Builds per-reviewer consensus-key sets plus a key -> original correction map.

    The first reviewer wins when two reviewers emit the same key with different
    original dicts (e.g. different `reason` text). Application always uses the
    ORIGINAL correction dict so `_find_review_element` / `__review_id__` XPath
    lookups keep working unchanged.

    Returns (key_sets, originals_by_key); key_sets aligns with corrections_lists.
    """
    key_sets = []
    originals_by_key = {}
    for corrections in corrections_lists:
        key_set = set()
        for c in corrections or []:
            key = _correction_consensus_key(c, keys)
            if key is None:
                continue
            key_set.add(key)
            if key not in originals_by_key:
                originals_by_key[key] = c
        key_sets.append(key_set)
    return key_sets, originals_by_key


def _compute_consensus_keys(set1, set2, set3, strategy, three_way):
    """
    Computes the agreed consensus key set from the reviewer key sets.

    `unanimous` (default) intersects all sets - identical to the previous
    behaviour. `majority` (three-way only) accepts keys present in at least two
    of the three sets; two-reviewer mode always intersects.
    """
    if not three_way:
        return set1 & set2
    if strategy == 'majority':
        # ponytail: majority can admit a wrong correction shared by two weak
        # models; upgrade path = additionally gate accepted corrections on the
        # deterministic known_bad_units flags before applying them.
        return (set1 & set2) | (set1 & set3) | (set2 & set3)
    return set1 & set2 & set3


def _disputed_review_ids(corrections_lists, keys, consensus_keys):
    """Normalised __review_id__s of corrections whose consensus key is not in the agreed set."""
    disputed = set()
    for corrections in corrections_lists:
        for c in corrections or []:
            if _correction_consensus_key(c, keys) not in consensus_keys:
                rid = _review_id_of(c)
                if rid:
                    disputed.add(rid)
    return disputed


def _filter_corrections_to_disputed(corrections, disputed_ids):
    """Keeps only corrections targeting disputed roster items (fail-open for missing ids)."""
    if not disputed_ids:
        return list(corrections or [])
    return [c for c in corrections or []
            if _review_id_of(c) is None or _review_id_of(c) in disputed_ids]


def _build_disputed_requeue_request(req, disputed_review_ids):
    """
    Builds a reduced re-queue request containing only the disputed roster items.

    Filters `roster` and `known_bad_units` to the disputed `__review_id__`s so
    already-agreed slots are not re-decided. All pools (`local_unit_pool`,
    `tiered_pools`, `validation_pool`, prefixes, classes, thematic types) are
    left untouched so the reviewer keeps full context. Items with missing or
    unparseable identifiers are kept (fail-open). Returns None when the
    reduction would drop every item, in which case the caller re-queues the
    full request.
    """
    if not disputed_review_ids:
        return None
    reduced_roster = {}
    kept_count = 0
    for tag, items in (req.get('roster') or {}).items():
        kept = [item for item in items or []
                if _review_id_of(item) is None or _review_id_of(item) in disputed_review_ids]
        if kept:
            reduced_roster[tag] = kept
            kept_count += len(kept)
    if kept_count == 0:
        return None
    reduced = dict(req)
    reduced['roster'] = reduced_roster
    if req.get('known_bad_units'):
        # Filter known_bad_units to the same ids so the prompt does not instruct
        # the LLM to replace units absent from the reduced roster.
        reduced['known_bad_units'] = [kb for kb in req['known_bad_units']
                                      if _review_id_of(kb) is None or _review_id_of(kb) in disputed_review_ids]
    return reduced


def _disputed_culture_heritage_names(corrections_lists, consensus_keys):
    """Heritage names of culture corrections whose consensus key is not in the agreed set."""
    disputed = set()
    for corrections in corrections_lists:
        for c in corrections or []:
            if _correction_consensus_key(c, CULTURE_CONSENSUS_KEYS) not in consensus_keys:
                h = c.get('heritage_name') if isinstance(c, dict) else None
                if h:
                    disputed.add(h)
    return disputed


def _build_disputed_culture_requeue_request(req, disputed_heritage_names):
    """
    Builds a reduced culture re-queue request containing only the disputed heritages.

    Filters `heritage_items` and `heritage_elements` to the disputed heritage names so
    already-agreed heritages are not re-decided. `faction_pool` / `validation_pool` are
    left untouched so the reviewer keeps full context. Returns None when the reduction
    would drop every item, in which case the caller re-queues the full request.
    """
    if not disputed_heritage_names:
        return None
    items = req.get('heritage_items') or []
    kept = [it for it in items if it.get('heritage_name') in disputed_heritage_names]
    if not kept:
        return None
    reduced = dict(req)
    reduced['heritage_items'] = kept
    elements = req.get('heritage_elements') or {}
    reduced['heritage_elements'] = {k: v for k, v in elements.items() if k in disputed_heritage_names}
    return reduced


def _apply_roster_corrections(req, faction_element_map, corrections, total_corrections_applied=0, applied_corrections=None):
    """Applies roster-review corrections to the XML tree for one request.

    Shared by the consensus, single-model, and tournament paths so the
    __review_id__ XPath lookup, the _find_review_element fallback, and the
    GLOBAL_THEMATIC roster-marking flow live in exactly one place.

    Args:
        req: The review request (used for GLOBAL_THEMATIC roster marking).
        faction_element_map: faction_name -> XML element.
        corrections: List of correction dicts from a reviewer/judge.
        total_corrections_applied: Running total to add to.

    Returns the updated total of applied corrections. When ``applied_corrections``
    is a list, each applied correction is also appended as
    ``(faction_name, tag, old_key, new_key)`` for the continual-learning feedback
    loop (plan 4.1).
    """
    faction_name = req['faction']
    # Phase 3 gating: JSON-exclusion and known-bad sets for this request. A
    # majority-vote/judge winner must not clobber a JSON-mandated unit or a
    # mechanically flagged bad unit; such corrections are rejected here.
    _json_core_banned = set(req.get('json_excluded_units_core') or [])
    _json_maa_banned = req.get('json_excluded_units_maa') or {}
    _known_bad_keys = {kb.get('current_unit') for kb in (req.get('known_bad_units') or []) if kb.get('current_unit')}
    _thematic_types = set(req.get('thematic_maa_types') or [])
    for c in corrections or []:
        if not isinstance(c, dict):
            print(f"  -> WARNING: Skipping malformed correction item: {c}")
            continue
        identifier_obj = c.get('identifier', {})
        if isinstance(identifier_obj, str):
            try:
                identifier_obj = json.loads(identifier_obj)
            except json.JSONDecodeError:
                print(f"  -> WARNING: Could not parse identifier string in correction: {identifier_obj}")
                continue

        if isinstance(identifier_obj, list) and identifier_obj:
            identifier_obj = identifier_obj[0]

        if not isinstance(identifier_obj, dict):
            print(f"  -> WARNING: Identifier in correction is not a dictionary: {identifier_obj}")
            continue

        review_id = str(identifier_obj.get('__review_id__'))
        # Accept bare numeric IDs (injected as str(temp_id_counter)) as well as the
        # review_/global_thematic_ prefixed ones, so the exact __review_id__ XPath
        # lookup runs for per-faction roster items instead of falling back to the
        # type-only match in _find_review_element (which can hit the wrong slot
        # when a faction has multiple MenAtArm of the same type).
        is_valid_review_id = bool(re.match(r'^(review|global_thematic)_\w+$|^\d+$', review_id))

        if faction_name.startswith("GLOBAL_THEMATIC_FACTION"):
            maa_type = c.get('type')
            sugg_unit = c.get('suggested_unit')
            if maa_type and sugg_unit:
                # Mark the new key in the request's roster to be applied uniformly later
                for item in req['roster']['MenAtArm']:
                    if item.get('type') == maa_type:
                        item['current_unit'] = sugg_unit
                        break
        else:
            element_to_modify = None
            if is_valid_review_id:
                element_to_modify = faction_element_map[faction_name].find(f".//*[@__review_id__='{review_id}']")
            if element_to_modify is None:
                # Autofix: the LLM omitted/invalidated the __review_id__.
                # Recover the target element by matching tag + current_unit (+ type).
                element_to_modify = _find_review_element(faction_element_map[faction_name], c)
            if element_to_modify is not None:
                sugg = c.get('suggested_unit')
                tag = c.get('tag')
                maa_type = c.get('type')
                # Thematic MAA types are exempt from JSON-exclusion gating (by design);
                # non-thematic MAA and core tags are gated.
                _is_thematic = tag == 'MenAtArm' and maa_type in _thematic_types
                _banned = set() if _is_thematic else (_json_maa_banned.get(maa_type, set()) if tag == 'MenAtArm' else _json_core_banned)
                if sugg in _banned:
                    print(f"  -> REJECTED (JSON-excluded): {faction_name} {tag} type={maa_type} suggested='{sugg}' is banned by faction JSON config.")
                    continue
                if sugg in _known_bad_keys:
                    print(f"  -> REJECTED (known-bad): {faction_name} {tag} type={maa_type} suggested='{sugg}' is a known-bad unit.")
                    continue
                element_to_modify.set('key', c.get('suggested_unit'))
                total_corrections_applied += 1
                if applied_corrections is not None:
                    applied_corrections.append((
                        faction_name, c.get('tag'), c.get('current_unit'), c.get('suggested_unit'),
                    ))
                corr_type = f" type={c.get('type')}" if c.get('type') else ""
                print(f"  -> Applied: {faction_name} {c.get('tag')}{corr_type} '{c.get('current_unit')}' -> '{c.get('suggested_unit')}'")
            else:
                corr_type = f" type={c.get('type')}" if c.get('type') else ""
                id_note = f" (invalid __review_id__ '{review_id}')" if not is_valid_review_id else ""
                print(f"  -> DROPPED (no matching element){id_note}: {faction_name} {c.get('tag')}{corr_type} current='{c.get('current_unit')}' suggested='{c.get('suggested_unit')}'")
    return total_corrections_applied


# --- Tournament (judge bracket) helpers ---

# Fixed single-elimination bracket: (r1 vs r2) and (r3 vs r4), then the two
# winners meet in the final. Kept as a helper so tests can assert the pairing.
def _tournament_bracket_pairs():
    """Returns the round-1 reviewer pairings for the 4-reviewer bracket."""
    return [(1, 2), (3, 4)]


def _intersect_corrections(cand_a, cand_b, keys):
    """Unanimous intersection of two candidate correction lists (tie fallback).

    Uses the same consensus-key normalisation as the legacy consensus path, so
    identifiers serialised differently still compare equal. Returns the ORIGINAL
    correction dicts (first candidate wins on key collisions).
    """
    (set1, set2, _), originals_by_key = _collect_consensus_sets([cand_a, cand_b, []], keys)
    consensus_keys = _compute_consensus_keys(set1, set2, set(), 'unanimous', False)
    return [originals_by_key[k] for k in consensus_keys if k in originals_by_key]


async def _judge_pair(llm_helper, req, cand_a, cand_b, label_a, label_b, task_context,
                      time_period_context, mod_context, tools, tool_executor):
    """Runs one judge call comparing two candidate correction lists.

    Returns the judge result dict ({'winner', 'reason'}) or None on failure.
    """
    judge_req = {
        'id': f"judge|{req['id']}|{label_a}_vs_{label_b}",
        'judge_task_context': task_context,
        'candidate_a': cand_a,
        'candidate_b': cand_b,
        'candidate_a_label': label_a,
        'candidate_b_label': label_b,
    }
    judge_req['cache_key'] = llm_helper.get_request_hash_id(judge_req)
    _, result = await llm_helper.get_review_judgement(
        judge_req, time_period_context, mod_context, tools=tools, tool_executor=tool_executor
    )
    return result


def _summarize_corrections(corrections, max_items=3):
    """Renders a compact one-line summary of a correction list for judge logs.

    Handles both roster corrections (tag/type/current_unit -> suggested_unit) and
    culture corrections (heritage/culture current_faction -> suggested_faction).
    """
    parts = []
    for c in (corrections or [])[:max_items]:
        if not isinstance(c, dict):
            continue
        if c.get('suggested_unit') is not None:
            tag = c.get('tag', '?')
            maa_type = f"({c.get('type')})" if c.get('type') else ""
            parts.append(f"{tag}{maa_type} '{c.get('current_unit', '?')}'->'{c.get('suggested_unit')}'")
        elif c.get('suggested_faction') is not None:
            target = c.get('culture_name') or c.get('heritage_name') or '?'
            parts.append(f"{target} '{c.get('current_faction', '?')}'->'{c.get('suggested_faction')}'")
    extra = len(corrections or []) - max_items
    if extra > 0:
        parts.append(f"+{extra} more")
    return '; '.join(parts) or 'no changes'


def _pick_winner(judge_result, cand_a, cand_b, keys, label_a, label_b, context_label=''):
    """Resolves a judge verdict to a correction list.

    'A' -> cand_a, 'B' -> cand_b, 'tie' or a failed judge -> the unanimous
    intersection of both candidates (never worse than the legacy consensus).
    Logs the verdict with the faction/group scope and a summary of the winning
    corrections (tag, CK3 MAA type, unit/faction replacements).
    """
    winner = judge_result.get('winner') if judge_result else None
    reason = judge_result.get('reason') if judge_result else ''
    scope = f" for '{context_label}'" if context_label else ''
    if winner == 'A':
        print(f"    -> Judge picked {label_a}{scope} ({reason})")
        print(f"       Winning corrections: {_summarize_corrections(cand_a)}")
        return cand_a
    if winner == 'B':
        print(f"    -> Judge picked {label_b}{scope} ({reason})")
        print(f"       Winning corrections: {_summarize_corrections(cand_b)}")
        return cand_b
    if winner == 'tie':
        print(f"    -> Judge declared a TIE{scope} ({reason}); applying the intersection of both candidates.")
    else:
        print(f"    -> Judge returned no valid verdict{scope}; falling back to the intersection of both candidates.")
    intersection = _intersect_corrections(cand_a, cand_b, keys)
    print(f"       Intersection corrections: {_summarize_corrections(intersection)}")
    return intersection


# Maps round-1 reviewer labels to their reviewer tier numbers. The FINAL pair
# (winnerA/winnerB) has no tier, so no re-ask is possible there.
_REVIEWER_LABEL_TO_CHOICE = {'r1': 1, 'r2': 2, 'r3': 3, 'r4': 4}


async def _resolve_pair(llm_helper, req, cand_a, cand_b, keys, label_a, label_b,
                        task_context, time_period_context, mod_context, tools,
                        tool_executor, reask_fn):
    """Resolves one bracket pair to a winning correction list (empty-candidate rule #4).

    - both empty -> [] (no judge call).
    - exactly one empty -> ONE re-ask of the empty reviewer (only when its label
      maps to a reviewer tier; the FINAL pair's winnerA/winnerB labels have no
      tier, so the non-empty winner advances automatically). If the re-ask yields
      corrections they become that side's candidate and the pair is judged; if
      still empty, the non-empty candidate advances with no judge call.
    - both non-empty -> judged normally.
    Hard cap: one re-ask per pair, never a loop.
    """
    a_empty = not cand_a
    b_empty = not cand_b
    if a_empty and b_empty:
        return []
    if a_empty != b_empty:
        empty_label = label_a if a_empty else label_b
        nonempty_cand = cand_b if a_empty else cand_a
        nonempty_label = label_b if a_empty else label_a
        choice = _REVIEWER_LABEL_TO_CHOICE.get(empty_label)
        if choice is None or reask_fn is None:
            print(f"    -> Empty-candidate rule: '{empty_label}' proposed no changes; '{nonempty_label}' advances (no re-ask possible at this stage).")
            return nonempty_cand
        print(f"    -> Empty-candidate rule: re-asking '{empty_label}' once (other reviewer '{nonempty_label}' proposed {len(nonempty_cand)} correction(s)).")
        reask_req = dict(req)
        reask_req['retry_context'] = {
            'previous_errors': [{'error': "Your previous response proposed no corrections while another reviewer identified issues. Re-examine the roster (especially KNOWN BAD UNITS) and propose corrections if warranted."}],
            'reviewer1_suggestions': nonempty_cand,
        }
        try:
            _, result_data = await reask_fn(reask_req, choice)
        except Exception as e:
            print(f"    -> Re-ask of '{empty_label}' raised: {e}. '{nonempty_label}' advances.")
            result_data = None
        reasked = []
        if result_data and result_data.get('status') != 'failure':
            reasked = result_data.get('corrections', []) or []
        if not reasked:
            print(f"    -> Re-ask of '{empty_label}' still returned no corrections; '{nonempty_label}' advances (no judge call).")
            return nonempty_cand
        print(f"    -> Re-ask of '{empty_label}' produced {len(reasked)} correction(s); judging the pair normally.")
        if a_empty:
            cand_a = reasked
        else:
            cand_b = reasked
    judge_result = await _judge_pair(llm_helper, req, cand_a, cand_b, label_a, label_b,
                                     task_context, time_period_context, mod_context, tools, tool_executor)
    context_label = req.get('faction') or req.get('id') or 'unknown'
    return _pick_winner(judge_result, cand_a, cand_b, keys, label_a, label_b, context_label)


async def _resolve_tournament(llm_helper, req, reviewer_corrections, task_context, keys,
                              time_period_context, mod_context, tools, tool_executor, reask_fn=None):
    """Runs the 2-round judge bracket and returns the winning correction list.

    reviewer_corrections maps reviewer number (1-4) -> correction list. Round 1
    judges (1 vs 2) and (3 vs 4) in parallel; the final judges the two winners.
    Both-candidates-empty short-circuits with no judge call.
    """
    c1 = reviewer_corrections.get(1) or []
    c2 = reviewer_corrections.get(2) or []
    c3 = reviewer_corrections.get(3) or []
    c4 = reviewer_corrections.get(4) or []

    if not any([c1, c2, c3, c4]):
        print("    -> All reviewers proposed no changes; nothing to apply.")
        return []

    print("    -> Round 1 (semifinals): resolving (r1 vs r2) and (r3 vs r4).")
    (winner_a, winner_b) = await asyncio.gather(
        _resolve_pair(llm_helper, req, c1, c2, keys, 'r1', 'r2', task_context,
                      time_period_context, mod_context, tools, tool_executor, reask_fn),
        _resolve_pair(llm_helper, req, c3, c4, keys, 'r3', 'r4', task_context,
                      time_period_context, mod_context, tools, tool_executor, reask_fn),
    )

    print("    -> Round 2 (FINAL): resolving winnerA vs winnerB.")
    return await _resolve_pair(llm_helper, req, winner_a, winner_b, keys, 'winnerA', 'winnerB',
                               task_context, time_period_context, mod_context, tools, tool_executor,
                               reask_fn)


async def _run_tournament_roster_review(llm_helper, requests, time_period_context, mod_context,
                                        unit_to_tier_map, faction_element_map, tools, tool_executor,
                                        applied_corrections=None):
    """Runs the 4-reviewer judge bracket for the roster review pass.

    Fires reviewer tiers 1-4 for every request in parallel, resolves each
    request's bracket, and applies the final winner's corrections. Returns the
    number of corrections applied.
    """
    print(f"\n--- Running Tournament Roster Review for {len(requests)} requests (4 reviewers + judge bracket) ---")
    print(f"  -> Stage 1 (Reviewers): {len(requests) * 4} reviewer calls total ({len(requests)} requests x 4 tiers).")
    completed_tasks = 0
    total_tasks = len(requests) * 4
    resolved_count = 0
    total_applied = 0

    async def _review(req, choice):
        nonlocal completed_tasks
        res = await llm_helper.get_roster_review(
            req, time_period_context, mod_context, unit_to_tier_map, choice,
            tools=tools, tool_executor=tool_executor
        )
        completed_tasks += 1
        if completed_tasks % 10 == 0 or completed_tasks == total_tasks:
            print(f"  -> Tournament reviewer progress: ({completed_tasks}/{total_tasks}, {total_tasks - completed_tasks} left).")
        return res

    tasks = []
    for req in requests:
        for choice in (1, 2, 3, 4):
            tasks.append(_review(req, choice))
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Re-group results back to (request, reviewer) pairs.
    by_request = {req['id']: {} for req in requests}
    idx = 0
    for req in requests:
        for choice in (1, 2, 3, 4):
            res = results[idx]
            idx += 1
            if isinstance(res, BaseException):
                print(f"  -> ERROR: Reviewer {choice} for '{req['id']}' raised: {res}")
                continue
            _, result_data = res
            if result_data and result_data.get('status') != 'failure':
                by_request[req['id']][choice] = result_data.get('corrections', [])
            else:
                reason = result_data.get('reason') if result_data else 'No response'
                print(f"  -> Reviewer {choice} for '{req['id']}' was invalid: {reason}")

    async def _resolve_one(req):
        nonlocal resolved_count
        reviewer_corrections = by_request.get(req['id'], {})
        task_context = f"Roster review for faction '{req.get('faction')}'."

        async def _reask_roster(reask_req, choice):
            return await llm_helper.get_roster_review(
                reask_req, time_period_context, mod_context, unit_to_tier_map, choice,
                tools=tools, tool_executor=tool_executor
            )

        winning = await _resolve_tournament(
            llm_helper, req, reviewer_corrections, task_context, ROSTER_CONSENSUS_KEYS,
            time_period_context, mod_context, tools, tool_executor, reask_fn=_reask_roster
        )
        resolved_count += 1
        if resolved_count % 10 == 0 or resolved_count == len(requests):
            print(f"  -> Bracket progress: ({resolved_count}/{len(requests)} requests resolved).")
        return req, winning

    bracket_results = await asyncio.gather(*[_resolve_one(req) for req in requests], return_exceptions=True)

    for res in bracket_results:
        if isinstance(res, BaseException):
            print(f"  -> ERROR: Bracket resolution raised: {res}")
            continue
        req, winning = res
        if winning:
            print(f"  -> Applying {len(winning)} winning correction(s) for faction '{req.get('faction')}'.")
            total_applied = _apply_roster_corrections(req, faction_element_map, winning, total_applied, applied_corrections=applied_corrections)

    return total_applied


async def _run_tournament_culture_review(llm_helper, requests, time_period_context, mod_context,
                                         tools, tool_executor):
    """Runs the 4-reviewer judge bracket for the culture review pass.

    Mirrors the roster tournament but candidates are culture correction lists and
    application reuses _apply_culture_corrections. Returns corrections applied.
    """
    print(f"\n--- Running Tournament Culture Review for {len(requests)} groups (4 reviewers + judge bracket) ---")
    print(f"  -> Stage 1 (Reviewers): {len(requests) * 4} reviewer calls total ({len(requests)} groups x 4 tiers).")
    completed_tasks = 0
    total_tasks = len(requests) * 4
    resolved_count = 0
    total_applied = 0
    all_review_corrections = []

    async def _review(req, choice):
        nonlocal completed_tasks
        res = await llm_helper.get_culture_review(
            req, time_period_context, mod_context, choice, tools=tools, tool_executor=tool_executor
        )
        completed_tasks += 1
        if completed_tasks % 10 == 0 or completed_tasks == total_tasks:
            print(f"  -> Tournament culture reviewer progress: ({completed_tasks}/{total_tasks}, {total_tasks - completed_tasks} left).")
        return res

    tasks = []
    for req in requests:
        for choice in (1, 2, 3, 4):
            tasks.append(_review(req, choice))
    results = await asyncio.gather(*tasks, return_exceptions=True)

    by_request = {req['id']: {} for req in requests}
    idx = 0
    for req in requests:
        for choice in (1, 2, 3, 4):
            res = results[idx]
            idx += 1
            if isinstance(res, BaseException):
                print(f"  -> ERROR: Culture reviewer {choice} for '{req['id']}' raised: {res}")
                continue
            _, result_data = res
            if result_data and result_data.get('status') != 'failure':
                by_request[req['id']][choice] = result_data.get('corrections', [])
            else:
                reason = result_data.get('reason') if result_data else 'No response'
                print(f"  -> Culture reviewer {choice} for '{req['id']}' was invalid: {reason}")

    for req in requests:
        reviewer_corrections = by_request.get(req['id'], {})
        task_context = f"Culture-faction assignment review for group '{req.get('id')}'."
        async def _reask_culture(reask_req, choice):
            return await llm_helper.get_culture_review(
                reask_req, time_period_context, mod_context, choice,
                tools=tools, tool_executor=tool_executor
            )
        winning = await _resolve_tournament(
            llm_helper, req, reviewer_corrections, task_context, CULTURE_CONSENSUS_KEYS,
            time_period_context, mod_context, tools, tool_executor, reask_fn=_reask_culture
        )
        resolved_count += 1
        if resolved_count % 10 == 0 or resolved_count == len(requests):
            print(f"  -> Culture bracket progress: ({resolved_count}/{len(requests)} groups resolved).")
        if winning:
            _n, _corr = _apply_culture_corrections(winning, req.get('heritage_elements', {}))
            total_applied += _n
            all_review_corrections.extend(_corr)

    return total_applied, all_review_corrections


async def _build_batch_request_object(batch_req, faction_pool_cache, screen_name_to_faction_key_map,
                                faction_key_to_units_map, faction_to_subculture_map, subculture_to_factions_map,
                                faction_key_to_screen_name_map, culture_to_factions_map, excluded_units_set,
                                faction_to_heritage_map, heritage_to_factions_map, faction_to_heritages_map,
                                unit_to_class_map, unit_to_description_map, unit_to_tier_map, unit_to_screen_name_map,
ck3_maa_definitions, faction_to_prefix_map, all_units, included_units_set=None):
    """
    Builds a full LLM request object for a batch of unit assignment failures.
    Each batch contains slots of the same type (elites, conscripts, or MAA group).
    """
    faction_name = batch_req['faction_name']
    batch_type = batch_req['batch_type']
    failures = batch_req['failures']
    batch_id = batch_req['id']

    faction_key = shared_utils.resolve_faction_key(faction_name, screen_name_to_faction_key_map)
    subculture = faction_to_subculture_map.get(faction_key)
    prefix = faction_to_prefix_map.get(faction_name) if faction_to_prefix_map else None

    # Get the faction's working pool for candidate generation
    from mapper_tools import faction_xml_utils
    working_pool, _, _ = await faction_xml_utils.get_cached_faction_working_pool(
        faction_name, faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
        faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
        culture_to_factions_map, excluded_units_set,
        faction_to_heritage_map, heritage_to_factions_map, faction_to_heritages_map,
        log_prefix="(Batch Build)",
        included_units_set=included_units_set
    )

    # Build slot descriptions and candidate pools
    slots = []
    validation_pool = set()
    candidate_pools = {}

    for failure_data, slot_id in batch_req['slots']:
        tag_name = failure_data['tag_name']
        slot_info = {
            'slot_id': slot_id,
            'tag_name': tag_name,
        }

        if tag_name == 'General':
            slot_info['rank'] = failure_data.get('rank', '1')
            slot_info['description'] = f"General (Rank {failure_data.get('rank', '1')})"
        elif tag_name == 'Knights':
            slot_info['rank'] = failure_data.get('rank', '1')
            slot_info['description'] = f"Knights (Rank {failure_data.get('rank', '1')})"
        elif tag_name == 'Levies':
            slot_info['levy_slot'] = failure_data.get('levy_slot', '')
            slot_info['description'] = f"Levies ({failure_data.get('levy_slot', '')})"
        elif tag_name == 'Garrison':
            slot_info['level'] = failure_data.get('level', '1')
            slot_info['garrison_slot'] = failure_data.get('garrison_slot', '')
            slot_info['description'] = f"Garrison Level {failure_data.get('level', '1')}"
        elif tag_name == 'MenAtArm':
            maa_type = failure_data.get('maa_definition_name', 'unknown')
            slot_info['maa_type'] = maa_type
            slot_info['description'] = f"MenAtArm: {maa_type}"
            expected_classes = mappings.CK3_TYPE_TO_ATTILA_CLASS.get(maa_type, [])
            slot_info['expected_classes'] = expected_classes

            # Build MAA-specific candidate pool
            maa_pool = set()
            if expected_classes:
                for unit in working_pool:
                    unit_class = unit_to_class_map.get(unit, '')
                    if unit_class in expected_classes:
                        maa_pool.add(unit)
            if not maa_pool:
                maa_pool = working_pool
            candidate_pools[slot_id] = sorted(list(maa_pool))
            validation_pool.update(maa_pool)

        slots.append(slot_info)

    # For elites and conscripts, build a single shared pool
    if batch_type == 'elites':
        # High-quality units for generals/knights
        elite_pool = {u for u in working_pool if unit_to_tier_map.get(u, 0) >= 2}
        if not elite_pool:
            elite_pool = working_pool
        candidate_pools['shared'] = sorted(list(elite_pool))
        validation_pool.update(elite_pool)
    elif batch_type == 'conscripts':
        # Low-quality units for levies/garrisons
        conscript_pool = {u for u in working_pool if unit_to_tier_map.get(u, 0) <= 2}
        if not conscript_pool:
            conscript_pool = working_pool
        candidate_pools['shared'] = sorted(list(conscript_pool))
        validation_pool.update(conscript_pool)

    if not validation_pool:
        print(f"      -> WARNING: No candidate units for batch '{batch_id}'. Skipping.")
        return None

    llm_request_obj = {
        'id': batch_id,
        'faction': faction_name,
        'subculture': subculture,
        'heritage': faction_to_heritage_map.get(faction_name) if faction_to_heritage_map else None,
        'dominant_prefixes': sorted(shared_utils.derive_cultural_prefixes(working_pool, dominant_only=True)) if working_pool else ([prefix] if prefix else []),
        'prefix': prefix,
        'batch_type': batch_type,
        'slots': slots,
        'candidate_pools': candidate_pools,
        'validation_pool': sorted(list(validation_pool)),
    }


@timed_function("run_llm_faction_name_matching_pass")
async def run_llm_faction_name_matching_pass(llm_helper, ambiguous_names, valid_names, time_period_context, mod_context, llm_threads, tools=None, tool_executor=None):
    """
    Uses the LLM to find the best match for ambiguous faction names from a list of valid names.
    """
    if not llm_helper or not llm_helper.network_calls_enabled or not ambiguous_names:
        return {}

    print(f"\n--- Running LLM Faction Name Matching for {len(ambiguous_names)} ambiguous names ---")

    # 1. Prepare requests
    requests = []
    for name in ambiguous_names:
        req_obj = {
            'ambiguous_name': name,
            'valid_names': valid_names,
            'validation_pool': valid_names
        }
        req_obj['id'] = llm_helper.get_request_hash_id(req_obj)
        requests.append(req_obj)
    request_map = {req['id']: req for req in requests}

    # 2. Filter against cache
    cached_results, uncached_requests, cache_modified = llm_helper.filter_requests_against_cache(requests)
    if cache_modified:
        asyncio.create_task(llm_helper.save_cache())

    print(f"  -> Found {len(cached_results)} valid cached name matches. {len(uncached_requests)} requests require LLM call.")

    # 3. Process uncached requests
    network_llm_results = {}
    if uncached_requests:
        print(f"  -> Submitting {len(uncached_requests)} name matching requests to LLM using {llm_threads} threads...")
        network_llm_results_list = []

        total_tasks = len(uncached_requests)
        completed_tasks = 0
        async def track_task(req):
            nonlocal completed_tasks
            res = await llm_helper.get_faction_name_match(req, time_period_context, mod_context, tools=tools, tool_executor=tool_executor)
            completed_tasks += 1
            print(f"  -> Processed name matching request ({completed_tasks}/{total_tasks}).")
            return res

        tasks = [track_task(req) for req in uncached_requests]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, res in enumerate(results):
            req_id = uncached_requests[i]['id']
            if isinstance(res, BaseException):
                print(f"  -> ERROR: A name matching request for '{req_id}' generated an exception: {res}")
                continue

            req_id_from_future, result_data = res
            if result_data and result_data.get("best_match"):
                simplified_result = {"best_match": result_data.get("best_match")}
                network_llm_results_list.append((req_id_from_future, simplified_result))
                with llm_helper.cache_lock:
                    llm_helper.cache[req_id_from_future] = simplified_result
                if (i + 1) % CACHE_SAVE_INTERVAL == 0:
                    print(f"  -> Saving intermediate LLM cache ({i + 1} network name matching requests processed)...")
                    asyncio.create_task(llm_helper.save_cache())

        network_llm_results = dict(network_llm_results_list)
        if network_llm_results:
            print("  -> Performing final cache save for name matching batch.")
            asyncio.create_task(llm_helper.save_cache())

    # 4. Combine and process results
    final_results = {**cached_results, **network_llm_results}
    name_map = {}

    request_map = {req['id']: req for req in requests}
    for req_id, result_data in final_results.items():
        original_request = request_map.get(req_id)
        if not original_request:
            print(f"  -> WARNING: Could not find original request for result with ID {req_id}. Skipping.")
            continue
        ambiguous_name = original_request['ambiguous_name']
        best_match = result_data.get("best_match")

        if best_match and best_match in valid_names:
            name_map[ambiguous_name] = best_match
        elif best_match:
            print(f"  -> WARNING: LLM suggested faction name '{best_match}' for '{ambiguous_name}', but it's not in the list of valid names. Ignoring.")

    print(f"LLM Faction Name Matching complete. Found {len(name_map)} matches.")
    return name_map


@timed_function("_apply_culture_corrections")
def _apply_culture_corrections(corrections, heritage_elements):
    """Applies validated culture-review corrections to the XML tree.

    Each correction targets a heritage (and optionally a child culture) by name;
    the faction is only changed when the current value still matches, so stale
    corrections are ignored. Returns (applied_count, applied_corrections) where
    applied_corrections is a list of (element_type, element_name, old_faction,
    new_faction) tuples for the continual-learning feedback loop (2.5).
    """
    applied = 0
    applied_corrections = []
    for correction in corrections:
        if not isinstance(correction, dict):
            continue
        corr_h_name = correction.get('heritage_name')
        c_name = correction.get('culture_name')
        current_faction = correction.get('current_faction')
        suggested_faction = correction.get('suggested_faction')
        if not suggested_faction:
            continue

        heritage_element = heritage_elements.get(corr_h_name)
        if heritage_element is None:
            print(f"  -> WARNING: LLM returned a correction for unknown heritage '{corr_h_name}'. Ignoring.")
            continue

        element_to_change = heritage_element
        if c_name:
            element_to_change = element_to_change.find(f".//Culture[@name='{c_name}']")

        if element_to_change is not None and element_to_change.get('faction') == current_faction:
            element_to_change.set('faction', suggested_faction)
            applied += 1
            applied_corrections.append((
                element_to_change.tag, element_to_change.get('name') or '',
                current_faction, suggested_faction,
            ))
            log_msg = f"culture '{c_name}' in heritage '{corr_h_name}'" if c_name else f"heritage '{corr_h_name}'"
            print(f"  -> LLM Review: Corrected faction for {log_msg} from '{current_faction}' to '{suggested_faction}'.")
    return applied, applied_corrections

async def run_llm_culture_review_pass(root, llm_helper, time_period_context, mod_context, valid_factions, llm_threads, tools=None, tool_executor=None):
    """
    Runs an LLM pass to review all culture-to-faction assignments in the XML.
    Heritages are grouped into batches (MULTI_GROUP_SIZE) so a single LLM call
    reviews many heritages at once, mirroring the grouped faction-assignment
    pipeline. Corrections come back keyed by heritage_name/culture_name and are
    applied per group.
    """
    if not llm_helper:
        return 0, []

    print("\n--- Starting LLM Culture-Faction Review Pass (Batched) ---")
    total_corrections_applied = 0
    all_review_corrections = []

    heritages_to_review = root.findall('Heritage')
    if not heritages_to_review:
        print("No heritages found to review.")
        return 0, []

    # Build one review item per heritage, then group them into batched requests.
    heritage_items = []
    heritage_elements = {}
    for heritage in heritages_to_review:
        h_name = heritage.get('name')
        h_faction = heritage.get('faction')
        if not h_name or not h_faction:
            continue
        cultures = [{'name': c.get('name'), 'faction': c.get('faction')} for c in heritage.findall('Culture') if c.get('name') and c.get('faction')]
        heritage_items.append({'heritage_name': h_name, 'heritage_faction': h_faction, 'cultures': cultures})
        heritage_elements[h_name] = heritage

    if not heritage_items:
        print("No valid heritages with factions found to review.")
        return 0, []

    MULTI_GROUP_SIZE = 12
    requests = []
    for i in range(0, len(heritage_items), MULTI_GROUP_SIZE):
        chunk = heritage_items[i:i + MULTI_GROUP_SIZE]
        request = {
            'id': f"review|culture_group|{i // MULTI_GROUP_SIZE}",
            'heritage_items': chunk,
            'faction_pool': sorted(list(valid_factions)),
            'validation_pool': sorted(list(valid_factions)),
            'heritage_elements': {item['heritage_name']: heritage_elements[item['heritage_name']] for item in chunk},
        }
        request['cache_key'] = llm_helper.get_request_hash_id(request)
        requests.append(request)

    print(f"  -> Grouped {len(heritage_items)} heritages into {len(requests)} batched review request(s).")

    consensus_mode = llm_helper.review_llm_configs_2 is not None
    three_way_consensus_mode = llm_helper.review_llm_configs_3 is not None

    # R18: dedup identical in-flight requests (same content hash) before consensus rounds
    requests = LLMHelper.dedup_in_flight(requests)[0]
    requests_to_process = list(requests)

    # Tournament mode (D1): 4 reviewers + judge bracket over heritage groups.
    if getattr(llm_helper, 'review_selection_mode', 'consensus') == 'tournament':
        print(" -> Tournament Mode is ACTIVE for culture review (4 reviewers + judge bracket).")
        return await _run_tournament_culture_review(
            llm_helper, requests_to_process, time_period_context, mod_context, tools, tool_executor
        )

    if consensus_mode:
        if not llm_helper.network_calls_enabled:
            print(f"  -> ERROR: Multi-model consensus requires network calls. Skipping culture review.")
            return 0, []

        MAX_CONSENSUS_ROUNDS = llm_helper.max_consensus_review_rounds or 2
        # No-progress exit: same shape as the roster path. When two consecutive
        # rounds re-queue the exact same groups, the reviewers are stuck.
        previous_round_signature = None
        for i in range(MAX_CONSENSUS_ROUNDS):
            if not requests_to_process:
                print(f"All culture reviews reached consensus in round {i}.")
                break

            print(f"\n--- Running Culture Review Consensus Round {i + 1}/{MAX_CONSENSUS_ROUNDS} ({MAX_CONSENSUS_ROUNDS - i - 1} round(s) left after this) for {len(requests_to_process)} groups ---")

            total_tasks = len(requests_to_process) * (3 if three_way_consensus_mode else 2)
            completed_tasks = 0
            async def track_task(req, reviewer_choice):
                nonlocal completed_tasks
                res = await llm_helper.get_culture_review(req, time_period_context, mod_context, reviewer_choice, tools=tools, tool_executor=tool_executor)
                completed_tasks += 1
                print(f"  -> Processed consensus culture review ({completed_tasks}/{total_tasks}, {total_tasks - completed_tasks} left).")
                return res


            # R6-fix (plan jev §20.7): gather in chunks of ~50 requests instead of
            # one gather over all requests x reviewers (500 factions x 3 reviewers
            # = 1500 coroutines holding request + prompt + response at once).
            # Ordering is preserved (r1 block, then r2, then r3, chunk by chunk),
            # so the process_results slicing below is unchanged.
            REVIEW_GATHER_CHUNK = 50
            all_results_list = []
            for _start in range(0, len(requests_to_process), REVIEW_GATHER_CHUNK):
                _end = min(_start + REVIEW_GATHER_CHUNK, len(requests_to_process))
                _chunk_tasks = tasks_r1[_start:_end] + tasks_r2[_start:_end] + tasks_r3[_start:_end]
                all_results_list.extend(await asyncio.gather(*_chunk_tasks, return_exceptions=True))

            def process_results(results_list, reviewer_num):
                processed = {}
                for i, res in enumerate(results_list):
                    try:
                        if isinstance(res, BaseException):
                            processed[requests_to_process[i]['id']] = {'status': 'failure', 'reason': str(res)}
                        else:
                            processed[requests_to_process[i]['id']] = res[1]
                    except Exception as e:
                        print(f"  -> CRITICAL ERROR in process_results for reviewer {reviewer_num}, item {i}: {e}. res was: {res!r}")
                        processed[requests_to_process[i]['id']] = {'status': 'failure', 'reason': f"Internal processing error: {e}"}
                return processed

            # R6-fix: chunked gather preserves chunk-major order (r1×n, r2×n, r3×n
            # per chunk), so split by walking the chunk sizes, not by task-list lengths.
            _n_reviewers = 3 if three_way_consensus_mode else 2
            _chunks_n = [len(requests_to_process[s:s + REVIEW_GATHER_CHUNK])
                         for s in range(0, len(requests_to_process), REVIEW_GATHER_CHUNK)]
            results_r1, results_r2, results_r3 = {}, {}, {}
            _offset = 0
            _req_offset = 0
            for _cn in _chunks_n:
                _size = _cn * _n_reviewers
                _chunk_results = all_results_list[_offset:_offset + _size]
                _offset += _size
                _chunk_reqs = requests_to_process[_req_offset:_req_offset + _cn]
                _req_offset += _cn
                for _rev, _res_dict in ((1, results_r1), (2, results_r2), (3, results_r3)):
                    if not three_way_consensus_mode and _rev == 3:
                        break
                    _start = (_rev - 1) * _cn
                    for _i, _res in enumerate(_chunk_results[_start:_start + _cn]):
                        _req = _chunk_reqs[_i]
                        try:
                            if isinstance(_res, BaseException):
                                _res_dict[_req['id']] = {'status': 'failure', 'reason': str(_res)}
                            else:
                                _res_dict[_req['id']] = _res[1]
                        except Exception as e:
                            print(f"  -> CRITICAL ERROR in process_results for reviewer {_rev}, item {_i}: {e}. res was: {_res!r}")
                            _res_dict[_req['id']] = {'status': 'failure', 'reason': f"Internal processing error: {e}"}
            results_r2 = process_results(all_results_list[len(tasks_r1):len(tasks_r1)+len(tasks_r2)], 2)
            results_r3 = process_results(all_results_list[len(tasks_r1)+len(tasks_r2):], 3) if three_way_consensus_mode else {}

            requests_for_next_round = []
            for req in requests_to_process:
                req_id = req['id']
                group_label = f"group '{req_id}'"

                res1, res2 = results_r1.get(req_id), results_r2.get(req_id)
                res3 = results_r3.get(req_id) if three_way_consensus_mode else None

                valid_responses = []
                for res_idx, res_data in enumerate([res1, res2, res3]):
                    if res_data and res_data.get('status') != 'failure':
                        valid_responses.append(res_data)
                    else:
                        reason = res_data.get('reason') if res_data else "No response"
                        print(f"  -> {group_label} review from Reviewer {res_idx+1} was invalid. Reason: {reason}. Excluding from this round.")

                if len(valid_responses) < 2:
                    print(f"  -> Consensus failed for {group_label} (not enough valid responses). Retrying ({MAX_CONSENSUS_ROUNDS - i - 1} round(s) left)...")
                    requests_for_next_round.append(req)
                    continue

                corrections1, corrections2 = valid_responses[0].get("corrections", []), valid_responses[1].get("corrections", [])
                corrections3 = valid_responses[2].get("corrections", []) if len(valid_responses) > 2 else []

                # Consensus on substance, not serialization: identifiers are
                # normalised (str/dict/list) before comparison; application uses
                # the ORIGINAL correction dicts so heritage/culture lookups keep working.
                (set1, set2, set3), originals_by_key = _collect_consensus_sets(
                    [corrections1, corrections2, corrections3], CULTURE_CONSENSUS_KEYS)
                if not three_way_consensus_mode:
                    set3 = set()

                consensus_keys = _compute_consensus_keys(set1, set2, set3, llm_helper.consensus_strategy, three_way_consensus_mode)
                consensus_corrections = [originals_by_key[t] for t in consensus_keys]

                if consensus_corrections:
                    _n, _corr = _apply_culture_corrections(consensus_corrections, req.get('heritage_elements', {}))
                    total_corrections_applied += _n
                    all_review_corrections.extend(_corr)

                all_sets = [set1, set2, set3] if three_way_consensus_mode else [set1, set2]
                if all(len(s) == len(consensus_corrections) for s in all_sets):
                    print(f"  -> Full Consensus REACHED for {group_label}.")
                else:
                    print(f"  -> {group_label} review has DISAGREEMENT. Re-queueing for next round ({MAX_CONSENSUS_ROUNDS - i - 1} round(s) left).")
                    # Re-queue only the disputed heritages (fail-open: full req when the
                    # disputed set cannot be identified). Pools stay intact.
                    disputed_heritages = _disputed_culture_heritage_names(
                        [corrections1, corrections2, corrections3], consensus_keys)
                    requeue_req = _build_disputed_culture_requeue_request(req, disputed_heritages)
                    if requeue_req is not None and requeue_req is not req:
                        requeue_req['cache_key'] = llm_helper.get_request_hash_id(requeue_req)
                        print(f"    -> Re-queued {len(requeue_req['heritage_items'])} of {len(req['heritage_items'])} heritage items (disputed only).")
                    else:
                        requeue_req = req
                    requeue_req['retry_context'] = {"reviewer1_suggestions": corrections1, "reviewer2_suggestions": corrections2, "reviewer3_suggestions": corrections3}
                    requeue_req['_disputed_heritages'] = disputed_heritages
                    requests_for_next_round.append(requeue_req)

            # No-progress exit: if the same groups are re-queued with the same
            # disputed heritages, the reviewers are stuck.
            round_signature = tuple(sorted(
                (r['id'], frozenset(r.get('_disputed_heritages', set())))
                for r in requests_for_next_round
            ))
            if round_signature == previous_round_signature:
                print(f"\nNo progress in culture review round {i + 1} (re-queued groups unchanged); ending review cycle early.")
                break
            previous_round_signature = round_signature

            requests_to_process = requests_for_next_round

    else: # Single model logic
        total_tasks = len(requests)
        completed_tasks = 0
        async def track_task(req):
            nonlocal completed_tasks
            res = await llm_helper.get_culture_review(req, time_period_context, mod_context, tools=tools, tool_executor=tool_executor)
            completed_tasks += 1
            print(f"  -> Processed culture review ({completed_tasks}/{total_tasks}).")
            return res

        tasks = [track_task(req) for req in requests]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, res in enumerate(results):
            if isinstance(res, Exception):
                print(f"  -> ERROR: Culture review for request {requests[i]['id']} failed: {res}")
                continue

            _, result_data = res
            if result_data and result_data.get('status') == 'success':
                corrections_to_apply = result_data.get('corrections', [])
                if corrections_to_apply:
                    _n, _corr = _apply_culture_corrections(corrections_to_apply, requests[i].get('heritage_elements', {}))
                    total_corrections_applied += _n
                    all_review_corrections.extend(_corr)

    return total_corrections_applied, all_review_corrections


@timed_function("run_llm_fuzzy_match_review_pass")
async def run_llm_fuzzy_match_review_pass(llm_helper, matches_to_review, time_period_context, mod_context, llm_threads, tools=None, tool_executor=None):
    """
    Uses the LLM to review a list of fuzzy matches.
    Returns two lists: confirmed_matches and rejected_matches.
    """
    if not llm_helper or not llm_helper.network_calls_enabled or not matches_to_review:
        return [], matches_to_review # Return all as rejected if LLM is disabled

    print(f"\n--- Running LLM Fuzzy Match Review for {len(matches_to_review)} potential matches ---")

    # The request is a single batch
    req_id = "fuzzy_match_review_batch"
    request = {
        'id': req_id,
        'matches_to_review': matches_to_review
    }
    request['cache_key'] = llm_helper.get_request_hash_id(request)

    # Check cache
    cached_results, uncached_requests, cache_modified = llm_helper.filter_requests_against_cache([request])
    if cache_modified:
        asyncio.create_task(llm_helper.save_cache())

    reviews = []
    if cached_results:
        print("  -> Found valid cached result for fuzzy match review batch.")
        reviews = cached_results.get(req_id, {}).get('reviews', [])
    elif uncached_requests:
        print("  -> Submitting fuzzy match review batch to LLM...")
        _, result_data = await llm_helper.get_fuzzy_match_review(uncached_requests[0], time_period_context, mod_context, tools, tool_executor)
        reviews = result_data.get('reviews', [])

    confirmed_matches = []
    rejected_matches = []
    reviewed_faction_names = {r['faction_name'] for r in reviews}

    # Process reviews
    for review in reviews:
        if review.get('is_correct'):
            confirmed_matches.append({
                'faction_name': review['faction_name'],
                'suggested_group_key': review['suggested_group_key']
            })
        else:
            rejected_matches.append({
                'faction_name': review['faction_name'],
                'suggested_group_key': review['suggested_group_key']
            })

    # Handle any original matches that were not in the LLM response
    for original_match in matches_to_review:
        if original_match['faction_name'] not in reviewed_faction_names:
            print(f"  -> WARNING: LLM review response did not include faction '{original_match['faction_name']}'. Treating as rejected.")
            rejected_matches.append(original_match)

    print(f"Fuzzy Match Review complete. Confirmed: {len(confirmed_matches)}, Rejected: {len(rejected_matches)}.")
    return confirmed_matches, rejected_matches


@timed_function("run_llm_json_group_matching_pass")
async def run_llm_json_group_matching_pass(llm_helper, faction_names, available_group_keys, time_period_context, mod_context, llm_threads,
                                           faction_to_culture_list_map=None, faction_to_heritages_map=None, screen_name_to_faction_key_map=None,
                                           faction_culture_map=None, tools=None, tool_executor=None):
    """
    Uses the LLM to find the best JSON cultural group key for a list of faction names.
    This runs individually per faction to ensure maximum reasoning quality.
    """
    if not llm_helper or not llm_helper.network_calls_enabled or not faction_names:
        return {}

    print(f"\n--- Running LLM JSON Group Matching for {len(faction_names)} factions ---")

    # 1. Prepare requests
    requests = []
    sorted_group_keys = sorted(list(available_group_keys))

    # Build reverse maps: culture/heritage -> group key, so we can pre-filter
    # the prompt to a small, relevant subset per faction (faster, no quality loss).
    culture_to_group_key = {}
    heritage_to_group_key = {}
    if faction_culture_map:
        for group_key, group_data in faction_culture_map.items():
            for culture_name in group_data.get("cultures", []):
                culture_to_group_key[culture_name.lower()] = group_key
            for heritage_name in group_data.get("heritages", []):
                heritage_to_group_key[heritage_name.lower()] = group_key

    for name in faction_names:
        req_id = f"json_group_match|{name}"
        if not llm_cache_schema.validate_key_format(req_id):
            print(f"Warning: Generated invalid cache key format: {req_id}. This may cause issues with cache loading.")

        faction_cultures = faction_to_culture_list_map.get(name, []) if faction_to_culture_list_map else []
        # Multi-key safe: union heritages across ALL keys sharing this screen name.
        faction_heritages = []
        for _fk in shared_utils.resolve_faction_keys(name, screen_name_to_faction_key_map):
            faction_heritages.extend(faction_to_heritages_map.get(_fk, []) if faction_to_heritages_map else [])

        # Only filter when EVERY culture/heritage of this faction is present in the
        # JSON map. This guarantees the correct group key (if it exists) is retained.
        all_mapped = True
        for culture in faction_cultures:
            if culture.lower() not in culture_to_group_key:
                all_mapped = False
                break
        if all_mapped:
            for heritage in faction_heritages:
                if heritage.lower() not in heritage_to_group_key:
                    all_mapped = False
                    break

        candidate_group_keys = set()
        if all_mapped:
            for culture in faction_cultures:
                gk = culture_to_group_key.get(culture.lower())
                if gk:
                    candidate_group_keys.add(gk)
            for heritage in faction_heritages:
                gk = heritage_to_group_key.get(heritage.lower())
                if gk:
                    candidate_group_keys.add(gk)

        prompt_group_keys = sorted(candidate_group_keys) if (all_mapped and candidate_group_keys) else sorted_group_keys

        req_obj = {
            'id': req_id,
            'faction_name': name,
            'available_group_keys': prompt_group_keys,
            'validation_pool': sorted_group_keys
        }

        if faction_to_culture_list_map:
            req_obj['cultures'] = faction_cultures
        if screen_name_to_faction_key_map and faction_to_heritages_map:
            req_obj['heritages'] = faction_heritages

        # Ensure unique hash accounts for any injected context
        req_obj['cache_key'] = llm_helper.get_request_hash_id(req_obj)
        requests.append(req_obj)

    # 2. Filter against cache (R18: dedup identical in-flight requests first)
    requests = LLMHelper.dedup_in_flight(requests)[0]
    cached_results, uncached_requests, cache_modified = llm_helper.filter_requests_against_cache(requests)
    if cache_modified:
        asyncio.create_task(llm_helper.save_cache())

    print(f"  -> Found {len(cached_results)} valid cached group matches. {len(uncached_requests)} requests require LLM call.")

    # 3. Process uncached requests
    network_llm_results = {}
    if uncached_requests:
        print(f"  -> Submitting {len(uncached_requests)} JSON group matching requests to LLM using {llm_threads} threads...")
        network_llm_results_list = []

        total_tasks = len(uncached_requests)
        completed_tasks = 0
        async def track_task(req):
            nonlocal completed_tasks
            res = await llm_helper.get_faction_to_json_group_match(req, time_period_context, mod_context, tools=tools, tool_executor=tool_executor)
            completed_tasks += 1
            print(f"  -> Processed JSON group matching request ({completed_tasks}/{total_tasks}).")
            return res

        tasks = [track_task(req) for req in uncached_requests]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, res in enumerate(results):
            req_id = uncached_requests[i]['id']
            if isinstance(res, BaseException):
                print(f"  -> ERROR: A JSON group matching request for '{req_id}' generated an exception: {res}")
                continue

            req_id_from_future, result_data = res
            if result_data:
                network_llm_results_list.append((req_id_from_future, result_data))
                with llm_helper.cache_lock:
                    llm_helper.cache[req_id_from_future] = result_data
                if (i + 1) % CACHE_SAVE_INTERVAL == 0:
                    print(f"  -> Saving intermediate LLM cache ({i + 1} network JSON group matching requests processed)...")
                    asyncio.create_task(llm_helper.save_cache())

        network_llm_results = dict(network_llm_results_list)
        if network_llm_results:
            print("  -> Performing final cache save for JSON group matching batch.")
            asyncio.create_task(llm_helper.save_cache())

    # 4. Combine and process results
    final_results = {**cached_results, **network_llm_results}
    name_to_group_map = {}

    for req_id, result_data in final_results.items():
        faction_name = req_id.split('|', 1)[1]
        chosen_group_key = result_data.get("chosen_group_key")

        if chosen_group_key and chosen_group_key in available_group_keys:
            name_to_group_map[faction_name] = chosen_group_key
        elif chosen_group_key:
            print(f"  -> WARNING: LLM suggested group key '{chosen_group_key}' for '{faction_name}', but it's not in the list of valid keys. Ignoring.")

    print(f"LLM JSON Group Matching complete. Found {len(name_to_group_map)} matches.")
    return name_to_group_map


@timed_function("run_llm_roster_review_pass")
async def run_llm_roster_review_pass(root, llm_helper, time_period_context, mod_context, llm_threads, llm_batch_size,
                                faction_pool_cache, all_units, excluded_units_set,
                                screen_name_to_faction_key_map, faction_key_to_units_map,
                                faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
                                culture_to_factions_map, faction_to_heritage_map, heritage_to_factions_map,
                                faction_to_heritages_map, ck3_maa_definitions, is_core_file=True, all_faction_elements=None, faction_to_prefix_map=None, unit_to_tier_map=None,
                                unit_to_class_map=None, unit_categories=None, unit_to_training_level=None,
                                tools=None, tool_executor=None, tags_to_focus_on: Optional[List[str]] = None,
thematic_maa_types=None, faction_to_json_map=None, faction_culture_map=None, included_units_set=None):
    """
    Runs the LLM Roster Review pass with support for multi-model consensus.
    Applies partial consensus after each round and continues with remaining disagreements.
    """
    from mapper_tools import unit_management
    if not llm_helper or not llm_helper.network_calls_enabled:
        print("ERROR: LLM Roster Review requires network calls to be enabled.")
        return 0, []

    print("\n--- Starting LLM Roster Review Pass ---")
    consensus_mode = llm_helper.review_llm_configs_2 is not None
    three_way_consensus_mode = llm_helper.review_llm_configs_3 is not None
    if consensus_mode:
        if three_way_consensus_mode:
            print(" -> Three-Model Consensus Mode is ACTIVE for roster review.")
        else:
            print(" -> Two-Model Consensus Mode is ACTIVE for roster review.")

    MAX_REVIEW_ROUNDS = llm_helper.max_consensus_review_rounds or 2
    total_corrections_applied = 0
    # Phase 3 (plan 4.1): applied corrections collected for the feedback loop.
    applied_corrections = []
    factions_to_iterate = all_faction_elements if all_faction_elements is not None else root.findall('Faction')
    tags_to_review = ['General', 'Knights', 'Levies', 'Garrison', 'MenAtArm'] if is_core_file else ['MenAtArm']

    # Inject temporary unique IDs for tracking
    temp_id_counter = 0
    for faction in factions_to_iterate:
        for child in faction:
            if child.tag in tags_to_review:
                child.set('__review_id__', str(temp_id_counter))
                temp_id_counter += 1

    # Build initial list of requests
    initial_review_requests = []
    faction_element_map = {f.get('name'): f for f in factions_to_iterate if f.get('name')}

    # 1. Gather global thematic MAA units
    global_thematic_tally = defaultdict(list)
    for faction in factions_to_iterate:
        if faction.get('name') == "Default": continue
        for maa in faction.findall('MenAtArm'):
            maa_type = maa.get('type')
            if thematic_maa_types and maa_type in thematic_maa_types:
                k = maa.get('key')
                if k and k not in excluded_units_set:
                    global_thematic_tally[maa_type].append(k)

    global_thematic_roster = {'MenAtArm': []}
    from collections import Counter
    for maa_type, keys in global_thematic_tally.items():
        best_k = Counter(keys).most_common(1)[0][0]
        global_thematic_roster['MenAtArm'].append({
            'key': best_k,
            'current_unit': best_k,
            'identifier': {'__review_id__': f"global_thematic_{maa_type}"},
            'type': maa_type
        })

    if global_thematic_roster['MenAtArm']:
        THEMATIC_CHUNK_SIZE = 30
        # R6-fix (plan jev §20.7): compute the sorted global pool ONCE and share
        # the same list object across every chunk request. The previous code
        # materialized sorted(list(all_units)) three times per chunk (local_unit_pool,
        # tiered_pools[0], validation_pool), so N chunks held 3N full copies.
        sorted_all_units = sorted(list(all_units))
        thematic_maas = global_thematic_roster['MenAtArm']
        thematic_chunks = [thematic_maas[i:i + THEMATIC_CHUNK_SIZE] for i in range(0, len(thematic_maas), THEMATIC_CHUNK_SIZE)]


        for idx, chunk in enumerate(thematic_chunks):
            chunk_req_id = f"review|GLOBAL_THEMATIC_CHUNK_{idx}"
            req_obj = {
                'id': chunk_req_id,
                'faction': f"GLOBAL_THEMATIC_FACTION_CHUNK_{idx}",
                'subculture': "Global",
                'roster': {'MenAtArm': chunk},
                'local_unit_pool': sorted_all_units,
                'tiered_pools': [sorted_all_units],
                'prefix': None,
                'tools': tools,
                'validation_pool': sorted_all_units,
                'thematic_maa_types': sorted(list(thematic_maa_types)) if thematic_maa_types else [],
                # Phase 2: faction cultural context for the thematic chunk prompt.
                # The tally above is cross-faction, so per-faction context is not
                # available here; the chunk prompt instead carries the global
                # subculture/heritage/prefix context so the LLM is not blind.
                'heritage': None,
                'dominant_prefixes': [],
                'cultural_prefixes': [],
                'maa_type_classes': {
                    mt: sorted(mappings.CK3_TYPE_TO_ATTILA_CLASS.get(mt)
                               or mappings.CK3_TYPE_TO_ATTILA_CLASS.get(
                                   ck3_maa_definitions.get(mt) if ck3_maa_definitions else None)
                               or [])
                    for mt in {item.get('type') for item in chunk if item.get('type')}
                    if (mappings.CK3_TYPE_TO_ATTILA_CLASS.get(mt)
                        or mappings.CK3_TYPE_TO_ATTILA_CLASS.get(
                            ck3_maa_definitions.get(mt) if ck3_maa_definitions else None))
                }
            }
            req_obj['cache_key'] = llm_helper.get_request_hash_id(req_obj)
            initial_review_requests.append(req_obj)

    # --- NEW: LLM prefix inference for factions lacking a deterministic prefix signature ---
    # derive_cultural_prefixes fails open (empty set) for factions with tiny, fragmented,
    # or empty cultural pools. For those, ask the LLM to pick 1-10 prefixes from the
    # faction's own pool prefix distribution (or, for empty pools, from the global
    # prefix list capped at 100). Results are cached per faction content.
    inferred_prefix_map = {}
    if llm_helper and llm_helper.network_calls_enabled:
        inference_candidates = []
        for faction_name, sig_element in faction_element_map.items():
            if faction_name == "Default":
                continue
            if not any(sig_element.find(t) is not None for t in ('General', 'Knights', 'Levies', 'Garrison', 'MenAtArm')):
                continue  # Nothing reviewable; skip inference for this faction.
            _, _, sig_tiered_pools = await faction_xml_utils.get_cached_faction_working_pool(
                faction_name, faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
                faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
                culture_to_factions_map, excluded_units_set, faction_to_heritage_map, heritage_to_factions_map,
                faction_to_heritages_map,
                included_units_set=included_units_set
            )
            sig_pool = set()
            if len(sig_tiered_pools) > 0: sig_pool.update(sig_tiered_pools[0])
            if len(sig_tiered_pools) > 1: sig_pool.update(sig_tiered_pools[1])
            if not shared_utils.derive_cultural_prefixes(sig_pool):
                inference_candidates.append((faction_name, sig_pool))

        if inference_candidates:
            print(f"\n  -> Prefix inference: {len(inference_candidates)} faction(s) lack a deterministic cultural prefix signature. Querying the LLM...")

            def build_inference_item(f_name, sig_pool):
                has_pool = bool(sig_pool)
                if has_pool:
                    prefix_counts = shared_utils.get_prefix_counts(sig_pool)
                else:
                    # Empty pool: present the global prefix list instead (capped at 100).
                    prefix_counts = shared_utils.get_prefix_counts(all_units, min_count=2)
                    if prefix_counts:
                        # Drop game-wide prefixes (e.g. 'att_') covering >15% of all units,
                        # unless that would leave too few candidates to choose from.
                        specific = {p: c for p, c in prefix_counts.items() if c <= len(all_units) * 0.15}
                        if len(specific) >= 10:
                            prefix_counts = specific
                if len(prefix_counts) > 100:
                    prefix_counts = dict(sorted(prefix_counts.items(), key=lambda kv: kv[1], reverse=True)[:100])

                f_key = shared_utils.resolve_faction_key(f_name, screen_name_to_faction_key_map)
                return {
                    'faction_name': f_name,
                    'subculture': faction_to_subculture_map.get(f_key),
                    'heritage': faction_to_heritage_map.get(f_name),
                    'has_pool': has_pool,
                    'prefix_counts': prefix_counts,
                }

            # Group factions into batched inference requests (one LLM call per group).
            PREFIX_INFERENCE_GROUP_SIZE = 10
            inference_items = [build_inference_item(n, p) for n, p in inference_candidates]
            inference_requests = []
            for i in range(0, len(inference_items), PREFIX_INFERENCE_GROUP_SIZE):
                chunk = inference_items[i:i + PREFIX_INFERENCE_GROUP_SIZE]
                req_obj = {
                    'id': f"prefix_inference_group|{i // PREFIX_INFERENCE_GROUP_SIZE}",
                    'factions': chunk,
                }
                req_obj['cache_key'] = llm_helper.get_request_hash_id(req_obj)
                inference_requests.append(req_obj)

            print(f"  -> Grouped {len(inference_items)} faction(s) into {len(inference_requests)} batched prefix inference request(s).")

            inference_results = await asyncio.gather(
                *[
                    llm_helper.get_multi_cultural_prefix_inference(
                        req, time_period_context, mod_context, tools=tools, tool_executor=tool_executor
                    )
                    for req in inference_requests
                ],
                return_exceptions=True
            )
            for res in inference_results:
                if isinstance(res, BaseException):
                    print(f"  -> ERROR: A prefix inference request generated an exception: {res}")
                    continue
                _, result_data = res
                assignments = result_data.get('assignments', {}) if result_data else {}
                for f_name, prefixes in assignments.items():
                    if prefixes:
                        inferred_prefix_map[f_name] = set(prefixes)
                        print(f"    -> Inferred prefixes for '{f_name}': {', '.join(sorted(prefixes))}")
            if inferred_prefix_map:
                print(f"  -> Prefix inference complete: {len(inferred_prefix_map)}/{len(inference_candidates)} faction(s) received a cultural prefix signature.")

    # 2. Gather per-faction rosters
    for faction_name, faction_element in faction_element_map.items():
        if faction_name == "Default": continue
        local_pool, _, unfiltered_tiered_pools = await faction_xml_utils.get_cached_faction_working_pool(
            faction_name, faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
            faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
            culture_to_factions_map, excluded_units_set, faction_to_heritage_map, heritage_to_factions_map,
            faction_to_heritages_map,
            included_units_set=included_units_set
        )
        roster = faction_xml_utils.get_roster_as_dict(faction_element)
        if not roster: continue

        # Filter out thematic MAAs from per-faction review
        if 'MenAtArm' in roster and thematic_maa_types:
            roster['MenAtArm'] = [maa for maa in roster['MenAtArm'] if maa.get('type') not in thematic_maa_types]

        if tags_to_focus_on:
            roster = {tag: units for tag, units in roster.items() if tag in tags_to_focus_on}

        if not any(roster.values()): continue

        # --- NEW: Deterministic known-bad pre-filter ---
        # Mechanically flag roster units that violate hard rules before the LLM even runs:
        # cultural prefix mismatches, MenAtArm role/class mismatches, forbidden
        # siege/elephant or elite-trained units in conscript slots, and quality-band
        # violations. These are surfaced to the LLM as mandatory replacements so the
        # models rubber-stamp them instead of having to notice the discrepancies themselves.
        cultural_pool = set()
        if len(unfiltered_tiered_pools) > 0: cultural_pool.update(unfiltered_tiered_pools[0])
        if len(unfiltered_tiered_pools) > 1: cultural_pool.update(unfiltered_tiered_pools[1])
        cultural_prefixes = shared_utils.derive_cultural_prefixes(cultural_pool)
        dominant_prefixes = shared_utils.derive_cultural_prefixes(cultural_pool, dominant_only=True)
        if not cultural_prefixes:
            # Fall back to LLM-inferred prefixes for factions without a deterministic signature.
            cultural_prefixes = inferred_prefix_map.get(faction_name, set())
            # Inferred prefixes ARE the faction's cultural signature; treat them as dominant.
            dominant_prefixes = set(cultural_prefixes)

        # --- NEW: Seed candidate pools for empty-pool factions from the inferred prefixes ---
        # Without this, known-bad flags on empty-pool factions could never be acted on:
        # every replacement suggestion would fail validation against an empty pool.
        if not local_pool and not any(unfiltered_tiered_pools) and cultural_prefixes:
            seeded_pool = {u for u in all_units if shared_utils.is_unit_prefix_acceptable(u, cultural_prefixes)}
            if seeded_pool:
                print(f"  -> Prefix seeding: faction '{faction_name}' has an empty unit pool; seeded {len(seeded_pool)} candidate units from inferred prefixes ({', '.join(sorted(cultural_prefixes))}).")
                cultural_pool = set(seeded_pool)
                local_pool = set(seeded_pool)
                unfiltered_tiered_pools = [set(seeded_pool)]

        thematic_set = set(thematic_maa_types) if thematic_maa_types else set()

        # Foreign-family fallback (#2): when the dominant prefix signature is empty
        # (small/fragmented pool), flag units whose leading-underscore family (e.g.
        # 'CEL' from 'CEL_slingers') appears NOWHERE in the faction's cultural pool.
        # Computed once per faction; fires only for General/Knights/non-thematic MAA.
        pool_families = {u.split('_')[0].lower() for u in cultural_pool} if cultural_pool else set()

        # Quality-band guards: only flag when a better-fitting alternative exists in the pool.
        pool_tiers = {unit_to_tier_map.get(u, 0) for u in cultural_pool} if unit_to_tier_map else set()
        has_higher_tier_for_elites = any(t >= 2 for t in pool_tiers)
        has_lower_tier_for_conscripts = any(t in (1, 2) for t in pool_tiers)

        # Expected Attila classes per MAA type (used for class flags here and validation later).
        maa_type_classes = {}
        for unit_item in roster.get('MenAtArm', []):
            maa_type = unit_item.get('type')
            if maa_type and maa_type not in maa_type_classes:
                internal_type = ck3_maa_definitions.get(maa_type) if ck3_maa_definitions else None
                expected = mappings.CK3_TYPE_TO_ATTILA_CLASS.get(maa_type) or (mappings.CK3_TYPE_TO_ATTILA_CLASS.get(internal_type) if internal_type else None)
                if expected:
                    # Defensive guard: a bare-string mapping would char-sort under sorted();
                    # coerce to a list first so a future string can never corrupt the class set.
                    expected_list = expected if isinstance(expected, (list, tuple, set)) else [expected]
                    maa_type_classes[maa_type] = sorted(expected_list)

        # --- NEW: Faction JSON exclusion sets (review-pipeline parity) ---
        # Compute the faction's applicable exclusion sets once per faction and reuse
        # them for pool filtering, known_bad flagging, and the request fields. Thematic
        # MAA is exempt (Q3), so only non-thematic MAA types are consulted.
        json_group_data = faction_to_json_map.get(faction_name) if faction_to_json_map else None
        roster_maa_types = [m.get('type') for m in roster.get('MenAtArm', []) if m.get('type')]
        applicable_exclusions = faction_json_utils.get_applicable_json_exclusions(
            faction_name, json_group_data, faction_culture_map, all_units,
            maa_types=roster_maa_types
        )
        json_core_exclusions = applicable_exclusions['core']
        json_maa_exclusions = applicable_exclusions['maa']
        json_exclusion_union = set(json_core_exclusions)
        for _s in json_maa_exclusions.values():
            json_exclusion_union.update(_s)

        known_bad_units = []
        for tag_name in ['General', 'Knights', 'Levies', 'Garrison', 'MenAtArm']:
            for unit_item in roster.get(tag_name, []):
                current_key = unit_item.get('key')
                if not current_key:
                    continue
                reasons = []
                is_thematic_maa = tag_name == 'MenAtArm' and unit_item.get('type') in thematic_set

                # 1. Cultural prefix mismatch (elites and non-thematic MAA). Flagging uses
                #    the DOMINANT prefix signature only, so resident units that are merely
                #    "present" in the pool (e.g. a few foreign-culture units polluting the
                #    faction's unit list) are still surfaced for review. Replacement
                #    suggestions are validated against the fuller prefix set instead.
                if (dominant_prefixes and tag_name in ['General', 'Knights', 'MenAtArm']
                        and not is_thematic_maa):
                    if not shared_utils.is_unit_prefix_acceptable(current_key, dominant_prefixes):
                        reasons.append("unit-key prefix does not match the faction's dominant cultural prefix distribution")

                # 1b. Foreign-family fallback (#2): the dominant prefix signature is empty
                #     (unreliable), so flag units whose prefix family appears nowhere in the
                #     faction's cultural pool. Skipped when the cultural pool is empty.
                if (not dominant_prefixes and pool_families
                        and tag_name in ['General', 'Knights', 'MenAtArm']
                        and not is_thematic_maa):
                    unit_family = current_key.split('_')[0].lower()
                    if unit_family not in pool_families:
                        reasons.append(f"unit's prefix family '{unit_family}' does not appear in the faction's cultural pool (foreign unit)")

                # 2. MenAtArm role/class mismatch (non-thematic only).
                if tag_name == 'MenAtArm' and not is_thematic_maa:
                    expected_classes = maa_type_classes.get(unit_item.get('type'))
                    unit_class = unit_to_class_map.get(current_key) if unit_to_class_map else None
                    if expected_classes and unit_class and unit_class not in expected_classes:
                        # Two-tier gating: same-category different-class (e.g. cav_mel vs cav_shk)
                        # is acceptable; only a CROSS-category mismatch (cavalry vs infantry vs
                        # artillery vs elephant vs commander) is a hard violation.
                        unit_category = shared_utils.get_class_category(unit_class)
                        expected_categories = {shared_utils.get_class_category(c) for c in expected_classes}
                        if unit_category not in expected_categories:
                            reasons.append(f"unit class '{unit_class}' does not fit MenAtArm type '{unit_item.get('type')}' (expected one of: {', '.join(expected_classes)})")

                # 3. Conscript-slot violations: siege/elephant units and elite-trained units.
                if tag_name in ['Levies', 'Garrison']:
                    unit_class = unit_to_class_map.get(current_key) if unit_to_class_map else None
                    unit_category = unit_categories.get(current_key) if unit_categories else None
                    if unit_class in ('art_siege', 'elph') or unit_category in ('artillery', 'elephants'):
                        reasons.append("siege/elephant units are forbidden in Levies/Garrison slots")
                    if unit_to_training_level:
                        training_level = unit_to_training_level.get(current_key, '')
                        if mappings.TRAINING_LEVEL_MAP.get(training_level, 0) >= 4:
                            reasons.append(f"well-trained/elite unit ('{training_level}') is forbidden in Levies/Garrison slots")

                # 4. Quality-band violations (only when a better-fitting tier exists in the pool).
                if unit_to_tier_map:
                    unit_tier = unit_to_tier_map.get(current_key, 0)
                    if tag_name in ['General', 'Knights'] and unit_tier == 1 and has_higher_tier_for_elites:
                        reasons.append("lowest-tier unit in an elite General/Knights slot")
                    elif tag_name in ['Levies', 'Garrison'] and unit_tier >= 3 and has_lower_tier_for_conscripts:
                        reasons.append("top-tier unit in a conscript Levies/Garrison slot")

                # 5. Faction JSON exclusion violation (core tags + non-thematic MAA; thematic exempt).
                if not is_thematic_maa:
                    if tag_name == 'MenAtArm':
                        applicable_set = json_maa_exclusions.get(unit_item.get('type'), set())
                    else:
                        applicable_set = json_core_exclusions
                    if applicable_set and current_key in applicable_set:
                        reasons.append("unit is banned by faction JSON exclusion config")

                if reasons:
                    known_bad_units.append({
                        'tag': tag_name,
                        'identifier': unit_item.get('identifier'),
                        'current_unit': current_key,
                        'reasons': reasons
                    })
        if known_bad_units:
            print(f"  -> Known-bad pre-filter: flagged {len(known_bad_units)} unit(s) in faction '{faction_name}' (dominant prefixes: {', '.join(sorted(dominant_prefixes)) or 'n/a'}).")

        # --- NEW: Filter review pools by the faction's applicable JSON exclusions ---
        # Filter request COPIES only (never the shared faction_pool_cache pools, which
        # other passes use with different exclusion scopes). Thematic MAA is exempt, so
        # the GLOBAL_THEMATIC chunk builder above is intentionally left untouched.
        if json_exclusion_union:
            _before = len(local_pool) + sum(len(t) for t in unfiltered_tiered_pools)
            local_pool = {u for u in local_pool if u not in json_exclusion_union}
            unfiltered_tiered_pools = [
                {u for u in tier_pool if u not in json_exclusion_union}
                for tier_pool in unfiltered_tiered_pools
            ]
            _after = len(local_pool) + sum(len(t) for t in unfiltered_tiered_pools)
            if _before > _after:
                print(f"  -> JSON exclusions: filtered {_before - _after} unit(s) from pools for faction '{faction_name}'.")

        validation_pool = set(local_pool)
        if unfiltered_tiered_pools:
            for tier_pool in unfiltered_tiered_pools:
                validation_pool.update(tier_pool)

        faction_key = shared_utils.resolve_faction_key(faction_name, screen_name_to_faction_key_map)
        # ONE combined review request per faction ('all'). The old core/maa split
        # duplicated the big pool listings in both prompts and doubled the
        # reviewer/judge calls under tournament mode. Application is unchanged
        # because __review_id__ mapping is disjoint by tag.
        combined_roster = {tag: items for tag, items in roster.items() if items}

        def _build_split_request(split_name, split_roster, split_known_bad, include_maa_classes):
            req_obj = {
                'id': f"review|{faction_name}|{split_name}",
                'faction': faction_name, 'subculture': faction_to_subculture_map.get(faction_key),
                'roster': split_roster, 'local_unit_pool': local_pool, 'tiered_pools': unfiltered_tiered_pools,
                'prefix': faction_to_prefix_map.get(faction_name) if faction_to_prefix_map else None,
                'tools': tools,
                # R6-fix (plan jev §20.7): share one sorted list per distinct pool
                # across all faction requests instead of a fresh copy per faction.
                'validation_pool': _sorted_pool_shared(validation_pool),
                'thematic_maa_types': sorted(list(thematic_maa_types)) if thematic_maa_types else [],
                'cultural_prefixes': sorted(cultural_prefixes),
                'dominant_prefixes': sorted(dominant_prefixes),
                'known_bad_units': split_known_bad,
            }
            if include_maa_classes:
                req_obj['maa_type_classes'] = maa_type_classes
            # Attach exclusion fields ONLY when non-empty (Q4): factions without bans keep
            # byte-identical requests and cache keys (zero re-query).
            if json_core_exclusions:
                req_obj['json_excluded_units_core'] = sorted(json_core_exclusions)
            if json_maa_exclusions:
                req_obj['json_excluded_units_maa'] = {k: sorted(v) for k, v in json_maa_exclusions.items()}
            req_obj['cache_key'] = llm_helper.get_request_hash_id(req_obj)
            return req_obj

        initial_review_requests.append(_build_split_request('all', combined_roster, known_bad_units, True))

    if not initial_review_requests:
        print("No factions to review.")
        return 0, []

    # R18: dedup identical in-flight requests (same content hash) before review rounds
    initial_review_requests = LLMHelper.dedup_in_flight(initial_review_requests)[0]
    requests_to_process = list(initial_review_requests)

    # Tournament mode (D1): 4 reviewers + judge bracket, single elimination.
    # No consensus re-queue loop; per-reviewer internal retries are unchanged.
    if getattr(llm_helper, 'review_selection_mode', 'consensus') == 'tournament':
        print(" -> Tournament Mode is ACTIVE for roster review (4 reviewers + judge bracket).")
        total_corrections_applied = await _run_tournament_roster_review(
            llm_helper, requests_to_process, time_period_context, mod_context,
            unit_to_tier_map, faction_element_map, tools, tool_executor,
            applied_corrections=applied_corrections
        )
        # Fall through to the shared GLOBAL_THEMATIC application + __review_id__ cleanup below.
        thematic_requests = [r for r in initial_review_requests if str(r['faction']).startswith('GLOBAL_THEMATIC_FACTION')]
        for req in thematic_requests:
            for item in req['roster']['MenAtArm']:
                maa_type = item['type']
                base_unit = item['current_unit']
                for f_el in factions_to_iterate:
                    for el_mod in f_el.findall(f".//MenAtArm[@type='{maa_type}']"):
                        if el_mod.get('key') != base_unit:
                            el_mod.set('key', base_unit)
                            total_corrections_applied += 1
        for elem in root.findall(".//*[@__review_id__]"):
            del elem.attrib['__review_id__']
        return total_corrections_applied, applied_corrections
    requests_to_process = list(initial_review_requests)

    # No-progress exit: signature of the previous round's disputed sets. When two
    # consecutive rounds dispute the exact same items, further rounds cannot make
    # progress (the reviewers are stuck) and the cycle ends early instead of
    # burning the full round budget.
    previous_round_signature = None
    for i in range(MAX_REVIEW_ROUNDS):
        if not requests_to_process:
            print(f"\nAll roster review requests processed successfully after {i} rounds.")
            break

        print(f"\n--- Running LLM Roster Review Round {i + 1}/{MAX_REVIEW_ROUNDS} ({MAX_REVIEW_ROUNDS - i - 1} round(s) left after this) for {len(requests_to_process)} requests ---")

        if consensus_mode:
            print("\n--- DEBUG: Preparing to fire consensus review tasks. Place breakpoint here. ---")

            total_tasks = len(requests_to_process) * (3 if three_way_consensus_mode else 2)
            completed_tasks = 0
            async def track_task(req, reviewer_choice):
                nonlocal completed_tasks
                res = await llm_helper.get_roster_review(req, time_period_context, mod_context, unit_to_tier_map, reviewer_choice, tools=tools, tool_executor=tool_executor)
                completed_tasks += 1
                if completed_tasks % 10 == 0 or completed_tasks == total_tasks:
                   print(f"  -> Processed consensus roster review ({completed_tasks}/{total_tasks}, {total_tasks - completed_tasks} left).")

            # R6-fix (plan jev §20.7): process the round's requests in chunks of ~50
            # instead of firing every reviewer coroutine at once (500 factions × 3
            # reviewers = 1500 coroutines created upfront, each holding its request +
            # prompt + response). Chunking bounds simultaneous residency while keeping
            # per-request logic (consensus, re-queue) identical.
            CONSENSUS_CHUNK_SIZE = 50
            all_results_list = []
            for _chunk_start in range(0, len(requests_to_process), CONSENSUS_CHUNK_SIZE):
                _chunk = requests_to_process[_chunk_start:_chunk_start + CONSENSUS_CHUNK_SIZE]
                tasks_r1 = [track_task(req, 1) for req in _chunk]
                tasks_r2 = [track_task(req, 2) for req in _chunk]
                tasks_r3 = [track_task(req, 3) for req in _chunk] if three_way_consensus_mode else []
                _chunk_results = await asyncio.gather(*(tasks_r1 + tasks_r2 + tasks_r3), return_exceptions=True)
                all_results_list.extend(_chunk_results)

            def process_results(results_list, reviewer_num):
                processed = {}
                for i, res in enumerate(results_list):
                    try:
                        if isinstance(res, BaseException):
                            processed[requests_to_process[i]['id']] = {'status': 'failure', 'reason': str(res)}
                        else:
                            processed[requests_to_process[i]['id']] = res[1]
                    except Exception as e:
                        print(f"  -> CRITICAL ERROR in process_results for reviewer {reviewer_num}, item {i}: {e}. res was: {res!r}")
                        processed[requests_to_process[i]['id']] = {'status': 'failure', 'reason': f"Internal processing error: {e}"}
                return processed

            requests_for_next_round = []
            for req in requests_to_process:
                req_id, faction_name = req['id'], req['faction']
                res1, res2 = results_r1.get(req_id), results_r2.get(req_id)
                res3 = results_r3.get(req_id) if three_way_consensus_mode else None

                # --- NEW: Resilient consensus logic ---
                valid_responses = []
                failed_invalid_suggestions = []
                for res_idx, res_data in enumerate([res1, res2, res3]):
                    if res_data and res_data.get('status') != 'failure':
                        valid_responses.append(res_data)
                    else:
                        failed_invalid_suggestions.extend(
                            res_data.get('invalid_suggestions', []) if res_data else []
                        )
                        reason = res_data.get('reason') if res_data else "No response"
                        print(f"  -> Faction '{faction_name}' review from Reviewer {res_idx+1} was invalid. Reason: {reason}. Excluding from this round.")

                if len(valid_responses) < 2:
                    print(f"  -> Faction '{faction_name}' review FAILED (fewer than two valid reviewer responses). Retrying ({MAX_REVIEW_ROUNDS - i - 1} round(s) left)...")
                    # Feed the failed reviewers' invalid suggestions back into the next
                    # round's prompt so the retry is not blind (mirrors the disagreement path).
                    # Re-queue only the disputed items when they can be identified.
                    failed_ids = _disputed_review_ids([failed_invalid_suggestions], ROSTER_CONSENSUS_KEYS, set())
                    requeue_req = _build_disputed_requeue_request(req, failed_ids) or req
                    requeue_req['retry_context'] = {'previous_errors': failed_invalid_suggestions}
                    requeue_req['_disputed_keys'] = failed_ids
                    requests_for_next_round.append(requeue_req)
                    continue

                # Use only the valid responses for consensus
                corrections1 = valid_responses[0].get("corrections", [])
                corrections2 = valid_responses[1].get("corrections", [])
                corrections3 = valid_responses[2].get("corrections", []) if len(valid_responses) > 2 else []

                # Consensus on substance, not serialization: identifiers are
                # normalised (str/dict/list -> __review_id__) before comparison;
                # application uses the ORIGINAL correction dicts so the
                # __review_id__ XPath / _find_review_element lookups keep working.
                (set1, set2, set3), originals_by_key = _collect_consensus_sets(
                    [corrections1, corrections2, corrections3], ROSTER_CONSENSUS_KEYS)
                if not three_way_consensus_mode:
                    set3 = set()

                consensus_keys = _compute_consensus_keys(set1, set2, set3, llm_helper.consensus_strategy, three_way_consensus_mode)
                # Safety: every consensus key must resolve to an original correction.
                missing_originals = consensus_keys - set(originals_by_key.keys())
                if missing_originals:
                    print(f"  -> CRITICAL: {len(missing_originals)} consensus key(s) have no original correction. Skipping them.")
                    consensus_keys -= missing_originals
                consensus_corrections = [originals_by_key[t] for t in consensus_keys]

                if consensus_corrections:
                    print(f"  -> Applying {len(consensus_corrections)} agreed-upon corrections for faction '{faction_name}'.")
                    total_corrections_applied = _apply_roster_corrections(req, faction_element_map, consensus_corrections, total_corrections_applied, applied_corrections=applied_corrections)

                all_sets = [set1, set2, set3] if three_way_consensus_mode else [set1, set2]
                if all(len(s) == len(consensus_corrections) for s in all_sets):
                    print(f"  -> Full Consensus REACHED for faction '{faction_name}'.")
                else:
                    print(f"  -> Faction '{faction_name}' review has DISAGREEMENT. Re-queueing for next round ({MAX_REVIEW_ROUNDS - i - 1} round(s) left).")
                    # Re-queue only the disputed roster items (fail-open: full req when
                    # the disputed set cannot be identified). Pools stay intact.
                    disputed_ids = _disputed_review_ids(
                        [corrections1, corrections2, corrections3], ROSTER_CONSENSUS_KEYS, consensus_keys)
                    requeue_req = _build_disputed_requeue_request(req, disputed_ids)
                    if requeue_req is not None and requeue_req is not req:
                        requeue_req['cache_key'] = llm_helper.get_request_hash_id(requeue_req)
                        print(f"    -> Re-queued {sum(len(v) for v in requeue_req['roster'].values())} of {sum(len(v) for v in req['roster'].values())} roster items (disputed only).")
                    else:
                        requeue_req = req
                    # Cross-pollinate reviewer suggestions (mirrors the culture path) so
                    # the next round sees what each reviewer proposed for the disputed items.
                    requeue_req['retry_context'] = {
                        'previous_errors': (res1.get('invalid_suggestions', []) if res1 else []) + (res2.get('invalid_suggestions', []) if res2 else []),
                        'reviewer1_suggestions': _filter_corrections_to_disputed(corrections1, disputed_ids),
                        'reviewer2_suggestions': _filter_corrections_to_disputed(corrections2, disputed_ids),
                        'reviewer3_suggestions': _filter_corrections_to_disputed(corrections3, disputed_ids),
                    }
                    requeue_req['_disputed_keys'] = disputed_ids
                    requests_for_next_round.append(requeue_req)

            # No-progress exit: if the disputed set is unchanged from the previous
            # round, the reviewers are stuck and further rounds cannot help.
            round_signature = tuple(sorted(
                (r['id'], frozenset(r.get('_disputed_keys', set())))
                for r in requests_for_next_round
            ))
            if round_signature == previous_round_signature:
                print(f"\nNo progress in roster review round {i + 1} (disputed set unchanged); ending review cycle early.")
                break
            previous_round_signature = round_signature

            requests_to_process = requests_for_next_round

        else: # Single model logic
            total_tasks = len(requests_to_process)
            completed_tasks = 0
            async def track_task(req):
                nonlocal completed_tasks
                res = await llm_helper.get_roster_review(req, time_period_context, mod_context, unit_to_tier_map, 1, tools=tools, tool_executor=tool_executor)
                completed_tasks += 1
                if completed_tasks % 10 == 0 or completed_tasks == total_tasks:
                    print(f"  -> Processed roster review ({completed_tasks}/{total_tasks}, {total_tasks - completed_tasks} left).")
                return res

            results = await asyncio.gather(*[track_task(req) for req in requests_to_process], return_exceptions=True)
            for i, res in enumerate(results):
                req = requests_to_process[i]
                if isinstance(res, Exception) or not res[1] or res[1].get('status') == 'failure':
                    continue

                corrections = res[1].get("corrections", [])
                if corrections:
                    total_corrections_applied = _apply_roster_corrections(req, faction_element_map, corrections, total_corrections_applied, applied_corrections=applied_corrections)
            break # Single model mode does not iterate

    # 3. Apply uniform thematic units using either the corrected units or the most common
    thematic_requests = [r for r in initial_review_requests if str(r['faction']).startswith('GLOBAL_THEMATIC_FACTION')]
    for req in thematic_requests:
        for item in req['roster']['MenAtArm']:
            maa_type = item['type']
            base_unit = item['current_unit']
            for f_el in factions_to_iterate:
                for el_mod in f_el.findall(f".//MenAtArm[@type='{maa_type}']"):
                    if el_mod.get('key') != base_unit:
                        el_mod.set('key', base_unit)
                        total_corrections_applied += 1

    # Clean up temporary IDs
    for elem in root.findall(".//*[@__review_id__]"):
        del elem.attrib['__review_id__']

    return total_corrections_applied, applied_corrections


@timed_function("run_fallback_review_pass")
async def run_fallback_review_pass(root, llm_helper, time_period_context, mod_context,
                                   faction_pool_cache, all_units, excluded_units_set,
                                   screen_name_to_faction_key_map, faction_key_to_units_map,
                                   faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
                                   culture_to_factions_map, faction_to_heritage_map, heritage_to_factions_map,
                                   faction_to_heritages_map, ck3_maa_definitions,
                                   faction_to_prefix_map=None, unit_to_tier_map=None,
                                   unit_to_class_map=None, unit_categories=None, unit_to_training_level=None,
                                   thematic_maa_types=None, faction_to_json_map=None, faction_culture_map=None,
                                   tools=None, tool_executor=None, included_units_set=None):
    """
    Reviews global-pool fallback assignments (marked with __cc_fallback__ by the
    late-cleanup passes) through the same tournament machinery as the main roster
    review. ONE merged request per affected faction; markers are cleared on every
    reviewed slot afterwards so markers remaining at report time were stamped
    post-round and are reported as reviewed:false.

    Global thematic uniformity (plan: Fallback Review — Global Thematic MAA
    Uniformity): thematic MenAtArm slots are stripped from every per-faction
    request, tallied across factions (excluding 'Default' and excluded keys),
    and reviewed exactly ONCE via GLOBAL_THEMATIC_FACTION_FALLBACK_CHUNK_n
    requests (chunk size 30). The winning key is then applied uniformly to ALL
    factions' slots of that type, and the reviewed types' markers are cleared so
    the fallback report lists them reviewed:true.
    Returns (corrections_applied, round_results, applied_corrections) where
    applied_corrections is a list of (faction_name, tag, old_key, new_key) for
    the continual-learning feedback loop (plan 4.2/4.3).
    """
    from mapper_tools import fallback_tracking
    if not llm_helper or not llm_helper.network_calls_enabled:
        return 0, []

    slots_by_faction = fallback_tracking.collect_fallback_slots(root)
    slots_by_faction = {f: slots for f, slots in slots_by_faction.items() if slots}
    if not slots_by_faction:
        print("No fallback markers found. Fallback review round skipped.")
        return 0, [], []

    total_slots = sum(len(s) for s in slots_by_faction.values())
    print(f"\n--- Starting Fallback Review Round ({total_slots} fallback slot(s) in {len(slots_by_faction)} faction(s)) ---")

    faction_element_map = {f.get('name'): f for f in root.findall('Faction') if f.get('name')}
    thematic_set = set(thematic_maa_types) if thematic_maa_types else set()
    tags_to_review = ['General', 'Knights', 'Levies', 'Garrison', 'MenAtArm']

    # Global thematic fallback tally (plan: Fallback Review — Global Thematic MAA
    # Uniformity): marked thematic MenAtArm slots are collected here instead of
    # being reviewed per-faction, so the round reviews each type exactly ONCE and
    # applies one uniform key across ALL factions (mirrors the main review's
    # global thematic tally + chunked requests).
    global_thematic_fallback_tally = {}     # maa_type -> [current keys]
    global_thematic_fallback_elements = {}  # maa_type -> [(faction_name, slot_dict)]

    # Inject temporary unique IDs so tournament corrections map back to elements.
    temp_id_counter = 0
    for faction_name, slots in slots_by_faction.items():
        faction_element = faction_element_map.get(faction_name)
        if faction_element is None:
            continue
        for child in faction_element:
            if child.tag in tags_to_review:
                child.set('__review_id__', str(temp_id_counter))
                temp_id_counter += 1

    requests = []
    for faction_name, slots in slots_by_faction.items():
        faction_element = faction_element_map.get(faction_name)
        if faction_element is None:
            continue
        roster = faction_xml_utils.get_roster_as_dict(faction_element)
        if not roster or not any(roster.values()):
            continue

        # Global thematic uniformity (plan: Fallback Review — Global Thematic MAA
        # Uniformity): thematic MenAtArm slots are STRIPPED from every per-faction
        # request and reviewed exactly ONCE globally, so a per-faction correction
        # can never diverge one faction's thematic key from another's. Marked
        # thematic slots are tallied (excluding 'Default') for the global chunk.
        if thematic_set and roster.get('MenAtArm'):
            roster['MenAtArm'] = [
                m for m in roster['MenAtArm'] if m.get('type') not in thematic_set
            ]
        if faction_name != "Default":
            for slot in slots:
                if slot['tag'] != 'MenAtArm':
                    continue
                slot_type = slot['element'].get('type')
                if slot_type and slot_type in thematic_set:
                    global_thematic_fallback_tally.setdefault(slot_type, []).append(slot['key'])
                    global_thematic_fallback_elements.setdefault(slot_type, []).append((faction_name, slot))
        if not roster or not any(roster.values()):
            continue  # nothing reviewable per-faction after the thematic strip

        local_pool, _, unfiltered_tiered_pools = await faction_xml_utils.get_cached_faction_working_pool(
            faction_name, faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
            faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
            culture_to_factions_map, excluded_units_set, faction_to_heritage_map, heritage_to_factions_map,
            faction_to_heritages_map,
            included_units_set=included_units_set
        )

        cultural_pool = set()
        if len(unfiltered_tiered_pools) > 0: cultural_pool.update(unfiltered_tiered_pools[0])
        if len(unfiltered_tiered_pools) > 1: cultural_pool.update(unfiltered_tiered_pools[1])
        cultural_prefixes = shared_utils.derive_cultural_prefixes(cultural_pool)
        dominant_prefixes = shared_utils.derive_cultural_prefixes(cultural_pool, dominant_only=True)
        # ponytail: no LLM prefix inference here (the main review already ran for
        # these factions); truly empty-pool factions get no seeded candidates, so
        # their fallback picks are reviewed but typically kept. Upgrade path = reuse
        # the main review's inferred_prefix_map.

        # Expected Attila classes per MAA type (reviewer validators consult this).
        maa_type_classes = {}
        for unit_item in roster.get('MenAtArm', []):
            maa_type = unit_item.get('type')
            if maa_type and maa_type not in maa_type_classes:
                internal_type = ck3_maa_definitions.get(maa_type) if ck3_maa_definitions else None
                expected = mappings.CK3_TYPE_TO_ATTILA_CLASS.get(maa_type) or (mappings.CK3_TYPE_TO_ATTILA_CLASS.get(internal_type) if internal_type else None)
                if expected:
                    # Defensive guard: a bare-string mapping would char-sort under sorted();
                    # coerce to a list first so a future string can never corrupt the class set.
                    expected_list = expected if isinstance(expected, (list, tuple, set)) else [expected]
                    maa_type_classes[maa_type] = sorted(expected_list)

        # Faction JSON exclusion sets (review-pipeline parity with the main review).
        # Filter request copies only; never the shared faction_pool_cache pools.
        json_group_data = faction_to_json_map.get(faction_name) if faction_to_json_map else None
        roster_maa_types = [m.get('type') for m in roster.get('MenAtArm', []) if m.get('type')]
        applicable_exclusions = faction_json_utils.get_applicable_json_exclusions(
            faction_name, json_group_data, faction_culture_map, all_units, maa_types=roster_maa_types)
        json_core_exclusions = applicable_exclusions['core']
        json_maa_exclusions = applicable_exclusions['maa']
        json_exclusion_union = set(json_core_exclusions)
        for _s in json_maa_exclusions.values():
            json_exclusion_union.update(_s)
        if json_exclusion_union:
            local_pool = {u for u in local_pool if u not in json_exclusion_union}
            unfiltered_tiered_pools = [{u for u in t if u not in json_exclusion_union} for t in unfiltered_tiered_pools]

        validation_pool = set(local_pool)
        for tier_pool in unfiltered_tiered_pools:
            validation_pool.update(tier_pool)

        # known_bad_units: the fallback slots themselves, with the D5 reason strings.
        known_bad_units = []
        for slot in slots:
            # Thematic slots were stripped from this roster; never advertise them
            # as correctable, or a rogue reviewer correction could diverge one
            # faction's thematic key before the uniform pass restores it.
            if slot['tag'] == 'MenAtArm' and slot['element'].get('type') in thematic_set:
                continue
            rid = slot['element'].get('__review_id__')
            if rid is None:
                continue  # thematic-filtered or non-reviewable element
            reason_text = fallback_tracking.REASON_DESCRIPTIONS.get(slot['reason'], slot['reason'])
            known_bad_units.append({
                'tag': slot['tag'],
                'identifier': {'__review_id__': rid},
                'current_unit': slot['key'],
                'reasons': [reason_text],
            })

        faction_key = shared_utils.resolve_faction_key(faction_name, screen_name_to_faction_key_map)
        req_obj = {
            'id': f"review|{faction_name}|fallback",
            'faction': faction_name, 'subculture': faction_to_subculture_map.get(faction_key),
            'roster': roster, 'local_unit_pool': local_pool, 'tiered_pools': unfiltered_tiered_pools,
            'prefix': faction_to_prefix_map.get(faction_name) if faction_to_prefix_map else None,
            'tools': tools,
            'validation_pool': sorted(list(validation_pool)),
            'thematic_maa_types': sorted(thematic_set),
            'cultural_prefixes': sorted(cultural_prefixes),
            'dominant_prefixes': sorted(dominant_prefixes),
            'known_bad_units': known_bad_units,
        }
        if maa_type_classes:
            req_obj['maa_type_classes'] = maa_type_classes
        # Attach exclusion fields ONLY when non-empty, mirroring the main review's
        # byte-identical-request convention for factions without bans.
        if json_core_exclusions:
            req_obj['json_excluded_units_core'] = sorted(json_core_exclusions)
        if json_maa_exclusions:
            req_obj['json_excluded_units_maa'] = {k: sorted(v) for k, v in json_maa_exclusions.items()}
        req_obj['cache_key'] = llm_helper.get_request_hash_id(req_obj)
        requests.append(req_obj)

    # --- Global thematic fallback: build the deduplicated global roster (plan step 3) ---
    # Per type, keep only keys that exist and are not excluded, then seed the
    # chunk with the most-common current key so the tournament reviews a real,
    # already-assigned unit (mirrors the main review's global thematic roster).
    global_thematic_fallback_roster = {'MenAtArm': []}
    from collections import Counter
    _excluded = excluded_units_set or set()
    for maa_type, keys in global_thematic_fallback_tally.items():
        valid_keys = [k for k in keys if k in all_units and k not in _excluded]
        if not valid_keys:
            continue  # every candidate excluded/unknown -> no chunk entry, markers stay
        best_k = Counter(valid_keys).most_common(1)[0][0]
        global_thematic_fallback_roster['MenAtArm'].append({
            'key': best_k,
            'current_unit': best_k,
            'identifier': {'__review_id__': f"global_thematic_fallback_{maa_type}"},
            'type': maa_type,
        })

    # --- Global thematic fallback: chunked global requests (plan step 4) ---
    # Pseudo faction name MUST start with GLOBAL_THEMATIC_FACTION so the existing
    # routing in _apply_roster_corrections (startswith check) applies the judge's
    # winner to the request roster for uniform application below.
    if global_thematic_fallback_roster['MenAtArm']:
        THEMATIC_FALLBACK_CHUNK_SIZE = 30
        # R6 pattern: compute the sorted global pool ONCE and share one list
        # object across every chunk request.
        sorted_all_units = sorted(list(all_units))
        fallback_thematic_maas = global_thematic_fallback_roster['MenAtArm']
        fallback_thematic_chunks = [
            fallback_thematic_maas[i:i + THEMATIC_FALLBACK_CHUNK_SIZE]
            for i in range(0, len(fallback_thematic_maas), THEMATIC_FALLBACK_CHUNK_SIZE)
        ]
        for idx, chunk in enumerate(fallback_thematic_chunks):
            req_obj = {
                'id': f"review|GLOBAL_THEMATIC_FALLBACK_CHUNK_{idx}",
                'faction': f"GLOBAL_THEMATIC_FACTION_FALLBACK_CHUNK_{idx}",
                'subculture': "Global",
                'roster': {'MenAtArm': chunk},
                'local_unit_pool': sorted_all_units,
                'tiered_pools': [sorted_all_units],
                'prefix': None,
                'tools': tools,
                'validation_pool': sorted_all_units,
                'thematic_maa_types': sorted(thematic_set),
                'cultural_prefixes': [],
                'dominant_prefixes': [],
                'maa_type_classes': {
                    mt: sorted(mappings.CK3_TYPE_TO_ATTILA_CLASS.get(mt)
                               or mappings.CK3_TYPE_TO_ATTILA_CLASS.get(
                                   ck3_maa_definitions.get(mt) if ck3_maa_definitions else None)
                               or [])
                    for mt in {item.get('type') for item in chunk if item.get('type')}
                    if (mappings.CK3_TYPE_TO_ATTILA_CLASS.get(mt)
                        or mappings.CK3_TYPE_TO_ATTILA_CLASS.get(
                            ck3_maa_definitions.get(mt) if ck3_maa_definitions else None))
                },
            }
            req_obj['cache_key'] = llm_helper.get_request_hash_id(req_obj)
            requests.append(req_obj)

    if not requests:
        for elem in root.findall(".//*[@__review_id__]"):
            del elem.attrib['__review_id__']
        return 0, [], []

    # Reuse the existing tournament machinery unchanged (D4/R4).
    fallback_corrections = []
    total_applied = await _run_tournament_roster_review(
        llm_helper, requests, time_period_context, mod_context,
        unit_to_tier_map, faction_element_map, tools, tool_executor,
        applied_corrections=fallback_corrections
    )

    round_results = []

    # --- Global thematic fallback: uniform application (plan step 5) ---
    # The tournament's judge winner was written into each global chunk request's
    # roster by _apply_roster_corrections' GLOBAL_THEMATIC_FACTION branch
    # (item['current_unit'] = suggested_unit). Apply that key uniformly to EVERY
    # faction's MenAtArm slots of the same type so the cross-faction uniformity
    # invariant holds even for slots that were never marked. These stamps are NOT
    # appended to fallback_corrections (mirrors the main review: avoids N
    # duplicate rejection-memory entries per type feeding continual learning).
    global_reviewed_types = set()
    for req in requests:
        if not str(req['faction']).startswith('GLOBAL_THEMATIC_FACTION'):
            continue
        for item in req['roster']['MenAtArm']:
            maa_type = item.get('type')
            base_unit = item.get('current_unit')
            if not maa_type or not base_unit:
                continue
            global_reviewed_types.add(maa_type)
            for f_el in root.findall('Faction'):
                for el in f_el.findall(f".//MenAtArm[@type='{maa_type}']"):
                    if el.get('key') != base_unit:
                        el.set('key', base_unit)
                        total_applied += 1
            print(f"  -> Applied uniform thematic key '{base_unit}' for MenAtArm type '{maa_type}' across all factions.")

    # --- Global thematic fallback: round results + marker clearing (plan steps 6/8) ---
    # Every marked slot of a globally reviewed type was reviewed exactly once, so
    # it is reported reviewed:true and its marker cleared. Marker clearing covers
    # ALL factions' slots of the reviewed type (including unmarked ones the
    # uniform application above just stamped) so no residual marker survives.
    for maa_type in global_reviewed_types:
        for f_el in root.findall('Faction'):
            for el in f_el.findall(f".//MenAtArm[@type='{maa_type}']"):
                if fallback_tracking.FALLBACK_ATTR in el.attrib:
                    del el.attrib[fallback_tracking.FALLBACK_ATTR]
    for maa_type, entries in global_thematic_fallback_elements.items():
        if maa_type not in global_reviewed_types:
            continue  # every candidate key excluded -> never reviewed, markers stay
        for faction_name, slot in entries:
            element = slot['element']
            corrected_to = None
            if element.get('key') != slot['key']:
                corrected_to = element.get('key')
            round_results.append({
                'faction': faction_name,
                'tag': slot['tag'],
                'key': slot['key'],
                'old_key': slot['key'],
                'mechanism': slot['reason'],
                'corrected_to': corrected_to,
            })

    # Build round results and clear markers ONLY on slots that actually went
    # through the round (corrected or kept). Factions skipped by the round keep
    # their markers so the report lists their slots as reviewed:false.
    reviewed_factions = {req['faction'] for req in requests}
    for faction_name, slots in slots_by_faction.items():
        if faction_name not in reviewed_factions:
            continue
        for slot in slots:
            element = slot['element']
            # Thematic MenAtArm slots are owned by the global block above (or were
            # never reviewed at all -- e.g. the 'Default' faction, excluded from the
            # tally): never emit a per-faction entry or clear their marker here, or
            # the report would double-count them / mark unreviewed slots reviewed.
            if slot['tag'] == 'MenAtArm' and element.get('type') in thematic_set:
                continue
            rid = element.get('__review_id__')
            corrected_to = None
            if rid is not None and element.get('key') != slot['key']:
                corrected_to = element.get('key')
            round_results.append({
                'faction': faction_name,
                'tag': slot['tag'],
                'key': slot['key'],
                'old_key': slot['key'],
                'mechanism': slot['reason'],
                'corrected_to': corrected_to,
            })
            if fallback_tracking.FALLBACK_ATTR in element.attrib:
                del element.attrib[fallback_tracking.FALLBACK_ATTR]

    # Clean up temporary IDs
    for elem in root.findall(".//*[@__review_id__]"):
        del elem.attrib['__review_id__']

    print(f"Fallback review round complete. Applied {total_applied} correction(s) across {len(requests)} faction(s).")
    return total_applied, round_results, fallback_corrections


@timed_function("run_llm_levy_composition_pass")
async def run_llm_levy_composition_pass(llm_helper, requests, time_period_context, mod_context, llm_threads,
                                      faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
                                      faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
                                      culture_to_factions_map, faction_to_heritage_map, heritage_to_factions_map,
                                      faction_to_heritages_map, unit_to_screen_name_map, unit_to_class_map,
                                      unit_to_description_map, curation_results=None, tools=None, tool_executor=None):
    """
    Runs the LLM pass to generate levy compositions for factions that need them.
    The results are written to the cache for the low-confidence procedural pass to apply.
    """
    if not llm_helper or not llm_helper.network_calls_enabled or not requests:
        return

    print(f"\n--- Running LLM Levy Composition Pass for {len(requests)} factions ---")

    # 1. Build full request objects
    full_requests = []
    for failure_data in requests:
        faction_name = failure_data['faction_element'].get('name')

        # Get tiered pools for this faction
        tiered_pools, tiered_log_strings = faction_xml_utils.get_all_tiered_pools(
            faction_name, faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
            faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
            culture_to_factions_map, failure_data.get('excluded_units_set', set()), faction_to_heritage_map,
            heritage_to_factions_map, faction_to_heritages_map,
            restrict_to_faction_only=False, # Levies can use broader pools
            llm_helper=llm_helper, time_period_context=time_period_context,
            unit_to_screen_name_map=unit_to_screen_name_map, unit_to_class_map=unit_to_class_map,
            unit_to_description_map=unit_to_description_map, curation_results=curation_results,
            tools=tools, tool_executor=tool_executor
        )

        if not tiered_pools:
            continue

        prioritized_candidates = {}
        validation_pool = set()
        for i, pool in enumerate(tiered_pools):
            tier_name = tiered_log_strings[i] if i < len(tiered_log_strings) else f"Tier {i+1}"
            prioritized_candidates[tier_name] = sorted(list(pool))
            validation_pool.update(pool)

        req_obj = failure_data.copy()
        req_obj['prioritized_candidates'] = prioritized_candidates
        req_obj['validation_pool'] = sorted(list(validation_pool))
        req_obj['id'] = f"LevyComposition|{faction_name}|tier_{req_obj['tier'] if req_obj['tier'] is not None else 'any'}"
        req_obj['cache_key'] = llm_helper.get_request_hash_id(req_obj)
        full_requests.append(req_obj)

    # 2. Filter against cache
    cached_results, uncached_requests, cache_modified = llm_helper.filter_requests_against_cache(full_requests)
    if cache_modified:
        asyncio.create_task(llm_helper.save_cache())

    print(f"  -> Found {len(cached_results)} valid cached levy compositions. {len(uncached_requests)} factions require LLM call.")

    # 3. Process uncached requests
    if uncached_requests:
        print(f"  -> Submitting {len(uncached_requests)} levy composition requests to LLM using {llm_threads} threads...")

        total_tasks = len(uncached_requests)
        completed_tasks = 0
        async def track_task(req):
            nonlocal completed_tasks
            res = await llm_helper.get_levy_composition(req, time_period_context, mod_context, tools=tools, tool_executor=tool_executor)
            completed_tasks += 1
            print(f"  -> Processed levy composition request ({completed_tasks}/{total_tasks}).")
            return res

        tasks = [track_task(req) for req in uncached_requests]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Log errors if any
        for i, res in enumerate(results):
            if isinstance(res, BaseException):
                req_id = uncached_requests[i]['id']
                print(f"  -> ERROR: A levy composition request for '{req_id}' generated an exception: {res}")


    print("LLM Levy Composition Pass complete.")


@timed_function("run_llm_rank_assignment_pass")
async def run_llm_rank_assignment_pass(llm_helper, rank_assignment_failures, time_period_context, mod_context, llm_threads, tools=None, tool_executor=None):
    """
    Runs the LLM pass that decides which rank (1-3) a JSON-mandated General/Knights
    override unit occupies. The sync roster pass placed the override at rank 1 and left
    ranks 2/3 keyless; this pass optionally moves it to the LLM-chosen rank, swapping
    with whichever element occupies that rank so ranks stay distinct.
    Returns the number of rank changes applied.
    """
    if not rank_assignment_failures:
        return 0
    if not llm_helper:
        print("  -> LLM helper unavailable; JSON override units keep their default rank 1 placement.")
        return 0

    print(f"\n--- Running LLM Rank Assignment Pass for {len(rank_assignment_failures)} override slot(s) ---")

    # 1. Build request objects, keeping a reference to the originating failure for application.
    requests = []
    for failure in rank_assignment_failures:
        rank_tag = failure.get('rank_tag') or failure.get('tag_name') or 'General'
        faction_element = failure.get('faction_element')
        faction_name = failure.get('faction_name') or (faction_element.get('name') if faction_element is not None else 'Unknown')
        override_unit = failure.get('override_unit')
        req_obj = {
            'id': f"rank_assignment|{faction_name}|{rank_tag}|{override_unit}",
            'faction_name': faction_name,
            'rank_tag': rank_tag,
            'override_unit': override_unit,
            'other_candidates': failure.get('other_candidates', []),
        }
        req_obj['cache_key'] = llm_helper.get_request_hash_id(req_obj)
        req_obj['_failure_data'] = failure
        requests.append(req_obj)

    # 2. Filter against cache
    cached_results, uncached_requests, cache_modified = llm_helper.filter_requests_against_cache(requests)
    if cache_modified:
        asyncio.create_task(llm_helper.save_cache())

    print(f"  -> Found {len(cached_results)} valid cached rank assignments. {len(uncached_requests)} requests require LLM call.")

    # 3. Process uncached requests (get_rank_assignment caches its own results).
    network_results = {}
    if uncached_requests and llm_helper.network_calls_enabled:
        print(f"  -> Submitting {len(uncached_requests)} rank assignment requests to LLM using {llm_threads} threads...")
        tasks = [
            llm_helper.get_rank_assignment(req, time_period_context, mod_context, tools=tools, tool_executor=tool_executor)
            for req in uncached_requests
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for i, res in enumerate(results):
            req_id = uncached_requests[i]['id']
            if isinstance(res, BaseException):
                print(f"  -> ERROR: A rank assignment request for '{req_id}' generated an exception: {res}")
                continue
            try:
                req_id_from_future, result_data = res
            except (TypeError, ValueError) as e:
                print(f"  -> ERROR: Could not unpack rank assignment result for '{req_id}': {res}. Error: {e}")
                continue
            if result_data:
                network_results[req_id_from_future] = result_data

    # 4. Apply the chosen rank (fallback: rank 1, the placeholder position).
    final_results = {**cached_results, **network_results}
    changes = 0
    for req in requests:
        failure = req['_failure_data']
        faction_element = failure.get('faction_element')
        rank_tag = req['rank_tag']
        override_key = req['override_unit']
        if faction_element is None or not override_key:
            continue

        result_data = final_results.get(req['id'])
        chosen_rank = result_data.get('chosen_rank') if result_data else None
        if chosen_rank not in (1, 2, 3):
            chosen_rank = 1  # Safe default: keep the placeholder rank assigned by the sync pass.

        tags = faction_element.findall(rank_tag)
        override_el = next((el for el in tags if el.get('key') == override_key), None)
        if override_el is None:
            continue
        current_rank = override_el.get('rank') or '1'
        target_rank = str(chosen_rank)
        if current_rank == target_rank:
            continue

        # Swap ranks with the element occupying the target rank (keyless or not),
        # so each rank keeps exactly one element.
        occupant = next((el for el in tags if el is not override_el and el.get('rank') == target_rank), None)
        override_el.set('rank', target_rank)
        if occupant is not None:
            occupant.set('rank', current_rank)
        changes += 1
        print(f"    -> LLM rank assignment: '{override_key}' moved to rank {target_rank} for <{rank_tag}> in '{req['faction_name']}'.")

    print(f"LLM Rank Assignment Pass complete. {changes} rank change(s) applied.")
    return changes


@timed_function("run_llm_semantic_faction_matching")
async def run_llm_semantic_faction_matching(llm_helper, empty_factions, populated_factions_info, time_period_context, mod_context, llm_threads, tools=None, tool_executor=None):
    """
    Uses the LLM to find up to 5 most similar populated factions for each empty faction.
    """
    if not llm_helper or not llm_helper.network_calls_enabled or not empty_factions:
        return {}

    print(f"\n--- Running LLM Semantic Faction Matching for {len(empty_factions)} factions with empty pools ---")

    # 1. Prepare requests
    requests = []
    for faction_data in empty_factions:
        name = faction_data['name']
        req_id = f"semantic_match|{name}"
        req_obj = {
            'id': req_id,
            'faction_name': name,
            'subculture': faction_data.get('subculture'),
            'heritage': faction_data.get('heritage'),
            'populated_factions': populated_factions_info,
            'validation_pool': [f['name'] for f in populated_factions_info]
        }
        req_obj['cache_key'] = llm_helper.get_request_hash_id(req_obj)
        requests.append(req_obj)
    request_map = {req['id']: req for req in requests}

    # 2. Filter against cache
    cached_results, uncached_requests, cache_modified = llm_helper.filter_requests_against_cache(requests)
    if cache_modified:
        asyncio.create_task(llm_helper.save_cache())

    print(f"  -> Found {len(cached_results)} valid cached semantic matches. {len(uncached_requests)} requests require LLM call.")

    # 3. Process uncached requests
    network_llm_results = {}
    if uncached_requests:
        print(f"  -> Submitting {len(uncached_requests)} semantic matching requests to LLM using {llm_threads} threads...")
        network_llm_results_list = []

        total_tasks = len(uncached_requests)
        completed_tasks = 0
        async def track_task(req):
            nonlocal completed_tasks
            res = await llm_helper.get_semantic_faction_matches(req, time_period_context, mod_context, tools=tools, tool_executor=tool_executor)
            completed_tasks += 1
            print(f"  -> Processed semantic matching request ({completed_tasks}/{total_tasks}).")
            return res

        tasks = [track_task(req) for req in uncached_requests]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, res in enumerate(results):
            req_id = uncached_requests[i]['id']
            if isinstance(res, BaseException):
                print(f"  -> ERROR: A semantic matching request for '{req_id}' generated an exception: {res}")
                continue

            req_id_from_future, result_data = res
            if result_data:
                network_llm_results_list.append((req_id_from_future, result_data))
                with llm_helper.cache_lock:
                    llm_helper.cache[req_id_from_future] = result_data
                if (i + 1) % CACHE_SAVE_INTERVAL == 0:
                    print(f"  -> Saving intermediate LLM cache ({i + 1} network semantic matching requests processed)...")
                    asyncio.create_task(llm_helper.save_cache())

        network_llm_results = dict(network_llm_results_list)
        if network_llm_results:
            print("  -> Performing final cache save for semantic matching batch.")
            asyncio.create_task(llm_helper.save_cache())

    # 4. Combine and process results
    final_results = {**cached_results, **network_llm_results}
    semantic_map = {}
    valid_names = {f['name'] for f in populated_factions_info}

    request_map = {req['id']: req for req in requests}
    for req_id, result_data in final_results.items():
        original_request = request_map.get(req_id)
        if not original_request:
            print(f"  -> WARNING: Could not find original request for result with ID {req_id}. Skipping.")
            continue
        faction_name = original_request['faction_name']
        similar_factions = result_data.get("similar_factions", [])

        # Filter for valid names and limit to 5 (LLM may return dicts like {"name": ...}; coerce to strings)
        coerced = []
        for item in similar_factions:
            if isinstance(item, str):
                coerced.append(item)
            elif isinstance(item, dict):
                name_val = item.get("name") or item.get("faction_name") or item.get("faction")
                if isinstance(name_val, str):
                    coerced.append(name_val)
        valid_matches = [name for name in coerced if name in valid_names][:5]
        if valid_matches:
            semantic_map[faction_name] = valid_matches
            print(f"  - Faction '{faction_name}' semantically matched to: {', '.join(valid_matches)}")

    print(f"LLM Semantic Faction Matching complete. Found matches for {len(semantic_map)} factions.")
    return semantic_map



@timed_function("run_batch_llm_pool_curation_pass")
async def run_batch_llm_pool_curation_pass(llm_helper, requests, time_period_context, mod_context, llm_threads, tools=None, tool_executor=None):
    """
    Runs LLM pool curation for a batch of factions in parallel, processing them in smaller chunks
    to avoid overwhelming the system or triggering API rate limits.
    """
    if not llm_helper or not llm_helper.network_calls_enabled or not requests:
        return {}

    print(f"\\n--- Running Batched LLM Pool Curation for {len(requests)} factions ---")

    cached_results, uncached_requests, cache_modified = llm_helper.filter_requests_against_cache(requests)
    if cache_modified:
        asyncio.create_task(llm_helper.save_cache())

    print(f"  -> Found {len(cached_results)} valid cached curation results. {len(uncached_requests)} factions require LLM call.")

    network_results = {}
    if uncached_requests:
        LLM_BATCH_SIZE = 30  # Process in chunks to avoid overwhelming the system/API
        num_batches = (len(uncached_requests) + LLM_BATCH_SIZE - 1) // LLM_BATCH_SIZE
        print(f"  -> Submitting {len(uncached_requests)} pool curation requests to LLM in {num_batches} batches of up to {LLM_BATCH_SIZE} each...")

        for i in range(num_batches):
            start_index = i * LLM_BATCH_SIZE
            end_index = min((i + 1) * LLM_BATCH_SIZE, len(uncached_requests))
            current_batch = uncached_requests[start_index:end_index]

            print(f"    -> Processing batch {i + 1}/{num_batches} ({len(current_batch)} requests)...")

            total_tasks = len(current_batch)
            completed_tasks = 0
            async def track_task(req):
                nonlocal completed_tasks
                res = await llm_helper.get_pool_curation(req, time_period_context, mod_context, tools=tools, tool_executor=tool_executor)
                completed_tasks += 1
                if completed_tasks % 10 == 0 or completed_tasks == total_tasks:
                     print(f"      -> Chunk progress: ({completed_tasks}/{total_tasks}).")
                return res

            tasks = [track_task(req) for req in current_batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            batch_had_results = False
            for j, res in enumerate(results):
                req_id = current_batch[j]['id']
                if isinstance(res, BaseException):
                    print(f"  -> ERROR: A pool curation request for '{req_id}' generated an exception: {res}")
                    network_results[req_id] = {"units_to_remove": []}
                else:
                    # The get_pool_curation function already saves the result to the cache.
                    # We just need to collect the results for the return value and know that a result was processed.
                    req_id_from_future, result_data = res
                    network_results[req_id_from_future] = result_data
                    batch_had_results = True

            # Save cache to disk after each batch to persist progress
            if batch_had_results:
                asyncio.create_task(llm_helper.save_cache())
                print(f"    -> Cache save triggered after processing batch {i + 1}.")


    final_results = {**cached_results, **network_results}

    # Map back to individual factions, merging removals across chunks of the
    # same pool (a pool may be split into multiple curation requests).
    faction_curation_map = {}
    request_map = {req['id']: req for req in requests}

    for req_id, data in final_results.items():
        original_req = request_map.get(req_id)
        if original_req:
            units_to_remove = data.get("units_to_remove", [])
            # Normalize entries: the LLM may return dicts (e.g. {"unit_key": ...}) instead of plain strings
            unit_keys = []
            for item in units_to_remove:
                if isinstance(item, dict):
                    key = item.get('unit_key') or item.get('key') or item.get('unit')
                    if key:
                        unit_keys.append(key)
                elif isinstance(item, str):
                    unit_keys.append(item)
            for fname in original_req.get('faction_names', []):
                faction_curation_map.setdefault(fname, set()).update(unit_keys)

    # Convert accumulated sets to sorted lists for downstream consumers.
    return {fname: sorted(units) for fname, units in faction_curation_map.items()}


@timed_function("run_llm_pool_generation_pass")
async def run_llm_pool_generation_pass(llm_helper, faction_name, subculture, heritage, astradb_client, unit_to_screen_name_map, unit_to_class_map, unit_to_description_map, time_period_context, mod_context, llm_threads, tools=None, tool_executor=None):
    """
    Uses Vector DB for semantic search and LLM to generate a new working pool for a faction.
    """
    if not llm_helper or not llm_helper.network_calls_enabled or not astradb_client:
        return set()

    print(f"  -> Running LLM Pool Generation for '{faction_name}' as its procedural pool is empty.")

    # Stage 1: Semantic Search
    query_text = f"A faction of {subculture} subculture and {heritage} heritage, known as {faction_name}."
    print(f"    -> Performing semantic search with query: '{query_text}'")
    try:
        # Use the client's search method
        similar_units = await astradb_client.search_units(query_text, k=150)
        if not similar_units:
            print("    -> Semantic search returned no results. Cannot generate pool.")
            return set()
        print(f"    -> Semantic search found {len(similar_units)} potentially relevant units.")
    except Exception as e:
        print(f"    -> ERROR during semantic search: {e}")
        return set()

    # Stage 2: LLM Refinement
    semantic_matches_details = []
    for unit_key, score in similar_units:
        name = unit_to_screen_name_map.get(unit_key, unit_key)
        u_class = unit_to_class_map.get(unit_key, 'N/A')
        desc = unit_to_description_map.get(unit_key, 'No description.')
        semantic_matches_details.append(f"Key: {unit_key}, Name: {name}, Class: {u_class}, Desc: {desc} (Similarity: {score:.3f})")

    req_id = f"pool_generation|{faction_name}"
    request = {
        'id': req_id,
        'faction_name': faction_name,
        'subculture': subculture,
        'heritage': heritage,
        'semantic_matches': semantic_matches_details,
        'validation_pool': [key for key, score in similar_units]
    }
    request['cache_key'] = llm_helper.get_request_hash_id(request)

    cached_results, uncached_requests, cache_modified = llm_helper.filter_requests_against_cache([request])
    if cache_modified:
        asyncio.create_task(llm_helper.save_cache())

    if cached_results:
        generated_pool = cached_results[req_id].get("generated_pool", [])
        print(f"  -> Found cached generated pool with {len(generated_pool)} units.")
        return set(generated_pool)

    if not uncached_requests:
        return set()

    _, result_data = await llm_helper.get_pool_generation(uncached_requests[0], time_period_context, mod_context, tools=tools, tool_executor=tool_executor)
    generated_pool = result_data.get("generated_pool", [])

    with llm_helper.cache_lock:
        llm_helper.cache[req_id] = result_data
    asyncio.create_task(llm_helper.save_cache())

    print(f"  -> LLM generated a new pool with {len(generated_pool)} units.")
    return set(generated_pool)


@timed_function("run_llm_maa_mapping_pass")
async def run_llm_maa_mapping_pass(llm_helper, requests, time_period_context, mod_context, llm_threads, tools=None, tool_executor=None):
    """
    Uses the LLM to get mappings for new CK3 Men-at-Arms types.
    """
    if not llm_helper or not llm_helper.network_calls_enabled or not requests:
        return {}

    print(f"\n--- Running LLM MAA Mapping Pass for {len(requests)} new types ---")

    # 1. Prepare requests with correct cache IDs
    for req in requests:
        req_id = f"maa_mapping|{req['ck3_maa_definition']}"
        req['id'] = req_id
        # Add validation pool for cache checking
        req['validation_pool'] = {
            'attila_classes': req['attila_classes'],
            'attila_roles': req['attila_roles'],
            'attila_max_categories': req['attila_max_categories']
        }
        # Generate hash from the full request object
        req['cache_key'] = llm_helper.get_request_hash_id(req)

    # 2. Filter against cache
    cached_results, uncached_requests, cache_modified = llm_helper.filter_requests_against_cache(requests)
    if cache_modified:
        asyncio.create_task(llm_helper.save_cache())

    print(f"  -> Found {len(cached_results)} valid cached MAA mappings. {len(uncached_requests)} requests require LLM call.")

    # 3. Process uncached requests
    network_llm_results = {}
    if uncached_requests:
        print(f"  -> Submitting {len(uncached_requests)} MAA mapping requests to LLM using {llm_threads} threads...")
        network_llm_results_list = []

        total_tasks = len(uncached_requests)
        completed_tasks = 0
        async def track_task(req):
            nonlocal completed_tasks
            res = await llm_helper.get_maa_mapping(req, time_period_context, mod_context, tools=tools, tool_executor=tool_executor)
            completed_tasks += 1
            print(f"  -> Processed MAA mapping request ({completed_tasks}/{total_tasks}).")
            return res

        tasks = [track_task(req) for req in uncached_requests]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, res in enumerate(results):
            req_id = uncached_requests[i]['id']
            if isinstance(res, BaseException):
                print(f"  -> ERROR: An MAA mapping request for '{req_id}' generated an exception: {res}")
                continue

            req_id_from_future, result_data = res
            if result_data:
                network_llm_results_list.append((req_id_from_future, result_data))
                with llm_helper.cache_lock:
                    llm_helper.cache[req_id_from_future] = result_data
                if (i + 1) % CACHE_SAVE_INTERVAL == 0:
                    asyncio.create_task(llm_helper.save_cache())

        network_llm_results = dict(network_llm_results_list)
        if network_llm_results:
            asyncio.create_task(llm_helper.save_cache())

    # 4. Combine and process results
    final_results = {**cached_results, **network_llm_results}
    new_mappings = {}

    request_map = {req['id']: req for req in requests}
    for req_id, result_data in final_results.items():
        original_request = request_map.get(req_id)
        if not original_request:
            continue
        ck3_type = original_request['ck3_maa_definition']
        if result_data.get("attila_class") and result_data.get("attila_roles") and result_data.get("attila_max_category"):
            new_mappings[ck3_type] = {
                "attila_class": result_data["attila_class"],
                "attila_roles": result_data["attila_roles"],
                "attila_max_category": result_data["attila_max_category"],
            }

    print(f"LLM MAA Mapping Pass complete. Generated {len(new_mappings)} new mappings.")
    return new_mappings


# NEW: LLM MAA Classification Pass
@timed_function("run_llm_maa_classification_pass")
async def run_llm_maa_classification_pass(llm_helper, maa_types, time_period_context, mod_context, llm_threads, tools=None, tool_executor=None):
    """
    Classifies MAA types as thematic or generic.
    Uses mappings.CK3_MAA_TYPES_GENERIC and mappings.CK3_MAA_TYPES_THEMATIC as overrides.
    """
    if not llm_helper or not maa_types:
        return {}

    print(f"\n--- Running LLM MAA Classification for {len(maa_types)} types ---")

    final_classifications = {}
    remaining_maa_types = []

    # Step 1: Apply Overrides from mappings
    for m in maa_types:
        if m in mappings.CK3_MAA_TYPES_GENERIC:
            final_classifications[m] = "generic"
        elif m in mappings.CK3_MAA_TYPES_THEMATIC:
            final_classifications[m] = "thematic"
        else:
            remaining_maa_types.append(m)

    if not remaining_maa_types:
        print("  -> All MAA types classified via local overrides.")
        return final_classifications

    print(f"  -> {len(final_classifications)} types classified via overrides. {len(remaining_maa_types)} types require LLM/Cache.")

    # Step 2: Process remaining types via Cache/LLM
    requests = []
    for m in remaining_maa_types:
        req_id = f"maa_classification|{m}"
        req_obj = {'id': req_id, 'maa_type': m}
        req_obj['cache_key'] = llm_helper.get_request_hash_id(req_obj)
        requests.append(req_obj)

    cached_results, uncached_requests, cache_modified = llm_helper.filter_requests_against_cache(requests)
    if cache_modified: asyncio.create_task(llm_helper.save_cache())

    network_results = {}
    if uncached_requests and llm_helper.network_calls_enabled:
        # Classify in batches instead of one LLM call per type; each type is still
        # validated individually and cached under its own per-type cache key.
        MAA_CLASSIFICATION_BATCH_SIZE = 20
        chunks = [uncached_requests[i:i + MAA_CLASSIFICATION_BATCH_SIZE] for i in range(0, len(uncached_requests), MAA_CLASSIFICATION_BATCH_SIZE)]
        print(f"  -> Submitting {len(uncached_requests)} MAA types to the LLM in {len(chunks)} batched request(s)...")

        total_tasks = len(chunks)
        completed_tasks = 0
        async def track_chunk(chunk_idx, chunk):
            nonlocal completed_tasks
            batch_req = {'id': f"maa_classification_batch|{chunk_idx}", 'maa_types': [r['maa_type'] for r in chunk]}
            res = await llm_helper.get_multi_maa_classifications(batch_req, time_period_context, mod_context, tools=tools, tool_executor=tool_executor)
            completed_tasks += 1
            print(f"  -> Processed MAA classification batch ({completed_tasks}/{total_tasks}).")
            return chunk, res

        results = await asyncio.gather(*[track_chunk(idx, c) for idx, c in enumerate(chunks)], return_exceptions=True)

        for res in results:
            if isinstance(res, BaseException):
                print(f"  -> ERROR: An MAA classification batch generated an exception: {res}")
                continue
            chunk, (_, class_map) = res
            for req in chunk:
                classification = class_map.get(req['maa_type']) if class_map else None
                if classification:
                    result_data = {"classification": classification, "timestamp": datetime.datetime.utcnow().isoformat()}
                    network_results[req['id']] = result_data
                    with llm_helper.cache_lock:
                        llm_helper.cache[req['cache_key']] = result_data

        if network_results:
            print("  -> Performing final cache save for MAA classification batch.")
            asyncio.create_task(llm_helper.save_cache())

    final_results = {**cached_results, **network_results}
    for req_id, data in final_results.items():
        # req_id is the human-readable one
        maa_type = req_id.split('|', 1)[1]
        final_classifications[maa_type] = data['classification']

    return final_classifications




# NEW: LLM Naval Roster Pass
@timed_function("run_llm_naval_roster_pass")
async def run_llm_naval_roster_pass(llm_helper, naval_roster_requests, time_period_context, mod_context, llm_threads, all_units, naval_unit_details_map, tools=None, tool_executor=None):
    """
    Runs the LLM pass to generate naval rosters for factions.
    Applies the results and uses a procedural fallback if the LLM fails.
    """
    if not llm_helper or not naval_roster_requests:
        return 0

    print(f"\n--- Running LLM Naval Roster Pass for {len(naval_roster_requests)} factions ---")
    changes_made = 0

    # 1. Filter against cache
    cached_results, uncached_requests, cache_modified = llm_helper.filter_requests_against_cache(naval_roster_requests)
    if cache_modified:
        asyncio.create_task(llm_helper.save_cache())
    print(f"  -> Found {len(cached_results)} valid cached naval rosters. {len(uncached_requests)} requests require LLM call.")

    # 2. Process uncached requests
    network_results = {}
    if uncached_requests and llm_helper.network_calls_enabled:
        print(f"  -> Submitting {len(uncached_requests)} naval roster requests to LLM using {llm_threads} threads...")
        network_results_list = []

        total_tasks = len(uncached_requests)
        completed_tasks = 0
        async def track_task(req):
            nonlocal completed_tasks
            res = await llm_helper.get_naval_roster(req, time_period_context, mod_context, tools=tools, tool_executor=tool_executor)
            completed_tasks += 1
            print(f"  -> Processed naval roster request ({completed_tasks}/{total_tasks}).")
            return res

        tasks = [track_task(req) for req in uncached_requests]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, res in enumerate(results):
            req_id = uncached_requests[i]['id']
            if isinstance(res, BaseException):
                print(f"  -> ERROR: A naval roster request for '{req_id}' generated an exception: {res}")
                continue

            req_id_from_future, result_data = res
            if result_data:
                network_results_list.append((req_id_from_future, result_data))
                with llm_helper.cache_lock:
                    llm_helper.cache[req_id_from_future] = result_data
                if (i + 1) % CACHE_SAVE_INTERVAL == 0:
                    print(f"  -> Saving intermediate LLM cache ({i + 1} network naval roster requests processed)...")
                    asyncio.create_task(llm_helper.save_cache())

        network_results = dict(network_results_list)
        if network_results:
            print("  -> Performing final cache save for naval roster batch.")
            asyncio.create_task(llm_helper.save_cache())

    # 3. Apply results
    final_results = {**cached_results, **network_results}

    for req in naval_roster_requests:
        req_id = req['id']
        faction_element = req['faction_element']
        result_data = final_results.get(req_id)

        chosen_roster = result_data.get("chosen_roster") if result_data else None

        if chosen_roster and isinstance(chosen_roster, list):
            # Procedural fallback to ensure minimums
            final_roster = _ensure_minimum_naval_roster(chosen_roster, req.get('categorized_naval_pool', {}), naval_unit_details_map)
            for ship in final_roster:
                # Ensure 'Class' is capitalized for the XML attribute
                ship_attrs = {k if k != 'class' else 'Class': v for k, v in ship.items()}
                ET.SubElement(faction_element, 'Naval', **ship_attrs)
                changes_made += 1
            print(f"    -> SUCCESS: Applied naval roster to faction '{faction_element.get('name')}'.")
        else:
            # Procedural fallback if LLM fails or returns nothing
            if result_data:
                 print(f"    -> WARNING: LLM failed to provide a valid naval roster for '{faction_element.get('name')}'. Applying procedural fallback.")
            else:
                 print(f"    -> INFO: No cached result for '{faction_element.get('name')}'. Applying procedural fallback.")

            categorized_pool = req.get('categorized_naval_pool', {})
            fallback_roster = _ensure_minimum_naval_roster(categorized_pool, naval_unit_details_map)
            for ship_attrs in fallback_roster:
                ET.SubElement(faction_element, 'Naval', **ship_attrs)
                changes_made += 1
            if fallback_roster:
                print(f"    -> SUCCESS: Applied procedural fallback naval roster to faction '{faction_element.get('name')}'.")

    return changes_made

def _ensure_minimum_naval_roster(llm_roster, categorized_pool, naval_unit_details_map):
    """
    Ensures the LLM-provided roster meets the minimum requirement of one light, medium, and heavy ship.
    Adds missing ships using a procedural fallback.
    """
    final_roster = list(llm_roster) # Make a copy
    present_categories = {ship.get('category') for ship in final_roster}
    required_categories = {'light_ship', 'medium_ship', 'heavy_ship'}
    missing_categories = required_categories - present_categories

    if missing_categories:
        print(f"    -> INFO: LLM roster is missing categories: {', '.join(missing_categories)}. Applying procedural supplement.")
        for category in missing_categories:
            if categorized_pool.get(category):
                chosen_key = random.choice(categorized_pool[category])
                details = naval_unit_details_map.get(chosen_key)
                if details:
                    final_roster.append({
                        'type': {'light_ship': 'warship_light', 'medium_ship': 'warship_medium', 'heavy_ship': 'warship_heavy'}[category],
                        'percentage': 100,
                        'category': details['category'],
                        'Class': details['class'],
                        'naval_key': chosen_key
                    })
    return final_roster

    roster = []
    for category in ['light_ship', 'medium_ship', 'heavy_ship']:
        if categorized_pool.get(category):
            chosen_key = random.choice(categorized_pool[category])
            details = naval_unit_details_map.get(chosen_key)
            if details:
                roster.append({
                    'type': {'light_ship': 'warship_light', 'medium_ship': 'warship_medium', 'heavy_ship': 'warship_heavy'}[category],
                    'percentage': 100,
                    'category': details['category'],
                    'Class': details['class'], # Note: XML uses 'Class' with capital C
                    'naval_key': chosen_key
                })
    return roster


# NEW: LLM Subculture Assignment Pass
@timed_function("run_llm_subculture_pass")
async def run_llm_subculture_pass(root, llm_helper, time_period_context, mod_context, llm_threads, llm_batch_size,
                            faction_to_subculture_map, subculture_to_factions_map, screen_name_to_faction_key_map,
                            all_faction_elements=None, tools=None, tool_executor=None):
    """
    Identifies factions missing subcultures, queries the LLM for assignments, and applies them.
    """
    if not llm_helper or not llm_helper.network_calls_enabled:
        print("\n--- Skipping LLM Subculture Assignment Pass ---")
        print("LLM Subculture Assignment requires network calls to be enabled.")
        return 0

    print("\n--- Starting LLM Subculture Assignment Pass ---")

    subcultures_assigned_count = 0
    subculture_requests = []
    faction_elements_to_process = {} # Map faction_name to XML element

    # Get all available subcultures from the existing map
    all_available_subcultures = sorted(list(subculture_to_factions_map.keys()))
    if not all_available_subcultures:
        print("  -> WARNING: No available subcultures found in the Attila DB. LLM cannot assign subcultures.")
        return 0

    # Determine which list of factions to iterate over
    factions_to_iterate = all_faction_elements if all_faction_elements is not None else root.findall('Faction')

    # 1. Identify factions missing subcultures
    for faction_element in factions_to_iterate:
        faction_name = faction_element.get('name')
        if not faction_name or faction_name == "Default":
            continue

        faction_key = shared_utils.resolve_faction_key(faction_name, screen_name_to_faction_key_map)
        if not faction_key:
            # This faction name might be a fuzzy match, or not in the DB at all.
            # For now, we only process factions that have a known key.
            continue

        # A subculture request is needed if the faction does not have a subculture defined in the Attila DB.
        # We intentionally ignore any 'subculture' attribute that may already exist in the XML,
        # as the DB and LLM cache are the sources of truth.
        if faction_key not in faction_to_subculture_map:
            req_id = f"subculture|{faction_name}"
            req_obj = {
                'id': req_id,
                'faction': faction_name,
                'available_subcultures': all_available_subcultures,
                'validation_pool': all_available_subcultures
            }
            req_obj['cache_key'] = llm_helper.get_request_hash_id(req_obj)
            subculture_requests.append(req_obj)
            faction_elements_to_process[req_id] = faction_element

    if not subculture_requests:
        print("  -> No factions found missing subcultures. Skipping LLM assignment.")
        return 0

    print(f"  -> Found {len(subculture_requests)} factions missing subcultures. Attempting LLM assignment.")

    # 2. Filter requests against cache (R18: dedup identical in-flight requests first)
    unique_requests, inflight_dupes = LLMHelper.dedup_in_flight(subculture_requests)
    cached_results, uncached_requests, cache_modified = llm_helper.filter_requests_against_cache(unique_requests)
    if cache_modified:
        asyncio.create_task(llm_helper.save_cache())

    # Fan cached/duplicate results out to every request id that shared the same content
    def _fan_out(source_by_id, req_list):
        out = {}
        for req in req_list:
            if req['id'] in source_by_id:
                out[req['id']] = source_by_id[req['id']]
            else:
                # duplicate request ids map to their canonical (kept) request's result
                kept_id = inflight_dupes.get(req['id'])
                if kept_id is None:
                    kept_id = next((k for k, dups in inflight_dupes.items() if any(d['id'] == req['id'] for d in dups)), req['id'])
                if kept_id in source_by_id:
                    out[req['id']] = source_by_id[kept_id]
        return out

    print(f"  -> Found {len(cached_results)} valid cached results. {len(uncached_requests)} requests require LLM call.")

    # R13: Group uncached per-faction requests into batched multi-subculture calls.
    # One LLM call assigns subcultures for SUBCULTURE_GROUP_SIZE factions at once,
    # turning hundreds of individual calls into a few dozen. Each group gets a
    # content-hashed cache key so re-runs are cache hits.
    network_llm_results = {}
    uncached_requests = LLMHelper.dedup_in_flight(uncached_requests)[0]
    if uncached_requests:
        SUBCULTURE_GROUP_SIZE = 15
        group_requests = []
        for i in range(0, len(uncached_requests), SUBCULTURE_GROUP_SIZE):
            chunk = uncached_requests[i:i + SUBCULTURE_GROUP_SIZE]
            group_req = {
                'id': f"subculture_group|{i // SUBCULTURE_GROUP_SIZE}",
                'factions': [{'id': r['id'], 'faction': r['faction']} for r in chunk],
                'available_subcultures': all_available_subcultures,
            }
            group_req['cache_key'] = llm_helper.get_request_hash_id(group_req)
            group_requests.append(group_req)

        # Filter groups against cache so unchanged groups are free on re-runs
        cached_group_results, uncached_groups, groups_cache_modified = llm_helper.filter_requests_against_cache(group_requests)
        if groups_cache_modified:
            asyncio.create_task(llm_helper.save_cache())
        print(f"  -> Found {len(cached_group_results)} cached subculture groups. {len(uncached_groups)} of {len(group_requests)} groups require LLM call.")

        # Unpack cached group results into the per-faction format
        for group_data in cached_group_results.values():
            for faction_name, subculture in (group_data.get("assignments") or {}).items():
                if subculture:
                    network_llm_results[f"subculture|{faction_name}"] = {"chosen_subculture": subculture}

        if uncached_groups:
            print(f"  -> Submitting {len(uncached_groups)} grouped subculture requests to LLM "
                  f"({len(uncached_requests)} factions total) using {llm_threads} threads...")

            total_groups = len(uncached_groups)
            completed_groups = 0
            async def track_group(greq):
                nonlocal completed_groups
                res = await llm_helper.get_multi_subculture_assignments(greq, time_period_context, mod_context, tools=tools, tool_executor=tool_executor)
                completed_groups += 1
                print(f"  -> Successfully processed subculture group ({completed_groups}/{total_groups}).")
                return res

            group_results = await asyncio.gather(
                *(track_group(greq) for greq in uncached_groups),
                return_exceptions=True
            )
            for i, res in enumerate(group_results):
                if isinstance(res, BaseException):
                    print(f"  -> ERROR: Subculture group '{uncached_groups[i]['id']}' generated an exception: {res}")
                    continue
                _, result_data = res
                for faction_name, subculture in (result_data.get("assignments") or {}).items():
                    if subculture:
                        network_llm_results[f"subculture|{faction_name}"] = {"chosen_subculture": subculture}
            asyncio.create_task(llm_helper.save_cache())
    # 3. Apply results
    final_results = {**cached_results, **network_llm_results}

    for req_id, result_data in final_results.items():
        chosen_subculture = result_data.get("chosen_subculture")
        faction_element = faction_elements_to_process.get(req_id)

        if faction_element and chosen_subculture:
            faction_element.set('subculture', chosen_subculture)
            subcultures_assigned_count += 1
            print(f"    -> Assigned subculture '{chosen_subculture}' to faction '{faction_element.get('name')}' via LLM.")
        elif faction_element:
            print(f"    -> WARNING: LLM failed to assign a valid subculture for faction '{faction_element.get('name')}' (Request ID: {req_id}).")

    print(f"\nLLM Subculture Assignment Pass complete. Assigned {subcultures_assigned_count} subcultures.")
    return subcultures_assigned_count


@timed_function("run_llm_culture_heritage_faction_match")
async def run_llm_culture_heritage_faction_match(llm_helper, item_name, item_type, faction_pool, time_period_context, mod_context, cache_prefix=None, tools=None, tool_executor=None):
    """
    Uses the LLM to find the best faction key match for a culture or heritage.
    """
    if not llm_helper or not item_name:
        return None

    prefix = f"{cache_prefix}|" if cache_prefix else ""
    req_id = f"{prefix}{item_type.title()}|{item_name}"
    req_obj = {
        'id': req_id,
        'item_name': item_name,
        'item_type': item_type,
        'faction_pool': faction_pool,
        'validation_pool': faction_pool
    }
    req_obj['cache_key'] = llm_helper.get_request_hash_id(req_obj)
    request = req_obj

    # Check cache
    cached_results, uncached_requests, cache_modified = llm_helper.filter_requests_against_cache([request])
    if cache_modified:
        asyncio.create_task(llm_helper.save_cache())

    if cached_results:
        return cached_results[req_id].get("chosen_faction")

    if not llm_helper.network_calls_enabled:
        return None

    print(f"  -> Calling LLM to match {item_type} '{item_name}' to a faction key...")
    _, result_data = await llm_helper.get_culture_heritage_faction_match(request, time_period_context, mod_context, tools=tools, tool_executor=tool_executor)

    if result_data:
        with llm_helper.cache_lock:
            llm_helper.cache[req_id] = result_data
        asyncio.create_task(llm_helper.save_cache())
        return result_data.get("chosen_faction")

    return None


def build_tool_schemas(mcp_manager, llm_config: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """
    Builds a list of tool schemas for the LLM from the configured MCP servers.
    All configured servers are allowed unless the tool-calling LLM config
    narrows the set via include_mcps/exclude_mcps.
    """
    if not mcp_manager or not llm_config:
        return None

    # Find a review config that has tool calling enabled to determine which MCPs are allowed.
    review_configs = llm_config.get('review_llm_configs', [])
    tool_config = next((c for c in review_configs if c.get('tool_calling')), None)

    if not tool_config:
        return None

    include_mcps = tool_config.get('include_mcps')
    exclude_mcps = tool_config.get('exclude_mcps')

    return mcp_manager.build_tool_schemas(include_mcps, exclude_mcps)


@timed_function("run_llm_unit_permission_inference_pass")
async def run_llm_unit_permission_inference_pass(llm_helper, orphan_units, faction_pool, time_period_context, mod_context, llm_threads, tools=None, tool_executor=None):
    """
    Infers permitted factions for orphan units (no table permissions) via the LLM.

    Batches ~30 orphans per request with content-hash cache keys, dedups identical
    in-flight requests, filters against cache, validates returned faction names
    against the pool (dropping unknowns), and merges results. Returns
    {unit_key: [screen names]}. Fail-closed: units the LLM is unsure about are omitted.
    """
    if not llm_helper or not llm_helper.network_calls_enabled or not orphan_units:
        return {}

    print(f"\n--- Running LLM Unit Permission Inference for {len(orphan_units)} orphan units ---")

    BATCH_SIZE = 30
    requests = []
    for i in range(0, len(orphan_units), BATCH_SIZE):
        chunk = orphan_units[i:i + BATCH_SIZE]
        req_obj = {
            'id': f"unit_permission_inference|{i // BATCH_SIZE}",
            'orphan_units': chunk,
            'faction_pool': sorted(faction_pool),
        }
        req_obj['cache_key'] = llm_helper.get_request_hash_id(req_obj)
        requests.append(req_obj)

    # R18: dedup identical in-flight requests (same content hash) before querying.
    requests = LLMHelper.dedup_in_flight(requests)[0]
    cached_results, uncached_requests, cache_modified = llm_helper.filter_requests_against_cache(requests)
    if cache_modified:
        llm_helper.schedule_cache_save()

    print(f"  -> Found {len(cached_results)} cached permission batches. {len(uncached_requests)} require LLM call.")

    network_results = {}
    if uncached_requests:
        total_tasks = len(uncached_requests)
        completed_tasks = 0

        async def track_task(req):
            nonlocal completed_tasks
            res = await llm_helper.get_unit_permission_inference(
                req, time_period_context, mod_context, tools=tools, tool_executor=tool_executor
            )
            completed_tasks += 1
            print(f"  -> Processed permission inference batch ({completed_tasks}/{total_tasks}).")
            return res

        results = await asyncio.gather(*[track_task(req) for req in uncached_requests], return_exceptions=True)
        for i, res in enumerate(results):
            req_id = uncached_requests[i]['id']
            if isinstance(res, BaseException):
                print(f"  -> ERROR: A permission inference request for '{req_id}' generated an exception: {res}")
                continue
            _, assignments = res
            if assignments:
                network_results.update(assignments)

    # Merge cached (stored as {'assignments': {...}}) and network results.
    merged = {}
    for entry in cached_results.values():
        if isinstance(entry, dict):
            merged.update(entry.get('assignments') or {})
    merged.update(network_results)

    print(f"LLM Unit Permission Inference complete. Inferred permissions for {len(merged)} units.")
    return merged


@timed_function("run_llm_unit_assignment_pass")
async def run_llm_unit_assignment_pass(llm_helper, all_llm_failures_to_process, time_period_context, mod_context, llm_threads, llm_batch_size,
                             faction_pool_cache, all_units, excluded_units_set, unit_to_tier_map, unit_to_class_map,
                             unit_to_description_map, unit_stats_map, screen_name_to_faction_key_map, faction_key_to_units_map,
                             faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
                             culture_to_factions_map, faction_to_heritage_map, heritage_to_factions_map, faction_to_heritages_map, ck3_maa_definitions, unit_to_screen_name_map=None, astradb_client=None, faction_to_json_map=None, full_json_map=None, faction_to_prefix_map=None, llm_cache_tag: Optional[str] = None, tools=None, tool_executor=None):
    """
    Runs the LLM pass using a faction-centric, role-based batching strategy.
    Groups failures by faction, then creates logical sub-batches (elites, conscripts, MAA groups)
    to dramatically reduce the number of LLM calls while keeping prompts within context limits.
    This pass does NOT handle LevyComposition failures.
    """
    if not llm_helper or not all_llm_failures_to_process:
        return 0, all_llm_failures_to_process

    log_msg = "cache and/or LLM" if llm_helper.network_calls_enabled else "LLM cache"
    print(f"\n--- Running Faction-Centric LLM Unit Assignment for {len(all_llm_failures_to_process)} units using {log_msg} ---")

    llm_replacements_made = 0
    remaining_failures = []

    # --- Step 1: Group failures by faction ---
    failures_by_faction = defaultdict(list)
    for failure in all_llm_failures_to_process:
        faction_name = failure['faction_element'].get('name')
        if faction_name:
            failures_by_faction[faction_name].append(failure)
        else:
            remaining_failures.append(failure)

    print(f"  -> Grouped failures into {len(failures_by_faction)} factions.")

    # --- Step 2: Create logical sub-batches per faction ---
    all_batch_requests = []
    # Maps batch_id -> list of (failure_data, slot_id) for applying results
    batch_slot_map = {}

    for faction_name, failures in failures_by_faction.items():
        # Separate failures by role
        elites = [f for f in failures if f['tag_name'] in ['General', 'Knights']]
        conscripts = [f for f in failures if f['tag_name'] in ['Levies', 'Garrison']]
        men_at_arms = [f for f in failures if f['tag_name'] == 'MenAtArm']

        # --- Elite Batch (Generals + Knights) ---
        if elites:
            batch_id = f"batch|{faction_name}|elites|{uuid.uuid4()}"
            batch_slots = []
            for f in elites:
                slot_id = f"{f['tag_name']}|{f.get('rank', '')}|{f.get('level', '')}"
                batch_slots.append((f, slot_id))
            batch_slot_map[batch_id] = batch_slots
            all_batch_requests.append({
                'id': batch_id,
                'faction_name': faction_name,
                'batch_type': 'elites',
                'failures': elites,
                'slots': batch_slots
            })

        # --- Conscript Batch (Levies + Garrisons) ---
        if conscripts:
            batch_id = f"batch|{faction_name}|conscripts|{uuid.uuid4()}"
            batch_slots = []
            for f in conscripts:
                slot_id = f"{f['tag_name']}|{f.get('levy_slot', '')}|{f.get('garrison_slot', '')}|{f.get('level', '')}"
                batch_slots.append((f, slot_id))
            batch_slot_map[batch_id] = batch_slots
            all_batch_requests.append({
                'id': batch_id,
                'faction_name': faction_name,
                'batch_type': 'conscripts',
                'failures': conscripts,
                'slots': batch_slots
            })

        # --- Dynamic Men-at-Arms Batches ---
        # Group MAA types into batches, each with its own candidate pool
        # We estimate prompt size and split when approaching context limit
        MAX_MAA_PER_BATCH = 6  # Conservative: each MAA type gets its own pool section
        for i in range(0, len(men_at_arms), MAX_MAA_PER_BATCH):
            maa_chunk = men_at_arms[i:i + MAX_MAA_PER_BATCH]
            batch_id = f"batch|{faction_name}|maa_{i//MAX_MAA_PER_BATCH}|{uuid.uuid4()}"
            batch_slots = []
            for f in maa_chunk:
                maa_type = f.get('maa_definition_name', 'unknown')
                slot_id = f"MenAtArm|{maa_type}"
                batch_slots.append((f, slot_id))
            batch_slot_map[batch_id] = batch_slots
            all_batch_requests.append({
                'id': batch_id,
                'faction_name': faction_name,
                'batch_type': 'men_at_arms',
                'failures': maa_chunk,
                'slots': batch_slots
            })

    if not all_batch_requests:
        return 0, remaining_failures

    print(f"  -> Created {len(all_batch_requests)} logical batches for LLM processing.")

    # --- Step 3: Build full request objects for each batch ---
    full_requests = []
    for batch_req in all_batch_requests:
        req_obj = await _build_batch_request_object(
            batch_req, faction_pool_cache, screen_name_to_faction_key_map,
            faction_key_to_units_map, faction_to_subculture_map, subculture_to_factions_map,
            faction_key_to_screen_name_map, culture_to_factions_map, excluded_units_set,
            faction_to_heritage_map, heritage_to_factions_map, faction_to_heritages_map,
            unit_to_class_map, unit_to_description_map, unit_to_tier_map, unit_to_screen_name_map,
            ck3_maa_definitions, faction_to_prefix_map, all_units
        )
        if req_obj:
            full_requests.append(req_obj)

    if not full_requests:
        print("  -> No valid batch requests could be built. Skipping LLM pass.")
        return 0, all_llm_failures_to_process

    print(f"  -> Built {len(full_requests)} full request objects for LLM.")

    # --- Step 4: Filter against cache ---
    cached_results, uncached_requests, cache_modified = llm_helper.filter_requests_against_cache(full_requests)
    if cache_modified:
        asyncio.create_task(llm_helper.save_cache())

    print(f"  -> Found {len(cached_results)} valid cached results. {len(uncached_requests)} batches require LLM call.")

    # --- Step 5: Process uncached requests via LLM ---
    network_results = {}
    if uncached_requests and llm_helper.network_calls_enabled:
        print(f"  -> Submitting {len(uncached_requests)} batch requests to LLM using {llm_threads} threads...")
        network_results_list = []

        total_tasks = len(uncached_requests)
        completed_tasks = 0
        async def track_task(req):
            nonlocal completed_tasks
            res = await llm_helper.get_batch_unit_assignment(req, time_period_context, mod_context, tools=tools, tool_executor=tool_executor)
            completed_tasks += 1
            print(f"  -> Processed batch unit assignment ({completed_tasks}/{total_tasks}).")
            return res

        tasks = [track_task(req) for req in uncached_requests]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, res in enumerate(results):
            req_id = uncached_requests[i]['id']
            if isinstance(res, BaseException):
                print(f"  -> ERROR: Batch request '{req_id}' generated an exception: {res}")
                continue

            req_id_from_future, result_data = res
            if result_data:
                network_results_list.append((req_id_from_future, result_data))
                with llm_helper.cache_lock:
                    llm_helper.cache[req_id_from_future] = result_data
                if (i + 1) % CACHE_SAVE_INTERVAL == 0:
                    asyncio.create_task(llm_helper.save_cache())

        network_results = dict(network_results_list)
        if network_results:
            asyncio.create_task(llm_helper.save_cache())

    # --- Step 6: Apply results ---
    all_results = {**cached_results, **network_results}
    processed_slots = set()

    for req_id, result_data in all_results.items():
        assignments = result_data.get('assignments', {})
        if not assignments:
            continue

        batch_slots = batch_slot_map.get(req_id, [])
        for failure_data, slot_id in batch_slots:
            chosen_unit = assignments.get(slot_id)
            if chosen_unit and chosen_unit != "null" and chosen_unit in all_units:
                element = failure_data.get('element')
                if element is not None:
                    element.set('key', chosen_unit)
                    llm_replacements_made += 1
                    processed_slots.add((failure_data['faction_element'].get('name'), slot_id))
                    print(f"    -> LLM assigned '{chosen_unit}' for {slot_id} in '{failure_data['faction_element'].get('name')}'")

    # --- Step 7: Collect remaining failures ---
    for batch_req in all_batch_requests:
        batch_slots = batch_slot_map.get(batch_req['id'], [])
        for failure_data, slot_id in batch_slots:
            key = (failure_data['faction_element'].get('name'), slot_id)
            if key not in processed_slots:
                remaining_failures.append(failure_data)

    print(f"  -> LLM pass complete: {llm_replacements_made} replacements made, {len(remaining_failures)} remaining failures.")
    return llm_replacements_made, remaining_failures


# --- Title Influence Research Pass (plan: top-10% title coverage, §9.5) ---
@timed_function("run_llm_title_influence_pass")
async def run_llm_title_influence_pass(llm_helper, shortlist_items, time_period_context, mod_context,
                                      llm_batch_size=20, tools=None, tool_executor=None,
                                      band=10, cutoff_score=None):
    """Researches influence scores for a shortlist of CK3 landed titles.

    Follows the existing pass pattern: cache filter -> chunk by
    ``llm_batch_size`` -> ``asyncio.gather`` -> per-item validation -> cache
    write -> merge cached + network results. Returns
    ``{title_key: {'score': int, 'tag': str, 'rationale': str}}``.

    O5 (two-stage research): pass 1 runs WITHOUT MCP tools (fast, parametric
    knowledge + PDX context rendered in the prompt). Only titles whose
    no-tool score falls within ``band`` points of ``cutoff_score`` (the
    selection cutoff) are re-researched in pass 2 WITH tools, so tool-enabled
    calls drop from 100% to ~10-20% of the shortlist. Pass 2 is skipped
    entirely when ``tools`` is empty or ``cutoff_score`` is None.

    Falls back to an empty dict (heuristic-only scores) when the LLM is
    unavailable, network calls are disabled, or a batch raises — the caller
    then keeps its heuristic scores, so the feature degrades gracefully.
    """
    if not llm_helper or not shortlist_items:
        return {}

    print(f"\n--- Running LLM Title Influence Research for {len(shortlist_items)} title(s) ---")

    async def _research(items, use_tools, stage_label):
        """One research stage: cache filter -> chunked gather -> merge.

        Returns ``{title_key: verdict}`` for the given items. Cache keys are
        stage-scoped (``influence_mode`` differs) so a no-tools verdict never
        shadows a tool-enabled one.
        """
        if not items:
            return {}
        mode = 'llm_tools' if use_tools else 'llm_notools'
        requests = []
        for item in items:
            req_id = f"title_influence|{item.get('title_key')}"
            req_obj = {
                'id': req_id,
                'title_influence_items': [item],
                'influence_mode': mode,
            }
            req_obj['cache_key'] = llm_helper.get_request_hash_id(req_obj)
            requests.append(req_obj)

        cached_results, uncached_requests, cache_modified = \
            llm_helper.filter_requests_against_cache(requests)
        if cache_modified:
            asyncio.create_task(llm_helper.save_cache())
        print(f"  -> [{stage_label}] {len(cached_results)} cached result(s); "
              f"{len(uncached_requests)} require an LLM call.")

        network_results = {}
        if uncached_requests and llm_helper.network_calls_enabled:
            batch_size = max(1, int(llm_batch_size or 20))
            chunks = [uncached_requests[i:i + batch_size]
                      for i in range(0, len(uncached_requests), batch_size)]
            print(f"  -> [{stage_label}] Submitting {len(uncached_requests)} title(s) "
                  f"in {len(chunks)} batch(es) of up to {batch_size} "
                  f"(tools={'on' if use_tools else 'off'})...")

            total_tasks = len(chunks)
            completed_tasks = 0

            async def track_chunk(chunk_idx, chunk):
                nonlocal completed_tasks
                batch_req = {
                    'id': f"title_influence_batch|{stage_label}|{chunk_idx}",
                    'title_influence_items': [r['title_influence_items'][0] for r in chunk],
                    'influence_mode': mode,
                }
                batch_req['cache_key'] = llm_helper.get_request_hash_id(batch_req)
                res = await llm_helper.get_title_influence_scores(
                    batch_req, time_period_context, mod_context,
                    tools=(tools if use_tools else None),
                    tool_executor=(tool_executor if use_tools else None))
                completed_tasks += 1
                print(f"  -> [{stage_label}] Processed title influence batch "
                      f"({completed_tasks}/{total_tasks}).")
                return chunk, res

            try:
                results = await asyncio.gather(
                    *[track_chunk(idx, c) for idx, c in enumerate(chunks)],
                    return_exceptions=True)
            except Exception as exc:
                print(f"  -> WARNING: [{stage_label}] title influence research "
                      f"raised: {exc}. Falling back to heuristic scores.")
                results = []

            for res in results:
                if isinstance(res, BaseException):
                    print(f"  -> ERROR: [{stage_label}] a title influence batch "
                          f"generated an exception: {res}")
                    continue
                chunk, (_, scores) = res
                for req in chunk:
                    title_key = req['title_influence_items'][0].get('title_key')
                    verdict = (scores or {}).get(title_key)
                    if verdict:
                        result_data = {
                            'scores': {title_key: verdict},
                            'timestamp': datetime.datetime.utcnow().isoformat(),
                        }
                        network_results[req['id']] = result_data
                        with llm_helper.cache_lock:
                            llm_helper.cache[req['cache_key']] = result_data

            if network_results:
                print(f"  -> [{stage_label}] Performing final cache save.")
                asyncio.create_task(llm_helper.save_cache())

        merged_stage = {}
        for req_id, data in {**cached_results, **network_results}.items():
            title_key = req_id.split('|', 1)[1] if '|' in req_id else None
            if not title_key:
                continue
            verdict = (data.get('scores') or {}).get(title_key)
            if verdict:
                merged_stage[title_key] = verdict
        return merged_stage

    # O5 pass 1: no-tools research for the whole shortlist (fast).
    merged = await _research(shortlist_items, use_tools=False, stage_label='pass1-notools')

    # O5 pass 2: tool-enabled research ONLY for titles whose no-tool score
    # falls within the decision band of the selection cutoff (ambiguous
    # titles). Decisive titles keep their pass-1 verdict.
    if tools and tool_executor and cutoff_score is not None and band > 0:
        ambiguous = []
        for item in shortlist_items:
            key = item.get('title_key')
            verdict = merged.get(key)
            if not verdict:
                continue  # pass-1 failed for this title; heuristic score stands
            try:
                score = int(verdict.get('score'))
            except (TypeError, ValueError):
                continue
            if abs(score - int(cutoff_score)) <= band:
                ambiguous.append(item)
        if ambiguous:
            print(f"  -> [pass2-tools] {len(ambiguous)} ambiguous title(s) within "
                  f"+/-{band} of the cutoff {cutoff_score}; re-researching with tools.")
            tool_scores = await _research(ambiguous, use_tools=True,
                                          stage_label='pass2-tools')
            merged.update(tool_scores)
    elif tools and tool_executor:
        # No cutoff known (e.g. coverage 100): single tool-enabled pass, the
        # pre-O5 behavior.
        merged = await _research(shortlist_items, use_tools=True,
                                 stage_label='tools')

    print(f"  -> Title influence research complete: {len(merged)} title(s) scored.")
    return merged
