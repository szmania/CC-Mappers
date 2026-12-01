# Caching Architecture Documentation

This document describes the caching architecture updates implemented as part of CC-PERF-101 (Faction Fixer Speed Optimization).

## 1. FactionPoolProvider TTL/LRU Contract

### Changes Made

**File:** `mapper_tools/faction_xml_utils.py`

- **TTL Disabled**: The `FactionPoolProvider` now uses `ttl_seconds=0` (disabled) instead of the previous 300-second TTL. This prevents mid-run cache expiry that forced identical recomputation of working pools on long passes.

- **LRU Cap Raised**: The `max_cache_size` was increased from 1000 to 5000 entries. Cache keys are one entry per exclusion-variant per faction (format: `faction | excl_<hash> | classes:... | faction_only | incl_<hash>`), so the previous 1000-entry cap thrashed on large mods.

- **Explicit Invalidation is the True Mechanism**: The TTL was redundant because explicit invalidation paths already exist:
  - `invalidate_faction()` method
  - Semantic-match `del` block in `faction_fixer.py`
  - `conditionally_remove_procedural_keys()`

- **Memory Bounding**: The `_evict_if_needed()` method still bounds memory at the new 5000-entry cap. If `--mem-profile` shows RSS regression, the cap can be reduced to 2000.

### Contract

```python
# FactionPoolProvider(ttl_seconds=0, max_cache_size=5000)
# - ttl_seconds=0 means "never expire by time"
# - max_cache_size=5000 bounds memory via LRU eviction
# - Explicit invalidation (invalidate_faction, semantic-match del, conditionally_remove_procedural_keys) is the ONLY invalidation mechanism
```

## 2. Memo Identity Guards

### Exclusion/Inclusion Hash Memoization

**File:** `mapper_tools/faction_xml_utils.py` (module-level `_set_hash_memo`)

- **Purpose**: Memoize the SHA256 hash of exclusion/inclusion sets to avoid recomputing `json.dumps(sorted(set))` + sha256 on every pool call.

- **Implementation**: `OrderedDict` keyed by `id(set_obj)` → `(ref, hexdigest)`. On call, reuse when `entry[0] is set_obj` (identity validation prevents gc/id-reuse false hits).

- **Cap**: 256 entries with oldest-entry eviction.

- **Contract**: Sets passed to `get_cached_faction_working_pool` must not be mutated in place after first hash. All call sites build fresh sets (`set(...)` copies) or pass the frozen global set.

### Fuzzy-Match Pool Key Memoization

**File:** `mapper_tools/shared_utils.py` (module-level `_fuzzy_pool_key_memo`)

- **Purpose**: Memoize `frozenset(candidates)` for fuzzy-match cache keys. Building `frozenset(candidates)` was O(n) even on cache hits, and pools are 1000+ units called per element.

- **Implementation**: `OrderedDict` keyed by `id(candidates)` → `(ref, frozenset)`. Validates `ref is candidates` before reuse. Cap: 512 entries with oldest-entry eviction.

- **Contract**: Candidate containers passed to `find_best_fuzzy_match` must not be mutated in place after their first call (audited: callers pass stable pools).

### Sorted Pool Memoization

**File:** `mapper_tools/shared_utils.py` (module-level `_sorted_pool_memo`)

- **Purpose**: Memoize `sorted(list(unit_pool))` per container identity. This re-sorted the pool (O(n log n)) on every call to `find_best_unit_match`.

- **Implementation**: `OrderedDict` keyed by `id(pool)` → `(ref, sorted_list)`. Validates `ref is pool` before reuse. Cap: 256 entries with oldest-entry eviction.

### Fuzzy-Match Result Cache Eviction

**File:** `mapper_tools/shared_utils.py`

- **Change**: Replaced wholesale `_fuzzy_match_result_cache.clear()` at `_FUZZY_MATCH_RESULT_CACHE_MAX` (20,000 entries) with oldest-25% eviction (insertion-order iteration). This preserves warm entries instead of discarding the entire cache.

## 3. Pre-Warm Pattern

### Implementation

**File:** `mapper_tools/processing_passes.py`

- **Helper**: `async def _prewarm_faction_pools(faction_names, pool_fetch, semaphore_size=10)`
  - Gathers `pool_fetch(name)` under `asyncio.Semaphore(10)`
  - Per-faction exceptions are caught, logged as `WARNING`, and skipped (never abort the pass)

- **Shared Exclusion Construction**: Factored per-faction exclusion construction into pure helpers used by BOTH the pre-warm fetch and the in-loop fetch, so cache keys match exactly:
  - `_faction_base_exclusions()` for high-confidence pass
  - `_garrison_base_exclusions()` for garrison pass

### Passes Updated

1. **`run_high_confidence_unit_pass`**: Pre-warms `get_cached_faction_working_pool` with `log_prefix="(Prewarm)"` before the sequential mutation loop.

2. **`ensure_levy_structure_and_percentages`**: Pre-warms `get_all_tiered_pools` with the exact arguments the loop passes.

3. **`ensure_garrison_structure`**: Factors `combined_excluded_units` construction into a shared helper and pre-warms `get_cached_faction_working_pool` with it.

### Important Constraints

- **Do NOT parallelize the mutation loops themselves** — XML element mutation is order-dependent. Pre-warm only populates caches.

- **A failing pre-warm faction is logged and skipped** — the sequential loop recomputes it, so a failing pre-warm never aborts the pass and never changes the outcome.

## 4. Clean-Name Hoisting & Sorted-Pool Memo (shared_utils.py)

### `find_best_fuzzy_match_separate`

- Computes `cleaned_candidate` once at the top of the per-candidate loop
- Reuses for the screen check, key check, and both ratio computations (previously up to 3 computations per candidate)

### `find_best_unit_match`

- Memoizes `sorted(list(unit_pool))` per container identity (same id+ref guard pattern as fuzzy-match pool key memo; cap 256)

## 5. Unit Selector Micro-Optimizations

### `find_units_by_keywords`

- Compiles `processed_keywords` patterns once per call (`[re.compile(r'\b' + re.escape(k) + r'\b') for k in processed_keywords]`)
- Then loops units × compiled patterns instead of recompiling per unit×keyword

### `_find_replacement_for_maa`

- Binds a local `rlk` resolver (identity when `unit_to_land_unit_map` is empty) to avoid per-unit function-call overhead

## Verification

All optimizations are **behavior-preserving**:
- Every cache is keyed by content or validated by object identity
- Sets passed to pool-key hashing are never mutated in place (audited)
- Sequential XML-mutation loops are untouched
- Byte-identical XML output verified against baseline

## Files Modified

1. `mapper_tools/faction_xml_utils.py` - FactionPoolProvider TTL/LRU, exclusion/inclusion hash memo
2. `mapper_tools/shared_utils.py` - Fuzzy-match pool key memo, sorted pool memo, clean-name hoisting, result cache eviction, keyword regex compilation
3. `mapper_tools/processing_passes.py` - Pre-warm helper, shared exclusion construction, pass integration
4. `mapper_tools/unit_selector.py` - Keyword regex compilation, local resolver binding
5. `mapper_tools/faction_fixer.py` - FactionPoolProvider construction with new TTL/LRU values

## Performance Impact

- **Pool-cache hit rates**: Increased (TTL removal + LRU cap raise)
- **Per-call hashing overhead**: Eliminated (memoized exclusion/inclusion hashes)
- **Fuzzy-match caching**: O(1) on hits via identity-keyed pool-key memoization
- **Concurrent pool pre-warming**: Converts serial pool builds (incl. any LLM pool-generation I/O for empty-pool factions) into parallel work
- **Target**: 30%+ reduction in total run time on large datasets (procedural `--no-llm-mode` profile)
