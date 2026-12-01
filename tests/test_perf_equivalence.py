"""CC-PERF-101 equivalence tests (plan §10.1, T1.1-T1.5).

Proves the performance optimizations are behavior-preserving:
  T1.1  _stable_set_hash memo == direct sha256(json.dumps(sorted(s)))
  T1.2  find_best_fuzzy_match (memoized) == frozen uncached reference
  T1.3  find_best_fuzzy_match_separate / find_best_unit_match == frozen references
  T1.4  FactionPoolProvider(ttl_seconds=0) never expires
  T1.5  _prewarm_faction_pools: cache-writes only, fault-tolerant per faction

The frozen reference implementations below replicate the ORIGINAL (pre-CC-PERF-101)
algorithm semantics EXACTLY, including the known Tier-2 dead-code behavior in
_find_best_fuzzy_match_uncached (plan §4/§14: fixing it would change outputs and
is explicitly out of scope).
"""

import asyncio
import hashlib
import json
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapper_tools import faction_xml_utils, processing_passes, shared_utils  # noqa: E402


# ---------------------------------------------------------------------------
# Frozen reference implementations (original pre-optimization semantics)
# ---------------------------------------------------------------------------

def _reference_fuzzy_match(target_name, candidates, threshold=0.8):
    """Frozen copy of the original _find_best_fuzzy_match_uncached logic.

    Tier 2 is intentionally dead code (computes ratio, never assigns
    best_match/highest_ratio) — preserved verbatim per plan §14.
    """
    if not target_name or not candidates:
        return None, 0
    cleaned_target = shared_utils._clean_name_for_fuzzy_match(target_name)

    # Tier 1: exact case-insensitive match
    for candidate in candidates:
        if shared_utils._clean_name_for_fuzzy_match(candidate) == cleaned_target:
            return candidate, 1.0

    # Tier 2: substring match (DEAD CODE — preserved intentionally)
    substring_matches = [
        c for c in candidates
        if cleaned_target in shared_utils._clean_name_for_fuzzy_match(c)
        or shared_utils._clean_name_for_fuzzy_match(c) in cleaned_target
    ]
    if substring_matches:
        best_match = None
        highest_ratio = 0
        for candidate in substring_matches:
            cleaned_candidate = shared_utils._clean_name_for_fuzzy_match(candidate)
            ratio = shared_utils._ratio(cleaned_target, cleaned_candidate)
            # NOTE: original never updates best_match/highest_ratio here.
        if best_match:  # pragma: no cover - never true by construction
            return best_match, highest_ratio

    # Tier 3: fuzzy match fallback on all candidates
    best_match = None
    highest_ratio = 0
    for candidate in candidates:
        cleaned_candidate = shared_utils._clean_name_for_fuzzy_match(candidate)
        ratio = shared_utils._ratio(cleaned_target, cleaned_candidate)
        if ratio > highest_ratio:
            highest_ratio = ratio
            best_match = candidate

    if best_match and highest_ratio >= threshold:
        return best_match, highest_ratio
    return None, 0


def _reference_fuzzy_match_separate(screen_name, key, candidates, threshold=0.8):
    """Frozen copy of the original find_best_fuzzy_match_separate logic
    (pre clean-name hoisting; _clean_name_for_fuzzy_match is pure+cached so
    hoisting is semantically identical)."""
    if not screen_name and not key:
        return None, 0
    if not candidates:
        return None, 0

    cleaned_screen = shared_utils._clean_name_for_fuzzy_match(screen_name) if screen_name else ""
    cleaned_key = shared_utils._clean_name_for_fuzzy_match(key) if key else ""

    best_match = None
    highest_ratio = 0

    for candidate in candidates:
        # Original computed the cleaned candidate up to 3x; value identical.
        cleaned_candidate = shared_utils._clean_name_for_fuzzy_match(candidate)

        screen_match = False
        if cleaned_screen:
            if cleaned_screen == cleaned_candidate:
                screen_match = True
            else:
                ratio = shared_utils._ratio(cleaned_screen, cleaned_candidate)
                if ratio >= threshold:
                    screen_match = True

        key_match = False
        if cleaned_key:
            if cleaned_key == cleaned_candidate:
                key_match = True
            else:
                ratio = shared_utils._ratio(cleaned_key, cleaned_candidate)
                if ratio >= threshold:
                    key_match = True

        if screen_match or key_match:
            screen_ratio = 0
            key_ratio = 0
            if cleaned_screen:
                screen_ratio = shared_utils._ratio(cleaned_screen, cleaned_candidate)
            if cleaned_key:
                key_ratio = shared_utils._ratio(cleaned_key, cleaned_candidate)
            current_ratio = max(screen_ratio, key_ratio)
            if current_ratio > highest_ratio:
                highest_ratio = current_ratio
                best_match = candidate

    if best_match and highest_ratio >= threshold:
        return best_match, highest_ratio
    return None, highest_ratio


def _reference_unit_match(unit_name_to_find, unit_pool, threshold=0.8, unit_to_screen_name_map=None):
    """Frozen copy of the original find_best_unit_match logic (pre sorted-pool
    memo; sorted(list(pool)) is deterministic so the memo is value-identical)."""
    if not unit_name_to_find or not unit_pool:
        return None

    cleaned_name_to_find = shared_utils._clean_name_for_fuzzy_match(unit_name_to_find)
    tokens_to_find = set(cleaned_name_to_find.split())

    expanded_tokens_to_find = set(tokens_to_find)
    for token in list(tokens_to_find):
        if token in shared_utils.SYNONYM_MAP:
            expanded_tokens_to_find.update(shared_utils.SYNONYM_MAP[token])

    sorted_pool = sorted(list(unit_pool))  # production uses memoized _sorted_pool

    # Stage 1: Exact Match
    for unit_key in sorted_pool:
        if cleaned_name_to_find == unit_key.lower().replace("_", " "):
            return unit_key

    # Stage 2: Substring Match
    substring_matches = []
    for unit_key in sorted_pool:
        if cleaned_name_to_find in unit_key.lower().replace("_", " "):
            substring_matches.append(unit_key)
    if substring_matches:
        return min(substring_matches, key=len)

    # Stage 3: Token Superset Match
    superset_matches = []
    for unit_key in sorted_pool:
        tokens_key = set(unit_key.lower().replace("_", " ").split())
        if tokens_to_find.issubset(tokens_key):
            extra_tokens = len(tokens_key) - len(tokens_to_find)
            superset_matches.append((extra_tokens, unit_key))
    if superset_matches:
        superset_matches.sort(key=lambda x: x[0])
        return superset_matches[0][1]

    # Stage 3b: Separate matching on unit SCREEN NAMES
    if unit_to_screen_name_map:
        screen_name_to_key = {}
        for unit_key in sorted_pool:
            screen_name = unit_to_screen_name_map.get(unit_key)
            if screen_name and screen_name not in screen_name_to_key:
                screen_name_to_key[screen_name] = unit_key
        if screen_name_to_key:
            screen_match, _ = shared_utils.find_best_fuzzy_match_separate(
                unit_name_to_find, None, list(screen_name_to_key.keys()), threshold)
            if screen_match and screen_match in screen_name_to_key:
                return screen_name_to_key[screen_match]

    # Stage 4: Best Token Overlap Match
    best_match_candidate = None
    best_score = (-1, 100, 100)
    for unit_key in sorted_pool:
        tokens_key = set(unit_key.lower().replace("_", " ").split())
        if not tokens_key:
            continue
        intersection = expanded_tokens_to_find.intersection(tokens_key)
        missing_tokens_size = len(expanded_tokens_to_find - tokens_key)
        extra_tokens_size = len(tokens_key - expanded_tokens_to_find)
        current_score = (len(intersection), -missing_tokens_size, -extra_tokens_size)
        if current_score > best_score:
            best_score = current_score
            best_match_candidate = unit_key

    if best_match_candidate:
        if best_score[0] >= 2 and best_score[1] >= -1:
            return best_match_candidate
    return None


# ---------------------------------------------------------------------------
# T1.1 — exclusion/inclusion hash memo (_stable_set_hash)
# ---------------------------------------------------------------------------

def _make_unit_keys(n, seed=7):
    rng = random.Random(seed)
    cultures = ["franks", "norse", "romans", "saxons", "goths", "celts"]
    roles = ["inf", "cav", "arc", "spr", "siege"]
    return {f"att_{rng.choice(cultures)}_{rng.choice(roles)}_{i}" for i in range(n)}


def test_exclusion_hash_memo_equivalence(monkeypatch):
    """T1.1a: memoized hash == direct sha256(json.dumps(sorted(s))) on 10k keys."""
    faction_xml_utils._set_hash_memo.clear()
    big_set = _make_unit_keys(10_000)
    expected = hashlib.sha256(json.dumps(sorted(big_set)).encode()).hexdigest()[:16]
    assert faction_xml_utils._stable_set_hash(big_set) == expected


def test_exclusion_hash_memo_second_call_cached(monkeypatch):
    """T1.1b: second call on the SAME set object is served from the memo
    (asserted via a sha256 call counter)."""
    faction_xml_utils._set_hash_memo.clear()
    calls = {"n": 0}
    real_sha256 = hashlib.sha256

    def counting_sha256(*args, **kwargs):
        calls["n"] += 1
        return real_sha256(*args, **kwargs)

    monkeypatch.setattr(faction_xml_utils.hashlib, "sha256", counting_sha256)
    s = _make_unit_keys(500, seed=11)
    first = faction_xml_utils._stable_set_hash(s)
    assert calls["n"] == 1
    second = faction_xml_utils._stable_set_hash(s)
    assert calls["n"] == 1  # no second hash computation
    assert first == second


def test_exclusion_hash_memo_eviction_cap():
    """T1.1c: memo never exceeds _SET_HASH_MEMO_MAX entries (oldest evicted)."""
    faction_xml_utils._set_hash_memo.clear()
    cap = faction_xml_utils._SET_HASH_MEMO_MAX
    for i in range(cap + 5):
        faction_xml_utils._stable_set_hash({f"unit_{i}_a", f"unit_{i}_b"})
    assert len(faction_xml_utils._set_hash_memo) <= cap


def test_exclusion_hash_distinct_sets_distinct_hashes():
    """T1.1d: distinct set objects produce distinct (correct) digests; a fresh
    equal-content set recomputes rather than aliasing the old object's entry."""
    faction_xml_utils._set_hash_memo.clear()
    s1 = {"a", "b", "c"}
    s2 = {"d", "e", "f"}
    h1 = faction_xml_utils._stable_set_hash(s1)
    h2 = faction_xml_utils._stable_set_hash(s2)
    assert h1 != h2
    # Fresh object with same contents: memo must NOT serve s1's entry by id.
    s3 = {"a", "b", "c"}
    assert faction_xml_utils._stable_set_hash(s3) == h1


# ---------------------------------------------------------------------------
# T1.2 — fuzzy-match result cache equivalence
# ---------------------------------------------------------------------------

_POOL = None


def _synthetic_pool():
    global _POOL
    if _POOL is None:
        rng = random.Random(42)
        cultures = ["frankish", "norse", "roman", "saxon", "gothic", "celtic",
                    "slavic", "berber", "persian", "steppe"]
        roles = ["levy_spearmen", "archers", "horse_archers", "axemen",
                 "knights", "cataphracts", "slingers", "pikemen"]
        _POOL = [f"att_{c}_{r}_{i}" for i in range(50) for c in cultures for r in roles]
        rng.shuffle(_POOL)
    return _POOL


@pytest.fixture(autouse=True)
def _clear_fuzzy_caches():
    shared_utils._fuzzy_match_result_cache.clear()
    shared_utils._fuzzy_pool_key_memo.clear()
    shared_utils._sorted_pool_memo.clear()
    yield
    shared_utils._fuzzy_match_result_cache.clear()
    shared_utils._fuzzy_pool_key_memo.clear()
    shared_utils._sorted_pool_memo.clear()


@pytest.mark.parametrize("threshold", [0.6, 0.75, 0.8, 0.9])
def test_fuzzy_match_memo_equivalence(threshold):
    """T1.2: 200 random (target, pool, threshold) samples — memoized
    find_best_fuzzy_match == frozen uncached reference."""
    rng = random.Random(1234 + int(threshold * 100))
    pool = _synthetic_pool()
    seen_pools = set()
    mismatches = []
    for i in range(200):
        # Unique pool per sample (as a set) so cache hits can never alias a
        # differently-ordered container and mask a real mismatch.
        while True:
            size = rng.randint(50, min(2000, len(pool)))
            candidates = rng.sample(pool, size)
            key = frozenset(candidates)
            if key not in seen_pools:
                seen_pools.add(key)
                break
        mode = i % 3
        if mode == 0:
            target = rng.choice(candidates)  # exact hit
        elif mode == 1:
            target = rng.choice(candidates).replace("_", "_x_")  # near miss
        else:
            target = f"totally_unknown_unit_{i}"  # no match
        got = shared_utils.find_best_fuzzy_match(target, candidates, threshold)
        want = _reference_fuzzy_match(target, candidates, threshold)
        if got != want:
            mismatches.append((i, target, threshold, got, want))
    assert not mismatches, f"{len(mismatches)} mismatch(es): {mismatches[:3]}"


def test_fuzzy_match_set_identity_memo():
    """T1.2b: the pool-key memo returns the same frozenset for the same
    container object and recomputes for a fresh equal-content container."""
    a = ["att_x_1", "att_x_2", "att_x_3"]
    k1 = shared_utils._fuzzy_pool_key(a)
    k2 = shared_utils._fuzzy_pool_key(a)
    assert k1 is k2  # served from memo (same object)
    b = ["att_x_3", "att_x_2", "att_x_1"]
    k3 = shared_utils._fuzzy_pool_key(b)
    assert k3 == k1  # equal contents, equal frozenset value
    assert len(shared_utils._fuzzy_pool_key_memo) == 2  # two distinct ids tracked


def test_fuzzy_match_oldest_25pct_eviction():
    """T1.2c: full result cache evicts the oldest 25% instead of clearing all."""
    cache = shared_utils._fuzzy_match_result_cache
    pool = _synthetic_pool()[:100]
    max_entries = shared_utils._FUZZY_MATCH_RESULT_CACHE_MAX
    # Fill just past the cap with distinct targets.
    for i in range(max_entries + 10):
        shared_utils.find_best_fuzzy_match(f"zzz_unique_target_{i}", pool, 0.8)
    assert len(cache) < max_entries  # eviction happened
    assert len(cache) >= max_entries * 0.70  # warm majority survived (25% evicted)


# ---------------------------------------------------------------------------
# T1.3 — separate matcher + unit matcher equivalence
# ---------------------------------------------------------------------------

def test_fuzzy_separate_equivalence():
    """T1.3a: hoisted find_best_fuzzy_match_separate == frozen reference."""
    rng = random.Random(99)
    faction_names = ["Franks", "Norse", "Romans", "Saxons", "Visigoths",
                     "Celts", "Slavs", "Berbers"]
    keys = ["att_fact_franks", "att_fact_norse", "att_fact_ere",
            "att_fact_saxons", "att_fact_visigoths", "att_fact_celts"]
    mismatches = []
    for i in range(150):
        candidates = rng.sample(faction_names + keys, rng.randint(3, len(faction_names) + len(keys)))
        screen = rng.choice(faction_names + ["Frank", "Norsemen", None])
        key = rng.choice(keys + ["att_fact_unknown", None])
        threshold = rng.choice([0.6, 0.8, 0.85])
        got = shared_utils.find_best_fuzzy_match_separate(screen, key, candidates, threshold)
        want = _reference_fuzzy_match_separate(screen, key, candidates, threshold)
        if got != want:
            mismatches.append((i, screen, key, threshold, got, want))
    assert not mismatches, f"{len(mismatches)} mismatch(es): {mismatches[:3]}"


def test_fuzzy_separate_with_screen_map_equivalence():
    """T1.3b: separate matcher via find_best_unit_match's screen-name stage."""
    rng = random.Random(77)
    pool = _synthetic_pool()[:300]
    screen_map = {u: u.replace("att_", "").replace("_", " ").title() for u in pool}
    mismatches = []
    for i in range(60):
        target = rng.choice(pool) if i % 2 == 0 else rng.choice(pool).replace("_", "_")
        got = shared_utils.find_best_unit_match(target, pool, 0.8, screen_map)
        want = _reference_unit_match(target, pool, 0.8, screen_map)
        if got != want:
            mismatches.append((i, target, got, want))
    assert not mismatches, f"{len(mismatches)} mismatch(es): {mismatches[:3]}"


def test_unit_match_equivalence():
    """T1.3c: memoized-sorted-pool find_best_unit_match == frozen reference."""
    rng = random.Random(55)
    pool = _synthetic_pool()[:800]
    mismatches = []
    for i in range(100):
        mode = i % 4
        if mode == 0:
            target = rng.choice(pool)  # exact
        elif mode == 1:
            target = rng.choice(pool).replace("_", " ")  # spaced
        elif mode == 2:
            target = "heavy spearmen"  # synonym-driven
        else:
            target = f"nonexistent_{i}"
        got = shared_utils.find_best_unit_match(target, pool, 0.8)
        want = _reference_unit_match(target, pool, 0.8)
        if got != want:
            mismatches.append((i, target, got, want))
    assert not mismatches, f"{len(mismatches)} mismatch(es): {mismatches[:3]}"


def test_unit_match_sorted_pool_memo_identity():
    """T1.3d: _sorted_pool memo returns identical list for same container."""
    pool = {"b", "a", "c"}
    s1 = shared_utils._sorted_pool(pool)
    s2 = shared_utils._sorted_pool(pool)
    assert s1 is s2
    assert s1 == ["a", "b", "c"]


# ---------------------------------------------------------------------------
# T1.4 — FactionPoolProvider TTL disabled
# ---------------------------------------------------------------------------

def test_pool_provider_ttl_disabled(monkeypatch):
    """T1.4a: ttl_seconds=0 disables expiry — entry survives time jump."""
    provider = faction_xml_utils.FactionPoolProvider(ttl_seconds=0, max_cache_size=100)
    provider["Franks|excl_abc|faction_only"] = {"pool": {"u1", "u2"}}
    real_time = faction_xml_utils.time.time
    monkeypatch.setattr(faction_xml_utils.time, "time", lambda: real_time() + 100_000)
    assert "Franks|excl_abc|faction_only" in provider  # no expiry
    assert provider["Franks|excl_abc|faction_only"] == {"pool": {"u1", "u2"}}


def test_pool_provider_ttl_enabled_expires_control(monkeypatch):
    """T1.4b: positive control — ttl_seconds=300 DOES expire after a time jump
    (proves T1.4a is meaningful, not a vacuous pass)."""
    provider = faction_xml_utils.FactionPoolProvider(ttl_seconds=300, max_cache_size=100)
    provider["Franks|excl_abc|faction_only"] = {"pool": {"u1"}}
    real_time = faction_xml_utils.time.time
    monkeypatch.setattr(faction_xml_utils.time, "time", lambda: real_time() + 100_000)
    assert "Franks|excl_abc|faction_only" not in provider  # expired


def test_pool_provider_lru_cap():
    """T1.4c: LRU eviction bounds the provider at max_cache_size."""
    provider = faction_xml_utils.FactionPoolProvider(ttl_seconds=0, max_cache_size=10)
    for i in range(25):
        provider[f"key_{i}"] = {"i": i}
    assert len(provider) <= 10
    assert "key_24" in provider  # newest survived


# ---------------------------------------------------------------------------
# T1.5 — pre-warm helper: no mutation + fault tolerance
# ---------------------------------------------------------------------------

def test_prewarm_fault_tolerance():
    """T1.5a: one raising faction does not fail the gather; all attempted."""
    calls = []

    async def pool_fetch(name):
        calls.append(name)
        if name == "B":
            raise RuntimeError("simulated pool failure")

    asyncio.run(processing_passes._prewarm_faction_pools(["A", "B", "C"], pool_fetch))
    assert sorted(calls) == ["A", "B", "C"]  # every faction attempted


def test_prewarm_cache_writes_only():
    """T1.5b: pre-warm only performs cache writes (pool_fetch side effects);
    it never touches or returns XML state."""
    cache = {}

    async def pool_fetch(name):
        cache[name] = {f"{name}_unit"}  # simulated cache write
        return {f"{name}_unit"}

    result = asyncio.run(processing_passes._prewarm_faction_pools(
        ["Franks", "Norse"], pool_fetch))
    assert result is None  # no XML/tree returned
    assert cache == {"Franks": {"Franks_unit"}, "Norse": {"Norse_unit"}}


def test_prewarm_empty_names_noop():
    """T1.5c: empty/None faction names are filtered; empty list is a no-op."""
    calls = []

    async def pool_fetch(name):
        calls.append(name)

    asyncio.run(processing_passes._prewarm_faction_pools([], pool_fetch))
    asyncio.run(processing_passes._prewarm_faction_pools([None, ""], pool_fetch))
    assert calls == []


def test_prewarm_semaphore_bounds_concurrency():
    """T1.5d: concurrency never exceeds semaphore_size (default 10)."""
    state = {"active": 0, "peak": 0}

    async def pool_fetch(name):
        state["active"] += 1
        state["peak"] = max(state["peak"], state["active"])
        await asyncio.sleep(0.01)
        state["active"] -= 1

    asyncio.run(processing_passes._prewarm_faction_pools(
        [f"F{i}" for i in range(40)], pool_fetch, semaphore_size=5))
    assert state["peak"] <= 5
