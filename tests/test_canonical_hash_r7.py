r"""R7-fix self-check (plan jev §20.7 / M9): canonical_hash_for_hash byte-identity.

Assert-based, no frameworks. Run: venv\Scripts\python.exe tests\test_canonical_hash_r7.py
Verifies canonical_hash_for_hash(obj) == sha256(str(canonicalize_for_hash(obj)).encode())
across the request shapes used by get_request_hash_id, including large pools,
nested dicts, sets, mixed-type lists, floats, and volatile-key dropping.
"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapper_tools.shared_utils import canonicalize_for_hash, canonical_hash_for_hash


def _legacy(obj, volatile_keys=None):
    return hashlib.sha256(str(canonicalize_for_hash(obj, volatile_keys)).encode('utf-8')).hexdigest()


def _check(obj, volatile_keys=None, label=""):
    expected = _legacy(obj, volatile_keys)
    actual = canonical_hash_for_hash(obj, volatile_keys)
    assert actual == expected, f"MISMATCH {label}:\n  legacy={expected}\n  stream={actual}"


def test_scalars():
    for v in (None, True, False, 0, 1, -5, 3.14159265358979, "", "abc", "att_rom_legio"):
        _check(v, label=repr(v))


def test_flat_list_and_tuple():
    _check(["a", "b", "c"], label="list")
    _check(("a", "b"), label="tuple")
    _check(["single"], label="single-element list (trailing comma)")
    _check([], label="empty list")


def test_dict_sorted_and_volatile():
    req = {"faction": "Franks", "subculture": "germanic", "id": "review|Franks|all",
           "cache_key": "v2|abc", "rank": 2, "level": 1}
    _check(req, volatile_keys={"id", "cache_key"}, label="dict with volatile keys")
    _check({"b": 1, "a": 2}, label="dict key ordering")
    _check({"only": 1}, label="single-pair dict (trailing comma)")


def test_nested_structures():
    req = {
        "faction": "Franks",
        "prioritized_candidates": {"Tier 0": ["att_a", "att_b"], "Tier 1": ["att_c"]},
        "validation_pool": ["att_a", "att_b", "att_c", "att_d"],
        "cultural_prefixes": ["att_", "cha_"],
        "rank": 3,
        "score": 0.85,
    }
    _check(req, label="nested unit-replacement request")


def test_sets():
    _check({"a", "b", "c"}, label="set of strings")
    _check({1, 2, 3}, label="set of ints")
    _check(set(), label="empty set")


def test_mixed_type_list_typeerror_path():
    # Mixed types that cannot be compared -> original order preserved.
    _check([1, "a", None, {"k": [2, 1]}], label="mixed-type list (TypeError fallback)")


def test_large_pool():
    big = {f"Tier {t}": [f"att_unit_{i:05d}" for i in range(500)] for t in range(4)}
    req = {"prioritized_candidates": big, "validation_pool": [f"att_unit_{i:05d}" for i in range(2000)]}
    _check(req, label="large candidate pool (2000+ units)")


def test_float_in_containers_fallback():
    # Legacy rounds floats BEFORE sorting/hashing, so any container holding a
    # float must produce identical bytes. The streaming path falls back to
    # legacy for these shapes; this test pins that guarantee.
    _check([0.5, 1.5, 2.5], label="float list")
    _check(["a", 0.5, 1], label="mixed str/float/int list")
    _check({0.5, 1.5}, label="float set")
    _check({"scores": [0.123456789, 2.5], "meta": {"f": 1.0}}, label="nested floats")


def test_set_containing_request():
    # Sets route to the legacy path (frozenset table order is not reproducible
    # by streaming); bytes must still match exactly.
    _check({"excluded": {"att_a", "att_b"}, "pool": ["att_c"]}, label="set in request dict")
    _check({"nested": {"inner": {1, 2, 3}}}, label="nested set")


def test_float_rounding():
    _check({"score": 0.123456789, "other": 1.0}, label="float rounding to 6 dp")


if __name__ == "__main__":
    for fn in (test_scalars, test_flat_list_and_tuple, test_dict_sorted_and_volatile,
               test_nested_structures, test_sets, test_mixed_type_list_typeerror_path,
               test_large_pool, test_float_rounding):
        fn()
        print(f"PASS {fn.__name__}")
    print("ALL R7 BYTE-IDENTITY CHECKS PASSED")
