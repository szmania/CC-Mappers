r"""M1-fix self-check (plan jev §20.3): FactionPoolProvider cultural-profile eviction.
"""
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapper_tools.faction_xml_utils import FactionPoolProvider


def test_lru_eviction_drops_profile():
    p = FactionPoolProvider(ttl_seconds=300, max_cache_size=2, max_profiles=10)
    for name in ("Franks", "Nords", "Saxons"):
        p[f"{name}|excl_abc"] = ({"u1"}, "log")
        p.set_cultural_profile(name, {"prefix": name.lower()})
    # Franks was inserted first -> LRU-evicted when Saxons pushed size over 2.
    assert "Franks|excl_abc" not in p
    assert p.get_cultural_profile("Franks") == {}, "profile must be evicted with its pool entries"
    assert p.get_cultural_profile("Nords") != {}
    assert p.get_cultural_profile("Saxons") != {}


def test_ttl_expiry_drops_profile():
    p = FactionPoolProvider(ttl_seconds=0, max_cache_size=10, max_profiles=10)
    p["Franks|excl_abc"] = ({"u1"}, "log")
    p.set_cultural_profile("Franks", {"prefix": "frank_"})
    assert "Franks|excl_abc" not in p, "ttl=0 must expire immediately"
    assert p.get_cultural_profile("Franks") == {}, "profile must drop on TTL expiry"


def test_profile_cap_lru():
    p = FactionPoolProvider(ttl_seconds=300, max_cache_size=100, max_profiles=3)
    for i, name in enumerate(("A", "B", "C", "D")):
        p.set_cultural_profile(name, {"i": i})
    assert len(p._cultural_profiles) == 3, "profiles must be capped at max_profiles"
    assert p.get_cultural_profile("A") == {}, "oldest profile evicted"
    assert p.get_cultural_profile("B") == {"i": 1}
    # Re-setting B touches it; adding E must evict C (now oldest), not B.
    p.set_cultural_profile("B", {"i": "touched"})
    p.set_cultural_profile("E", {"i": 4})
    assert p.get_cultural_profile("B") == {"i": "touched"}
    assert p.get_cultural_profile("C") == {}


def test_get_profile_empty_for_unknown():
    p = FactionPoolProvider()
    assert p.get_cultural_profile("NeverSeen") == {}


def test_dict_roundtrip_unchanged():
    """Pool values stay plain/serializable; provider still behaves like a dict."""
    p = FactionPoolProvider(ttl_seconds=300, max_cache_size=10, max_profiles=5)
    p["Franks|excl_abc"] = ({"u1", "u2"}, "log str")
    p.set_cultural_profile("Franks", {"prefix": "frank_"})
    blob = json.dumps({k: list(pool) for k, (pool, _log) in p.items()})
    assert "Franks|excl_abc" in blob
    assert p["Franks|excl_abc"][0] == {"u1", "u2"}
    assert len(p) == 1


def test_faction_from_cache_key():
    f = FactionPoolProvider._faction_from_cache_key
    assert f("Franks|excl_abc") == "Franks"
    assert f("Franks_unfiltered_tiered_pools") == "Franks"
    assert f("Franks_semantic_matches") == "Franks"
    assert f(None) is None
    assert f(123) is None


if __name__ == "__main__":
    for fn in (test_lru_eviction_drops_profile, test_ttl_expiry_drops_profile,
               test_profile_cap_lru, test_get_profile_empty_for_unknown,
               test_dict_roundtrip_unchanged, test_faction_from_cache_key):
        fn()
        print(f"PASS {fn.__name__}")
    print("ALL M1-FIX CHECKS PASSED")
