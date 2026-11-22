"""Unit tests for the laya decision adapter (plan jev §15.10).

Covers the §15.10 unit-test hooks:
- should_apply truth table (route x abstain x choice-in-pool)
- shortlist cap enforcement (question templates cap options at max_options)
- question-template determinism (same request -> byte-identical question dict)

Run directly: python tests/test_laya_decision_adapter.py
"""
import sys
sys.path.insert(0, '.')

from mapper_tools.laya_decision_adapter import should_apply, LayaDecision
from mapper_tools import laya_questions as laya_q
from mapper_tools.laya_config import DEFAULT_MAX_OPTIONS


def test_should_apply_truth_table():
    """should_apply returns True only when route==auto AND not abstain AND choice in pool."""
    pool = {"att_unit_a", "att_unit_b"}
    # True: auto, not abstain, choice in pool
    d = LayaDecision(question_id="unit_replacement", choice="att_unit_a", route="auto", abstain=False)
    assert should_apply(d, pool) is True
    # False: route == review
    d = LayaDecision(question_id="unit_replacement", choice="att_unit_a", route="review", abstain=False)
    assert should_apply(d, pool) is False
    # False: abstain
    d = LayaDecision(question_id="unit_replacement", choice="att_unit_a", route="auto", abstain=True)
    assert should_apply(d, pool) is False
    # False: choice not in pool
    d = LayaDecision(question_id="unit_replacement", choice="att_unit_c", route="auto", abstain=False)
    assert should_apply(d, pool) is False
    # False: choice is None
    d = LayaDecision(question_id="unit_replacement", choice=None, route="auto", abstain=False)
    assert should_apply(d, pool) is False
    # False: decision is None
    assert should_apply(None, pool) is False
    print('PASS: should_apply truth table')


def test_shortlist_cap():
    """Question templates cap options at max_options (default 20)."""
    # Build a request with 50 candidates; verify the rendered question has <= 20 options
    candidates = {f"tier_{i}": [f"att_unit_{i:02d}"] for i in range(50)}
    shortlist = laya_q.shortlist_candidates(candidates)
    assert shortlist is not None
    assert len(shortlist) <= DEFAULT_MAX_OPTIONS, f"shortlist {len(shortlist)} > {DEFAULT_MAX_OPTIONS}"
    print(f'PASS: shortlist cap ({len(shortlist)} <= {DEFAULT_MAX_OPTIONS})')


def test_shortlist_empty_returns_none():
    """Empty pools return None so the caller skips laya for that decision."""
    assert laya_q.shortlist_candidates({}) is None
    assert laya_q.shortlist_candidates({"tier": []}) is None
    print('PASS: shortlist empty pool -> None')


def test_question_template_determinism():
    """Same request -> byte-identical question dict (no random ordering)."""
    request = {
        'faction': 'Franks', 'subculture': 'frankish', 'heritage': 'heritage_frankish',
        'maa_type': 'pikemen', 'tag_name': 'MenAtArm',
        'prioritized_candidates': {'Tier 1': ['att_a', 'att_b'], 'Tier 2': ['att_c']},
    }
    helper_maps = {
        'unit_to_screen_name_map': {'att_a': 'Unit A', 'att_b': 'Unit B', 'att_c': 'Unit C'},
        'unit_to_class_map': {}, 'unit_to_tier_map': {},
        'unit_to_description_map': {}, 'unit_permitted_factions_map': {},
        'unit_permitted_factions_inferred_map': {},
    }
    r1 = laya_q.unit_replacement_question(request, helper_maps)
    r2 = laya_q.unit_replacement_question(request, helper_maps)
    assert r1 is not None and r2 is not None
    assert r1 == r2, 'same request must render a byte-identical question'
    print('PASS: question template determinism')


def test_maa_classification_template():
    """2-option choice: generic vs thematic, deterministic."""
    s1, q1 = laya_q.maa_classification_question('pikemen')
    s2, q2 = laya_q.maa_classification_question('pikemen')
    assert (s1, q1) == (s2, q2)
    assert set(q1[laya_q.Q_MAA_CLASSIFICATION]['criteria']) == {'generic', 'thematic'}
    print('PASS: maa_classification template deterministic (2-option)')


if __name__ == '__main__':
    test_should_apply_truth_table()
    test_shortlist_cap()
    test_shortlist_empty_returns_none()
    test_question_template_determinism()
    test_maa_classification_template()
    print('\nALL LAYA DECISION ADAPTER UNIT TESTS PASSED')
