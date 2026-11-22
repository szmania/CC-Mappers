"""QA Phases 2-4: Compare, Gated Auto, and Full Replacement validation (plan jev §16)."""
import sys
sys.path.insert(0, '.')

from mapper_tools.laya_config import MODE_SHADOW, MODE_GATED, LayaConfig, from_llm_config
from mapper_tools.laya_decision_adapter import (
    _LayaResources, LayaDecision, should_apply, configure,
)
from mapper_tools import laya_questions as laya_q


def test_phase_2_question_templates():
    """Phase 2: Question templates are deterministic and produce valid schemas."""
    # maa_classification is deterministic
    s1, q1 = laya_q.maa_classification_question('war_elephants')
    s2, q2 = laya_q.maa_classification_question('war_elephants')
    assert s1 == s2, 'maa_classification state must be deterministic'
    assert q1 == q2, 'maa_classification questions must be deterministic'
    assert q1['maa_classification']['type'] == 'choice'
    assert set(q1['maa_classification']['criteria'].keys()) == {'generic', 'thematic'}
    print('PASS: maa_classification template deterministic (2-option choice)')

    # rank is deterministic
    s3, q3 = laya_q.rank_question({'faction': 'Franks', 'rank_tag': 'General', 'override_unit': 'att_x'})
    s4, q4 = laya_q.rank_question({'faction': 'Franks', 'rank_tag': 'General', 'override_unit': 'att_x'})
    assert s3 == s4 and q3 == q4
    assert q3['rank']['type'] == 'score'
    print('PASS: rank template deterministic (score 1..3)')


if __name__ == '__main__':
    test_phase_2_question_templates()
    print('\nPHASE 2 QUESTION TEMPLATE TESTS PASSED')


def test_phase_3_gated_auto_apply():
    """Phase 3: Gated mode applies laya decisions on route=auto."""
    pool = {'att_unit_a', 'att_unit_b'}
    # Auto route, choice in pool, not abstaining -> applies
    d = LayaDecision(question_id='unit_replacement', choice='att_unit_a', route='auto', abstain=False)
    assert should_apply(d, pool) is True, 'Phase 3 gated auto: auto route should apply'
    print('PASS: Gated auto applies on route=auto + choice in pool')

    # Review route -> falls back to LLM
    d2 = LayaDecision(question_id='unit_replacement', choice='att_unit_a', route='review', abstain=False)
    assert should_apply(d2, pool) is False, 'Phase 3: review route should fall back to LLM'
    print('PASS: review route falls back to LLM')

    # Abstain -> falls back to LLM
    d3 = LayaDecision(question_id='unit_replacement', choice='att_unit_a', route='auto', abstain=True)
    assert should_apply(d3, pool) is False, 'Phase 3: abstain should fall back to LLM'
    print('PASS: abstain falls back to LLM')


def test_phase_3_canary_enabled_questions():
    """Phase 3: Canary slice restricts gating to enabled_questions only."""
    cfg = LayaConfig(enabled=True, mode=MODE_GATED, enabled_questions=['maa_classification', 'unit_replacement'])
    assert cfg.question_enabled('maa_classification') is True
    assert cfg.question_enabled('unit_replacement') is True
    assert cfg.question_enabled('faction_assignment') is False, 'Canary: non-canary question must be disabled'
    assert cfg.question_enabled('pool_curation') is False
    print('PASS: Canary enabled_questions restricts gating to canary slice')


def test_phase_4_empty_enabled_questions():
    """Phase 4: Empty enabled_questions allows all matrix questions."""
    cfg = LayaConfig(enabled=True, mode=MODE_GATED, enabled_questions=[])
    for q in ['unit_replacement', 'faction_assignment', 'maa_classification',
              'pool_curation', 'subculture', 'preset', 'naval_slot',
              'prefix_inference', 'name_match', 'rank']:
        assert cfg.question_enabled(q) is True, f'Phase 4: {q} should be enabled'
    print('PASS: Empty enabled_questions allows all matrix questions')


def test_phase_4_config_precedence():
    """Phase 4: CLI --no-laya > global_settings.laya > default."""
    # Default: enabled
    cfg1 = from_llm_config({}, use_laya=True)
    assert cfg1.enabled is True, 'Default should be enabled'
    assert cfg1.mode == MODE_GATED, 'Default mode should be gated'
    assert cfg1.encoder_backend == 'classic', 'Default backend should be classic (Q2)'
    print('PASS: Default config: enabled, gated, classic encoder')

    # CLI --no-laya overrides everything
    cfg2 = from_llm_config({'global_settings': {'laya': {'enabled': True}}}, use_laya=False)
    assert cfg2.enabled is False, '--no-laya should override config enabled=True'
    print('PASS: CLI --no-laya overrides config enabled=True')

    # Config laya.enabled=False disables
    cfg3 = from_llm_config({'global_settings': {'laya': {'enabled': False}}}, use_laya=True)
    assert cfg3.enabled is False, 'Config enabled=False should disable laya'
    print('PASS: Config enabled=False disables laya')

    # Shadow mode from config
    cfg4 = from_llm_config({'global_settings': {'laya': {'mode': 'shadow'}}}, use_laya=True)
    assert cfg4.mode == MODE_SHADOW, 'Config mode=shadow should set shadow mode'
    print('PASS: Config mode=shadow sets shadow mode')


def test_phase_4_decision_gate_independence():
    """Phase 4: The gate (route) is independent of confidence/unbound."""
    pool = {'att_unit_a'}
    # unbound=True but route=auto -> still applies (unbound NEVER gates per §15.1)
    d = LayaDecision(question_id='test', choice='att_unit_a', route='auto', abstain=False, unbound=True)
    assert should_apply(d, pool) is True, 'unbound should NEVER participate in the gate'
    print('PASS: unbound flag never gates (per §15.1 hard rule)')

    # High confidence but route=review -> does NOT apply
    d2 = LayaDecision(question_id='test', choice='att_unit_a', route='review', abstain=False,
                      probabilities={'att_unit_a': 0.99})
    assert should_apply(d2, pool) is False, 'confidence should NEVER gate; route only'
    print('PASS: confidence never gates (route only, per §15.1 hard rule)')


if __name__ == '__main__':
    test_phase_2_question_templates()
    test_phase_3_gated_auto_apply()
    test_phase_3_canary_enabled_questions()
    test_phase_4_empty_enabled_questions()
    test_phase_4_config_precedence()
    test_phase_4_decision_gate_independence()
    print('\nALL PHASES 2-4 VALIDATION TESTS PASSED')
