"""QA verification: should_apply truth table (plan jev §15.10)."""
import sys
sys.path.insert(0, '.')

from mapper_tools.laya_decision_adapter import should_apply, LayaDecision

pool = {'att_unit_a', 'att_unit_b'}

# True: auto, not abstain, choice in pool
d = LayaDecision(question_id='test', choice='att_unit_a', route='auto', abstain=False)
assert should_apply(d, pool) is True, 'test1: auto/not-abstain/in-pool should be True'
print('test1 auto/not-abstain/in-pool: True')

# False: route == review
d = LayaDecision(question_id='test', choice='att_unit_a', route='review', abstain=False)
assert should_apply(d, pool) is False, 'test2: route=review should be False'
print('test2 route=review: False')

# False: abstain
d = LayaDecision(question_id='test', choice='att_unit_a', route='auto', abstain=True)
assert should_apply(d, pool) is False, 'test3: abstain should be False'
print('test3 abstain: False')

# False: choice not in pool
d = LayaDecision(question_id='test', choice='att_unit_c', route='auto', abstain=False)
assert should_apply(d, pool) is False, 'test4: not-in-pool should be False'
print('test4 not-in-pool: False')

# False: choice is None
d = LayaDecision(question_id='test', choice=None, route='auto', abstain=False)
assert should_apply(d, pool) is False, 'test5: choice=None should be False'
print('test5 choice=None: False')

# False: decision is None
assert should_apply(None, pool) is False, 'test6: None decision should be False'
print('test6 None decision: False')

# False: empty pool
d = LayaDecision(question_id='test', choice='att_unit_a', route='auto', abstain=False)
assert should_apply(d, set()) is False, 'test7: empty pool should be False'
print('test7 empty pool: False')

print('ALL SHOULD_APPLY TESTS PASSED')
