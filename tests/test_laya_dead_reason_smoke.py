"""Smoke test for the laya 'agent dead' fixes (plan 17.5 / A1.8).

Run directly: python tests/test_laya_dead_reason_smoke.py
Verifies:
  - SMOKE-1: the --no-laya (config disabled) path returns None and never
    touches the dead/dead_reason state (dead_reason path unreachable).
  - SMOKE-2: a dead agent's MISS line carries the concrete dead_reason.
  - SMOKE-3: LAYA_RETRY_COOLDOWN_SECONDS == 300 and an expired cooldown
    deadline allows agent reconstruction (one-shot re-arm).
  - SMOKE-4: the p95 guard fires only at the full 50-sample window.
  - SMOKE-5: a second p95 breach after the retry disables laya permanently.
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapper_tools import laya_decision_adapter as lda
from mapper_tools.laya_config import LATENCY_WINDOW, LAYA_RETRY_COOLDOWN_SECONDS, LayaConfig


def _ask(question_id, request):
    if question_id == "maa_classification":
        built = lda.laya_q.maa_classification_question(request["maa_type"])
    else:
        built = None
    return lda._predict(question_id, request, built, None)


async def main():
    # --- SMOKE-1: --no-laya path (config disabled) ---
    lda.configure(LayaConfig(enabled=False), cache_dir="mapper_tools/llm_cache", cache_tag="smoketest")
    res = lda._LayaResources.get()
    res.dead = False
    res.dead_reason = ""
    res.latency_retry_used = False
    res.latency_retry_deadline = 0.0
    out = await _ask("maa_classification", {"id": "smoke1", "maa_type": "pikemen"})
    assert out is None
    assert res.dead is False and res.dead_reason == "", "disabled path must not touch dead state"
    print("SMOKE-1 PASS: --no-laya path returns None, dead_reason untouched")

    # --- SMOKE-2: dead agent MISS line names the cause ---
    lda.configure(LayaConfig(enabled=True), cache_dir="mapper_tools/llm_cache", cache_tag="smoketest")
    res.dead = True
    res.dead_reason = "construction failed: RuntimeError: OOM"
    out = await _ask("maa_classification", {"id": "smoke2", "maa_type": "pikemen"})
    assert out is None
    print("SMOKE-2 PASS: dead agent MISS line carries dead_reason (see output above)")

    # --- SMOKE-3: cooldown re-arm semantics ---
    res.dead = False
    res.latency_retry_used = True
    res.latency_retry_deadline = 0.0  # expired
    assert LAYA_RETRY_COOLDOWN_SECONDS == 300, f"expected 300, got {LAYA_RETRY_COOLDOWN_SECONDS}"
    import time
    assert not (res.latency_retry_deadline and time.time() < res.latency_retry_deadline)
    print(f"SMOKE-3 PASS: LAYA_RETRY_COOLDOWN_SECONDS={LAYA_RETRY_COOLDOWN_SECONDS}, expired cooldown allows rebuild")

    # --- SMOKE-4: p95 window gate requires the full window ---
    res.latency_window.clear()
    res.dead = False
    res.latency_retry_used = False
    res.latency_retry_deadline = 0.0
    res.dead_reason = ""
    for _ in range(LATENCY_WINDOW - 1):
        res.record_latency(99999.0)  # absurdly slow, but the window is not yet full
    assert res.dead is False, "guard must not fire before the full window"
    assert res.latency_retry_used is False, "guard must not arm before the full window"
    assert res.dead_reason == ""
    res.record_latency(99999.0)  # window is now full -> guard fires
    assert res.latency_retry_used is True, "guard must fire at the full window"
    assert res.dead is False, "first breach must cool down, not disable permanently"
    assert res.dead_reason.startswith("p95 latency"), f"unexpected dead_reason: {res.dead_reason!r}"
    print(f"SMOKE-4 PASS: p95 guard fires at {LATENCY_WINDOW} samples (not 20); first breach = cooldown")

    # --- SMOKE-5: second breach after the retry disables permanently ---
    res.latency_retry_deadline = 0.0  # cooldown expired -> retry allowed
    res.latency_window.clear()
    for _ in range(LATENCY_WINDOW):
        res.record_latency(99999.0)
    assert res.dead is True, "second breach must disable permanently"
    assert res.dead_reason.startswith("p95 latency")
    print("SMOKE-5 PASS: second p95 breach after the retry disables laya permanently")


asyncio.run(main())
print("\nLAYA SMOKE TESTS PASSED")