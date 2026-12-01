"""CC-PERF-101 benchmark harness for faction_fixer.py (plan §10.2).

Runs faction_fixer cold (run_cache deleted, --force-run) N times per profile and
emits a summary table: per-phase seconds (from the perf-profile JSON), total
wall clock, pool-cache hit counts, and optimized-vs-baseline deltas.

Profiles:
  procedural : --no-llm-mode (pure procedural, no LLM helper network)
  cache_llm  : --llm-cache-tag WITHOUT --use-llm (cache-only LLM paths)

Artifacts land in bench_artifacts/:
  <label>_run<i>.xml            output Factions XML snapshot
  perf_profile_<run_id>.json    per-phase timings
  interval_log_<run_id>.json    phase interval log
  <label>_run<i>_stdout_tail.txt last 80 stdout lines (pool-cache/LLM stats)

Usage:
  venv\Scripts\python.exe tests\bench_faction_fixer.py \
      --cultures-xml-path bench_ws\run1_in\Cultures.xml \
      --factions-xml-path bench_ws\run1_in\Factions.xml \
      --ck3-common-path E:\My_Mods\ck3\CC-Mappers\data\stock\ck3\game\common \
      --total-war-data-path E:\My_Mods\ck3\CC-Mappers\data\stock\attila\data \
      --llm-cache-tag qa-bench-a --label bench --runs 1 --profile both
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FACTION_FIXER = REPO_ROOT / "mapper_tools" / "faction_fixer.py"
RUN_CACHE_BASE = REPO_ROOT / "mapper_tools" / "llm_cache" / "run_cache"
ARTIFACTS_DIR = REPO_ROOT / "bench_artifacts"

# Recorded pre-optimization baseline (plan §15, cc-mappers-item23 runs).
BASELINE_ASYNC_MAIN_S = 152.5


def run_id_for(factions_xml_path: str, llm_cache_tag: str) -> str:
    """Mirrors faction_fixer.async_main: sha256(factions_xml_path + tag)[:16]."""
    return hashlib.sha256(f"{factions_xml_path}{llm_cache_tag}".encode()).hexdigest()[:16]


def delete_run_cache(run_id: str) -> None:
    """Cold-run guarantee: remove the run's checkpoint/pool-cache directory."""
    target = RUN_CACHE_BASE / run_id
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)
        print(f"  -> Deleted run cache: {target}")


def build_cmd(args, profile: str) -> list[str]:
    cmd = [
        sys.executable, str(FACTION_FIXER),
        "--cultures-xml-path", args.cultures_xml_path,
        "--factions-xml-path", args.factions_xml_path,
        "--ck3-common-path", args.ck3_common_path,
        "--total-war-data-path", args.total_war_data_path,
        "--total-war-game", "attila",
        "--llm-cache-tag", args.llm_cache_tag,
        "--force-run",
        "--no-titles",
        "--perf-profile",
        "--mem-profile",
    ]
    if profile == "procedural":
        cmd.append("--no-llm-mode")
    # cache_llm profile: --llm-cache-tag WITHOUT --use-llm (cache-only LLM paths)
    return cmd


def parse_stdout_stats(stdout: str) -> dict:
    """Extracts pool-cache hit deltas and LLM throughput from stdout."""
    tiered = filtered = 0
    for m in re.finditer(r"Pool cache hits during '[^']+': (\d+) tiered-pool, (\d+) filtered-pool", stdout):
        tiered += int(m.group(1))
        filtered += int(m.group(2))
    llm_calls = 0
    m = re.search(r"LLM throughput: (\d+) call\(s\)", stdout)
    if m:
        llm_calls = int(m.group(1))
    async_main_s = None
    m = re.search(r"SLOW FUNCTION: async_main took ([\d.]+)s", stdout)
    if m:
        async_main_s = float(m.group(1))
    roster_fix_s = None
    m = re.search(r"SLOW FUNCTION: process_units_xml took ([\d.]+)s", stdout)
    if m:
        roster_fix_s = float(m.group(1))
    peak_gb = 0.0
    for m in re.finditer(r"\[MEM\] [^:]+: ([\d.]+) GB", stdout):
        peak_gb = max(peak_gb, float(m.group(1)))
    return {
        "pool_hits_tiered": tiered,
        "pool_hits_filtered": filtered,
        "llm_calls": llm_calls,
        "async_main_s": async_main_s,
        "roster_fixing_s": roster_fix_s,
        "peak_rss_gb": peak_gb,
    }


def perf_profile_phases(run_id: str) -> dict:
    """Loads the perf-profile JSON and returns {phase: total_seconds}."""
    path = REPO_ROOT / "logs" / f"perf_profile_{run_id}.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    phases = {}
    for name, entries in data.items():
        if isinstance(entries, list) and entries and isinstance(entries[0], (int, float)):
            phases[name] = round(sum(entries), 3)
    return phases


def run_once(args, profile: str, run_idx: int) -> dict:
    rid = run_id_for(args.factions_xml_path, args.llm_cache_tag)
    delete_run_cache(rid)
    cmd = build_cmd(args, profile)
    label = f"{args.label}_{profile}_run{run_idx}"
    print(f"\n=== [{label}] run_id={rid} ===")
    t0 = time.perf_counter()
    # Determinism hardening (qa_tester finding, 2026-12-01): without
    # PYTHONHASHSEED=0, set-iteration-order-dependent selections make output
    # XMLs differ across processes even for functionally identical profiles
    # (0 LLM calls both). PYTHONPATH is required because faction_fixer.py is
    # launched as a script (repo root must be importable).
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True,
                          timeout=args.timeout, encoding="utf-8", errors="replace", env=env)
    wall = time.perf_counter() - t0
    stats = parse_stdout_stats(proc.stdout or "")
    stats.update({"profile": profile, "run": run_idx, "run_id": rid,
                  "returncode": proc.returncode, "wall_s": round(wall, 2)})

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    # Snapshot the output XML (faction_fixer writes in place).
    out_xml = ARTIFACTS_DIR / f"{label}.xml"
    shutil.copyfile(args.factions_xml_path, out_xml)
    # Perf profile + interval log.
    for src_name, dst_prefix in ((f"perf_profile_{rid}.json", "perf_profile"),
                                 (f"interval_log_{rid}.json", "interval_log")):
        src = REPO_ROOT / "logs" / src_name
        if src.exists():
            shutil.copyfile(src, ARTIFACTS_DIR / f"{dst_prefix}_{rid}.json")
    # Stdout tail (pool-cache/LLM stats evidence).
    tail = (proc.stdout or "").splitlines()[-80:]
    (ARTIFACTS_DIR / f"{label}_stdout_tail.txt").write_text("\n".join(tail), encoding="utf-8")
    if proc.returncode != 0:
        print(f"  -> FAILED rc={proc.returncode}; stderr tail:\n{(proc.stderr or '')[-1500:]}")
    return stats


def emit_summary(all_stats: list[dict]) -> None:
    print("\n" + "=" * 78)
    print("BENCHMARK SUMMARY (CC-PERF-101)")
    print("=" * 78)
    hdr = f"{'profile':<12}{'run':<5}{'rc':<4}{'wall_s':<9}{'async_main_s':<14}{'roster_fix_s':<14}{'pool_t':<8}{'pool_f':<8}{'llm':<5}{'rss_gb':<7}"
    print(hdr)
    print("-" * len(hdr))
    for s in all_stats:
        am = f"{s['async_main_s']:.2f}" if s["async_main_s"] is not None else "n/a"
        rf = f"{s['roster_fixing_s']:.2f}" if s["roster_fixing_s"] is not None else "n/a"
        print(f"{s['profile']:<12}{s['run']:<5}{s['returncode']:<4}{s['wall_s']:<9}{am:<14}{rf:<14}"
              f"{s['pool_hits_tiered']:<8}{s['pool_hits_filtered']:<8}{s['llm_calls']:<5}{s['peak_rss_gb']:<7}")
    # Deltas vs recorded baseline (plan §15: pre-opt mean 152.5s async_main).
    am_vals = [s["async_main_s"] for s in all_stats if s["async_main_s"] is not None]
    if am_vals:
        mean_am = sum(am_vals) / len(am_vals)
        reduction = (1 - mean_am / BASELINE_ASYNC_MAIN_S) * 100
        print(f"\nBaseline (pre-opt, recorded): async_main mean {BASELINE_ASYNC_MAIN_S}s")
        print(f"Optimized mean async_main: {mean_am:.2f}s -> {reduction:.1f}% reduction "
              f"(target >= 30%: {'PASS' if reduction >= 30 else 'FAIL'})")
    print(f"\nArtifacts: {ARTIFACTS_DIR}")


def main() -> int:
    p = argparse.ArgumentParser(description="CC-PERF-101 faction_fixer benchmark harness")
    p.add_argument("--cultures-xml-path", required=True)
    p.add_argument("--factions-xml-path", required=True)
    p.add_argument("--ck3-common-path", required=True)
    p.add_argument("--total-war-data-path", required=True)
    p.add_argument("--llm-cache-tag", default="qa-bench-a")
    p.add_argument("--label", default="bench")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--profile", choices=["procedural", "cache_llm", "both"], default="both")
    p.add_argument("--timeout", type=int, default=900)
    args = p.parse_args()

    profiles = ["procedural", "cache_llm"] if args.profile == "both" else [args.profile]
    all_stats = []
    for profile in profiles:
        for i in range(1, args.runs + 1):
            all_stats.append(run_once(args, profile, i))
    emit_summary(all_stats)
    (ARTIFACTS_DIR / "summary.json").write_text(json.dumps(all_stats, indent=2), encoding="utf-8")
    return 0 if all(s["returncode"] == 0 for s in all_stats) else 1


if __name__ == "__main__":
    raise SystemExit(main())
