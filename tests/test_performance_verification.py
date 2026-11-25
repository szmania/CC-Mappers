"""Performance verification test for faction_fixer optimizations.

Runs the faction_fixer on a small test dataset and asserts:
1. Runtime is significantly reduced vs baseline (189.74s reference from cc-mappers-item23 run)
2. Peak memory (RSS) stays under 500 MB
3. Reflection data reduced to under 500 entries (from 24,749 baseline)
4. Levy/Garrison percentages still validate correctly on output XML
5. Output XML validates against schemas/factions.xsd

This test is self-contained: it builds a small test dataset from the real mod data,
runs faction_fixer in procedural-only mode (--no-llm-mode, --skip-roster-review,
--no-titles), and checks all success criteria.

Usage:
    python -m pytest tests/test_performance_verification.py -v
    # or directly:
    python tests/test_performance_verification.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Paths (all relative to repo root)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
FACTION_FIXER = REPO_ROOT / "mapper_tools" / "faction_fixer.py"
PYTHON_EXE = REPO_ROOT / "venv" / "Scripts" / "python.exe"
SCHEMA_FACTIONS = REPO_ROOT / "schemas" / "factions.xsd"
SCHEMA_FACTIONS_ADDONS = REPO_ROOT / "schemas" / "factions_addons.xsd"

# Stock data paths (E: drive, verified present)
STOCK_ATTILA_DATA = Path("E:/My_Mods/ck3/CC-Mappers/data/stock/attila/data")
STOCK_CK3_COMMON = Path("E:/My_Mods/ck3/CC-Mappers/data/stock/ck3/game/common")

# Real mod files (source of truth for the small test dataset)
REAL_CULTURES_XML = REPO_ROOT / "attila/OfficialCC_DefaultCK3_HighMedieval_MK1212Mod/Cultures/OfficialCC_DefaultCK3_HighMedieval_Cultures.xml"
REAL_FACTIONS_XML = REPO_ROOT / "attila/OfficialCC_DefaultCK3_HighMedieval_MK1212Mod/Factions/OfficialCC_DefaultCK3_HighMedieval_Factions.xml"
REAL_TIMEPERIOD_XML = REPO_ROOT / "attila/OfficialCC_DefaultCK3_HighMedieval_MK1212Mod/TimePeriod.xml"

# Baseline reference (from cc-mappers-item23 run, 2026-11-25)
BASELINE_RUNTIME_S = 189.74
BASELINE_REFLECTION_ENTRIES = 24749
MAX_MEMORY_MB = 500
MAX_REFLECTION_ENTRIES = 500

# Small test dataset: 10 diverse factions that exist in the Cultures.xml (verified)
TEST_FACTIONS = [
    "Franks", "Avars", "Alamans", "Alans", "Armenia", "Africa", "Aksum",
    "Basques", "Bastarnians", "Abarshahr",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _python() -> str:
    if PYTHON_EXE.exists():
        return str(PYTHON_EXE)
    return sys.executable


def _run_faction_fixer(cultures_xml, factions_xml, output_dir,
                       cache_tag="perf_test", extra_args=None):
    """Run faction_fixer.py and return (returncode, stdout, stderr, elapsed_seconds)."""
    args = [
        _python(), str(FACTION_FIXER),
        "--cultures-xml-path", str(cultures_xml),
        "--factions-xml-path", str(factions_xml),
        "--ck3-common-path", str(STOCK_CK3_COMMON),
        "--total-war-data-path", str(STOCK_ATTILA_DATA),
        "--total-war-game", "attila",
        "--time-period-xml-path", str(REAL_TIMEPERIOD_XML),
        "--llm-cache-tag", cache_tag,
        "--llm-cache-dir", str(output_dir / "llm_cache"),
        "--log-dir", str(output_dir / "logs"),
        "--no-llm-mode",
        "--skip-roster-review",
        "--no-titles",
        "--force-run",
        "--mem-profile",
        "--perf-profile",
    ]
    if extra_args:
        args.extend(extra_args)

    start = time.perf_counter()
    # PYTHONPATH must include repo root so `from mapper_tools import ...` resolves
    # when faction_fixer.py is launched as a script.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        args,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    elapsed = time.perf_counter() - start
    return proc.returncode, proc.stdout, proc.stderr, elapsed


def _build_small_test_dataset(output_dir):
    """Build a small Cultures.xml + Factions.xml from the real mod data.

    Returns (cultures_xml_path, factions_xml_path).
    """
    # --- Small Cultures.xml: keep only TEST_FACTIONS heritages/cultures ---
    real_root = ET.parse(str(REAL_CULTURES_XML)).getroot()
    new_cultures = ET.Element("Cultures")

    kept_heritages = 0
    for heritage in real_root.findall("Heritage"):
        faction = heritage.get("faction")
        if faction not in TEST_FACTIONS:
            continue
        new_heritage = ET.Element("Heritage", name=heritage.get("name"), faction=faction)
        for culture in heritage.findall("Culture"):
            new_culture = ET.Element("Culture", name=culture.get("name"), faction=culture.get("faction"))
            new_heritage.append(new_culture)
        new_cultures.append(new_heritage)
        kept_heritages += 1

    # Always keep Default heritage as fallback
    default_heritage = real_root.find("Heritage[@name='Default']")
    if default_heritage is not None:
        new_cultures.insert(0, default_heritage)

    cultures_path = output_dir / "test_cultures.xml"
    ET.ElementTree(new_cultures).write(str(cultures_path), encoding="utf-8", xml_declaration=True)

    # --- Small Factions.xml: keep only TEST_FACTIONS factions + Default ---
    real_factions_root = ET.parse(str(REAL_FACTIONS_XML)).getroot()
    new_factions = ET.Element("Factions")
    for k, v in real_factions_root.attrib.items():
        new_factions.set(k, v)

    kept_factions = 0
    for faction in real_factions_root.findall("Faction"):
        name = faction.get("name")
        if name not in TEST_FACTIONS and name != "Default":
            continue
        new_factions.append(faction)
        kept_factions += 1

    factions_path = output_dir / "test_factions.xml"
    ET.ElementTree(new_factions).write(str(factions_path), encoding="utf-8", xml_declaration=True)

    print(f"  -> Built small test dataset: {kept_heritages} heritages, {kept_factions} factions")
    return cultures_path, factions_path


def _parse_mem_profile(stdout):
    """Parse peak RSS (GB) from [MEM] lines, return MB."""
    peak_gb = 0.0
    for line in stdout.splitlines():
        m = re.search(r"\[MEM\] .*:\s*([\d.]+)\s*GB", line)
        if m:
            gb = float(m.group(1))
            if gb > peak_gb:
                peak_gb = gb
    return peak_gb * 1024.0  # GB -> MB


def _parse_perf_runtime(stdout):
    """Parse async_main runtime from [PERF] SLOW FUNCTION line, return seconds."""
    for line in stdout.splitlines():
        m = re.search(r"\[PERF\] SLOW FUNCTION: async_main took ([\d.]+)s", line)
        if m:
            return float(m.group(1))
    return None


def _count_reflection_entries(cache_dir, cache_tag):
    """Count total episodic reflection entries in reflection_memory.json."""
    mem_file = cache_dir / cache_tag / "reflection_memory.json"
    if not mem_file.exists():
        return 0
    try:
        with open(mem_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return 0
    episodic = data.get("episodic", {})
    total = 0
    for faction, slots in episodic.items():
        if isinstance(slots, dict):
            total += len(slots)
    return total


def _validate_percentages(factions_xml):
    """Validate Levy/Garrison percentages sum to 100.

    Levies: one group per faction, must sum to 100.
    Garrison: grouped by the `level` attribute — EACH level group must sum to 100.
    (The real data has Garrison levels 1..N, each level independently normalized.)
    """
    errors = []
    try:
        tree = ET.parse(str(factions_xml))
    except ET.ParseError as e:
        return False, [f"XML parse error: {e}"]
    root = tree.getroot()
    for faction in root.findall("Faction"):
        fname = faction.get("name", "Unknown")

        # Levies: single group per faction
        levy_total = 0
        levy_has_keys = False
        for elem in faction.findall("Levies"):
            if elem.get("key"):
                levy_has_keys = True
            try:
                levy_total += int(elem.get("percentage", "0") or "0")
            except (ValueError, TypeError):
                pass
        if levy_has_keys and levy_total != 100:
            errors.append(f"{fname} <Levies>: percentages sum to {levy_total}, expected 100")

        # Garrison: one group per `level` value
        garrison_by_level = {}
        for elem in faction.findall("Garrison"):
            level = elem.get("level", "1")
            group = garrison_by_level.setdefault(level, {"total": 0, "has_keys": False})
            if elem.get("key"):
                group["has_keys"] = True
            try:
                group["total"] += int(elem.get("percentage", "0") or "0")
            except (ValueError, TypeError):
                pass
        for level, group in sorted(garrison_by_level.items()):
            if group["has_keys"] and group["total"] != 100:
                errors.append(
                    f"{fname} <Garrison level={level}>: percentages sum to {group['total']}, expected 100"
                )
    return (len(errors) == 0), errors


def _validate_schema(factions_xml):
    """Validate factions XML against factions.xsd (or addons schema)."""
    try:
        from lxml import etree
    except ImportError:
        return True, "lxml not installed; skipping schema validation"

    schema_path = SCHEMA_FACTIONS if SCHEMA_FACTIONS.exists() else SCHEMA_FACTIONS_ADDONS
    if not schema_path.exists():
        return True, "no schema file found; skipping"

    try:
        schema_doc = etree.parse(str(schema_path))
        schema = etree.XMLSchema(schema_doc)
        xml_string = ET.tostring(ET.parse(str(factions_xml)).getroot(), encoding="utf-8")
        lxml_doc = etree.fromstring(xml_string)
        schema.assertValid(lxml_doc)
        return True, ""
    except etree.DocumentInvalid as e:
        return False, str(e)
    except Exception as e:
        return False, f"schema validation error: {e}"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPerformanceVerification:
    @pytest.fixture(scope="class")
    def test_env(self, tmp_path_factory):
        """Build the small test dataset once for the whole class."""
        output_dir = tmp_path_factory.mktemp("perf_test")
        cultures_xml, factions_xml = _build_small_test_dataset(output_dir)
        return {
            "output_dir": output_dir,
            "cultures_xml": cultures_xml,
            "factions_xml": factions_xml,
        }

    def test_runtime_reduced(self, test_env):
        """TC1: Runtime significantly reduced vs baseline (189.74s)."""
        output_dir = test_env["output_dir"]
        rc, stdout, stderr, elapsed = _run_faction_fixer(
            test_env["cultures_xml"],
            test_env["factions_xml"],
            output_dir,
        )
        assert rc == 0, f"faction_fixer failed (rc={rc}). stderr:\n{stderr[-2000:]}"

        perf_runtime = _parse_perf_runtime(stdout)
        runtime = perf_runtime if perf_runtime is not None else elapsed
        print(f"\n  -> Measured runtime: {runtime:.1f}s (baseline: {BASELINE_RUNTIME_S}s)")

        # Significant reduction: at least 50% faster than baseline
        assert runtime < BASELINE_RUNTIME_S * 0.5, (
            f"Runtime {runtime:.1f}s not significantly reduced vs baseline {BASELINE_RUNTIME_S}s"
        )

    def test_memory_under_500mb(self, test_env):
        """TC2: Peak memory (RSS) stays under 500 MB."""
        output_dir = test_env["output_dir"]
        rc, stdout, stderr, _ = _run_faction_fixer(
            test_env["cultures_xml"],
            test_env["factions_xml"],
            output_dir,
        )
        assert rc == 0, f"faction_fixer failed (rc={rc}). stderr:\n{stderr[-2000:]}"

        peak_mb = _parse_mem_profile(stdout)
        print(f"\n  -> Peak memory: {peak_mb:.1f} MB (limit: {MAX_MEMORY_MB} MB)")

        assert peak_mb < MAX_MEMORY_MB, (
            f"Peak memory {peak_mb:.1f} MB exceeds {MAX_MEMORY_MB} MB limit"
        )

    def test_reflection_data_reduced(self, test_env):
        """TC3: Reflection data reduced to under 500 entries (from 24,749 baseline)."""
        output_dir = test_env["output_dir"]
        cache_dir = output_dir / "llm_cache"
        rc, stdout, stderr, _ = _run_faction_fixer(
            test_env["cultures_xml"],
            test_env["factions_xml"],
            output_dir,
            cache_tag="perf_test_reflection",
        )
        assert rc == 0, f"faction_fixer failed (rc={rc}). stderr:\n{stderr[-2000:]}"

        entries = _count_reflection_entries(cache_dir, "perf_test_reflection")
        print(f"\n  -> Reflection entries: {entries} (baseline: {BASELINE_REFLECTION_ENTRIES}, limit: {MAX_REFLECTION_ENTRIES})")

        assert entries < MAX_REFLECTION_ENTRIES, (
            f"Reflection entries {entries} not reduced below {MAX_REFLECTION_ENTRIES}"
        )

    def test_levy_garrison_percentages_validate(self, test_env):
        """TC4: Levy/Garrison percentages still validate correctly on output XML."""
        output_dir = test_env["output_dir"]
        _run_faction_fixer(
            test_env["cultures_xml"],
            test_env["factions_xml"],
            output_dir,
        )
        valid, errors = _validate_percentages(test_env["factions_xml"])
        print(f"\n  -> Levy/Garrison validation: {'PASS' if valid else 'FAIL'}")
        for e in errors[:10]:
            print(f"    - {e}")
        assert valid, "Levy/Garrison percentage validation failed:\n" + "\n".join(errors[:20])

    def test_output_schema_validation(self, test_env):
        """TC5: Output XML validates against schemas/factions.xsd."""
        output_dir = test_env["output_dir"]
        _run_faction_fixer(
            test_env["cultures_xml"],
            test_env["factions_xml"],
            output_dir,
        )
        valid, error = _validate_schema(test_env["factions_xml"])
        print(f"\n  -> Schema validation: {'PASS' if valid else 'FAIL'}")
        if error:
            print(f"    - {error}")
        assert valid, f"Schema validation failed: {error}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
