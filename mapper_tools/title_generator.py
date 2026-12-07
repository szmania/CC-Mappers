"""CK3 Title XML generation for faction_fixer.py.

Generates the four Title XML files (Counties.xml, Duchies.xml, Kingdoms.xml,
Empires.xml) that map CK3 landed titles to Attila faction rosters, from the
CK3 ``common/landed_titles`` PDX script data.

Design (plan: CK3 Title XML Generation):
- Deterministic naming: ``c_venezia`` -> "County of Venezia" (see
  :func:`format_title_name`). Zero LLM calls for naming.
- Dual-mode unit assignment: when ``use_llm`` is enabled, unit slots
  (General/Knights/MenAtArm) are filled via the LLM batch assignment path;
  otherwise a procedural fallback using unit_selector/unit_management fills
  them. Both paths produce schema-valid output.
- Merge strategy: existing hand-curated entries always win. Their ``name``
  attributes and unit children (General/Knights/MenAtArm) are preserved
  content-for-content; only titles missing from the existing files receive
  generated entries.
- Hegemony titles (``h_``) are grouped into Empires.xml; baronies (``b_``)
  are excluded (map-bound, not titular).
- Output is validated against ``schemas/titles.xsd``.
"""
import asyncio
import json
import math
import os
import re
import xml.etree.ElementTree as ET

from lxml import etree as lxml_etree

from mapper_tools import shared_utils
from mapper_tools import ck3_to_attila_mappings as mappings
from mapper_tools import unit_selector
from mapper_tools import unit_management

# Repo-root paths (module-relative so they resolve regardless of CWD).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SCHEMA_PATH = os.path.join(_REPO_ROOT, 'schemas', 'titles.xsd')

# Deterministic tier word per CK3 title-key prefix (plan section 5.4).
TIER_WORDS = {
    'c_': 'County of',
    'd_': 'Duchy of',
    'k_': 'Kingdom of',
    'e_': 'Empire of',
    'h_': 'Hegemony of',
}

# Matches a landed-title definition at any nesting depth: "c_venezia = {".
# Only c_/d_/k_/e_/h_ keys are collected; baronies (b_) are excluded by
# default (plan section 5.7). References such as "capital = c_roma_urbs" do
# not match because they are not followed by a block brace, and variables
# ("@score = 100") / plain keys ("color = {...}") fail the tier prefix.
_TITLE_KEY_PATTERN = re.compile(r'^[ \t]*([cdekh]_[A-Za-z0-9_]+)[ \t]*=[ \t]*\{', re.MULTILINE)

# Standard header comments reproduced on freshly created files (matches the
# existing hand-maintained Title XML files).
_HEADER_COMMENTS = (
    'This is to assign MEN-AT-ARMS units based on title key and not owner culture',
    'Levies do not take part in this!!',
    'DEFAULT value does not work here, every unit must have a unit key',
    'title_key = key of the landed title',
    'Siege units (MenAtArm with siege="true") are EXCLUDED from title XMLs',
    'They are handled by the faction processing pipeline instead',
)

# Output file kinds, in write order.
_OUTPUT_KINDS = ('counties', 'duchies', 'kingdoms', 'empires')

# CK3 title prefix -> output file kind. Hegemonies share Empires.xml (plan 5.3).
_TIER_TO_KIND = {
    'c_': 'counties',
    'd_': 'duchies',
    'k_': 'kingdoms',
    'e_': 'empires',
    'h_': 'empires',
}

# Unit slot tags assigned per title Faction entry, in canonical write order.
# Levies/Garrison are intentionally excluded (plan 5.2: title rosters carry
# only professional units; levies are map-bound).
_TITLE_UNIT_TAGS = ('General', 'Knights', 'MenAtArm')

# Slot skeleton shape: titles carry General ranks 1-2 and ONE Knights (titles.xsd
# has no rank attribute).
_DEFAULT_GENERAL_RANKS = ('1', '2')
_DEFAULT_KNIGHT_RANKS = ('1',)

# Cap on MenAtArm types assigned per title (keeps prompts/XML bounded).
_MAX_MAA_PER_TITLE = 12

# O8: max candidate units rendered per slot in title assignment prompts
# (top-30 by tier/quality instead of up to 100). Shrinks prompt size and
# generation latency; the validation pool keeps the full pool.
_TITLE_CANDIDATE_POOL_CAP = 30

# Top-level global: default percentage of titles per tier (counties/duchies/
# kingdoms/empires) that receive unit generation. Adjust this single value to
# change the default coverage everywhere; the --title-coverage CLI flag
# overrides it per run (plan: top-10% title coverage).
DEFAULT_TITLE_COVERAGE_PERCENT = 10

# Canonical name-seed table (plan §5 Stage A): historically profound titles
# receive a modest, audit-friendly boost. Deliberately capped low so it can
# never dominate the structural signals; extend freely.
_INFLUENCE_NAME_SEEDS = (
    'rome', 'roma', 'constantinople', 'jerusalem', 'venezia', 'venice',
    'paris', 'london', 'baghdad', 'cairo', 'alexandria', 'tunis',
    'seville', 'cordoba', 'damascus', 'toledo', 'palermo',
    'naples', 'geneva', 'antioch', 'althorb', 'tournai', 'byzantium',
)

# Field regexes for the block-aware landed_titles parser (plan §9.2).
_CAPITAL_RE = re.compile(r'\bcapital\s*=\s*([cdekh]_[A-Za-z0-9_]+)')
_PROVINCE_RE = re.compile(r'\bprovince\s*=\s*(\d+)')
_AI_PRIORITY_RE = re.compile(r'\bai_primary_priority\s*=')
_NUMBER_RE = re.compile(r'-?\d+(?:\.\d+)?')


def _new_pdx_fields(title_key):
    """Defensive all-optional field record for one landed title."""
    return {
        'tier': (title_key or '')[:2],
        'capital': None,
        'ai_priority': None,
        'has_ai_priority': False,
        'province': None,
        'descendants': 0,
        'definite_form': False,
        'landless': False,
    }


def parse_landed_titles_fields(stock_titles_dir):
    """Block-aware parser for CK3 ``common/landed_titles`` PDX script files.

    Extracts, per title key (plan §9.2):
      - ``capital``: the ``capital = c_xxx`` value when this title declares one
        (i.e. it is a realm capital).
      - ``ai_priority`` / ``has_ai_priority``: presence and weight of an
        ``ai_primary_priority`` block (single-line or multi-line).
      - ``descendants``: count of de-jure nested c_/d_/k_/e_/h_ titles.
      - ``province``: the mapped province id when present (counties).
      - ``definite_form`` / ``landless``: boolean flags.

    All fields are optional and the parser degrades defensively on malformed
    input: unparseable lines are skipped and missing fields contribute
    nothing. Returns ``{title_key: fields_dict}``.
    """
    fields = {}
    if not stock_titles_dir or not os.path.isdir(stock_titles_dir):
        return fields
    for filename in sorted(os.listdir(stock_titles_dir)):
        if not filename.endswith('.txt'):
            continue
        path = os.path.join(stock_titles_dir, filename)
        try:
            with open(path, 'r', encoding='utf-8-sig', errors='replace') as f:
                content = f.read()
        except OSError as exc:
            print(f"  -> WARNING: Could not read landed titles file '{path}': {exc}")
            continue
        stack = []  # (title_key, open_depth) for currently open title blocks
        depth = 0
        ai_owner = None       # title awaiting an ai_primary_priority weight
        ai_block_depth = None
        for raw_line in content.splitlines():
            line = raw_line.split('#', 1)[0]
            stripped = line.strip()
            if not stripped:
                continue
            opens = line.count('{')
            closes = line.count('}')
            match = _TITLE_KEY_PATTERN.match(line)
            if match and opens:
                key = match.group(1)
                while stack and stack[-1][1] >= depth:
                    stack.pop()
                entry = fields.setdefault(key, _new_pdx_fields(key))
                for ancestor_key, _open_depth in stack:
                    ancestor = fields.get(ancestor_key)
                    if ancestor is not None:
                        ancestor['descendants'] += 1
                stack.append((key, depth))
                ai_owner = None
            elif ai_owner is not None and depth > ai_block_depth:
                # Inside a multi-line ai_primary_priority block: the first
                # numeric assignment is the weight.
                owner_entry = fields.get(ai_owner)
                weight_match = _NUMBER_RE.search(stripped)
                if owner_entry is not None and weight_match is not None:
                    try:
                        owner_entry['ai_priority'] = float(weight_match.group(0))
                    except (TypeError, ValueError):
                        pass
                    ai_owner = None
            else:
                # Plain field line: attribute to the innermost title whose
                # block opened exactly one level above this line.
                owner_key = None
                for title_key, open_depth in reversed(stack):
                    if open_depth == depth - 1:
                        owner_key = title_key
                        break
                if owner_key is not None:
                    entry = fields[owner_key]
                    capital_match = _CAPITAL_RE.search(stripped)
                    if capital_match and entry['capital'] is None:
                        entry['capital'] = capital_match.group(1)
                    province_match = _PROVINCE_RE.search(stripped)
                    if province_match and entry['province'] is None:
                        entry['province'] = int(province_match.group(1))
                    if re.search(r'\bdefinite_form\s*=\s*yes\b', stripped):
                        entry['definite_form'] = True
                    if re.search(r'\blandless\s*=\s*yes\b', stripped):
                        entry['landless'] = True
                    if _AI_PRIORITY_RE.search(stripped):
                        entry['has_ai_priority'] = True
                        remainder = stripped.split('=', 1)[1] if '=' in stripped else ''
                        weight_match = _NUMBER_RE.search(remainder)
                        if weight_match is not None:
                            try:
                                entry['ai_priority'] = float(weight_match.group(0))
                            except (TypeError, ValueError):
                                pass
                        elif opens > closes:
                            # Multi-line ai_primary_priority block: capture the
                            # weight from the first numeric assignment inside.
                            ai_owner = owner_key
                            ai_block_depth = depth
            depth += opens - closes
            while stack and stack[-1][1] >= depth:
                stack.pop()
    return fields


def calculate_heuristic_title_influence(title_key, pdx_fields):
    """Scores a title's structural influence 0-100 from its PDX fields.

    Documented rubric (plan §5 Stage A):
      - ``ai_primary_priority`` present ................ +20
      - ...plus weight (|w| * 40, capped) .............. up to +20 more (total +40)
      - ``capital = c_xxx`` (realm capital) ............ +15
      - de-jure descendant count (2 per descendant) .... up to +25
      - ``province = N`` mapped ........................ +5
      - canonical name-seed table match ................ +15
    Missing fields contribute 0; the result is clamped to 0-100.
    """
    fields = pdx_fields or {}
    score = 0
    if fields.get('has_ai_priority'):
        score += 20
        weight = fields.get('ai_priority')
        if weight is not None:
            try:
                score += min(20, int(abs(float(weight)) * 40))
            except (TypeError, ValueError):
                pass
    if fields.get('capital'):
        score += 15
    descendants = fields.get('descendants') or 0
    try:
        score += min(25, int(descendants) * 2)
    except (TypeError, ValueError):
        pass
    if fields.get('province') is not None:
        score += 5
    bare = (title_key or '')[2:].lower()
    if any(seed in bare for seed in _INFLUENCE_NAME_SEEDS):
        score += 15
    return max(0, min(100, score))


def format_title_name(title_key):
    """Deterministically formats a CK3 title key into a display name.

    Examples: c_venezia -> "County of Venezia", d_genoa -> "Duchy of Genoa",
    k_france -> "Kingdom of France", e_byzantium -> "Empire of Byzantium".

    Leading/trailing whitespace is stripped first (risk: hand-edited keys
    like "c_genoa "). Keys with an unknown prefix (e.g. baronies) pass
    through unchanged so nothing is silently mangled.
    """
    stripped = (title_key or '').strip()
    tier_word = TIER_WORDS.get(stripped[:2])
    if not tier_word:
        return stripped
    display = stripped[2:].replace('_', ' ').strip()
    if not display:
        return tier_word.strip()
    return f"{tier_word} {display.title()}"


class TitleGenerator:
    """Generates/merges the four CK3 Title XML files. Zero LLM calls.

    Usage (from faction_fixer.async_main)::

        generator = TitleGenerator(
            stock_titles_dir=os.path.join(args.ck3_common_path, 'landed_titles'),
            counties_xml_path=args.counties_xml_path,
            duchies_xml_path=args.duchies_xml_path,
            kingdoms_xml_path=args.kingdoms_xml_path,
            empires_xml_path=args.empires_xml_path)
        summary = await generator.run_title_generation()
    """

    def __init__(self, stock_titles_dir, counties_xml_path, duchies_xml_path,
                 kingdoms_xml_path, empires_xml_path, schema_path=None,
                 llm_helper=None, use_llm=False,
                 time_period_context="", mod_context="",
                 unit_data=None, faction_data=None,
                 llm_title_batch_size=20,
                 title_influence=None, tools=None, tool_executor=None,
                 llm_cache_tag=None):
        self.stock_titles_dir = stock_titles_dir
        self.schema_path = schema_path or DEFAULT_SCHEMA_PATH
        self.llm_helper = llm_helper
        # Dual-mode gate: LLM unit assignment runs only when BOTH --use-llm
        # is set AND an llm_helper was supplied. Otherwise the procedural path runs.
        self.use_llm = use_llm and llm_helper is not None
        # O1: max number of TITLES bundled into ONE LLM call during unit
        # assignment (was: wave size). Default 5 keeps prompts bounded while
        # cutting call count 5x.
        self.llm_title_batch_size = max(1, int(llm_title_batch_size or 5))
        # O6: quality/speed dial for unit assignment. 'all' (default) sends
        # every title to the LLM; 'weak-pools' sends only titles whose
        # procedural fill had to use the global fallback pool or whose
        # cultural pool was thin; 'off' is procedural-only.
        self.title_llm_mode = (title_influence or {}).get('llm_mode', 'all') or 'all'
        # O7: tier-differentiated treatment. Counties are 90%+ of volume and
        # get O1 batching; kingdoms/empires are few and profound, so they get
        # per-title LLM treatment (batch size 1).
        self._tier_llm_batch_size = {
            'counties': self.llm_title_batch_size,
            'duchies': self.llm_title_batch_size,
            'kingdoms': 1,
            'empires': 1,
        }
        # O10: memoized title->pool resolution + one precomputed
        # (all_units - excluded) set instead of a fresh copy per title.
        self._title_pool_cache = {}
        self._global_pool_minus_excluded = None
        # Influence-filter config (plan: top-10% title coverage). Shape:
        # {'mode': 'llm'|'heuristic'|'auto', 'coverage': int, 'batch_size': int,
        #  'no_filter': bool, 'report_path': str|None}
        self.title_influence = title_influence or {}
        # MCP tool schemas/executor + cache tag for the LLM influence pass.
        self.tools = tools
        self.tool_executor = tool_executor
        self.llm_cache_tag = llm_cache_tag
        self.time_period_context = time_period_context
        self.mod_context = mod_context
        # Unit metadata maps (unit_to_class_map, unit_to_tier_map, etc.).
        self.unit_data = unit_data or {}
        # Faction/culture maps used to resolve title -> cultural faction pool.
        self.faction_data = faction_data or {}
        # Count of existing empty Faction entries backfilled by the last
        # write_title_xmls call (reported in the run summary).
        self.last_backfill_count = 0
        self.schema_path = schema_path or DEFAULT_SCHEMA_PATH
        self._paths = {
            'counties': counties_xml_path,
            'duchies': duchies_xml_path,
            'kingdoms': kingdoms_xml_path,
            'empires': empires_xml_path,
        }
        # Parsed lxml trees for existing files, keyed by output kind. Populated
        # by load_existing_titles so write_title_xmls can append in place and
        # preserve hand-curated entries (names + unit children + comments).
        self._trees = {}

    def load_stock_titles(self):
        """Parses CK3 landed_titles PDX script files.

        Returns ``{title_key: tier_prefix}`` for every c_/d_/k_/e_/h_ title
        found in ``*.txt`` files under ``stock_titles_dir``. Returns {} (with
        a warning) when the directory is missing so callers degrade
        gracefully instead of crashing.
        """
        titles = {}
        if not self.stock_titles_dir or not os.path.isdir(self.stock_titles_dir):
            print(f"  -> WARNING: CK3 landed_titles directory not found at "
                  f"'{self.stock_titles_dir}'. Title generation skipped.")
            return titles
        for filename in sorted(os.listdir(self.stock_titles_dir)):
            if not filename.endswith('.txt'):
                continue
            path = os.path.join(self.stock_titles_dir, filename)
            try:
                with open(path, 'r', encoding='utf-8-sig', errors='replace') as f:
                    content = f.read()
            except OSError as exc:
                print(f"  -> WARNING: Could not read landed titles file '{path}': {exc}")
                continue
            for match in _TITLE_KEY_PATTERN.finditer(content):
                key = match.group(1).strip()
                titles[key] = key[:2]
        print(f"  -> Parsed {len(titles)} CK3 landed title(s) from '{self.stock_titles_dir}'.")
        return titles

    def load_existing_titles(self):
        """Parses the four existing Title XML files (when present).

        Returns ``{title_key: name}`` for every existing Faction entry. Also
        caches the parsed trees so :meth:`write_title_xmls` can append to them
        in place, preserving hand-curated names, unit children, and comments.
        """
        existing = {}
        self._trees = {}
        for kind in _OUTPUT_KINDS:
            path = self._paths.get(kind)
            if not path or not os.path.exists(path):
                continue
            try:
                tree = lxml_etree.parse(path)
            except (lxml_etree.XMLSyntaxError, OSError) as exc:
                print(f"  -> WARNING: Could not parse existing title file '{path}': {exc}. "
                      f"A fresh file will be created.")
                continue
            root = tree.getroot()
            if root.tag != 'Titles':
                print(f"  -> WARNING: Existing title file '{path}' has unexpected root "
                      f"<{root.tag}>; it will be replaced with a fresh <Titles> file.")
                continue
            self._trees[kind] = tree
            for faction in root.findall('Faction'):
                key = (faction.get('title_key') or '').strip()
                name = faction.get('name')
                if key and name:
                    existing[key] = name
        if existing:
            print(f"  -> Loaded {len(existing)} existing title entr(ies) from the current Title XML files.")
        return existing

    def find_empty_faction_entries(self):
        """Returns ``{kind: [title_key, ...]}`` for existing Faction elements
        that carry NO unit children (General/Knights/MenAtArm).

        These are entries generated by a previous run whose unit assignment
        produced nothing; they are safe to backfill because hand-curated
        entries always carry unit children. Requires load_existing_titles()
        to have run first (it populates self._trees).
        """
        empty = {kind: [] for kind in _OUTPUT_KINDS}
        for kind in _OUTPUT_KINDS:
            tree = self._trees.get(kind)
            if tree is None:
                continue
            for faction in tree.getroot().findall('Faction'):
                key = (faction.get('title_key') or '').strip()
                if not key:
                    continue
                has_units = (faction.find('General') is not None
                             or faction.find('Knights') is not None
                             or faction.find('MenAtArm') is not None)
                if not has_units:
                    empty[kind].append((key, faction.get('name') or format_title_name(key)))
        total = sum(len(v) for v in empty.values())
        if total:
            print(f"  -> Found {total} existing title entr(ies) with no unit "
                  f"children; they will be backfilled with assignments.")
        return empty

    def generate_title_names(self, stock_titles):
        """Returns ``{title_key: deterministic_name}`` for every stock title."""
        return {key: format_title_name(key) for key in stock_titles}

    def merge_titles(self, stock_titles, existing_names, generated_names=None):
        """Computes the NEW entries to add, keyed by output file kind.

        Hand-curated names win: any stock title already present in
        ``existing_names`` is skipped. Results are sorted by title key for
        deterministic output. Hegemony (h_) titles are routed to Empires.xml.
        """
        if generated_names is None:
            generated_names = self.generate_title_names(stock_titles)
        new_entries = {kind: [] for kind in _OUTPUT_KINDS}
        for key in sorted(stock_titles):
            if key in existing_names:
                continue  # hand-curated entry preserved; never overwrite
            kind = _TIER_TO_KIND.get(stock_titles[key])
            if kind is None:
                continue
            name = generated_names.get(key) or format_title_name(key)
            new_entries[kind].append((key, name))
        return new_entries

    def _append_unit_children(self, faction, slot_assignments):
        """Appends General/Knights/MenAtArm children to a new Faction element.

        ``slot_assignments`` is ``{slot_id: unit_key}`` keyed by the slot
        skeleton's ``tag|rank_or_type|`` ids. Slots without a unit are skipped
        so the output stays schema-valid (titles.xsd: General/Knights require
        ``key``; MenAtArm requires ``type`` and ``key``). Children are emitted
        in the slot skeleton's canonical order (General, Knights, MenAtArm).
        """
        if not slot_assignments:
            return
        for slot_id, unit_key in slot_assignments.items():
            if not unit_key:
                continue
            parts = slot_id.split('|')
            tag = parts[0] if parts else ''
            rank_or_type = parts[1] if len(parts) > 1 else ''
            if tag == 'General':
                # titles.xsd: General/Knights carry only 'key' (no rank).
                lxml_etree.SubElement(faction, 'General', key=unit_key)
            elif tag == 'Knights':
                # titles.xsd: Knights carries only 'key' (no rank).
                lxml_etree.SubElement(faction, 'Knights', key=unit_key)
            elif tag == 'MenAtArm':
                if not rank_or_type:
                    continue  # schema requires a non-empty type
                if self._is_siege_unit(unit_key):
                    continue  # siege units are excluded from title XMLs
                lxml_etree.SubElement(faction, 'MenAtArm', type=rank_or_type,
                                      key=unit_key)
    def write_title_xmls(self, new_entries, assignments=None, backfill_entries=None):
        """Appends new Faction entries and writes the four Title XML files.

        ``assignments`` maps title_key -> {slot_id: unit_key} produced by
        :meth:`run_unit_assignment`; each new Faction entry gets its
        General/Knights/MenAtArm children emitted from it. Existing
        hand-curated entries are never touched.

        ``backfill_entries`` maps kind -> [(title_key, name), ...] for existing
        Faction elements that have no unit children; they get unit children
        appended in place.

        Returns the number of titles written/backfilled. Files with no changes
        are left untouched, so idempotent re-runs produce zero writes.
        """
        written = 0
        for kind in _OUTPUT_KINDS:
            entries = new_entries.get(kind) or []
            backfill = (backfill_entries.get(kind) or []) if backfill_entries else []
            path = self._paths.get(kind)
            if not path or (not entries and not backfill):
                continue
            tree = self._trees.get(kind)
            if tree is None:
                if not entries:
                    continue  # nothing to create a fresh file for
                root = lxml_etree.Element('Titles')
                for comment_text in _HEADER_COMMENTS:
                    root.append(lxml_etree.Comment(comment_text))
                tree = lxml_etree.ElementTree(root)
                self._trees[kind] = tree
            root = tree.getroot()
            present = {(el.get('title_key') or '').strip() for el in root.findall('Faction')}
            added = 0
            # New entries: create Faction elements with unit children.
            for key, name in entries:
                if key in present:
                    continue  # dedupe safety net
                faction = lxml_etree.SubElement(root, 'Faction')
                faction.set('title_key', key)
                faction.set('name', name)
                self._append_unit_children(faction, (assignments or {}).get(key))
                present.add(key)
                added += 1
            # Backfill: append unit children to existing empty Faction elements.
            for key, _name in backfill:
                faction = None
                for el in root.findall('Faction'):
                    if (el.get('title_key') or '').strip() == key:
                        faction = el
                        break
                if faction is None:
                    continue
                slot_assignments = (assignments or {}).get(key)
                if not slot_assignments:
                    continue
                self._append_unit_children(faction, slot_assignments)
                added += 1
            if not added:
                continue
            shared_utils.indent_xml(root)
            parent_dir = os.path.dirname(os.path.abspath(path))
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            tree.write(path, encoding='utf-8', xml_declaration=True)
            written += added
            print(f"  -> Title XML: wrote {added} entr(ies) to '{path}' "
                  f"({len(root.findall('Faction'))} total Faction elements).")
        return written

    def validate_output(self):
        """Validates every written Title XML file against schemas/titles.xsd.

        Returns ``(is_valid, errors)``.
        """
        errors = []
        checked = 0
        for kind in _OUTPUT_KINDS:
            path = self._paths.get(kind)
            if not path or not os.path.exists(path):
                continue
            checked += 1
            try:
                root = ET.parse(path).getroot()
            except ET.ParseError as exc:
                errors.append(f"{path}: XML parse error: {exc}")
                continue
            is_valid, err = shared_utils.validate_xml_with_schema(root, self.schema_path)
            if not is_valid:
                errors.append(f"{path}: schema validation failed: {err}")
        if checked:
            if errors:
                for err in errors:
                    print(f"  -> WARNING: {err}")
            else:
                print(f"  -> Title XML: {checked} file(s) validated against titles.xsd.")
        return (not errors, errors)
    # ------------------------------------------------------------------
    # Dual-mode unit assignment (LLM / procedural)
    # ------------------------------------------------------------------

    def _get_all_units(self):
        """Returns the global unit pool for fallback selection.

        ``all_units`` is supplied by faction_fixer inside ``unit_data``; some
        callers/tests place it in ``faction_data`` instead, so both are
        checked. Returns an empty set when neither carries it, in which case
        only cultural pools can supply candidates.
        """
        units = self.unit_data.get('all_units')
        if not units:
            units = self.faction_data.get('all_units')
        return set(units) if units else set()

    def _resolve_title_pool(self, title_key):
        """Resolves the cultural unit pool for a title key.

        Walks the faction/culture maps to find the most culturally relevant
        pool for the title, falling back to all_units when nothing matches.
        """
        all_units = self._get_all_units()
        screen_to_key = self.faction_data.get('screen_name_to_faction_key_map') or {}
        key_to_units = self.faction_data.get('faction_key_to_units_map') or {}
        key_to_screen = self.faction_data.get('faction_key_to_screen_name_map') or {}
        culture_to_factions = self.faction_data.get('culture_to_factions_map') or {}
        excluded = self.faction_data.get('excluded_units_set') or set()

        def _pool_for_screen(screen_name):
            fkey = shared_utils.resolve_faction_key(screen_name, screen_to_key)
            if fkey and fkey in key_to_units:
                return set(key_to_units[fkey])
            return set()

        # 1. Try the title name itself as a faction screen name (e.g. "France").
        display = format_title_name(title_key)
        for candidate in (display, display.split(' of ', 1)[-1] if ' of ' in display else display):
            pool = _pool_for_screen(candidate)
            if pool:
                return pool

        # 2. Try culture name mapping (title_key -> culture -> faction).
        bare = title_key[2:] if len(title_key) > 2 else title_key
        for culture_name, factions in culture_to_factions.items():
            if bare and (bare in culture_name or culture_name in bare):
                merged = set()
                for fname in factions:
                    merged |= _pool_for_screen(fname)
                if merged:
                    return merged

        # 3. Global pool fallback.
        return set(all_units) - excluded

    # ------------------------------------------------------------------
    # Siege unit exclusion: siege weapons (ballista, onager, trebuchet,
    # mangonel, cannon, bombard, scorpio, siege_tower, ...) are handled by
    # the faction processing pipeline and must NEVER appear in the Title
    # XMLs (plan: CK3 Title XML Generation, siege exclusion requirement).
    # ------------------------------------------------------------------
    def _is_siege_unit(self, unit_key):
        """True when ``unit_key`` is a siege weapon.

        A unit is siege when its Attila class is 'art_siege' OR its unit
        category is 'artillery'. Such units are excluded from title XMLs.
        """
        if not unit_key:
            return False
        unit_to_class_map = self.unit_data.get('unit_to_class_map') or {}
        if unit_to_class_map.get(unit_key) == 'art_siege':
            return True
        unit_categories = self.unit_data.get('unit_categories') or {}
        return unit_categories.get(unit_key) == 'artillery'

    def _is_siege_maa_type(self, maa_type):
        """True when a CK3 MAA type maps to siege units.

        A type is siege when its internal CK3 type is 'siege_weapon' OR its
        expected Attila classes include 'art_siege'.
        """
        if not maa_type:
            return False
        maa_defs = self.unit_data.get('ck3_maa_definitions') or {}
        if maa_defs.get(maa_type) == 'siege_weapon':
            return True
        expected = mappings.CK3_TYPE_TO_ATTILA_CLASS.get(maa_type) or []
        return 'art_siege' in expected
    def _build_slot_skeleton(self, title_key):
        """Returns the ordered list of slot dicts for a title Faction entry.

        Same shape the LLM batch builder consumes (id/tag/rank/level/description).
        """
        slots = []
        for rank in _DEFAULT_GENERAL_RANKS:
            slots.append({'slot_id': f'General|{rank}|', 'tag_name': 'General',
                          'rank': rank, 'description': f'General (Rank {rank})'})
        for rank in _DEFAULT_KNIGHT_RANKS:
            slots.append({'slot_id': f'Knights|{rank}|', 'tag_name': 'Knights',
                          'rank': rank, 'description': f'Knights (Rank {rank})'})
        maa_defs = self.unit_data.get('ck3_maa_definitions') or {}
        # Siege MAA types are excluded BEFORE the cap slice so the slot
        # budget is spent on non-siege types only.
        maa_types = sorted(t for t in maa_defs.keys()
                           if not self._is_siege_maa_type(t))[:_MAX_MAA_PER_TITLE]
        for maa_type in maa_types:
            slots.append({'slot_id': f'MenAtArm|{maa_type}|', 'tag_name': 'MenAtArm',
                          'maa_type': maa_type, 'description': f'MenAtArm: {maa_type}'})
        return slots

    def _candidate_pool_for_slot(self, slot, working_pool):
        """Narrows the working pool for a single slot by class/category heuristics."""
        unit_to_class_map = self.unit_data.get('unit_to_class_map') or {}
        unit_to_tier_map = self.unit_data.get('unit_to_tier_map') or {}
        tag = slot['tag_name']
        if tag == 'General':
            pool = {u for u in working_pool if unit_to_class_map.get(u) == 'com'}
            return pool or working_pool
        if tag == 'Knights':
            pool = {u for u in working_pool if (unit_to_class_map.get(u) or '').startswith('cav_')}
            return pool or working_pool
        if tag == 'MenAtArm':
            maa_type = slot.get('maa_type')
            expected = mappings.CK3_TYPE_TO_ATTILA_CLASS.get(maa_type, [])
            if expected:
                pool = {u for u in working_pool if unit_to_class_map.get(u) in expected}
                if pool:
                    return pool
            # Class-less fallback: match by tier presence so output stays valid.
            return working_pool
        return working_pool

    def _build_title_batch_request(self, title_key, slots, working_pool):
        """Builds one title's LLM batch request (O1: title-prefixed slot ids).

        Returns ``(request, validation_pool)`` or ``(None, set())`` when the
        title has no candidate units at all. Slot ids are prefixed with the
        title key so several titles can share one LLM call without colliding.
        """
        candidate_pools = {}
        validation_pool = set()
        prefixed_slots = []
        for slot in slots:
            pool = self._candidate_pool_for_slot(slot, working_pool)
            # Siege units are excluded from candidate pools (handled by the
            # faction processing pipeline instead).
            pool = {u for u in pool if not self._is_siege_unit(u)}
            if not pool:
                continue
            slot_id = f"{title_key}|{slot['slot_id']}"
            prefixed_slot = dict(slot)
            prefixed_slot['slot_id'] = slot_id
            prefixed_slots.append(prefixed_slot)
            # O8: cap per-slot candidate pool rendering at the top-30 by
            # tier/quality (was: up to 100+ units per pool, which bloated the
            # prompt and slowed generation). The validation pool keeps the
            # FULL pool so the LLM's chosen unit is never dropped as invalid.
            tier_map = self.unit_data.get('unit_to_tier_map') or {}
            ranked = sorted(
                pool,
                key=lambda u: (-int(tier_map.get(u, 0) or 0), u))
            candidate_pools[slot_id] = ranked[:_TITLE_CANDIDATE_POOL_CAP]
            validation_pool.update(pool)
        if not validation_pool:
            return None, set()

        request = {
            'id': f"title|{title_key}|elites_maa",
            'faction': format_title_name(title_key),
            'subculture': None,
            'heritage': None,
            'batch_type': 'title',
            'slots': prefixed_slots,
            'candidate_pools': candidate_pools,
            'validation_pool': sorted(validation_pool),
        }
        request['cache_key'] = self.llm_helper.get_request_hash_id(request)
        return request, validation_pool

    async def run_llm_unit_assignment(self, title_key, slots, working_pool):
        """Assigns units for a title via the LLM batch-unit-assignment path.

        Builds the same request shape as llm_orchestrator._build_batch_request_object
        so caching, retry, and the Laya gates all apply unchanged. Returns
        {slot_id: unit_key or None}.
        """
        request, validation_pool = self._build_title_batch_request(
            title_key, slots, working_pool)
        if request is None:
            return {}

        _, result = await self.llm_helper.get_batch_unit_assignment(
            request, self.time_period_context, self.mod_context)
        assignments = (result or {}).get('assignments') or {}
        # Validate against the validation pool; drop anything out-of-pool.
        clean = {}
        for slot in slots:
            key = assignments.get(f"{title_key}|{slot['slot_id']}")
            if key and key in validation_pool:
                clean[slot['slot_id']] = key
        return clean

    async def run_llm_unit_assignment_batch(self, title_keys, slots_by_title,
                                            pools_by_title):
        """O1: assigns units for SEVERAL titles in ONE LLM call.

        Bundles ``title_keys`` into a single ``get_batch_unit_assignment``
        request whose slot ids are title-prefixed (``{title_key}|General|1|``),
        with merged candidate pools and a merged validation pool. The existing
        prompt builder, validation, caching, and Laya gates all support this
        unchanged, so call count drops by the batch size (5-10x).

        Returns ``{title_key: {slot_id: unit_key or None}}``. Titles whose
        request could not be built (empty pools) are omitted; the caller falls
        back to their procedural result.
        """
        if not title_keys:
            return {}
        merged_slots = []
        merged_pools = {}
        validation_pool = set()
        per_title_pools = {}
        for key in title_keys:
            request, pool = self._build_title_batch_request(
                key, slots_by_title[key], pools_by_title[key])
            if request is None:
                continue
            merged_slots.extend(request['slots'])
            merged_pools.update(request['candidate_pools'])
            validation_pool.update(pool)
            per_title_pools[key] = pool
        if not merged_slots:
            return {}

        batch_request = {
            'id': f"title_batch|{len(title_keys)}|{title_keys[0]}",
            'faction': ' + '.join(format_title_name(k) for k in title_keys[:3])
                       + (' ...' if len(title_keys) > 3 else ''),
            'subculture': None,
            'heritage': None,
            'batch_type': 'title',
            'slots': merged_slots,
            'candidate_pools': merged_pools,
            'validation_pool': sorted(validation_pool),
        }
        batch_request['cache_key'] = self.llm_helper.get_request_hash_id(batch_request)
        _, result = await self.llm_helper.get_batch_unit_assignment(
            batch_request, self.time_period_context, self.mod_context)
        assignments = (result or {}).get('assignments') or {}

        out = {}
        for key in title_keys:
            if key not in per_title_pools:
                continue
            pool = per_title_pools[key]
            clean = {}
            for slot in slots_by_title[key]:
                unit = assignments.get(f"{key}|{slot['slot_id']}")
                if unit and unit in pool:
                    clean[slot['slot_id']] = unit
            out[key] = clean
        return out

    def run_procedural_fill_in(self, title_key, slots, working_pool):
        """Fills a title's unit slots procedurally via unit_selector/unit_management.

        Always produces a schema-valid result (falls back to global pool).
        Returns {slot_id: unit_key or None}.
        """
        unit_to_class_map = self.unit_data.get('unit_to_class_map') or {}
        unit_to_tier_map = self.unit_data.get('unit_to_tier_map') or {}
        unit_to_training = self.unit_data.get('unit_to_training_level') or {}
        unit_categories = self.unit_data.get('unit_categories') or {}
        general_units = self.unit_data.get('general_units') or set()
        categorized = self.unit_data.get('categorized_units') or {}
        unit_stats = self.unit_data.get('unit_stats_map') or {}
        all_units = self._get_all_units()
        used = set()
        out = {}
        for slot in slots:
            tag = slot['tag_name']
            pool = self._candidate_pool_for_slot(slot, working_pool) - used
            if tag == 'MenAtArm':
                # Siege units are excluded from candidate pools (handled by
                # the faction processing pipeline instead).
                pool = {u for u in pool if not self._is_siege_unit(u)}
            key = None
            if tag == 'General':
                cand = unit_management._get_candidate_pool_for_tag(
                    'General', working_pool, general_units, categorized,
                    unit_categories, unit_to_training, unit_to_class_map)
                # Siege units are excluded from candidate pools (handled by
                # the faction processing pipeline instead).
                cand = [u for u in cand if not self._is_siege_unit(u)
                        and u not in used]
                if cand:
                    key = unit_selector.select_best_unit_from_pool(
                        cand, rank=slot.get('rank', '1'), unit_stats_map=unit_stats)
            elif tag == 'Knights':
                cand = unit_management._get_candidate_pool_for_tag(
                    'Knights', working_pool, general_units, categorized,
                    unit_categories, unit_to_training, unit_to_class_map)
                # Siege units are excluded from candidate pools (handled by
                # the faction processing pipeline instead).
                cand = [u for u in cand if not self._is_siege_unit(u)
                        and u not in used]
                if cand:
                    key = unit_selector.select_best_unit_from_pool(
                        cand, rank=slot.get('rank', '1'), unit_stats_map=unit_stats)
            else:  # MenAtArm
                if pool:
                    key = unit_selector.select_best_unit_by_tier(pool, unit_to_tier_map)
            if not key:
                # Global fallback so output is always schema-valid.
                fallback_pool = all_units - used
                if tag == 'MenAtArm':
                    # Siege units are excluded from the fallback pool too.
                    fallback_pool = {u for u in fallback_pool
                                     if not self._is_siege_unit(u)}
                key = unit_selector.select_global_fallback_unit(
                    format_title_name(title_key), tag, fallback_pool,
                    unit_to_training, unit_categories, unit_to_class_map,
                    self.unit_data.get('ck3_maa_definitions') or {},
                    maa_type=slot.get('maa_type'))
            out[slot['slot_id']] = key
            if key:
                used.add(key)
        return out

    def merge_unit_assignments(self, llm_result, proc_result):
        """Merges LLM and procedural assignments. LLM wins per slot; procedural fills."""
        merged = dict(proc_result)
        for slot_id, key in (llm_result or {}).items():
            if key:
                merged[slot_id] = key
        return merged

    def _global_pool(self):
        """O10: returns the memoized (all_units - excluded) set."""
        if self._global_pool_minus_excluded is None:
            excluded = self.faction_data.get('excluded_units_set') or set()
            self._global_pool_minus_excluded = self._get_all_units() - excluded
        return self._global_pool_minus_excluded

    def _resolve_title_pool(self, title_key):
        """Resolves the cultural unit pool for a title key (O10: memoized).

        Walks the faction/culture maps to find the most culturally relevant
        pool for the title, falling to the precomputed global pool when
        nothing matches. Results are cached per title_key for the run.
        """
        cached = self._title_pool_cache.get(title_key)
        if cached is not None:
            return cached
        screen_to_key = self.faction_data.get('screen_name_to_faction_key_map') or {}
        key_to_units = self.faction_data.get('faction_key_to_units_map') or {}
        culture_to_factions = self.faction_data.get('culture_to_factions_map') or {}

        def _pool_for_screen(screen_name):
            fkey = shared_utils.resolve_faction_key(screen_name, screen_to_key)
            if fkey and fkey in key_to_units:
                return set(key_to_units[fkey])
            return set()

        pool = set()
        # 1. Try the title name itself as a faction screen name (e.g. "France").
        display = format_title_name(title_key)
        for candidate in (display, display.split(' of ', 1)[-1] if ' of ' in display else display):
            pool = _pool_for_screen(candidate)
            if pool:
                break
        # 2. Try culture name mapping (title_key -> culture -> faction).
        if not pool:
            bare = title_key[2:] if len(title_key) > 2 else title_key
            for culture_name, factions in culture_to_factions.items():
                if bare and (bare in culture_name or culture_name in bare):
                    merged = set()
                    for fname in factions:
                        merged |= _pool_for_screen(fname)
                    if merged:
                        pool = merged
                        break
        # 3. Global pool fallback (O10: shared precomputed set, no copy).
        if not pool:
            pool = self._global_pool()
        self._title_pool_cache[title_key] = pool
        return pool

    def _pool_is_weak(self, title_key, working_pool):
        """O6: True when a title's cultural pool is thin or fell back globally.

        A pool is 'weak' when it IS the global fallback pool (no cultural
        match was found) or when it is smaller than the minimum roster a
        title needs (General + Knights + MAA slots). Used by the
        'weak-pools' LLM mode to skip LLM calls for titles with strong
        cultural pools.
        """
        if not working_pool:
            return True
        if working_pool is self._global_pool():
            return True  # identity check: fell back to the global pool
        min_needed = 2 + 1 + min(_MAX_MAA_PER_TITLE,
                                 len(self.unit_data.get('ck3_maa_definitions') or {}))
        return len(working_pool) < min_needed

    async def run_unit_assignment(self, new_entries):
        """Runs unit assignment for all NEW title entries (O1/O2/O6/O7/O9).

        new_entries: {kind: [(title_key, name), ...]} from merge_titles.
        Returns {title_key: {slot_id: unit_key or None}}.

        O1: titles are bundled N-per-LLM-call (llm_title_batch_size).
        O2: a single worker pool (one gather + semaphore) replaces the old
            wave-barrier loop, so stragglers never block the pipeline.
        O6: 'weak-pools' mode sends only weak-pool titles to the LLM.
        O7: kingdoms/empires get per-title LLM treatment (batch size 1).
        O9: procedural fill runs only when the LLM left slots null (or the
            LLM is disabled/failed), instead of always running first.
        """
        titles_by_kind = {}
        for kind in _OUTPUT_KINDS:
            for key, _name in (new_entries.get(kind) or []):
                titles_by_kind.setdefault(kind, []).append(key)
        all_titles = [k for keys in titles_by_kind.values() for k in keys]
        if not all_titles:
            return {}

        results = {}
        # O2: one semaphore over ALL titles (no wave barriers).
        sem = asyncio.Semaphore(8)

        async def _assign_group(group_keys, batch_size):
            """Assigns one group of titles, bundling batch_size per LLM call."""
            # Precompute slots/pools once per title (O10 memoized pools).
            slots_by_title = {k: self._build_slot_skeleton(k) for k in group_keys}
            pools_by_title = {k: self._resolve_title_pool(k) for k in group_keys}

            # O6: decide which titles go to the LLM at all. 'off' mode skips
            # the LLM entirely even when a helper is present (procedural only).
            if self.use_llm and self.title_llm_mode == 'weak-pools':
                llm_keys = [k for k in group_keys
                            if self._pool_is_weak(k, pools_by_title[k])]
            elif self.use_llm and self.title_llm_mode == 'off':
                llm_keys = []
            else:
                llm_keys = list(group_keys) if self.use_llm else []
            llm_key_set = set(llm_keys)

            async def _one(key):
                """Procedural-only path (LLM off, weak-pool skip, or failure)."""
                async with sem:
                    results[key] = self.run_procedural_fill_in(
                        key, slots_by_title[key], pools_by_title[key])

            async def _llm_one(key):
                """O7/O9: per-title LLM treatment (kingdoms/empires, batch 1)."""
                async with sem:
                    try:
                        llm = await self.run_llm_unit_assignment(
                            key, slots_by_title[key], pools_by_title[key])
                    except Exception as exc:
                        print(f"  -> WARNING: LLM title assignment failed for "
                              f"'{key}': {exc}. Using procedural result.")
                        llm = {}
                    # O9: procedural fill only for slots the LLM left null.
                    if len(llm) < len(slots_by_title[key]):
                        proc = self.run_procedural_fill_in(
                            key, slots_by_title[key], pools_by_title[key])
                    else:
                        proc = {}
                    results[key] = self.merge_unit_assignments(llm, proc)

            async def _llm_group(keys):
                """O1: one LLM call for up to batch_size titles."""
                async with sem:
                    try:
                        llm_by_title = await self.run_llm_unit_assignment_batch(
                            keys, slots_by_title, pools_by_title)
                    except Exception as exc:
                        print(f"  -> WARNING: LLM title batch assignment failed "
                              f"({len(keys)} titles): {exc}. Using procedural results.")
                        llm_by_title = {}
                    for key in keys:
                        llm = llm_by_title.get(key) or {}
                        # O9: procedural fill only for slots the LLM left null.
                        if len(llm) < len(slots_by_title[key]):
                            proc = self.run_procedural_fill_in(
                                key, slots_by_title[key], pools_by_title[key])
                        else:
                            proc = {}
                        results[key] = self.merge_unit_assignments(llm, proc)

            # O2: single gather over all work items; the semaphore bounds
            # concurrency so stragglers never block other titles.
            tasks = []
            i = 0
            while i < len(llm_keys):
                chunk = llm_keys[i:i + batch_size]
                if batch_size <= 1:
                    tasks.extend(_llm_one(k) for k in chunk)
                else:
                    tasks.append(_llm_group(chunk))
                i += batch_size
            tasks.extend(_one(k) for k in group_keys if k not in llm_key_set)
            if tasks:
                await asyncio.gather(*tasks)

        # O7: tier-differentiated batching — counties/duchies bundle N titles
        # per call; kingdoms/empires are few and profound, so they get
        # per-title LLM treatment.
        for kind in _OUTPUT_KINDS:
            keys = titles_by_kind.get(kind)
            if not keys:
                continue
            await _assign_group(keys, self._tier_llm_batch_size.get(kind,
                                                                 self.llm_title_batch_size))
        return results

    # ------------------------------------------------------------------
    # Influence filtering (plan: top-10% title coverage, §9.5-§9.8)
    # ------------------------------------------------------------------

    def _title_research_item(self, title_key, kind, pdx_fields):
        """Builds one shortlist item dict for the LLM research pass."""
        fields = pdx_fields.get(title_key) or {}
        return {
            'title_key': title_key,
            'tier': kind[:-1] if kind.endswith('s') else kind,
            'name': format_title_name(title_key),
            'capital': bool(fields.get('capital')),
            'ai_priority': fields.get('ai_priority'),
            'descendants': fields.get('descendants') or 0,
        }

    def _tier_cutoff_scores(self, new_entries, backfill_entries, influence_scores):
        """O4/O5: per-tier selection cutoff scores (heuristic, pre-research).

        Returns ``{kind: cutoff_score}`` where the cutoff is the score of the
        last title top-N selection would keep for that tier. Used by
        ``_build_research_shortlist`` (O4 band research) and
        ``run_llm_title_influence_pass`` (O5 two-stage tool research).
        """
        cfg = self.title_influence or {}
        coverage = max(1, min(99, int(cfg.get('coverage', 10) or 10)))
        cutoffs = {}
        for kind in _OUTPUT_KINDS:
            keys = {key for key, _name in (new_entries.get(kind) or [])}
            keys |= {key for key, _name in (backfill_entries.get(kind) or [])}
            if not keys:
                continue
            ordered = sorted(keys, key=lambda k: (-int(influence_scores.get(k, 0)), k))
            n_select = max(1, math.ceil(coverage / 100.0 * len(ordered)))
            cutoffs[kind] = int(influence_scores.get(ordered[min(n_select, len(ordered)) - 1], 0))
        return cutoffs

    def _build_research_shortlist(self, new_entries, backfill_entries, pdx_fields, influence_scores):
        """Stage B (plan §5): per-tier research shortlist bounding LLM volume.

        Per tier: top ``ceil(3x coverage, floor 20)`` titles by heuristic
        score, plus the force-include set (capital-bearing +
        ai_primary_priority titles). Titles outside the shortlist keep their
        heuristic scores.

        O3: the shortlist is capped at ``shortlist_cap`` (default 300) per
        tier, and the force-include set is capped at the top-K
        (``2 x coverage``) capital/ai_priority titles by heuristic score, so
        research volume stays in the hundreds instead of the thousands.

        O4: band research — only titles within ``band`` points of the
        selection cutoff are researched. Titles decisively above the cutoff
        (margin > band) or decisively below it keep their heuristic scores,
        which produces identical selection outcomes for decisive titles
        while cutting LLM volume 5-10x.
        """
        cfg = self.title_influence or {}
        coverage = max(1, min(99, int(cfg.get('coverage', 10) or 10)))
        # Defaults only when the key is ABSENT (None), never on falsy 0:
        # band=0 is the documented "disable banding" value.
        shortlist_cap = cfg.get('shortlist_cap')
        shortlist_cap = 300 if shortlist_cap is None else max(1, int(shortlist_cap))
        band = cfg.get('band')
        band = 10 if band is None else max(0, int(band))
        shortlist = []
        seen = set()
        for kind in _OUTPUT_KINDS:
            keys = {key for key, _name in (new_entries.get(kind) or [])}
            keys |= {key for key, _name in (backfill_entries.get(kind) or [])}
            if not keys:
                continue
            ordered = sorted(keys, key=lambda k: (-int(influence_scores.get(k, 0)), k))
            tier_total = len(ordered)
            # Selection cutoff: the score of the last title that top-N would
            # keep. Used by O4 to decide which titles are "swing" titles.
            n_select = max(1, math.ceil(coverage / 100.0 * tier_total))
            cutoff_score = int(influence_scores.get(ordered[min(n_select, tier_total) - 1], 0))

            shortlist_size = max(20, math.ceil(3 * coverage / 100.0 * len(ordered)))
            # O3: hard cap on the per-tier shortlist.
            shortlist_size = min(shortlist_size, shortlist_cap)
            for key in ordered[:min(shortlist_size, len(ordered))]:
                if key not in seen:
                    seen.add(key)
                    shortlist.append(self._title_research_item(key, kind, pdx_fields))
            # O3: cap the force-include set at the top-K (2x coverage)
            # capital/ai_priority titles by heuristic score.
            force_cap = max(1, 2 * coverage)
            force_added = 0
            for key in ordered:  # force-include set
                if force_added >= force_cap:
                    break
                fields = pdx_fields.get(key) or {}
                if (fields.get('capital') or fields.get('has_ai_priority')) and key not in seen:
                    seen.add(key)
                    shortlist.append(self._title_research_item(key, kind, pdx_fields))
                    force_added += 1
            # O4: band research. The 3x slice above always researches the
            # top titles (which are decisive INCLUDES). Now add the swing
            # titles just BELOW the cutoff — titles whose heuristic score is
            # within ``band`` points of it — because a single LLM verdict can
            # O3: the hard cap bounds the TOTAL per-tier shortlist. The band
            # pass must respect it — with all-equal scores every title is
            # "in-band", so an uncapped band pass would reintroduce the
            # thousands-of-researches problem O3 exists to prevent.
            if band > 0 and len(shortlist) < shortlist_cap:
                for key in ordered:
                    if len(shortlist) >= shortlist_cap:
                        break
                    if key in seen:
                        continue
                    score = int(influence_scores.get(key, 0))
                    if abs(score - cutoff_score) <= band:
                        seen.add(key)
                        shortlist.append(self._title_research_item(key, kind, pdx_fields))
        return shortlist

    def select_top_titles(self, new_entries, backfill_entries, pdx_fields, influence_scores):
        """Stage E (plan §5): per-tier top-N selection (deterministic).

        Per tier: sort candidates by ``(-influence_score, title_key)`` (stable
        alphabetical tie-break), select ``max(min_floor, ceil(coverage/100 *
        tier_total))`` titles, and always include the force-include set
        (capital-bearing + ai_primary_priority titles) even when outside the
        top-N. Non-selected titles are dropped entirely — they are never
        written to XML; the filter applies to backfill entries too.

        Returns ``(selected_new_entries, selected_backfill_entries)`` with the
        same ``{kind: [(title_key, name), ...]}`` shapes.
        """
        cfg = self.title_influence or {}
        coverage = int(cfg.get('coverage', 10) or 10)
        if coverage >= 100:
            return new_entries, backfill_entries  # no filtering at 100%
        coverage = max(1, min(99, coverage))
        min_floor = max(1, int(cfg.get('min_floor', 1) or 1))
        selected_new = {kind: [] for kind in _OUTPUT_KINDS}
        selected_backfill = {kind: [] for kind in _OUTPUT_KINDS}
        for kind in _OUTPUT_KINDS:
            origin = {}
            for key, name in (new_entries.get(kind) or []):
                origin[key] = ('new', name)
            for key, name in (backfill_entries.get(kind) or []):
                origin.setdefault(key, ('backfill', name))
            if not origin:
                continue
            candidates = sorted(origin.keys(),
                                key=lambda k: (-int(influence_scores.get(k, 0)), k))
            tier_total = len(candidates)
            n = max(min_floor, math.ceil(coverage / 100.0 * tier_total))
            force_include = {
                key for key in candidates
                if (pdx_fields.get(key) or {}).get('capital')
                or (pdx_fields.get(key) or {}).get('has_ai_priority')
            }
            selected = set(candidates[:n]) | force_include
            for key in candidates:
                if key not in selected:
                    continue
                where, name = origin[key]
                if where == 'new':
                    selected_new[kind].append((key, name))
                else:
                    selected_backfill[kind].append((key, name))
            print(f"  -> Title filter [{kind}]: kept {len(selected)}/{tier_total} title(s) "
                  f"(coverage {coverage}%, floor {min_floor}, force-included {len(force_include)}).")
        return selected_new, selected_backfill

    def _write_influence_report(self, pdx_fields, influence_scores):
        """Optional auditability artifact (``--title-influence-report``)."""
        report_path = (self.title_influence or {}).get('report_path')
        if not report_path:
            return
        try:
            report = {
                key: {
                    'influence_score': score,
                    'pdx_fields': pdx_fields.get(key) or {},
                }
                for key, score in sorted(influence_scores.items())
            }
            parent_dir = os.path.dirname(os.path.abspath(report_path))
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, default=str)
            print(f"  -> Title influence report written to '{report_path}'.")
        except OSError as exc:
            print(f"  -> WARNING: could not write title influence report: {exc}")

    async def run_title_generation(self):
        """Orchestrates one full title-generation pass. LLM calls happen only
        in the optional title-influence research pass (mode 'llm'/'auto').

        Returns a summary dict with keys: stock_titles, existing_titles,
        new_titles, valid, errors.
        """
        summary = {
            'stock_titles': 0,
            'existing_titles': 0,
            'new_titles': 0,
            'valid': False,
            'errors': [],
        }
        stock_titles = self.load_stock_titles()
        summary['stock_titles'] = len(stock_titles)
        if not stock_titles:
            summary['errors'].append("No CK3 landed titles could be parsed; title generation skipped.")
            return summary
        existing_names = self.load_existing_titles()
        summary['existing_titles'] = len(existing_names)
        new_entries = self.merge_titles(stock_titles, existing_names)
        # Find existing empty Faction entries (from a previous run whose unit
        # assignment produced nothing) and backfill them with assignments.
        backfill_entries = self.find_empty_faction_entries()
        # --- Influence gate (plan: top-10% title coverage) ---
        # Stage A: heuristic influence score for every candidate (free/fast).
        # Stage B/C: per-tier research shortlist -> optional LLM research pass.
        # Stage D: merge (LLM score overrides heuristic for shortlist titles).
        # Stage E: top-N selection per tier; skipped titles are never written.
        if self.title_influence and not self.title_influence.get('no_filter'):
            try:
                from mapper_tools import llm_orchestrator as _llm_orchestrator
                pdx_fields = parse_landed_titles_fields(self.stock_titles_dir)
                candidate_keys = {key for kind in _OUTPUT_KINDS
                                  for key, _name in (new_entries.get(kind) or [])}
                candidate_keys |= {key for kind in _OUTPUT_KINDS
                                   for key, _name in (backfill_entries.get(kind) or [])}
                influence_scores = {
                    key: calculate_heuristic_title_influence(key, pdx_fields.get(key))
                    for key in candidate_keys
                }
                mode = self.title_influence.get('mode') or 'auto'
                llm_scores = {}
                if self.llm_helper is not None and mode in ('llm', 'auto'):
                    shortlist = self._build_research_shortlist(
                        new_entries, backfill_entries, pdx_fields, influence_scores)
                    if shortlist:
                        try:
                            # O5: two-stage research — pass 1 no-tools for the
                            # whole shortlist, pass 2 with tools only for titles
                            # whose no-tool score falls within the decision band
                            # of this tier's selection cutoff. Pass the minimum
                            # (most conservative) tier cutoff + band.
                            band = max(0, int(self.title_influence.get('band', 10) or 10))
                            cutoffs = self._tier_cutoff_scores(
                                new_entries, backfill_entries, influence_scores)
                            min_cutoff = min(cutoffs.values()) if cutoffs else None
                            llm_scores = await _llm_orchestrator.run_llm_title_influence_pass(
                                self.llm_helper, shortlist, self.time_period_context,
                                self.mod_context,
                                llm_batch_size=self.title_influence.get('batch_size', 20),
                                tools=self.tools, tool_executor=self.tool_executor,
                                band=band, cutoff_score=min_cutoff)
                        except Exception as exc:
                            print(f"  -> WARNING: LLM title influence pass failed: {exc}. "
                                  f"Using heuristic scores (graceful fallback).")
                            llm_scores = {}
                # Stage D merge: LLM verdicts override heuristic scores.
                for key, verdict in (llm_scores or {}).items():
                    if isinstance(verdict, dict) and verdict.get('score') is not None:
                        try:
                            influence_scores[key] = max(0, min(100, int(verdict['score'])))
                        except (TypeError, ValueError):
                            pass
                new_entries, backfill_entries = self.select_top_titles(
                    new_entries, backfill_entries, pdx_fields, influence_scores)
                self._write_influence_report(pdx_fields, influence_scores)
            except Exception as exc:
                print(f"  -> WARNING: title influence filtering failed: {exc}. "
                      f"Generating units for all titles (no filter).")
        # Dual-mode unit assignment: LLM when enabled, procedural otherwise.
        # Runs over NEW titles and empty existing entries.
        assignments = await self.run_unit_assignment(new_entries)
        backfill_assignments = await self.run_unit_assignment(backfill_entries)
        assignments.update(backfill_assignments)
        summary['new_titles'] = self.write_title_xmls(
            new_entries, assignments=assignments, backfill_entries=backfill_entries)
        is_valid, errors = self.validate_output()
        summary['valid'] = is_valid
        summary['errors'] = errors
        print(f"  -> Title generation complete: {summary['stock_titles']} stock title(s), "
              f"{summary['existing_titles']} existing, {summary['new_titles']} newly written, "
              f"schema_valid={summary['valid']}.")
        return summary
