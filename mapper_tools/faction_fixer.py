"""
This script provides functionality to process and fix Total War: Attila faction XML files.
It includes capabilities for:
- Reconciling factions from Crusader Kings 3 culture data.
- Procedurally assigning units to factions based on cultural and thematic relevance.
- Integrating with a Large Language Model (LLM) for intelligent unit assignment and roster review.
- Validating and cleaning the XML structure to ensure schema compliance.
- A robust caching and resumption system to handle interruptions and speed up subsequent runs.
"""
"""
This script provides functionality to process and fix Total War: Attila faction XML files.
It includes capabilities for:
- Reconciling factions from Crusader Kings 3 culture data.
- Procedurally assigning units to factions based on cultural and thematic relevance.
- Integrating with a Large Language Model (LLM) for intelligent unit assignment and roster review.
- Validating and cleaning the XML structure to ensure schema compliance.
- A robust caching and resumption system to handle interruptions and speed up subsequent runs.
"""
"""
This script provides functionality to process and fix Total War: Attila faction XML files.
It includes capabilities for:
- Reconciling factions from Crusader Kings 3 culture data.
- Procedurally assigning units to factions based on cultural and thematic relevance.
- Integrating with a Large Language Model (LLM) for intelligent unit assignment and roster review.
- Validating and cleaning the XML structure to ensure schema compliance.
- A robust caching and resumption system to handle interruptions and speed up subsequent runs.
"""
import os
import argparse
import xml.etree.ElementTree as ET
import random
from collections import defaultdict, Counter
import re
import Levenshtein
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import sys
import datetime
import hashlib
import threading
import copy
import gc
import psutil
import time
import functools
from typing import Optional, Dict, Any

from pydantic import ValidationError

try:
    from lxml import etree as lxml_etree
except ImportError:
    print("Warning: 'lxml' library not found. XML schema validation will be skipped.")
    print("Please install it using 'pip install lxml' for full functionality.")
    lxml_etree = None

from mapper_tools import ck3_to_attila_mappings as mappings
from mapper_tools import faction_json_utils
from mapper_tools import faction_xml_utils
from mapper_tools import llm_orchestrator  # used throughout async_main; kept eager (cheap after lazy litellm)
from mapper_tools import processing_passes
from mapper_tools import shared_utils
from mapper_tools import unit_management
from mapper_tools import unit_selector
from mapper_tools.schemas import Relationship
from mapper_tools.vector_db_factory import VectorDBFactory  # used in populate_vector_db; kept eager (cheap after lazy chromadb)
from mapper_tools.llm_config_schema import FullLLMConfig
import asyncio
# mcp and mcp_manager are only needed when mcp_servers are configured. Import
# them lazily so --no-llm-mode (and runs without MCP config) never pays the
# ~40 MB import cost.
ClientSession = None
StdioServerParameters = None
stdio_client = None
MCPManager = None


def _ensure_mcp_imports():
    global ClientSession, StdioServerParameters, stdio_client, MCPManager
    if MCPManager is not None:
        return
    from mcp import ClientSession as _CS, StdioServerParameters as _SSP
    from mcp.client.stdio import stdio_client as _sc
    from mapper_tools.mcp_manager import MCPManager as _MM
    ClientSession = _CS
    StdioServerParameters = _SSP
    stdio_client = _sc
    MCPManager = _MM
from mapper_tools.llm_config_schema import load_llm_config_file
from mapper_tools.llm_orchestrator import build_tool_schemas
from mapper_tools.shared_utils import build_collection_name, timed_function, RunCacheManager, perf_monitor, MAX_LLM_FAILURES_THRESHOLD
from mapper_tools.progress_bar import ProgressBar
from mapper_tools import reflection_passes
from mapper_tools.title_generator import TitleGenerator, DEFAULT_TITLE_COVERAGE_PERCENT


def optimize_data_structures(data_dict):
    """
    Optimizes data structures for memory efficiency by converting mutable collections
    (lists, sets) into their immutable, more memory-efficient counterparts (tuples, frozensets)
    for data that is read-only after loading.

    Args:
        data_dict (dict): A dictionary containing all the loaded data maps.

    Returns:
        dict: The dictionary with optimized data structures.
    """
    print("\n--- Optimizing In-Memory Data Structures ---")
    optimizations = {
        'culture_factions': frozenset,
        'all_units': frozenset,
        'all_naval_land_units': frozenset,
        'true_naval_units': frozenset,
        'general_units': frozenset,
        'excluded_units_set': frozenset,
        'prefix_excluded_units': frozenset,
        'culture_to_factions_map': lambda d: {k: tuple(v) for k, v in d.items()},
        'faction_key_to_units_map': lambda d: {k: frozenset(v) for k, v in d.items()},
        'subculture_to_factions_map': lambda d: {k: tuple(v) for k, v in d.items()},
        'heritage_to_factions_map': lambda d: {k: tuple(v) for k, v in d.items()},
        'faction_to_culture_list_map': lambda d: {k: tuple(v) for k, v in d.items()},
        'categorized_units': lambda d: {k: tuple(v) for k, v in d.items()},
        # M4-fix (plan jev §20.3): two more read-only-after-load maps. Consumers
        # only iterate these values (verified: no .append/.extend mutation sites).
        'faction_to_heritages_map': lambda d: {k: tuple(v) for k, v in d.items()},
        'land_to_naval_unit_map': lambda d: dict(d),
    }

    optimized_count = 0
    for key, optimizer in optimizations.items():
        if key in data_dict and data_dict[key] is not None:
            original_type = type(data_dict[key])
            data_dict[key] = optimizer(data_dict[key])
            new_type = type(data_dict[key])
            if original_type is not new_type:
                optimized_count += 1

    if optimized_count > 0:
        print(f"  -> Converted {optimized_count} data structures to memory-efficient immutable types.")
    else:
        print("  -> No data structures required optimization.")

    return data_dict



def is_core_factions_file(xml_path: str, root: ET.Element, is_submod_mode: bool) -> bool:
    """
    Determines if the given Factions XML file is a 'core' file.

    A file is considered 'core' if:
    1. Its filename starts with 'OfficialCC_'.
    2. Its filename starts with 'Submod_', has a 'submod_tag', AND is NOT being run in a
       submod-to-main-mod comparison (is_submod_mode is False).

    All other files are considered 'add-on' files.

    Args:
        xml_path (str): The path to the XML file.
        root (ET.Element): The root element of the parsed XML.
        is_submod_mode (bool): True if --factions-xml-path-main-mod is provided.

    Returns:
        bool: True if the file is a core file, False otherwise.
    """
    filename = os.path.basename(xml_path)
    if filename.startswith('OfficialCC_'):
        return True
    # It's a core submod file if it has the tag but is NOT in submod-to-main-mod mode.
    if filename.startswith('Submod_') and 'submod_tag' in root.attrib and not is_submod_mode:
        return True
    # All other cases are considered add-ons or non-core.
    return False

def _parse_and_recover_factions_xml(xml_path: str) -> tuple[ET.ElementTree, ET.Element]:
    """
    Parses a potentially corrupt Factions XML file. It prioritizes the fast 'lxml'
    parser if available, which can recover from common errors like 'junk after document element'.
    If 'lxml' is not available or fails, it falls back to a slower, regex-based
    recovery method using the standard library.

    Args:
        xml_path (str): The file path to the Factions XML file.

    Returns:
        tuple[ET.ElementTree, ET.Element]: A tuple containing the parsed ElementTree
                                           and its root element, using the standard
                                           xml.etree.ElementTree types.

    Raises:
        ET.ParseError or lxml.etree.XMLSyntaxError: If the file is unrecoverable.
    """
    # Prioritize lxml for its speed and robust recovery parser
    if lxml_etree:
        try:
            # Use lxml's recovering parser. It can often handle malformed XML that
            # the standard library's parser cannot.
            parser = lxml_etree.XMLParser(recover=True, encoding='utf-8')
            tree = lxml_etree.parse(xml_path, parser)
            root = tree.getroot()

            # The recovering parser might create a root with siblings. We find the
            # actual <Factions> element to ensure we have the correct root.
            factions_element_list = root.xpath('//Factions')
            if factions_element_list:
                # Convert the cleaned lxml tree back to a standard library ET object
                # to ensure type consistency throughout the rest of the script.
                clean_xml_string = lxml_etree.tostring(factions_element_list[0], encoding='utf-8')
                final_root = ET.fromstring(clean_xml_string)
                return ET.ElementTree(final_root), final_root
            else:
                # If no <Factions> tag is found, something is fundamentally wrong.
                raise lxml_etree.XMLSyntaxError("No <Factions> root element found in recovered XML.", 0, 0, 0)
        except Exception as e:
            print(f"Warning: lxml parsing failed: {e}. Falling back to original regex recovery method.")
            # Fall through to the original logic if lxml fails.

    # Fallback to original regex-based recovery if lxml is not available or failed.
    print("Warning: Using slower, regex-based XML recovery. Install 'lxml' for better performance.")
    try:
        # First, try to parse it normally.
        tree = ET.parse(xml_path)
        return tree, tree.getroot()
    except ET.ParseError as e:
        if "junk after document element" in str(e):
            print(f"Warning: Detected 'junk after document element' in '{xml_path}'. Attempting recovery...")

            with open(xml_path, 'r', encoding='utf-8') as f:
                content = f.read()

            faction_strings = re.findall(r'<Faction\b.*?<\/Faction>', content, re.DOTALL)
            if not faction_strings:
                raise e

            new_root = ET.Element('Factions')
            factions_tag_match = re.search(r'<Factions([^>]*)>', content)
            if factions_tag_match:
                attrs_str = factions_tag_match.group(1)
                attrs = re.findall(r'(\w+)=["\']([^"\']*)["\']', attrs_str)
                for key, value in attrs:
                    new_root.set(key, value)

            for faction_str in faction_strings:
                try:
                    faction_element = ET.fromstring(faction_str.strip())
                    new_root.append(faction_element)
                except ET.ParseError as parse_err:
                    print(f"  -> Warning: Skipping a malformed <Faction> block during recovery: {parse_err}")

            return ET.ElementTree(new_root), new_root
        else:
            # Some other parse error occurred, re-raise it.
            raise e


# --- DELETED: Logging Setup (Moved to shared_utils) ---

def _load_data_in_parallel(tasks_to_run):
    """Helper to run data loading functions in parallel and return their results."""
    results = {}
    with ThreadPoolExecutor() as executor:
        future_to_name = {executor.submit(func, *args): name for name, (func, args) in tasks_to_run.items()}
        for future in as_completed(future_to_name):
            name = future_to_name[future]
            try:
                results[name] = future.result()
                print(f"  -> Loaded {name}")
            except Exception as exc:
                print(f"  -> ERROR loading {name}: {exc}")
                # Re-raise the exception to halt execution if a critical file fails to load
                raise
    return results


@timed_function("update_subcultures_only")
async def update_subcultures_only(factions_xml_path, llm_helper, time_period_context, mod_context, llm_threads, llm_batch_size,
                            faction_to_subculture_map, subculture_to_factions_map, screen_name_to_faction_key_map,
                            no_subculture, most_common_faction_key, faction_key_to_screen_name_map, culture_to_factions_map,
                            faction_to_heritage_map, heritage_to_factions_map, faction_to_heritages_map,
                                  tools, tool_executor):
    """
    Runs only the subculture assignment process, using LLM and procedural fallbacks.
    """
    print(f"\n--- Starting Subculture Update Pass for '{factions_xml_path}' ---")
    total_changes = 0

    try:
        tree, root = _parse_and_recover_factions_xml(factions_xml_path)
    except ET.ParseError as e:
        print(f"Error parsing XML file {factions_xml_path} even after recovery attempt: {e}. Aborting subculture update.")
        raise
    except FileNotFoundError:
        print(f"Error: Factions XML file not found at '{factions_xml_path}'. Aborting subculture update.")
        raise

    # Cache faction elements for single-pass processing
    all_faction_elements = list(root.findall('Faction'))
    faction_by_name_cache = {f.get('name'): f for f in all_faction_elements if f.get('name')}

    async def _recache_factions():
        nonlocal all_faction_elements, faction_by_name_cache
        all_faction_elements = list(root.findall('Faction'))
        faction_by_name_cache = {f.get('name'): f for f in all_faction_elements if f.get('name')}
        print("  -> Faction cache re-populated.")

    llm_subcultures_assigned_count = 0
    if llm_helper and not no_subculture:
        perf_monitor.start_operation("LLM Subculture Assignment")
        llm_subcultures_assigned_count = await llm_orchestrator.run_llm_subculture_pass(
            root, llm_helper, time_period_context, mod_context, llm_threads, llm_batch_size,
            faction_to_subculture_map, subculture_to_factions_map, screen_name_to_faction_key_map,
            all_faction_elements=all_faction_elements, # Pass cached elements
            tools=tools,
            tool_executor=tool_executor
        )
        if llm_subcultures_assigned_count > 0:
            total_changes += llm_subcultures_assigned_count
            print(f"LLM assigned {llm_subcultures_assigned_count} subcultures.")
        perf_monitor.end_operation("LLM Subculture Assignment")

    # Add subculture attributes (this will now act as a fallback for LLM failures)
    perf_monitor.start_operation("Ensure Subculture Attributes")
    subculture_attr_count = faction_xml_utils.ensure_subculture_attributes(
        root, screen_name_to_faction_key_map, faction_to_subculture_map, no_subculture=no_subculture,
        most_common_faction_key=most_common_faction_key, faction_key_to_screen_name_map=faction_key_to_screen_name_map,
        culture_to_factions_map=culture_to_factions_map,
        faction_to_heritage_map=faction_to_heritage_map, heritage_to_factions_map=heritage_to_factions_map,
        faction_to_heritages_map=faction_to_heritages_map,
        all_faction_elements=all_faction_elements # Pass cached elements
    )
    if subculture_attr_count > 0:
        total_changes += subculture_attr_count
        print(f"Procedural fallback assigned/updated {subculture_attr_count} subculture attributes.")
    perf_monitor.end_operation("Ensure Subculture Attributes")

    if total_changes > 0:
        print(f"\nSubculture update pass complete. Applied {total_changes} changes. Saving file...")
        shared_utils.indent_xml(root)

        # Retry logic for file writing to handle PermissionError
        max_io_retries = 5
        for attempt in range(max_io_retries):
            try:
                async with shared_utils.FileLock(factions_xml_path):
                    tree.write(factions_xml_path, encoding='utf-8', xml_declaration=True)
                print(f"Successfully updated '{factions_xml_path}'.")
                break
            except PermissionError as e:
                if attempt < max_io_retries - 1:
                    print(f"  -> WARNING: Permission denied when writing to '{factions_xml_path}'. File might be locked. Retrying in 2 seconds... (Attempt {attempt + 1}/{max_io_retries})")
                    await asyncio.sleep(2)
                else:
                    print(f"  -> ERROR: Failed to write to '{factions_xml_path}' after {max_io_retries} attempts. Please ensure the file is not open in another program.")
                    raise e
    else:
        print("\nSubculture update pass complete. No changes were made.")

    # Print performance summary
    perf_monitor.print_summary()

    return total_changes


def _run_initial_xml_cleaning_pass(root, excluded_units_set, all_units):
    """
    Consolidated pass to perform initial cleaning of the Factions XML.
    Combines multiple cleaning steps into a single loop for performance.
    """
    invalid_maa_removed_count = 0
    duplicate_maa_removed_count = 0
    excluded_keys_removed_count = 0
    stale_keys_removed_count = 0
    porcentage_rename_count = 0

    # Single pass for attribute renaming and key removal on all elements
    for element in root.iter():
        # Rename 'porcentage' to 'percentage'
        if 'porcentage' in element.attrib:
            element.set('percentage', element.attrib['porcentage'])
            del element.attrib['porcentage']
            porcentage_rename_count += 1

        # Remove keys for excluded or stale units
        if 'key' in element.attrib:
            key = element.get('key')
            if excluded_units_set and key in excluded_units_set:
                del element.attrib['key']
                excluded_keys_removed_count += 1
            elif all_units and key not in all_units:
                del element.attrib['key']
                stale_keys_removed_count += 1

    # Single pass over factions for structural cleaning
    for faction in root.findall('Faction'):
        # Remove invalid MenAtArm tags (missing 'type') and handle duplicates with scoring
        maa_tags_by_type = defaultdict(list)

        # First pass: collect all MenAtArm tags and remove those without 'type'
        for maa in list(faction.findall('MenAtArm')):  # Use list() to avoid modification during iteration
            maa_type = maa.get('type')
            if not maa_type:
                faction.remove(maa)
                invalid_maa_removed_count += 1
                continue

            clean_type = maa_type.strip()
            if not clean_type:
                faction.remove(maa)
                invalid_maa_removed_count += 1
                continue

            if clean_type != maa_type:
                maa.set('type', clean_type)

            maa_tags_by_type[clean_type].append(maa)

        # Second pass: handle duplicates by scoring
        for maa_type, maa_tags in maa_tags_by_type.items():
            if len(maa_tags) > 1:
                # Define scoring function for MenAtArm tags
                def score_maa_tag(tag):
                    score = 0
                    if tag.get('key'):  # Prefer tags with a key
                        score += 10
                    if 'max' in tag.attrib:  # Prefer tags with max attribute
                        score += 5
                    # Use number of attributes as tie-breaker
                    score += len(tag.attrib)
                    return score

                # Sort tags by score (descending), with key as secondary criterion for deterministic behavior
                sorted_maa_tags = sorted(
                    maa_tags,
                    key=lambda tag: (-score_maa_tag(tag), tag.get('key', ''))
                )

                # Keep the best tag and remove the rest
                best_tag = sorted_maa_tags[0]
                for tag_to_remove in sorted_maa_tags[1:]:
                    faction.remove(tag_to_remove)
                    duplicate_maa_removed_count += 1

    return (invalid_maa_removed_count, duplicate_maa_removed_count,
            excluded_keys_removed_count, stale_keys_removed_count, porcentage_rename_count)


def _run_attribute_management_pass(root, ck3_maa_definitions, unit_to_class_map, unit_categories, unit_to_num_guns_map, no_siege, all_faction_elements):
    """
    Consolidated pass to manage all unit attributes in a single loop.
    Handles 'max', 'siege', 'siege_engine_per_unit', and 'num_guns'.
    """
    siege_attr_count = 0
    siege_engine_per_unit_attr_count = 0
    num_guns_attr_count = 0
    max_attr_count = 0

    factions_to_iterate = all_faction_elements if all_faction_elements is not None else root.findall('Faction')

    for faction in factions_to_iterate:
        s, se, ng, m = _run_attribute_management_pass_for_faction(
            faction, ck3_maa_definitions, unit_to_class_map, unit_categories, unit_to_num_guns_map, no_siege
        )
        siege_attr_count += s
        siege_engine_per_unit_attr_count += se
        num_guns_attr_count += ng
        max_attr_count += m

    return siege_attr_count, siege_engine_per_unit_attr_count, num_guns_attr_count, max_attr_count

def _run_attribute_management_pass_for_faction(faction_element, ck3_maa_definitions, unit_to_class_map, unit_categories, unit_to_num_guns_map, no_siege):
    """
    Manages all unit attributes for a single faction element.
    Handles 'max', 'siege', 'siege_engine_per_unit', and 'num_guns'.
    Returns counts of changes made.
    """
    siege_attr_count = 0
    siege_engine_per_unit_attr_count = 0
    num_guns_attr_count = 0
    max_attr_count = 0

    for element in faction_element:
        unit_key = element.get('key')

        # --- Universal 'num_guns' management ---
        if unit_key and unit_to_num_guns_map is not None:
            num_guns = unit_to_num_guns_map.get(unit_key, 0)
            if num_guns > 0:
                if element.get('num_guns') != str(num_guns):
                    element.set('num_guns', str(num_guns))
                    num_guns_attr_count += 1
            elif 'num_guns' in element.attrib:
                del element.attrib['num_guns']
                num_guns_attr_count += 1

        # --- Tag-specific attribute management ---
        if element.tag == 'MenAtArm':
            if not unit_key:
                continue

            # Get unit class and category early since they are used in multiple checks
            unit_class = unit_to_class_map.get(unit_key)
            unit_category = unit_categories.get(unit_key)

            # Determine if it's a siege unit
            is_siege = False
            maa_definition_name = element.get('type')
            internal_type = None
            if maa_definition_name:
                internal_type = ck3_maa_definitions.get(maa_definition_name)
                # A unit is a siege weapon if its internal CK3 type is 'siege_weapon'.
                if internal_type == 'siege_weapon':
                    is_siege = True

            # As a fallback, check the Attila unit's class and category.
            if not is_siege:
                if unit_class == 'art_siege' or unit_category == 'artillery':
                    is_siege = True

            # Manage 'siege' attribute
            if not no_siege and is_siege:
                if element.get('siege') != 'true':
                    element.set('siege', 'true')
                    siege_attr_count += 1
            elif 'siege' in element.attrib:
                del element.attrib['siege']
                siege_attr_count += 1

            # Manage 'max' attribute
            if is_siege:
                if 'max' in element.attrib:
                    del element.attrib['max']
                    max_attr_count += 1
            else:  # Not a siege unit, must have 'max'
                max_value = None
                if maa_definition_name:
                    max_value = mappings.CK3_TYPE_TO_ATTILA_MAX_CATEGORY.get(maa_definition_name) or \
                                (internal_type and mappings.CK3_TYPE_TO_ATTILA_MAX_CATEGORY.get(internal_type))
                if not max_value:
                    specific_category = unit_categories.get(unit_key)
                    max_value = mappings.ATTILA_CATEGORY_TO_MAX_VALUE.get(specific_category, "INFANTRY")
                if element.get('max') != max_value:
                    element.set('max', max_value)
                    max_attr_count += 1

            # Manage 'siege_engine_per_unit' attribute
            if unit_class == 'art_siege':
                if element.get('siege_engine_per_unit') != '1':
                    element.set('siege_engine_per_unit', '1')
                    siege_engine_per_unit_attr_count += 1
            elif 'siege_engine_per_unit' in element.attrib:
                del element.attrib['siege_engine_per_unit']
                siege_engine_per_unit_attr_count += 1

        elif element.tag in ['General', 'Knights']:
            # These tags should NOT have siege or max attributes.
            if 'siege' in element.attrib:
                del element.attrib['siege']
                siege_attr_count += 1
            if 'max' in element.attrib:
                del element.attrib['max']
                max_attr_count += 1
            if 'siege_engine_per_unit' in element.attrib:
                del element.attrib['siege_engine_per_unit']
                siege_engine_per_unit_attr_count += 1

        elif element.tag in ['Levies', 'Garrison']:
            if element.get('max') != 'LEVY':
                element.set('max', 'LEVY')
                max_attr_count += 1

    return siege_attr_count, siege_engine_per_unit_attr_count, num_guns_attr_count, max_attr_count


async def populate_vector_db(config, all_units, unit_to_screen_name_map, unit_to_class_map, unit_categories, unit_to_training_level, unit_to_description_map, faction_map, faction_to_subculture_map, faction_to_heritage_map, client=None, llm_cache_tag: Optional[str] = None):
    """
    Populates the configured vector database with documents for factions, units, and their relationships.

    Args:
        config: Full LLM config dictionary containing vector_db_config.
        client: Optional pre-initialized vector DB client. If not provided, one will be created from config.
        llm_cache_tag (str, optional): A unique tag to isolate collections.
    """
    if client is None:
        try:
            config.setdefault('vector_db_config', {})['llm_cache_tag'] = llm_cache_tag
            client = await VectorDBFactory(config)
        except (ValueError, ImportError) as e:
            print(f"Could not initialize vector DB client: {e}. Skipping population.")
            return None

    if not client:
        print("Vector DB client not available. Skipping population.")
        return None

    print("\n--- Populating Vector Store ---")
    print(f"  -> Vector DB backend: {config.get('vector_db_config', {}).get('backend', 'unknown')}")
    print(f"  -> Total units to index: {len(all_units)}")
    print(f"  -> Total factions to index: {len(faction_map)}")

    # --- Create isolated collection names using the cache tag ---
    if not llm_cache_tag:
        print("  -> WARNING: llm_cache_tag not provided. Collections will not be isolated.")
        entities_collection_name = "entities"
        relationships_collection_name = "relationships"
    else:
        safe_tag = "".join(c for c in llm_cache_tag if c.isalnum() or c in ('_', '-')).rstrip()
        entities_collection_name = build_collection_name(safe_tag, "entities")
        relationships_collection_name = build_collection_name(safe_tag, "relationships")

    # Define indexing policy to prevent exceeding the index limit
    entities_indexing_policy = {
        "allow": ["type"]
    }
    print(f"  -> Getting/creating '{entities_collection_name}' collection...")
    entities_collection = client.get_collection(entities_collection_name, indexing_policy=entities_indexing_policy)

    # Force garbage collection to free up memory before proceeding, as this can be a memory-intensive step.
    gc.collect()

    if not entities_collection:
        print(f"  -> ERROR: Could not access vector DB '{entities_collection_name}' collection. Aborting population.")
        return
    print(f"  -> Successfully accessed '{entities_collection_name}' collection.")

    all_documents = []

    # 1. Prepare Unit Documents
    try:
        print("  -> Preparing unit documents...")
        unit_count = 0
        for unit_key in all_units:
            screen_name = unit_to_screen_name_map.get(unit_key, unit_key.replace('_', ' ').title())
            unit_class = unit_to_class_map.get(unit_key, 'unknown class')
            category = unit_categories.get(unit_key, 'unknown category')
            training = unit_to_training_level.get(unit_key, 'unknown training')
            description = unit_to_description_map.get(unit_key, '')
            # If description is empty, create a synthetic one for a richer embedding.
            if not description:
                description = f"A {training} {unit_class} unit in the {category} category, known as {screen_name}."
            content_hash = hashlib.sha256(description.encode()).hexdigest()
            embedding_text = f"{screen_name}: A {training} {unit_class} {category} unit. {description}"
            if not embedding_text.strip():
                print(f"  -> WARNING: Generated empty embedding_text for unit_key '{unit_key}'. Skipping document.")
                continue
            all_documents.append({
                "_id": unit_key, "type": "unit", "name": screen_name, "class": unit_class,
                "category": category, "training": training, "text_to_embed": embedding_text,
                "content_hash": content_hash
            })
            unit_count += 1
            if unit_count % 1000 == 0:
                print(f"    -> Prepared {unit_count}/{len(all_units)} unit documents...")
        print(f"  -> Prepared {unit_count} unit documents.")
    except Exception as e:
        print(f"  -> ERROR: Failed during unit document preparation: {e}")
        return

    # 2. Prepare Faction Documents
    try:
        print("  -> Preparing faction documents...")
        faction_doc_count = 0
        for faction_key, screen_name in faction_map.items():
            subculture = faction_to_subculture_map.get(faction_key, 'unknown subculture')
            heritage = "unknown heritage"
            if faction_to_heritage_map:
                heritage = faction_to_heritage_map.get(faction_key, 'unknown heritage')
            content_hash = hashlib.sha256(f"{screen_name}{subculture}{heritage}".encode()).hexdigest()
            embedding_text = f"{screen_name}: A faction of {subculture} subculture and {heritage} heritage."
            if not embedding_text.strip():
                print(f"  -> WARNING: Generated empty embedding_text for faction_key '{faction_key}' with screen_name '{screen_name}'. Skipping document.")
                continue
            all_documents.append({
                "_id": faction_key, "type": "faction", "name": screen_name, "subculture": subculture,
                "heritage": heritage, "text_to_embed": embedding_text,
                "content_hash": content_hash
            })
            faction_doc_count += 1
        print(f"  -> Prepared {faction_doc_count} faction documents.")
    except Exception as e:
        print(f"  -> ERROR: Failed during faction document preparation: {e}")
        return


    docs_to_upsert = []
    existing_hashes = {}
    for doc in all_documents:
        doc_id = doc['_id']
        new_hash = doc['content_hash']
        if doc_id not in existing_hashes or existing_hashes[doc_id] != new_hash:
            docs_to_upsert.append(doc)

    if not docs_to_upsert:
        print("  -> Vector store is already up-to-date. No documents to insert.")
    else:
        print(f"  -> Identified {len(docs_to_upsert)} new or modified documents to be inserted/updated.")
        BATCH_SIZE = 100
        batches = []
        for i in range(0, len(docs_to_upsert), BATCH_SIZE):
            batch = docs_to_upsert[i:i + BATCH_SIZE]
            start_num = i + 1
            end_num = min(i + BATCH_SIZE, len(docs_to_upsert))
            batches.append((batch, start_num, end_num))

        async def _insert_batch(batch, start_num, end_num):
            try:
                print(f"    -> Inserting batch {start_num}-{end_num} of {len(docs_to_upsert)}...")
                await client.insert_documents(entities_collection, batch)
            except Exception as e:
                if "EOF while parsing" in str(e) or "Error deserializing pickle file" in str(e):
                    print(f"  -> WARNING: Detected a potentially corrupt ChromaDB database during document insertion: {e}")
                    print("  -> SUGGESTION: To fix this, delete the ChromaDB persistence directory (path in your config) and re-run.")
                    # Stop trying to insert more batches
                    return False
                else:
                    print(f"  -> ERROR: Failed to insert batch {start_num}-{end_num}: {e}")
                    return False
            return True

        results = await asyncio.gather(*[_insert_batch(b, s, e) for b, s, e in batches])
        if not all(results):
            print("  -> Some batches failed to insert. Continuing with remaining steps.")

    # 4. Populate Relationships
    try:
        print("  -> Preparing relationships...")
        relationships = []
        heritage_count = 0
        subculture_count = 0
        for faction_key, screen_name in faction_map.items():
            # Relationship: Faction -> HAS_HERITAGE -> Heritage
            heritage = faction_to_heritage_map.get(faction_key)
            if heritage:
                relationships.append(Relationship(
                    source=faction_key,
                    target=heritage,
                    type="HAS_HERITAGE"
                ))
                heritage_count += 1

            # Relationship: Faction -> HAS_SUBCULTURE -> Subculture
            subculture = faction_to_subculture_map.get(faction_key)
            if subculture:
                 relationships.append(Relationship(
                    source=faction_key,
                    target=subculture,
                    type="HAS_SUBCULTURE"
                ))
                 subculture_count += 1

        print(f"  -> Prepared {len(relationships)} relationships ({heritage_count} heritage, {subculture_count} subculture).")

        if relationships:
            relationships_indexing_policy = {
                "allow": ["source", "type"]
            }
            print(f"  -> Getting/creating '{relationships_collection_name}' collection...")
            relationships_collection = client.get_collection(relationships_collection_name, indexing_policy=relationships_indexing_policy)
            if relationships_collection:
                print(f"  -> Inserting {len(relationships)} relationships...")
                try:
                    await client.insert_relationships(relationships_collection, relationships)
                    print("  -> Relationships populated successfully.")
                except Exception as e:
                    if "EOF while parsing" in str(e) or "Error deserializing pickle file" in str(e):
                        print(f"  -> WARNING: Detected a potentially corrupt ChromaDB database during relationship insertion: {e}")
                        print("  -> SUGGESTION: To fix this, delete the ChromaDB persistence directory (path in your config) and re-run.")
                    else:
                        # Re-raise to be caught by the outer block
                        raise
            else:
                print(f"  -> ERROR: Could not access '{relationships_collection_name}' collection.")

    except Exception as e:
        print(f"  -> ERROR: Failed to populate relationships: {e}")

    print("--- Vector DB Population Complete ---")


@timed_function("process_units_xml")
async def process_units_xml(units_xml_path, tree, root, cultures_xml_path, categorized_units, all_units, general_units, unit_categories,
                      mod_context,
                      faction_key_to_screen_name_map, unit_to_faction_key_map,
                      template_faction_unit_pool, culture_factions, tier=None, unit_variant_map=None,
                      unit_to_tier_map=None, variant_to_base_map=None, unit_to_training_level=None,
                      ck3_maa_definitions=None, screen_name_to_faction_key_map=None, faction_key_to_units_map=None, submod_tag=None,
                      excluded_factions=None, unit_to_class_map=None, faction_to_subculture_map=None, subculture_to_factions_map=None,
                      culture_to_factions_map=None, unit_to_description_map=None, unit_stats_map=None,
                      faction_culture_map=None, llm_helper=None, excluded_units_set=None, unit_to_num_guns_map=None, llm_batch_size=50, no_siege=False, no_subculture=False, no_garrison=False, most_common_faction_key=None, main_mod_faction_maa_map=None, llm_threads=1,
                      faction_to_heritage_map=None, heritage_to_factions_map=None, faction_to_heritages_map=None, first_pass_threshold=0.85, is_submod_mode=False, submod_addon_tag=None, faction_to_json_map=None, time_period_context="", force_procedural_recache=False, is_core_file=True, faction_elite_units=None, factions_in_main_mod=None,
                      faction_to_culture_list_map=None, naval=False, all_naval_land_units=None, land_to_naval_unit_map=None, naval_unit_details_map=None, true_naval_units=None, prefix_excluded_units=None, unit_to_screen_name_map=None, llm_config=None, astradb_client=None, faction_to_prefix_map=None, classification_map=None, llm_cache_tag: Optional[str] = None, tools=None, tool_executor=None, run_cache_manager=None, completed_steps=None, faction_pool_cache=None, unit_to_land_unit_map=None):
    """
    Processes a single Attila Factions XML file to fix and update unit entries.
    Accepts a pre-parsed XML tree and root for performance.
    """
    total_changes = 0
    naval_roster_requests = []
    curation_results = {}
    print(f"\nProcessing file: {units_xml_path}")

    completed_steps = completed_steps if completed_steps is not None else []
    faction_pool_cache = faction_pool_cache if faction_pool_cache is not None else {}
    faction_elite_units = faction_elite_units if faction_elite_units is not None else defaultdict(set)

    # Expose the unit->land_unit resolution map to LLM prompt builders.
    if llm_helper:
        llm_helper.unit_to_land_unit_map = unit_to_land_unit_map or {}

    all_faction_elements = list(root.findall('Faction'))
    faction_by_name_cache = {f.get('name'): f for f in all_faction_elements if f.get('name')}

    async def _recache_factions():
        nonlocal all_faction_elements, faction_by_name_cache
        all_faction_elements = list(root.findall('Faction'))
        faction_by_name_cache = {f.get('name'): f for f in all_faction_elements if f.get('name')}
        print("  -> Faction cache re-populated.")

    # NEW: Add submod_tag if provided
    submod_tag_added = False
    if submod_tag:
        if 'submod_tag' not in root.attrib:
            root.set('submod_tag', submod_tag)
            print(f"\nAdded submod_tag='{submod_tag}' to the root <Factions> element.")
            submod_tag_added = True
        else:
            print(f"\nRoot <Factions> element already has submod_tag='{root.get('submod_tag')}'. No change made.")

    # NEW: Add submod_addon_tag if provided
    submod_addon_tag_added = False
    if submod_addon_tag:
        if 'submod_addon_tag' not in root.attrib or root.get('submod_addon_tag') != submod_addon_tag:
            root.set('submod_addon_tag', submod_addon_tag)
            print(f"\nAdded/Updated submod_addon_tag='{submod_addon_tag}' to the root <Factions> element.")
            submod_addon_tag_added = True
        else:
            print(f"\nRoot <Factions> element already has submod_addon_tag='{root.get('submod_addon_tag')}'. No change made.")

    # --- NEW: Consolidated Initial XML Cleaning Pass ---
    print("\nRunning initial XML cleaning and validation pass...")
    (invalid_maa_removed_count, duplicate_maa_removed_count,
     excluded_keys_removed_count, stale_keys_removed_count, porcentage_rename_count) = _run_initial_xml_cleaning_pass(root, excluded_units_set, all_units)

    # NEW: Conditionally remove keys from procedurally-assigned units to force re-evaluation
    procedural_keys_removed_count = 0
    if force_procedural_recache:
        procedural_keys_removed_count = await faction_xml_utils.conditionally_remove_procedural_keys(
            root, llm_helper, tier, faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
            faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
            culture_to_factions_map, excluded_units_set, faction_to_heritage_map, heritage_to_factions_map,
            faction_to_heritages_map, unit_to_class_map,
            time_period_context=time_period_context, mod_context=mod_context, astradb_client=astradb_client,
            unit_to_screen_name_map=unit_to_screen_name_map, unit_to_description_map=unit_to_description_map,
            llm_threads=llm_threads
        )

    # First, validate and fix faction names to correct any fuzzy mismatches.
    # This prevents correct factions from being removed due to minor name differences.
    print("\nValidating and fixing faction names...")
    factions_fixed, faction_name_map = await faction_xml_utils.validate_and_fix_faction_names(
        root, faction_key_to_screen_name_map, screen_name_to_faction_key_map, unit_to_faction_key_map,
        culture_factions, faction_to_heritage_map, faction_to_culture_list_map, llm_helper=llm_helper,
        time_period_context=time_period_context, mod_context=mod_context, llm_threads=llm_threads,
        tools=tools, tool_executor=tool_executor, astradb_client=astradb_client, llm_cache_tag=llm_cache_tag
    )
    if factions_fixed > 0:
        print(f"Corrected {factions_fixed} faction names via matching.")
        await _recache_factions() # Re-cache after potential removals/renames
    else:
        print("All faction names are already valid.")

    # NEW: Merge duplicate factions after name correction
    print("\nMerging duplicate factions...")
    factions_merged = faction_xml_utils.merge_duplicate_factions(root, screen_name_to_faction_key_map)
    if factions_merged > 0:
        print(f"Merged {factions_merged} duplicate factions.")
        await _recache_factions() # Re-cache after merging
    else:
        print("No duplicate factions found.")
    # --- Template Pool Refinement ---
    # Re-verify template pool now that faction names are fixed
    if factions_fixed > 0 or factions_merged > 0:
        most_common_faction_name = shared_utils.get_most_common_faction_from_cultures(cultures_xml_path)
        if most_common_faction_name:
            most_common_faction_key = shared_utils.resolve_faction_key(most_common_faction_name, screen_name_to_faction_key_map)
            template_faction_unit_pool, log_faction_str, _ = await faction_xml_utils.get_cached_faction_working_pool(
                most_common_faction_name, faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
                faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
                culture_to_factions_map, excluded_units_set,
                faction_to_heritage_map, heritage_to_factions_map, faction_to_heritages_map, log_prefix="(Template Refinement)",
                restrict_to_faction_only=False, llm_helper=llm_helper, time_period_context=time_period_context,
                astradb_client=astradb_client, unit_to_screen_name_map=unit_to_screen_name_map,
                unit_to_class_map=unit_to_class_map,
                unit_to_description_map=unit_to_description_map, llm_threads=llm_threads, curation_results=curation_results,
                tools=tools, tool_executor=tool_executor
            )

    # --- Semanatic Faction Matching Pre-pass ---
    print("\n--- Running Semantic Faction Matching Pass ---")
    empty_factions = []
    populated_factions_info = []

    # 1. Identify empty and populated factions with bounded concurrency
    sem_semantic = asyncio.Semaphore(10)
    async def check_semantic_faction(f_name):
        async with sem_semantic:
            working_pool, _, _ = await faction_xml_utils.get_cached_faction_working_pool(
                f_name, faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
                faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
                culture_to_factions_map, excluded_units_set,
                faction_to_heritage_map, heritage_to_factions_map, faction_to_heritages_map,
                log_prefix="(Semantic Check)",
                restrict_to_faction_only=False, llm_helper=llm_helper, time_period_context=time_period_context,
                astradb_client=astradb_client, unit_to_screen_name_map=unit_to_screen_name_map,
                unit_to_class_map=unit_to_class_map,
                unit_to_description_map=unit_to_description_map, llm_threads=llm_threads, curation_results=curation_results
            )

            f_key = shared_utils.resolve_faction_key(f_name, screen_name_to_faction_key_map)
            sub_culture = faction_to_subculture_map.get(f_key)
            f_heritage = faction_to_heritage_map.get(f_name)
            return f_name, sub_culture, f_heritage, bool(working_pool)

    semantic_tasks = [check_semantic_faction(name) for name in culture_factions]
    semantic_results = await asyncio.gather(*semantic_tasks)

    for faction_name, subculture, heritage, has_pool in semantic_results:
        if not has_pool:
            empty_factions.append({
                'name': faction_name,
                'subculture': subculture,
                'heritage': heritage
            })
        else:
            populated_factions_info.append({
                'name': faction_name,
                'subculture': subculture,
                'heritage': heritage
            })

    if empty_factions and populated_factions_info:
            print(f"Found {len(empty_factions)} factions with empty pools. Attempting semantic matching against {len(populated_factions_info)} populated factions.")
            semantic_map = await llm_orchestrator.run_llm_semantic_faction_matching(
                llm_helper, empty_factions, populated_factions_info, time_period_context, mod_context, llm_threads, tools=tools, tool_executor=tool_executor
            )

            # 2. Store matches in cache and clear affected pool caches
            if semantic_map:
                for faction_name, matches in semantic_map.items():
                    faction_pool_cache[f"{faction_name}_semantic_matches"] = matches
                    # Clear the filtered pool cache for this faction to force re-calculation with Tier 5
                    cache_key_prefix = f"{faction_name}|"
                    keys_to_del = [k for k in faction_pool_cache if isinstance(k, str) and (k.startswith(cache_key_prefix) or k == f"{faction_name}_unfiltered_tiered_pools")]
                    for k in keys_to_del:
                        del faction_pool_cache[k]

                print(f"Successfully applied semantic matches for {len(semantic_map)} factions.")
    else:
        print("No factions require semantic matching or no populated factions available as targets.")

    # NEW: Remove explicitly excluded factions
    removed_excluded_factions_count = 0
    if excluded_factions:
        removed_excluded_factions_count = faction_xml_utils.remove_excluded_factions(root, excluded_factions, screen_name_to_faction_key_map, all_faction_elements)
        if removed_excluded_factions_count > 0:
            await _recache_factions() # Re-cache after removals

    # NEW: Prune factions not in Cultures.xml (NOW runs after name correction)
    factions_removed_count = faction_xml_utils.remove_factions_not_in_cultures(root, culture_factions, screen_name_to_faction_key_map, all_faction_elements)
    if factions_removed_count > 0:
        await _recache_factions() # Re-cache after removals

    # NEW: Prune factions present in main mod that have no new MenAtArm types
    factions_removed_from_main_mod, removed_faction_names_for_sync = 0, set()
    if is_submod_mode:
        factions_removed_from_main_mod, removed_faction_names_for_sync = faction_xml_utils.remove_factions_in_main_mod(root, main_mod_faction_maa_map, all_faction_elements)
        if factions_removed_from_main_mod > 0:
            await _recache_factions() # Re-cache after removals

    default_created = faction_xml_utils.create_default_faction_if_missing(root, categorized_units, unit_categories, general_units, template_faction_unit_pool, all_units, tier, unit_variant_map, unit_to_tier_map, variant_to_base_map, ck3_maa_definitions, unit_to_class_map=unit_to_class_map, unit_to_description_map=unit_to_description_map, unit_stats_map=unit_stats_map, excluded_units_set=excluded_units_set, is_submod_mode=is_submod_mode)
    if default_created > 0:
        await _recache_factions() # Re-cache after addition

    factions_added = faction_xml_utils.sync_factions_from_cultures(root, culture_factions, explicitly_removed_factions=removed_faction_names_for_sync, all_faction_elements=all_faction_elements)
    if factions_added > 0:
        await _recache_factions() # Re-cache after additions

    # NEW: Sync all MenAtArm unit tags from Default to other factions
    # This must happen BEFORE the unit assignment pipeline to ensure all MAA tags exist.
    faction_sync_count = await faction_xml_utils.sync_faction_structure_from_default(root, categorized_units, unit_categories, general_units, template_faction_unit_pool, all_units, tier, unit_variant_map, unit_to_tier_map, variant_to_base_map, ck3_maa_definitions, screen_name_to_faction_key_map, faction_key_to_units_map, unit_to_class_map, faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map, culture_to_factions_map=culture_to_factions_map, unit_to_description_map=unit_to_description_map, unit_stats_map=unit_stats_map, main_mod_faction_maa_map=main_mod_faction_maa_map, excluded_units_set=excluded_units_set, faction_pool_cache=faction_pool_cache, faction_to_heritage_map=faction_to_heritage_map, heritage_to_factions_map=heritage_to_factions_map, faction_to_heritages_map=faction_to_heritages_map, unit_to_training_level=unit_to_training_level, is_core_file=is_core_file, llm_helper=llm_helper, time_period_context=time_period_context, mod_context=mod_context, astradb_client=astradb_client, unit_to_screen_name_map=unit_to_screen_name_map, llm_threads=llm_threads)
    total_changes += faction_sync_count

    # --- NEW: Ensure required tags exist ---
    print("\nEnsuring required tags exist...")
    added_count = await faction_xml_utils.ensure_required_tags_exist(
        root, faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
        faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
        culture_to_factions_map, excluded_units_set, faction_to_heritage_map,
        heritage_to_factions_map, faction_to_heritages_map,
        general_units, unit_stats_map, unit_categories, unit_to_training_level,
        faction_elite_units, ck3_maa_definitions, unit_to_class_map, unit_to_description_map,
        categorized_units, unit_to_tier_map, all_units, is_core_file=is_core_file,
        faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map,
        unit_to_screen_name_map=unit_to_screen_name_map,
        llm_helper=llm_helper, time_period_context=time_period_context, mod_context=mod_context,
        no_garrison=no_garrison, classification_map=classification_map
    )
    if added_count > 0:
        print(f"Added {added_count} missing required tags.")

    # --- NEW: Validate faction structure ---
    print("\nValidating faction structure...")
    is_valid, validation_errors = faction_xml_utils.validate_faction_structure(root, is_core_file, no_garrison)
    if not is_valid:
        print("\n=== FACTION STRUCTURE VALIDATION FAILED ===")
        for error in validation_errors:
            print(f"  - {error}")
        raise Exception("Faction structure validation failed. Please fix the issues above before continuing.")
    print("Faction structure validation passed.")

    # The global_thematic_map is no longer needed as thematic units are handled
    # within the faction-specific passes.
    global_thematic_map = {}

    # --- Unit Assignment Pipeline ---
    # Process all factions sequentially with procedural passes, collecting all failures
    print("\nRunning sequential procedural passes on all factions...")

    # Initialize counters for procedural passes
    all_procedural_failures = []
    total_procedural_changes = 0

    # Run high-confidence unit pass on all factions
    perf_monitor.start_operation("High Confidence Unit Pass")
    try:
        high_confidence_changes, high_confidence_failures = await processing_passes.run_high_confidence_unit_pass(
            root, tier, unit_variant_map, ck3_maa_definitions, unit_to_class_map, unit_to_description_map,
            screen_name_to_faction_key_map, faction_key_to_units_map, faction_to_subculture_map,
            subculture_to_factions_map, faction_key_to_screen_name_map, culture_to_factions_map,
            faction_culture_map, categorized_units, unit_categories, unit_stats_map, all_units,
            excluded_units_set=excluded_units_set, faction_pool_cache=faction_pool_cache,
            faction_to_heritage_map=faction_to_heritage_map, heritage_to_factions_map=heritage_to_factions_map,
            faction_to_heritages_map=faction_to_heritages_map, first_pass_threshold=first_pass_threshold,
            llm_helper=llm_helper, faction_to_json_map=faction_to_json_map, all_faction_elements=all_faction_elements,
            prefix_excluded_units=prefix_excluded_units, global_thematic_map=global_thematic_map,
            astradb_client=astradb_client, classification_map=classification_map, llm_cache_tag=llm_cache_tag,
            unit_to_screen_name_map=unit_to_screen_name_map,
            tools=tools, tool_executor=tool_executor, curation_results=curation_results
        )
        total_procedural_changes += high_confidence_changes
        all_procedural_failures.extend(high_confidence_failures)
        print(f"  -> High-confidence pass: {high_confidence_changes} changes, {len(high_confidence_failures)} failures")
    except Exception as e:
        print(f"  -> ERROR: Exception during high confidence pass: {e}")
        raise e
    perf_monitor.end_operation("High Confidence Unit Pass")

    # --- NEW: Apply MenAtArm JSON Overrides ---\n    perf_monitor.start_operation("Apply MenAtArm JSON Overrides")\n    try:\n        maa_override_changes = unit_management.manage_men_at_arm_overrides(\n            root,\n            faction_to_json_map,\n            faction_culture_map,\n            all_units,\n            excluded_units_set,\n            all_faction_elements=all_faction_elements\n        )\n        total_procedural_changes += maa_override_changes\n        print(f"  -> MenAtArm JSON override pass: {maa_override_changes} changes.")\n    except Exception as e:\n        print(f"  -> ERROR: Exception during MenAtArm JSON override pass: {e}")\n        raise e\n    perf_monitor.end_operation("Apply MenAtArm JSON Overrides")\n\n    if is_core_file:\n        # Run generals and knights management on all factions\n        perf_monitor.start_operation("Manage Generals and Knights")\n        try:\n            general_knight_changes, general_knight_failures = unit_management.manage_all_generals_and_knights(\n                root, categorized_units, general_units, unit_stats_map, unit_categories,\n                screen_name_to_faction_key_map, faction_key_to_units_map, template_faction_unit_pool,\n                faction_to_subculture_map=faction_to_subculture_map, subculture_to_factions_map=subculture_to_factions_map,\n                faction_key_to_screen_name_map=faction_key_to_screen_name_map, culture_to_factions_map=culture_to_factions_map,\n                tier=tier, unit_to_tier_map=unit_to_tier_map, faction_to_json_map=faction_to_json_map,\n                all_units=all_units, unit_to_training_level=unit_to_training_level, excluded_units_set=excluded_units_set,\n                faction_to_heritage_map=faction_to_heritage_map, heritage_to_factions_map=heritage_to_factions_map,\n                faction_to_heritages_map=faction_to_heritages_map, faction_culture_map=faction_culture_map,\n                is_submod_mode=is_submod_mode, factions_in_main_mod=factions_in_main_mod, all_faction_elements=all_faction_elements,\n                unit_to_class_map=unit_to_class_map,\n                llm_helper=llm_helper, time_period_context=time_period_context,\n                curation_results=curation_results,\n                tools=tools, tool_executor=tool_executor\n            )\n            total_procedural_changes += general_knight_changes\n            all_procedural_failures.extend(general_knight_failures)\n            print(f"  -> Generals/Knights pass: {general_knight_changes} changes, {len(general_knight_failures)} failures")\n        except Exception as e:\n            print(f"  -> ERROR: Exception during generals/knights pass: {e}")\n            raise e\n        perf_monitor.end_operation("Manage Generals and Knights")

    # Run levy structure and percentages on all factions
    perf_monitor.start_operation("Ensure Levy Structure")
    try:
        levy_changes, levy_failures = await processing_passes.ensure_levy_structure_and_percentages(
            root, unit_categories, screen_name_to_faction_key_map, faction_key_to_units_map, template_faction_unit_pool,
            faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map, culture_to_factions_map,
            unit_to_class_map, faction_to_json_map, all_units, unit_to_training_level, tier, faction_elite_units,
            excluded_units_set, faction_pool_cache, faction_to_heritage_map, heritage_to_factions_map,
            faction_to_heritages_map, destructive_on_failure=True, faction_culture_map=faction_culture_map,
            is_submod_mode=is_submod_mode, factions_in_main_mod=factions_in_main_mod, all_faction_elements=all_faction_elements,
            unit_to_tier_map=unit_to_tier_map,
            faction_to_prefix_map=faction_to_prefix_map,
            prefix_excluded_units=prefix_excluded_units,
            astradb_client=astradb_client,
            llm_cache_tag=llm_cache_tag,
            time_period_context=time_period_context,
            llm_helper=llm_helper,
            unit_to_screen_name_map=unit_to_screen_name_map,
            unit_to_description_map=unit_to_description_map,
            curation_results=curation_results,
            tools=tools, tool_executor=tool_executor
        )
        total_procedural_changes += levy_changes
        all_procedural_failures.extend(levy_failures)
        print(f"  -> Levy pass: {levy_changes} changes, {len(levy_failures)} failures")
    except Exception as e:
        print(f"  -> ERROR: Exception during levy pass: {e}")
    perf_monitor.end_operation("Ensure Levy Structure")

    # Run garrison structure on all factions (if not disabled)
    if not no_garrison:
        perf_monitor.start_operation("Ensure Garrison Structure")
        try:
            garrison_changes, garrison_failures = await processing_passes.ensure_garrison_structure(
                root, unit_categories, screen_name_to_faction_key_map, faction_key_to_units_map, template_faction_unit_pool,
                faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map, culture_to_factions_map,
                unit_to_class_map, general_units, unit_to_training_level, tier, unit_to_tier_map, excluded_units_set,
                faction_pool_cache, faction_to_heritage_map, heritage_to_factions_map, faction_to_heritages_map,
                destructive_on_failure=True, faction_to_json_map=faction_to_json_map, all_units=all_units,
                faction_culture_map=faction_culture_map, is_submod_mode=is_submod_mode, factions_in_main_mod=factions_in_main_mod, all_faction_elements=all_faction_elements,
                faction_to_prefix_map=faction_to_prefix_map, astradb_client=astradb_client, llm_cache_tag=llm_cache_tag,
                time_period_context=time_period_context,
                llm_helper=llm_helper,
                unit_to_screen_name_map=unit_to_screen_name_map,
                unit_to_description_map=unit_to_description_map,
                curation_results=curation_results,
                tools=tools, tool_executor=tool_executor
            )
            total_procedural_changes += garrison_changes
            all_procedural_failures.extend(garrison_failures)
            print(f"  -> Garrison pass: {garrison_changes} changes, {len(garrison_failures)} failures")
        except Exception as e:
            print(f"  -> ERROR: Exception during garrison pass: {e}")
            raise e
        perf_monitor.end_operation("Ensure Garrison Structure")

    # Add procedural changes to total
    total_changes += total_procedural_changes
    print(f"\nSequential procedural passes complete: {total_procedural_changes} changes, {len(all_procedural_failures)} total failures")

    # --- LLM Pass (Consolidated requests for all failures) ---
    llm_replacements = 0
    llm_final_failures = []
    if llm_helper and all_procedural_failures and len(all_procedural_failures) < MAX_LLM_FAILURES_THRESHOLD:
        # --- NEW: Split failures for different LLM passes ---
        levy_composition_failures = [f for f in all_procedural_failures if f.get('tag_name') == 'LevyComposition']
        rank_assignment_failures = [f for f in all_procedural_failures if f.get('tag_name') == 'RankAssignment']
        unit_assignment_failures = [f for f in all_procedural_failures if f.get('tag_name') not in ('LevyComposition', 'RankAssignment')]

        # --- NEW: Run Levy Composition Pass ---
        if levy_composition_failures:
            await llm_orchestrator.run_llm_levy_composition_pass(
                llm_helper, levy_composition_failures, time_period_context, mod_context, llm_threads,
                faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
                faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
                culture_to_factions_map, faction_to_heritage_map, heritage_to_factions_map,
                faction_to_heritages_map, unit_to_screen_name_map, unit_to_class_map,
                unit_to_description_map, curation_results=curation_results
            )
            # The results are now in the cache. The low_confidence pass will apply them.

        # --- NEW: Run Rank Assignment Pass (LLM decides the rank for JSON override units) ---
        if rank_assignment_failures:
            perf_monitor.start_operation("LLM Rank Assignment Pass", len(rank_assignment_failures))
            rank_changes = await llm_orchestrator.run_llm_rank_assignment_pass(
                llm_helper, rank_assignment_failures, time_period_context, mod_context, llm_threads,
                tools=tools, tool_executor=tool_executor
            )
            total_changes += rank_changes
            perf_monitor.end_operation("LLM Rank Assignment Pass")

        # --- Run Unit Assignment Pass on the rest ---
        if unit_assignment_failures:
            perf_monitor.start_operation("LLM Unit Assignment Pass", len(unit_assignment_failures))
            llm_replacements, llm_final_failures = await llm_orchestrator.run_llm_unit_assignment_pass(
                llm_helper, unit_assignment_failures, time_period_context, mod_context, llm_threads, llm_batch_size,
                faction_pool_cache, all_units, excluded_units_set, unit_to_tier_map, unit_to_class_map,
                unit_to_description_map, unit_stats_map, screen_name_to_faction_key_map, faction_key_to_units_map,
                faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
                culture_to_factions_map, faction_to_heritage_map, heritage_to_factions_map, faction_to_heritages_map,
                ck3_maa_definitions,
                unit_to_screen_name_map=unit_to_screen_name_map,
                astradb_client=astradb_client,
                faction_to_json_map=faction_to_json_map,
                full_json_map=faction_culture_map,
                faction_to_prefix_map=faction_to_prefix_map,
                llm_cache_tag=llm_cache_tag
            )
            total_changes += llm_replacements
            perf_monitor.end_operation("LLM Unit Assignment Pass")

        # Update failures for the final low-confidence pass
        all_procedural_failures = llm_final_failures + levy_composition_failures

    # --- NEW: Naval Roster LLM Pass ---
    if naval and llm_helper and naval_roster_requests:
        perf_monitor.start_operation("LLM Naval Roster Pass", len(naval_roster_requests))
        naval_roster_llm_changes = await llm_orchestrator.run_llm_naval_roster_pass(
            llm_helper, naval_roster_requests, time_period_context, mod_context, llm_threads, all_units, naval_unit_details_map
        )
        total_changes += naval_roster_llm_changes
        perf_monitor.end_operation("LLM Naval Roster Pass")

    # --- Low-Confidence Procedural Fallback (for LLM failures) ---
    perf_monitor.start_operation("Low-Confidence Procedural Fallback")
    low_confidence_replacements = await processing_passes.run_low_confidence_unit_pass(
        root, all_procedural_failures, ck3_maa_definitions, unit_to_class_map, unit_variant_map, unit_to_description_map,
        categorized_units, unit_categories, unit_stats_map, all_units, excluded_units_set=excluded_units_set,
        faction_to_heritage_map=faction_to_heritage_map, heritage_to_factions_map=heritage_to_factions_map,
        screen_name_to_faction_key_map=screen_name_to_faction_key_map, faction_key_to_units_map=faction_key_to_units_map,
        llm_helper=llm_helper, unit_to_training_level=unit_to_training_level, faction_elite_units=faction_elite_units,
        faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map, faction_pool_cache=faction_pool_cache,
        faction_to_subculture_map=faction_to_subculture_map, subculture_to_factions_map=subculture_to_factions_map,
        faction_key_to_screen_name_map=faction_key_to_screen_name_map, culture_to_factions_map=culture_to_factions_map,
        faction_to_heritages_map=faction_to_heritages_map, all_faction_elements=all_faction_elements,
        prefix_excluded_units=prefix_excluded_units, astradb_client=astradb_client, llm_cache_tag=llm_cache_tag, time_period_context=time_period_context, unit_to_screen_name_map=unit_to_screen_name_map, curation_results=curation_results,
        classification_map=classification_map,
        tools=tools, tool_executor=tool_executor
    )
    total_changes += low_confidence_replacements
    perf_monitor.end_operation("Low-Confidence Procedural Fallback")

    # --- NEW: Remove duplicate keyed units (same key reused in the same rank/level slot) ---
    print("\nRemoving duplicate keyed units (same key for the same General/Knights rank or Garrison level)...")
    keyed_duplicates_removed = faction_xml_utils.remove_duplicate_keyed_units(root)
    total_changes += keyed_duplicates_removed

    # --- NEW: Remove duplicate ranked units (multiple different units sharing the same rank) ---
    ranked_duplicates_removed = faction_xml_utils.remove_duplicate_ranked_units(root)
    total_changes += ranked_duplicates_removed

    # --- Fix Duplicate Units (Moved to run after all assignment passes) ---
    print("\nFixing duplicate levy and garrison units...")
    perf_monitor.start_operation("Fix Duplicate Units")

    # Combine global and prefix exclusions for duplicate fixing
    combined_exclusions_for_duplicates = set(excluded_units_set) if excluded_units_set else set()
    if prefix_excluded_units:
        combined_exclusions_for_duplicates.update(prefix_excluded_units)

    duplicate_levy_changes = await faction_xml_utils.fix_duplicate_levy_units(
        root=root,
        faction_pool_cache=faction_pool_cache,
        screen_name_to_faction_key_map=screen_name_to_faction_key_map,
        faction_key_to_units_map=faction_key_to_units_map,
        faction_to_subculture_map=faction_to_subculture_map,
        subculture_to_factions_map=subculture_to_factions_map,
        faction_key_to_screen_name_map=faction_key_to_screen_name_map,
        culture_to_factions_map=culture_to_factions_map,
        excluded_units_set=excluded_units_set,
        faction_to_heritage_map=faction_to_heritage_map,
        heritage_to_factions_map=heritage_to_factions_map,
        faction_to_heritages_map=faction_to_heritages_map,
        unit_to_training_level=unit_to_training_level,
        unit_categories=unit_categories,
        faction_elite_units=faction_elite_units,
        unit_to_class_map=unit_to_class_map,
        llm_helper=llm_helper,
        time_period_context=time_period_context,
        mod_context=mod_context,
        unit_to_screen_name_map=unit_to_screen_name_map,
        unit_to_description_map=unit_to_description_map,
        curation_results=curation_results,
        all_units=all_units, faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map
    )

    duplicate_garrison_changes = await faction_xml_utils.fix_duplicate_garrison_units(
        root=root,
        faction_pool_cache=faction_pool_cache,
        screen_name_to_faction_key_map=screen_name_to_faction_key_map,
        faction_key_to_units_map=faction_key_to_units_map,
        faction_to_subculture_map=faction_to_subculture_map,
        subculture_to_factions_map=subculture_to_factions_map,
        faction_key_to_screen_name_map=faction_key_to_screen_name_map,
        culture_to_factions_map=culture_to_factions_map,
        excluded_units_set=excluded_units_set,
        faction_to_heritage_map=faction_to_heritage_map,
        heritage_to_factions_map=heritage_to_factions_map,
        faction_to_heritages_map=faction_to_heritages_map,
        unit_categories=unit_categories,
        general_units=general_units,
        unit_to_training_level=unit_to_training_level,
        unit_to_screen_name_map=unit_to_screen_name_map,
        unit_to_class_map=unit_to_class_map,
        unit_to_description_map=unit_to_description_map,
        llm_helper=llm_helper,
        time_period_context=time_period_context,
        mod_context=mod_context,
        curation_results=curation_results,
        all_units=all_units, faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map
    )

    duplicate_changes = duplicate_levy_changes + duplicate_garrison_changes
    total_changes += duplicate_changes
    perf_monitor.end_operation("Fix Duplicate Units")
    if duplicate_changes > 0:
        print(f"  -> Fixed {duplicate_changes} duplicate unit assignments.")

    # --- Naval Processing ---
    naval_roster_requests = [] # Initialize here
    if naval:
        print("\n--- Running Naval Processing Pass ---")
        naval_key_changes, naval_key_failures = processing_passes.manage_naval_keys_pass(
            root, all_faction_elements, land_to_naval_unit_map, all_naval_land_units,
            astradb_client=astradb_client, unit_to_screen_name_map=unit_to_screen_name_map, llm_cache_tag=llm_cache_tag
        )
        total_changes += naval_key_changes
        all_procedural_failures.extend(naval_key_failures)

        naval_roster_changes, naval_roster_requests = processing_passes.manage_naval_rosters_pass(
            root, all_faction_elements, true_naval_units, naval_unit_details_map, faction_pool_cache,
            screen_name_to_faction_key_map, faction_key_to_units_map, faction_to_subculture_map,
            subculture_to_factions_map, faction_key_to_screen_name_map, culture_to_factions_map,
            excluded_units_set, faction_to_heritage_map, heritage_to_factions_map, faction_to_heritages_map,
            unit_to_class_map=unit_to_class_map, unit_to_screen_name_map=unit_to_screen_name_map,
            unit_to_description_map=unit_to_description_map
        )
        total_changes += naval_roster_changes
        # The naval_roster_requests will be handled by a dedicated LLM pass.

    else:
        print("\n--- Running Naval Cleanup Pass ---")
        naval_cleanup_changes = faction_xml_utils.remove_naval_data(root)
        total_changes += naval_cleanup_changes

    # --- Final Attribute Management Pass ---
    print("\nRunning final attribute management pass...")
    perf_monitor.start_operation("Final Attribute Management Pass")
    s, se, ng, m = _run_attribute_management_pass(
        root, ck3_maa_definitions, unit_to_class_map, unit_categories, unit_to_num_guns_map, no_siege, all_faction_elements
    )
    total_changes += s + se + ng + m
    print(f"  -> Applied {s} siege, {se} siege_engine_per_unit, {ng} num_guns, and {m} max attribute changes.")
    perf_monitor.end_operation("Final Attribute Management Pass")

    # --- NEW: Final Cultural Sanity Check ---
    if faction_to_prefix_map and classification_map:
        print("\n--- Running Final Cultural Sanity Check Pass ---")
        perf_monitor.start_operation("Cultural Sanity Check")
        sanity_check_changes = processing_passes.run_cultural_sanity_check_pass(
            root, all_faction_elements, faction_to_prefix_map, classification_map,
            ck3_maa_definitions, unit_to_class_map, unit_categories, all_units, unit_stats_map,
            faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map,
            unit_to_screen_name_map=unit_to_screen_name_map
        )
        total_changes += sanity_check_changes
        perf_monitor.end_operation("Cultural Sanity Check")

    # --- Final XML Output Preparation ---
    # Final validation: Remove keys for any remaining excluded units
    excluded_removed_in_final_check = 0
    if excluded_units_set:
        for faction in root.findall('Faction'):
            for element in list(faction):  # Use list() to avoid modification during iteration
                if element.get('key') in excluded_units_set:
                    if element.tag in ['General', 'Knights', 'Levies', 'Garrison', 'MenAtArm']:
                        del element.attrib['key']
                        excluded_removed_in_final_check += 1
        if excluded_removed_in_final_check > 0:
            total_changes += excluded_removed_in_final_check
            print(f"Final validation: Removed keys for {excluded_removed_in_final_check} excluded units from output.")

    # NEW: Add a final pass to fix any keyless tags created by the above step.
    print("\nRunning final key population pass to ensure XML validity...")
    populated, removed = await faction_xml_utils.populate_or_remove_keyless_tags(
        root, faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
        faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
        culture_to_factions_map, excluded_units_set, faction_to_heritage_map,
        heritage_to_factions_map, faction_to_heritages_map,
        general_units, unit_stats_map, unit_categories, unit_to_training_level,
        faction_elite_units, ck3_maa_definitions, unit_to_class_map, unit_to_description_map,
        categorized_units, unit_to_tier_map, all_units, unit_to_screen_name_map=unit_to_screen_name_map,
        faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map,
        llm_helper=llm_helper, time_period_context=time_period_context, mod_context=mod_context,
        curation_results=curation_results,
        classification_map=classification_map,
        tools=tools, tool_executor=tool_executor
    )
    if populated > 0 or removed > 0:
        total_changes += populated + removed
        print(f"  -> Final key population pass: Populated {populated} keys and removed {removed} un-populatable tags.")

    # Print performance summary
    perf_monitor.print_summary()

    if run_cache_manager and faction_pool_cache:
        await run_cache_manager.save_pool_cache(faction_pool_cache)

    return total_changes, tree, root, faction_pool_cache


@timed_function("format_factions_xml_only")
async def format_factions_xml_only(factions_xml_path, all_units, excluded_units_set, ck3_maa_definitions,
                             unit_to_class_map, unit_categories, unit_to_num_guns_map, no_siege, is_submod_mode: bool, unit_stats_map=None,
                                   no_garrison=False, unit_to_training_level=None,
                                   screen_name_to_faction_key_map=None, faction_to_subculture_map=None,
                                   most_common_faction_key=None, faction_key_to_screen_name_map=None,
                                   culture_to_factions_map=None, faction_to_heritage_map=None,
                                   heritage_to_factions_map=None, faction_to_heritages_map=None,
                                   no_subculture=False, faction_to_json_map=None, faction_culture_map=None,
                                   llm_cache_tag=None, run_id=None):
    """
    Performs a formatting-only pass on the Factions XML.
    This includes cleaning, attribute management, normalization, reordering, and validation.
    """
    print(f"\n--- Starting Formatting-Only Pass for '{factions_xml_path}' ---")
    changes_made = False

    try:
        tree, root = _parse_and_recover_factions_xml(factions_xml_path)
    except ET.ParseError as e:
        print(f"Error parsing XML file {factions_xml_path} even after recovery attempt: {e}. Aborting formatting.")
        raise
    except FileNotFoundError:
        print(f"Error: Factions XML file not found at '{factions_xml_path}'. Aborting formatting.")
        raise

    # Get initial state for change detection
    initial_xml_hash = hashlib.sha256(ET.tostring(root, encoding='utf-8')).hexdigest()

    # --- NEW: Determine if this is a core file and clean if not ---
    is_core_file = is_core_factions_file(factions_xml_path, root, is_submod_mode)
    if not is_core_file:
        print(f"\nIdentified '{os.path.basename(factions_xml_path)}' as an ADD-ON file. Removing non-compliant core tags.")
        removed_core_tags = faction_xml_utils.remove_core_tags_from_addon_file(root)
        if removed_core_tags > 0:
            print(f"  -> Removed {removed_core_tags} non-compliant core unit tags (General, Knights, Levies, Garrison).")

    # --- Run Cleaning and Formatting Passes ---
    print("\nRunning initial XML cleaning pass...")
    perf_monitor.start_operation("Initial XML Cleaning Pass")
    _run_initial_xml_cleaning_pass(root, excluded_units_set, all_units)
    perf_monitor.end_operation("Initial XML Cleaning Pass")

    # Cache faction elements for passes that need them
    all_faction_elements_format = list(root.findall('Faction'))

    print("\nRunning attribute management pass...")
    perf_monitor.start_operation("Attribute Management Pass")
    _run_attribute_management_pass(
        root, ck3_maa_definitions, unit_to_class_map, unit_categories, unit_to_num_guns_map, no_siege, all_faction_elements_format
    )
    perf_monitor.end_operation("Attribute Management Pass")

    print("\nRemoving duplicate ranked units...")
    perf_monitor.start_operation("Remove Duplicate Ranked Units")
    faction_xml_utils.remove_duplicate_ranked_units(root)
    perf_monitor.end_operation("Remove Duplicate Ranked Units")

    # --- Pre-validation Cleanup ---
    print("\nPerforming pre-validation cleanup...")
    perf_monitor.start_operation("Pre-validation Cleanup")

    # Remove unit tags missing required 'key' attribute
    keyless_tags_removed = 0
    unit_tags_to_check = ['General', 'Knights', 'Levies', 'Garrison', 'MenAtArm']
    for faction in root.findall('Faction'):
        for tag_name in unit_tags_to_check:
            for element in list(faction.findall(tag_name)):
                if 'key' not in element.attrib or not element.get('key'):
                    faction.remove(element)
                    keyless_tags_removed += 1
    if keyless_tags_removed > 0:
        print(f"  -> Removed {keyless_tags_removed} unit elements missing the required 'key' attribute.")

    # Remove factions missing required 'name' attribute
    factions_to_remove = [f for f in root.findall('Faction') if 'name' not in f.attrib or not f.get('name')]
    if factions_to_remove:
        print(f"  -> Found and removed {len(factions_to_remove)} <Faction> elements missing the required 'name' attribute.")
        for faction in factions_to_remove:
            root.remove(faction)
    perf_monitor.end_operation("Pre-validation Cleanup")

    # --- Final Normalization Pass ---
    print("\nRunning final normalization pass...")
    perf_monitor.start_operation("Final Normalization Pass")

    # Remove duplicate keyed units (same key reused in the same rank/level slot)
    # before percentages are normalized over the remaining tags.
    faction_xml_utils.remove_duplicate_keyed_units(root)

    # Remove any tags with zero percentage before normalization
    zero_percentage_removals = faction_xml_utils.remove_zero_percentage_tags(root)
    if zero_percentage_removals > 0:
        print(f"  -> Removed {zero_percentage_removals} zero-percentage tags before normalization.")

    # Normalize all levy and garrison percentages to sum to 100%
    normalization_changes = unit_management.normalize_all_levy_percentages(
        root,
        all_faction_elements=all_faction_elements_format,
        unit_stats_map=unit_stats_map,
        unit_to_class_map=unit_to_class_map
    )
    if normalization_changes > 0:
        print(f"  -> Normalized percentages for {normalization_changes} factions.")

    perf_monitor.end_operation("Final Normalization Pass")

    print("\nReorganizing faction children...")
    perf_monitor.start_operation("Reorganize Faction Children")
    faction_xml_utils.reorganize_faction_children(root)
    perf_monitor.end_operation("Reorganize Faction Children")

    print("\nReordering attributes in all tags...")
    perf_monitor.start_operation("Reorder Attributes")
    faction_xml_utils.reorder_attributes_in_all_tags(root)
    perf_monitor.end_operation("Reorder Attributes")

    # Ensure every faction has a subculture attribute (required by schema for main mod files)
    if not no_subculture and screen_name_to_faction_key_map and faction_to_subculture_map:
        subculture_fixes = faction_xml_utils.ensure_subculture_attributes(
            root, screen_name_to_faction_key_map, faction_to_subculture_map, no_subculture,
            most_common_faction_key, faction_key_to_screen_name_map, culture_to_factions_map,
            faction_to_heritage_map, heritage_to_factions_map, faction_to_heritages_map
        )
        if subculture_fixes > 0:
            print(f"  -> Assigned subculture attributes to {subculture_fixes} factions.")

    # --- Validation ---
    print("\nValidating formatted XML against schema...")
    perf_monitor.start_operation("Schema Validation")
    schema_path = shared_utils.detect_factions_schema(os.path.basename(factions_xml_path), root)
    is_valid, error_message = shared_utils.validate_xml_with_schema(root, schema_path)
    if not is_valid:
        print(f"XML VALIDATION FAILED: {error_message}")
        raise Exception("XML validation failed after formatting. Halting execution.")
    print(f"XML validation passed using schema: {schema_path}")
    perf_monitor.end_operation("Schema Validation")

    # --- Save if Changed ---
    final_xml_hash = hashlib.sha256(ET.tostring(root, encoding='utf-8')).hexdigest()
    if final_xml_hash != initial_xml_hash:
        changes_made = True

    if changes_made:
        print(f"\nFormatting complete. Changes detected. Saving file...")
        # --- Final percentage validation and auto-fix ---
        print("\nPerforming final validation of Levy/Garrison percentages...")

        if is_core_file:
            faction_xml_utils.ensure_generals_tags_exist(
                root, all_units=all_units, unit_categories=unit_categories,
                unit_to_class_map=unit_to_class_map,
                faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map
            )
            faction_xml_utils.ensure_knights_tags_exist(
                root, all_units=all_units, unit_categories=unit_categories,
                unit_to_class_map=unit_to_class_map,
                faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map
            )
            faction_xml_utils.ensure_levies_tags_exist(
                root, all_units=all_units, unit_to_training_level=None,
                unit_categories=unit_categories, unit_to_class_map=unit_to_class_map,
                faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map
            )
            if not no_garrison:
                faction_xml_utils.ensure_garrisons_tags_exist(
                    root, all_units=all_units, unit_to_training_level=unit_to_training_level, unit_categories=unit_categories,
                    unit_to_class_map=unit_to_class_map,
                    faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map
                )

        # Final DB integrity repair specifically for ensuring NO invalid keys remain
        invalid_keys = faction_xml_utils.validate_unit_keys_against_db(root, all_units)
        if invalid_keys:
            print(f"\n--- WARNING: Found {len(invalid_keys)} unit keys not present in the Attila DB. Repairing... ---")
            for fname, tag, key in invalid_keys[:10]:
                print(f"  - {fname} <{tag}> key='{key}'")
            faction_xml_utils.repair_invalid_unit_keys(
                root, all_units, unit_to_training_level, unit_categories, unit_to_class_map, ck3_maa_definitions,
                faction_to_json_map=None, faction_culture_map=None
            )
            print(f"  -> Successfully repaired invalid keys.")
            if faction_xml_utils.validate_unit_keys_against_db(root, all_units):
                raise Exception("Unit key DB validation failed even after repair. Halting execution.")
            print("Unit key DB validation passed.")

        percentages_valid, percentage_errors = True, []
        if is_core_file:
            percentages_valid, percentage_errors = faction_xml_utils.validate_levy_garrison_percentages(root)
        if not percentages_valid:
            print("\n--- WARNING: Levy/Garrison Percentage Validation FAILED. Attempting automatic fix... ---")
            for error in percentage_errors:
                print(f"  - {error}")

            print("  -> Re-running percentage normalization...")
            unit_management.normalize_all_levy_percentages(
                root,
                all_faction_elements=all_faction_elements_format,
                unit_stats_map=unit_stats_map,
                unit_to_class_map=unit_to_class_map
            )

            print("  -> Re-validating percentages after fix...")
            percentages_valid, percentage_errors = faction_xml_utils.validate_levy_garrison_percentages(root)
            if not percentages_valid:
                print("\n--- CRITICAL: Automatic fix FAILED. Levy/Garrison Percentage Validation still fails. ---")
                for error in percentage_errors:
                    print(f"  - {error}")
                raise Exception("Percentage validation failed after automatic fix. XML file will not be written to prevent corruption.")
            else:
                print("--- SUCCESS: Automatic fix for percentages was successful. ---")

        print("Levy/Garrison percentage validation passed.")

        # Reorganize and reorder again to handle newly appended tags
        faction_xml_utils.reorganize_faction_children(root)
        faction_xml_utils.reorder_attributes_in_all_tags(root)

        shared_utils.indent_xml(root)
        # --- NEW: Pre-serialization validation ---
        for elem in root.iter():
            for key, value in list(elem.attrib.items()): # Use list() to create a copy for safe iteration
                if value is None:
                    print(f"  -> FIXING: Found attribute '{key}' with None value in tag '{elem.tag}' before formatting save. Removing attribute.")
                    del elem.attrib[key]
        # --- END NEW ---
        # --- Fallback marker report + strip (G4/R1; format-only never runs the round) ---
        # The ensure-*/DB-repair passes above can stamp fallback markers; report them
        # as reviewed:false, then strip so they never reach the saved XML.
        from mapper_tools import fallback_tracking
        if fallback_tracking.has_fallback_markers(root):
            report_path = os.path.join(
                'logs',
                f"fallback_report_{llm_cache_tag or 'notag'}_{run_id or 'unknown'}.json")
            fallback_tracking.write_fallback_report(report_path, [], root)
            stripped = fallback_tracking.strip_fallback_markers(root)
            print(f"  -> Format-only mode: wrote fallback report to '{report_path}' ({stripped} marker(s), all unreviewed) and stripped markers.")

        async with shared_utils.FileLock(factions_xml_path):
            await asyncio.to_thread(tree.write, factions_xml_path, encoding='utf-8', xml_declaration=True)
        print(f"Successfully formatted and saved '{factions_xml_path}'.")
    else:
        print("\nFormatting complete. No changes were made to the XML content.")

    # Print performance summary
    perf_monitor.print_summary()

    return changes_made


async def test_mcp_server(mcp_manager, name):
    """Helper function to test a single MCP server using the MCPManager."""
    print(f"\n[+] Testing Server: {name}")
    try:
        # Get session will automatically connect if not already connected
        session = await mcp_manager.get_session(name)
        result = await session.list_tools()

        if result and result.tools:
            print(f"  -> STATUS: OK")
            print(f"  -> Found {len(result.tools)} tool(s):")
            for tool in result.tools:
                print(f"    - {tool.name}")
        else:
            print(f"  -> STATUS: OK (No tools reported)")
        return True
    except Exception as e:
        print(f"  -> STATUS: FAILED ({e})")
        return False

async def _run_with_cleanup(coro):
    """Runs the coroutine, then drains leftover background tasks (e.g. fire-and-forget
    cache saves) so the event loop shuts down cleanly instead of crashing."""
    try:
        return await coro
    finally:
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]
        if pending:
            done, still_pending = await asyncio.wait(pending, timeout=15)
            for t in still_pending:
                t.cancel()
            if still_pending:
                await asyncio.gather(*still_pending, return_exceptions=True)

def main():
    # This function will now call the async main wrapper
    # All original main() code will be moved to async_main()
    # Windows: force the Proactor loop. main() runs after all imports, so this
    # deterministically wins over any dependency's import-time policy change,
    # and avoids select()'s FD_SETSIZE (512) cap that kills long runs with
    # "ValueError: too many file descriptors in select()".
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
        print("Windows event loop policy: WindowsProactorEventLoopPolicy (avoids select() FD_SETSIZE cap).")
    try:
        asyncio.run(_run_with_cleanup(async_main()))
    except KeyboardInterrupt:
        print("\\nOperation cancelled by user.")
        sys.exit(1)


@timed_function("async_main")
async def async_main():
    """
    Main asynchronous entry point for the faction fixer script.

    This function orchestrates the entire process:
    1. Parses command-line arguments.
    2. Sets up logging and performance monitoring.
    3. Initializes the LLM helper and MCP manager if configured.
    4. Manages run state and checksums for caching and resumption.
    5. Loads all necessary game data from CK3 and Attila directories in parallel.
    6. Executes the main processing pipeline, which includes:
        - Initial XML cleaning and validation.
        - Faction name validation and merging.
        - Procedural and LLM-based unit assignments.
        - Roster review and cleanup.
    7. Saves the final, processed XML file.
    """
    """
    Main asynchronous entry point for the faction fixer script.

    This function orchestrates the entire process:
    1. Parses command-line arguments.
    2. Sets up logging and performance monitoring.
    3. Initializes the LLM helper and MCP manager if configured.
    4. Manages run state and checksums for caching and resumption.
    5. Loads all necessary game data from CK3 and Attila directories in parallel.
    6. Executes the main processing pipeline, which includes:
        - Initial XML cleaning and validation.
        - Faction name validation and merging.
        - Procedural and LLM-based unit assignments.
        - Roster review and cleanup.
    7. Saves the final, processed XML file.
    """
    """
    Main asynchronous entry point for the faction fixer script.

    This function orchestrates the entire process:
    1. Parses command-line arguments.
    2. Sets up logging and performance monitoring.
    3. Initializes the LLM helper and MCP manager if configured.
    4. Manages run state and checksums for caching and resumption.
    5. Loads all necessary game data from CK3 and Attila directories in parallel.
    6. Executes the main processing pipeline, which includes:
        - Initial XML cleaning and validation.
        - Faction name validation and merging.
        - Procedural and LLM-based unit assignments.
        - Roster review and cleanup.
    7. Saves the final, processed XML file.
    """
    llm_config = {}
    mcp_manager = None
    tool_executor = None
    tools = None
    run_cache_manager = None
    astradb_client = None  # qa_tester §20.4: prevent UnboundLocalError in finally block if an exception occurs before vector DB init
    try:
        # ... (argument parsing code is in main, so we'll load config here)

        # --- NEW: Set a fixed seed for reproducibility ---
        random.seed(42)
        print("Set random seed to 42 for reproducibility.")
        parser = argparse.ArgumentParser(description="Intelligently fix and update Attila unit XML files.")
        parser.add_argument("--cultures-xml-path", required=True,
                            help="Path to the target Cultures XML file to be modified.")
        parser.add_argument("--factions-xml-path", required=True,
                            help="Path to the Attila Factions XML file for faction reconciliation.")
        parser.add_argument("--factions-xml-path-main-mod",
                            help="Path to a main mod's Factions XML file to check for existing faction/unit combinations.")
        parser.add_argument("--ck3-common-path", required=True,
                            help="Path to the Crusader Kings III 'common' directory.")
        parser.add_argument("--total-war-data-path", required=True,
                            help="Path to the Total War data directory (e.g., 'debug/919ad/attila/' where db folder and text folder live).")
        parser.add_argument("--total-war-game", required=True,
                            help="Supported total war game (eg. 'attila' 'rome_2')")
        parser.add_argument("--rome-2-db-path",
                            help="Path to the Total War: Rome 2 debug database directory (same table structure as Attila).")
        parser.add_argument("--tier", type=int, help="Specify a unit tier to use (e.g., 1, 2).")
        parser.add_argument("--exclude-factions", nargs='+',
                            help="List of faction screen names to exclude and remove from the Factions XML.")
        parser.add_argument("--exclude-units-file",
                            help="Path to a text file containing unit keys to exclude from all unit selections, one per line.")
        parser.add_argument("--exclude-units-prefix", action='append',
                            help="A unit key prefix to exclude. Can be specified multiple times (e.g., --exclude-units-prefix att_ --exclude-units-prefix cha_).")
        parser.add_argument("--include-units-prefix", action='append',
                            help="A unit key prefix to include. Can be specified multiple times (e.g., --include-units-prefix att_ --include-units-prefix cha_).")
        parser.add_argument("--exclude-units-suffix", action='append',
                            help="A unit key suffix to exclude. Can be specified multiple times (e.g., --exclude-units-suffix _transport_crew).")
        parser.add_argument("--faction-culture-map",
                            help="Path to a JSON file containing faction to CK3 culture mappings for high-priority overrides.")
        parser.add_argument("--faction-name-overrides",
                            help="Path to a JSON file to override faction screen names from the TSV files.")
        parser.add_argument("--time-period-xml-path", help="Path to the Time Period XML file for historical context.")
        parser.add_argument("--mods-xml-path", help="Path to the Mods.xml file to provide mod context.")
        parser.add_argument("--no-siege", action='store_true',
                            help="If set, do not add the 'siege' attribute to siege units.")
        parser.add_argument("--no-subculture", action='store_true',
                            help="If set, do not add the 'subculture' attribute to factions.")
        parser.add_argument("--no-garrison", action='store_true',
                            help="If set, do not add garrison units and remove any existing <Garrison> tags.")
        parser.add_argument("--naval", action='store_true', help="If set, enables the naval units feature.")
        # LLM Arguments
        parser.add_argument("--use-llm", action='store_true',
                            help="Enable LLM network calls to fix missing units and for title unit assignment (General/Knights/MenAtArm in Titles XML). Requires --llm-cache-tag.")
        parser.add_argument("--format-xml-only", action='store_true',
                            help="Run only a formatting pass on the Factions XML (adds/removes attributes, reorders tags).")
        parser.add_argument("--g4f", action='store_true', help="Use the g4f library for LLM calls instead of litellm.")
        parser.add_argument("--llm-config", help="Path to a JSON file containing tiered LLM configurations.")
        parser.add_argument("--llm-model",
                            help="The model name to use with the LLM helper (e.g., 'ollama/llama3', 'gpt-4').")
        parser.add_argument("--llm-api-base", help="The base URL for the LLM API server (for local models).")
        parser.add_argument("--llm-api-key", help="The API key for the LLM service.")
        parser.add_argument("--llm-cache-dir", default="mapper_tools/llm_cache", help="Directory for LLM cache files.")
        parser.add_argument("--llm-cache-tag",
                            help="A unique tag for partitioning the LLM cache (e.g., 'AGOT'). If set without --use-llm, enables cache-only mode.")
        parser.add_argument("--llm-batch-size", type=int, default=20,
                            help="The maximum number of unit replacement requests to send to the LLM in a single batch.")
        parser.add_argument("--llm-force-refresh", action='store_true',
                            help="If set, the LLM will ignore existing cache entries for the current run and re-query for all requests, but will still save new results to the cache.")
        parser.add_argument("--llm-force-refresh-thematic", action='store_true',
                            help="If set, clears all LLM cache entries related to thematic MAA classification and global thematic assignments.")
        parser.add_argument("--clear-llm-cache-units-file",
                            help="Path to a text file containing unit keys to recache, one per line. LLM cache entries for these specific units will be cleared and re-queried.")
        parser.add_argument("--llm-clear-null-cache", action='store_true',
                            help="If set, clears all 'null' entries from all LLM cache files before processing.")
        parser.add_argument("--llm-threads", type=int, default=4,
                            help="The number of parallel threads to use for LLM API calls. Values above --llm-threads-max (default 12) are clamped with a warning: high concurrency triggers provider rate limits, cooldown/retry storms, and thundering-herd wake-ups that inflate wall time instead of reducing it.")
        parser.add_argument("--llm-threads-max", type=int, default=shared_utils.DEFAULT_LLM_THREADS_MAX,
                            help="Upper cap for --llm-threads; values above this are clamped with a warning (default 12). High concurrency triggers provider rate limits and retry storms.")
        parser.add_argument("--llm-update-mappings-only", action='store_true',
                            help="Use the LLM only to update ck3_to_attila_mappings.json with new CK3 MAA types. Disables LLM network calls for unit replacement.")
        parser.add_argument("--force-procedural-recache", action='store_true',
                            help="Force reprocessing of all units that are not found in the LLM cache.")
        parser.add_argument("--first-pass-threshold", type=float, default=0.85,
                            help="Fuzzy matching threshold for the high-confidence procedural pass (0.0 to 1.0). Default is 0.90.")
        parser.add_argument("--submod-tag",
                            help="An optional tag to add to the root <Factions> element as submod_tag=\"value\".")
        parser.add_argument("--submod-addon-tag",
                            help="An optional tag to add to the root <Factions> element as submod_addon_tag=\"value\".")
        parser.add_argument("--no-llm-mode", action='store_true',
                            help="If set, all unit assignments will be handled by procedural and semantic search passes, bypassing LLM network calls.")
        # Astra DB CLI arguments
        parser.add_argument("--astra-api-endpoint",
                            help="Astra DB API endpoint. Overrides llm_config and environment variables.")
        parser.add_argument("--astra-token",
                            help="Astra DB Application Token. Overrides llm_config and environment variables.")
        # --- NEW: Embedding Threads Argument ---
        parser.add_argument("--embedding-threads", type=int, default=4,
                            help="The number of parallel threads to use for embedding API calls during vector DB population.")
        # --- NEW: Debugging Arguments ---
        parser.add_argument("--debug-tag",
                            help="Set a breakpoint when processing a specific tag (e.g., MenAtArm, Levies).")
        parser.add_argument("--debug-faction",
                            help="When using --debug-tag, break only for this specific faction name.")
        parser.add_argument("--debug-maa-type",
                            help="When using --debug-tag=MenAtArm, break only on this specific type (e.g., onager).")
        # --- Roster Fixing and Reviewing Arguments ---
        parser.add_argument("--fix-rosters-only", action='store_true',
                            help="Run only the procedural and LLM-based roster fixing process.")
        parser.add_argument("--review-rosters-only", action='store_true',
                            help="Skip the roster fixing process and only run the LLM-based roster review on the existing file.")
        parser.add_argument("--skip-roster-review", action='store_true',
                            help="Disable the final LLM-based roster review pass (enabled by default).")
        parser.add_argument("--skip-fallback-review", action='store_true',
                            help="Disable the fallback review round (enabled by default). The audit report is still written.")
        parser.add_argument("--require-human-approval", action='store_true',
                            help="Skill evolution (plan §7.1): stage proposed deltas to pending_deltas.json for human review instead of auto-admitting them.")
        parser.add_argument("--skill-evolution-off", action='store_true',
                            help="Run-scoped kill switch for skill evolution (config remains the source of truth).")
        parser.add_argument("--force-run", action='store_true',
                            help="Force a full run even if inputs are unchanged (overrides --skip-if-unchanged).")
        parser.add_argument("--cache-ttl-days", type=int, default=30,
                            help="Cache entries older than this many days are considered stale for gradual refresh.")
        parser.add_argument("--refresh-fraction", type=float, default=0.2,
                            help="Fraction of stale cache entries to re-query per run (0.0-1.0).")
        parser.add_argument("--refresh-review-rounds", type=int,
                            help="Override max_consensus_review_rounds for the review pass (invalidates review cache).")
        parser.add_argument("--refresh-max-tool-calls", type=int,
                            help="Override max_tool_calls for the general pass (invalidates general cache).")
        parser.add_argument("--cache-stats", action='store_true',
                            help="Print LLM cache hit/miss/refresh statistics at the end of the run.")
        parser.add_argument("--roster-review-passes", type=int, default=1,
                            help="The number of times to run the LLM roster review pass for iterative improvement. The sequence early-exits if 0 changes occur. Usually 2-3 is enough.")
        parser.add_argument("--update-subcultures-only", action='store_true',
                            help="Run only the subculture assignment process.")  # NEW ARGUMENT
        parser.add_argument("--log-dir", help="Directory to store log files. Defaults to './logs'.")
        parser.add_argument("--vector-store-path",
                            help="Path to the local vector store. Overrides the path in llm_config.")
        parser.add_argument("--skills-path", action='append',
                            help="A directory to scan recursively for SKILL.md bundles. Repeatable; merged over llm_config skills_paths.")
        parser.add_argument("--exclude-skill", action='append',
                            help="A skill folder name to exclude (case-insensitive). Repeatable; merged over llm_config excluded_skills.")
        parser.add_argument("--test-mcp-servers", action='store_true', help="A flag to test the MCP servers and exit.")
        parser.add_argument("--perf-profile", action='store_true', help="Dump performance monitor timings to a JSON file at the end of the run.")
        parser.add_argument("--mem-profile", action='store_true',
                            help="M9-fix: print process RSS (GB) at each PROGRESS_STEPS boundary, e.g. '[MEM] Roster fixing: 8.2 GB'.")
        parser.add_argument("--reembed-collections", action='store_true',
                            help="One-time cleanup: delete wrong-dimension vectors from the local vector DB collections and re-embed them with the configured model dimension, then exit.")
        parser.add_argument("--no-laya", action='store_true',
                            help="Disable the laya decision engine for this run; all decisions use the LLM path.")

        # --- CK3 Title XML generation (plan: CK3 Title XML Generation) ---
        title_group = parser.add_argument_group('CK3 Title XML generation')
        title_group.add_argument("--no-titles", action='store_true',
                                 help="Skip generation of the four Title XML files (Counties/Duchies/Kingdoms/Empires).")
        title_group.add_argument("--counties-xml-path",
                                 help="Output path for Counties.xml (c_ titles).")
        title_group.add_argument("--duchies-xml-path",
                                 help="Output path for Duchies.xml (d_ titles).")
        title_group.add_argument("--kingdoms-xml-path",
                                 help="Output path for Kingdoms.xml (k_ titles).")
        title_group.add_argument("--empires-xml-path",
                                 help="Output path for Empires.xml (e_/h_ titles).")
        title_group.add_argument("--llm-title-batch-size", type=int, default=20,
                                 help="Max number of titles processed per LLM batch during title unit assignment (default 20).")
        title_group.add_argument("--title-coverage", type=int, default=DEFAULT_TITLE_COVERAGE_PERCENT,
                                 help="Percentage of titles per tier (counties/duchies/kingdoms/empires) that receive unit generation. "
                                      "Influence-ranked top-N selection; default 10 (top 10%%). Use 100 to disable filtering.")
        title_group.add_argument("--no-title-filter", action='store_true',
                                 help="Disable title influence filtering: generate units for ALL titles (100%% coverage, legacy behavior).")
        title_group.add_argument("--title-influence-mode", choices=['llm', 'heuristic', 'auto'], default='auto',
                                 help="How title influence is determined: 'llm' (LLM research via MCP tools), 'heuristic' "
                                      "(PDX-field rubric only, fully offline), or 'auto' (LLM when available, heuristic fallback). Default auto.")
        title_group.add_argument("--title-influence-batch-size", type=int, default=20,
                                 help="Max number of titles researched per LLM batch during title influence scoring (default 20).")
        title_group.add_argument("--title-influence-report",
                                 help="Optional path for a JSON audit artifact of per-title influence scores and PDX fields.")
        # O3: cap the per-tier influence research shortlist so LLM research
        # volume stays in the hundreds instead of the thousands.
        title_group.add_argument("--title-influence-shortlist-cap", type=int, default=300,
                                 help="Max titles researched per tier during title influence scoring (default 300). "
                                      "Caps both the heuristic shortlist and the force-include set.")
        # O4: band research — only titles within +/-band of the selection
        # cutoff are researched; decisive titles keep heuristic scores.
        title_group.add_argument("--title-influence-band", type=int, default=10,
                                 help="Decision band around the selection cutoff for title influence research (default 10). "
                                      "Titles within +/-band of the cutoff are LLM-researched; others keep heuristic scores. 0 disables banding.")
        # O6: quality/speed dial for title unit assignment.
        title_group.add_argument("--title-llm-mode", choices=['all', 'weak-pools', 'off'], default='all',
                                 help="Which titles get LLM unit assignment: 'all' (default, every title), "
                                      "'weak-pools' (only titles with thin/global cultural pools — cuts LLM calls 50-80%%), "
                                      "or 'off' (procedural only).")

        args = parser.parse_args()

        # Title coverage validation (plan §11.2): invalid values error out cleanly.
        if args.title_coverage is not None and not (1 <= args.title_coverage <= 100):
            parser.error(f"--title-coverage must be between 1 and 100, got {args.title_coverage}.")

        # Efficiency plan Step 1: warn-and-clamp LLM concurrency before any use.
        args.llm_threads = shared_utils.clamp_llm_threads(args.llm_threads, cap=args.llm_threads_max)
        if not shared_utils.is_valid_total_war_title(args.total_war_game):
            raise Exception(f'Not a valid total war title: {args.total_war_game}')

        # Exactly one database path must be provided (Attila or Rome 2).
        db_path = os.path.join(args.total_war_data_path, 'db')

        if args.llm_config and os.path.exists(args.llm_config):
            llm_config = load_llm_config_file(args.llm_config, args.llm_cache_tag)

        log_path = shared_utils.setup_logging(llm_cache_tag=args.llm_cache_tag, log_dir=args.log_dir)

        # --- Progress bar setup ---
        PROGRESS_STEPS = [
            "Loading data",
            "LLM init",
            "Vector DB",
            "Pool curation",
            "Roster fixing",
            "Roster review",
            "Final validation",
            "Title generation",
            "Saving file"
        ]
        progress = ProgressBar(total_steps=len(PROGRESS_STEPS), description="Faction Fixer")

        _previous_mem_rss_gb = None

        def _log_mem(step_name):
            # M9-fix (plan jev §20.3): one-line RSS log per phase boundary.
            # R3-fix (plan jev §20.6): collect cycles first so the reading reflects
            # live objects, and report the delta from the previous phase boundary.
            nonlocal _previous_mem_rss_gb
            if getattr(args, 'mem_profile', False):
                gc.collect()
                rss_gb = psutil.Process().memory_info().rss / (1024 ** 3)
                delta = rss_gb - _previous_mem_rss_gb if _previous_mem_rss_gb is not None else 0.0
                print(f"[MEM] {step_name}: {rss_gb:.1f} GB (delta {delta:+.1f} GB from previous phase)")
                _previous_mem_rss_gb = rss_gb
        progress.update(1, PROGRESS_STEPS[0])
        progress.record_interval(PROGRESS_STEPS[0], True)

        all_faction_elements_review = []
        # --- NEW: Checkpoint and Resumption Logic ---
        run_id = hashlib.sha256(f"{args.factions_xml_path}{args.llm_cache_tag}".encode()).hexdigest()[:16]
        run_cache_base_dir = os.path.join(args.llm_cache_dir, 'run_cache')
        run_cache_manager = await RunCacheManager.create(cache_dir=run_cache_base_dir, run_id=run_id)
        completed_steps = run_cache_manager.get_completed_steps()

        # --- Granular checksums: only checksum the specific subdirectories actually loaded ---
        main_units_tsv_dir = os.path.join(db_path, "main_units_tables")
        land_units_tsv_dir = os.path.join(db_path, "land_units_tables")
        naval_units_tables_dir = os.path.join(db_path, "naval_units_tables")
        permissions_tsv_dir = os.path.join(db_path, "units_custom_battle_permissions_tables")
        faction_tables_dir = os.path.join(db_path, "factions_tables")
        men_at_arms_dir = os.path.join(args.ck3_common_path, "men_at_arms_types")
        unit_variants_tables_dir = os.path.join(db_path, "unit_variants_tables")

        paths_to_checksum = {
            args.cultures_xml_path: None,
            args.factions_xml_path: None,
            main_units_tsv_dir: ['.tsv'],
            land_units_tsv_dir: ['.tsv'],
            naval_units_tables_dir: ['.tsv'],
            permissions_tsv_dir: ['.tsv'],
            faction_tables_dir: ['.tsv', '.xml'],
            men_at_arms_dir: ['.txt'],
            unit_variants_tables_dir: ['.tsv'],
        }
        total_war_text_path = os.path.join(args.total_war_data_path, 'text')
        paths_to_checksum[total_war_text_path] = ['.tsv']
        if args.faction_culture_map: paths_to_checksum[args.faction_culture_map] = None

        current_checksums = run_cache_manager.calculate_checksums(paths_to_checksum)
        is_cache_valid = await run_cache_manager.is_cache_valid(current_checksums)

        # Derive the faction pool cache key from the input checksums so pools are
        # reused across runs whenever the underlying data files are unchanged.
        run_cache_manager.set_pool_cache_key(current_checksums)

        # --skip-if-unchanged is default-on; --force-run disables it
        if not args.force_run and is_cache_valid and run_cache_manager.is_run_completed():
            print(f"Inputs unchanged and previous run completed. Skipping (use --force-run to regenerate).")
            return

        # A run is about to begin (fresh or resumed). Reset the completion flag so a
        # failed/interrupted run is never mistaken for a successful one on the next invocation.
        await run_cache_manager.mark_run_started()

        total_changes = 0
        # Load the persistent faction pool cache, keyed by the input file checksums so
        # it is reused across runs whenever the underlying data files are unchanged.
        # B2: wrap the persistent pool cache in FactionPoolProvider (a dict
        # subclass) so all call sites gain TTL expiration, LRU eviction, and
        # cultural profiling without any signature changes.
        from mapper_tools.faction_xml_utils import FactionPoolProvider
        _loaded_pool_cache = await run_cache_manager.load_pool_cache()
        # CC-PERF-101 (plan §9 Step 1): TTL disabled (0) — pools are pure functions
        # of checksum-keyed inputs + in-memory curation results, and explicit
        # invalidation (invalidate_faction, the semantic-match del block below,
        # conditionally_remove_procedural_keys) is the real invalidation mechanism.
        # A wall-clock TTL only forces identical recomputation on long passes.
        # LRU cap raised 1000 -> 5000: cache keys are one entry per exclusion-variant
        # per faction, so 1000 thrashed on large mods. _evict_if_needed still bounds
        # memory at the new cap (reduce to 2000 if --mem-profile regresses).
        faction_pool_cache = FactionPoolProvider(ttl_seconds=0, max_cache_size=5000)
        if _loaded_pool_cache:
            faction_pool_cache.update(_loaded_pool_cache)
            print(f"Loaded {len(faction_pool_cache)} entries from persistent faction pool cache.")

        if is_cache_valid and completed_steps:
            print(f"Resuming run '{run_id}'. Last completed step: {completed_steps[-1]}")
            tree = await run_cache_manager.load_xml_checkpoint(completed_steps[-1])
            if tree:
                root = tree.getroot()
                # If we are resuming, changes have already been made.
                # Set total_changes to 1 to ensure the final file is saved.
                total_changes = 1
                print(f"Successfully loaded state from checkpoint: {completed_steps[-1]}")
            else:
                print("Could not find checkpoint file. Starting a fresh run.")
                completed_steps = []
                is_cache_valid = False
        else:
            print("Starting a fresh run. Cache is invalid or no steps were completed.")
            completed_steps = []

        # --- NEW: MCP Server Test Logic ---
        if args.test_mcp_servers:
            print("\n--- Testing MCP Servers ---")
            if not llm_config.get('mcp_servers'):
                print("No MCP servers configured.")
                return

            _ensure_mcp_imports()
            mcp_manager_for_test = MCPManager(llm_config.get('mcp_servers'), llm_cache_tag=args.llm_cache_tag)
            try:
                test_results = await asyncio.gather(
                    *[test_mcp_server(mcp_manager_for_test, name) for name in llm_config.get('mcp_servers')]
                )
                print("\n--- Test Summary ---")
                for name, success in zip(llm_config.get('mcp_servers'), test_results):
                    status = "OK" if success else "FAILED"
                    print(f"  - {name}: {status}")
            finally:
                await mcp_manager_for_test.disconnect_all()
            return # Exit after testing

        # --- Dynamically reload mappings at the start of every run ---
        mappings.load_mappings()
        print("Dynamically loaded CK3 to Attila mappings from JSON.")

        # --- M5-fix (plan jev §20.3): rotate laya logs at run start, unconditionally ---
        # Runs even with --no-laya so rotation never depends on the laya gate.
        try:
            from mapper_tools import laya_learner
            laya_learner.rotate_training_log(args.llm_cache_tag, cache_dir=args.llm_cache_dir)
        except Exception as e:
            print(f"  -> WARNING: laya log rotation failed (non-fatal): {e}")

        if not os.path.isdir(db_path):
            raise FileNotFoundError(f"Database path not found or is not a directory: {db_path}")
        if not os.path.isdir(args.ck3_common_path):
            raise FileNotFoundError(f"CK3 common path not found or is not a directory: {args.ck3_common_path}")

        if args.use_llm and not args.llm_cache_tag:
            parser.error("--llm-cache-tag is required when --use-llm is specified.")

        if not shared_utils.prompt_to_create_xml(args.cultures_xml_path, 'Cultures'):
            print("Cultures XML file is required to proceed. Aborting.")
            return

        if not shared_utils.prompt_to_create_xml(args.factions_xml_path, 'Factions'):
            print("Factions XML file is required to proceed. Aborting.")
            return

        # Read time period context
        time_period_context = ""
        mod_context = ""
        if args.time_period_xml_path:
            try:
                if os.path.exists(args.time_period_xml_path):
                    tree = ET.parse(args.time_period_xml_path)
                    root = tree.getroot()
                    start_date = root.findtext('StartDate')
                    end_date = root.findtext('EndDate')
                    description = root.get('description')
                    if start_date and end_date:
                        time_period_context = f"The time period (historical or fantasy) is from {start_date} AD to {end_date} AD."
                        if description:
                            time_period_context += f" Context: {description}"
                        print(f"Loaded time period context: {time_period_context}")
                    else:
                        print(f"Warning: Could not find <StartDate> or <EndDate> in '{args.time_period_xml_path}'.")
                else:
                    print(f"Warning: Time period XML file not found at '{args.time_period_xml_path}'.")
            except ET.ParseError as e:
                print(
                    f"Warning: Could not parse time period XML '{args.time_period_xml_path}': {e}. Proceeding without it.")
                raise

        # NEW: Read mod context
        if args.mods_xml_path:
            try:
                if os.path.exists(args.mods_xml_path):
                    mods_tree = ET.parse(args.mods_xml_path)
                    mods_root = mods_tree.getroot()
                    mod_names = []
                    if mods_root.tag == 'Mods':
                        mods_to_parse = mods_root
                        if args.submod_tag:
                            submod_element = mods_root.find(f".//Submod[@submod_tag='{args.submod_tag}']")
                            if submod_element is not None:
                                # Also include mods directly under the root
                                for mod in mods_root.findall('Mod'):
                                    screen_name = mod.get('screen_name')
                                    if screen_name:
                                        mod_names.append(screen_name)
                                mods_to_parse = submod_element

                        for mod in mods_to_parse.findall('Mod'):
                            screen_name = mod.get('screen_name')
                            if screen_name:
                                mod_names.append(screen_name)

                    if mod_names:
                        # Use a set to get unique mod names, then sort for consistent output
                        unique_mod_names = sorted(list(set(mod_names)))
                        mod_context = f" Active Mods: {', '.join(unique_mod_names)}."
                        time_period_context += mod_context
                        print(f"Loaded mod context:{mod_context}")
            except Exception as e:
                print(f"Warning: Could not parse mods XML '{args.mods_xml_path}': {e}. Proceeding without mod context.")

        tier_arg = args.tier

        print("Starting parallel data loading...")

        # --- Group 1: Independent data sources ---
        group1_tasks = {
            'factions_xml_data': (_parse_and_recover_factions_xml, [args.factions_xml_path]),
            'main_units_data': (shared_utils.get_main_units_data, [main_units_tsv_dir]),
            'faction_key_to_screen_name_map': (shared_utils.get_faction_key_to_screen_name_map, [faction_tables_dir]),
            'culture_factions': (shared_utils.get_factions_from_cultures_xml, [args.cultures_xml_path]),
            'all_naval_land_units': (shared_utils.get_all_naval_land_units, [main_units_tsv_dir]),
            'true_naval_units': (shared_utils.get_true_naval_units, [main_units_tsv_dir]),
            'unit_to_screen_name_map': (shared_utils.get_unit_screen_name_map, [total_war_text_path]),
            'culture_to_factions_map': (shared_utils.get_culture_to_factions_map_from_xml, [args.cultures_xml_path]),
            'unit_categories': (shared_utils.get_unit_land_categories, [land_units_tsv_dir]),
            'unit_to_class_map': (shared_utils.get_unit_classes, [land_units_tsv_dir]),
            'unit_to_description_map': (shared_utils.get_unit_descriptions, [land_units_tsv_dir]),
            'unit_to_num_guns_map': (shared_utils.get_unit_num_guns, [land_units_tsv_dir]),
            'unit_to_training_level': (shared_utils.get_unit_training_levels, [land_units_tsv_dir]),
            'unit_to_faction_key_map': (shared_utils.get_unit_to_faction_key_map, [permissions_tsv_dir]),
            'ck3_maa_definitions': (shared_utils.get_ck3_maa_definitions, [men_at_arms_dir]),
            'faction_key_to_units_map': (shared_utils.get_faction_key_to_units_map, [permissions_tsv_dir]),
            'subculture_maps': (shared_utils.get_faction_subculture_maps, [faction_tables_dir]),
            'heritage_maps': (shared_utils.get_faction_heritage_maps_from_xml, [args.cultures_xml_path]),
            'land_to_naval_unit_map': (shared_utils.get_land_to_naval_unit_map, [main_units_tsv_dir]),
            'naval_unit_details_map': (shared_utils.get_naval_unit_details_map, [naval_units_tables_dir]),
            'faction_to_culture_list_map': (shared_utils.get_faction_to_culture_list_map_from_xml,
                                            [args.cultures_xml_path]),
        }
        g1_results = _load_data_in_parallel(group1_tasks)

        # --- Unpack and process Group 1 results ---
        # Unpack the pre-parsed XML data first
        tree, root = g1_results['factions_xml_data']
        main_units_data = g1_results['main_units_data']
        faction_key_to_screen_name_map = g1_results['faction_key_to_screen_name_map']
        culture_factions = g1_results['culture_factions']
        all_units = main_units_data['all_units']
        # Pre-filter snapshot: the full unit pool before any exclusion/inclusion
        # filtering. Used to compute the out-of-whitelist set for the LLM cache
        # purge, which must see units that were already removed by exclusions.
        all_units_pre_filter = set(all_units)
        unit_to_land_unit_map = main_units_data['unit_to_land_unit_map']
        all_naval_land_units = g1_results['all_naval_land_units']
        true_naval_units = g1_results['true_naval_units']
        unit_to_screen_name_map = g1_results['unit_to_screen_name_map']
        culture_to_factions_map = g1_results['culture_to_factions_map']
        unit_categories = g1_results['unit_categories']
        unit_to_class_map = g1_results['unit_to_class_map']
        # E1: Audit class mappings against the real class vocabulary (catches
        # 'art_field'-style typos that would guarantee rejection downstream).
        mappings.audit_class_mappings(unit_to_class_map)
        unit_to_description_map = g1_results['unit_to_description_map']
        unit_to_num_guns_map = g1_results['unit_to_num_guns_map']
        unit_to_training_level = g1_results['unit_to_training_level']
        unit_to_faction_key_map = g1_results['unit_to_faction_key_map']
        ck3_maa_definitions = g1_results['ck3_maa_definitions']
        faction_key_to_units_map = g1_results['faction_key_to_units_map']
        faction_to_subculture_map, subculture_to_factions_map = g1_results['subculture_maps']
        faction_to_heritage_map, heritage_to_factions_map = g1_results['heritage_maps']
        # Build the reverse map (faction_key -> list of heritages) immediately after
        # unpacking heritage_maps so every downstream consumer (elite-unit pass, prefix
        # discovery, template init, curation, review) sees it defined. Previously this
        # was only created much later (~L2993), causing a NameError at the first use.
        faction_to_heritages_map = shared_utils.create_faction_to_heritages_map(heritage_to_factions_map)
        land_to_naval_unit_map = g1_results['land_to_naval_unit_map']
        naval_unit_details_map = g1_results['naval_unit_details_map']
        faction_to_culture_list_map = g1_results['faction_to_culture_list_map']

        # --- Sequential processing for data that depends on Group 1 or has complex logic ---

        # 2. Apply faction name overrides if provided
        if args.faction_name_overrides:
            try:
                with open(args.faction_name_overrides, 'r', encoding='utf-8-sig') as f:
                    overrides = json.load(f)
                print(f"Applying {len(overrides)} faction name overrides from '{args.faction_name_overrides}'.")

                # Create a temporary reverse map for easier override application.
                # Multi-key safe: one screen name may be shared by several keys.
                temp_screen_name_to_key_map = {}
                for _k, _v in faction_key_to_screen_name_map.items():
                    shared_utils.add_faction_key_to_reverse_map(temp_screen_name_to_key_map, _v, _k)

                for identifier, new_screen_name in overrides.items():
                    faction_keys = []
                    old_screen_name = None

                    if identifier in faction_key_to_screen_name_map:  # identifier is a key
                        faction_keys = [identifier]
                        old_screen_name = faction_key_to_screen_name_map.get(identifier)
                    elif identifier in temp_screen_name_to_key_map:  # identifier is a screen name
                        old_screen_name = identifier
                        # A screen name may be shared by multiple keys; rename them all.
                        faction_keys = shared_utils.resolve_faction_keys(identifier, temp_screen_name_to_key_map)
                    else:
                        print(
                            f"  -> WARNING: Override identifier '{identifier}' not found as a faction key or screen name. Skipping.")
                        continue

                    if old_screen_name != new_screen_name and faction_keys:
                        for faction_key in faction_keys:
                            faction_key_to_screen_name_map[faction_key] = new_screen_name
                            print(f"  - Overrode faction '{faction_key}': '{old_screen_name}' -> '{new_screen_name}'.")

            except FileNotFoundError:
                print(
                    f"Error: Faction name overrides file not found at '{args.faction_name_overrides}'. Proceeding without overrides.")
                raise
            except json.JSONDecodeError as e:
                print(
                    f"Error: Could not decode JSON from '{args.faction_name_overrides}': {e}. Proceeding without overrides.")
                raise

        # 3. Create the primary screen_name_to_key_map
        # Multi-key safe: group ALL keys per screen name into a canonical tuple
        # (non-'cw_gen_' keys first, then alphabetical) instead of last-wins.
        screen_name_to_faction_key_map = {}
        for _k, _v in faction_key_to_screen_name_map.items():
            shared_utils.add_faction_key_to_reverse_map(screen_name_to_faction_key_map, _v, _k)

        # NEW: Resolve faction keys in culture_factions to screen names
        resolved_culture_factions = set()
        for faction_ref in culture_factions:
            # Check if the reference is a known key
            if faction_ref in faction_key_to_screen_name_map:
                resolved_culture_factions.add(faction_key_to_screen_name_map[faction_ref])
            elif faction_ref.startswith('att_fact_'):
                # It's a key not in the DB. Generate a screen name and update maps.
                screen_name = faction_ref.replace('att_fact_', '').replace('_', ' ').title()
                faction_key = faction_ref
                print(
                    f"  - Found new faction key '{faction_key}' in Cultures.xml. Inferred screen name: '{screen_name}'.")
                faction_key_to_screen_name_map[faction_key] = screen_name
                shared_utils.add_faction_key_to_reverse_map(screen_name_to_faction_key_map, screen_name, faction_key)
                resolved_culture_factions.add(screen_name)
            else:
                # Otherwise, assume it's already a screen name (or will be validated later)
                resolved_culture_factions.add(faction_ref)

        if len(resolved_culture_factions) != len(culture_factions):
            print(f"Resolved faction keys to screen names for the culture faction list.")
        culture_factions = resolved_culture_factions

        # 4. Validate and augment faction maps
        if not culture_factions:
            print("Could not load any factions from Cultures.xml. Aborting.")
            return
        print(
            f"Loaded {len(culture_factions)} factions from '{os.path.basename(args.cultures_xml_path)}' as the source of truth.")

        db_factions = set(faction_key_to_screen_name_map.values())
        missing_from_db = culture_factions - db_factions
        if missing_from_db:
            print(
                f"Found {len(missing_from_db)} factions in Cultures.xml that are not in the Attila DB. They will be added to the processing maps.")
            for faction_name in sorted(list(missing_from_db)):
                generated_key = f"cw_gen_{faction_name.lower().replace(' ', '_').replace('-', '_')}"
                if generated_key in faction_key_to_screen_name_map:
                    generated_key = f"cw_gen_{faction_name.lower().replace(' ', '_').replace('-', '_')}_{random.randint(1000, 9999)}"
                print(f"  - Adding '{faction_name}' with generated key '{generated_key}'.")
                faction_key_to_screen_name_map[generated_key] = faction_name
                shared_utils.add_faction_key_to_reverse_map(screen_name_to_faction_key_map, faction_name, generated_key)

        # 5. Define and apply excluded factions
        excluded_factions_set = set(args.exclude_factions) if args.exclude_factions else set()
        if excluded_factions_set:
            print(
                f"The following factions will be excluded and removed from the Factions XML: {', '.join(sorted(list(excluded_factions_set)))}")
            culture_factions = culture_factions - excluded_factions_set
            print(
                f"Removed {len(excluded_factions_set)} excluded factions from the culture_factions set for validation.")

        # Initialize excluded_units_set with true naval units
        excluded_units_set = set()
        if not args.naval:
            excluded_units_set.update(true_naval_units)
            if true_naval_units:
                print(f"Identified and excluded {len(true_naval_units)} true naval units because --naval is not set.")

        # Load units to recache
        units_to_recache = set()
        if args.clear_llm_cache_units_file:
            try:
                with open(args.clear_llm_cache_units_file, 'r', encoding='utf-8-sig') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            units_to_recache.add(line)
                print(
                    f"Loaded {len(units_to_recache)} unit keys for targeted cache clearing from '{args.clear_llm_cache_units_file}'.")
            except FileNotFoundError:
                print(
                    f"Warning: File for --clear-llm-cache-units-file not found at '{args.clear_llm_cache_units_file}'. No units will be specifically recached.")

        # Load excluded units file
        if args.exclude_units_file:
            try:
                with open(args.exclude_units_file, 'r', encoding='utf-8-sig') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            excluded_units_set.add(line)
                print(
                    f"Loaded {len(excluded_units_set)} unit keys to exclude from all unit selections from '{args.exclude_units_file}'.")
            except FileNotFoundError:
                print(
                    f"Warning: Exclude units file not found at '{args.exclude_units_file}'. No units will be excluded.")

        # Validate all_units
        if not all_units:
            print("Could not load any valid land unit keys from land_units_tables. Aborting.")
            return
        print(f"Loaded {len(all_units)} definitive valid land unit keys from land_units_tables.")

        # Validate faction_key_to_units_map
        if not faction_key_to_units_map:
            print("Warning: Could not load faction to unit mappings. Faction-specific unit validation will be skipped.")
            faction_key_to_units_map = {}
        else:
            print(f"Loaded {len(faction_key_to_units_map)} factions with their unit permissions.")

        # --- Unit Exclusion Logic ---
        # This block is being replaced to ensure prefix exclusion applies to all units, not just those with permissions.
        prefix_excluded_units = set()
        if args.exclude_units_prefix:
            print(f"Applying prefix exclusion against the global pool of {len(all_units)} units.")
            for unit_key in all_units:  # Correctly iterate over the comprehensive all_units set
                for prefix in args.exclude_units_prefix:
                    if unit_key.startswith(prefix):
                        prefix_excluded_units.add(unit_key)
                        break
            if prefix_excluded_units:
                print(
                    f"Identified {len(prefix_excluded_units)} units for prefix-based exclusion: {', '.join(args.exclude_units_prefix)}.")
                excluded_units_set.update(prefix_excluded_units)
                print(f"  -> Consolidated {len(prefix_excluded_units)} prefix-based exclusions into the main exclusion set.")
            else:
                print(f"No units found matching the provided prefixes: {', '.join(args.exclude_units_prefix)}.")

        # --- NEW: Suffix-based Unit Exclusion Logic ---
        suffix_excluded_units = set()
        if args.exclude_units_suffix:
            print(f"Applying suffix exclusion against the global pool of {len(all_units)} units.")
            for unit_key in all_units:
                for suffix in args.exclude_units_suffix:
                    if unit_key.endswith(suffix):
                        suffix_excluded_units.add(unit_key)
                        break
            if suffix_excluded_units:
                print(
                    f"Identified {len(suffix_excluded_units)} units for suffix-based exclusion: {', '.join(args.exclude_units_suffix)}.")
                excluded_units_set.update(suffix_excluded_units)
            else:
                print(f"No units found matching the provided suffixes: {', '.join(args.exclude_units_suffix)}.")

        # --- NEW: Prefix Inclusion Logic (Whitelist) ---
        # When --include-units-prefix is provided, ONLY unit keys starting with at
        # least one given prefix are eligible for assignment; all others are treated
        # as excluded. Built from the full all_units pool so it composes with the
        # exclusion sets at the pool choke point (inclusion intersect, exclusions subtract).
        prefix_included_units = set()
        if args.include_units_prefix:
            print(f"Applying prefix inclusion against the global pool of {len(all_units)} units.")
            for unit_key in all_units:
                for prefix in args.include_units_prefix:
                    if unit_key.startswith(prefix):
                        prefix_included_units.add(unit_key)
                        break
            if prefix_included_units:
                print(
                    f"Identified {len(prefix_included_units)} units for prefix-based inclusion: {', '.join(args.include_units_prefix)}.")
            else:
                print(f"No units found matching the provided prefixes: {', '.join(args.include_units_prefix)}.")

        faction_culture_map = {}
        if args.faction_culture_map:
            try:
                with open(args.faction_culture_map, 'r', encoding='utf-8-sig') as f:
                    faction_culture_map = json.load(f)
                print(
                    f"Loaded {len(faction_culture_map)} entries from faction-culture map: '{args.faction_culture_map}'.")
            except FileNotFoundError:
                print(
                    f"Error: Faction-culture map file not found at '{args.faction_culture_map}'. Proceeding without it.")
                raise
            except json.JSONDecodeError as e:
                print(f"Error: Could not decode JSON from '{args.faction_culture_map}': {e}. Proceeding without it.")
                raise

        # --- Install the culture/heritage -> unit-key index used by the
        # 'exclude_cultures' / 'exclude_heritages' JSON keys. Must happen before
        # any JSON exclusion aggregation so those keys resolve to real units.
        _culture_idx, _heritage_idx = faction_json_utils.build_culture_heritage_unit_index(
            culture_to_factions_map, faction_key_to_units_map,
            screen_name_to_faction_key_map, heritage_to_factions_map)
        faction_json_utils.set_culture_heritage_unit_index(_culture_idx, _heritage_idx)
        print(f"Installed culture/heritage unit index for exclude_cultures/exclude_heritages: "
              f"{len(_culture_idx)} culture(s), {len(_heritage_idx)} heritage(s).")

        # --- NEW: Augment excluded_units_set with all JSON-based exclusions ---
        if faction_culture_map:
            print("\nAggregating all unit exclusions from JSON configuration...")
            all_json_exclusions = faction_json_utils.get_global_json_exclusions(faction_culture_map, all_units)
            if all_json_exclusions:
                original_exclusion_count = len(excluded_units_set)
                excluded_units_set.update(all_json_exclusions)
                newly_added = len(excluded_units_set) - original_exclusion_count
                if newly_added > 0:
                    print(
                        f"  -> Added {newly_added} unique unit exclusions from the global ('*') JSON group to the global exclusion set.")
        # --- END NEW ---

        # --- Phase 3 (Feedback Integration): pre-emptive exclusion of historically
        # invalid unit-faction pairs recorded by validation feedback in prior runs.
        # Memory is keyed by llm_cache_tag (one scope per mod profile, plan Q2/Q3).
        _refl_memory = reflection_passes.load_memory(args.llm_cache_tag, cache_dir=args.llm_cache_dir)
        _preemptive = set()
        for _fname in culture_factions:
            _preemptive.update(reflection_passes.get_preemptive_exclusions(_refl_memory, _fname))
        if _preemptive:
            _before = len(excluded_units_set)
            excluded_units_set.update(_preemptive)
            _added = len(excluded_units_set) - _before
            if _added > 0:
                print(f"  -> Phase 3 feedback: pre-emptively excluded {_added} historically invalid unit(s) from prior-run validation feedback.")


        if excluded_units_set:
            for faction_key in faction_key_to_units_map:
                faction_key_to_units_map[faction_key] = {unit for unit in faction_key_to_units_map[faction_key] if
                                                         unit not in excluded_units_set}
            print(f"Filtered faction_key_to_units_map against {len(excluded_units_set)} final excluded units.")
            original_unit_count = len(all_units)
            all_units = all_units - excluded_units_set
            print(f"Filtered out {original_unit_count - len(all_units)} excluded units from the main unit pool.")

        # --- NEW: Apply prefix inclusion (whitelist) ---
        # When --include-units-prefix is set, only units matching at least one given
        # prefix remain eligible for assignment. Applied AFTER exclusion filtering so
        # inclusion intersects with (rather than overrides) the exclusion sets.
        # Snapshot the out-of-scope units BEFORE intersecting so the LLM cache purge
        # (below) covers everything that was dropped by the whitelist.
        if prefix_included_units:
            original_unit_count = len(all_units)
            _out_of_scope_units = all_units_pre_filter - prefix_included_units
            all_units = all_units & prefix_included_units
            prefix_excluded_by_inclusion = _out_of_scope_units
            print(f"Prefix inclusion: restricted main unit pool from {original_unit_count} to {len(all_units)} units.")



        # Filter faction_key_to_units_map to only include valid land units
        print(f"\nFiltering faction-to-unit permissions against {len(all_units)} valid land units...")
        original_unit_count_in_map = sum(len(units) for units in faction_key_to_units_map.values())
        for faction_key in list(faction_key_to_units_map.keys()):
            faction_key_to_units_map[faction_key] = {
                unit for unit in faction_key_to_units_map[faction_key] if unit in all_units
            }
            # If a faction has no valid land units after filtering, remove it to avoid issues.
            if not faction_key_to_units_map[faction_key]:
                del faction_key_to_units_map[faction_key]
                print(
                    f"  -> Faction '{faction_key}' removed from permissions map as it has no valid land units after filtering.")

        new_unit_count_in_map = sum(len(units) for units in faction_key_to_units_map.values())
        print(
            f"  -> Removed {original_unit_count_in_map - new_unit_count_in_map} non-land units from the permissions map.")

        # Filter unit_to_faction_key_map
        print(f"Filtering unit-to-faction permissions against {len(all_units)} valid land units...")
        original_unit_count_in_map = len(unit_to_faction_key_map)
        unit_to_faction_key_map = {
            unit: faction_key for unit, faction_key in unit_to_faction_key_map.items() if unit in all_units
        }
        new_unit_count_in_map = len(unit_to_faction_key_map)
        print(
            f"  -> Removed {original_unit_count_in_map - new_unit_count_in_map} non-land units from the unit-to-faction map.")

        # faction_to_heritages_map is already defined above (right after heritage_maps unpack);
        # the former duplicate definition here was removed to avoid re-computation.

        # --- Group 2: Data sources dependent on all_units ---
        group2_tasks = {
            'unit_stats_map': (shared_utils.get_unit_stats_map, [main_units_tsv_dir, land_units_tsv_dir, all_units, args.total_war_game]),
            'unit_to_tier_map': (shared_utils.get_unit_to_tier_map, [main_units_tsv_dir, all_units, args.total_war_game]),
            'categorized_units': (shared_utils.get_tsv_units, [main_units_tsv_dir, land_units_tsv_dir, all_units]),
            'general_units': (shared_utils.get_general_units, [permissions_tsv_dir, all_units]),
        }
        g2_results = _load_data_in_parallel(group2_tasks)
        unit_stats_map = g2_results['unit_stats_map']
        unit_to_tier_map = g2_results['unit_to_tier_map']
        categorized_units = g2_results['categorized_units']
        general_units = g2_results['general_units']

        # --- Initialize LLM Helper (after all data maps are loaded) ---
        progress.record_interval(PROGRESS_STEPS[0], False)
        progress.update(2, PROGRESS_STEPS[1])
        _log_mem(PROGRESS_STEPS[1])
        progress.record_interval(PROGRESS_STEPS[1], True)
        llm_helper = None
        mcp_manager = None
        tool_executor = None
        tools = None
        if args.llm_cache_tag:
            try:
                from mapper_tools.llm_helper import LLMHelper

                # 1. Load and validate config from file if provided
                llm_config = {}
                if args.llm_config and os.path.exists(args.llm_config):
                    try:
                        llm_config_data = load_llm_config_file(args.llm_config, args.llm_cache_tag)
                        # Validate the config against the schema
                        llm_config = FullLLMConfig.parse_obj(llm_config_data).model_dump()
                        print(f"Loaded and validated LLM config from '{args.llm_config}'.")
                    except json.JSONDecodeError as e:
                        print(f"Error: Could not decode JSON from '{args.llm_config}': {e}.")
                        sys.exit(1)
                    except ValidationError as e:
                        print(f"Error: LLM config file '{args.llm_config}' is invalid.")
                        print(e)
                        sys.exit(1)
                    except Exception as e:
                        print(f"An unexpected error occurred while processing the LLM config file: {e}")
                        sys.exit(1)

                # Initialize MCPManager and build tool schemas
                if 'mcp_servers' in llm_config:
                    _ensure_mcp_imports()
                    mcp_manager = MCPManager(llm_config.get('mcp_servers'), llm_cache_tag=args.llm_cache_tag)
                    tool_executor = mcp_manager.execute

                    # Find a review config that has tool calling enabled
                    review_configs = llm_config.get('review_llm_configs', [])
                    tool_config = next((c for c in review_configs if c.get('tool_calling')), None)
                    if tool_config:
                        allowed_mcps = tool_config.get('allowed_mcps')
                        tools = await mcp_manager.build_tool_schemas(allowed_mcps)

                # Override store_path if provided via CLI
                if args.vector_store_path:
                    if 'vector_db_config' not in llm_config:
                        llm_config['vector_db_config'] = {}
                    llm_config['vector_db_config']['store_path'] = args.vector_store_path
                    print(f"Overriding vector store path with command-line argument: {args.vector_store_path}")

                # NEW: Add embedding_threads to the config
                if 'vector_db_config' not in llm_config:
                    llm_config['vector_db_config'] = {}
                llm_config['vector_db_config']['embedding_threads'] = args.embedding_threads

                # 2. Add CLI override as Tier 0 if provided
                if args.llm_model:
                    cli_config = {
                        "name": "CLI Override",
                        "model": args.llm_model,
                        "api_base": args.llm_api_base,
                        "api_key": args.llm_api_key,
                        "max_retries": 2,
                        "request_timeout": 200,
                        "max_prompt_length": 4000
                    }
                    if 'llm_configs' not in llm_config:
                        llm_config['llm_configs'] = []
                    llm_config['llm_configs'].insert(0, cli_config)
                    print("Added CLI override as primary LLM tier.")

                # Apply refresh overrides to config fingerprint
                if args.refresh_review_rounds is not None:
                    if 'global_settings' not in llm_config:
                        llm_config['global_settings'] = {}
                    llm_config['global_settings']['max_consensus_review_rounds'] = args.refresh_review_rounds
                    print(f"Overrode max_consensus_review_rounds to {args.refresh_review_rounds} (invalidates review cache).")
                if args.refresh_max_tool_calls is not None:
                    if 'global_settings' not in llm_config:
                        llm_config['global_settings'] = {}
                    llm_config['global_settings']['max_tool_calls'] = args.refresh_max_tool_calls
                    print(f"Overrode max_tool_calls to {args.refresh_max_tool_calls} (invalidates general cache).")

                # Merge CLI skill overrides over the config values (mirrors --vector-store-path).
                skills_paths = list(llm_config.get('skills_paths') or [])
                if args.skills_path:
                    skills_paths.extend(args.skills_path)
                excluded_skills = list(llm_config.get('excluded_skills') or [])
                if args.exclude_skill:
                    excluded_skills.extend(args.exclude_skill)

                network_calls_for_units = args.use_llm and not args.llm_update_mappings_only and not args.no_llm_mode
                llm_helper = await LLMHelper.create(
                    cache_dir=args.llm_cache_dir, llm_config=llm_config, cache_tag=args.llm_cache_tag,
                    force_refresh=args.llm_force_refresh, units_to_recache=units_to_recache,
                    excluded_units_set=excluded_units_set, network_calls_enabled=network_calls_for_units,
                    unit_to_screen_name_map=unit_to_screen_name_map, use_g4f=args.g4f,
                    clear_null_cache=args.llm_clear_null_cache, faction_culture_map=faction_culture_map,
                    all_units=all_units, unit_to_class_map=unit_to_class_map,
                    force_refresh_thematic=args.llm_force_refresh_thematic,
                    unit_to_tier_map=unit_to_tier_map,
                    unit_to_description_map=unit_to_description_map,
                    llm_threads=args.llm_threads,
                    cache_ttl_days=args.cache_ttl_days, refresh_fraction=args.refresh_fraction,
                    skills_paths=skills_paths, excluded_skills=excluded_skills,
                    mcp_servers_config=llm_config.get('mcp_servers'),
                    use_laya=not args.no_laya  # plan jev §15.6: --no-laya disables the laya engine for this run
                )
                if network_calls_for_units:
                    print("LLM Helper initialized (network calls ENABLED for unit replacement).")
                else:
                    print("LLM Helper initialized (cache-only mode for unit replacement, network calls DISABLED).")
                print(f"Review selection mode: {llm_helper.review_selection_mode}")
                # P1.5 instrumentation: stamp the run id so routed-skill retrieval
                # hits are recorded against the real run (feeds P4 TTL pruning).
                llm_helper._last_run_id = run_id

                # Stamp the laya adapter with the run id so the Phase-1 shadow log
                # filename carries it (plan jev §16 Phase 1).
                if getattr(llm_helper, 'use_laya', False):
                    from mapper_tools import laya_decision_adapter as _laya_adapter
                    _laya_adapter.set_run_id(run_id)

                # --- Phase 4 (Dynamic Few-Shot): attach a cached few-shot provider to
                # the LLM helper so batch assignment prompts include historically
                # successful assignments for the same faction. Reads the in-memory
                # structure loaded earlier — no per-prompt disk I/O (plan §7: cache
                # memory lookups). Placed AFTER LLMHelper.create so llm_helper exists.
                _few_shot_memory = _refl_memory
                llm_helper.few_shot_provider = lambda fname: reflection_passes.get_few_shot_examples(_few_shot_memory, fname)
                _n_examples = sum(len(v) for v in _few_shot_memory.get('episodic', {}).values())
                if _n_examples:
                    print(f"  -> Phase 4 few-shot: provider attached ({_n_examples} historical assignment(s) available across factions).")
                # Clear LLM cache for excluded units to ensure they are not suggested
                all_excluded_units = set(excluded_units_set) if excluded_units_set else set()
                if prefix_excluded_units:
                    all_excluded_units.update(prefix_excluded_units)
                if suffix_excluded_units:
                    all_excluded_units.update(suffix_excluded_units)
                # --- Skill Evolution init (plan §8.3): load the playbook after
                # LLMHelper.create and log its stats so the operator can see the
                # evolved-guidance state at startup. Zero cost when disabled.
                _evo_cfg_init = (llm_config.get('global_settings') or {}).get('skill_evolution') or {}
                if _evo_cfg_init.get('enabled') and not args.skill_evolution_off:
                    from mapper_tools import skill_evolution as _se
                    _pb = _se.load_playbook(args.llm_cache_tag, cache_dir=args.llm_cache_dir)
                    _active = [b for b in _pb.get('bullets', []) if not b.get('retired')]
                    print(f"  -> Skill evolution: playbook loaded ({len(_active)} active bullet(s), "
                          f"{_pb.get('stats', {}).get('total_admitted', 0)} admitted historically, "
                          f"paused={_se.is_paused(args.llm_cache_tag, cache_dir=args.llm_cache_dir)}).")
                # When an inclusion whitelist is active, every unit OUTSIDE it is
                # ineligible, so purge its cached suggestions too (Step 4: prevents
                # stale LLM answers for now-out-of-scope units from resurfacing).
                # `prefix_excluded_by_inclusion` snapshots those units at the point
                # where the whitelist was applied, so the purge set stays complete
                # even after all_units has been re-filtered downstream.
                if prefix_included_units and prefix_excluded_by_inclusion:
                    all_excluded_units.update(prefix_excluded_by_inclusion)
                    print(f"  -> Also clearing LLM cache for {len(prefix_excluded_by_inclusion)} unit(s) outside the inclusion whitelist.")
                if llm_helper and all_excluded_units:
                    print(f"Clearing LLM cache for {len(all_excluded_units)} excluded units...")
                    for unit_key in all_excluded_units:
                        await llm_helper.clear_unit_from_cache(unit_key)
                    asyncio.create_task(llm_helper.save_cache())  # Save the cache after clearing
                    print("LLM cache cleared for excluded units.")
            except ImportError:
                print(
                    "Warning: 'litellm' or 'g4f' library not found. Please install required libraries to use the LLM feature.")
                llm_helper = None
                raise
            except Exception as e:
                print(f"Error initializing LLM Helper: {e}")
                llm_helper = None
                raise e

        if llm_config:
            if 'mcp_servers' in llm_config:
                _ensure_mcp_imports()
                mcp_manager = MCPManager(llm_config.get('mcp_servers'), llm_cache_tag=args.llm_cache_tag)
                tool_executor = mcp_manager.execute

                review_configs = llm_config.get('review_llm_configs', [])
                tool_config = next((c for c in review_configs if c.get('tool_calling')), None)
                if tool_config:
                    allowed_mcps = tool_config.get('allowed_mcps')
                    tools = await mcp_manager.build_tool_schemas(allowed_mcps)

        # Initialize Vector DB Client (supports both local and Astra backends)
        progress.record_interval(PROGRESS_STEPS[1], False)
        progress.update(3, PROGRESS_STEPS[2])
        _log_mem(PROGRESS_STEPS[2])
        progress.record_interval(PROGRESS_STEPS[2], True)
        astradb_client = None
        if args.llm_cache_tag:
            vector_db_config = llm_config.get('vector_db_config', {})
            backend = vector_db_config.get('backend', '')

            if backend == 'local':
                print(
                    f"Local vector DB configured (backend: {vector_db_config.get('local_backend', 'chroma')}). Initializing...")
                try:
                    from mapper_tools.local_vector_client import LocalVectorClient
                    astradb_client = await LocalVectorClient.create(vector_db_config)
                    print("Local vector DB client initialized successfully.")
                    # Populate the database
                    await populate_vector_db(
                        config=llm_config,
                        all_units=all_units,
                        unit_to_screen_name_map=unit_to_screen_name_map,
                        unit_to_class_map=unit_to_class_map,
                        unit_categories=unit_categories,
                        unit_to_training_level=unit_to_training_level,
                        unit_to_description_map=unit_to_description_map,
                        faction_map=faction_key_to_screen_name_map,
                        faction_to_subculture_map=faction_to_subculture_map,
                        faction_to_heritage_map=faction_to_heritage_map,
                        llm_cache_tag=args.llm_cache_tag,
                        client=astradb_client
                    )
                except Exception as e:
                    print(f"Error initializing local vector DB: {e}")
                if args.reembed_collections and astradb_client is not None:
                    # P7: one-time cleanup of wrong-dimension vectors, then exit.
                    safe_tag = "".join(c for c in args.llm_cache_tag if c.isalnum() or c in ('_', '-')).rstrip()
                    for suffix in ("entities", "relationships"):
                        coll_name = build_collection_name(safe_tag, suffix)
                        coll = astradb_client.get_collection(coll_name)
                        if coll is not None:
                            stats = await astradb_client.reembed_collection(coll)
                            print(f"  -> reembed '{coll_name}': {stats}")
                    return
            elif backend == 'astra':
                # Priority for credentials: CLI > llm_config.json > Environment variables
                astra_db_config = llm_config.get('astra_db_config', {})
                astra_api_endpoint = args.astra_api_endpoint or astra_db_config.get('api_endpoint') or os.environ.get(
                    'ASTRA_DB_API_ENDPOINT')
                astra_token = args.astra_token or astra_db_config.get('token') or os.environ.get(
                    'ASTRA_DB_APPLICATION_TOKEN')
                keyspace = astra_db_config.get('keyspace') or args.llm_cache_tag

                if astra_api_endpoint and astra_token:
                    print(f"Astra DB credentials provided. Initializing client for keyspace '{keyspace}'...")
                    try:
                        from mapper_tools.astradb_client import AstraDBClient
                        astradb_client = AstraDBClient(
                            astra_db_api_endpoint=astra_api_endpoint,
                            astra_db_application_token=astra_token,
                            keyspace=keyspace
                        )
                        # Populate the database
                        await populate_vector_db(
                            config=llm_config,
                            all_units=all_units,
                            unit_to_screen_name_map=unit_to_screen_name_map,
                            unit_to_class_map=unit_to_class_map,
                            unit_categories=unit_categories,
                            unit_to_training_level=unit_to_training_level,
                            unit_to_description_map=unit_to_description_map,
                            faction_map=faction_key_to_screen_name_map,
                            faction_to_subculture_map=faction_to_subculture_map,
                            faction_to_heritage_map=faction_to_heritage_map,
                            llm_cache_tag=args.llm_cache_tag
                        )
                    except ImportError:
                        print("Warning: Astra DB libraries not found. Cannot initialize AstraDBClient.")
                    except Exception as e:
                        print(f"Error initializing or populating AstraDBClient: {e}")
                else:
                    print(
                        "Warning: Astra DB API endpoint or token not provided. Vector database features will be disabled.")
            else:
                # Legacy fallback: try Astra if no backend specified but credentials exist
                astra_db_config = llm_config.get('astra_db_config', {})
                astra_api_endpoint = args.astra_api_endpoint or astra_db_config.get('api_endpoint') or os.environ.get(
                    'ASTRA_DB_API_ENDPOINT')
                astra_token = args.astra_token or astra_db_config.get('token') or os.environ.get(
                    'ASTRA_DB_APPLICATION_TOKEN')
                if astra_api_endpoint and astra_token:
                    print(f"No vector_db_config.backend specified, but Astra credentials found. Falling back to Astra.")
                    try:
                        from mapper_tools.astradb_client import AstraDBClient
                        keyspace = astra_db_config.get('keyspace') or args.llm_cache_tag
                        astradb_client = AstraDBClient(
                            astra_db_api_endpoint=astra_api_endpoint,
                            astra_db_application_token=astra_token,
                            keyspace=keyspace
                        )
                        await populate_vector_db(
                            config=llm_config,
                            all_units=all_units,
                            unit_to_screen_name_map=unit_to_screen_name_map,
                            unit_to_class_map=unit_to_class_map,
                            unit_categories=unit_categories,
                            unit_to_training_level=unit_to_training_level,
                            unit_to_description_map=unit_to_description_map,
                            faction_map=faction_key_to_screen_name_map,
                            faction_to_subculture_map=faction_to_subculture_map,
                            faction_to_heritage_map=faction_to_heritage_map,
                            llm_cache_tag=args.llm_cache_tag
                        )
                    except Exception as e:
                        print(f"Error initializing AstraDBClient: {e}")
                else:
                    print(
                        "Warning: No vector DB backend configured and no Astra credentials found. Vector database features will be disabled.")
        else:
            print("Vector database features disabled: --llm-cache-tag not provided.")

        # --- Early exit: subcultures-only mode ---
        # Placed before expensive LLM passes (JSON group matching, MAA classification,
        # pool curation) which are not needed for subculture assignment.
        if args.update_subcultures_only:
            if not llm_helper:
                print("ERROR: LLM Helper is not initialized. Subculture update requires LLM functionality (--llm-cache-tag is required).")
                return
            most_common_faction_name = shared_utils.get_most_common_faction_from_cultures(args.cultures_xml_path)
            most_common_faction_key = shared_utils.resolve_faction_key(most_common_faction_name, screen_name_to_faction_key_map) if most_common_faction_name else None
            await update_subcultures_only(
                args.factions_xml_path, llm_helper, time_period_context, mod_context, args.llm_threads, args.llm_batch_size,
                faction_to_subculture_map, subculture_to_factions_map, screen_name_to_faction_key_map,
                args.no_subculture, most_common_faction_key, faction_key_to_screen_name_map, culture_to_factions_map,
                faction_to_heritage_map, heritage_to_factions_map, faction_to_heritages_map, tools, tool_executor
            )
            return

        # Pre-calculate a definitive mapping from each faction to its JSON data group.
        faction_to_json_map = {}
        if faction_culture_map:
            print("\nPre-calculating definitive faction-to-JSON-group mappings...")
            unmatched_factions = []
            available_group_keys = list(faction_culture_map.keys())

            # 1. Attempt exact matches first
            for faction_name in culture_factions:
                if faction_name in faction_culture_map:
                    faction_to_json_map[faction_name] = faction_culture_map[faction_name]
                else:
                    unmatched_factions.append(faction_name)

            # 2. Use high-confidence fuzzy matching on the remaining factions
            fuzzy_match_suggestions = []
            if unmatched_factions:
                print(f"Found {len(unmatched_factions)} factions without exact match. Attempting high-confidence fuzzy matching...")
                still_unmatched = []
                for faction_name in unmatched_factions:
                    json_group_key, _ = shared_utils.find_best_fuzzy_match_in_dict(faction_name, faction_culture_map, threshold=0.85)
                    if json_group_key:
                        fuzzy_match_suggestions.append({'faction_name': faction_name, 'suggested_group_key': json_group_key})
                    else:
                        still_unmatched.append(faction_name)
                unmatched_factions = still_unmatched
                print(f"  -> Fuzzy matching suggested mappings for {len(fuzzy_match_suggestions)} factions. {len(unmatched_factions)} remain.")

            # 3. Use LLM to review the fuzzy matches
            if fuzzy_match_suggestions and llm_helper:
                print(f"Reviewing {len(fuzzy_match_suggestions)} fuzzy matches with LLM...")
                confirmed_matches, rejected_matches = await llm_orchestrator.run_llm_fuzzy_match_review_pass(
                    llm_helper, fuzzy_match_suggestions, time_period_context, mod_context, args.llm_threads, tools, tool_executor
                )
                for match in confirmed_matches:
                    group_data = faction_culture_map.get(match['suggested_group_key'])
                    if group_data is None:
                        print(f"  - WARNING: LLM confirmed match for '{match['faction_name']}' references unknown group key '{match['suggested_group_key']}'. Skipping.")
                        unmatched_factions.append(match['faction_name'])
                        continue
                    faction_to_json_map[match['faction_name']] = group_data
                    print(f"  - LLM confirmed fuzzy match: '{match['faction_name']}' -> '{match['suggested_group_key']}'.")
                # Add rejected factions back to the unmatched pool for the next step
                for match in rejected_matches:
                    unmatched_factions.append(match['faction_name'])
                    print(f"  - LLM rejected fuzzy match: '{match['faction_name']}' -> '{match['suggested_group_key']}'.")

            # 4. Use LLM for semantic matching on any remaining factions
            if unmatched_factions and llm_helper:
                print(f"Found {len(unmatched_factions)} factions remaining after fuzzy matching and review. Attempting LLM-based matching...")
                llm_matches = await llm_orchestrator.run_llm_json_group_matching_pass(
                    llm_helper, unmatched_factions, available_group_keys, time_period_context, mod_context, args.llm_threads,
                    faction_to_culture_list_map=faction_to_culture_list_map,
                    faction_to_heritages_map=faction_to_heritages_map,
                    screen_name_to_faction_key_map=screen_name_to_faction_key_map,
                    faction_culture_map=faction_culture_map,
                    tools=tools, tool_executor=tool_executor
                )

                # Review LLM matches before applying them, same as fuzzy matches
                if llm_matches:
                    llm_match_suggestions = [
                        {'faction_name': fname, 'suggested_group_key': gkey}
                        for fname, gkey in llm_matches.items()
                    ]
                    print(f"Reviewing {len(llm_match_suggestions)} LLM group matches...")
                    confirmed_llm, rejected_llm = await llm_orchestrator.run_llm_fuzzy_match_review_pass(
                        llm_helper, llm_match_suggestions, time_period_context, mod_context, args.llm_threads, tools, tool_executor
                    )
                    confirmed_names = set()
                    for match in confirmed_llm:
                        group_data = faction_culture_map.get(match['suggested_group_key'])
                        if group_data is None:
                            print(f"  - WARNING: LLM group match for '{match['faction_name']}' references unknown group key '{match['suggested_group_key']}'. Skipping.")
                            continue
                        faction_to_json_map[match['faction_name']] = group_data
                        confirmed_names.add(match['faction_name'])
                        print(f"  - Mapped faction '{match['faction_name']}' to JSON group '{match['suggested_group_key']}' via LLM (reviewed).")
                    for match in rejected_llm:
                        print(f"  - LLM group match REJECTED on review: '{match['faction_name']}' -> '{match['suggested_group_key']}'.")
                    # Update unmatched_factions list (rejected matches fall through to reverse lookup)
                    unmatched_factions = [f for f in unmatched_factions if f not in confirmed_names]
                else:
                    unmatched_factions = [f for f in unmatched_factions if f not in llm_matches]

            # 5. Use reverse culture/heritage lookup as a final fallback
            if unmatched_factions:
                print(f"Found {len(unmatched_factions)} factions remaining. Using reverse culture/heritage lookup as final fallback...")
                culture_to_json_group_key_map = {}
                for group_key, group_data in faction_culture_map.items():
                    for culture_name in group_data.get("cultures", []):
                        culture_to_json_group_key_map[culture_name.lower()] = group_key
                    for heritage_name in group_data.get("heritages", []):
                        culture_to_json_group_key_map[heritage_name.lower()] = group_key

                for faction_name in unmatched_factions:
                    faction_cultures = faction_to_culture_list_map.get(faction_name, [])
                    # Union heritages across ALL keys sharing this screen name.
                    faction_heritages = []
                    for _fk in shared_utils.resolve_faction_keys(faction_name, screen_name_to_faction_key_map):
                        faction_heritages.extend(faction_to_heritages_map.get(_fk, []))

                    possible_group_keys = []
                    for culture in faction_cultures:
                        group_key = culture_to_json_group_key_map.get(culture.lower())
                        if group_key:
                            possible_group_keys.append(group_key)
                    for heritage in faction_heritages:
                        group_key = culture_to_json_group_key_map.get(heritage.lower())
                        if group_key:
                            possible_group_keys.append(group_key)

                    if possible_group_keys:
                        most_common_group_key = Counter(possible_group_keys).most_common(1)[0][0]
                        faction_to_json_map[faction_name] = faction_culture_map[most_common_group_key]
                        print(
                            f"  - Mapped faction '{faction_name}' to JSON group '{most_common_group_key}' via reverse culture lookup.")

            print(f"Successfully created {len(faction_to_json_map)} definitive faction-to-JSON mappings.")

        # --- Group 3: Data sources dependent on Group 1 & 2 results ---
        unit_variant_map = shared_utils.get_unit_variant_map(unit_variants_tables_dir, all_units, unit_to_tier_map)
        print("  -> Loaded unit_variant_map")
        variant_to_base_map = shared_utils.create_variant_to_base_map(unit_variant_map)

        # --- Clear LLM cache for excluded units to prevent them from being suggested ---
        if llm_helper and excluded_units_set:
            print(f"Clearing LLM cache for {len(excluded_units_set)} excluded units...")
            for unit_key in excluded_units_set:
                await llm_helper.clear_unit_from_cache(unit_key)
            asyncio.create_task(llm_helper.save_cache())  # Save the cache after clearing
            print("LLM cache cleared for excluded units.")

        # --- Final validation and print summaries for loaded data ---
        if not categorized_units: raise Exception("Could not load main unit data from TSV files. Aborting.")
        if general_units is None: raise Exception(
            "Warning: Could not load general-eligible units. General tags will not be processed correctly.")
        if not unit_categories: raise Exception(
            "Warning: Could not load unit categories. Category-based matching will be disabled.")
        if not unit_to_class_map: raise Exception(
            "Warning: Could not load unit classes. High-precision matching will be disabled.")
        if not unit_to_description_map: raise Exception(
            "Warning: Could not load unit descriptions. Thematic matching will be less accurate.")
        if not unit_to_training_level: raise Exception(
            "Warning: Could not load unit training levels. Levy identification will be less accurate.")
        if not faction_key_to_screen_name_map: raise Exception(
            "Warning: Could not load faction key to screen name map. Faction name validation will be skipped.")
        if not unit_to_faction_key_map: raise Exception(
            "Warning: Could not load unit to faction key map. Faction name validation will be skipped.")
        if not unit_variant_map and tier_arg: raise Exception(
            f"Tier '{tier_arg}' was specified, but no unit variant data was loaded. Tier-based selection will be disabled.")
        if not ck3_maa_definitions: raise Exception(
            "Warning: Could not load CK3 Men-at-Arms definitions. MAA processing will be limited.")

        # --- LLM Mapping Update Logic ---
        if (args.use_llm or args.llm_update_mappings_only) and args.llm_cache_tag:
            print("\nChecking for new CK3 Men-at-Arms types to map...")
            all_ck3_maa_definitions = set(ck3_maa_definitions.keys())
            missing_types = all_ck3_maa_definitions - set(mappings.CK3_TYPE_TO_ATTILA_ROLES.keys())
            if missing_types:
                print(f"Found {len(missing_types)} new CK3 MAA types: {', '.join(sorted(list(missing_types)))}")
                all_attila_classes = set(unit_to_class_map.values())
                all_attila_roles = set(categorized_units.keys())
                all_attila_max_categories = set(mappings.MAX_TO_CATEGORY.keys())
                llm_requests = []
                for maa_definition_name in sorted(list(missing_types)):
                    internal_type = ck3_maa_definitions.get(maa_definition_name)
                    llm_requests.append({
                        'ck3_maa_definition': maa_definition_name,
                        'ck3_internal_type': internal_type, 'attila_classes': list(all_attila_classes),
                        'attila_roles': list(all_attila_roles), 'attila_max_categories': list(all_attila_max_categories)
                    })
                mapping_helper = llm_helper
                if mapping_helper and not mapping_helper.network_calls_enabled:
                    print(
                        "  -> Main LLM Helper has network calls disabled for unit replacement. Initializing a temporary LLM Helper for mapping updates.")
                    try:
                        from mapper_tools.llm_helper import LLMHelper
                        mapping_helper = LLMHelper(
                            cache_dir=args.llm_cache_dir, llm_config=llm_config, cache_tag=args.llm_cache_tag,
                            force_refresh=args.llm_force_refresh,
                            units_to_recache=units_to_recache, excluded_units_set=excluded_units_set,
                            network_calls_enabled=True, use_g4f=args.g4f,
                            llm_threads=args.llm_threads, skills_paths=skills_paths, excluded_skills=excluded_skills,
                            mcp_servers_config=llm_config.get('mcp_servers')
                        )
                    except Exception as e:
                        print(
                            f"  -> ERROR: Could not initialize temporary LLM Helper for mapping updates: {e}. Skipping mapping updates.")
                        mapping_helper = None
                if mapping_helper:
                    new_mappings = await llm_orchestrator.run_llm_maa_mapping_pass(
                        mapping_helper, llm_requests, time_period_context, mod_context, args.llm_threads, tools=tools, tool_executor=tool_executor
                    )
                    if new_mappings:
                        print(f"LLM provided {len(new_mappings)} new mappings. Updating and saving...")
                        updated = False
                        for ck3_type, mapping_data in new_mappings.items():
                            # Store as a LIST: every consumer expects an iterable of classes;
                            # a bare string would char-sort in sorted(expected) and substring-match in `in` checks.
                            attila_class_val = mapping_data['attila_class']
                            mappings.CK3_TYPE_TO_ATTILA_CLASS[ck3_type] = (
                                list(attila_class_val) if isinstance(attila_class_val, (list, tuple)) else [attila_class_val]
                            )
                            mappings.CK3_TYPE_TO_ATTILA_ROLES[ck3_type] = mapping_data['attila_roles']
                            mappings.CK3_TYPE_TO_ATTILA_MAX_CATEGORY[ck3_type] = mapping_data['attila_max_category']
                            updated = True
                        if updated:
                            mappings.save_mappings()
                    else:
                        print("LLM did not provide any valid new mappings.")
                else:
                    print("Skipping LLM mapping updates due to initialization error.")
            else:
                print("All CK3 MAA types are already present in the mappings file.")

        # --- Print final load summaries ---
        print(f"Loaded {len(categorized_units)} categorized units from TSV files.")
        print(f"Loaded {len(general_units)} unique general-eligible units.")
        print(f"Loaded {len(unit_categories)} unit categories from land_units TSV files.")
        print(f"Loaded {len(unit_to_class_map)} unit class mappings from land_units TSV files.")
        print(f"Loaded {len(unit_to_description_map)} unit descriptions from land_units TSV files.")
        print(f"Loaded num_guns for {len(unit_to_num_guns_map)} units from land_units.tsv.")
        print(f"Loaded {len(unit_to_training_level)} unit training levels from land_units TSV files.")
        print(f"Loaded {len(faction_key_to_screen_name_map)} faction key to screen name mappings.")
        print(f"Loaded {len(unit_to_faction_key_map)} unit to faction key mappings.")
        print(f"Loaded {len(unit_variant_map)} base units with variants from unit_variants TSV files.")
        print(f"Loaded {len(variant_to_base_map)} variant to base unit mappings.")
        print(f"Loaded {len(ck3_maa_definitions)} CK3 Men-at-Arms definitions.")

        # faction_to_heritages_map already defined above; duplicate removed.

        faction_elite_units = defaultdict(set)

        # --- NEW: Populate faction_elite_units ---
        print("\nIdentifying elite units for each faction...")
        temp_faction_pool_cache = {}  # Use a temporary cache for this process

        sem_elites = asyncio.Semaphore(10)
        async def get_elite_units(f_name):
            async with sem_elites:
                working_pool, _, _ = await faction_xml_utils.get_cached_faction_working_pool(
                    f_name, temp_faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
                    faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
                    culture_to_factions_map, excluded_units_set, faction_to_heritage_map,
                    heritage_to_factions_map, faction_to_heritages_map, llm_helper=llm_helper,
                    time_period_context=time_period_context, astradb_client=astradb_client,
                    unit_to_screen_name_map=unit_to_screen_name_map, unit_to_class_map=unit_to_class_map,
                    unit_to_description_map=unit_to_description_map, llm_threads=args.llm_threads
                )
                elites = {unit_key for unit_key in working_pool if unit_to_training_level.get(unit_key) == 'elite'}
                return f_name, elites

        elite_tasks = [get_elite_units(name) for name in culture_factions]
        elite_results = await asyncio.gather(*elite_tasks)
        for faction_name, elites in elite_results:
            if elites:
                faction_elite_units[faction_name].update(elites)

        # Log a summary of what was found
        elite_unit_count = sum(len(units) for units in faction_elite_units.values())
        print(
            f"  -> Identified a total of {elite_unit_count} elite units across {len(faction_elite_units)} factions. These will be excluded from levy selection.")
        # --- END NEW ---

        # --- M3-fix (plan jev §20.3): free the temp pool cache now that the
        # elite-unit pass is done; it is never read again. ---
        _freed_elite = len(temp_faction_pool_cache)
        temp_faction_pool_cache.clear()
        print(f"  -> Freed temp pool caches ({_freed_elite} entries)")

        # --- NEW: Discover Faction Prefixes ---
        print("\nDiscovering common unit prefixes for each faction...")
        faction_to_prefix_map = {}
        temp_faction_pool_cache_for_prefix = {}  # Use a temporary cache

        sem_prefix = asyncio.Semaphore(10)
        async def get_prefix(f_name):
            async with sem_prefix:
                # We need the faction's specific unit pool to find a prefix.
                # Using restrict_to_faction_only=True is important here.
                unit_pool, _, _ = await faction_xml_utils.get_cached_faction_working_pool(
                    f_name, temp_faction_pool_cache_for_prefix, screen_name_to_faction_key_map,
                    faction_key_to_units_map,
                    faction_to_subculture_map, subculture_to_factions_map, screen_name_to_faction_key_map,
                    culture_to_factions_map, set(),  # No exclusions needed for prefix discovery
                    faction_to_heritage_map, heritage_to_factions_map, faction_to_heritages_map,
                    unit_to_screen_name_map=unit_to_screen_name_map,
                    unit_to_class_map=unit_to_class_map,
                    unit_to_description_map=unit_to_description_map,
                    restrict_to_faction_only=True, llm_helper=llm_helper,
                    time_period_context=time_period_context,
                    tools=tools, tool_executor=tool_executor
                )
                if unit_pool:
                    found_prefix = shared_utils.discover_faction_prefixes(f_name, unit_pool)
                    return f_name, found_prefix
                return f_name, None

        prefix_tasks = [get_prefix(name) for name in culture_factions]
        prefix_results = await asyncio.gather(*prefix_tasks)
        for faction_name, prefix in prefix_results:
            if prefix:
                faction_to_prefix_map[faction_name] = prefix
        print(f"  -> Discovered prefixes for {len(faction_to_prefix_map)} factions.")
        # --- END NEW ---

        # --- M3-fix (plan jev §20.3): free the prefix-discovery temp pool cache. ---
        _freed_prefix = len(temp_faction_pool_cache_for_prefix)
        temp_faction_pool_cache_for_prefix.clear()
        print(f"  -> Freed temp pool caches ({_freed_prefix} entries)")

        # --- NEW: Optimize data structures for memory ---
        data_to_optimize = {
            'culture_factions': culture_factions, 'all_units': all_units,
            'all_naval_land_units': all_naval_land_units, 'true_naval_units': true_naval_units,
            'general_units': general_units, 'excluded_units_set': excluded_units_set,
            'culture_to_factions_map': culture_to_factions_map,
            'faction_key_to_units_map': faction_key_to_units_map,
            'subculture_to_factions_map': subculture_to_factions_map,
            'heritage_to_factions_map': heritage_to_factions_map,
            'faction_to_culture_list_map': faction_to_culture_list_map,
            'categorized_units': categorized_units,
            'faction_to_heritages_map': faction_to_heritages_map,
            'land_to_naval_unit_map': land_to_naval_unit_map
        }
        optimized_data = optimize_data_structures(data_to_optimize)
        culture_factions = optimized_data['culture_factions']
        all_units = optimized_data['all_units']
        all_naval_land_units = optimized_data['all_naval_land_units']
        true_naval_units = optimized_data['true_naval_units']
        general_units = optimized_data['general_units']
        excluded_units_set = optimized_data['excluded_units_set']
        culture_to_factions_map = optimized_data['culture_to_factions_map']
        faction_key_to_units_map = optimized_data['faction_key_to_units_map']
        subculture_to_factions_map = optimized_data['subculture_to_factions_map']
        heritage_to_factions_map = optimized_data['heritage_to_factions_map']
        faction_to_culture_list_map = optimized_data['faction_to_culture_list_map']
        categorized_units = optimized_data['categorized_units']
        faction_to_heritages_map = optimized_data['faction_to_heritages_map']
        land_to_naval_unit_map = optimized_data['land_to_naval_unit_map']
        # --- END OPTIMIZATION ---

        is_submod_mode = bool(args.factions_xml_path_main_mod)
        main_mod_faction_maa_map = None
        factions_in_main_mod = set()
        if is_submod_mode:
            print(f"\n--- Submod Mode Enabled ---")
            print(f"Loading main mod faction data from: {args.factions_xml_path_main_mod}")
            main_mod_faction_maa_map = shared_utils.get_main_mod_faction_maa_map(args.factions_xml_path_main_mod)
            if main_mod_faction_maa_map:
                print(f"Loaded MenAtArm definitions for {len(main_mod_faction_maa_map)} factions from the main mod.")
                factions_in_main_mod = set(main_mod_faction_maa_map.keys())
            else:
                print("Warning: Could not load any faction data from the main mod's Factions.xml.")

        # --- NEW: Determine if this is a core file ---
        is_core_file = is_core_factions_file(args.factions_xml_path, root, is_submod_mode)
        if is_core_file:
            print(
                f"\nIdentified '{os.path.basename(args.factions_xml_path)}' as a CORE file. All unit types will be processed.")
        else:
            print(
                f"\nIdentified '{os.path.basename(args.factions_xml_path)}' as an ADD-ON file. Only MenAtArm tags will be processed.")

        # --- Main Execution Logic ---
        classification_map = {}
        run_fix = not args.review_rosters_only
        run_review = not args.fix_rosters_only and not args.skip_roster_review

        if not is_cache_valid:
            await run_cache_manager.save_checksums(current_checksums)

        print(f"\n--- Execution Plan ---")
        print(f"  -> Run Roster Fixing Pass: {run_fix}")
        print(f"  -> Run Roster Review Pass: {run_review}")
        print(f"----------------------\n")

        curation_results = {}
        review_faction_pool_cache = {}
        # --- Template Pool Initialization ---
        template_faction_unit_pool = all_units
        most_common_faction_key = None
        most_common_faction_name = shared_utils.get_most_common_faction_from_cultures(args.cultures_xml_path)
        if most_common_faction_name:
            most_common_faction_key = shared_utils.resolve_faction_key(most_common_faction_name, screen_name_to_faction_key_map)
            # Efficiency plan Step 2: keep the persistent pool cache loaded at startup; do not reset.
            template_faction_unit_pool, _, _ = await faction_xml_utils.get_cached_faction_working_pool(
                most_common_faction_name, faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
                faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
                culture_to_factions_map, excluded_units_set,
                faction_to_heritage_map, heritage_to_factions_map, faction_to_heritages_map,
                log_prefix="(Template Init)",
                llm_helper=llm_helper, time_period_context=time_period_context,
                astradb_client=astradb_client, unit_to_screen_name_map=unit_to_screen_name_map,
                unit_to_class_map=unit_to_class_map,
                unit_to_description_map=unit_to_description_map, llm_threads=args.llm_threads,
                curation_results=curation_results,
                tools=tools, tool_executor=tool_executor
            )
            if not template_faction_unit_pool:
                template_faction_unit_pool = all_units

        # --- NEW: Batched LLM Pool Curation ---
        progress.record_interval(PROGRESS_STEPS[2], False)
        progress.update(4, PROGRESS_STEPS[3])
        _log_mem(PROGRESS_STEPS[3])
        progress.record_interval(PROGRESS_STEPS[3], True)
        # Estimate LLM calls for the pool curation phase (batched, ~1 call per chunk)
        if llm_helper and llm_helper.network_calls_enabled:
            progress._estimated_remaining_llm_calls = max(progress._estimated_remaining_llm_calls, 200)
        if llm_helper and llm_helper.network_calls_enabled:
            print("\n--- Collecting Factions for Batched LLM Pool Curation ---")
            curation_requests = []
            # Efficiency plan Step 2: reuse the persistent pool cache loaded at startup.
            sem_curation = asyncio.Semaphore(10)
            async def prep_curation(f_name):
                async with sem_curation:
                    # We call get_cached_faction_working_pool with llm_helper=None to get the purely procedural pool
                    # without triggering the recursive, single-faction curation call.
                    working_pool, _, _ = await faction_xml_utils.get_cached_faction_working_pool(
                        f_name, faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
                        faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
                        culture_to_factions_map, excluded_units_set,
                        faction_to_heritage_map, heritage_to_factions_map, faction_to_heritages_map,
                        log_prefix="(Curation Prep)",
                        restrict_to_faction_only=False, llm_helper=None,
                        unit_to_screen_name_map=unit_to_screen_name_map,
                        unit_to_class_map=unit_to_class_map,
                        unit_to_description_map=unit_to_description_map
                    )
                    return f_name, working_pool

            prep_tasks = [prep_curation(name) for name in culture_factions]
            prep_results = await asyncio.gather(*prep_tasks)

            pool_groups = {}
            for faction_name, working_pool in prep_results:
                if working_pool:
                    faction_key = shared_utils.resolve_faction_key(faction_name, screen_name_to_faction_key_map)
                    subculture = faction_to_subculture_map.get(faction_key)
                    heritage = faction_to_heritage_map.get(faction_name)
                    # Group factions with the exact same pool and cultural profile
                    pool_hash = hash((subculture, heritage, frozenset(working_pool)))
                    if pool_hash not in pool_groups:
                        pool_groups[pool_hash] = {
                            "subculture": subculture,
                            "heritage": heritage,
                            "working_pool": working_pool,
                            "faction_names": []
                        }
                    pool_groups[pool_hash]["faction_names"].append(faction_name)

            CURATION_CHUNK_SIZE = 100
            for p_hash, group_data in pool_groups.items():
                factions = group_data["faction_names"]
                working_pool = group_data["working_pool"]
                subculture = group_data["subculture"]
                heritage = group_data["heritage"]
                # Build the full, sorted detail list once.
                sorted_units = sorted(list(working_pool))
                all_details = [
                    f"Key: {k}, Name: {unit_to_screen_name_map.get(k, k)}, Class: {unit_to_class_map.get(k, 'N/A')}"
                    for k in sorted_units
                ]
                # Chunk large pools so each LLM call reviews a bounded number of units.
                # Curation is a per-unit decision, so chunking preserves quality while
                # keeping each prompt small (faster generation, fewer timeouts/retries).
                # Chunks for the same pool share faction_names and run in parallel.
                num_chunks = max(1, (len(all_details) + CURATION_CHUNK_SIZE - 1) // CURATION_CHUNK_SIZE)
                for chunk_idx in range(num_chunks):
                    start = chunk_idx * CURATION_CHUNK_SIZE
                    end = start + CURATION_CHUNK_SIZE
                    req_id = f"pool_curation_group|{p_hash}|chunk_{chunk_idx}"
                    req_obj = {
                        'id': req_id,
                        'faction_names': factions,
                        'subculture': subculture,
                        'heritage': heritage,
                        'working_pool_details': all_details[start:end],
                        'validation_pool': sorted_units[start:end]
                    }
                    req_obj['cache_key'] = llm_helper.get_request_hash_id(req_obj)
                    curation_requests.append(req_obj)

            if curation_requests:
                curation_results = await llm_orchestrator.run_batch_llm_pool_curation_pass(
                    llm_helper, curation_requests, time_period_context, mod_context, args.llm_threads,
                    tools=None, tool_executor=None  # Disable tools to dramatically speed up this high-token pass
                )

        # --- NEW: Determine if this is a core file ---
        is_core_file = is_core_factions_file(args.factions_xml_path, root, is_submod_mode)
        if is_core_file:
            print(
                f"\nIdentified '{os.path.basename(args.factions_xml_path)}' as a CORE file. All unit types will be processed.")
        else:
            print(
                f"\nIdentified '{os.path.basename(args.factions_xml_path)}' as an ADD-ON file. Only MenAtArm tags will be processed.")

        if args.format_xml_only:
            await format_factions_xml_only(
                args.factions_xml_path,
                all_units,
                excluded_units_set,
                ck3_maa_definitions,
                unit_to_class_map,
                unit_categories,
                unit_to_num_guns_map,
                args.no_siege,
                is_submod_mode=is_submod_mode,
                unit_stats_map=unit_stats_map,
                no_garrison=args.no_garrison,
                unit_to_training_level=unit_to_training_level,
                screen_name_to_faction_key_map=screen_name_to_faction_key_map,
                faction_to_subculture_map=faction_to_subculture_map,
                most_common_faction_key=most_common_faction_key,
                faction_key_to_screen_name_map=faction_key_to_screen_name_map,
                culture_to_factions_map=culture_to_factions_map,
                faction_to_heritage_map=faction_to_heritage_map,
                heritage_to_factions_map=heritage_to_factions_map,
                faction_to_heritages_map=faction_to_heritages_map,
                no_subculture=args.no_subculture,
                faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map,
                llm_cache_tag=args.llm_cache_tag, run_id=run_id
            )
            return

        # NEW: Capture initial XML state to detect structural changes
        initial_xml_hash = hashlib.sha256(ET.tostring(root, encoding='utf-8')).hexdigest()

        # --- Global Thematic MAA Resolution ---
        if llm_helper:
            xml_maa_types = {maa.get('type') for maa in root.findall('.//MenAtArm') if maa.get('type')}
            all_maa_types = set(ck3_maa_definitions.keys()).union(xml_maa_types)
            classification_map = await llm_orchestrator.run_llm_maa_classification_pass(
                llm_helper, all_maa_types, time_period_context, mod_context, args.llm_threads, tools=tools, tool_executor=tool_executor
            )

        # --- Unit Permission Inference Pass ---
        # Orphan units (in land_units but absent from the custom-battle-permissions
        # tables) carry no faction-permission info. Build a table-derived map, then
        # procedurally infer the remainder by unit-key prefix, then LLM-infer what is
        # left. Rendered as 'Permitted:' annotations on candidate rows in LLM prompts.
        if llm_helper:
            table_permitted = shared_utils.build_unit_permitted_factions_map(
                faction_key_to_units_map, faction_key_to_screen_name_map
            )
            llm_helper.unit_permitted_factions_map = table_permitted

            orphan_units = sorted(
                set(all_units) - set(unit_to_faction_key_map.keys()) - set(excluded_units_set)
            )
            if orphan_units:
                print(f"\n--- Unit Permission Inference: {len(orphan_units)} orphan unit(s) lack table permissions ---")
                inferred = shared_utils.infer_faction_permissions_by_prefix(
                    orphan_units, faction_key_to_units_map, screen_name_to_faction_key_map
                )
                if inferred:
                    print(f"  -> Procedural prefix inference resolved {len(inferred)} orphan unit(s).")

                remaining_orphans = [u for u in orphan_units if u not in inferred]
                if remaining_orphans and llm_helper.network_calls_enabled:
                    llm_inferred = await llm_orchestrator.run_llm_unit_permission_inference_pass(
                        llm_helper, remaining_orphans, set(faction_key_to_screen_name_map.values()),
                        time_period_context, mod_context, args.llm_threads,
                        tools=tools, tool_executor=tool_executor
                    )
                    inferred.update(llm_inferred)

                # Filter inferred entries through the global exclusion set (table wins).
                llm_helper.unit_permitted_factions_inferred_map = {
                    # M4-fix: tuple values so the read-only permission map matches
                    # the table-derived map's memory footprint.
                    u: tuple(f) for u, f in inferred.items() if u not in excluded_units_set
                }
                print(f"  -> Permission inference complete: {len(llm_helper.unit_permitted_factions_inferred_map)} inferred, {len(table_permitted)} table-derived.")
            else:
                print("\n--- Unit Permission Inference: no orphan units; skipping. ---")

        if run_fix:
            progress.record_interval(PROGRESS_STEPS[3], False)
            progress.update(5, PROGRESS_STEPS[4])
            # OPTIMIZATION (plan §17.2): memory cleanup checkpoint at the phase
            # boundary — release transient objects from the previous phase before
            # the roster-fixing pass allocates its per-faction working pools.
            gc.collect()
            _log_mem(PROGRESS_STEPS[4])
            progress.record_interval(PROGRESS_STEPS[4], True)
            # Roster fixing includes the LLM unit assignment pass; estimate remaining calls
            if llm_helper and llm_helper.network_calls_enabled:
                progress._estimated_remaining_llm_calls = max(progress._estimated_remaining_llm_calls, 500)
            step_name = "roster_fixing"
            if step_name not in completed_steps:
                print("\n--- Starting Roster Fixing Pass ---")
                fix_changes, tree, root, faction_pool_cache = await process_units_xml(
                    units_xml_path=args.factions_xml_path, tree=tree, root=root, cultures_xml_path=args.cultures_xml_path,
                    categorized_units=categorized_units, all_units=all_units, general_units=general_units, unit_categories=unit_categories,
                    mod_context=mod_context, faction_key_to_screen_name_map=faction_key_to_screen_name_map,
                    unit_to_faction_key_map=unit_to_faction_key_map, template_faction_unit_pool=template_faction_unit_pool,
                    culture_factions=culture_factions, tier=tier_arg, unit_variant_map=unit_variant_map,
                    unit_to_tier_map=unit_to_tier_map, variant_to_base_map=variant_to_base_map,
                    unit_to_training_level=unit_to_training_level, ck3_maa_definitions=ck3_maa_definitions,
                    screen_name_to_faction_key_map=screen_name_to_faction_key_map,
                    faction_key_to_units_map=faction_key_to_units_map, submod_tag=args.submod_tag,
                    excluded_factions=excluded_factions_set, unit_to_class_map=unit_to_class_map,
                    faction_to_subculture_map=faction_to_subculture_map,
                    subculture_to_factions_map=subculture_to_factions_map,
                    culture_to_factions_map=culture_to_factions_map,
                    unit_to_description_map=unit_to_description_map, unit_stats_map=unit_stats_map,
                    faction_culture_map=faction_culture_map, llm_helper=llm_helper,
                    excluded_units_set=excluded_units_set, unit_to_num_guns_map=unit_to_num_guns_map,
                    llm_batch_size=args.llm_batch_size, no_siege=args.no_siege,
                    no_subculture=args.no_subculture, no_garrison=args.no_garrison,
                    most_common_faction_key=most_common_faction_key,
                    main_mod_faction_maa_map=main_mod_faction_maa_map, llm_threads=args.llm_threads,
                    faction_to_heritage_map=faction_to_heritage_map,
                    heritage_to_factions_map=heritage_to_factions_map,
                    faction_to_heritages_map=faction_to_heritages_map,
                    first_pass_threshold=args.first_pass_threshold, is_submod_mode=is_submod_mode,
                    submod_addon_tag=args.submod_addon_tag, faction_to_json_map=faction_to_json_map,
                    time_period_context=time_period_context,
                    force_procedural_recache=args.force_procedural_recache, is_core_file=is_core_file,
                    factions_in_main_mod=factions_in_main_mod, faction_elite_units=faction_elite_units,
                    faction_to_culture_list_map=faction_to_culture_list_map, naval=args.naval,
                    all_naval_land_units=all_naval_land_units, land_to_naval_unit_map=land_to_naval_unit_map,
                    naval_unit_details_map=naval_unit_details_map, true_naval_units=true_naval_units,
                    unit_to_screen_name_map=unit_to_screen_name_map, llm_config=llm_config,
                    astradb_client=astradb_client, faction_to_prefix_map=faction_to_prefix_map,
                    classification_map=classification_map, llm_cache_tag=args.llm_cache_tag,
                    tools=tools, tool_executor=tool_executor, run_cache_manager=run_cache_manager,
                    completed_steps=completed_steps, faction_pool_cache=faction_pool_cache,
                    prefix_excluded_units=prefix_excluded_units,
                    unit_to_land_unit_map=unit_to_land_unit_map
                )
                total_changes += fix_changes
                # Efficiency plan Step 2: incremental pool-cache save so an interrupted
                # run still reuses the pools computed up to this checkpoint.
                if run_cache_manager and faction_pool_cache:
                    await run_cache_manager.save_pool_cache(faction_pool_cache)
                await run_cache_manager.save_xml_checkpoint(step_name, tree)
            else:
                print("\n--- Skipping Roster Fixing Pass (already completed) ---")
                tree = await run_cache_manager.load_xml_checkpoint(step_name)
                root = tree.getroot()

        # Derive the authoritative set of thematic MAA types: module constant + LLM classification map
        thematic_maa_types = set(mappings.CK3_MAA_TYPES_THEMATIC)
        if classification_map:
            thematic_maa_types.update(k for k, v in classification_map.items() if v == 'thematic')

        # Route siege-weapon MAA types to the thematic global pool. Many faction
        # pools contain zero art_* units, so class-gating these types guarantees
        # rejection; the thematic machinery already exempts them from class validation.
        if ck3_maa_definitions:
            siege_thematic = {mt for mt, internal in ck3_maa_definitions.items() if internal == 'siege_weapon'}
            if siege_thematic:
                thematic_maa_types.update(siege_thematic)
                print(f"  -> Routed {len(siege_thematic)} siege-weapon MAA type(s) to thematic global-pool review.")

        # Ensure all core tags exist (including minimum 3 Levies per faction).
        # We run this BEFORE review so any global fallbacks (like fuzzy matching) get audited by the LLM.
        print("\nPadding missing structural tags prior to LLM review...")
        structural_fixes = 0
        if is_core_file:
            structural_fixes += faction_xml_utils.ensure_generals_tags_exist(
                root, all_units=all_units, unit_to_training_level=unit_to_training_level,
                unit_categories=unit_categories, unit_to_class_map=unit_to_class_map,
                faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map
            )
            structural_fixes += faction_xml_utils.ensure_knights_tags_exist(
                root, all_units=all_units, unit_to_training_level=unit_to_training_level,
                unit_categories=unit_categories, unit_to_class_map=unit_to_class_map,
                faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map
            )
            structural_fixes += faction_xml_utils.ensure_levies_tags_exist(
                root, all_units=all_units, unit_to_training_level=unit_to_training_level,
                unit_categories=unit_categories, unit_to_class_map=unit_to_class_map,
                faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map
            )
            structural_fixes += faction_xml_utils.ensure_unique_levy_keys(
                root, all_units=all_units, unit_to_training_level=unit_to_training_level,
                unit_categories=unit_categories, unit_to_class_map=unit_to_class_map
            )
            if not args.no_garrison:
                structural_fixes += faction_xml_utils.ensure_garrisons_tags_exist(
                    root, all_units=all_units, unit_to_training_level=unit_to_training_level, unit_categories=unit_categories,
                    unit_to_class_map=unit_to_class_map,
                    faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map
                )
        if structural_fixes > 0:
            total_changes += structural_fixes
            print(f"Applied {structural_fixes} structural fixes (missing core tags / minimum Levies).")

        # DB integrity repair right before review
        invalid_keys = faction_xml_utils.validate_unit_keys_against_db(root, all_units)
        if invalid_keys:
            print(f"\n--- WARNING: Found {len(invalid_keys)} unit keys not present in the Attila DB. Repairing before review... ---")
            repaired = faction_xml_utils.repair_invalid_unit_keys(
                root, all_units, unit_to_training_level, unit_categories, unit_to_class_map, ck3_maa_definitions,
                faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map
            )
            total_changes += repaired
            print(f"  -> Successfully repaired {repaired} invalid keys.")

        if run_review:
            progress.record_interval(PROGRESS_STEPS[4], False)
            progress.update(6, PROGRESS_STEPS[5])
            # OPTIMIZATION (plan §17.2): memory cleanup checkpoint at the phase
            # boundary — release the roster-fixing pass's transient pools before
            # the (heaviest) LLM review phase allocates its own.
            gc.collect()
            _log_mem(PROGRESS_STEPS[5])
            progress.record_interval(PROGRESS_STEPS[5], True)
            # Roster review is the heaviest LLM phase; estimate remaining calls
            if llm_helper and llm_helper.network_calls_enabled:
                progress._estimated_remaining_llm_calls = max(progress._estimated_remaining_llm_calls, 1000)
            step_name = "roster_review"
            # Initialize these here so the Final Validation and Cleanup section below
            # always has valid values, even when the LLM review pass is skipped
            # (LLM unavailable / network disabled) or the step was already completed.
            review_faction_pool_cache = await run_cache_manager.load_typed_json_cache("review_pool_cache") if run_cache_manager else {}
            if step_name not in completed_steps:
                if not llm_helper or not llm_helper.network_calls_enabled:
                    print("\n--- Skipping LLM Roster Review Pass ---")
                    print(
                        "ERROR: LLM Roster Review requires --use-llm and --llm-cache-tag to be configured with network calls enabled.")
                else:
                    for i in range(args.roster_review_passes):
                        print(f"\n--- Starting LLM Roster Review Pass {i + 1}/{args.roster_review_passes} ---")

                        if tree is None or root is None:
                            print(f"CRITICAL ERROR: XML tree not available for review pass. Aborting.")
                            raise Exception("XML tree not available for review.")

                        print("\n--- Pre-Review Cleanup: Running initial XML cleaning pass ---")
                        _run_initial_xml_cleaning_pass(root, excluded_units_set, all_units)

                        if not is_core_file:
                            print(
                                f"\nReviewing '{os.path.basename(args.factions_xml_path)}' as an ADD-ON file. Removing and ignoring core tags.")
                            faction_xml_utils.remove_core_tags_from_addon_file(root)

                        if excluded_units_set:
                            print("\n--- Pre-Review Cleanup: Removing Excluded Units ---")
                            keys_removed_for_review = faction_xml_utils.remove_excluded_unit_keys(root, excluded_units_set)
                            if keys_removed_for_review > 0:
                                print(
                                    f"Removed {keys_removed_for_review} keys for excluded units to force re-evaluation during review.")

                        # Efficiency plan Step 2: reuse persisted review pool cache instead of resetting.
                        if not review_faction_pool_cache and run_cache_manager:
                            review_faction_pool_cache = await run_cache_manager.load_typed_json_cache("review_pool_cache")
                        print("\n--- Pre-Review: Synchronizing Faction Structure ---")
                        faction_sync_count = await faction_xml_utils.sync_faction_structure_from_default(
                            root, categorized_units, unit_categories, general_units, template_faction_unit_pool, all_units,
                            tier_arg, unit_variant_map, unit_to_tier_map, variant_to_base_map, ck3_maa_definitions,
                            screen_name_to_faction_key_map, faction_key_to_units_map, unit_to_class_map,
                            faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
                            culture_to_factions_map=culture_to_factions_map,
                            unit_to_description_map=unit_to_description_map, time_period_context=time_period_context,
                            mod_context=mod_context,
                            unit_stats_map=unit_stats_map, main_mod_faction_maa_map=main_mod_faction_maa_map,
                            excluded_units_set=excluded_units_set, faction_pool_cache=review_faction_pool_cache,
                            faction_to_heritage_map=faction_to_heritage_map,
                            heritage_to_factions_map=heritage_to_factions_map,
                            faction_to_heritages_map=faction_to_heritages_map,
                            unit_to_training_level=unit_to_training_level,
                            is_core_file=is_core_file
                        )
                        if faction_sync_count > 0:
                            print(f"Synchronized {faction_sync_count} missing tags to ensure structural integrity.")
                            all_faction_elements_review = list(root.findall('Faction'))

                        review_changes, review_corrections = await llm_orchestrator.run_llm_roster_review_pass(
                            root, llm_helper, time_period_context, mod_context, args.llm_threads, args.llm_batch_size,
                            review_faction_pool_cache, all_units, excluded_units_set, screen_name_to_faction_key_map,
                            faction_key_to_units_map, faction_to_subculture_map, subculture_to_factions_map,
                            faction_key_to_screen_name_map, culture_to_factions_map, faction_to_heritage_map,
                            heritage_to_factions_map, faction_to_heritages_map, ck3_maa_definitions,
                            all_faction_elements=all_faction_elements_review,
                            is_core_file=is_core_file,
                            faction_to_prefix_map=faction_to_prefix_map,
                            unit_to_tier_map=unit_to_tier_map,
                            unit_to_class_map=unit_to_class_map,
                            unit_categories=unit_categories,
                            unit_to_training_level=unit_to_training_level,
                            tools=tools,
                            tool_executor=tool_executor,
                            thematic_maa_types=thematic_maa_types,
                            faction_to_json_map=faction_to_json_map,
                            faction_culture_map=faction_culture_map
                        )
                        total_changes += review_changes

                        # --- Phase 3 (plan 4.3): every applied review correction is a
                        # rejection of the OLD unit for that slot. Feed it back into
                        # memory so the pair can be pre-emptively excluded next run.
                        if args.llm_cache_tag and review_corrections:
                            _rej_mem = reflection_passes.load_memory(args.llm_cache_tag, cache_dir=args.llm_cache_dir)
                            _n_rej = 0
                            for (_f_name, _tag, _old_key, _new_key) in review_corrections:
                                _n_rej += reflection_passes.record_review_rejection(
                                    _rej_mem, _f_name, f"{_tag}", _old_key, "review_correction", run_id)
                                # plan jev task 9.1: mirror the rejection into the laya learner dataset
                                reflection_passes.feed_rejection_to_laya_learner(
                                    _f_name, f"{_tag}", _old_key, "review_correction", run_id, args.llm_cache_tag, args.llm_cache_dir)
                            if _n_rej:
                                print(f"  -> Phase 3 feedback: recorded {_n_rej} review rejection(s) for next-run exclusion.")
                                asyncio.create_task(reflection_passes.save_memory(_rej_mem, args.llm_cache_tag, cache_dir=args.llm_cache_dir))

                        if review_changes == 0 and i > 0:
                            print(f"\nReview pass {i + 1} made no new corrections. Ending review cycle early.")
                            break

                    # Final procedural cleanup after all review passes
                    print("\nRunning final procedural cleanup pass after review...")
                    # Remove duplicate keyed units (same key reused in the same rank/level slot)
                    # before duplicate-fixing and percentage normalization run.
                    keyed_duplicates_removed = faction_xml_utils.remove_duplicate_keyed_units(root)
                    total_changes += keyed_duplicates_removed
                    # Collapse same-rank General/Knights duplicates (different keys) before duplicate-fixing.
                    ranked_duplicates_removed = faction_xml_utils.remove_duplicate_ranked_units(root)
                    total_changes += ranked_duplicates_removed
                    duplicate_levy_changes = await faction_xml_utils.fix_duplicate_levy_units(
                        root=root, faction_pool_cache=review_faction_pool_cache,
                        screen_name_to_faction_key_map=screen_name_to_faction_key_map,
                        faction_key_to_units_map=faction_key_to_units_map,
                        faction_to_subculture_map=faction_to_subculture_map,
                        subculture_to_factions_map=subculture_to_factions_map,
                        faction_key_to_screen_name_map=faction_key_to_screen_name_map,
                        culture_to_factions_map=culture_to_factions_map, excluded_units_set=excluded_units_set,
                        faction_to_heritage_map=faction_to_heritage_map, heritage_to_factions_map=heritage_to_factions_map,
                        faction_to_heritages_map=faction_to_heritages_map, unit_to_training_level=unit_to_training_level,
                        unit_categories=unit_categories, faction_elite_units=faction_elite_units,
                        unit_to_class_map=unit_to_class_map,
                        llm_helper=llm_helper, time_period_context=time_period_context,
                        unit_to_screen_name_map=unit_to_screen_name_map,
                        unit_to_description_map=unit_to_description_map,
                        all_units=all_units, faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map
                    )
                    duplicate_garrison_changes = await faction_xml_utils.fix_duplicate_garrison_units(
                        root=root, faction_pool_cache=review_faction_pool_cache,
                        screen_name_to_faction_key_map=screen_name_to_faction_key_map,
                        faction_key_to_units_map=faction_key_to_units_map,
                        faction_to_subculture_map=faction_to_subculture_map,
                        subculture_to_factions_map=subculture_to_factions_map,
                        faction_key_to_screen_name_map=faction_key_to_screen_name_map,
                        culture_to_factions_map=culture_to_factions_map, excluded_units_set=excluded_units_set,
                        faction_to_heritage_map=faction_to_heritage_map, heritage_to_factions_map=heritage_to_factions_map,
                        faction_to_heritages_map=faction_to_heritages_map, unit_categories=unit_categories,
                        general_units=general_units, unit_to_class_map=unit_to_class_map,
                        unit_to_training_level=unit_to_training_level,
                        llm_helper=llm_helper, time_period_context=time_period_context,
                        unit_to_screen_name_map=unit_to_screen_name_map,
                        unit_to_description_map=unit_to_description_map,
                        all_units=all_units, faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map
                    )
                    total_changes += duplicate_levy_changes + duplicate_garrison_changes

                    print("\nRunning attribute management pass after review...")
                    s, se, ng, m = _run_attribute_management_pass(
                        root, ck3_maa_definitions, unit_to_class_map, unit_categories, unit_to_num_guns_map, args.no_siege,
                        all_faction_elements_review
                    )
                    if s + se + ng + m > 0:
                        total_changes += s + se + ng + m
                        print(
                            f"  -> Applied {s} siege, {se} siege_engine_per_unit, {ng} num_guns, and {m} max attribute changes.")
                    # Efficiency plan Step 2: persist the review pool cache so the next run reuses it.
                    if run_cache_manager and review_faction_pool_cache:
                        await run_cache_manager.save_typed_json_cache("review_pool_cache", review_faction_pool_cache)
                    await run_cache_manager.save_xml_checkpoint(step_name, tree)

                # --- Post-apply safety net: remove residual JSON-excluded units (Q2) ---
                # After review application, scan each faction's core + non-thematic MAA
                # slots for residual violators; remove their keys so the keyless-tag
                # refill pass in Final Validation and Cleanup replaces them procedurally.
                print("\n--- Post-Apply Safety Net: Scanning for JSON-Excluded Units ---")
                safety_net_removed = 0
                _safety_thematic = set(thematic_maa_types) if thematic_maa_types else set()
                for _sf in all_faction_elements_review:
                    _sf_name = _sf.get('name')
                    if not _sf_name or _sf_name == "Default":
                        continue
                    _sf_json_group = faction_to_json_map.get(_sf_name) if faction_to_json_map else None
                    _sf_maa_types = [m.get('type') for m in _sf.findall('MenAtArm') if m.get('type')]
                    _sf_applicable = faction_json_utils.get_applicable_json_exclusions(
                        _sf_name, _sf_json_group, faction_culture_map, all_units,
                        maa_types=_sf_maa_types
                    )
                    _sf_core = _sf_applicable['core']
                    _sf_maa = _sf_applicable['maa']
                    if not _sf_core and not _sf_maa:
                        continue
                    for _sf_tag in ['General', 'Knights', 'Levies', 'Garrison', 'MenAtArm']:
                        for _sf_el in _sf.findall(_sf_tag):
                            _sf_key = _sf_el.get('key')
                            if not _sf_key:
                                continue
                            if _sf_tag == 'MenAtArm':
                                if _sf_el.get('type') in _safety_thematic:
                                    continue  # Thematic MAA is exempt (Q3)
                                _sf_banned = _sf_maa.get(_sf_el.get('type'), set())
                            else:
                                _sf_banned = _sf_core
                            if _sf_banned and _sf_key in _sf_banned:
                                print(f"WARNING: JSON-excluded unit '{_sf_key}' found in faction '{_sf_name}' <{_sf_tag}>; removing key for procedural replacement.")
                                del _sf_el.attrib['key']
                                safety_net_removed += 1
                if safety_net_removed:
                    total_changes += safety_net_removed
                    print(f"  -> Safety net removed {safety_net_removed} JSON-excluded unit key(s); keyless-tag refill will replace them procedurally.")

                print("\n--- Final Validation and Cleanup after Review ---")
                perf_monitor.start_operation("Final Validation and Cleanup")
                structural_adds = await faction_xml_utils.ensure_required_tags_exist(
                    root, review_faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
                    faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
                    culture_to_factions_map, excluded_units_set, faction_to_heritage_map,
                    heritage_to_factions_map, faction_to_heritages_map,
                    general_units, unit_stats_map, unit_categories, unit_to_training_level,
                    faction_elite_units, ck3_maa_definitions, unit_to_class_map, unit_to_description_map,
                    categorized_units, unit_to_tier_map, all_units,
                    is_core_file=is_core_file,
                    faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map,
                    unit_to_screen_name_map=unit_to_screen_name_map,
                    llm_helper=llm_helper, time_period_context=time_period_context, mod_context=mod_context,
                    no_garrison=args.no_garrison, classification_map=classification_map
                )
                if structural_adds > 0:
                    total_changes += structural_adds
                    faction_xml_utils.reorganize_faction_children(root)

                populated, removed = await faction_xml_utils.populate_or_remove_keyless_tags(
                    root, review_faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
                    faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
                    culture_to_factions_map, excluded_units_set, faction_to_heritage_map,
                    heritage_to_factions_map, faction_to_heritages_map,
                    general_units, unit_stats_map, unit_categories, unit_to_training_level,
                    faction_elite_units, ck3_maa_definitions, unit_to_class_map, unit_to_description_map,
                    categorized_units, unit_to_tier_map, all_units,
                    faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map,
                    unit_to_screen_name_map=unit_to_screen_name_map,
                    llm_helper=llm_helper, time_period_context=time_period_context,
                    classification_map=classification_map
                )
                if populated > 0: total_changes += populated

                factions_to_remove = [f for f in root.findall('Faction') if 'name' not in f.attrib or not f.get('name')]
                if factions_to_remove:
                    for faction in factions_to_remove: root.remove(faction)

                faction_xml_utils.remove_zero_percentage_tags(root)
                unit_management.normalize_all_levy_percentages(root, all_faction_elements=all_faction_elements_review,
                                                               faction_to_prefix_map=faction_to_prefix_map,
                                                               unit_stats_map=unit_stats_map,
                                                               unit_to_class_map=unit_to_class_map,
                                                               faction_to_subculture_map=faction_to_subculture_map,
                                                               screen_name_to_faction_key_map=screen_name_to_faction_key_map)
                faction_xml_utils.reorganize_faction_children(root)
                if excluded_units_set:
                    faction_xml_utils.remove_excluded_unit_keys(root, excluded_units_set)

        perf_monitor.end_operation("Final Validation and Cleanup")

        if tree is not None and root is not None:
            progress.record_interval(PROGRESS_STEPS[5], False)
            progress.update(7, PROGRESS_STEPS[6])
            # OPTIMIZATION (plan §17.2): memory cleanup checkpoint at the phase
            # boundary — release the review phase's transient pools before the
            # final validation/save phase.
            gc.collect()
            _log_mem(PROGRESS_STEPS[6])
            progress.record_interval(PROGRESS_STEPS[6], True)
            # --- NEW: Final pass to remove duplicate MenAtArm tags ---
            print("\nRunning final validation to remove duplicate MenAtArm tags...")
            removed_duplicates = faction_xml_utils.remove_duplicate_men_at_arm_tags(root)
            if removed_duplicates > 0:
                total_changes += removed_duplicates
            # --- END NEW ---

            # --- Final Submod/Add-on Cleanup ---
            if is_submod_mode and not is_core_file:
                print("\nFinalizing add-on file: removing MenAtArm tags already present in the main mod...")
                maa_tags_removed_from_submod = faction_xml_utils.remove_maa_tags_present_in_main_mod(root,
                                                                                                     main_mod_faction_maa_map)
                if maa_tags_removed_from_submod > 0:
                    total_changes += maa_tags_removed_from_submod

            if total_changes > 0:
                progress.record_interval(PROGRESS_STEPS[6], False)
                progress.update(8, PROGRESS_STEPS[7])
                progress.record_interval(PROGRESS_STEPS[7], True)
                print(f"\n--- Finalizing and Saving XML File ({total_changes} total changes detected) ---")
                # Reorganize faction children to enforce order
                print("Reorganizing faction children to enforce element order...")
                faction_xml_utils.reorganize_faction_children(root)

                # Reorder attributes within all tags to a consistent order
                print("Reordering attributes within all tags to enforce consistent order...")
                faction_xml_utils.reorder_attributes_in_all_tags(root)

                # Ensure every faction has a subculture attribute (required by schema for main mod files)
                if not args.no_subculture:
                    subculture_fixes = faction_xml_utils.ensure_subculture_attributes(
                        root, screen_name_to_faction_key_map, faction_to_subculture_map, args.no_subculture,
                        most_common_faction_key, faction_key_to_screen_name_map, culture_to_factions_map,
                        faction_to_heritage_map, heritage_to_factions_map, faction_to_heritages_map
                    )
                    if subculture_fixes > 0:
                        print(f"  -> Assigned subculture attributes to {subculture_fixes} factions before save.")

                # Autofix any unit tags missing the required 'key' attribute before schema validation
                print("Checking for unit tags missing the required 'key' attribute...")
                keyless_populated, keyless_removed = await faction_xml_utils.populate_or_remove_keyless_tags(
                    root, review_faction_pool_cache, screen_name_to_faction_key_map, faction_key_to_units_map,
                    faction_to_subculture_map, subculture_to_factions_map, faction_key_to_screen_name_map,
                    culture_to_factions_map, excluded_units_set, faction_to_heritage_map,
                    heritage_to_factions_map, faction_to_heritages_map,
                    general_units, unit_stats_map, unit_categories, unit_to_training_level,
                    faction_elite_units, ck3_maa_definitions, unit_to_class_map, unit_to_description_map,
                    categorized_units, unit_to_tier_map, all_units,
                    faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map,
                    unit_to_screen_name_map=unit_to_screen_name_map,
                    llm_helper=llm_helper, time_period_context=time_period_context,
                    classification_map=classification_map
                )
                if keyless_populated > 0 or keyless_removed > 0:
                    total_changes += keyless_populated + keyless_removed
                    print(f"  -> Autofixed keyless tags: populated {keyless_populated} keys, removed {keyless_removed} un-populatable tags.")
                else:
                    print("  -> No keyless unit tags found.")

                # Ensure every <Levies> tag has a 'key' attribute before schema validation
                faction_xml_utils.ensure_levy_keys_present(
                    root, all_units=all_units, unit_to_training_level=unit_to_training_level,
                    unit_categories=unit_categories, unit_to_class_map=unit_to_class_map
                )

                # --- NEW: Fallback Review Round (G1/G2, Q2 default-on) ---
                # Global-pool fallback assignments stamped by the post-review cleanup
                # passes were never seen by the main review. Route them through the
                # same tournament machinery, then apply light cleanup and strip markers.
                fallback_round_results = []
                from mapper_tools import fallback_tracking
                if (fallback_tracking.has_fallback_markers(root)
                        and llm_helper and llm_helper.network_calls_enabled
                        and not getattr(args, 'skip_fallback_review', False)):
                    fallback_changes, fallback_round_results, fallback_corrections = await llm_orchestrator.run_fallback_review_pass(
                        root, llm_helper, time_period_context, mod_context,
                        review_faction_pool_cache, all_units, excluded_units_set, screen_name_to_faction_key_map,
                        faction_key_to_units_map, faction_to_subculture_map, subculture_to_factions_map,
                        faction_key_to_screen_name_map, culture_to_factions_map, faction_to_heritage_map,
                        heritage_to_factions_map, faction_to_heritages_map, ck3_maa_definitions,
                        faction_to_prefix_map=faction_to_prefix_map, unit_to_tier_map=unit_to_tier_map,
                        thematic_maa_types=thematic_maa_types, faction_to_json_map=faction_to_json_map,
                        faction_culture_map=faction_culture_map, tools=tools, tool_executor=tool_executor
                    )
                    total_changes += fallback_changes

                    # --- Phase 3 (plan 4.3): fallback-review rejections feed memory too.
                    if args.llm_cache_tag and fallback_corrections:
                        _fb_mem = reflection_passes.load_memory(args.llm_cache_tag, cache_dir=args.llm_cache_dir)
                        _n_fb = 0
                        for (_f_name, _tag, _old_key, _new_key) in fallback_corrections:
                            _n_fb += reflection_passes.record_review_rejection(
                                _fb_mem, _f_name, f"{_tag}", _old_key, "fallback_review_correction", run_id)
                        # plan jev task 9.1: mirror the rejection into the laya learner dataset
                        reflection_passes.feed_rejection_to_laya_learner(
                            _f_name, f"{_tag}", _old_key, "fallback_review_correction", run_id, args.llm_cache_tag, args.llm_cache_dir)
                        if _n_fb:
                            print(f"  -> Phase 3 feedback: recorded {_n_fb} fallback review rejection(s) for next-run exclusion.")
                            asyncio.create_task(reflection_passes.save_memory(_fb_mem, args.llm_cache_tag, cache_dir=args.llm_cache_dir))
                    # Light cleanup: corrections may swap levies/garrisons (D6 step 5).
                    keyed_dupes = faction_xml_utils.remove_duplicate_keyed_units(root)
                    ranked_dupes = faction_xml_utils.remove_duplicate_ranked_units(root)
                    unit_management.normalize_all_levy_percentages(
                        root, all_faction_elements=all_faction_elements_review,
                        faction_to_prefix_map=faction_to_prefix_map, unit_stats_map=unit_stats_map,
                        unit_to_class_map=unit_to_class_map, faction_to_subculture_map=faction_to_subculture_map,
                        screen_name_to_faction_key_map=screen_name_to_faction_key_map
                    )
                    total_changes += keyed_dupes + ranked_dupes
                    print(f"  -> Fallback review round: {fallback_changes} correction(s).")
                else:
                    if fallback_tracking.has_fallback_markers(root):
                        print("  -> Fallback markers present but review round skipped (LLM disabled or --skip-fallback-review). They will be reported unreviewed.")

                # Markers must never reach schema validation or the saved XML (R1).
                # Slots stamped AFTER this point (percentage auto-fix / DB repair) are
                # caught by the report+strip block immediately before save.
                fallback_tracking.strip_fallback_markers(root)

                # Validate XML against schema
                print("Validating final XML against schema...")
                schema_path = shared_utils.detect_factions_schema(os.path.basename(args.factions_xml_path), root)
                is_valid, error_message = shared_utils.validate_xml_with_schema(root, schema_path)
                if not is_valid:
                    print(f"XML VALIDATION FAILED: {schema_path} - {error_message}")
                    raise Exception("XML validation failed. Halting execution.")
                print(f"XML validation passed using schema: {schema_path}")

                # Final percentage validation and auto-fix
                print("\nPerforming final validation of Levy/Garrison percentages...")
                # Remove duplicate keyed units first so percentages normalize over deduplicated tags.
                keyed_duplicates_removed = faction_xml_utils.remove_duplicate_keyed_units(root)
                if keyed_duplicates_removed > 0:
                    total_changes += keyed_duplicates_removed
                # Collapse same-rank General/Knights duplicates (different keys) before percentage normalization.
                ranked_duplicates_removed = faction_xml_utils.remove_duplicate_ranked_units(root)
                if ranked_duplicates_removed > 0:
                    total_changes += ranked_duplicates_removed
                # First, remove any tags that ended up with 0% after all processing.
                faction_xml_utils.remove_zero_percentage_tags(root)
                # Now, re-normalize the remaining tags to ensure they sum to 100.
                unit_management.normalize_all_levy_percentages(
                    root, all_faction_elements=all_faction_elements_review,
                    faction_to_prefix_map=faction_to_prefix_map,
                    unit_stats_map=unit_stats_map,
                    unit_to_class_map=unit_to_class_map,
                    faction_to_subculture_map=faction_to_subculture_map,
                    screen_name_to_faction_key_map=screen_name_to_faction_key_map
                )
                # Force normalize to ensure percentages sum to exactly 100
                if is_core_file:
                    force_fixed = faction_xml_utils.force_normalize_percentages(
                        root, all_units=all_units, unit_to_training_level=unit_to_training_level,
                        unit_categories=unit_categories, unit_to_class_map=unit_to_class_map
                    )
                    if force_fixed > 0:
                        print(f"Force-normalized percentages for {force_fixed} factions.")

                percentages_valid, percentage_errors = True, []
                if is_core_file:
                    percentages_valid, percentage_errors = faction_xml_utils.validate_levy_garrison_percentages(root)

                if not percentages_valid:
                    print("\n--- WARNING: Levy/Garrison Validation FAILED. Attempting automatic fix... ---")
                    for error in percentage_errors:
                        print(f"  - {error}")

                    # Re-run structural ensures (min 3 Levies per faction) and re-normalize
                    if is_core_file:
                        faction_xml_utils.ensure_levies_tags_exist(
                            root, all_units=all_units, unit_to_training_level=unit_to_training_level,
                            unit_categories=unit_categories, unit_to_class_map=unit_to_class_map,
                            faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map
                        )
                        faction_xml_utils.ensure_unique_levy_keys(
                            root, all_units=all_units, unit_to_training_level=unit_to_training_level,
                            unit_categories=unit_categories, unit_to_class_map=unit_to_class_map
                        )
                    unit_management.normalize_all_levy_percentages(
                        root, all_faction_elements=all_faction_elements_review,
                        faction_to_prefix_map=faction_to_prefix_map,
                        unit_stats_map=unit_stats_map,
                        unit_to_class_map=unit_to_class_map,
                        faction_to_subculture_map=faction_to_subculture_map,
                        screen_name_to_faction_key_map=screen_name_to_faction_key_map
                    )
                    faction_xml_utils.force_normalize_percentages(
                        root, all_units=all_units, unit_to_training_level=unit_to_training_level,
                        unit_categories=unit_categories, unit_to_class_map=unit_to_class_map
                    )

                    print("  -> Re-validating after automatic fix...")
                    percentages_valid, percentage_errors = faction_xml_utils.validate_levy_garrison_percentages(root)
                    if not percentages_valid:
                        print("\n--- CRITICAL: Levy/Garrison Validation FAILED even after automatic fix. ---")
                        for error in percentage_errors:
                            print(f" PERCENTAGE ERROR: - {error}")
                        raise Exception("Percentage validation failed. XML file will not be written.")
                    print("--- SUCCESS: Automatic fix resolved validation errors. ---")

                    # Auto-fix may have appended new tags at the end of factions; restore canonical child order
                    faction_xml_utils.reorganize_faction_children(root)
                    faction_xml_utils.reorder_attributes_in_all_tags(root)

                print("Levy/Garrison percentage validation passed.")

                # Final DB integrity gate to prevent ANY bad key from writing to disk
                print("Running final safety validation for DB unit keys...")
                final_invalid_keys = faction_xml_utils.validate_unit_keys_against_db(root, all_units)
                if final_invalid_keys:
                    # --- Phase 3 (Feedback Integration): feed validation failures back
                    # into persistent memory so they are pre-emptively excluded next run.
                    _refl_mem = reflection_passes.load_memory(args.llm_cache_tag, cache_dir=args.llm_cache_dir)
                    _flagged = reflection_passes.record_validation_feedback(_refl_mem, final_invalid_keys, run_id)
                    if _flagged:
                        print(f"  -> Phase 3 feedback: recorded {_flagged} invalid unit key(s) to memory for next-run exclusion.")
                        asyncio.create_task(reflection_passes.save_memory(_refl_mem, args.llm_cache_tag, cache_dir=args.llm_cache_dir))
                    print("\n--- CRITICAL: Invalid unit keys detected right before save! ---")
                    for fname, tag, key in final_invalid_keys[:10]:
                        print(f"  - {fname} <{tag}> key='{key}'")
                    # Try one last automatic repair, otherwise crash
                    repaired = faction_xml_utils.repair_invalid_unit_keys(
                        root, all_units, unit_to_training_level, unit_categories, unit_to_class_map, ck3_maa_definitions,
                        faction_to_json_map=faction_to_json_map, faction_culture_map=faction_culture_map
                    )
                    if faction_xml_utils.validate_unit_keys_against_db(root, all_units):
                        raise Exception("Unit key DB validation failed. XML file will not be written to protect integrity.")
                    print(f"  -> Last-resort repair successfully patched {repaired} keys.")

                # --- NEW: Fallback audit report (G4, always written) ---
                # The DB-key repair pass above was the last marker-stamping step, so
                # markers remaining here were stamped after the round and are reported
                # as reviewed:false. Write the report, then strip before schema-valid/save.
                from mapper_tools import fallback_tracking as _fbt
                _fallback_report_path = os.path.join(
                    args.log_dir or 'logs',
                    f"fallback_report_{args.llm_cache_tag or 'notag'}_{run_id}.json")
                _fbt.write_fallback_report(_fallback_report_path, fallback_round_results, root)
                _stripped = _fbt.strip_fallback_markers(root)
                if _stripped:
                    print(f"  -> Fallback report written to '{_fallback_report_path}' ({_stripped} post-round marker(s) reported as unreviewed and stripped).")

                shared_utils.indent_xml(root)
                success = False
                try:
                    # --- NEW: Pre-serialization validation ---
                    for elem in root.iter():
                        for key, value in list(elem.attrib.items()): # Use list() to create a copy for safe iteration
                            if value is None:
                                print(f"  -> FIXING: Found attribute '{key}' with None value in tag '{elem.tag}' before final save. Removing attribute.")
                                del elem.attrib[key]
                    # --- END NEW ---
                    async with shared_utils.FileLock(args.factions_xml_path):
                        await asyncio.to_thread(tree.write, str(args.factions_xml_path), encoding='utf-8', xml_declaration=True)
                        print(f"Successfully saved all changes to '{args.factions_xml_path}'.")
                        success = True
                        # R3-fix (plan jev §20.6): collect after the final XML save.
                        try:
                            gc.collect()
                        except Exception as e:
                            print(f"  -> WARNING: post-save garbage collection failed (non-fatal): {e}")
                except Exception as e:
                    print(f"  -> ERROR: Failed to write to '{args.factions_xml_path}': {e}")
                if not success:
                    print(f"  -> CRITICAL: Changes were NOT saved to '{args.factions_xml_path}'.")
            else:
                print("\nProcessing complete. No changes were made to the XML content.")

                # Display the log file path at the end of execution
                print(f"\nRun complete. Full log available at: {log_path}")

        # --- CK3 Title XML generation (plan: CK3 Title XML Generation) ---
        # Runs after the main faction pipeline, gated by --no-titles. Zero LLM
        # calls; deterministic naming only. Checkpointed via RunCacheManager so
        # an interrupted run resumes without regenerating titles.
        if not args.no_titles:
            progress.record_interval(PROGRESS_STEPS[6], False)
            progress.update(8, PROGRESS_STEPS[7])
            progress.record_interval(PROGRESS_STEPS[7], True)
            step_name = "title_generation"
            if step_name not in completed_steps:
                print("\n--- Starting CK3 Title XML Generation Pass ---")
                try:
                    titles_dir = os.path.join(args.ck3_common_path, 'landed_titles')
                    # Default output paths: alongside the Factions XML, in a Titles/ subfolder.
                    factions_dir = os.path.dirname(os.path.abspath(args.factions_xml_path))
                    parent_dir = os.path.dirname(factions_dir)
                    default_titles_dir = os.path.join(parent_dir, "Titles")
                    title_generator = TitleGenerator(
                        stock_titles_dir=titles_dir,
                        counties_xml_path=args.counties_xml_path or os.path.join(default_titles_dir, 'Counties.xml'),
                        duchies_xml_path=args.duchies_xml_path or os.path.join(default_titles_dir, 'Duchies.xml'),
                        kingdoms_xml_path=args.kingdoms_xml_path or os.path.join(default_titles_dir, 'Kingdoms.xml'),
                        empires_xml_path=args.empires_xml_path or os.path.join(default_titles_dir, 'Empires.xml'),
                        llm_helper=llm_helper if args.use_llm and llm_helper and llm_helper.network_calls_enabled else None,
                        use_llm=args.use_llm,
                        llm_title_batch_size=args.llm_title_batch_size,
                        title_influence={
                            'mode': args.title_influence_mode,
                            'coverage': 100 if args.no_title_filter else args.title_coverage,
                            'batch_size': args.title_influence_batch_size,
                            'no_filter': bool(args.no_title_filter),
                            'report_path': args.title_influence_report,
                            # O3/O4: research-volume bounds.
                            'shortlist_cap': args.title_influence_shortlist_cap,
                            'band': args.title_influence_band,
                            # O6: unit-assignment LLM scope dial.
                            'llm_mode': args.title_llm_mode,
                        },
                        tools=tools,
                        tool_executor=tool_executor,
                        llm_cache_tag=args.llm_cache_tag,
                        time_period_context=time_period_context,
                        mod_context=mod_context,
                        unit_data={
                            'unit_to_class_map': unit_to_class_map,
                            'unit_to_tier_map': unit_to_tier_map,
                            'unit_to_training_level': unit_to_training_level,
                            'unit_categories': unit_categories,
                            'all_units': all_units,
                            'unit_stats_map': unit_stats_map,
                            'general_units': general_units,
                            'ck3_maa_definitions': ck3_maa_definitions,
                            'unit_variant_map': unit_variant_map,
                            'unit_to_land_unit_map': unit_to_land_unit_map,
                            'unit_to_screen_name_map': unit_to_screen_name_map,
                            'unit_to_description_map': unit_to_description_map,
                            'categorized_units': categorized_units,
                        },
                        faction_data={
                            'faction_key_to_units_map': faction_key_to_units_map,
                            'screen_name_to_faction_key_map': screen_name_to_faction_key_map,
                            'faction_key_to_screen_name_map': faction_key_to_screen_name_map,
                            'faction_to_subculture_map': faction_to_subculture_map,
                            'culture_to_factions_map': culture_to_factions_map,
                            'excluded_units_set': excluded_units_set,
                        })
                    _title_summary = await title_generator.run_title_generation()
                    if _title_summary.get('errors'):
                        for _err in _title_summary['errors']:
                            print(f"  -> WARNING: title generation: {_err}")
                    await run_cache_manager.mark_step_as_completed(step_name)
                except Exception as e:
                    # Non-fatal: title generation must never break the main pipeline.
                    print(f"  -> WARNING: title generation failed (non-fatal): {e}")
            else:
                print("\n--- Skipping Title Generation Pass (already completed) ---")
            progress.record_interval(PROGRESS_STEPS[7], False)
            progress.update(9, PROGRESS_STEPS[8])
            progress.record_interval(PROGRESS_STEPS[8], True)
        else:
            print("\n--- Skipping Title Generation Pass (--no-titles) ---")

        if llm_helper:
            llm_helper.log_cache_size()  # M6-fix: cache-dict size at the run boundary
        if args.cache_stats and llm_helper:
            llm_helper.print_cache_stats()

        # Cache-reuse observability (efficiency plan Step 2, task 2.7): pool-cache
        # and embedding-cache hit counts for the whole run.
        faction_xml_utils.print_pool_cache_stats()
        if astradb_client is not None and hasattr(astradb_client, 'print_embedding_cache_stats'):
            astradb_client.print_embedding_cache_stats()

        if llm_helper:
            llm_helper.print_throughput_summary()
        if args.perf_profile:
            perf_dir = args.log_dir or 'logs'
            os.makedirs(perf_dir, exist_ok=True)
            perf_profile_path = os.path.join(perf_dir, f"perf_profile_{run_id}.json")
            try:
                metrics = {k: v for k, v in perf_monitor.__dict__.items() if not k.startswith('_')}
                with open(perf_profile_path, 'w') as f:
                    json.dump(metrics, f, indent=4, default=str)
                print(f"Performance profile saved to {perf_profile_path}")
            except Exception as e:
                print(f"Could not save performance profile: {e}")

        # The run reached this point without raising, so it completed successfully.
        # Persist the completion flag so the --skip-if-unchanged fast path can trust it.
        # Close the final phase and persist phase intervals + LLM call stats.
        progress.record_interval(PROGRESS_STEPS[7], False)
        interval_log_path = progress.save_interval_log(run_id, log_dir=args.log_dir or 'logs')
        if interval_log_path:
            print(f"Progress interval log saved to: {interval_log_path}")
        # --- Phase 2 (Reflection Loops): async background reflection pass at the
        # phase boundary (plan Q4: never on the hot path). Critiques cultural prefix
        # coherence and persists outcomes to per-cache-tag memory.
        if tree is not None and root is not None:
            try:
                await reflection_passes.reflect_and_persist(
                    root, faction_to_prefix_map, classification_map,
                    unit_to_class_map, unit_categories, all_units,
                    args.llm_cache_tag, run_id,
                    unit_to_land_unit_map=unit_to_land_unit_map,
                    cache_dir=args.llm_cache_dir,
                )
            except Exception as e:
                print(f"  -> WARNING: reflection pass failed (non-fatal): {e}")

        # R3-fix (plan jev §20.6): release transient objects before the fit cycle.
        # This is intentionally outside _log_mem so it also runs without --mem-profile.
        try:
            gc.collect()
        except Exception as e:
            print(f"  -> WARNING: pre-laya-fit garbage collection failed (non-fatal): {e}")

        # --- Laya fit cycle (plan jev §15.8, Q4: automatic at run-end) ---
        # Runs AFTER reflect_and_persist and BEFORE skill evolution, inside the same
        # non-fatal WARNING contract. No-op when laya is disabled or rows < MIN_ROWS.
        if llm_helper is not None and getattr(llm_helper, 'use_laya', False):
            try:
                from mapper_tools import laya_learner
                _fit_summary = await laya_learner.run_fit_cycle(
                    llm_helper, args.llm_cache_tag, cache_dir=args.llm_cache_dir)
                if _fit_summary:
                    print(f"  -> laya fit: {_fit_summary}")
            except Exception as e:
                print(f"  -> WARNING: laya fit failed (non-fatal): {e}")

        # --- Skill Evolution (plan §8): phase-boundary cycle — pause-check → P2 → P3 → P4 → P5 → persist.
        # --- Skill Evolution (plan §8): phase-boundary cycle — pause-check → P2 → P3 → P4 → P5 → persist.
        # Non-fatal, mirrors the reflect_and_persist WARNING-on-failure contract.
        # Gated on skill_evolution.enabled in llm_config (and not --skill-evolution-off).
        _evo_cfg = (llm_config.get('global_settings') or {}).get('skill_evolution') or {}
        if (tree is not None and root is not None and llm_helper
                and _evo_cfg.get('enabled') and not args.skill_evolution_off):
            try:
                from mapper_tools import skill_evolution
                if args.require_human_approval:
                    _evo_cfg = dict(_evo_cfg)
                    _evo_cfg['require_human_approval'] = True
                _evo_summary = await skill_evolution.run_evolution_cycle(
                    root, llm_helper, _refl_memory, run_id, _evo_cfg,
                    vector_client=astradb_client,
                    run_cache_manager=run_cache_manager,
                    llm_cache_tag=args.llm_cache_tag,
                    cache_dir=args.llm_cache_dir,
                    all_units=all_units,
                    faction_to_prefix_map=faction_to_prefix_map,
                )
                if _evo_summary and (_evo_summary.get('admitted') or _evo_summary.get('reflected')):
                    print(f"  -> Skill evolution cycle: reflected={_evo_summary.get('reflected')}, "
                          f"admitted={_evo_summary.get('admitted')}, rejected={_evo_summary.get('rejected')}, "
                          f"pruned={_evo_summary.get('pruned')}.")
            except Exception as e:
                print(f"  -> WARNING: skill evolution cycle failed (non-fatal): {e}")
        await run_cache_manager.mark_run_completed()

        # --- R4-fix (plan jev §20.6): release large residents after the last consumer ---
        # Execution order verified: title generation, reflect_and_persist, the laya
        # fit cycle, and skill evolution all run BEFORE mark_run_completed(), and the
        # finally-block teardown only touches langgraph_agent / laya_decision_adapter /
        # mcp_manager / astradb_client. So every name released below is dead here.
        # The XML tree is already persisted to disk (final save + checkpoints), so
        # dropping the reference cannot break checkpoint/resume.
        try:
            tree = None
            root = None
            categorized_units = None
            unit_stats_map = None
            unit_to_description_map = None
            unit_variant_map = None
            variant_to_base_map = None
            gc.collect()
            if getattr(args, 'mem_profile', False):
                rss_gb = psutil.Process().memory_info().rss / (1024 ** 3)
                print(f"[MEM] After R4 release (post-run): {rss_gb:.1f} GB")
        except Exception as e:
            print(f"  -> WARNING: R4 large-resident release failed (non-fatal): {e}")

    finally:
        # Teardown order matters: close the LangGraph agent's persistent MCP
        # sessions FIRST, then the MCPManager's. The agent holds its own
        # AsyncExitStack of MCP sessions; tearing the manager down first leaves
        # those sessions closing against dead transports ("Session termination
        # failed: 404" / TaskGroup BaseExceptionGroup at shutdown).
        try:
            from mapper_tools import langgraph_agent
            await langgraph_agent.aclose()
        except Exception as e:
            print(f"Warning: Could not close LangGraph agent resources: {e}")

        # --- Laya teardown (plan jev §15.2): AFTER langgraph_agent.aclose(), BEFORE mcp_manager ---
        try:
            from mapper_tools import laya_decision_adapter
            await laya_decision_adapter.aclose()
        except Exception as e:
            print(f"Warning: Could not close laya agent: {e}")
        if mcp_manager:
            try:
                await mcp_manager.disconnect_all()
            except Exception as e:
                print(f"Warning: Could not disconnect MCP servers: {e}")

        # --- M7-fix (plan jev §20.3): close the vector DB client at teardown ---
        if astradb_client is not None:
            try:
                if hasattr(astradb_client, 'aclose'):
                    res = astradb_client.aclose()
                    if asyncio.iscoroutine(res):
                        await res
                elif hasattr(astradb_client, 'close'):
                    astradb_client.close()
            except Exception as e:
                print(f"Warning: Could not close vector DB client: {e}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\\nOperation cancelled by user.")
        sys.exit(1)
