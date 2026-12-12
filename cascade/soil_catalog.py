"""Table 1 类别唯一来源；内部模拟编码与原栅格编码显式分离。"""
import hashlib
import json
from pathlib import Path

import numpy as np

CATALOG_PATH = Path(__file__).with_name("soil_catalog.json")
CATALOG = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
CATALOG_VERSION = CATALOG["version"]
CATALOG_SHA256 = hashlib.sha256(CATALOG_PATH.read_bytes()).hexdigest()
RULE_VERSION = CATALOG["rule_version"]
NODATA = CATALOG["nodata"]
UNKNOWN_CODE = CATALOG["unknown_code"]
CLASSES = {entry["code"]: entry for entry in CATALOG["classes"]}
TARGET_CODES = tuple(code for code, entry in CLASSES.items() if entry["whitelisted"])
CONTROL_CODES = tuple(code for code, entry in CLASSES.items() if not entry["whitelisted"])
GROUPS = ("sandy", "clayey", "gravelly")
GROUP_CODES = {group: tuple(code for code in TARGET_CODES if CLASSES[code]["engineering_group"] == group)
               for group in GROUPS}
RAW_PATH = Path(__file__).with_name("soil_raw_inventory.json")
RAW_INVENTORY = json.loads(RAW_PATH.read_text(encoding="utf-8"))
RAW_ENTRIES = {(item["source"], item["raw_value"]): item for item in RAW_INVENTORY["entries"]}


def validate_catalog():
    if len(CLASSES) != len(CATALOG["classes"]) or len(CLASSES) != 42:
        raise ValueError("类别表必须包含 42 个唯一编码")
    if [len(GROUP_CODES[group]) for group in GROUPS] != [1, 26, 9] or len(CONTROL_CODES) != 6:
        raise ValueError("Table 1 类别数必须为 1/26/9，对照必须为 6 类")
    if NODATA in CLASSES or UNKNOWN_CODE in CLASSES:
        raise ValueError("类别编码与 nodata/unknown 冲突")
    if sorted(CLASSES[code]["table1_order"] for code in TARGET_CODES) != list(range(1, 37)):
        raise ValueError("Table 1 行号必须一一对应 1–36")
    if len({CLASSES[code]["name"] for code in TARGET_CODES}) != 36:
        raise ValueError("Table 1 亚类名重复")
    if len(RAW_ENTRIES) != len(RAW_INVENTORY["entries"]):
        raise ValueError("原始映射的 (source, raw_value) 键重复")
    for entry in RAW_ENTRIES.values():
        if entry["canonical_code"] is not None and entry["canonical_code"] not in CLASSES:
            raise ValueError("原始映射指向未知模拟编码")


def raw_soil_identity(source, raw_value):
    """返回有数据来源的原始名称；不推断未核验的中英文对应。"""
    return dict(RAW_ENTRIES[(source, int(raw_value))])


def map_raw_soil(data, source, nodata=None):
    """仅映射已核验条目；未核验/非整数变为 -1，由判定器明确报错。"""
    if source not in {key[0] for key in RAW_ENTRIES}:
        raise ValueError(f"没有该来源的土壤映射：{source}")
    values = np.asarray(data)
    result = np.full(values.shape, UNKNOWN_CODE, dtype=np.int32)
    invalid = ~np.isfinite(values)
    if nodata is not None:
        invalid |= values == nodata
    result[invalid] = NODATA
    for raw_value in np.unique(values[~invalid]):
        if raw_value != int(raw_value):
            continue
        entry = RAW_ENTRIES.get((source, int(raw_value)))
        if entry and entry["mapping_status"].startswith("verified") and entry["canonical_code"] is not None:
            result[values == raw_value] = entry["canonical_code"]
    return result


validate_catalog()
