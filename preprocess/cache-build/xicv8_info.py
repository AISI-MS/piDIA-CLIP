"""Compact XIC v8 annotations; raw matching metadata is used only in preprocessing.

Slot validity describes theoretical ions. raw_support.py consumes the raw PPM
and match masks before resampling.
"""
import numbers
import numpy as np
import pandas as pd
import pyarrow as pa

TYPE_IDS = {"b": 1, "y": 2, "a": 3, "c": 4, "x": 5, "z": 6}
ANNOTATIONS = {
    "fragment_type": ("frag_type", pa.string()),
    "fragment_charge": ("frag_charge", pa.int32()),
    "fragment_series_number": ("frag_series_number", pa.int32()),
    "fragment_loss_type": ("frag_loss_type", pa.string()),
    "fragment_exclude_from_quant": ("frag_exclude_from_quant", pa.int32()),
    "fragment_library_row_index": ("frag_library_row_index", pa.int64()),
}
PROVENANCE = {
    "project_id": pa.string(), "file_id": pa.string(),
}
REMOVED_FIELDS = frozenset((
    "source_file", "sourcename", "source_record_id", "source_decoy",
    "library_source_path", "report_source_path", "source_report_row_index",
    "precursor_ppm_raw", "fragment_ppm_raw", "precursor_match_valid_raw",
    "fragment_match_valid_raw", "precursor_RT_raw", "fragment_RT_raw",
    "extraction_ppm_tolerance",
))
FIELDS = {
    "peptide_length": pa.int32(),
    "precursor_valid": pa.list_(pa.bool_()),
    "fragment_valid": pa.list_(pa.bool_()),
    **{k: pa.list_(v[1]) for k, v in ANNOTATIONS.items()},
    "fragment_type_id": pa.list_(pa.int32()),
    "fragment_length": pa.list_(pa.int32()),
    "fragment_annotation_valid": pa.list_(pa.bool_()),
    **PROVENANCE,
}
CONTRACT = {
    "type_ids": {"unknown_or_padding": 0, **TYPE_IDS},
    "fragment_length": "series number for a/b/c/x/y/z with 1 <= number < peptide_length; otherwise 0",
    "annotation_valid": "real slot AND supported type AND positive charge AND valid series number",
    "bce_group_recovery": "2 if is_entrapment else (0 if label == 1 else 1); target=0, decoy=1, entrapment=2",
}

# The full field list above still defines the read schema for older v3.3 caches.
RAW_ANNOTATIONS = {k: ANNOTATIONS[k] for k in (
    "fragment_type", "fragment_charge", "fragment_series_number", "fragment_loss_type"
)}


def check_input(schema):
    required = [v[0] for v in RAW_ANNOTATIONS.values()] + list(PROVENANCE)
    required += [p + s for p in ("pre", "frag") for s in ("_match_valid", "_ppm", "_RT")]
    missing = set(required) - set(schema.names)
    if missing:
        raise ValueError(f"Missing XIC v8 columns: {sorted(missing)}")
    meta = schema.metadata or {}
    if meta.get(b"xic_schema_version") != b"8.1":
        raise ValueError("v3.3 requires raw xic_schema_version 8.1")
    if not meta.get(b"ppm_definition", b"").startswith(b"signed (observed_mz - target_mz)"):
        raise ValueError("XIC v8 requires declared signed PPM")
    if not meta.get(b"ppm_missing_value", b"").startswith(b"0.0 on unmatched"):
        raise ValueError("Unexpected XIC v8 missing PPM definition")
    if not meta.get(b"fragment_annotation_axis", b"").startswith(b"frag_mz;"):
        raise ValueError("XIC v8 annotation axis must be frag_mz")


def nullable(value):
    return None if value is None or value is pd.NA or (isinstance(value, numbers.Real) and np.isnan(value)) else value


def scalar(value, dtype):
    value = nullable(value)
    if value is None:
        return None
    if pa.types.is_string(dtype):
        if not isinstance(value, str):
            raise ValueError(f"Expected string annotation, got {value!r}")
        return value
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value):
        raise ValueError(f"Expected finite numeric annotation, got {value!r}")
    if pa.types.is_integer(dtype):
        if int(value) != value or not -(2**(dtype.bit_width-1)) <= value < 2**(dtype.bit_width-1):
            raise ValueError(f"Annotation outside {dtype}: {value!r}")
        return int(value)
    return float(value)


def record(data, slots):
    """Align source annotations and retain the integer type and length features."""
    plen = len(data["peptide"])
    result = {"peptide_length": plen}
    frag_mz = np.asarray(data["frag_mz"], float)
    for key, (source, dtype) in RAW_ANNOTATIONS.items():
        values = data[source]
        values = [None] * len(frag_mz) if values is None else list(values)
        if len(values) != len(frag_mz):
            raise ValueError(f"{source} must align with frag_mz before truncation")
        values = [scalar(v, dtype) for v in values]
        result[key] = values[:slots] + [None] * max(0, slots-len(values))
    for source, prefix, n in (("pre", "precursor", 4), ("frag", "fragment", slots)):
        mz = np.asarray(data[source + "_mz"], float)
        valid = [bool(x > 0) for x in mz[:n]] + [False] * max(0, n-len(mz))
        result[prefix + "_valid"] = valid
    types = [TYPE_IDS.get(t.lower().strip(), 0) if t else 0 for t in result["fragment_type"]]
    lengths = [int(s) if t and s is not None and 1 <= s < plen else 0
               for t, s in zip(types, result["fragment_series_number"])]
    result["fragment_type_id"] = types
    result["fragment_length"] = lengths
    result["fragment_annotation_valid"] = [bool(v and t and l and c is not None and c > 0)
        for v, t, l, c in zip(result["fragment_valid"], types, lengths, result["fragment_charge"])]
    del result["fragment_type"], result["fragment_series_number"]
    return result


def validate_record(row, args):
    if REMOVED_FIELDS.intersection(row):
        raise ValueError("Unexpected provenance fields in raw-support cache")
    n = args.get_config("Model", "ion_num", 12)
    if row["peptide_length"] != len(row["peptide_ids"])-2:
        raise ValueError("peptide_length excludes CLS/SEP and modifications")
    for prefix, slots in (("precursor", 4), ("fragment", n)):
        valid = np.asarray(row[prefix + "_valid"])
        if valid.dtype != bool or not np.array_equal(valid, np.asarray(row[prefix + "_mz"]) > 0):
            raise ValueError(f"Invalid {prefix} slot validity")
    keys = ["fragment_charge", "fragment_loss_type", "fragment_type_id",
            "fragment_length", "fragment_annotation_valid"]
    if any(len(row[k]) != n for k in keys):
        raise ValueError("Fragment annotations do not align with cache slots")
    plen = row["peptide_length"]
    for i in range(n):
        c = row["fragment_charge"][i]
        tid, length = row["fragment_type_id"][i], row["fragment_length"][i]
        if tid not in (0, *TYPE_IDS.values()) or not 0 <= length < plen or (not tid and length):
            raise ValueError("Invalid fragment type/length")
        valid = bool(row["fragment_valid"][i] and tid and length and c is not None and c > 0)
        if valid != row["fragment_annotation_valid"][i]:
            raise ValueError("Fragment type/length/annotation validity mismatch")
