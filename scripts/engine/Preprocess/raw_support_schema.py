"""Typed cache contract. Floating statistics are checked before float32 storage."""
import json
import math
from functools import lru_cache
import numpy as np
import pyarrow as pa
from .raw_support import COUNTS, SUMS
from .rt_metadata import RT_FIELDS, arrow_rt_metadata
from .intensity_info import META as INTENSITY_METADATA
from . import xicv8_info

# Storage layout is separate from the frozen numerical model contract.
STORAGE_LAYOUT = "compact-v1"
REMOVED_COLUMNS = frozenset((
    'rt_start', 'rt_end', 'rt_observed_min', 'rt_predicted_min',
    'fragment_mz_raw', 'frag_lib_rel_intensity', 'fragment_type', 'fragment_series_number',
    'fragment_exclude_from_quant', 'fragment_library_row_index', 'project_id', 'file_id',
    'cross_level_invalid_reason',
    *(p + '_' + k for p in ('precursor', 'fragment') for k in
      ('mixed_context', 'n_distinct_rt', 'rt_min', 'rt_max', 'rt_range_valid', 'span_valid')),
))
_REMOVED_SAME_LEVEL = (
    'context_index', 'isolation_lower_mz', 'isolation_upper_mz', 'n_distinct_rt',
    'rt_min', 'rt_max', 'rt_range_valid', 'span_valid', 'median_scan_dt',
    'cadence_valid', 'pair_rt_valid',
)
REMOVED_STREAM_FIELDS = {
    'precursor_streams': _REMOVED_SAME_LEVEL,
    'fragment_streams': _REMOVED_SAME_LEVEL,
    'cross_level_streams': (
        'context_index', 'unique_ms2_count', 'mapping_count', 'weighted_delta_rt_sum',
        'delta_rt_min', 'delta_rt_max', 'time_distance_valid', 'pre_rt_min', 'pre_rt_max',
        'frag_rt_min', 'frag_rt_max', 'pre_distinct_rt_count', 'frag_distinct_rt_count',
        'pair_time_valid',
    ),
}


def array(dtype, *shape):
    for length in reversed(shape):
        dtype = pa.list_(dtype, length)
    return dtype


def _parquet_type(dtype):
    """Canonical Parquet-compliant nested child name, including fixed arrays."""
    if pa.types.is_fixed_size_list(dtype):
        return pa.list_(pa.field("element", _parquet_type(dtype.value_type)), dtype.list_size)
    if pa.types.is_list(dtype):
        return pa.list_(pa.field("element", _parquet_type(dtype.value_type)))
    if pa.types.is_struct(dtype):
        return pa.struct([pa.field(f.name, _parquet_type(f.type)) for f in dtype])
    return dtype


def stream_type(n):
    fields = dict(context_index=pa.int32(), context_known=pa.bool_(),
                  isolation_lower_mz=pa.float64(), isolation_upper_mz=pa.float64(), n_scans=pa.int32(),
                  independent_count_valid=pa.bool_(), n_distinct_rt=pa.int32(), rt_min=pa.float64(), rt_max=pa.float64(),
                  rt_range_valid=pa.bool_(), span_valid=pa.bool_(), median_scan_dt=pa.float64(), cadence_valid=pa.bool_())
    fields.update({k: array(pa.int32(), n, n) for k in
                   ("pair_acq_count", "pair_known_count", "raw_cohit_count", "hit_i_with_j_known", "pair_distinct_rt_count")})
    fields.update({k: array(pa.float64(), n, n) for k in ("pair_rt_min", "pair_rt_max")})
    fields.update({k: array(pa.bool_(), n, n) for k in ("pair_rt_valid", "pair_span_valid")})
    return pa.struct(list(fields.items()))


def schema(contract, *, compact=True):
    """Canonical compact writer schema; compact=False describes legacy storage."""
    return _schema_cached(json.dumps(contract, sort_keys=True), compact)


def validate_read_schema(actual, contract):
    for compact in (True, False):
        if actual.equals(schema(contract, compact=compact), check_metadata=True):
            return STORAGE_LAYOUT if compact else "legacy-full"
    raise ValueError("Raw-support Parquet schema/metadata differs from compact or legacy layout")


@lru_cache(maxsize=16)
def _schema_cached(contract_json, compact):
    contract = json.loads(contract_json)
    fields = dict(sample_id=pa.string(), peptide_ids=pa.list_(pa.int64()), modification_ids=pa.list_(pa.int64()),
                  charge=pa.int64(), label=pa.int64(), modified_peptide=pa.string(), is_entrapment=pa.bool_(),
                  diann_qvalue=pa.float64(), **{k: pa.float64() for k in RT_FIELDS},
                  fragment_mz_raw=pa.list_(pa.float64()), frag_lib_rel_intensity=pa.list_(pa.float64()),
                  fragment_lib_intensity=array(pa.float32(), 12), fragment_lib_intensity_valid=array(pa.bool_(), 12))
    fields.update(xicv8_info.FIELDS)
    for p, n in (("precursor", 4), ("fragment", 12)):
        per = dict(chrom=array(pa.float32(), n, 12), mz=array(pa.float64(), n), RT=array(pa.float64(), 12),
                   valid=array(pa.bool_(), n), time_coverage=array(pa.bool_(), n, 12),
                   raw_has_signal=array(pa.bool_(), n), has_match=array(pa.bool_(), n),
                   independent_count_valid=pa.bool_(), n_contexts=pa.int32(), context_known=pa.bool_(),
                   mixed_context=pa.bool_(), acquisition_valid=pa.bool_(), n_distinct_rt=pa.int32(),
                   rt_min=pa.float64(), rt_max=pa.float64(), rt_range_valid=pa.bool_(), span_valid=pa.bool_(),
                   median_scan_dt=pa.float64(), cadence_valid=pa.bool_(), shape_context_valid=pa.bool_(),
                   streams=pa.list_(stream_type(n)))
        per.update({k: array(pa.int32(), n, 12) for k in COUNTS})
        per.update({k: array(pa.float32(), n, 12) for k in SUMS})
        fields.update({p + "_" + k: v for k, v in per.items()})
    for k in list(xicv8_info.ANNOTATIONS) + ["fragment_type_id", "fragment_length", "fragment_annotation_valid"]:
        fields[k] = array(fields[k].value_type, 12)
    cross = dict(context_index=pa.int32(), relation_valid=pa.bool_(), unique_ms1_count=pa.int32(), unique_ms2_count=pa.int32(),
                 mapping_count=pa.int32(), effective_weight_sum=pa.float32(), weighted_delta_rt_sum=pa.float32(),
                 delta_rt_min=pa.float64(), delta_rt_max=pa.float64(), time_distance_valid=pa.bool_(),
                 pre_rt_min=pa.float64(), pre_rt_max=pa.float64(), frag_rt_min=pa.float64(), frag_rt_max=pa.float64(),
                 pre_distinct_rt_count=pa.int32(), frag_distinct_rt_count=pa.int32())
    cross.update({k: array(pa.float32(), 4, 12) for k in ("effective_pair_acq", "effective_pair_known", "effective_cohit",
                  "effective_pre_hit_frag_known", "effective_frag_hit_pre_known")})
    cross.update({k: array(pa.int32(), 4, 12) for k in
                  ("pair_unique_ms1_count", "pair_unique_ms2_count", "pair_pre_distinct_rt_count", "pair_frag_distinct_rt_count")})
    cross.update({k: array(pa.float64(), 4, 12) for k in ("pair_pre_rt_min", "pair_pre_rt_max", "pair_frag_rt_min", "pair_frag_rt_max")})
    cross.update({k: array(pa.bool_(), 4, 12) for k in ("pair_time_valid", "pair_span_valid")})
    fields.update(cross_level_streams=pa.list_(pa.struct(list(cross.items()))), cross_level_valid=pa.bool_(), cross_level_invalid_reason=pa.string())
    metadata = {**arrow_rt_metadata(), **INTENSITY_METADATA, b"raw_support_contract": json.dumps(contract, sort_keys=True).encode(),
                b"xicv8_feature_contract": json.dumps(dict(version=contract["version"],
                    **{k: xicv8_info.CONTRACT[k] for k in ("type_ids", "fragment_length", "annotation_valid", "bce_group_recovery")}), sort_keys=True).encode()}
    if compact:
        fields = {k: v for k, v in fields.items() if k not in REMOVED_COLUMNS}
        for parent, removed in REMOVED_STREAM_FIELDS.items():
            fields[parent] = pa.list_(pa.struct([f for f in fields[parent].value_type if f.name not in removed]))
        for key in (b"rt_window_source", b"rt_observed_source", b"rt_predicted_source",
                    b"frag_lib_rel_intensity_axis"):
            metadata.pop(key, None)
        metadata[b"raw_support_storage_layout"] = STORAGE_LAYOUT.encode()
    return pa.schema([(k, _parquet_type(v)) for k, v in fields.items()], metadata=metadata)


@lru_cache(maxsize=128)
def _fixed_numeric_layout(dtype):
    shape = []
    while pa.types.is_fixed_size_list(dtype):
        shape.append(dtype.list_size)
        dtype = dtype.value_type
    if shape and (pa.types.is_floating(dtype) or pa.types.is_integer(dtype) or pa.types.is_boolean(dtype)):
        return tuple(shape), np.dtype(dtype.to_pandas_dtype())
    return None


def typed_record(row, contract, wanted=None):
    wanted = schema(contract) if wanted is None else wanted
    names, fields = _record_plan(wanted)
    if row.keys() != names:
        raise ValueError(f"Cache fields mismatch missing={names-row.keys()} extra={row.keys()-names}")
    tolerance = contract["float32"]
    out = {name: convert(row[name], tolerance) for name, convert in fields}
    validate_record(out, contract)
    return out


def validate_record(row, contract):
    if len(row["sample_id"]) != 64 or row["label"] not in (0, 1) or (row["is_entrapment"] and row["label"] != 0):
        raise ValueError("Invalid identity or label")
    if row["precursor_RT"] != row["fragment_RT"]:
        raise ValueError("Shared RT grids differ")
    for p, n in (("precursor", 4), ("fragment", 12)):
        get = lambda key: np.asarray(row[p + "_" + key])
        slot, counts = get("valid"), [get(k) for k in COUNTS]
        if slot.dtype != bool or not np.array_equal(slot, get("mz") > 0):
            raise ValueError("Slot validity mismatch")
        if any(x.shape != (n, 12) or not np.issubdtype(x.dtype, np.integer) or (x < 0).any() for x in counts):
            raise ValueError("Invalid count type/shape/range")
        if any(np.any(x < y) for x, y in zip(counts, counts[1:])):
            raise ValueError("PPM <= hit <= known <= acquisition violated")
        streams = row[p + "_streams"]
        expected = slot.astype(np.int64) * sum(s["n_scans"] for s in streams)
        if not np.array_equal(counts[0].sum(1), expected):
            raise ValueError("Acquisition count conservation failed")
        if row[p + "_n_contexts"] != len(streams) or bool(streams) != row[p + "_acquisition_valid"]:
            raise ValueError("Context/acquisition metadata mismatch")
        if not streams and row[p + "_context_known"]:
            raise ValueError("Empty context cannot be known")
        if not np.array_equal(get("has_match"), counts[2].sum(1) > 0):
            raise ValueError("has_match mismatch")
        for k in (*COUNTS, *SUMS, "chrom", "time_coverage", "raw_has_signal", "has_match"):
            if np.any(get(k)[~slot]):
                raise ValueError("Padding contributes evidence")
        s, a, q = (get(k) for k in SUMS)
        if not all(np.isfinite(x).all() for x in (s, a, q)) or (a < 0).any() or (q < 0).any():
            raise ValueError("Invalid PPM sufficient statistics")
        if np.any((counts[3] == 0) & ((s != 0) | (a != 0) | (q != 0))):
            raise ValueError("PPM sum without measurement")
        if np.any(a + 1e-5 < np.abs(s)) or np.any(s*s > counts[3]*q + 1e-4 * np.maximum(counts[3]*q, 1)):
            raise ValueError("Invalid PPM moments")
        for stream in streams:
            ac, kn, hit, direction = (np.asarray(stream[k]) for k in
                ("pair_acq_count", "pair_known_count", "raw_cohit_count", "hit_i_with_j_known"))
            if np.any(hit > direction) or np.any(direction > kn) or np.any(kn > ac):
                raise ValueError("Pair count conservation failed")
            if not stream["context_known"] and np.any(ac):
                raise ValueError("Unknown context produced comparable pair evidence")
    if row["cross_level_valid"] != bool(row["cross_level_streams"]):
        raise ValueError("Cross-level validity mismatch")
    for stream in row["cross_level_streams"]:
        a, k, h = (np.asarray(stream[key]) for key in ("effective_pair_acq", "effective_pair_known", "effective_cohit"))
        if np.any(h > k + 1e-5) or np.any(k > a + 1e-5) or np.any(h < 0):
            raise ValueError("Invalid effective cross-level evidence")
        if stream["effective_weight_sum"] > stream["unique_ms1_count"] + 1e-5:
            raise ValueError("MS1 effective support cap violated")


def _finite_cast_close(original, cast, tolerance):
    # Same asymmetric tolerance as np.allclose(original, cast), after the
    # required finiteness check. Keep float32 RHS arithmetic identical.
    return (np.isfinite(cast).all()
            and np.less_equal(np.abs(original - cast),
                              tolerance["atol"] + tolerance["rtol"] * np.abs(cast)).all())


@lru_cache(maxsize=128)
def _converter(dtype):
    """Compile Arrow type dispatch once; preserve every conversion check."""
    if pa.types.is_fixed_size_list(dtype) or pa.types.is_list(dtype):
        fixed = dtype.list_size if pa.types.is_fixed_size_list(dtype) else None
        layout = _fixed_numeric_layout(dtype)
        child = _converter(dtype.value_type)
        numeric = (pa.types.is_floating(dtype.value_type) or pa.types.is_integer(dtype.value_type)
                   or pa.types.is_boolean(dtype.value_type))
        target = np.dtype(dtype.value_type.to_pandas_dtype()) if numeric else None
        def convert_list(value, tolerance):
            if value is None:
                return None
            if fixed is not None and len(value) != fixed:
                raise ValueError("Fixed array length mismatch")
            if layout is not None:
                try:
                    a = np.asarray(value)
                except ValueError:
                    a = np.asarray(value, dtype=object)
                if a.dtype != object:
                    shape, dest = layout
                    if a.shape != shape:
                        raise ValueError("Fixed array length mismatch")
                    if dest.kind in "fiu" and not np.isfinite(a).all():
                        raise ValueError("Nonfinite cached numeric array")
                    cast = a.astype(dest, copy=False)
                    if a.dtype != dest:
                        if dest.kind == "f" and not _finite_cast_close(a, cast, tolerance):
                            raise ValueError("Float32 precision loss outside contract")
                        if dest.kind in "iu" and not np.array_equal(a, cast):
                            raise ValueError("Integer conversion loss")
                    return cast.tolist()
            if numeric:
                a = np.asarray(value)
                if a.dtype == object and any(v is None for v in a):
                    return [child(v, tolerance) for v in a]
                if target.kind in "fiu" and not np.isfinite(a).all():
                    raise ValueError("Nonfinite cached numeric array")
                cast = a.astype(target)
                if target.kind == "f" and not _finite_cast_close(a, cast, tolerance):
                    raise ValueError("Float32 precision loss outside contract")
                if target.kind in "iu" and not np.array_equal(a, cast):
                    raise ValueError("Integer conversion loss")
                return cast.tolist()
            return [child(v, tolerance) for v in value]
        return convert_list
    if pa.types.is_struct(dtype):
        fields = tuple((f.name, _converter(f.type)) for f in dtype)
        def convert_struct(value, tolerance):
            return None if value is None else {name: conv(value[name], tolerance) for name, conv in fields}
        return convert_struct
    if pa.types.is_floating(dtype):
        narrow_type = pa.types.is_float32(dtype)
        def convert_float(value, tolerance):
            if value is None:
                return None
            out = float(value)
            if not math.isfinite(out):
                raise ValueError("Nonfinite cached scalar")
            if narrow_type:
                narrow = float(np.float32(out))
                if not math.isfinite(narrow) or abs(out - narrow) > tolerance["atol"] + tolerance["rtol"] * abs(narrow):
                    raise ValueError("Float32 precision loss")
                out = narrow
            return out
        return convert_float
    if pa.types.is_integer(dtype):
        limits = np.iinfo(dtype.to_pandas_dtype())
        def convert_integer(value, tolerance):
            if value is None:
                return None
            out = int(value)
            if out != value or not limits.min <= out <= limits.max:
                raise ValueError("Invalid integer scalar")
            return out
        return convert_integer
    if pa.types.is_boolean(dtype):
        def convert_boolean(value, tolerance):
            if value is None:
                return None
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError("Nonboolean mask")
            return bool(value)
        return convert_boolean
    return lambda value, tolerance: None if value is None else str(value)


@lru_cache(maxsize=16)
def _record_plan(wanted):
    return frozenset(wanted.names), tuple((f.name, _converter(f.type)) for f in wanted)
