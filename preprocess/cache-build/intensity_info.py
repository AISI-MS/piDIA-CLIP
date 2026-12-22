"""DIA-NN intensity provenance and channel alignment for the rtinfo-intinfo cache."""
import numpy as np

VERSION = "rtinfo-intinfo-v1"
META = {b"intinfo_version": VERSION.encode(),
        b"frag_lib_rel_intensity_source": b"DIA-NN library Relative.Intensity",
        b"frag_lib_rel_intensity_axis": b"fragment_mz_raw",
        b"fragment_lib_intensity_axis": b"fragment_mz",
        b"fragment_selection": b"source order, first ion_num, right zero padding"}

def check_input(schema, *, compact=False):
    required = ("frag_mz", "frag_lib_rel_intensity", "rt_delta_min")
    if not compact:
        required += ("rt_start", "rt_end", "rt_observed_min", "rt_predicted_min")
    for key in required:
        if key not in schema.names:
            raise ValueError(f"Required input column missing: {key}")
    metadata = schema.metadata or {}
    for key, value in [(b"frag_lib_rel_intensity_source", META[b"frag_lib_rel_intensity_source"]),
                       (b"frag_lib_rel_intensity_axis", b"frag_mz"),
                       (b"rt_delta_definition", b"rt_observed_min - rt_predicted_min")]:
        if metadata.get(key) != value:
            raise ValueError(f"Unexpected input metadata: {key!r}")

def intensity_record(mz, raw, slots, *, compact=False):
    mz = np.asarray(mz, dtype=np.float64)
    if mz.ndim != 1 or not np.isfinite(mz).all():
        raise ValueError("Invalid raw fragment m/z")
    values = np.zeros(slots, np.float32)
    valid = np.zeros(slots, bool)
    original = None
    if raw is not None:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.shape != mz.shape or np.isinf(arr).any() or (arr < 0).any():
            raise ValueError("Fragment library intensity and m/z must align and be nonnegative")
        n = min(len(arr), slots)
        valid[:n] = np.isfinite(arr[:n]) & (mz[:n] > 0)
        values[:n] = np.where(valid[:n], arr[:n], 0)
        if not compact:
            original = arr.tolist()
            if np.isnan(arr).any():
                original = [x if np.isfinite(x) else None for x in original]
    result = dict(fragment_lib_intensity=values.tolist(), fragment_lib_intensity_valid=valid.tolist())
    if not compact:
        result.update(fragment_mz_raw=mz.tolist(), frag_lib_rel_intensity=original)
    return result
