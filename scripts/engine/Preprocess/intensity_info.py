"""Align DIA-NN library intensities with compact fragment slots."""
import numpy as np

VERSION = "rtinfo-intinfo-v1"
META = {b"intinfo_version": VERSION.encode(),
        b"frag_lib_rel_intensity_source": b"DIA-NN library Relative.Intensity",
        b"frag_lib_rel_intensity_axis": b"fragment_mz_raw",
        b"fragment_lib_intensity_axis": b"fragment_mz",
        b"fragment_selection": b"source order, first ion_num, right zero padding"}

def intensity_record(mz, raw, slots):
    mz = np.asarray(mz, dtype=np.float64)
    if mz.ndim != 1 or not np.isfinite(mz).all():
        raise ValueError("Invalid raw fragment m/z")
    values = np.zeros(slots, np.float32)
    valid = np.zeros(slots, bool)
    if raw is not None:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.shape != mz.shape or np.isinf(arr).any() or (arr < 0).any():
            raise ValueError("Fragment library intensity and m/z must align and be nonnegative")
        n = min(len(arr), slots)
        valid[:n] = np.isfinite(arr[:n]) & (mz[:n] > 0)
        values[:n] = np.where(valid[:n], arr[:n], 0)
    return dict(fragment_lib_intensity=values.tolist(),
                fragment_lib_intensity_valid=valid.tolist())
