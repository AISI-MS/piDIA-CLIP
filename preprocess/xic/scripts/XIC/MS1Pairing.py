"""Pair existing MS1 measurements to MS2 by the most recent preceding scan."""
from dataclasses import replace
import numpy as np


def pair_previous_ms1(precursors, fragments, max_gap_sec=0.0):
    if not precursors or not fragments:
        raise ValueError('Pairing requires precursor and fragment trace containers')
    pre, frag = precursors[0], fragments[0]
    p = np.asarray(pre.rt_array, dtype=float)
    f = np.asarray(frag.rt_array, dtype=float)
    for name, values in [('MS1', p), ('MS2', f)]:
        if not np.isfinite(values).all() or (np.diff(values) < 0).any():
            raise ValueError(f'{name} RT must be finite and sorted')
    for traces, reference in [(precursors, pre), (fragments, frag)]:
        for trace in traces:
            if (trace.rt_array != reference.rt_array or
                    len(trace.intensity_array) != len(reference.rt_array) or
                    len(trace.ppm_array) != len(reference.rt_array)):
                raise ValueError('Inconsistent time axes or lengths within one MS level')
            for field in ('observed_mz_array', 'match_valid_array'):
                values = getattr(trace, field, None)
                if values is not None and len(values) != len(reference.rt_array):
                    raise ValueError(f'Inconsistent {field} length')
            if trace.scan_indices != reference.scan_indices or trace.scan_ids != reference.scan_ids:
                raise ValueError('Inconsistent scan identities within one MS level')
    # Extraction indices are stable RT-sorted scan positions. They disambiguate
    # equal timestamps using original file order, so a later scan is never used.
    if pre.scan_indices is not None and frag.scan_indices is not None:
        pi = np.asarray(pre.scan_indices, dtype=np.int64)
        fi = np.asarray(frag.scan_indices, dtype=np.int64)
        if len(pi) != len(p) or len(fi) != len(f) or (np.diff(pi) <= 0).any() or (np.diff(fi) <= 0).any():
            raise ValueError('Invalid scan indices')
        indices = np.searchsorted(pi, fi, side='left') - 1
    else:
        indices = np.searchsorted(p, f, side='right') - 1
    valid = indices >= 0
    delta = np.full(len(f), np.nan)
    delta[valid] = f[valid] - p[indices[valid]]
    valid &= delta >= 0
    if max_gap_sec > 0:
        valid &= delta <= max_gap_sec

    def take(values, missing=None):
        if values is None:
            return None
        return [values[int(j)] if ok else missing for j, ok in zip(indices, valid)]

    paired = [replace(trace, rt_array=take(trace.rt_array),
                      intensity_array=take(trace.intensity_array),
                      ppm_array=take(trace.ppm_array, 0.0),
                      observed_mz_array=take(trace.observed_mz_array),
                      match_valid_array=take(trace.match_valid_array, False),
                      scan_ids=take(trace.scan_ids), scan_indices=take(trace.scan_indices))
              for trace in precursors]
    return paired, dict(ms1_pair_valid=valid.tolist(),
                        ms1_ms2_delta_rt_sec=[float(x) if ok else None for x, ok in zip(delta, valid)])
