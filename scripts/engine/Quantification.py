"""Quant v2 on raw XIC-v8 batches. The same selection drives reporting and MBR."""
import numpy as np
import pyarrow.compute as pc
from numba import njit

TOP_K = 6
IDENTITY = ('frag_type', 'frag_series_number', 'frag_charge', 'frag_loss_type')
FIELDS = ['frag_RT', 'frag_chrom', 'frag_lib_rel_intensity', *IDENTITY]


@njit(cache=True)
def _integrate(fo, ro, yo, lib, rt, chrom, identity, top_k, minimum_positive_areas):
    n = len(fo) - 1
    quantity = np.full(n, np.nan)
    slots = np.full((n, top_k), -1, np.int16)
    unique = np.empty(256, np.int64)
    for i in range(n):
        start, stop = ro[i], ro[i+1]
        if stop - start < 2:
            continue
        for t in range(start + 1, stop):
            if rt[t] < rt[t-1]:
                raise ValueError('Decreasing fragment RT')
        # Replacing a duplicate preserves the first occurrence's position for ties.
        count = 0
        for j in range(fo[i], fo[i+1]):
            for k in range(count):
                if identity[j] == identity[unique[k]]:
                    if lib[j] > lib[unique[k]]:
                        unique[k] = j
                    break
            else:
                unique[count] = j
                count += 1
        order = np.argsort(-lib[unique[:count]], kind='mergesort')
        total = 0.0
        support = 0
        for rank, k in enumerate(order[:top_k]):
            j = unique[k]
            slots[i, rank] = j - fo[i]
            area = 0.0
            for t in range(start + 1, stop):
                h = yo[j] + (t - start)
                area += (rt[t] - rt[t-1]) * (chrom[h] + chrom[h-1]) * 0.5
            if not np.isfinite(area) or area < 0:
                raise ValueError('Invalid raw fragment area')
            if area > 0:
                total += area
                support += 1
        if support >= minimum_positive_areas:
            quantity[i] = total / support
    return quantity, slots


def _offsets(column):
    if column.null_count:
        raise ValueError('Missing fragment list')
    offsets = np.asarray(column.offsets, dtype=np.int64)
    return offsets - offsets[0]


def _numbers(column):
    values = np.asarray(column, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite raw quantification input')
    return values


def measure(batch, top_k=TOP_K, minimum_positive_areas=1):
    """Return full-window quantities and original slots (-1 for padding), including zero-area slots."""
    if not 1 <= minimum_positive_areas <= top_k <= 12:
        raise ValueError('Expected 1 <= minimum_positive_areas <= top_k <= 12')
    lib = batch.column('frag_lib_rel_intensity')
    rt = batch.column('frag_RT')
    fo, ro = _offsets(lib), _offsets(rt)
    if np.any(np.diff(fo) > 256):
        raise ValueError('Quant v2 supports up to 256 raw fragments per record')
    for field in ('frag_chrom', *IDENTITY):
        if not np.array_equal(_offsets(batch.column(field)), fo):
            raise ValueError(f'Misaligned fragment column: {field}')
    traces = batch.column('frag_chrom').flatten()
    yo = _offsets(traces)
    if not np.array_equal(np.diff(yo), np.repeat(np.diff(ro), np.diff(fo))):
        raise ValueError('Chromatogram length differs from fragment RT')
    intensity = _numbers(lib.flatten())
    if (intensity < 0).any():
        raise ValueError('Negative library intensity')
    # Exact per-batch tuple IDs. Four independent 16-bit dictionary codes fit in uint64.
    identity = np.zeros(len(intensity), dtype=np.uint64)
    for field in IDENTITY:
        encoded = pc.dictionary_encode(batch.column(field).flatten())
        if len(encoded.dictionary) >= 65536:
            raise ValueError(f'Too many distinct values in {field}')
        codes = np.asarray(pc.fill_null(encoded.indices, -1), dtype=np.int64) + 1
        identity = (identity << 16) | codes.astype(np.uint64)
    return _integrate(fo, ro, yo, intensity, _numbers(rt.flatten()),
                      _numbers(traces.flatten()), identity, top_k, minimum_positive_areas)
