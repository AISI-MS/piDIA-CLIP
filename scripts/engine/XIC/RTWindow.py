"""RT window perturbation in minutes, sampled once before worker dispatch."""
import hashlib
import numpy as np


def validate_jitter(enabled, ratio, seed):
    if not isinstance(enabled, bool):
        raise ValueError('rt_jitter_enabled must be True or False')
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not np.isfinite(ratio) or ratio < 0:
        raise ValueError('rt_jitter_ratio must be a finite nonnegative number')
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError('rt_jitter_seed must be a nonnegative integer')


def prepare_rt_windows(frame, enabled=False, ratio=0.10, seed=42, source_key=''):
    validate_jitter(enabled, ratio, seed)
    result = frame.copy()
    result['rt_start_original'] = frame['rt_start']
    result['rt_stop_original'] = frame['rt_stop']
    # Do not convert, clamp, reorder, or sample when disabled (or ratio is zero).
    if enabled and ratio > 0 and len(frame):
        starts = frame['rt_start'].to_numpy(dtype=float)
        stops = frame['rt_stop'].to_numpy(dtype=float)
        widths = stops - starts
        if not (np.isfinite(starts).all() and np.isfinite(stops).all() and (starts >= 0).all() and (widths > 0).all()):
            raise ValueError('RT jitter requires finite, nonnegative starts and positive window widths')
        limits = widths * ratio
        if not np.isfinite(limits).all():
            raise ValueError('rt_jitter_ratio overflows the RT window width')
        digest = hashlib.sha256(str(source_key).encode('utf-8')).digest()
        entropy = [seed] + [int(x) for x in np.frombuffer(digest, dtype='<u4')]
        rng = np.random.default_rng(np.random.SeedSequence(entropy))
        new_starts, new_stops = starts.copy(), stops.copy()
        pending = np.arange(len(frame))
        # Independent uniform offsets, conditioned on a valid window after clipping at zero.
        for _ in range(128):
            offsets = rng.uniform(-1, 1, size=(len(pending), 2)) * limits[pending, None]
            new_starts[pending] = np.maximum(0, starts[pending] + offsets[:, 0])
            new_stops[pending] = stops[pending] + offsets[:, 1]
            valid = np.isfinite(new_starts[pending]) & np.isfinite(new_stops[pending]) & (new_stops[pending] > new_starts[pending])
            pending = pending[~valid]
            if not len(pending):
                break
        else:
            raise ValueError('Unable to sample valid RT windows; reduce rt_jitter_ratio')
        result['rt_start'] = new_starts
        result['rt_stop'] = new_stops
    result['rt_start_used'] = result['rt_start']
    result['rt_stop_used'] = result['rt_stop']
    return result
