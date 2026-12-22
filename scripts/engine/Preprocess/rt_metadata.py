"""Nullable source RT scalars; never substitute trace endpoints or zero values."""
import numbers

import numpy as np
import pandas as pd

RT_FIELDS = (
    "rt_start", "rt_end", "rt_observed_min", "rt_predicted_min", "rt_delta_min",
)
RT_METADATA_VERSION = "rtinfo-v1"


def normalize_rt_scalar(value, field):
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{field} must be numeric or null")
    value = float(value)
    if np.isnan(value):
        return None
    if not np.isfinite(value):
        raise ValueError(f"{field} must be finite or null")
    return value


def normalize_rt_info(record):
    result = {field: normalize_rt_scalar(record.get(field), field) for field in RT_FIELDS}
    start, end = result["rt_start"], result["rt_end"]
    if start is not None and end is not None and start > end:
        raise ValueError("rt_start exceeds rt_end (both must be in minutes)")
    observed, predicted, delta = (result[field] for field in RT_FIELDS[2:])
    if all(value is not None for value in (observed, predicted, delta)):
        # Allow float32 source subtraction/rounding without modifying source values.
        if not np.isclose(delta, observed - predicted, rtol=1e-6, atol=1e-5):
            raise ValueError("rt_delta_min disagrees with rt_observed_min - rt_predicted_min")
    return result


def arrow_rt_metadata():
    return {
        b"rt_metadata_version": RT_METADATA_VERSION.encode(),
        b"rt_scalar_unit": b"minute",
        b"rt_trace_unit": b"second",
        b"rt_delta_definition": b"rt_observed_min - rt_predicted_min",
        b"rt_window_source": b"original DIA-NN RT.Start / RT.Stop, in minutes",
        b"rt_observed_source": b"DIA-NN report RT",
        b"rt_predicted_source": b"DIA-NN report Predicted.RT",
    }
