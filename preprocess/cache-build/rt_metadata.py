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


def validate_source_rt_schema(schema):
    """Absent units use this reader's minute/second contract; reject conflicts."""
    metadata = schema.metadata or {}
    for key, expected in ((b"rt_scalar_unit", b"minute"), (b"rt_trace_unit", b"second")):
        actual = metadata.get(key)
        if actual is not None and actual != expected:
            raise ValueError(f"Source {key.decode()}={actual!r}; expected {expected!r}")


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
