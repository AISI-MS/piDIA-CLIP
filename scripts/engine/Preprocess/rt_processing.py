"""Shared-grid revision and validated Gaussian width in output sample units."""
import math
import numbers


def validate_sigma(value, name="Database.smooth_sigma"):
    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) or value < 0):
        raise ValueError(f"{name} must be a finite number >= 0; 0 disables smoothing")
    return float(value)


def read_smooth_sigma(args):
    return validate_sigma(args.get_config("Database", "smooth_sigma", default=2.0))
