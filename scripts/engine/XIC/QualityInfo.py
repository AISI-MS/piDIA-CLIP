"""Normalize optional DIA-NN precursor Q-values without filtering records."""
import logging
import numpy as np
import pandas as pd


def add_qvalue(frame, aliases=('Q.Value',)):
    frame = frame.copy()
    column = next((name for name in aliases if name in frame.columns), None)
    if column is None:
        logging.warning("DIA-NN Q-value column missing; diann_qvalue will be null")
        frame['diann_qvalue'] = np.nan
    else:
        values = pd.to_numeric(frame[column], errors='raise').astype(float)
        invalid = values.notna() & (~np.isfinite(values) | (values < 0) | (values > 1))
        if invalid.any():
            raise ValueError("DIA-NN Q-values must be null or finite numbers in [0, 1]")
        frame['diann_qvalue'] = values
    return frame
