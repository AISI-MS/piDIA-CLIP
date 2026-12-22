"""Attach measured MBR v4 quantities without changing the precursor FDR gate."""
from pathlib import Path

import numpy as np
import pandas as pd


KEY = 'Precursor.Id'
QUANTITY = 'piDIA-CLIP.MBR.Quantity'
ORIGIN = 'piDIA-CLIP.MBR.Origin'


def attach_mbr(frame, run, quant_dir):
    """Add this run's calibrated measurements and origin (0 missing, 1 direct, 2 rescued)."""
    if not frame['Run'].isin([run]).all() or not frame['Label'].isin([0, 1]).all():
        raise ValueError(f'{run}: invalid report run or label')
    target = frame['Label'].eq(1)
    keys = frame[KEY].where(target)
    if keys[target].isna().any() or keys[target].duplicated().any():
        raise ValueError(f'{run}: missing or duplicate target precursor')

    def read_column(kind):
        path = Path(quant_dir) / f'measured.{kind}.parquet'
        values = pd.read_parquet(path, columns=[run])[run]
        if values.index.name != KEY or values.index.hasnans or not values.index.is_unique:
            raise ValueError(f'{run}: invalid precursor index in {path.name}')
        return values

    quantity = read_column('linear')
    origin = read_column('origin')
    if not quantity.index.equals(origin.index):
        raise ValueError(f'{run}: MBR matrix indices differ')
    if not origin.isin([0, 1, 2]).all():
        raise ValueError(f'{run}: invalid MBR origin')
    measured = origin.ne(0)
    if (not np.array_equal(quantity.notna(), measured) or
            not (np.isfinite(quantity[measured]) & quantity[measured].gt(0)).all()):
        raise ValueError(f'{run}: MBR quantities disagree with origin')
    if not origin.index[measured].isin(keys[target]).all():
        raise ValueError(f'{run}: MBR measurement has no matching target')

    result = frame.copy(deep=False)
    result[QUANTITY] = keys.map(quantity)
    result[ORIGIN] = keys.map(origin).fillna(0).astype('uint8')
    return result
