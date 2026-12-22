"""Report-derived RT metadata in minutes, independent of extraction jitter."""
import logging
import numpy as np
import pandas as pd

RT_FIELDS = ['rt_observed_min', 'rt_predicted_min', 'rt_delta_min']

def add_rt_info(frame, observed='RT', predicted='Predicted.RT'):
    frame = frame.copy()
    for source, dest in [(observed, RT_FIELDS[0]), (predicted, RT_FIELDS[1])]:
        values = pd.to_numeric(frame[source], errors='coerce') if source in frame else pd.Series(np.nan, index=frame.index)
        invalid = ~np.isfinite(values)
        frame[dest] = values.mask(invalid).astype(float)
    frame[RT_FIELDS[2]] = frame[RT_FIELDS[0]] - frame[RT_FIELDS[1]]
    frame[RT_FIELDS[2]] = frame[RT_FIELDS[2]].where(np.isfinite(frame[RT_FIELDS[2]]))
    return frame

def attach_rt_info(frame, report, keys):
    """Match full report identity/window without changing legacy extraction rows."""
    lookup = report[keys + RT_FIELDS].copy()
    if 'decoy' not in keys:
        ambiguous = frame.groupby('pr_id')['decoy'].nunique()
        lookup.loc[lookup['pr_id'].isin(ambiguous[ambiguous > 1].index), RT_FIELDS] = np.nan
    conflicts = lookup.groupby(keys, dropna=False)[RT_FIELDS].transform('nunique', dropna=False).gt(1).any(axis=1)
    if conflicts.any():
        logging.warning('%s RT identity/window groups conflict; RT metadata is null', len(lookup.loc[conflicts, keys].drop_duplicates()))
        lookup.loc[conflicts, RT_FIELDS] = np.nan
    lookup = lookup.drop_duplicates(keys)
    result = frame.merge(lookup, on=keys, how='left', sort=False, validate='many_to_one', indicator='_rt_match')
    unmatched = result['_rt_match'].eq('left_only').sum()
    if unmatched:
        logging.warning('%s legacy records have no report RT identity/window match', unmatched)
    return result.drop(columns='_rt_match')
