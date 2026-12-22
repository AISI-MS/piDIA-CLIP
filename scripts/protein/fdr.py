"""Run-specific P0 protein competition on frozen, group-specific evidence."""
import numpy as np
import pandas as pd


GROUP = 'Protein.Group'
FAMILY = 'parent_family'
SCORE = 'piDIA-CLIP.Logits'


def _curve(winners):
    """Count whole score blocks so that input order cannot affect tied q values."""
    is_target = winners['winner'].eq('target').fillna(False).astype('int64')
    blocks = (is_target.groupby(winners['winner_score'], sort=False)
              .agg(n_target='sum', n_total='size').sort_index(ascending=False))
    blocks['n_decoy'] = blocks.pop('n_total') - blocks['n_target']
    blocks['cum_target'] = blocks['n_target'].cumsum()
    blocks['cum_decoy'] = blocks['n_decoy'].cumsum()
    targets = blocks['cum_target'].to_numpy(dtype=np.float64)
    decoys = blocks['cum_decoy'].to_numpy(dtype=np.float64)
    for offset, name in ((1, 'plus_one'), (0, 'no_plus_one')):
        fdr = np.divide(decoys + offset, targets, out=np.ones_like(targets), where=targets > 0)
        fdr = np.minimum(fdr, 1.)
        blocks['td_fdr_' + name] = fdr
        blocks['td_q_' + name] = np.minimum.accumulate(fdr[::-1])[::-1]
    return blocks


def compete(evidence, groups, *, verified=False):
    """Return all static groups and a score-block curve for exactly one run.

    The caller audits parent/precursor uniqueness and search opportunities.
    verified=True requires proof that every absent eligible side is a known
    no-match. Otherwise the observed-side ranking is exploratory and cannot
    generate official winners or PG q values.
    """
    if not isinstance(verified, (bool, np.bool_)):
        raise TypeError('verified must be boolean')
    if 'Run' in evidence and evidence['Run'].nunique(dropna=False) > 1:
        raise ValueError('protein competition requires a single run')
    if groups[GROUP].isna().any() or not groups[GROUP].is_unique:
        raise ValueError('expected one record per static protein group')
    if not groups['n_specific_families'].between(0, groups['n_families']).fillna(False).all():
        raise ValueError('invalid group-specific family counts')
    rows = evidence[[GROUP, FAMILY, 'Label', SCORE]].copy()
    if not rows['Label'].isin([0, 1]).all():
        raise ValueError('expected Label=1 for target or Label=0 for decoy')
    rows[SCORE] = rows[SCORE].astype(np.float64)
    if not np.isfinite(rows[SCORE]).all():
        raise ValueError('matched evidence must contain finite logits')
    table = groups.reset_index(drop=True).copy()
    table['pair_group_id'] = table[GROUP]
    eligible = table['n_specific_families'].gt(0).to_numpy(dtype=bool)
    if rows[FAMILY].isna().any() or not rows[GROUP].isin(table.loc[eligible, GROUP]).all():
        raise ValueError('evidence must map to a resolved group and family')
    if rows[[GROUP, FAMILY]].drop_duplicates()[FAMILY].duplicated().any():
        raise ValueError('shared family in protein competition')

    # Sorted family keys give a deterministic best-family name for tied maxima.
    # Target and decoy maxima are always computed separately.
    families = (rows.groupby(['Label', GROUP, FAMILY], observed=True, sort=True)
                [SCORE].max().reset_index())
    for label, side in ((1, 'target'), (0, 'decoy')):
        side_rows = families.loc[families['Label'] == label]
        by_group = side_rows.groupby(GROUP, observed=True, sort=False)
        best = side_rows.loc[by_group[SCORE].idxmax()].set_index(GROUP)
        table[side + '_score'] = table[GROUP].map(best[SCORE]).astype(float)
        table[side + '_best_family'] = table[GROUP].map(best[FAMILY]).astype('string')
        table['n_' + side + '_families'] = table[GROUP].map(by_group.size()).fillna(0).astype(int)

    has_t = table['target_score'].notna().to_numpy()
    has_d = table['decoy_score'].notna().to_numpy()
    table['pair_status'] = np.select(
        [~eligible, has_t & has_d, has_t, has_d],
        ['unresolved_shared_only', 'both_observed', 'target_only', 'decoy_only'],
        default='no_candidates' if verified else 'no_observations')
    if verified:
        for side in ('target', 'decoy'):
            col = side + '_score'
            table.loc[eligible & table[col].isna(), col] = -np.inf
    target = table['target_score'].to_numpy()
    decoy = table['decoy_score'].to_numpy()
    table['is_tie'] = has_t & has_d & (target == decoy)
    target_better = has_t & (~has_d | (target > decoy))
    observed = has_t | has_d
    table['winner'] = pd.Series(np.where(target_better, 'target', 'decoy'), dtype='string').where(observed)
    table['winner_score'] = np.where(observed, np.fmax(target, decoy), np.nan)
    blocks = _curve(table)
    for col in ('cum_target', 'cum_decoy', 'td_q_plus_one', 'td_q_no_plus_one'):
        table[col] = table['winner_score'].map(blocks[col])
        if col.startswith('cum_'):
            table[col] = table[col].astype('Int64')
    table['td_mode'] = blocks['td_mode'] = 'formal' if verified else 'exploratory'
    table['protein_target_winner'] = verified & target_better
    table['piDIA-CLIP.PG.Q.Value'] = table['td_q_plus_one'].where(table['protein_target_winner'])
    return table, blocks.reset_index()
