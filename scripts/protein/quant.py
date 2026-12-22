"""Protein quantities from direct, uniquely mapped precursor observations."""
from numbers import Integral

import numpy as np
import pandas as pd


GROUP = ['Protein.Group', 'Run']
SEQUENCE = 'Stripped.Sequence'
Q = 'piDIA-CLIP.Q.Value'
INTENSITY = 'piDIA-CLIP.Quantity'
LFQ = 'piDIA-CLIP.PG.Quant.MaxLFQ'
TOP = 'piDIA-CLIP.PG.Quant.TopK'


def _precursors(observations, precursor_fdr):
    q = pd.to_numeric(observations[Q], errors='raise')
    keep = q.between(0, precursor_fdr)
    if 'Label' in observations:
        keep &= observations['Label'].eq(1)
    cols = GROUP + [SEQUENCE, 'Modified.Sequence', 'Precursor.Charge', INTENSITY]
    data = observations.loc[keep, cols].copy()
    data[Q] = q.loc[keep]
    data = data.dropna(subset=cols[:-1])
    data = data.loc[data['Protein.Group'].ne('') & data[SEQUENCE].ne('')].copy()

    # Match the common-library key used in the three-species analysis.
    modified = data.pop('Modified.Sequence').astype('string').str.strip('_')
    data['modified'] = (
        modified.str.replace(r'\(UniMod:4\)|\(UNIMOD:4\)|\[160\.0\d+\]|\[57\.0\d+\]', '', regex=True)
        .str.replace(r'\(UniMod:35\)|\(UNIMOD:35\)|\(ox\)|\[147\.0\d+\]', '[OX]', regex=True)
    )
    data['charge'] = pd.to_numeric(data.pop('Precursor.Charge'), errors='raise')
    data = data.sort_values(Q, kind='stable').drop_duplicates(['Run', 'modified', 'charge'])
    # Do not substitute a weaker identification if the winning peak is missing.
    qty = pd.to_numeric(data[INTENSITY], errors='raise').astype(float)
    data[INTENSITY] = qty
    return data.loc[np.isfinite(qty) & qty.gt(0), GROUP + [SEQUENCE, INTENSITY]]


def _precursor_mean(data, top_k, iqr_multiplier, mad_multiplier):
    qty = data[INTENSITY]
    groups = [data[key] for key in GROUP]
    grouped = qty.groupby(groups, sort=False, observed=True)
    small = grouped.transform('size').le(3)
    if top_k:
        q1 = grouped.transform('quantile', .25)
        q3 = grouped.transform('quantile', .75)
        fence = iqr_multiplier * (q3 - q1)
        valid = qty.where(small | qty.between(q1 - fence, q3 + fence))
        ranks = valid.groupby(groups, sort=False, observed=True).rank(method='first', ascending=False)
        values = valid.where(ranks.le(top_k))
    else:
        logs = np.log2(qty)
        deviation = (logs - logs.groupby(groups, observed=True).transform('median')).abs()
        mad = deviation.groupby(groups, observed=True).transform('median')
        values = qty.where(small | mad.eq(0) | deviation.le(mad_multiplier * 1.4826 * mad))
    return values.groupby(groups, observed=True).mean().rename(TOP)


def _fit(logs):
    """Reconstruct quantities for one protein. Rows are observed runs, columns peptides."""
    n, peptides = logs.shape
    base = np.nanmedian(logs)
    if n == 1:
        return np.exp2([base])
    if peptides == 1:
        return np.exp2(base + logs[:, 0] - logs.mean())

    # Each run pair contributes one median ratio with unit weight. Accumulate
    # the graph Laplacian to avoid a dense (run pairs x runs) design matrix.
    i, j = np.triu_indices(n, 1)
    laplacian = np.zeros((n, n))
    rhs = np.zeros(n)
    block = max(1, 1_000_000 // peptides)
    for start in range(0, len(i), block):
        left, right = i[start:start + block], j[start:start + block]
        differences = logs[right] - logs[left]
        shared = np.isfinite(differences).any(axis=1)
        if not shared.any():
            continue
        left, right = left[shared], right[shared]
        ratios = np.nanmedian(differences[shared], axis=1)
        laplacian[left, right] = laplacian[right, left] = -1
        np.add.at(rhs, left, -ratios)
        np.add.at(rhs, right, ratios)
    degree = -laplacian.sum(axis=1)
    if (degree == n - 1).all():
        effects = rhs / n
    else:
        # The minimum-norm solution has zero mean. A connected graph has
        # exactly one null direction. More than one leaves all runs missing.
        np.fill_diagonal(laplacian, degree)
        effects, _, rank, _ = np.linalg.lstsq(laplacian, rhs, rcond=None)
        if rank != n - 1:
            return np.full(n, np.nan)
    return np.exp2(base + effects)


def _maxlfq(data):
    peptide = data.groupby(GROUP + [SEQUENCE], sort=True, observed=True)[INTENSITY].sum()
    logs = np.log2(peptide)
    if data['Run'].nunique() <= 1:
        return np.exp2(logs.groupby(level=GROUP, observed=True).median()).rename(LFQ)

    # Materialize only the current protein's matrix. The sorted group keys put
    # results in the same order as the distinct (protein, run) index below.
    protein, run, sequence = logs.index.codes
    values = logs.to_numpy()
    boundaries = np.r_[0, np.flatnonzero(np.diff(protein)) + 1, len(logs)]
    results = []
    for begin, end in zip(boundaries[:-1], boundaries[1:]):
        ids, rows = np.unique(run[begin:end], return_inverse=True)
        peptides, cols = np.unique(sequence[begin:end], return_inverse=True)
        matrix = np.full((len(ids), len(peptides)), np.nan)
        matrix[rows, cols] = values[begin:end]
        results.append(_fit(matrix))
    index = logs.index.droplevel(SEQUENCE).drop_duplicates()
    return pd.Series(np.concatenate(results), index=index, name=LFQ)


def quantify(observations, runs, top_k=3, *, precursor_fdr=.01,
             iqr_multiplier=1.5, mad_multiplier=3.5):
    """Return one row per quantified (run, accession), suitable for a left join.

    The caller selects direct targets mapping to a single non-contaminant
    accession in the common library. Set top_k=0 for all-precursor averaging.
    Unobserved run/protein pairs remain absent. No MBR or imputation is used.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 0:
        raise ValueError('top_k must be a non-negative integer')
    if not 0 <= precursor_fdr <= 1:
        raise ValueError('precursor_fdr must be between 0 and 1')
    if not all(np.isfinite(x) and x >= 0 for x in [iqr_multiplier, mad_multiplier]):
        raise ValueError('outlier multipliers must be finite and non-negative')
    runs = pd.Index(runs)
    if not runs.is_unique or not observations['Run'].isin(runs).all():
        raise ValueError('Duplicate run names or an unknown run in the observations')
    data = _precursors(observations, precursor_fdr)
    if data.empty:
        return data[['Run', 'Protein.Group']].assign(**{LFQ: np.nan, TOP: np.nan})
    mean = _precursor_mean(data, top_k, iqr_multiplier, mad_multiplier)
    result = _maxlfq(data).to_frame().join(mean, validate='1:1').reset_index()
    return result[['Run', 'Protein.Group', LFQ, TOP]]
