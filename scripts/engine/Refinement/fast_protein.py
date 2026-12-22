"""Reusable grouping for Refinement.Legacy.protein_support on validated candidates."""

import numpy as np
import pandas as pd


class ProteinSupport:
    """Create once per candidate frame, with rows and grouping columns held fixed.

    Only the grouping layout is reused. Each call recomputes family minima,
    evidence counts and all diagnostic fields from that fold's PEP vector.
    """

    _keys = ['parent_proteins', 'parent_family', 'refine_eligible', 'parent_index']

    def __init__(self, df):
        self.frame = df
        eligible = self.eligible = df['refine_eligible'].to_numpy(dtype=bool)
        self.take = np.flatnonzero(eligible)
        # The numeric key sorts by protein and then by family. A subsequent
        # stable sort on PEP within each protein preserves the family's tie rank.
        prot, _ = pd.factorize(df['parent_proteins'], sort=True)
        family, family_names = pd.factorize(df['parent_family'], sort=True)
        if np.any(prot < 0) or np.any(family < 0):
            raise ValueError('Validated protein and family identifiers are required')
        stride = max(1, len(family_names))
        pairs, index = np.unique(prot.astype(np.int64) * stride + family,
                                 return_inverse=True)
        active = np.zeros(len(pairs), dtype=bool)
        active[index[eligible]] = True
        self.nfam = n = int(active.sum())
        # n denotes a missing row in the reference left join. An ineligible
        # member of an active pair still receives the pair's diagnostics.
        lookup = np.full(len(pairs), n, dtype=np.intp)
        lookup[active] = np.arange(n)
        self.rows = lookup[index]
        self.eligible_rows = self.rows[eligible]
        _, self.protein, self.counts = np.unique(
            pairs[active] // stride, return_inverse=True, return_counts=True)
        self.sorted_rank = np.arange(n) - np.repeat(
            self.counts.cumsum() - self.counts, self.counts)
        self.top_mask = self.sorted_rank < 4
        self.other = self._expand(self.counts[self.protein] - 1)
        # Rows sharing a parent and group have identical outputs by construction.
        # Compare only the exceptional pairs that do not meet this invariant.
        parent, _ = pd.factorize(df['parent_index'], sort=False)
        if np.any(parent < 0):
            raise ValueError('Validated parent indices are required')
        ref = np.empty(len(df), dtype=np.intp)
        ref[parent] = np.arange(len(df))
        other = ref[parent]
        different = (self.rows != self.rows[other]) | (eligible != eligible[other])
        self.check = np.flatnonzero(different)
        self.ref = other[different]

    def _expand(self, values):
        return np.append(values, values.dtype.type(0))[self.rows]

    def __call__(self, df, base_pep, threshold=.01):
        if df is not self.frame and not df[self._keys].equals(self.frame[self._keys]):
            raise ValueError('Create a new ProteinSupport for a different candidate frame')
        if isinstance(base_pep, pd.Series):
            base_pep = base_pep.reindex(df.index)
        pep = np.asarray(base_pep)
        if pep.shape != (len(df),) or not np.isfinite(pep).all():
            raise ValueError('Expected a finite PEP per candidate')
        # The reference pivot creates all four empty strength columns as float64.
        if pep.dtype.kind != 'f' or not self.nfam:
            pep = pep.astype(np.float64)
        minima = np.full(self.nfam, np.inf, dtype=pep.dtype)
        np.minimum.at(minima, self.eligible_rows, pep[self.take])
        strong = minima <= threshold
        protein = self.protein
        total = np.bincount(protein[strong], minlength=len(self.counts))
        n_other = self._expand(total[protein] - strong)
        if (n_other > self.other).any():
            raise AssertionError('More strong families than other families')

        order = np.lexsort((minima, protein))
        rank = np.empty_like(order)
        rank[order] = self.sorted_rank
        strength = 1 - minima
        top = np.zeros((4, len(self.counts)), dtype=pep.dtype)
        best = order[self.top_mask]
        top[rank[best], protein[best]] = strength[best]
        first3 = top[0] + top[1] + top[2]
        values = {
            'support_n_other': n_other,
            'support_top1': self._expand(np.where(rank == 0, top[1, protein], top[0, protein])),
            'support_top2': self._expand(np.where(rank <= 1, top[2, protein], top[1, protein])),
            'support_sum_top3': self._expand(np.where(
                rank < 3, (first3 + top[3])[protein] - strength, first3[protein])),
            'n_other_families': self.other.copy(),
            'support_stratum': np.where(self.eligible, np.minimum(n_other, 2), -1),
        }
        if self.check.size and any(
                np.any(v[self.check] != v[self.ref]) for v in values.values()):
            raise AssertionError('Inconsistent support within parent index')
        return pd.DataFrame(values, index=df.index, copy=False)
