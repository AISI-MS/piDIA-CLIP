import hashlib
import numpy as np
import pandas as pd

def td_q(score, target, decoy_weight=1.0):
    score = np.asarray(score, float)
    target = np.asarray(target, bool)
    weight = np.broadcast_to(np.asarray(decoy_weight, float), score.shape)
    assert np.isfinite(score).all() and np.isfinite(weight).all() and (weight > 0).all()
    order = np.argsort(-score, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(score[order]) != 0), len(score) - 1]
    t = np.cumsum(target[order])[ends]
    d = np.cumsum(np.where(target[order], 0., weight[order]))[ends]
    fdr = np.divide(d, t, out=np.full(len(t), np.inf), where=t > 0)
    q = np.minimum(1., np.minimum.accumulate(fdr[::-1])[::-1])
    result = np.empty(len(score))
    result[order] = np.repeat(q, np.diff(np.r_[-1, ends]))
    return result

def pep_q(pep):
    pep = np.asarray(pep, float)
    order = np.argsort(pep, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(pep[order]) != 0), len(pep) - 1]
    values = np.cumsum(pep[order])[ends] / (ends + 1)
    values = np.minimum.accumulate(values[::-1])[::-1]
    result = np.empty(len(pep))
    result[order] = np.repeat(values, np.diff(np.r_[-1, ends]))
    return result

class UnionFind:
    def __init__(self): self.parent = {}
    def find(self, v):
        p = self.parent.setdefault(v, v)
        while p != self.parent[p]:
            self.parent[p] = self.parent[self.parent[p]]
            p = self.parent[p]
        while v != p:
            nxt = self.parent[v]
            self.parent[v] = p
            v = nxt
        return p
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b: self.parent[max(a, b)] = min(a, b)

def protein_folds(df, nfold=5):
    uf = UnionFind()
    for family, proteins in df[['parent_family', 'parent_proteins']].drop_duplicates().itertuples(index=False, name=None):
        node = 'seq:' + family
        uf.find(node)
        for protein in proteins.split(';'):
            if protein: uf.union(node, 'protein:' + protein)
    components = df.parent_family.map(lambda x: uf.find('seq:' + x))
    counts = components.value_counts().to_dict()
    loads = [0] * nfold
    mapping = {}
    for component in sorted(counts, key=lambda k: (-counts[k], hashlib.sha256(k.encode()).hexdigest())):
        fold = int(np.argmin(loads))
        mapping[component] = fold
        loads[fold] += counts[component]
    folds = components.map(mapping).to_numpy(int)
    assert pd.DataFrame({'family': df.parent_family, 'fold': folds}).groupby('family').fold.nunique().max() == 1
    return folds, components.to_numpy(), dict(components=len(counts), fold_rows=loads,
                                              largest_component_rows=max(counts.values()))

def protein_support(df, base_pep, threshold=.01):
    z = df[['parent_family', 'parent_proteins', 'refine_eligible']].copy()
    z['pep'] = base_pep
    fam = z[z.refine_eligible].groupby(['parent_proteins', 'parent_family'], sort=True).pep.min().reset_index()
    fam = fam.sort_values(['parent_proteins', 'pep', 'parent_family'], kind='stable')
    fam['strength'] = 1 - fam.pep
    fam['strong'] = fam.pep.le(threshold).astype(int)
    grouped = fam.groupby('parent_proteins', sort=False)
    fam['rank'] = grouped.cumcount()
    fam['support_n_other'] = grouped.strong.transform('sum') - fam.strong
    fam['n_other_families'] = grouped.pep.transform('size') - 1
    top = fam.loc[fam['rank'].lt(4)].pivot(index='parent_proteins', columns='rank', values='strength')
    top = top.reindex(columns=range(4)).fillna(0)
    top.columns = ['top0', 'top1', 'top2', 'top3']
    fam = fam.join(top, on='parent_proteins', validate='many_to_one')
    fam['support_top1'] = np.where(fam['rank'].eq(0), fam.top1, fam.top0)
    fam['support_top2'] = np.where(fam['rank'].le(1), fam.top2, fam.top1)
    first3 = fam.top0 + fam.top1 + fam.top2
    fam['support_sum_top3'] = np.where(fam['rank'].lt(3), first3 + fam.top3 - fam.strength, first3)
    f = fam[['parent_proteins', 'parent_family', 'support_n_other', 'support_top1',
             'support_top2', 'support_sum_top3', 'n_other_families']]
    z = z.merge(f, on=['parent_proteins', 'parent_family'], how='left', validate='many_to_one')
    cols = ['support_n_other', 'support_top1', 'support_top2', 'support_sum_top3', 'n_other_families']
    z[cols] = z[cols].fillna(0)
    z['support_stratum'] = np.where(z.refine_eligible, np.minimum(z.support_n_other, 2), -1).astype(int)
    for col in ['support_n_other', 'n_other_families']: z[col] = z[col].astype(int)
    check = pd.concat([df[['parent_index']].reset_index(drop=True), z[cols + ['support_stratum']]], axis=1)
    assert check.groupby('parent_index')[cols + ['support_stratum']].nunique().max().max() <= 1
    assert (z.support_n_other <= z.n_other_families).all()
    return z[cols + ['support_stratum']]
