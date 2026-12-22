"""Nested PEP calibration and protein evidence correction."""
import numpy as np
import pandas as pd
from scipy.special import logit
from .Legacy import protein_folds,protein_support,td_q,pep_q
from .Calibrator import DensityRatioCalibrator,CVCalibrator,crossfit_base,crossfit_base_cv
from .Anchor import ordered_pep_q,ordered_td_q

def probability(lr):
    return np.minimum(1., np.exp(np.clip(lr, -30, 30)))

def pep_score(p):
    return -logit(np.clip(p, 1e-12, 1 - 1e-12))

def fit_nested(df, use_cv=True, *, fdr=0.01, nfold=5, grid=CVCalibrator.GRID,
               minimum=20, stratum_minimum=200, sibling_threshold=.01, strength=1.):
    """Outer heldout labels never enter its base fit or correction training."""
    target = df.label.eq(1).to_numpy()
    raw = logit(np.clip(df['piDIA-CLIP.Score'].to_numpy(float), 1e-12, 1 - 1e-12))
    folds, components, fold_info = protein_folds(df, nfold)
    if len(np.unique(folds)) != nfold:
        raise ValueError('Not enough independent protein components for requested folds')
    if use_cv:
        lr, base_models = crossfit_base_cv(raw, target, folds, nfold, grid, minimum)
    else:
        lr, base_models = crossfit_base(raw, target, folds, nfold, minimum)
    def fit_model(values, labels, training_groups):
        if use_cv:
            return CVCalibrator(grid, minimum).fit(values, labels, training_groups)
        return DensityRatioCalibrator(minimum=minimum).fit(values, labels)
    p0 = probability(lr)
    support = protein_support(df, p0, sibling_threshold)
    strata = support.support_stratum.to_numpy(int)
    delta = np.zeros(len(df))
    shape_delta = np.zeros(len(df))
    fallback = np.ones(len(df), bool)
    metadata = []
    training_checks = []
    for k in range(nfold):
        outer = folds != k
        held = folds == k
        # k values are placeholders: no protein component crosses folds.
        inner_pep = probability(base_models[k].predict_log_ratio(raw))
        inner_meta = []
        for j in range(nfold):
            if j == k:
                continue
            tr = (folds != k) & (folds != j)
            te = folds == j
            assert not np.any(tr & held) and not np.any(tr & te)
            model = fit_model(raw[tr], target[tr], folds[tr])
            inner_pep[te] = probability(model.predict_log_ratio(raw[te]))
            inner_meta.append(dict(outer_fold=k, inner_fold=j,
                                   training_folds=sorted(set(folds[tr].tolist())),
                                   model=model.metadata()))
        inner_support = protein_support(df, inner_pep, sibling_threshold)
        train_strata = inner_support.support_stratum.to_numpy(int)
        s_train = pep_score(inner_pep)
        s_test = pep_score(p0)
        global_model = fit_model(s_train[outer], target[outer], folds[outer])
        nt, nd = int(target[outer].sum()), int((~target[outer]).sum())
        # All support rows within held-out components equal their outer prediction.
        assert np.array_equal(inner_pep[held], p0[held])
        assert np.array_equal(train_strata[held], strata[held])
        training_checks.append(dict(fold=k, train_targets=nt, train_decoys=nd,
                                    heldout_rows=int(held.sum()), inner_models=inner_meta,
                                    base_model=base_models[k].metadata(),
                                    global_correction_model=global_model.metadata()))
        for h in sorted(set(strata) | set(train_strata)):
            tr = outer & (train_strata == h)
            te = held & (strata == h)
            nth, ndh = int(target[tr].sum()), int((~target[tr]).sum())
            reason = 'shared_or_unmapped' if h == -1 else ('small_training_stratum' if min(nth, ndh) < stratum_minimum else '')
            local = None
            if not reason:
                try:
                    local = fit_model(s_train[tr], target[tr], folds[tr])
                except ValueError as exc:
                    if 'Too few unique score values' not in str(exc):
                        raise
                    reason = 'insufficient_unique_scores'
            prior = 0.
            if local is not None:
                prior = float(np.log((ndh / nd) / (nth / nt)))
                shape_delta[te] = local.predict_log_ratio(s_test[te]) - global_model.predict_log_ratio(s_test[te])
                delta[te] = shape_delta[te] + prior
                fallback[te] = False
            metadata.append(dict(fold=k, stratum=int(h), train_targets=nth,
                                 train_decoys=ndh, heldout_rows=int(te.sum()),
                                 heldout_targets=int(target[te].sum()),
                                 fallback_reason=reason, log_prior_ratio=prior,
                                 conditional_model=None if local is None else local.metadata()))
        print('FOLD_DONE', k, 'heldout', int(held.sum()), 'CV',use_cv, flush=True)
    return finalize(df, support, folds, components, p0, strength, delta, shape_delta,
                    fallback, target, raw, fdr, fold_info, training_checks, metadata)


def finalize(df, support, folds, components, p0, strength, delta, shape_delta,
             fallback, target, raw, fdr, fold_info, training_checks, metadata):
    """One shared PEP, tie, q-value and acceptance policy for both backends."""
    result = df.copy()
    result[support.columns] = support
    result['calibration_fold'] = folds
    result['protein_component'] = components
    result['pep_model_base'] = p0
    result['context_log_correction'] = strength * delta
    result['context_shape_correction'] = shape_delta
    result['anchor_identity_fallback'] = fallback
    result['pep_anchor'] = np.minimum(1., p0 * np.exp(np.clip(strength * delta, -30, 30)))
    result['pep_anchor_half'] = np.minimum(1., p0 * np.exp(np.clip(.5 * delta, -30, 30)))
    result['pep_anchor_without_prior'] = np.minimum(1., p0 * np.exp(np.clip(shape_delta, -30, 30)))
    secondary = result['piDIA-CLIP.Q.Value'].to_numpy(float)
    for pcol, qcol in [('pep_model_base', 'q_model_base'), ('pep_anchor', 'q_anchor'),
                       ('pep_anchor_half', 'q_anchor_half'), ('pep_anchor_without_prior', 'q_anchor_without_prior')]:
        p = result[pcol].to_numpy()
        result[qcol] = np.nan
        result.loc[target, qcol] = ordered_pep_q(p[target], secondary[target])
    result['q_anchor_strict'] = np.nan
    result.loc[target, 'q_anchor_strict'] = pep_q(result.loc[target, 'pep_anchor'].to_numpy())
    result['q_raw_normalized_td'] = td_q(raw, target, target.sum() / (~target).sum())
    result['q_raw_unscaled_td'] = td_q(raw, target)
    fixed_weight = float(p0[target].sum() / (~target).sum())
    result['q_anchor_anchored_td'] = ordered_td_q(result.pep_anchor, secondary, target, fixed_weight)
    result['q_anchor_normalized_td'] = ordered_td_q(result.pep_anchor, secondary, target, target.sum() / (~target).sum())
    result['accepted_anchor'] = target & result.q_anchor.le(fdr)
    before = target & result['piDIA-CLIP.Q.Value'].le(fdr)
    result['change_vs_stored'] = np.select([result.accepted_anchor & ~before,
        before & ~result.accepted_anchor, before & result.accepted_anchor],
        ['gained', 'lost', 'retained'], default='not_accepted')
    return result, dict(folds=fold_info, outer_training=training_checks,
                        corrections=metadata, fixed_pep_td_weight=fixed_weight)

def audit(df, original, meta):
    for col in original.columns:
        pd.testing.assert_series_equal(df[col], original[col])
    assert not df.candidate_key.duplicated().any()
    assert df.groupby('parent_family').calibration_fold.nunique().max() == 1
    assert df.groupby('protein_component').calibration_fold.nunique().max() == 1
    assert df.groupby('parent_index').support_stratum.nunique().max() == 1
    assert df.groupby('parent_index').support_n_other.nunique().max() == 1
    fb = df.anchor_identity_fallback
    assert np.array_equal(df.loc[fb, 'pep_anchor'], df.loc[fb, 'pep_model_base'])
    p = np.minimum(1., df.pep_model_base * np.exp(np.clip(df.context_log_correction, -30, 30)))
    assert np.array_equal(p, df.pep_anchor)
    target = df.label.eq(1)
    for col in ['pep_model_base', 'pep_anchor', 'pep_anchor_half', 'pep_anchor_without_prior']:
        assert np.isfinite(df[col]).all() and df[col].between(0, 1).all()
    q = ordered_pep_q(df.loc[target, 'pep_anchor'], df.loc[target, 'piDIA-CLIP.Q.Value'])
    assert np.array_equal(q, df.loc[target, 'q_anchor'])
    assert df.loc[~target, 'q_anchor'].isna().all()
    ordered = df.loc[target].sort_values(['pep_anchor', 'piDIA-CLIP.Q.Value'])
    assert (ordered.q_anchor.diff().dropna() >= -1e-14).all()
    assert ordered.groupby(['pep_anchor', 'piDIA-CLIP.Q.Value']).q_anchor.nunique().max() == 1
    for block in meta['outer_training']:
        for inner in block['inner_models']:
            assert block['fold'] not in inner['training_folds']
            assert inner['inner_fold'] not in inner['training_folds']
        models=[block['base_model'],block['global_correction_model']]+[i['model'] for i in block['inner_models']]
        for model in models:
            assert model['pseudo_total_per_class']==0
            if 'C_selection' in model:
                assert block['fold'] not in model['allowed_training_folds']
                best=min(c['mean_balanced_logloss'] for c in model['C_selection'])
                expected=min(c['C'] for c in model['C_selection'] if c['mean_balanced_logloss']<=best+1e-10)
                assert model['selected_C']==expected
    return dict(passed=True, rows=len(df), targets=int(target.sum()), decoys=int((~target).sum()),
                accepted=int(df.accepted_anchor.sum()), fallback_targets=int((target & fb).sum()))
