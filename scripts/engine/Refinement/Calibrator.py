"""Normalized density-ratio calibration using observed counts and penalized likelihood.

Default repair changes only the old per-bin +0.5 pseudocount to zero. Parameters
other than this default exist for controlled diagnostic ablations, not tuning.
"""
import numpy as np
from sklearn.preprocessing import SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression


class DensityRatioCalibrator:
    def __init__(self, pseudo=0., total_pseudo=None, nbins=None, C=1., isotonic=True, direct=False, minimum=20):
        self.minimum = minimum
        self.pseudo = pseudo
        self.total_pseudo = total_pseudo
        self.nbins = nbins
        self.C = C
        self.isotonic = isotonic
        self.direct = direct

    def fit(self, x, target):
        x, target = np.asarray(x, float), np.asarray(target, bool)
        assert np.isfinite(x).all()
        self.nt, self.nd = int(target.sum()), int((~target).sum())
        if min(self.nt, self.nd) < self.minimum:
            raise ValueError(f'Calibration requires at least {self.minimum} training examples per class')
        nbins = self.nbins if self.nbins is not None else max(20, min(200, len(x)//150))
        edges = np.unique(np.quantile(x, np.linspace(0, 1, nbins+1)))
        if len(edges) < 5:
            raise ValueError('Too few unique score values for a reliable calibration')
        bins = np.clip(np.searchsorted(edges[1:-1], x, side='right'), 0, len(edges)-2)
        counts = np.bincount(bins, minlength=len(edges)-1)
        centers = np.divide(np.bincount(bins, weights=x, minlength=len(edges)-1), counts,
                            out=(edges[:-1]+edges[1:])/2, where=counts>0)
        ct = np.bincount(bins, weights=target, minlength=len(edges)-1)
        cd = np.bincount(bins, weights=~target, minlength=len(edges)-1)
        take = counts > 0
        centers, ct, cd, counts = centers[take], ct[take], cd[take], counts[take]
        self.bin_target, self.bin_decoy = ct.copy(), cd.copy()
        # A separate fixed-total-prior ablation distributes its mass by pooled bin occupancy.
        addition = np.full(len(ct), self.pseudo) if self.total_pseudo is None else self.total_pseudo*counts/counts.sum()
        self.addition = addition
        ct, cd = ct+addition, cd+addition
        self.spline = SplineTransformer(n_knots=min(10,len(centers)), degree=3,
            knots='quantile', include_bias=False, extrapolation='linear')
        basis = self.spline.fit_transform(centers[:,None])
        neff = min(self.nt,self.nd)
        weights = np.r_[ct/ct.sum()*neff, cd/cd.sum()*neff]
        design = np.vstack([basis,basis])
        labels = np.r_[np.zeros(len(ct)),np.ones(len(cd))]
        self.model = LogisticRegression(C=self.C,max_iter=3000,solver='lbfgs',tol=1e-8)
        self.model.fit(design,labels,sample_weight=weights)
        self.raw_log_ratio = self.model.decision_function(basis)
        self.log_ratio = IsotonicRegression(increasing=False,out_of_bounds='clip').fit_transform(
            centers,self.raw_log_ratio,sample_weight=counts) if self.isotonic else self.raw_log_ratio.copy()
        self.centers, self.counts = centers, counts
        self.training_min, self.training_max = float(x.min()), float(x.max())
        assert np.isfinite(self.log_ratio).all()
        if self.isotonic:
            assert np.all(np.diff(self.log_ratio) <= 1e-12)
        assert self.model.n_iter_[0] < self.model.max_iter, 'Logistic fitting did not converge'
        return self

    def predict_log_ratio(self,x):
        x=np.asarray(x,float)
        if self.direct:
            return self.model.decision_function(self.spline.transform(x[:,None]))
        return np.interp(x,self.centers,self.log_ratio)

    def metadata(self):
        return dict(nt=self.nt,nd=self.nd,score_centers=self.centers.tolist(),
            monotone_log_density_ratio=self.log_ratio.tolist(),raw_log_density_ratio=self.raw_log_ratio.tolist(),
            target_per_bin=self.bin_target.tolist(),decoy_per_bin=self.bin_decoy.tolist(),
            pseudo_per_bin=self.addition.tolist(),pseudo_total_per_class=float(self.addition.sum()),
            iterations=int(self.model.n_iter_[0]), C=self.C, prediction='direct_spline' if self.direct else 'clamped_interp',
            training_score_min=self.training_min,training_score_max=self.training_max,
            repair='observed_counts_no_bin_pseudocount' if not self.addition.any() else 'diagnostic_prior_variant')


def crossfit_base(x,target,folds,nfold=5,minimum=20):
    lr=np.full(len(x),np.nan)
    models={}
    for fold in range(nfold):
        tr,te=folds!=fold,folds==fold
        model=DensityRatioCalibrator(minimum=minimum).fit(x[tr],target[tr])
        lr[te]=model.predict_log_ratio(x[te])
        models[fold]=model
    assert np.isfinite(lr).all()
    return lr,models


class CVCalibrator:
    """Training-only component-fold selection of regularization; no null-prior tuning."""
    GRID=(.1,1.,10.,100.,1000.)

    def __init__(self, grid=GRID, minimum=20):
        self.grid, self.minimum = grid, minimum

    def fit(self,x,target,groups):
        x=np.asarray(x,float)
        target=np.asarray(target,bool)
        groups=np.asarray(groups,int)
        assert len(x)==len(groups)
        unique=sorted(set(groups.tolist()))
        if len(unique)<2:
            raise ValueError('Too few independent training folds for calibration')
        cv=[]
        for C in self.grid:
            losses=[]
            for fold in unique:
                tr,te=groups!=fold,groups==fold
                # Do not silently tune on nonrepresentative folds.
                if not (target[te].any() and (~target[te]).any()):
                    raise ValueError('Calibration validation fold needs both target and decoy')
                model=DensityRatioCalibrator(C=C, minimum=self.minimum).fit(x[tr],target[tr])
                lr=model.predict_log_ratio(x[te])
                loss=.5*(np.logaddexp(0,lr[target[te]]).mean()+np.logaddexp(0,-lr[~target[te]]).mean())
                losses.append(dict(validation_fold=int(fold),training_folds=sorted(set(groups[tr].tolist())),
                    train_targets=int(target[tr].sum()),train_decoys=int((~target[tr]).sum()),
                    validation_targets=int(target[te].sum()),validation_decoys=int((~target[te]).sum()),
                    balanced_logloss=float(loss)))
            cv.append(dict(C=C,mean_balanced_logloss=float(np.mean([r['balanced_logloss'] for r in losses])),folds=losses))
        best=min(r['mean_balanced_logloss'] for r in cv)
        self.selected_C=min(r['C'] for r in cv if r['mean_balanced_logloss']<=best+1e-10)
        self.fitted=DensityRatioCalibrator(C=self.selected_C, minimum=self.minimum).fit(x,target)
        self.selection=cv
        self.groups=unique
        return self

    def predict_log_ratio(self,x):
        return self.fitted.predict_log_ratio(x)

    def metadata(self):
        return dict(**self.fitted.metadata(),C_selection=self.selection,allowed_training_folds=self.groups,
                    selected_C=self.selected_C)


def crossfit_base_cv(x,target,folds,nfold=5,grid=CVCalibrator.GRID,minimum=20):
    lr=np.full(len(x),np.nan)
    models={}
    for fold in range(nfold):
        tr,te=folds!=fold,folds==fold
        model=CVCalibrator(grid,minimum).fit(x[tr],target[tr],folds[tr])
        lr[te]=model.predict_log_ratio(x[te])
        models[fold]=model
    assert np.isfinite(lr).all()
    return lr,models
