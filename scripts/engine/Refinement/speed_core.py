"""Nested CV with per-frame training-set reuse. Never share fitted data across runs."""
from concurrent.futures import Future
from functools import lru_cache
from itertools import combinations
import os
import numpy as np
from scipy.special import logit
from sklearn.preprocessing import SplineTransformer
from sklearn.isotonic import IsotonicRegression
from .Core import probability, pep_score, protein_folds, finalize
from .Calibrator import CVCalibrator
from .fast_protein import ProteinSupport
from .fast_fit import fast_fit, _stock

class Inline:
    """Preserve the deferred error handling of stratified CV without subprocesses."""
    def submit(self, fn, *args):
        job = Future()
        try:
            job.set_result(fn(*args))
        except Exception as exc:
            job.set_exception(exc)
        return job


@lru_cache(maxsize=1)
def executor(pid, workers, threads):
    # loky starts fresh interpreters even in a CUDA-initialized parent. No model
    # or candidate data is stored on the pool. Idle workers exit after a minute.
    if workers == 1:
        return Inline()
    from joblib.externals.loky import ProcessPoolExecutor
    env = {name: str(threads) for name in (
        'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
        'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')}
    return ProcessPoolExecutor(max_workers=workers, timeout=60, env=env)


def prepare(x,target,minimum):
    """The binning, spline and sample weights do not depend on logistic C."""
    assert np.isfinite(x).all()
    nt,nd=int(target.sum()),int((~target).sum())
    if min(nt,nd)<minimum:
        raise ValueError(f'Calibration requires at least {minimum} training examples per class')
    nbins=max(20,min(200,len(x)//150))
    edges=np.unique(np.quantile(x,np.linspace(0,1,nbins+1)))
    if len(edges)<5:
        raise ValueError('Too few unique score values for a reliable calibration')
    bins=np.clip(np.searchsorted(edges[1:-1],x,side='right'),0,len(edges)-2)
    counts=np.bincount(bins,minlength=len(edges)-1)
    centers=np.divide(np.bincount(bins,weights=x,minlength=len(edges)-1),counts,
                      out=(edges[:-1]+edges[1:])/2,where=counts>0)
    ct=np.bincount(bins,weights=target,minlength=len(edges)-1)
    cd=np.bincount(bins,weights=~target,minlength=len(edges)-1)
    take=counts>0
    centers,ct,cd,counts=centers[take],ct[take],cd[take],counts[take]
    spline=SplineTransformer(n_knots=min(10,len(centers)),degree=3,
                 knots='quantile',include_bias=False,extrapolation='linear')
    basis=spline.fit_transform(centers[:,None])
    neff=min(nt,nd)
    weights=np.r_[ct/ct.sum()*neff,cd/cd.sum()*neff]
    design=np.vstack([basis,basis])
    labels=np.r_[np.zeros(len(ct)),np.ones(len(cd))]
    model_info=dict(nt=nt,nd=nd,score_centers=centers.tolist(),
         target_per_bin=ct.tolist(),decoy_per_bin=cd.tolist(),pseudo_per_bin=[0.]*len(ct),
         pseudo_total_per_class=0.,prediction='clamped_interp',training_score_min=float(x.min()),
         training_score_max=float(x.max()),repair='observed_counts_no_bin_pseudocount')
    return design,labels,weights,basis,centers,counts,model_info

def solve(args,C,stock):
    design,labels,weights,basis,centers,counts,common=args
    coef,off,niter=(_stock if stock else fast_fit)(design,labels,weights,C)
    raw=basis@coef + off
    values=IsotonicRegression(increasing=False,out_of_bounds='clip').fit_transform(
                  centers,raw,sample_weight=counts)
    assert np.isfinite(values).all() and np.all(np.diff(values)<=1e-12) and niter<3000
    return values,dict(common,monotone_log_density_ratio=values.tolist(),raw_log_density_ratio=raw.tolist(),
                       iterations=niter,C=C)

def grid_task(x,y,folds,train,tests,cfg,retain=False):
    """Only data in train contribute to the fitted model; validation is per excluded fold."""
    grid,minimum,stock=cfg
    use=np.isin(folds,train)
    args=prepare(x[use],y[use],minimum)
    centers=args[4]
    nt,nd=args[-1]['nt'],args[-1]['nd']
    val={}
    for i in tests:
        assert i not in train
        v=folds==i
        if not (y[v].any() and (~y[v]).any()):
            raise ValueError('Calibration validation fold needs both target and decoy')
        val[i]=(x[v],y[v])
    report={i:[] for i in tests}
    keep=[]
    for C in grid:
        values,meta=solve(args,C,stock)
        if retain: keep.append(meta)
        for i,(xt,yt) in val.items():
            lr=np.interp(xt,centers,values)
            loss=.5*(np.logaddexp(0,lr[yt]).mean()+np.logaddexp(0,-lr[~yt]).mean())
            report[i].append(dict(validation_fold=i,training_folds=list(train),
                 train_targets=nt,train_decoys=nd,validation_targets=int(yt.sum()),
                 validation_decoys=int((~yt).sum()),balanced_logloss=float(loss)))
    return report,keep

def choose(groups,records,grid):
    selection=[]
    for j,C in enumerate(grid):
        losses=[records[i][j] for i in groups]
        selection.append(dict(C=C,mean_balanced_logloss=float(np.mean(
            [r['balanced_logloss'] for r in losses])),folds=losses))
    best=min(r['mean_balanced_logloss'] for r in selection)
    chosen=min(r['C'] for r in selection if r['mean_balanced_logloss']<=best+1.e-10)
    return dict(selected_C=chosen,C_selection=selection,allowed_training_folds=list(groups))

def full_task(x,y,choice,cfg):
    _,minimum,stock=cfg
    C=choice['selected_C']
    return dict(solve(prepare(x,y,minimum),C,stock)[1],**choice)

def predict(meta,x):
    return np.interp(x,meta['score_centers'],meta['monotone_log_density_ratio'])

def omit(group,*indices):
    return tuple(k for k in group if k not in indices)

def raw_models(pool,raw,target,folds,df,all_folds,cfg):
    grid=cfg[0]
    size=len(all_folds)-2
    # A training set is identified by its included fold IDs, never just its size.
    # This memoization is valid only for the fixed, uncorrected raw scores.
    jobs={}
    for n in (size,size-1):
        for g in combinations(all_folds,n):
            jobs[g]=pool.submit(grid_task,raw,target,folds,g,omit(all_folds,*g),cfg,n==size)
    support=ProteinSupport(df)
    base={}
    for k in all_folds:
        g=omit(all_folds,k)
        choice=choose(g,{v:jobs[omit(g,v)].result()[0][v] for v in g},grid)
        tr=folds!=k
        base[k]=pool.submit(full_task,raw[tr],target[tr],choice,cfg)
    inner={}
    for g in combinations(all_folds,size):
        choice=choose(g,{v:jobs[omit(g,v)].result()[0][v] for v in g},grid)
        meta=jobs[g].result()[1][grid.index(choice['selected_C'])]
        inner[g]=dict(meta,**choice)
    return {k:v.result() for k,v in base.items()},inner,support

def submit_cv(pool,x,y,groups,cfg):
    g=tuple(int(v) for v in np.unique(groups))
    if len(g)<2:
        raise ValueError('Too few independent training folds for calibration')
    tasks={v:pool.submit(grid_task,x,y,groups,omit(g,v),(v,),cfg) for v in g}
    return g,tasks,x,y

def finish_cv(pool,task,cfg):
    grid=cfg[0]
    g,jobs,x,y=task
    choice=choose(g,{v:jobs[v].result()[0][v] for v in g},grid)
    return pool.submit(full_task,x,y,choice,cfg)


def fit_nested(df, *, fdr=.01, nfold=5, grid=CVCalibrator.GRID, minimum=20,
               stratum_minimum=200, sibling_threshold=.01, strength=1.,
               workers=8, threads=1):
    if nfold < 4 or workers < 1 or threads < 1:
        raise ValueError('Nested CV requires >=4 folds and positive worker/thread counts')
    all_folds=tuple(range(nfold))
    cfg=(tuple(grid),minimum,os.environ.get('PIDIA_FDR_USE_STOCK_SOLVER')=='1')
    pool=executor(os.getpid(),workers,threads)
    target=df.label.eq(1).to_numpy()
    raw=logit(np.clip(df['piDIA-CLIP.Score'].to_numpy(float),1e-12,1-1e-12))
    folds,components,fold_info=protein_folds(df,nfold)
    if len(np.unique(folds)) != nfold:
        raise ValueError('Not enough independent protein components for requested folds')
    base,inner,grouping=raw_models(pool,raw,target,folds,df,all_folds,cfg)
    p0=np.empty(len(raw))
    for k in all_folds:
        rows=folds==k
        p0[rows]=probability(predict(base[k],raw[rows]))
    support=grouping(df,p0,sibling_threshold)
    strata=support.support_stratum.to_numpy(int)
    s_test=pep_score(p0)
    pending={}
    layers={}
    for k in all_folds:
        outer=folds!=k
        held=folds==k
        inner_pep=p0.copy()
        inner_meta=[]
        for j in omit(all_folds,k):
            g=omit(all_folds,k,j)
            inside=folds==j
            inner_pep[inside]=probability(predict(inner[g],raw[inside]))
            inner_meta.append(dict(outer_fold=k,inner_fold=j,training_folds=list(g),model=inner[g]))
        train_strata=grouping(df,inner_pep,sibling_threshold).support_stratum.to_numpy(int)
        assert np.array_equal(train_strata[held],strata[held])
        s_train=pep_score(inner_pep)
        # Correction features depend on the outer fold. No cross-fold reuse here.
        pending[k,None]=submit_cv(pool,s_train[outer],target[outer],folds[outer],cfg)
        local={}
        for h in sorted(set(np.unique(strata))|set(np.unique(train_strata)),reverse=True):
            h=int(h)
            tr=outer & (train_strata==h)
            nth,ndh=int(target[tr].sum()),int((~target[tr]).sum())
            reason='shared_or_unmapped' if h==-1 else ('small_training_stratum' if min(nth,ndh)<stratum_minimum else '')
            local[h]=[nth,ndh,reason]
            if not reason:
                pending[k,h]=submit_cv(pool,s_train[tr],target[tr],folds[tr],cfg)
        layers[k]=(inner_meta,local)
    models={}
    for key,job in pending.items():
        try:
            models[key]=finish_cv(pool,job,cfg)
        except ValueError as error:
            if key[1] is None or 'Too few unique score values' not in str(error): raise
            layers[key[0]][1][key[1]][2]='insufficient_unique_scores'
    delta=np.zeros(len(df))
    shape_delta=np.zeros(len(df))
    fallback=np.ones(len(df),bool)
    metadata=[]
    training_checks=[]
    for k in all_folds:
        outer=folds!=k
        held=folds==k
        nt,nd=int(target[outer].sum()),int((~target[outer]).sum())
        global_model=models[k,None].result()
        inner_meta,info=layers[k]
        training_checks.append(dict(fold=k,train_targets=nt,train_decoys=nd,heldout_rows=int(held.sum()),
            inner_models=inner_meta,base_model=base[k],global_correction_model=global_model))
        for h in sorted(info):
            nth,ndh,reason=info[h]
            te=held & (strata==h)
            local=None
            if not reason:
                try: local=models[k,h].result()
                except ValueError as error:
                    if 'Too few unique score values' not in str(error): raise
                    reason='insufficient_unique_scores'
            prior=0.
            if local is not None:
                prior=float(np.log((ndh/nd)/(nth/nt)))
                shape_delta[te]=predict(local,s_test[te])-predict(global_model,s_test[te])
                delta[te]=shape_delta[te]+prior
                fallback[te]=False
            metadata.append(dict(fold=k,stratum=h,train_targets=nth,train_decoys=ndh,
                heldout_rows=int(te.sum()),heldout_targets=int(target[te].sum()),fallback_reason=reason,
                log_prior_ratio=prior,conditional_model=local))
    return finalize(df, support, folds, components, p0, strength, delta, shape_delta,
                    fallback, target, raw, fdr, fold_info, training_checks, metadata)
