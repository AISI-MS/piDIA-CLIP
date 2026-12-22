"""Learn responses and calibration on direct evidence only."""
import warnings
import numpy as np

def estimate(y,weak,cfg):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered')
        total=y.sum(2,keepdims=True)
        share=y/np.maximum(total,1e-12)
        seen=(y>0).sum(1)
        coverage=seen/np.maximum(1,(total>0).sum(1))
        ly=np.log2(np.where(y>0,y,np.nan))
        offset=np.nanmedian(ly,axis=2,keepdims=True)
        for _ in range(cfg['response_iterations']):
            response=np.nanmedian(ly-offset,axis=1,keepdims=True)
            offset=np.nanmedian(ly-response,axis=2,keepdims=True)
        err=ly-offset-response
        mad=np.nanmedian(abs(err),axis=1)
        rank=coverage**2*np.sqrt(np.nan_to_num(np.nanmedian(np.where(total>0,share,np.nan),axis=1)))/(cfg['mad_offset_log2']+np.nan_to_num(mad,nan=10))**2
        rank[seen<cfg['min_runs_per_fragment']]=0
        residual=ly-response
        # Apply frozen direct parameters to weak rows only after the fit.
        if weak is not None:
            rows=(weak>0).any(2)
            rr,cc=np.where(rows)
            residual[rows]=np.log2(np.where(weak[rows]>0,weak[rows],np.nan))-response[rr,0]
            offset[rr,cc,0]=np.nanmedian(np.where(rank[rr]>0,residual[rows],np.nan),axis=1)
        weight=rank[:,None,:]*np.isfinite(residual)
        z=offset.copy()
        for _ in range(cfg['robust_iterations']):
            diff=np.nan_to_num(residual-z)
            w=weight/(1+(diff/cfg['robust_scale_log2'])**2)
            z=z+(w*diff).sum(2,keepdims=True)/np.maximum(w.sum(2,keepdims=True),1e-12)
        support=(weight>0).sum(2)
        val=2**z[:,:,0]
        val[(support<cfg['min_fragments'])|~np.isfinite(val)]=np.nan
        return val,support,response[:,0],rank,seen

def calibrate(raw,direct,folds,rt,cfg):
    # No use of weak values for anchor selection, intensity bins, RT or fold fitting.
    logs=np.log2(np.where(raw>0,raw,np.nan))
    train_logs=np.where(direct,logs,np.nan)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered')
        ref=np.nanmedian(train_logs,axis=1)
    delta=train_logs-ref[:,None]
    anchors=np.isfinite(train_logs).all(1)&np.isfinite(rt)
    out=logs.copy();audit={'status':'calibrated','anchors':int(anchors.sum()),'folds':[]}
    for fold in range(cfg['folds']):
        select=folds==fold
        train=anchors&~select
        info={'fold':fold,'training':int(train.sum())}
        audit['folds'].append(info)
        if train.sum()<cfg['min_training_anchors']:
            audit['status']='insufficient_anchors'
            return raw.copy(),audit
        residual=delta[train]-np.median(delta[train],axis=0)
        disp=np.median(abs(residual-np.median(residual,axis=1)[:,None]),axis=1)
        cutoff=np.median(disp)
        stable=np.zeros(len(ref),bool);stable[train]=disp<=cutoff
        info.update(stable=int(stable.sum()),cutoff=float(cutoff))
        if stable.sum()<cfg['min_stable_anchors']:
            audit['status']='insufficient_anchors'
            return raw.copy(),audit
        g=np.median(delta[stable],axis=0)
        g-=g.mean()
        out[select]-=g
        edges=np.unique(np.quantile(ref[stable],np.linspace(0,1,cfg['intensity_bins']+1)))[1:-1]
        times=np.unique(np.quantile(rt[stable],np.linspace(0,1,cfg['rt_bins']+1)))[1:-1]
        levels=np.searchsorted(edges,ref);bins=np.searchsorted(times,rt)
        info.update(offsets=g.tolist(),intensity_edges=edges.tolist(),rt_edges=times.tolist(),profiles=[])
        for level in range(len(edges)+1):
            centers=[];profiles=[];sizes=[]
            for b in range(len(times)+1):
                here=stable&(levels==level)&(bins==b)
                n=int(here.sum())
                if n<cfg['min_bin_anchors']:continue
                u=np.median(delta[here],axis=0)-g;u-=u.mean()
                cap=cfg['max_local_abs_log2']
                centers.append(float(np.median(rt[here])))
                profiles.append(np.clip(u,-cap,cap)*n/(n+cfg['shrinkage']))
                sizes.append(n)
            if centers:
                curve=np.asarray(profiles)
                info['profiles'].append(dict(level=level,centers=centers,n=sizes,offsets=curve.tolist()))
                where=select&(levels==level)&np.isfinite(rt)&np.isfinite(ref)
                for j in range(len(g)):
                    out[where,j]-=np.interp(rt[where],centers,curve[:,j])
    return np.exp2(out),audit
