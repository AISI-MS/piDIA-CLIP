import numpy as np

def ordered_pep_q(pep,secondary):
    """Target-only expected-error q; same two-key score receives the same q."""
    pep=np.asarray(pep,float)
    secondary=np.asarray(secondary,float)
    order=np.lexsort((secondary,pep))
    p,q=pep[order],secondary[order]
    ends=np.r_[np.flatnonzero((np.diff(p)!=0)|(np.diff(q)!=0)),len(p)-1]
    fdr=np.cumsum(p)[ends]/(ends+1)
    values=np.minimum.accumulate(fdr[::-1])[::-1]
    result=np.empty(len(p))
    result[order]=np.repeat(values,np.diff(np.r_[-1,ends]))
    return result

def ordered_td_q(pep,secondary,target,weight=1.):
    pep=np.asarray(pep,float)
    secondary=np.asarray(secondary,float)
    target=np.asarray(target,bool)
    order=np.lexsort((secondary,pep))
    p,q=pep[order],secondary[order]
    ends=np.r_[np.flatnonzero((np.diff(p)!=0)|(np.diff(q)!=0)),len(p)-1]
    t=np.cumsum(target[order])[ends]
    d=np.cumsum(~target[order])[ends]*weight
    fdr=np.divide(d,t,out=np.full(len(t),np.inf),where=t>0)
    values=np.minimum(1.,np.minimum.accumulate(fdr[::-1])[::-1])
    result=np.empty(len(p))
    result[order]=np.repeat(values,np.diff(np.r_[-1,ends]))
    return result
