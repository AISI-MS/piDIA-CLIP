"""Read receiver scans only. Store the wide fallback and tapered fragment areas."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc
from numba import njit
from candidates import SEQ,normalized,require

@njit(cache=True)
def integrate(to,fo,yo,t,m,y,ppm,hit,ex,rt,limit,inner,outer):
    areas=np.zeros((len(rt),12,2),np.float64)
    masses=np.zeros((len(rt),12),np.float64)
    status=np.zeros(len(rt),np.int8)
    for i in range(len(rt)):
        ts=t[to[i]:to[i+1]]
        if len(ts)<2 or not np.isfinite(rt[i]) or not np.isfinite(ts).all() or np.min(np.diff(ts))<=0:
            status[i]=1
            continue
        dt=np.median(np.diff(ts))
        for j in range(fo[i],fo[i+1]):
            k=j-fo[i]
            if yo[j+1]-yo[j]!=len(ts) or k>=12:
                status[i]=2
                break
            if not np.isfinite(m[j]) or m[j]<=0:continue
            masses[i,k]=m[j]
            if ex[j]:continue
            for l in range(len(ts)):
                h=yo[j]+l
                if not hit[h] or not np.isfinite(y[h]) or y[h]<=0:continue
                weight=.5*(ts[min(l+1,len(ts)-1)]-ts[max(l-1,0)])
                z=y[h]*weight
                areas[i,k,0]+=z
                if abs(ppm[h])<=limit:
                    d=abs(ts[l]-rt[i]*60)/dt
                    areas[i,k,1]+=z*max(0.,min(1.,(outer-d)/(outer-inner)))
    return masses,areas.astype(np.float32),status

def categories(values):
    # Stable vocabulary within a batch, hashed by actual ion annotation.
    import hashlib
    codes=pc.dictionary_encode(values)
    table=np.array([int.from_bytes(hashlib.blake2s(str(s).encode(),digest_size=4).digest(),'little')
                    for s in codes.dictionary.to_pylist()],dtype=np.uint64)
    return table[np.asarray(codes.indices)]

def extract(job):
    path,cfg=job
    df=pd.read_parquet(path)
    n=len(df);mass=np.zeros((n,12));ann=np.zeros((n,12),np.uint64)
    area=np.zeros((n,12,2),np.float32);status=np.full(n,3,np.int8)
    cols=['frag_RT','frag_mz','frag_chrom','frag_ppm','frag_match_valid','frag_exclude_from_quant',
          'rt_observed_min','peptide','charge','label','extraction_ppm_tolerance','file_id',
          'frag_type','frag_charge','frag_series_number','frag_loss_type']
    for file,g in df.groupby('source_file',sort=False):
        reader=pq.ParquetFile(file)
        order=np.full(reader.metadata.num_rows,-1,np.int64)
        ids=g.source_record_id.to_numpy(np.int64)
        require(len(np.unique(ids))==len(ids) and ids.min()>=0 and ids.max()<len(order),f'Invalid XIC row IDs in {file}')
        order[ids]=g.index.to_numpy()
        offset=0
        for b in reader.iter_batches(columns=cols,batch_size=8192,use_threads=False):
            rows=order[offset:offset+len(b)];offset+=len(rows);take=np.flatnonzero(rows>=0)
            if not len(take):continue
            ix=rows[take];d=df.iloc[ix]
            t,m,y,ppm,hit,ex,rt,seq,z,lab,tol,fid,ft,fc,fn,fl=b.take(take).columns
            require(all(a.offsets.equals(m.offsets) for a in (y,ppm,hit,ex,ft,fc,fn,fl)) and
                    y.values.offsets.equals(ppm.values.offsets) and y.values.offsets.equals(hit.values.offsets),f'Invalid fragment offsets {file}')
            require(np.all(np.asarray(tol)>=cfg['max_abs_ppm']),f'Insufficient cached mass window {file}')
            require(all(a.null_count==0 for a in [ft.values,fl.values,fn.values,fc.values,hit.values.values]),f'Null ion metadata {file}')
            ok=((np.asarray(seq)==d[SEQ].to_numpy())&(np.asarray(z)==d['Precursor.Charge'].to_numpy())&
                (np.asarray(lab)==1)&np.isclose(np.asarray(rt),d.RT.to_numpy(),atol=1e-5,rtol=0))
            if {normalized(v) for v in fid.unique().to_pylist()}!={df.Run.iloc[0]}:ok[:]=False
            fo=np.asarray(m.offsets)
            require(np.diff(fo).max()<=12,'Expected up to 12 fragments per XIC v8 record')
            mz,a,st=integrate(*map(np.asarray,[t.offsets,m.offsets,y.values.offsets,t.values,m.values,y.values.values,ppm.values.values]),
                hit.values.values.to_numpy(zero_copy_only=False),np.asarray(ex.values),np.asarray(rt),
                cfg['max_abs_ppm'],cfg['full_weight_cycles'],cfg['zero_weight_cycles'])
            st[~ok]=4
            a[st!=0]=0;mz[st!=0]=0
            mass[ix]=mz;area[ix]=a;status[ix]=st
            token=(categories(ft.values)<<32)^categories(fl.values)
            token^=np.asarray(fc.values,dtype=np.uint64)<<24
            token^=np.asarray(fn.values,dtype=np.uint64)
            ri=np.repeat(np.arange(len(ix)),np.diff(fo))
            ann[ix[ri],np.arange(len(ri))-fo[ri]]=token
    np.savez(path.with_suffix('.npz'),mass=mass,ann=ann,area=area,status=status)
    return n

@njit(cache=True)
def align(canonical,annotation,mass,ann,y,idx,fit):
    # A rescue cannot introduce a new transition into a direct precursor model.
    out=np.zeros_like(y);conflict=np.zeros(len(idx),np.bool_)
    for i,k in enumerate(idx):
        if canonical[k,0]==0 and fit[i]:
            canonical[k]=mass[i];annotation[k]=ann[i]
        for j in range(mass.shape[1]):
            if mass[i,j]<=0:continue
            match=-1
            for f in range(canonical.shape[1]):
                if canonical[k,f]==mass[i,j] and annotation[k,f]==ann[i,j]:
                    match=f
                    break
            if match<0:
                conflict[i]=True
                continue
            # Exact duplicate m/z channels never contribute twice to the robust fit.
            if not np.any(canonical[k,:match]==canonical[k,match]) and not np.any(mass[i,:j]==mass[i,j]):
                out[i,match]=y[i,j]
    return out,conflict
