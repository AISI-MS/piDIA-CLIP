"""DIA-CLIP MBR v4: receiver evidence, direct-only fitting, measured output."""
import argparse, json, tempfile, warnings, hashlib, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from candidates import settings,require,load,select,KEY,Q,D,SEQ
from xic import extract,align
from quant import estimate,calibrate

ENGINE = Path(__file__).resolve().parents[1] / 'engine'
sys.path.insert(0, str(ENGINE))
from Quantification import FIELDS, measure


def receiver_selection(job):
    # Leave XIC extraction and the complete alignment dictionary untouched.
    path, xic, q = job
    extract((path, xic))
    frame = pd.read_parquet(path, columns=['source_file', 'source_record_id', D])
    selected = np.zeros(len(frame), np.uint16)
    for file, group in frame.groupby('source_file', sort=False):
        reader = pq.ParquetFile(file)
        lookup = np.full(reader.metadata.num_rows, -1, np.int64)
        lookup[group.source_record_id.to_numpy()] = group.index.to_numpy()
        offset = 0
        for batch in reader.iter_batches(columns=FIELDS, batch_size=8192, use_threads=False):
            rows = lookup[offset:offset+len(batch)]
            offset += len(batch)
            take = np.flatnonzero(rows >= 0)
            if not len(take):
                continue
            idx = rows[take]
            full, slots = measure(batch.take(take), q['top_k'], q['minimum_positive_areas'])
            require(np.all(slots < 12), 'MBR v4 requires 12-slot XIC records')
            bits = np.where(slots >= 0, 1 << slots.clip(min=0), 0)
            selected[idx] = bits.sum(axis=1)
            reported = frame[D].iloc[idx].to_numpy(dtype=float, na_value=np.nan)
            require(np.allclose(full, reported, rtol=1e-10, atol=0, equal_nan=True),
                    f"Library Top{q['top_k']} quantity mismatch: {file}")
    return selected


def dump(file,obj):
    file.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')

def compute(out,cfg,runs,keys,direct,w,work):
    top_k=cfg['quantification']['top_k']
    mask_name=f'library_top{top_k}_mask'
    fallback_name=f'own_top{top_k}'
    shape=(len(keys),len(runs))
    ids=np.zeros(shape,bool);ids[direct.k,direct.j]=True
    weak=np.zeros(shape,bool);acc=w[w.rescue_accepted]
    weak[acc.k,acc.j]=True
    require(not (ids&weak).any(),'Direct/rescue overlap')
    frames=[];jobs=[]
    for j,run in enumerate(runs):
        frame=pd.concat([direct.loc[direct.j.eq(j)],acc.loc[acc.j.eq(j),direct.columns]],ignore_index=True)
        path=work/f'run{j:04}.parquet'
        frame.to_parquet(path,index=False);jobs.append((path,cfg['xic'],cfg['quantification']))
        frames.append(frame[['k','j','RT',D]])
    with ProcessPoolExecutor(max_workers=min(cfg['workers'],len(runs)),mp_context=mp.get_context('spawn')) as pool:
        for j,selection in enumerate(pool.map(receiver_selection,jobs)):
            frames[j][mask_name]=selection
            print('XIC',j+1,len(runs),runs[j],len(selection),flush=True)
    mz=np.zeros((len(keys),12));ann=np.zeros((len(keys),12),np.uint64)
    for j,(path,_,_) in enumerate(jobs):
        k=frames[j].k.to_numpy()
        with np.load(path.with_suffix('.npz')) as z:
            use=ids[k,j]&(mz[k,0]==0)&(z['status']==0)
            mz[k[use]]=z['mass'][use];ann[k[use]]=z['ann'][use]
    wide=np.full(shape,np.nan);t=np.full(shape,np.nan)
    status=np.zeros(shape,np.int8);mismatch=np.zeros(shape,bool)
    # Disk-backed tensor limits peak memory for larger batches.
    ions=np.lib.format.open_memmap(work/'core.npy',mode='w+',dtype='float32',shape=(*shape,12))
    for j,(path,_,_) in enumerate(jobs):
        f=frames[j];k=f.k.to_numpy()
        with np.load(path.with_suffix('.npz')) as z:
            a=z['area'];st=z['status']
            keep=(f[mask_name].to_numpy()[:,None] & (1<<np.arange(12)))!=0
            a[~keep]=0
            local,bad=align(mz,ann,z['mass'],z['ann'],a[:,:,1],k,ids[k,j])
            status[k,j]=st;mismatch[k,j]=bad
            d=f[D].to_numpy(dtype=float,na_value=np.nan)
            ok=(d>0)&np.isfinite(d)&(st==0)
            require(np.all((local>0).sum(1)<=top_k),'Non-library ion entered response model')
            wide[k[ok],j]=d[ok]
            ions[k[ok],j]=local[ok]
            t[k,j]=np.where(ids[k,j],f.RT.to_numpy(),np.nan)
    raw=np.full(shape,np.nan);support=np.zeros(shape,np.uint8)
    q=cfg['quantification']
    chunk=max(100, min(12000,200000//len(runs)))
    print('Fitting fragment responses',flush=True)
    writer=None
    try:
        for i in range(0,len(keys),chunk):
            sl=slice(i,i+chunk)
            y=np.where(ids[sl,:,None],ions[sl],0.)
            resc=np.where(weak[sl,:,None],ions[sl],0.) if weak[sl].any() else None
            val,n,resp,weight,seen=estimate(y,resc,q)
            raw[sl]=val;support[sl]=n
            rr,ff=np.where(mz[sl]>0)
            table=pa.table({'precursor_index':i+rr,'slot':ff.astype('int8'),'mz':mz[sl][rr,ff],
                            'annotation_code':ann[sl][rr,ff],'direct_runs':seen[rr,ff],
                            'response_log2':resp[rr,ff],'base_weight':weight[rr,ff]})
            if writer is None:writer=pq.ParquetWriter(out/'fragment_response.parquet',table.schema,compression='zstd')
            writer.write_table(table)
    finally:
        if writer is not None:writer.close()
    del ions
    fallback=(ids&np.isfinite(wide)&~np.isfinite(raw)).any(1)
    seq=direct.drop_duplicates(KEY).set_index(KEY)[SEQ].reindex(keys)
    require((direct[SEQ].to_numpy()==seq.to_numpy()[direct.k]).all(),'Inconsistent direct sequence')
    require((acc[SEQ].to_numpy()==seq.to_numpy()[acc.k]).all(),'Inconsistent rescue sequence')
    folds=pd.util.hash_pandas_object(seq.str.replace('I','L',regex=False),index=False).to_numpy()%cfg['calibration']['folds']
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered')
        rt=np.nanmedian(t,axis=1)*60
    print('Fitting calibration on direct values',flush=True)
    robust_cal,ca=calibrate(raw,ids,folds,rt,cfg['calibration'])
    wide_cal,cb=calibrate(wide,ids,folds,rt,cfg['calibration'])
    dump(out/'calibration.json',{'robust':ca,fallback_name:cb})
    eligible=(support>=q['min_fragments'])&np.isfinite(raw)
    measured=np.where(fallback[:,None],wide_cal,robust_cal)
    before=np.where(fallback[:,None],wide,raw)
    mask=(weak&~eligible)|~np.isfinite(wide)
    measured[mask]=np.nan;before[mask]=np.nan
    valid=np.isfinite(measured)&(measured>0)
    require(np.array_equal(valid,np.isfinite(before)&(before>0)),'Invalid calibrated intensities')
    require(np.array_equal(valid&ids,ids&np.isfinite(wide)),'Direct mask changed')
    require(not (valid&~(ids|weak)).any(),'Unexpected imputation')
    origin=np.where(valid,np.where(ids,1,2),0).astype(np.uint8)
    def save(name,values):
        pd.DataFrame(values,index=keys,columns=runs).to_parquet(out/(name+'.parquet'))
    save('direct.linear',np.where(ids,measured,np.nan))
    save('measured.linear',measured);save('measured.origin',origin)
    save('measured.uncalibrated.linear',before)
    pd.DataFrame({'precursor_index':np.arange(len(keys)),KEY:keys,SEQ:seq.to_numpy(),'fold':folds,
                  'rt_seconds':rt,'fallback_D_local':fallback}).to_parquet(out/'precursors.parquet',index=False)
    labels=['ok','invalid_time_axis','invalid_trace','missing_source_row','identity_conflict']
    reasons=np.asarray(labels,dtype=object)[status]
    reasons[(status==0)&~np.isfinite(wide)]='no_positive_signal'
    reasons[weak&np.isfinite(wide)&~eligible]='insufficient_fragments'
    reasons[valid&fallback[:,None]]=fallback_name
    reasons[valid&~fallback[:,None]]='robust'
    w['quant_status']='not_accepted'
    w.loc[w.rescue_accepted,'quant_status']=reasons[acc.k,acc.j]
    w['quantified']=w.quant_status.isin([fallback_name,'robust'])
    w.to_parquet(out/'rescue_audit.parquet',index=False)
    direct['quant_status']=reasons[direct.k,direct.j]
    direct.to_parquet(out/'direct_identifications.parquet',index=False)
    counts=[];writer=None
    try:
        for j,run in enumerate(runs):
            f=pd.read_parquet(jobs[j][0]);k=f.k.to_numpy()
            f['origin']=origin[k,j];f['is_direct']=ids[k,j];f['quant_status']=reasons[k,j]
            f[mask_name]=frames[j][mask_name].to_numpy()
            f['supported_fragments']=support[k,j];f['unmatched_channel']=mismatch[k,j]
            f['quantity_before_calibration']=before[k,j];f['quantity']=measured[k,j]
            f['calibration_status']=np.where(fallback[k],cb['status'],ca['status'])
            if len(f):
                table=pa.Table.from_pandas(f,preserve_index=False)
                if writer is None:writer=pq.ParquetWriter(out/'quant_audit.parquet',table.schema,compression='zstd')
                writer.write_table(table)
            counts.append(dict(run=run,direct=int(ids[:,j].sum()),direct_measured=int((origin[:,j]==1).sum()),
                rescue_accepted=int(weak[:,j].sum()),rescue_measured=int((origin[:,j]==2).sum()),
                direct_fallback=int(((origin[:,j]==1)&fallback).sum()),rescue_fallback=int(((origin[:,j]==2)&fallback).sum()),
                unmatched_channels=int(mismatch[:,j].sum()),invalid_xic=int((status[:,j]!=0).sum())))
    finally:
        if writer is not None:writer.close()
    df=pd.DataFrame(counts);df.to_csv(out/'run_counts.csv',index=False)
    return {col:int(df[col].sum()) for col in df.columns[1:]}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path)
    ap.add_argument('--no-rescue',action='store_true')
    ap.add_argument('--dry-run',action='store_true')
    args=ap.parse_args()
    cfg,files,out=settings(args.config.resolve())
    if args.no_rescue:cfg['rescue']['enabled']=False
    if args.output_dir:out=args.output_dir.resolve()
    elif args.no_rescue:out=out.with_name(out.name+'_direct_only')
    runs=list(files)
    print('Reports:',len(files),'output:',out,flush=True)
    if not args.dry_run and out.exists():
        raise FileExistsError(f'{out} already exists. Choose a fresh --output-dir.')
    data=pd.concat([load(r,f,cfg) for r,f in files.items()],ignore_index=True)
    keys,direct,w,offset=select(data,runs,cfg)
    del data
    cfg['output_dir']=str(out)
    manifest=dict(config=cfg,runs=runs,precursors=len(keys),direct=len(direct),rescue_candidates=len(w),
        boundary_count=int(w[Q].eq(cfg['rescue']['candidate_q']).sum()),
        decisions=w.decision.value_counts().to_dict(),rt_offsets_min=json.loads(offset.to_json(double_precision=15)),
        reports={r:str(f) for r,f in files.items()},code={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [*Path(__file__).parent.glob('*.py'), ENGINE/'Quantification.py']})
    print('Direct:',len(direct),'weak decisions:',manifest['decisions'],flush=True)
    for f in pd.concat([direct.source_file,w.loc[w.rescue_accepted,'source_file']]).unique():
        require(Path(f).is_file(),f'Missing XIC file {f}')
    if args.dry_run:return
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='.'+out.name+'-') as tmp:
        stage=Path(tmp)/'results';stage.mkdir()
        manifest['counts']=compute(stage,cfg,runs,keys,direct,w,Path(tmp))
        dump(stage/'manifest.json',manifest)
        (stage/'SUCCESS').write_text('DIA-CLIP MBR v4 complete\n')
        if out.exists():raise FileExistsError(out)
        stage.rename(out)
    print('COMPLETE',manifest['counts'],flush=True)

if __name__=='__main__':
    main()
