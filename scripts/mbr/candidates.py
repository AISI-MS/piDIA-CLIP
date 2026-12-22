"""Reported model q, deterministic target selection, direct-only RT consensus."""
from pathlib import Path
import glob, json, re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

MBR_CONFIG = Path(__file__).resolve().parents[1] / 'defaults/mbr.yaml'
KEY='Precursor.Id'
Q='piDIA-CLIP.Q.Value'
D='piDIA-CLIP.Quantity'
S='piDIA-CLIP.Score'
SEQ='Stripped.Sequence'

def require(cond,msg):
    if not cond:
        raise ValueError(msg)

def normalized(name):
    return re.sub(r'\.(mzml|raw)$','',str(name).replace('\\','/').split('/')[-1],flags=re.I)

def settings(path):
    cfg=yaml.safe_load(path.read_text(encoding='utf8'))
    require(isinstance(cfg,dict) and {'reports','output_dir'}<=cfg.keys(),'Expected reports and output_dir')
    defaults=yaml.safe_load(MBR_CONFIG.read_text())
    def merge(dst,src):
        require(isinstance(src,dict),'Expected mapping')
        for k,v in src.items():
            require(k in dst,f'Unknown setting {k}')
            if isinstance(dst[k],dict):
                merge(dst[k],v)
            else:
                if isinstance(dst[k],bool):
                    require(type(v)==bool,f'Expected boolean {k}')
                elif isinstance(dst[k],int):
                    require(type(v)==int and v>0,f'Expected positive integer {k}')
                elif isinstance(dst[k],float):
                    require(type(v) in (int,float) and np.isfinite(v) and v>=0,f'Invalid {k}')
                elif k not in ('report_glob','reports','runs_json','output_dir'):
                    require(v==dst[k],f'Unsupported {k}={v}')
                dst[k]=v
    merge(defaults,cfg);cfg=defaults
    r=cfg['rescue'];x=cfg['xic'];q=cfg['quantification'];c=cfg['calibration']
    require(1 <= q['minimum_positive_areas'] <= q['top_k'] <= 12, 'Invalid library TopK selection')
    q['fragment_selection'] = f"library_top{q['top_k']}_before_v4_integration"
    q['fallback'] = f"library_top{q['top_k']}_full_window_by_precursor"
    require(0 < cfg['direct_q'] <= 1 and 0 < r['candidate_q'] <= 1, 'Invalid q range')
    require(not r['enabled'] or cfg['direct_q'] < r['candidate_q'], 'MBR requires direct_q < candidate_q')
    require(not cfg['imputation'] and r['require_positive_receiver_quantity'],'Only measured positive rescue is supported')
    require(x['max_abs_ppm']>0 and x['full_weight_cycles']<x['zero_weight_cycles'],'Invalid XIC settings')
    require(q['robust_scale_log2']>0 and q['mad_offset_log2']>0 and 1<=q['min_fragments']<=q['top_k'] and c['folds']>=2,'Invalid estimator settings')
    require(isinstance(cfg['output_dir'],str) and cfg['output_dir'].strip(),'Invalid output directory')
    entries=cfg['reports'] if isinstance(cfg['reports'],list) else [cfg['reports']]
    files={}
    for entry in entries:
        location=path.parent/entry
        if location.is_file():
            matches=[location]
        elif location.is_dir():
            matches=sorted(location.rglob(cfg['report_glob']))
        else:
            matches=sorted(map(Path,glob.glob(str(location),recursive=True)))
        require(matches,f'No reports under {entry}')
        for f in matches:
            pf=pq.ParquetFile(f);col='Run' if 'Run' in pf.schema_arrow.names else 'run'
            require(pf.metadata.num_rows>0,f'Empty report {f}')
            run=normalized(next(pf.iter_batches(columns=[col],batch_size=1)).column(0)[0].as_py())
            require(run and run not in files,f'Duplicate or empty run {run}')
            files[run]=f.resolve()
    runs=json.loads((path.parent/cfg['runs_json']).read_text()) if cfg['runs_json'] else sorted(files)
    require(isinstance(runs,list) and runs and len(set(runs))==len(runs),'Invalid run list')
    require(not set(runs)-files.keys(),f'Missing runs {set(runs)-files.keys()}')
    return cfg,{r:files[r] for r in runs},(path.parent/cfg['output_dir']).resolve()

def load(run,file,cfg):
    names=set(pq.read_schema(file).names)
    cols={KEY,Q,D,S,SEQ,'source_file','source_record_id','Precursor.Charge','RT','Predicted.RT'}
    require(cols<=names,f'Missing {cols-names} in {file}')
    df=pd.read_parquet(file,columns=sorted(cols|(names&{'Run','run','Decoy','label','Channel'})))
    for col in ['Run','run']:
        if col in df:
            require(df[col].notna().all() and {normalized(v) for v in df[col].unique()}=={run},f'Run mismatch {file}')
    if 'Channel' in df:
        require(df.Channel.nunique(dropna=False)<=1,'Split multiplexed reports by channel before v4')
    target=df.Decoy.eq(0) if 'Decoy' in df else df.label.eq(1)
    if {'Decoy','label'}<=names:
        require((target==df.label.eq(1)).all(),f'Conflicting target labels in {file}')
    require(df.loc[target,Q].between(0,1).fillna(False).all(),f'Invalid target q in {file}')
    upper=max(cfg['direct_q'], cfg['rescue']['candidate_q'])
    sel=df.loc[target & df[Q].le(upper),sorted(cols)].copy()
    require(sel[[KEY,SEQ,'source_record_id','source_file','Precursor.Charge']].notna().all().all() and
            pd.api.types.is_integer_dtype(sel.source_record_id) and np.isfinite(sel[S]).all(),f'Invalid candidate metadata {file}')
    sel=sel.sort_values([Q,S,D,'source_record_id'],ascending=[True,False,False,True],kind='stable').drop_duplicates(KEY)
    sel['Run']=run
    sel['source_file']=sel.source_file.map({v:str((file.parent/v).resolve()) for v in sel.source_file.unique()})
    return sel

def select(data,runs,cfg):
    r=cfg['rescue']
    direct=data[data[Q].le(cfg['direct_q'])].copy().reset_index(drop=True)
    require(len(direct)>0,'No direct identifications')
    keys=pd.Index(sorted(direct[KEY].unique()),name=KEY)
    ri=pd.Index(runs)
    direct['k']=keys.get_indexer(direct[KEY])
    direct['j']=ri.get_indexer(direct.Run)
    rt=np.full((len(keys),len(runs)),np.nan,dtype=np.float32)
    resid=(direct.RT-direct['Predicted.RT']).replace([np.inf,-np.inf],np.nan)
    offset=resid.groupby(direct.Run).median().reindex(ri)
    rt[direct.k,direct.j]=resid-direct.Run.map(offset)
    valid=np.isfinite(rt);counts=valid.sum(1);consensus=np.full(len(keys),np.nan,np.float32)
    good=counts>0;consensus[good]=np.nanmedian(rt[good],axis=1)
    w=data[data[Q].gt(cfg['direct_q'])].copy().reset_index(drop=True)
    w['k']=keys.get_indexer(w[KEY]);w['j']=ri.get_indexer(w.Run)
    wk=w.k.to_numpy();safe=np.maximum(wk,0)
    w['donor_count_other_runs']=np.where(wk>=0,counts[safe],0)
    # Direct and weak rows are mutually exclusive after run/precursor deduplication.
    assert not valid[safe[wk>=0],w.j.to_numpy()[wk>=0]].any()
    w['predicted_recipient_rt']=w['Predicted.RT']+w.Run.map(offset)+np.where(wk>=0,consensus[safe],np.nan)
    w['rt_error_min']=w.RT-w.predicted_recipient_rt
    w['positive_receiver']=np.isfinite(w[D])&w[D].gt(0)
    tests=[w[Q].gt(r['candidate_q']) | (w[Q].eq(r['candidate_q']) & (not r['candidate_upper_inclusive'])),
           w.k.lt(0),w.donor_count_other_runs.lt(r['min_other_direct_runs']),
           ~np.isfinite(w.rt_error_min),w.rt_error_min.abs().gt(r['rt_tolerance_min']+1e-12),
           ~w.positive_receiver,np.full(len(w),not r['enabled'])]
    w['decision']=np.select([np.asarray(x,bool) for x in tests],
        ['q_boundary','no_direct','few_donors','missing_rt','rt_error','no_signal','disabled'],default='accepted')
    w['rescue_accepted']=w.decision.eq('accepted');w['transfer_qvalue']=np.nan
    # Compact donor membership, little-endian by manifest run order.
    code=np.packbits(valid,axis=1,bitorder='little')
    w['donors_hex']=[code[k].tobytes().hex() if k>=0 else '' for k in wk]
    return keys,direct,w,offset
