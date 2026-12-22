"""Reuse the scored round-2 targets and round-1 decoys of each run."""
from pathlib import Path
import contextlib, hashlib, json, os, sys, traceback, uuid
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'engine'
sys.path.insert(0,str(SRC))
from Args import Args
from CandidatePolicy import BY_SOURCE
from Refinement.Export import build, validate_protocol
from Refinement.Parents import require_unique
KEY='Precursor.Id'
CHECKPOINT='77c0ea51d8b45a6537db5964f92e3ab653c79ae5a792c8cf015dddce6a3a6b0d'
def sources(job):
    source = Args(job['config']).get_config('Input', 'candidate_source')
    if source not in BY_SOURCE or job.get('candidate_source', source) != source:
        raise ValueError('Inconsistent candidate source in cross-round job')
    policy = BY_SOURCE[source]
    return [('target_round2', 1, policy.target, 2), ('decoy_round1', 0, policy.decoy, 1)]


def check(ok,reason):
    if not ok:
        raise ValueError(reason)

def read_json(path):
    return json.loads(path.read_text())

def check_sources(job):
    paths=[Path(job['config'])]
    signatures=[]
    for field,label,version,number in sources(job):
        folder=Path(job[field])
        paths.extend([folder/'scores.parquet',folder/'scores.complete.json',folder/'parent_mapping/candidate_parents.parquet'])
    missing=[str(p) for p in paths if not p.is_file()]
    if missing:
        return missing,None
    args = Args(job['config'])
    validate_protocol(args)
    policy_source = args.get_config('Input', 'candidate_source')
    for field,label,version,number in sources(job):
        folder=Path(job[field])
        sig=read_json(folder/'scores.complete.json')['signature']
        check(sig['config']['Infer']['checkpoint_sha256']==CHECKPOINT,'checkpoint mismatch')
        check(Path(sig['inputs'][0]['path']).resolve()==Path(job['raw']).resolve(),'raw file mismatch')
        check(sig['config']['Input']['candidate_source']==policy_source, 'different candidate sources across rounds')
        signatures.append(sig)
    for key,default in [('quant_topk',6),('minimum_positive_areas',1)]:
        check(all(sig['config']['Infer'].get(key,default)==args.get_config('Infer',key,default)
                  for sig in signatures), 'Quantification mismatch: '+key)
    a,b=signatures
    check(a['inputs'][0]==b['inputs'][0],'raw identity differs')
    for section in ('Model','Database','XIC Parameter','RawSupport','XICv8'):
        left,right=[{k:v for k,v in sig['config'].get(section,{}).items() if k!='batch_size'} for sig in signatures]
        check(left==right,section+' mismatch')
    paths.extend([Path(__file__),SRC/'Operator/ResultBuilder.py',SRC/'Operator/FDR.py',*sorted((SRC/'Refinement').glob('*.py'))])
    stamp=[(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in paths]
    return [],hashlib.sha256(json.dumps([job,stamp]).encode()).hexdigest()

def assemble(job,small):
    frames=[];reports=[]
    for field,label,version,number in sources(job):
        folder=Path(job[field])
        meta_cols=[KEY,'Precursor.Lib.Index','Decoy','Run','Candidate.Source.Version','parent_precursor','parent_family','parent_proteins','refine_eligible']
        sc=pd.read_parquet(folder/'scores.parquet',columns=['precursor_id','run','label'] if small else None,
                           filters=[('label','=',label)],use_threads=False)
        p=pd.read_parquet(folder/'parent_mapping/candidate_parents.parquet',columns=meta_cols if small else None,
                          filters=[('Decoy','=',1-label)],use_threads=False)
        check(len(sc)>0 and sc.run.eq(job['run']).all() and p.Run.eq(job['run']).all(),'run mismatch or empty class')
        check(p['Candidate.Source.Version'].eq(version).all(),'DIA-NN version mismatch')
        check(sc.precursor_id.is_unique and p[KEY].is_unique and sc.precursor_id.isin(p[KEY]).all(),'unmatched or duplicated identities')
        p['Source.Search.Round']=number
        p['Source.Precursor.Lib.Index']=p['Precursor.Lib.Index']
        if not small:
            p['Source.Parent.Index']=p.parent_index
        frames.append(sc);reports.append(p)
    parent=pd.concat(reports,ignore_index=True)
    shared=parent[parent.parent_precursor.duplicated(keep=False)]
    identity=['parent_family','parent_proteins','refine_eligible']
    check(not shared.drop_duplicates(['parent_precursor',*identity]).parent_precursor.duplicated().any(),'parent metadata differs')
    # Native index spaces differ across libraries. Preserve both native indices above.
    ids=pd.factorize(parent.parent_precursor,sort=True)[0]
    parent['Precursor.Lib.Index']=ids
    parent['parent_index']=ids
    require_unique(parent,'cross-round parent mapping')
    return frames,parent

def process(task):
    j,execute=task
    run=j['run'];dest=Path(j['output'])
    record=dict(project=j['project'],run=run)
    try:
        missing,signature=check_sources(j)
        if missing:
            return dict(record,state='missing',reason=' | '.join(missing))
        if (dest/'verified.json').exists():
            info=read_json(dest/'verified.json')
            check(info['signature']==signature,'inputs or code changed since calibration')
            for f in info['files']:
                check((dest/f).is_file() and (dest/f).stat().st_size==info['files'][f],'output changed '+f)
            return info['record']
        frames,meta=assemble(j,not execute)
        record.update(targets=len(frames[0]),decoys=len(frames[1]))
        if not execute:
            return dict(record,state='ready')
        tmp=dest.parent/'.staging'/(run+'-'+uuid.uuid4().hex[:10])
        tmp.mkdir(parents=True)
        parent=tmp/'candidate_parents.parquet'
        meta.to_parquet(parent,index=False)
        del meta
        with (tmp/'calibration.log').open('w') as log,contextlib.redirect_stdout(log),threadpool_limits(1):
            args = Args(j['config'])
            build(args,pd.concat(frames,ignore_index=True),parent,run,tmp,defer_report=True)
        check(read_json(tmp/'refinement_audit.json')['passed'],'calibration failed')
        cols=[KEY,'Decoy','Label','Candidate.Source.Version','Source.Search.Round','piDIA-CLIP.Score','piDIA-CLIP.Logits','piDIA-CLIP.Q.Value','piDIA-CLIP.Passed']
        final=pd.read_parquet(tmp/'calibrated.parquet',columns=cols)
        for (_,label,ver,rn),sc in zip(sources(j),frames):
            ref=final[final.Decoy.eq(1-label)].set_index(KEY)
            check(ref.index.is_unique and len(ref)==len(sc),'class count mismatch')
            ref=ref.loc[sc.precursor_id]
            check(ref['Candidate.Source.Version'].eq(ver).all() and ref['Source.Search.Round'].eq(rn).all(),'wrong source')
            check(ref.Label.eq(label).all() and np.array_equal(ref['piDIA-CLIP.Score'],sc.score) and
                  np.array_equal(ref['piDIA-CLIP.Logits'],sc.native_logit),'scores or labels changed')
        q = float(args.get_config('Infer', 'fdr'))
        passed=final.loc[final.Decoy.eq(0)&final['piDIA-CLIP.Q.Value'].le(q),KEY]
        exported=final.loc[final['piDIA-CLIP.Passed'], KEY]
        check(passed.is_unique and sorted(passed)==sorted(exported),'accepted precursor mismatch')
        check(check_sources(j)[1]==signature,'input changed during processing')
        record.update(state='done',accepted=len(passed),fdr=q)
        files={p.name:p.stat().st_size for p in tmp.iterdir() if p.is_file()}
        (tmp/'verified.json').write_text(json.dumps(dict(signature=signature,record=record,files=files),indent=2))
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp.rename(dest)
        return record
    except Exception:
        return dict(record,state='failed',reason=traceback.format_exc())


if __name__ == '__main__':
    job = read_json(Path(sys.argv[1]))
    result = process((job, True))
    if result['state'] != 'done':
        raise RuntimeError(result)
    print(json.dumps(result))
