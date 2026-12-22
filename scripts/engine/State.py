"""Semantic resume markers, atomic publication and per-job exclusion locks."""
from pathlib import Path
from copy import deepcopy
import hashlib, json, os
ROOT=Path(__file__).resolve().parent

def identity(path):
    p=Path(path).resolve();s=p.stat()
    return dict(path=str(p),size=s.st_size,mtime_ns=s.st_mtime_ns)

def atomic_json(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    os.replace(temp,path)

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()

def signature(args, stage):
    from Candidates import input_paths
    cfg=deepcopy(args.config)
    for section,keys in {
        'General':['threads','out_dir'],
        'Database':['inference_workers','threads'],
        'V8':['raw_cache_dir'],
        'Job':['id','mode','scene','run'],
    }.items():
        for key in keys:cfg.get(section,{}).pop(key,None)
    if stage=='scores':
        cfg.get('Infer',{}).pop('fdr',None)
        cfg.pop('Refinement',None)
    scripts=ROOT
    scientific=[p for directory in ['Model','Preprocess','XIC'] for p in (scripts/directory).rglob('*.py')]
    scientific += [scripts/n for n in ['Dataset.py','Quantification.py','ModelRuntime.py','CandidatePolicy.py','Candidates.py','XICBridge.py','Operator/Infer.py']]
    extra_inputs=[]
    if stage=='results':
        scientific += [scripts/n for n in ['Operator/ResultBuilder.py','Operator/FDR.py']]
        scientific += list((scripts/'Refinement').glob('*.py'))
        extra_inputs=[args.get_config('Refinement','parent_library_path')]
    training=args.get_config('Validation','training_config_path')
    if training:
        from Args import Args
        reference=Args(training)
        extra_inputs.extend([training,reference.get_config('Database','peptide_vocab_path'),
                              reference.get_config('Database','modification_vocab_path')])
    return dict(protocol=2,stage=stage,config=cfg,
        inputs=[identity(p) for p in [*input_paths(args),*extra_inputs,args.get_config('Infer','checkpoint_path'),
                 args.get_config('Database','peptide_vocab_path'),args.get_config('Database','modification_vocab_path')]],
        code={str(p.relative_to(scripts)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(scientific)})

def completed(marker, sig):
    try:
        info=json.loads(Path(marker).read_text())
        return (info['signature']==sig and bool(info['outputs'])
                and all(identity(p)==stamp for p,stamp in info['outputs'].items()))
    except (OSError,ValueError,KeyError,TypeError):
        return False

def mark(marker,sig,paths):
    atomic_json(marker,dict(signature=sig,outputs={str(Path(p).resolve()):identity(p) for p in paths}))
