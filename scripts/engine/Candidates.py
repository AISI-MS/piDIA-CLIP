"""Construct candidates from the requested version and label, without q filtering."""
from pathlib import Path
import hashlib,json,logging,os
import numpy as np
import pandas as pd
from State import identity,digest,atomic_json,completed,mark

from CandidatePolicy import BY_SOURCE


def pairs(args):
    source = args.get_config('Input', 'candidate_source')
    if source not in BY_SOURCE:
        raise ValueError('Unsupported candidate source: ' + str(source))
    policy = BY_SOURCE[source]
    return [(label, version, tuple(args.get_config('Infer', k) for k in policy.columns(version)))
            for label, version in enumerate((policy.target, policy.decoy))]


def input_paths(args):
    return list(dict.fromkeys([args.get_config('Preprocess','mzml_path'),
                               *[p for _,_,pair in pairs(args) for p in pair]]))

def validate_inputs(args):
    import pyarrow.parquet as pq
    paths=input_paths(args)
    if any(not isinstance(p,str) or not Path(p).is_file() for p in paths):
        raise FileNotFoundError([str(p) for p in paths if not p or not Path(p).is_file()])
    run=Path(paths[0]).stem
    seen=set()
    for _,_,pair in pairs(args):
        if pair in seen:continue
        seen.add(pair)
        for i,p in enumerate(pair):
            file=pq.ParquetFile(p)
            required=({'Run','Precursor.Id','Decoy','RT','IM','RT.Start','RT.Stop','Predicted.RT'}
                      if i==0 else {'Precursor.Id','Decoy','RT','IM','Precursor.Mz','Product.Mz','Relative.Intensity',
                                   'Fragment.Type','Fragment.Charge','Fragment.Series.Number','Fragment.Loss.Type'})
            if not required<=set(file.schema_arrow.names) or file.metadata.num_rows==0:
                raise ValueError('Empty/invalid candidate schema: '+p+' missing='+str(required-set(file.schema_arrow.names)))
        runs=set(pq.read_table(pair[0],columns=['Run'])['Run'].to_pylist())
        if runs!={run}:raise ValueError('Report/mzML Run mismatch: '+str(runs))
    return run

def prepare(args):
    selections=pairs(args)
    policy=args.get_config('Input','missing_library','error')
    if policy not in ('error','exclude'):raise ValueError('Invalid missing_library policy')
    sig=dict(protocol=1,mode=args.get_config('Input','candidate_source'),policy=policy,
             inputs=[identity(p) for p in input_paths(args)[1:]],
             implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dest=Path(args.get_config('General','out_dir'))/'candidates'/digest(sig)[:24]
    paths=[dest/'all_report.parquet',dest/'all_lib.parquet',dest/'excluded.parquet',dest/'manifest.json']
    if completed(dest/'complete.json',sig):
        logging.info('SKIP completed_candidate_assembly %s',dest)
        return tuple(map(str,paths[:2]))
    reports=[];libraries=[];exclusions=[];counts=[]
    cached={}
    for label,version,pair in selections:
        if pair not in cached:cached[pair]=tuple(pd.read_parquet(p) for p in pair)
        report,library=cached[pair]
        for frame,name in [(report,'report'),(library,'library')]:
            if not frame.Decoy.isin([0,1]).all() or frame['Precursor.Id'].isna().any():
                raise ValueError(version+' invalid label/id in '+name)
        report=report.loc[report.Decoy.eq(label)].copy()
        from Refinement.Parents import sanitize_report
        original_report_rows=len(report)
        report,ambiguous=sanitize_report(report,version+' selected source report')
        ambiguous['Candidate.Source.Version']=version
        exclusions.append(ambiguous)
        library=library.loc[library.Decoy.eq(label)].copy()
        n=len(report)
        missing=~report['Precursor.Id'].isin(library['Precursor.Id'])
        rejected=report.loc[missing].copy()
        rejected['Candidate.Source.Version']=version
        rejected['Exclusion.Reason']='no_same_version_same_label_library'
        exclusions.append(rejected)
        if missing.any() and policy=='error':
            raise ValueError(f'{version} Decoy={label}: {int(missing.sum())} candidates lack library; see Input.missing_library')
        report=report.loc[~missing].copy()
        before=len(report);report=report.drop_duplicates()
        library=library.loc[library['Precursor.Id'].isin(report['Precursor.Id'])].copy()
        if report.empty or library.empty:raise ValueError(f'Empty candidate class: {version} {label}')
        w=report[['RT','RT.Start','RT.Stop']].to_numpy(float)
        if not np.isfinite(w).all() or (w[:,1]>w[:,2]).any():raise ValueError('Invalid RT windows')
        for frame in [report,library]:frame['Candidate.Source.Version']=version
        reports.append(report);libraries.append(library)
        counts.append(dict(version=version,Decoy=label,report_rows=original_report_rows,ambiguous_report_rows_excluded=len(ambiguous),missing_library_rows=int(missing.sum()),
                           exact_duplicates_removed=before-len(report),selected_report_rows=len(report),
                           selected_precursors=int(report['Precursor.Id'].nunique()),fragment_rows=len(library)))
    runs=set(pd.concat(reports)['Run'].dropna().astype(str))
    if runs!={Path(args.get_config('Preprocess','mzml_path')).stem}:raise ValueError('Candidate run mismatch')
    dest.mkdir(parents=True,exist_ok=True)
    for frame,path in zip([pd.concat(reports,ignore_index=True),pd.concat(libraries,ignore_index=True),
                           pd.concat(exclusions,ignore_index=True)],paths[:3]):
        temp=path.with_suffix('.tmp');frame.to_parquet(temp,index=False);os.replace(temp,path)
    atomic_json(paths[3],dict(signature=sig,counts=counts,report_q_filter='none',
        identity='unique Precursor.Id + Decoy and parent-index + Decoy after whole ambiguous-group exclusion; exact source peak window; first 4/12 source-order ion slots',
        note='Entrapment remains target. Missing library exclusions are explicit. Fragment rows are never sorted or deduplicated.'))
    mark(dest/'complete.json',sig,paths)
    logging.info('Candidate pool: %s',json.dumps(counts))
    return tuple(map(str,paths[:2]))
