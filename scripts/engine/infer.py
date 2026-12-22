"""One configured sample; no work without --execute or --validate-only."""
import argparse,fcntl,json,logging,random
from pathlib import Path
from copy import deepcopy
import numpy as np
from Args import Args
from State import signature,completed,mark,atomic_json
from Candidates import validate_inputs,prepare

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--execute',action='store_true')
    group.add_argument('--validate-only',action='store_true')
    parser.add_argument('--refine-only',action='store_true',help='reuse valid cached scores; fail if neural scoring is needed')
    cli=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    args=Args(cli.config)
    if cli.refine_only and not cli.execute:parser.error('--refine-only requires --execute')
    if not cli.execute and not cli.validate_only:
        print(json.dumps(dict(config=cli.config,action='plan only; pass --execute to infer')));return
    from Refinement.Export import validate_protocol
    validate_protocol(args)
    if cli.validate_only:
        run=validate_inputs(args)
        from ModelRuntime import resolve_runtime,load_checkpoint
        args.set_config('General','device','cpu',is_save=False)
        runtime=resolve_runtime(args)
        load_checkpoint(runtime.model_class(args),args)
        logging.info('VALIDATED run=%s checkpoint strict CPU load, no extraction/inference',run)
        return
    out=Path(args.get_config('General','out_dir'));out.mkdir(parents=True,exist_ok=True)
    with (out/'job.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('This sample/mode is already running: '+str(out))
        final_sig=signature(args,'results')
        if completed(out/'complete.json',final_sig):
            logging.info('SKIP completed_result %s',out);return
        run=validate_inputs(args)
        score_sig=signature(args,'scores')
        if completed(out/'scores.complete.json',score_sig):
            import pandas as pd
            logging.info('SKIP completed_scoring; export results only')
            scores=pd.read_parquet(out/'scores.parquet')
            pair=json.loads((out/'scoring_inputs.json').read_text())
            report,library=pair['report'],pair['library']
        else:
            if cli.refine_only:raise RuntimeError('No valid scores cache; --refine-only refuses neural inference')
            report,library=prepare(args)
            from Refinement.Parents import prepare_parent_report
            prepare_parent_report(args,report,out)
            run_args=deepcopy(args)
            for key,value in [('report_path',report),('library_path',library)]:
                run_args.set_config('Infer',key,value,is_save=False)
            from XICBridge import XICManager
            logging.info('START extraction threads=%s',args.get_config('General','threads'))
            raw=XICManager(run_args,args.get_config('Preprocess','mzml_path'),report,library,out_dir=str(out)).process()
            import pyarrow.parquet as pq
            labels=pq.read_table(raw,columns=['label'])['label'].to_numpy()
            if not np.isin(labels,[0,1]).all():raise ValueError('Invalid raw labels')
            atomic_json(out/'raw_pool_counts.json',dict(raw=raw,target=int((labels==1).sum()),decoy=int((labels==0).sum()),total=len(labels)))
            import torch
            if args.get_config('General', 'device') == 'cpu':
                torch.set_num_threads(args.get_config('General', 'threads'))
            elif not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable. Set use_cuda: false in the project YAML for CPU inference.')
            from torch.utils.data import DataLoader
            from ModelRuntime import resolve_runtime
            from Operator import ModelInfer
            seed=int(args.get_config('General','seed',2025))
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            runtime=resolve_runtime(run_args)
            dataset=runtime.dataset_class(run_args,raw)
            workers=int(args.get_config('Database','inference_workers',4))
            options=dict(num_workers=workers,pin_memory=dataset.pin_memory)
            if workers:options.update(multiprocessing_context='spawn',prefetch_factor=args.get_config('Database','prefetch_factor',1))
            loader=DataLoader(dataset,batch_size=int(args.get_config('Database','batch_size',256)),shuffle=False,
                              drop_last=False,collate_fn=dataset.collect_fn,**options)
            logging.info('START scoring device=%s threads=%d',args.get_config('General','device'),torch.get_num_threads())
            infer=ModelInfer(run_args,runtime.model_class(run_args))
            scores=infer.infer(loader)
            temp=out/'scores.tmp';scores.to_parquet(temp,index=False);temp.replace(out/'scores.parquet')
            atomic_json(out/'scoring_inputs.json',dict(report=report,library=library))
            artifacts=[out/'scores.parquet',out/'scoring_inputs.json',out/'raw_pool_counts.json',out/'v8_input.json',
                       Path(report),Path(library),Path(report).with_name('manifest.json'),Path(report).with_name('excluded.parquet'),
                       *sorted(out.glob('rawsupport-preprocessing-audit*.jsonl'))]
            mark(out/'scores.complete.json',score_sig,artifacts)
        from Refinement.Parents import prepare_parent_report
        parent_report,parent_audit=prepare_parent_report(args,report,out)
        from Refinement.Export import build
        paths=build(args,scores,parent_report,run,out)
        paths += [parent_report,parent_audit,parent_report.parent/'complete.json']
        mark(out/'complete.json',final_sig,[*paths,out/'scores.parquet',out/'scores.complete.json',
                                          out/'raw_pool_counts.json',out/'scoring_inputs.json'])
        logging.info('DONE %s',out)
if __name__=='__main__':main()
