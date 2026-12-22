"""Run inference, build the project library and match precursors across runs."""
import json
import sys
from pathlib import Path

import yaml

from Args import Args
from details import MODEL_CONFIG, XIC_WEIGHTS, RESPONSE, pick
from State import completed, identity, signature, mark
from native import command, search, single_run

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / 'engine'
BASE = MODEL_CONFIG


def save(path, data):
    text = yaml.safe_dump(data, sort_keys=False) if path.suffix == '.yaml' else json.dumps(data, indent=2)
    if not path.exists() or path.read_text() != text:
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix('.tmp')
        tmp.write_text(text)
        tmp.replace(path)
    return path


def run_python(script, log, *argv):
    command([sys.executable, '-B', '-u', ROOT / script, *argv], log)


def infer(opts, number, raw, parent, provided):
    run = raw.stem
    folder = opts.out / f'round{number}' / run
    cfg = yaml.safe_load(BASE.read_text())
    cfg['General'].update(device='cuda' if opts.use_cuda else 'cpu', threads=opts.threads, out_dir=str(folder / 'inference'))
    cfg['Database'].update(batch_size=opts.batch_size, inference_workers=opts.workers)
    d = opts.details
    nn, quant = d['DIA_NN'], d['MBR']['Quantification']
    cfg['General'].update(seed=d['General']['seed'], dtype='float' if d['Infer']['dtype']=='float32' else 'float16')
    cfg['Database'].update(d['Loader'])
    if d['Validation']['training_config_path']:
        cfg['Validation'] = d['Validation']
    cfg['Input'].update(d['Input'])
    cfg['XIC Parameter'].update(d['XIC'])
    cfg['Refinement'].update(d['Refinement'], defer_report=True)
    cfg['Infer'].update(quant_topk=quant['top_k'], minimum_positive_areas=quant['minimum_positive_areas'])
    cfg['Preprocess']['mzml_path'] = str(raw)
    cfg['V8'].update(project_id=d['Cache']['project_id'], raw_cache_dir=d['Cache']['raw_cache_dir'])
    cfg['Refinement'].update(parent_library_path=str(parent), parent_cache_dir=d['Cache']['parent_cache_dir'])
    cfg['Infer'].update(checkpoint_path=str(opts.checkpoint), fdr=opts.fdr)
    inputs = [str(raw), str(parent)]
    cfg['Input']['candidate_source'] = opts.policy.source
    for v in opts.policy.versions:
        if v in provided:
            report, lib = single_run(provided[v], run, folder / 'import' / v)
        else:
            report, lib = search(folder / v, opts.bins[v], v, raw, parent, nn['threads'], settings=nn, direct=opts.policy.mode != 'mixed')
        report_key, library_key = opts.policy.columns(v)
        cfg['Infer'][report_key] = str(report)
        cfg['Infer'][library_key] = str(lib)
        inputs.extend([str(report), str(lib)])
    config = save(folder / 'config.yaml', cfg)
    job = dict(run=run, mode=opts.policy.mode, inputs=inputs, config=str(config), out_dir=cfg['General']['out_dir'])
    out = Path(job['out_dir'])
    args = Args(config)
    sig = signature(args, 'results')
    if not completed(out / 'complete.json', sig):
        run_python('engine/infer.py', folder / 'inference.log', '--config', config, '--execute')
    if not completed(out / 'complete.json', sig):
        raise RuntimeError(f'Invalid inference marker for {folder}')
    raw_info = json.loads((out / 'v8_input.json').read_text())['raw']
    if identity(raw_info['path']) != raw_info:
        raise RuntimeError(f'XIC changed for {folder}')
    print('DONE', f'round{number}', run, json.loads((out / 'summary.json').read_text())['accepted_target_rows'])
    return job


def build(opts, jobs):
    out = opts.out / 'library'
    jobfile = save(opts.out / 'donors.json', jobs)
    config = save(opts.out / 'library.yaml', dict(source_project=str(ENGINE), jobs_file=str(jobfile),
        output_dir=str(out), mode=opts.policy.mode, q_column='piDIA-CLIP.Q.Value', q_threshold=opts.library_q,
        runs=[j['run'] for j in jobs], rt_check=opts.details['Library']))
    marker = out / 'build.complete.json'
    if not marker.exists():
        run_python('build_library.py', opts.out / 'library.log', '--config', config, '--execute')
    receipt = json.loads(marker.read_text())
    stamps = receipt['artifacts'] + [s for d in receipt['donors'] for s in d['input_identities']]
    if (any(identity(s['path']) != s for s in stamps) or
            json.loads((out / 'resolved_config.json').read_text()) != yaml.safe_load(config.read_text())):
        raise RuntimeError('Frozen project library or donors changed. Use a fresh --out')
    print('PROJECT LIBRARY', receipt['precursors'], 'precursors')
    return out / 'project.target.parquet'


def cross_round(opts, raw, first, second):
    dest = opts.out / 'final' / raw.stem
    job = dict(run=raw.stem, candidate_source=opts.policy.source, project=opts.out.name, raw=str(raw), output=str(dest),
               config=second['config'], target_round2=second['out_dir'], decoy_round1=first['out_dir'])
    config = save(Path(second['config']).parent / 'cross_round.json', job)
    if not (dest / 'verified.json').is_file():
        run_python('rescore.py', config.with_suffix('.log'), config)
    else:
        from rescore import process
        result = process((job, True))
        if result['state'] != 'done':
            raise RuntimeError(result)
    return dest / 'calibrated.parquet'


def quantify(opts, reports):
    name = 'mbr' if opts.mbr else 'direct'
    out = opts.out / 'quant' / name
    runlist = save(opts.out / 'runs.json', [p.parent.name if opts.rounds == 2 else p.parent.parent.name
                                             for p in reports])
    mbr = opts.details['MBR']
    q = mbr['Quantification']
    settings = dict(reports=list(map(str, reports)), runs_json=str(runlist), output_dir=str(out),
                    workers=q['workers'], direct_q=q['direct_q'],
                    rescue=dict(enabled=opts.mbr, **mbr['Rescue']),
                    xic=pick(q, XIC_WEIGHTS), calibration=mbr['Calibration'],
                    quantification=pick(q, (*RESPONSE, 'top_k', 'minimum_positive_areas')))
    config = save(opts.out / f'quant_{name}.yaml', settings)
    sig = dict(method='library_topk_mbr_v4', inputs=[identity(p) for p in [*reports, config, runlist]])
    marker = opts.out / f'{name}.complete.json'
    if not completed(marker, sig):
        if marker.exists():
            raise ValueError('Quantification output changed. Use a fresh --out')
        if not out.exists():
            run_python('mbr/mbr.py', config.with_suffix('.log'), '--config', config)
        info = json.loads((out / 'manifest.json').read_text())
        resolved = info['config']
        if (any(resolved.get(k) != settings[k] for k in ('workers', 'direct_q', 'runs_json', 'output_dir'))
                or any(resolved[group].get(k) != value for group in ('rescue','xic','quantification','calibration')
                       for k, value in settings[group].items())
                or resolved['quantification'].get('fragment_selection') != f"library_top{q['top_k']}_before_v4_integration"
                or list(info['reports'].values()) != list(map(str, reports))
                or not (out / 'SUCCESS').is_file()):
            raise ValueError('Quantification manifest mismatch')
        mark(marker, sig, list(out.iterdir()))
    print((out / 'run_counts.csv').read_text())
    return out
