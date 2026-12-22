#!/usr/bin/env python3
"""Run πDIA-CLIP inference on one or more mzML files."""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'engine'))
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

from State import digest, identity
from details import MBR_CONFIG
from reports import workspace, report_paths
from native import (FRAGMENTS, check_file, check_labels, report_sources, discover_parent, export_library,
                    discover_raw, predict, schema)
from stages import BASE, build, infer, cross_round, quantify
from protein.report import publish

from options import arguments, CONFIG


def resolve(a):
    raws = {}
    for path in a.mzml:
        path = path.expanduser()
        files = sorted(f for f in path.iterdir() if f.suffix.lower() == '.mzml') if path.is_dir() else [path]
        if not files:
            raise ValueError(f'No mzML files in {path}')
        for raw in files:
            raw = check_file(raw)
            if raw.suffix.lower() != '.mzml' or raw.stem in ('', '.', '..') or raw.stem in raws:
                raise ValueError(f'Invalid or duplicate mzML Run: {raw}')
            raws[raw.stem] = raw
    sources = report_sources(a.report_pairs, a.policy, a.report_version)
    if sources:
        if raws and set(raws) != set(sources):
            raise ValueError(f'Run mismatch between mzML and reports: {set(raws) ^ set(sources)}')
        if not raws:
            raws = {r: discover_raw(r, pairs.values(), a.data_root) for r, pairs in sources.items()}
        parent = check_file(a.parent_library) if a.parent_library else discover_parent(
            [x for pairs in sources.values() for x in pairs.values()], a.data_root)
    elif a.fasta:
        a.fasta = check_file(a.fasta)
        with a.fasta.open('rb') as f:
            if not f.read(4096).lstrip().startswith(b'>'):
                raise ValueError('FASTA must start with a > header')
        parent = None
    else:
        parent = check_file(a.library[0])
    if parent and parent.suffix.lower() != '.speclib':
        schema(parent, FRAGMENTS)
        check_labels(parent, 0, target_only=True)
    a.checkpoint = check_file(a.checkpoint)
    needed = {v for v in a.policy.versions if a.rounds == 2 or any(v not in sources.get(r, {}) for r in raws)}
    if parent and parent.suffix.lower() == '.speclib':
        needed.add(a.policy.target)
    a.bins = {v: check_file(a.bins[v]) for v in a.policy.versions if v in needed}
    for exe in a.bins.values():
        if not os.access(exe, os.X_OK):
            raise ValueError(f'Not executable: {exe}')
    return raws, sources, parent


def describe(a, raws, sources, parent):
    rows = []
    for name, path in raws.items():
        pairs = sources.get(name, {})
        rows.append(dict(run=name, mzml=identity(path), round1={
            v: [identity(f) for f in pairs[v][:2]] if v in pairs else 'search' for v in a.policy.versions}))
    validation = []
    training = a.details['Validation']['training_config_path']
    if training:
        from Args import Args
        from Preprocess.preprocessor import Preprocessor
        args = Args(BASE)
        args.set_config('Validation','training_config_path',training,is_save=False)
        Preprocessor(args)
        reference = Args(training)
        validation = [identity(training)] + [identity(reference.get_config('Database', name))
                       for name in ('peptide_vocab_path', 'modification_vocab_path')]
    manifest = a.details['Protein']['query_manifest']
    return dict(details=a.details, validation=validation, query_manifest=identity(manifest) if manifest else None,
                mbr=a.mbr, reports=[str(p) for name in raws for p in report_paths(a.out, name)],
                mode=a.mode, candidate_source=a.candidate_source, target=a.policy.target, decoy=a.policy.decoy,
                second_round=a.rounds == 2, rounds=a.rounds, device='cuda' if a.use_cuda else 'cpu',
                fdr=a.fdr, library_q=a.library_q, mbr_candidate_q=a.mbr_candidate_q,
                initial_library=identity(parent) if parent else None,
                fasta=identity(a.fasta) if a.fasta else None, samples=rows,
                binaries={v: identity(p) for v, p in a.bins.items()}, checkpoint=identity(a.checkpoint),
                threads=a.threads, workers=a.workers, batch_size=a.batch_size, output_dir=str(a.out))


def code_hashes():
    files = [*ROOT.glob('*.py'), *ROOT.glob('mbr/*.py'), *ROOT.glob('protein/*.py'), MBR_CONFIG,
             BASE, *(ROOT / 'engine').rglob('*.py'), *ROOT.glob('engine/Vocab/*.txt')]
    return {str(p.relative_to(ROOT.parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)
            if not p.name.startswith('test_')}


def execute(a, raws, sources, parent, signature):
    if not a.use_cuda:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    elif a.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
    nn = a.details["DIA_NN"]
    initial = parent
    if parent and parent.suffix.lower() == '.speclib':
        parent = export_library(a.out / 'prediction', a.bins[a.policy.target], parent, nn["threads"])
    if a.fasta:
        parent = predict(a.out / 'prediction', a.bins[a.policy.target], a.fasta, nn["threads"], a.details["FASTA"], nn["unimod4"])
    if parent != initial:
        check_labels(parent, 0, target_only=True)
    first = [infer(a, 1, path, parent, sources.get(name, {})) for name, path in raws.items()]
    if a.rounds == 2:
        project = build(a, first)
        reports = []
        for raw, job in zip(raws.values(), first):
            second = infer(a, 2, raw, project, {})
            reports.append(cross_round(a, raw, job, second))
    else:
        reports = [Path(j['out_dir']) / 'calibrated.parquet' for j in first]
    # Direct Quant v2 is already in calibrated.parquet. Only MBR needs the XIC matrices.
    quant_dir = quantify(a, reports) if a.mbr else None
    publish(a, parent, list(raws), reports, signature=signature, quant_dir=quant_dir)


def main(argv=None):
    a = arguments(argv)
    raws, sources, parent = resolve(a)
    plan = describe(a, raws, sources, parent)
    donors = a.details['MBR']['Rescue']['min_other_direct_runs']
    if a.mbr and len(raws) <= donors:
        print(f'MBR v4 needs {donors} other direct donors. No transfers possible with {len(raws)} runs.', file=sys.stderr)
    if a.details['Loader']['validation_raw_limit'] is not None:
        print('WARNING: validation_raw_limit is active. Only a subset of each run will be scored.', file=sys.stderr)
    final = 'round2 targets + round1 decoys' if a.rounds == 2 else 'round1'
    if a.mbr:
        final += ' + MBR'
    print(json.dumps(dict(**plan, gpu=a.gpu if a.use_cuda else None, final=final), indent=2), flush=True)
    if a.dry_run:
        return
    signature = digest(dict(plan=plan, code=code_hashes(), source_root=str(ROOT)))
    with workspace(a, list(raws), signature) as work:
        if work is None:
            return
        execute(work, raws, sources, parent, signature)
        if describe(a, raws, sources, parent) != plan:
            raise ValueError('Source files changed during processing')
    print('COMPLETE', a.out, flush=True)


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(f'ERROR: {error}')
