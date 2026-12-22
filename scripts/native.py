"""DIA-NN CLI, isolated native outputs and version-aware input discovery."""
from collections import Counter
import re
import subprocess
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

from State import completed, identity, mark

REPORT = {'Run', 'Precursor.Id', 'Precursor.Lib.Index', 'Protein.Ids', 'Decoy', 'RT', 'IM',
          'RT.Start', 'RT.Stop', 'Predicted.RT', 'Quantity.Quality', 'Q.Value'}
FRAGMENTS = {'Precursor.Id', 'Modified.Sequence', 'Stripped.Sequence', 'Precursor.Charge',
             'Protein.Ids', 'Decoy', 'RT', 'IM', 'Precursor.Mz', 'Product.Mz', 'Relative.Intensity',
             'Fragment.Type', 'Fragment.Charge', 'Fragment.Series.Number', 'Fragment.Loss.Type'}


def check_file(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f'Missing or empty file: {path}')
    return path


def schema(path, fields):
    table = pq.ParquetFile(check_file(path))
    missing = fields - set(table.schema_arrow.names)
    if missing or not table.metadata.num_rows:
        raise ValueError(f'Invalid/empty DIA-NN parquet {path}, missing {sorted(missing)}')


def check_labels(path, expected, *, target_only=False):
    table = pq.ParquetFile(path)
    for batch in table.iter_batches(columns=['Decoy'], batch_size=500000):
        labels = batch.column(0)
        if target_only:
            if labels.null_count or not pc.all(pc.equal(labels, 0)).as_py():
                raise ValueError(f'{path}: original search library must be target-only. '
                                 'For all_lib.parquet also provide --report.')
        elif pc.any(pc.equal(labels, expected)).as_py():
            return
    if not target_only:
        raise ValueError(f'{path} has no Decoy={expected} fragments. Check --report-decoys and --out-lib-qvalue.')


def report_log(report):
    path = report.with_suffix('.log.txt')
    if not path.is_file():
        return None, ''
    with path.open(errors='replace') as stream:
        text = stream.read(65536)
    match = re.search(r'DIA-NN\s+(2\.7(?:\.0)?|2\.3\.2|2\.0(?:\.0)?)(?=\s|$)', text)
    if not match:
        return None, text
    return {'2.7.0': '2.7', '2.0.0': '2.0'}.get(match[1], match[1]), text


def read_pair(report, library, version=None, *, direct=False, imported=False):
    schema(report, REPORT)
    schema(library, FRAGMENTS)
    detected, text = report_log(report)
    if version and detected and detected != version:
        raise ValueError(f'{report}: expected DIA-NN {version}, log says {detected}')
    version = detected or version
    if not version:
        raise ValueError(f'Cannot assign candidate source for {report}')
    rows = pq.read_table(report, columns=['Run', 'Decoy']).to_pandas()
    if rows.isna().any().any() or not rows.Decoy.isin([0, 1]).all():
        raise ValueError(f'Invalid run/label in {report}')
    labels = {0, 1} if direct or version == '2.0' else {int(version == '2.3.2')}
    for run, group in rows.groupby('Run'):
        if not isinstance(run, str) or not run or run in ('.', '..') or '/' in run or '\\' in run:
            raise ValueError(f'Unsafe Run name {run!r}')
        if not labels <= set(group.Decoy):
            raise ValueError(f'{report}: {run} needs Decoy={sorted(labels)}. Use --report-decoys and full candidates')
    for label in labels | ({1} if imported else set()):
        check_labels(library, label)
    return version, list(rows.Run.unique()), text


def report_sources(pairs, policy, override=None):
    """Use native metadata first. For unlogged mixed pairs use 2.3.2 then 2.7 per Run."""
    sources, pending, seen = {}, [], set()
    for r, lib in pairs:
        report, library = check_file(r), check_file(lib)
        if report in seen:
            raise ValueError(f'Duplicate report: {report}')
        seen.add(report)
        detected, _ = report_log(report)
        version = override or detected
        if policy.mode != 'mixed':
            version = version or policy.target
        if not version:
            schema(report, REPORT)
            runs = pq.read_table(report, columns=['Run'])['Run'].unique().to_pylist()
            pending.append((report, library, runs))
        else:
            _add_pair(sources, policy, report, library, version)
    # Decide once per file, even when a single DIA-NN report contains many runs.
    remaining = Counter(run for _, _, runs in pending for run in runs)
    for report, library, runs in pending:
        choices = set()
        for run in runs:
            known = sources.get(run, {})
            available = [v for v in ('2.3.2', '2.7') if v not in known]
            if remaining[run] > len(available):
                raise ValueError(f'Too many DIA-NN reports for {run}')
            choices.add(available[0] if remaining[run] == 2 else available[-1])
            remaining[run] -= 1
        if len(choices) != 1:
            raise ValueError(f'Inconsistent version ordering across runs in {report}. Keep the DIA-NN log.')
        _add_pair(sources, policy, report, library, choices.pop())
    return sources


def _add_pair(sources, policy, report, library, version):
    if version not in policy.versions:
        raise ValueError(f'{report}: DIA-NN {version} conflicts with {policy.source}')
    version, runs, log = read_pair(report, library, version, direct=policy.mode != 'mixed', imported=True)
    for run in runs:
        group = sources.setdefault(run, {})
        if version in group:
            raise ValueError(f'Duplicate DIA-NN {version} report for {run}')
        group[version] = (report, library, log, len(runs) > 1)


def log_values(text, option):
    return [v.strip().strip('"') for v in re.findall(
        r'(?:^|\s)--' + option + r'\s+(.+?)(?=\s+--|\n|$)', text)]


def locate(candidates, what):
    found = {p.resolve() for p in candidates if p.is_file()}
    if len(found) != 1:
        raise ValueError(f'Cannot uniquely locate {what}, found {sorted(map(str, found))}. '
                         'Check Input.mzml, the DIA-NN logs and Input.data_root.')
    return found.pop()


def discover_raw(run, sources, data):
    logged = [Path(v) for _, _, text, _ in sources for v in log_values(text, 'f')
              if Path(v).stem == run and Path(v).suffix.lower() == '.mzml' and Path(v).is_absolute()]
    if any(p.is_file() for p in logged):
        return locate(logged, run)
    local = [d / (run + ext) for r, _, _, _ in sources for d in (r.parent, r.parent.parent)
             for ext in ('.mzML', '.mzml')]
    if any(p.is_file() for p in local):
        return locate(local, run)
    return locate((p for p in (data / 'ms').rglob('*') if p.stem == run and
                   p.suffix.lower() == '.mzml'), run)


def discover_parent(sources, data):
    """Prefer the original logged input. Never index a filtered output library as the parent."""
    sources = {report: (lib, text) for report, lib, text, _ in sources}
    found = set()
    for report, (_, text) in sources.items():
        for name in log_values(text, 'lib'):
            path = Path(name)
            if not path.is_absolute():
                path = report.parent / path
            for candidate in (path, report.parent / path.name, data / 'lib' / path.name):
                if candidate.is_file():
                    found.add(candidate.resolve())
                    break
        nearby = report.parent / 'input.library.parquet'
        if nearby.is_file() and not log_values(text, 'lib'):
            found.add(nearby.resolve())
    if found:
        return locate(found, 'common original target library')

    # Log-free imports can still be matched by the original zero-based indices.
    # Screen against a small target sample, then validate every row in Parents.py.
    roots = {r.parent for r in sources} | {data / 'lib'}
    exclude = set(sources) | {lib for lib, _ in sources.values()}
    candidates = {p.resolve() for root in roots for p in root.glob('*.parquet')} - exclude
    anchors = {}
    for report in sources:
        rows = pq.read_table(report, columns=['Precursor.Lib.Index', 'Precursor.Id'],
                             filters=[('Decoy', '=', 0)]).to_pandas()
        # Invalid source identities must not be used as anchors.
        if rows.isna().any().any():
            raise ValueError(f'Null precursor index or ID in {report}')
        for idx, pid in rows.nsmallest(64, 'Precursor.Lib.Index').itertuples(index=False, name=None):
            if idx < 0 or int(idx) != idx or anchors.setdefault(int(idx), pid) != pid:
                raise ValueError('Conflicting original precursor indices across reports')
    if not anchors:
        raise ValueError('No target indices to identify the original library. Keep the DIA-NN log.')
    matches = [p for p in candidates if matches_anchors(p, anchors)]
    return locate(matches, 'original library. Keep the search log or put the original target Parquet in data_root/lib')


def matches_anchors(path, anchors):
    table = pq.ParquetFile(path)
    if not FRAGMENTS <= set(table.schema_arrow.names):
        return False
    last, offset = None, 0
    needed = sorted(anchors, reverse=True)
    for batch in table.iter_batches(columns=['Precursor.Id', 'Decoy'], batch_size=131072):
        if not pc.all(pc.equal(batch.column(1), 0)).as_py():
            return False
        ids = batch.column(0).to_pandas()
        unique = ids[ids.ne(ids.shift())].tolist()
        if unique and unique[0] == last:
            unique.pop(0)
        if not unique:
            continue
        while needed and needed[-1] < offset + len(unique):
            index = needed.pop()
            if unique[index - offset] != anchors[index]:
                return False
        if not needed:
            return True
        last = unique[-1]
        offset += len(unique)
    return False


def command(argv, log):
    import shlex
    argv = list(map(str, argv))
    log.parent.mkdir(parents=True, exist_ok=True)
    print('RUN', log.parent.name, log.stem, flush=True)
    with log.open('w') as stream:
        print(shlex.join(argv), file=stream, flush=True)
        status = subprocess.run(argv, cwd=log.parent, stdout=stream, stderr=subprocess.STDOUT)
    if status.returncode:
        # The staging directory is temporary. Keep the actual failure in stderr.
        with log.open('rb') as stream:
            stream.seek(max(0, log.stat().st_size - 8192))
            detail = stream.read().decode(errors='replace')
        raise RuntimeError(f'{log.name} exited with status {status.returncode}\n{detail}')


def native(folder, argv, inputs, outputs, validate):
    marker = folder / 'complete.json'
    def signature():
        return dict(command=list(map(str, argv)), inputs=[identity(p) for p in [argv[0], *inputs]])
    sig = signature()
    if completed(marker, sig):
        print('REUSE', folder)
        return
    if marker.exists():
        raise ValueError(f'Native inputs or outputs changed under {folder}. Use a fresh --out.')
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'temp').mkdir(exist_ok=True)
    for out in outputs:
        if out.exists():
            out.rename(out.with_name(out.name + f'.partial-{out.stat().st_mtime_ns}'))
    command(argv, folder / 'console.log')
    for p in outputs:
        check_file(p)
    validate()
    if signature() != sig:
        raise RuntimeError(f'Inputs changed during {folder}')
    mark(marker, sig, outputs)


def predict(folder, binary, fasta, threads, digestion, unimod4):
    spec = folder / 'input.predicted.speclib'
    args = [binary, '--fasta', fasta, '--fasta-search', '--predictor', '--gen-spec-lib',
            '--out-lib', folder / 'input.parquet', '--threads', threads]
    if unimod4:
        args.append('--unimod4')
    for key, value in digestion.items():
        args.extend(['--' + key.replace('_', '-'), value])
    native(folder, args, [fasta], [spec], lambda: None)
    return export_library(folder, binary, spec, threads)


def export_library(folder, binary, spec, threads):
    lib = folder / 'predicted.parquet'
    export = [binary, '--lib', spec, '--export-library', '--gen-spec-lib', '--out-lib', lib,
              '--threads', threads]
    native(folder / 'export', export, [spec], [lib], lambda: schema(lib, FRAGMENTS))
    return lib


def search(folder, binary, version, raw, parent, threads, *, settings, direct=False):
    folder.mkdir(parents=True, exist_ok=True)
    local = folder / 'input.library.parquet'
    if not local.is_symlink() and not local.exists():
        local.symlink_to(parent)
    if local.resolve() != parent.resolve():
        raise ValueError(f'Wrong library link at {local}')
    report, lib = folder / 'all_report.parquet', folder / 'all_lib.parquet'
    args = [binary, '--f', raw, '--lib', local, '--out', report, '--out-lib', lib,
            '--temp', folder / 'temp', '--threads', threads]
    if settings['matrices']:
        args.append('--matrices')
    args.append('--gen-spec-lib')
    if settings['unimod4']:
        args.append('--unimod4')
    if settings['rt_profiling']:
        args.append('--rt-profiling')
    args.extend(['--report-decoys', '--out-lib-qvalue', settings['out_lib_qvalue'],
                 '--qvalue', settings['qvalue']])
    def validate():
        if read_pair(report, lib, version, direct=direct)[1] != [raw.stem]:
            raise ValueError(f'Unexpected Run in {report}')
    native(folder, args, [raw, parent], [report, lib], validate)
    return report, lib


def single_run(source, run, folder):
    report, library, _, multi = source
    if not multi:
        return report, library
    path = folder / 'all_report.parquet'
    marker = folder / 'split.json'
    sig = dict(report=identity(report), run=run)
    if not completed(marker, sig):
        folder.mkdir(parents=True, exist_ok=True)
        data = pq.read_table(report, filters=[('Run', '=', run)])
        pq.write_table(data, path)
        mark(marker, sig, [path])
    return path, library
