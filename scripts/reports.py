"""Flat report delivery. Keep per-project state in the two Parquet footers."""
import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def report_paths(directory, run):
    return tuple(directory / f'{run}.diaclip.{suffix}'
                 for suffix in ('all.parquet', 'fdr.parquet', 'fdr.tsv'))


def _sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest().encode()


def write_run(directory, run, frame, qc, signature):
    """Write to the private staging area. Both filtered formats use the same rows."""
    all_path, filtered_path, tsv = report_paths(directory, run)
    accepted = frame.loc[frame['piDIA-CLIP.Passed']]
    accepted.to_csv(tsv, sep='\t', index=False)
    metadata = {b'pidia.project': signature.encode(), b'pidia.run': run.encode(),
                b'pidia.protein_qc': json.dumps(qc, allow_nan=False).encode(),
                b'pidia.tsv_sha256': _sha256(tsv)}
    for path, data in [(filtered_path, accepted), (all_path, frame)]:
        table = pa.Table.from_pandas(data, preserve_index=False)
        metadata[b'pidia.report'] = path.name.encode()
        pq.write_table(table.replace_schema_metadata({**table.schema.metadata, **metadata}), path)
    return all_path


def complete(directory, runs, signature):
    expected = {p for run in runs for p in report_paths(directory, run)}
    if not expected or set(directory.iterdir()) != expected:
        return False
    if any(p.is_symlink() or not p.is_file() for p in expected):
        return False
    try:
        for run in runs:
            all_path, filtered_path, tsv = report_paths(directory, run)
            checksum = _sha256(tsv)
            for path in (all_path, filtered_path):
                meta = pq.read_schema(path).metadata or {}
                if (meta.get(b'pidia.project') != signature.encode() or
                        meta.get(b'pidia.run') != run.encode() or
                        meta.get(b'pidia.report') != path.name.encode() or
                        meta.get(b'pidia.tsv_sha256') != checksum):
                    return False
    except (OSError, ValueError):
        return False
    return True


@contextmanager
def workspace(opts, runs, signature):
    """Lock the output directory itself and publish all runs together on success."""
    dest = opts.out
    dest.mkdir(parents=True, exist_ok=True)
    fd = os.open(dest, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(dest.iterdir()):
            if not complete(dest, runs, signature):
                raise ValueError('Output directory contains other or changed files. Choose a new --out.')
            print('REUSE', dest)
            yield None
            return
        with tempfile.TemporaryDirectory(prefix='.pidia-', dir=dest.parent) as tmp:
            work = deepcopy(opts)
            work.out = Path(tmp)
            cache = work.details['Cache']
            for key, sub in [('raw_cache_dir', 'xic'), ('parent_cache_dir', 'parents')]:
                if cache[key] is None:
                    cache[key] = str(work.out / 'cache' / sub)
            reports = work.out / 'reports'
            reports.mkdir()
            yield work
            if not complete(reports, runs, signature):
                raise RuntimeError('Incomplete or inconsistent report set')
            # On Linux, rename onto a nonempty directory fails without replacing its contents.
            reports.replace(dest)
    finally:
        os.close(fd)
