"""Validated original-library parent mapping; no decoy-sequence heuristics."""
from pathlib import Path
import fcntl
import hashlib
import logging
import os
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from State import identity, digest, atomic_json, completed, mark

REPORT_KEYS = ['Precursor.Id', 'Precursor.Lib.Index', 'Decoy', 'Protein.Ids']


def canonical_protein(value):
    if pd.isna(value):
        return ''
    return ';'.join(sorted(set(str(value).split(';')) - {''}))


def require_unique(frame, source='candidate table'):
    for key in [['Precursor.Id', 'Decoy'], ['Precursor.Lib.Index', 'Decoy']]:
        if not set(key) <= set(frame):
            raise ValueError(f'{source}: missing identity columns {key}')
        if frame[key].isna().any().any() or frame.duplicated(key).any():
            raise ValueError(f'{source}: null/duplicate {key}; refinement requires one candidate per key, no automatic peak selection')
    if not frame.Decoy.isin([0, 1]).all():
        raise ValueError(f'{source}: invalid Decoy labels')
    values = pd.to_numeric(frame['Precursor.Lib.Index'], errors='raise').to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError(f'{source}: invalid parent indices')


def sanitize_report(frame, source='candidate report'):
    """Pilot-compatible exclusion of every ambiguous ID, independent of model score."""
    if not set(REPORT_KEYS) <= set(frame) or frame[REPORT_KEYS[:3]].isna().any().any():
        raise ValueError(f'{source}: missing/null candidate identity')
    if not frame.Decoy.isin([0, 1]).all():
        raise ValueError(f'{source}: invalid labels')
    values = pd.to_numeric(frame['Precursor.Lib.Index'], errors='raise').to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError(f'{source}: invalid parent indices')
    ambiguous = frame.duplicated(['Precursor.Id', 'Decoy'], keep=False) | frame.duplicated(['Precursor.Lib.Index', 'Decoy'], keep=False)
    rejected = frame.loc[ambiguous].copy()
    rejected['Exclusion.Reason'] = 'ambiguous_precursor_or_parent_index_all_rows_excluded'
    clean = frame.loc[~ambiguous].copy()
    require_unique(clean, source)
    return clean, rejected


def compact_index(library, cache_dir):
    """Stream fragment rows once per input library; cache the consecutive precursor index."""
    library = Path(library)
    before = identity(library)
    sig = dict(protocol=1, library=before, implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    folder = Path(cache_dir) / digest(sig)[:24]
    folder.mkdir(parents=True, exist_ok=True)
    result, audit = folder / 'parents.parquet', folder / 'library.json'
    with (folder / 'build.lock').open('a') as lock:
        logging.info('Parent index lock/cache: %s', folder)
        fcntl.flock(lock, fcntl.LOCK_EX)
        if completed(folder / 'complete.json', sig):
            return result, audit
        temp = folder / 'parents.building.parquet'
        cols = ['Precursor.Id', 'Stripped.Sequence', 'Protein.Ids', 'Decoy']
        writer, start, previous = None, 0, None
        try:
            for bi, batch in enumerate(pq.ParquetFile(library).iter_batches(batch_size=600000, columns=cols, use_threads=False)):
                frame = batch.to_pandas()
                if not frame.Decoy.eq(0).all() or frame['Precursor.Id'].isna().any() or frame['Stripped.Sequence'].isna().any():
                    raise ValueError('Original library must contain target-only rows with non-null precursor and sequence')
                ids = frame['Precursor.Id'].to_numpy()
                seq = frame['Stripped.Sequence'].to_numpy()
                prot = frame['Protein.Ids'].fillna('').to_numpy()
                same = ids[1:] == ids[:-1]
                if np.any(same & ((seq[1:] != seq[:-1]) | (prot[1:] != prot[:-1]))):
                    raise ValueError('Inconsistent sequence/protein metadata inside a library precursor')
                if previous is not None and ids[0] == previous[0] and (seq[0], prot[0]) != previous[1:]:
                    raise ValueError('Inconsistent library precursor across batch boundary')
                first = np.r_[previous is None or ids[0] != previous[0], ids[1:] != ids[:-1]]
                unique = frame.loc[first, cols[:3]].copy()
                n = len(unique)
                unique.insert(0, 'parent_index', np.arange(start, start + n, dtype=np.int64))
                unique = unique.rename(columns={'Precursor.Id': 'parent_precursor', 'Stripped.Sequence': 'parent_sequence',
                                                'Protein.Ids': 'parent_proteins'})
                unique['parent_proteins'] = unique.parent_proteins.fillna('')
                table = pa.Table.from_pandas(unique, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(temp, table.schema, compression='zstd')
                writer.write_table(table)
                start += n
                previous = (ids[-1], seq[-1], prot[-1])
                if bi % 10 == 0:
                    logging.info('PARENT_INDEX %s batches=%d precursors=%d', library.name, bi + 1, start)
            if writer is None:
                raise ValueError('Empty original library')
        finally:
            if writer is not None:
                writer.close()
        identifiers = pq.read_table(temp, columns=['parent_precursor'])['parent_precursor']
        if pc.count_distinct(identifiers).as_py() != start:
            raise ValueError('Original-library precursor IDs recur non-consecutively; index scheme is ambiguous')
        del identifiers
        if identity(library) != before:
            raise RuntimeError('Original library changed during indexing')
        h = hashlib.sha256()
        with library.open('rb') as f:
            for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
                h.update(block)
        if identity(library) != before:
            raise RuntimeError('Original library changed during hashing')
        os.replace(temp, result)
        atomic_json(audit, dict(library=before, sha256=h.hexdigest(), precursors=start,
                               rule='zero-based consecutive distinct target precursor order; all report mappings must validate'))
        mark(folder / 'complete.json', sig, [result, audit])
        return result, audit


def attach_parents(frame, parent_table, source):
    require_unique(frame, source)
    frame = frame.copy()
    frame['parent_index'] = frame['Precursor.Lib.Index'].astype(np.int64)
    merged = frame.merge(parent_table, on='parent_index', how='left', validate='many_to_one', indicator=True)
    if merged['_merge'].ne('both').any():
        raise ValueError(f'{source}: parent indices absent from original library')
    merged = merged.drop(columns='_merge')
    target = merged.Decoy.eq(0)
    if not (merged.loc[target, 'Precursor.Id'] == merged.loc[target, 'parent_precursor']).all():
        raise ValueError(f'{source}: target IDs disagree with original-library order; cannot infer decoy parents')
    if not (merged['Protein.Ids'].map(canonical_protein) == merged.parent_proteins).all():
        raise ValueError(f'{source}: target/decoy protein associations disagree with original library')
    merged['parent_family'] = merged.parent_sequence.str.replace('I', 'L', regex=False)
    merged['protein_count'] = merged.parent_proteins.map(lambda x: len(x.split(';')) if x else 0)
    merged['refine_eligible'] = merged.protein_count.eq(1) & ~merged.parent_proteins.str.contains('CON__|contam', case=False, regex=True)
    return merged


def prepare_parent_report(args, selected_report, out_dir):
    from Candidates import pairs
    selected_report, out_dir = Path(selected_report), Path(out_dir)
    library = args.get_config('Refinement', 'parent_library_path')
    reports = list(dict.fromkeys(pair[0] for _, _, pair in pairs(args)))
    index, index_audit = compact_index(library, args.get_config('Refinement', 'parent_cache_dir'))
    sig = dict(protocol=1, inputs=[identity(p) for p in [selected_report, library, *reports, index, index_audit]],
               implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dest = out_dir / 'parent_mapping'
    result, audit = dest / 'candidate_parents.parquet', dest / 'audit.json'
    if completed(dest / 'complete.json', sig):
        logging.info('SKIP validated_parent_mapping')
        return result, audit
    source_frames, source_rejects = {}, []
    for path in reports:
        clean, rejected = sanitize_report(pd.read_parquet(path, columns=REPORT_KEYS), path)
        source_frames[path] = clean
        rejected['Source.Report.Path'] = path
        source_rejects.append(rejected)
    selected = pd.read_parquet(selected_report)
    require_unique(selected, str(selected_report))
    wanted = sorted(set(selected['Precursor.Lib.Index'].astype(int)).union(
        *(set(frame['Precursor.Lib.Index'].astype(int)) for frame in source_frames.values())))
    parent = ds.dataset(index, format='parquet').to_table(filter=ds.field('parent_index').isin(wanted)).to_pandas()
    parent['parent_proteins'] = parent.parent_proteins.map(canonical_protein)
    checks = []
    # In mixed mode, validate the 2.3.2 targets as the decoy-index anchor too.
    for path, frame in source_frames.items():
        mapped = attach_parents(frame, parent, path)
        checks.append(dict(path=path, rows=len(mapped), target_ids_validated=int(mapped.Decoy.eq(0).sum()),
                           all_target_decoy_proteins_validated=True))
    mapped = attach_parents(selected, parent, str(selected_report))
    dest.mkdir(parents=True, exist_ok=True)
    temp = result.with_suffix('.tmp')
    mapped.to_parquet(temp, index=False)
    os.replace(temp, result)
    atomic_json(audit, dict(source_reports=checks, library_index_audit=str(index_audit), selected_rows=len(mapped),
                           eligible_rows=int(mapped.refine_eligible.sum()), duplicate_policy='exclude ambiguous source groups before scoring; scored identities must be unique',
                           excluded_source_anchor_rows=sum(len(x) for x in source_rejects),
                           no_q_filter=True, decoy_parent_rule='verified original target library index'))
    rejected_path = dest / 'ambiguous_source_anchors.parquet'
    pd.concat(source_rejects, ignore_index=True).to_parquet(rejected_path, index=False)
    mark(dest / 'complete.json', sig, [result, audit, index_audit, rejected_path])
    return result, audit
