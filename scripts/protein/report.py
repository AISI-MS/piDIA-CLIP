"""Attach protein statistics to final precursor reports without changing precursor gates."""
import json

import pandas as pd

from State import identity
from reports import write_run
from mbr.report import attach_mbr
from Refinement.Parents import compact_index
from .audit import Library, audit, sha256
from .fdr import compete
from .quant import quantify, LFQ, TOP


GROUP = 'Protein.Group'
PG_Q = 'piDIA-CLIP.PG.Q.Value'
WIN = 'piDIA-CLIP.PG.TargetWinner'
PASS = 'piDIA-CLIP.PG.Passed'
JOINT = 'piDIA-CLIP.Joint.Passed'
Q = 'piDIA-CLIP.Q.Value'
QUANT_COLUMNS = ['Run', 'Label', 'Stripped.Sequence', 'Modified.Sequence', 'Precursor.Charge',
                 'piDIA-CLIP.Quantity', Q]


def _direct(path, library, threshold):
    df = pd.read_parquet(path, columns=QUANT_COLUMNS)
    df = df.loc[df.Label.eq(1) & df[Q].le(threshold)].copy()
    df[GROUP] = df['Stripped.Sequence'].map(library.unique)
    return df.loc[df[GROUP].notna()]


def _thresholds(table, points):
    """Count complete winner blocks. Exploratory counts are diagnostics only."""
    rows = []
    for threshold in sorted(set(points)):
        keep = table.td_q_plus_one.le(threshold)
        target = keep & table.winner.eq('target')
        rows.append(dict(threshold=threshold, targets=int(target.sum()),
                         decoys=int((keep & table.winner.eq('decoy')).sum()),
                         single_family_targets=int((target & table.n_target_families.eq(1)).sum()),
                         multi_family_targets=int((target & table.n_target_families.gt(1)).sum())))
    return rows


def _run(opts, run, path, library, quantities, parameters, signature, quant_dir):
    pg = opts.details['Protein']
    df = pd.read_parquet(path)
    library.annotate(df, run)
    qc = audit(opts, run, library, df)
    formal = qc['candidate_status'] == 'verified'
    specific = df['piDIA-CLIP.PG.Status'].eq('specific')
    target = df.Label.eq(1)
    passed = target & df[Q].le(opts.fdr)
    if not df['piDIA-CLIP.Passed'].eq(passed).all():
        raise ValueError(f'{run}: inconsistent precursor gate')
    table, _ = compete(df.loc[specific, [GROUP, 'parent_family', 'Label', 'piDIA-CLIP.Logits']],
                       library.groups, verified=formal)
    table = table.rename(columns={'protein_target_winner': WIN})
    table[PASS] = table[WIN] & table[PG_Q].le(pg['fdr'])
    # Quantification is by unique accession. Never expand one intensity across group members.
    qty = quantities.loc[quantities.Run.eq(run)].set_index(GROUP)
    for col in (LFQ, TOP):
        df[col] = df[GROUP].map(qty[col]).where(target & specific)
    keyed = table.set_index(GROUP)
    mapped = target & specific
    df[WIN] = mapped & df[GROUP].isin(keyed.index[keyed[WIN]])
    # Map the run's official winners before applying any precursor filter.
    df[PG_Q] = df[GROUP].map(keyed[PG_Q]).where(df[WIN])
    df[PASS] = df[GROUP].map(keyed[PASS].astype('boolean')).where(df[PG_Q].notna())
    df[JOINT] = passed & df[PASS].fillna(False).astype(bool)
    df['piDIA-CLIP.PG.CandidateStatus'] = qc['candidate_status']
    if quant_dir is not None:
        df = attach_mbr(df, run, quant_dir)
    observed = table.winner.notna()
    both = table.pair_status.eq('both_observed')
    joint = df[JOINT]
    points = [pg['fdr'], *opts.details['Refinement']['operating_points']]
    qc['formal_thresholds' if formal else 'exploratory_thresholds'] = _thresholds(table, points)
    qc.update(parameters=parameters, run=run, source=identity(path), source_sha256=sha256(path),
              original_library_sha256=library.hash, score='piDIA-CLIP.Logits', method='P0_best_family_v1',
              grouping='original library, I=L, identical family sets; specific families only',
              competition='decoy wins ties; complete blocks; reverse minimum (D+1)/T',
              n_groups=len(table), group_pair_counts=table.pair_status.value_counts().to_dict(),
              paired_group_fraction=float(both.sum() / observed.sum()) if observed.any() else None,
              precursor_passed=int(passed.sum()), protein_passed=int(table[PASS].sum()) if formal else None,
              joint_precursors=int(joint.sum()) if formal else None,
              joint_groups=int(df.loc[joint, GROUP].nunique()) if formal else None,
              joint_mean_pep=float(df.loc[joint, 'piDIA-CLIP.PEP'].mean()) if joint.any() else None,
              n_maxlfq=int(qty[LFQ].notna().sum()), n_topk=int(qty[TOP].notna().sum()))
    print('PROTEIN', run, qc['candidate_status'], 'MaxLFQ', qc['n_maxlfq'], 'TopK', qc['n_topk'],
          'PG q:', qc['reasons'] or 'verified paired competition', flush=True)
    return write_run(opts.out / 'reports', run, df, qc, signature)


def publish(opts, parent, runs, calibrated, *, signature, quant_dir=None):
    """Quantify across direct runs and export the selected round once per run."""
    if len(runs) != len(calibrated) or not runs or len(set(runs)) != len(runs):
        raise ValueError('Expected one calibrated file per run')
    pg = opts.details['Protein']
    (opts.out / 'reports').mkdir(exist_ok=True)
    threshold = opts.details['MBR']['Quantification']['direct_q']
    params = dict(protein=pg, direct_q=threshold, precursor_fdr=opts.fdr, rounds=opts.rounds,
                  candidate_source=opts.candidate_source, runs=runs)
    if pg['query_manifest']:
        params['query_manifest_sha256'] = sha256(pg['query_manifest'])
    index, receipt = compact_index(parent, opts.details['Cache']['parent_cache_dir'])
    library = Library(pd.read_parquet(index), json.loads(receipt.read_text())['sha256'], pg['contaminant_regex'])
    obs = pd.concat([_direct(p, library, threshold) for p in calibrated], ignore_index=True)
    quantities = quantify(obs, runs, top_k=pg['top_k'], precursor_fdr=threshold,
                          iqr_multiplier=pg['iqr_multiplier'], mad_multiplier=pg['mad_multiplier'])
    del obs
    return [_run(opts, run, path, library, quantities, params, signature, quant_dir)
            for run, path in zip(runs, calibrated)]
