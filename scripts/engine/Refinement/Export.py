"""Calibrate inference scores with the configured tail-fixed PEP protocol."""
import logging
import re
from pathlib import Path
import pandas as pd
from threadpoolctl import threadpool_limits
from State import atomic_json
from Operator.ResultBuilder import ResultBuilder
from .Core import fit_nested, audit
from .Parents import require_unique

REFERENCE = dict(protocol='diaclip_tailfix_nested_anchor_20261210',
             base_pep='score_logit_density_ratio_cv_pi0_1', folds=5, lambda_primary=1.0,
             sibling_pep_threshold=0.01, min_global_per_class=20, min_stratum_per_class=200,
             primary_ties='pep_then_original_model_q', parent_mapping='validated_original_library_consecutive_index',
             duplicate_policy='require_unique_after_ambiguous_report_exclusion', iterations=1, C_grid=[0.1, 1, 10, 100, 1000], pseudo_per_bin=0.0,
             primary_model_q='unscaled_td', calibration_threads=1)


TUNABLE = {'folds','lambda_primary','sibling_pep_threshold','min_global_per_class',
           'min_stratum_per_class','C_grid','calibration_threads'}


def validate_protocol(args):
    if args.get_config('Input', 'ambiguous_report') != 'exclude_all':
        raise ValueError('Input.ambiguous_report must be exclude_all for the pilot-compatible policy')
    for key, expected in REFERENCE.items():
        if key in TUNABLE:
            continue
        if args.get_config('Refinement', key) != expected:
            raise ValueError(f'Refinement.{key} must be {expected!r} for the frozen reproduction protocol')
    if not Path(args.get_config('Refinement', 'parent_library_path')).is_file():
        raise FileNotFoundError('Missing original parent library')


def prepare_frame(args, scores, parent_report):
    builder = ResultBuilder(args)
    frame, counts = builder.prepare_scores(scores)
    metadata = pd.read_parquet(parent_report)
    keys = ['Run', 'Precursor.Id', 'Decoy', 'RT', 'RT.Start', 'RT.Stop']
    # Keep native report columns, including PEP and Q, without using them in fitting.
    columns = keys + [c for c in metadata if c not in frame and c not in keys]
    frame = frame.merge(metadata[columns], on=keys, how='left', validate='one_to_one', indicator=True)
    if frame['_merge'].ne('both').any():
        raise ValueError('Scored candidate has no exact validated source-window parent mapping')
    frame = frame.drop(columns='_merge')
    require_unique(frame, 'scored candidates')
    frame['candidate_key'] = frame.Decoy.astype(str) + '|' + frame['Precursor.Id']
    frame['Model.RT'] = frame['RT']
    frame['piDIA-CLIP.Q.Value.TD.Raw'] = frame['piDIA-CLIP.Q.Value.Raw']
    frame['piDIA-CLIP.Q.Value.TD.Corrected'] = frame['piDIA-CLIP.Q.Value']
    # Historical v3.3 secondary q is the unscaled model TD q, never native DIA-NN q.
    frame['piDIA-CLIP.Q.Value'] = frame['piDIA-CLIP.Q.Value.TD.Raw']
    frame['piDIA-CLIP.Q.Value.Model.Original'] = frame['piDIA-CLIP.Q.Value']
    frame = frame.sort_values('candidate_key', kind='stable').reset_index(drop=True)
    if len(frame) == 0 or not frame.label.eq(1).any() or not frame.label.eq(0).any():
        raise ValueError('Refinement requires nonempty target and decoy pools')
    return frame, counts, len(metadata)


def precursor_report(refined):
    """Public precursor fields. Keep source annotations in candidate_parents.parquet."""
    keep_q = {'piDIA-CLIP.Q.Value', 'piDIA-CLIP.Q.Value.PEP'}
    drop = [c for c in refined if c not in keep_q and
            (re.search(r'q[._ -]?value|^q_', c, re.I) or
             c in ('label', 'Label', 'score', 'native_logit', 'piDIA-CLIP.Logits',
                   'PG.TopN', 'PG.MaxLFQ', 'PG.MaxLFQ.Quality'))]
    frame = refined.drop(columns=drop)
    frame.insert(frame.columns.get_loc('Decoy') + 1, 'Label', refined.label.astype('int8'))
    frame.insert(frame.columns.get_loc('piDIA-CLIP.Score') + 1, 'piDIA-CLIP.Logits', refined.native_logit)
    return frame


def write_reports(frame, basename, out_dir):
    accepted = frame.loc[frame['piDIA-CLIP.Passed']]
    paths = []
    for table, suffix in [(frame, 'all.parquet'), (accepted, 'fdr.parquet'), (accepted, 'fdr.tsv')]:
        path = Path(out_dir) / f'{basename}.diaclip.{suffix}'
        tmp = path.with_suffix('.tmp')
        if path.suffix == '.tsv':
            table.to_csv(tmp, sep='\t', index=False)
        else:
            table.to_parquet(tmp, index=False)
        tmp.replace(path)
        paths.append(path)
    return paths


def build(args, scores, parent_report, basename, out_dir, *, defer_report=False):
    validate_protocol(args)
    out = Path(out_dir)
    frame, counts, report_rows = prepare_frame(args, scores, parent_report)
    params = {k: args.get_config('Refinement', k, default) for k,default in REFERENCE.items()}
    logging.info('START CPU PEP calibration: rows=%d, settings=%s', len(frame), params)
    q = float(args.get_config('Infer', 'fdr', 0.01))
    workers = args.get_config('Refinement', 'calibration_workers', 8)
    if type(workers) is not int or workers < 0:
        raise ValueError('Refinement.calibration_workers must be a nonnegative integer')
    options = dict(fdr=q, nfold=params['folds'], grid=params['C_grid'],
                   minimum=params['min_global_per_class'],
                   stratum_minimum=params['min_stratum_per_class'],
                   sibling_threshold=params['sibling_pep_threshold'],
                   strength=params['lambda_primary'])
    threads = params['calibration_threads']
    logging.info('PEP calibration backend=%s workers=%d threads=%d',
                 'fast' if workers else 'reference', workers, threads)
    with threadpool_limits(limits=threads):
        if workers:
            from .speed_core import fit_nested as fast_nested
            refined, models = fast_nested(frame, workers=workers, threads=threads, **options)
        else:
            refined, models = fit_nested(frame, use_cv=True, **options)
    checks = audit(refined, frame, models)
    checks['q_threshold'] = q
    refined['piDIA-CLIP.PEP.Base'] = refined.pep_model_base
    refined['piDIA-CLIP.PEP'] = refined.pep_anchor
    refined['piDIA-CLIP.Q.Value.PEP'] = refined.q_model_base
    refined['piDIA-CLIP.Q.Value'] = refined.q_anchor
    refined['piDIA-CLIP.Passed'] = refined.label.eq(1) & refined.q_anchor.le(q)
    frame_out = precursor_report(refined)
    accepted = frame_out.loc[frame_out['piDIA-CLIP.Passed']]
    # The last stage needs all runs for MaxLFQ. Never mutate a signed calibration.
    if defer_report or args.get_config('Refinement', 'defer_report', False):
        path = out / 'calibrated.parquet'
        tmp = path.with_suffix('.tmp')
        frame_out.to_parquet(tmp, index=False)
        tmp.replace(path)
        paths = [path]
    else:
        # Round-specific donor reports precede the final run-level competition.
        if 'Protein.Group' not in frame_out:
            frame_out['Protein.Group'] = pd.Series(index=frame_out.index, dtype='string')
        frame_out['piDIA-CLIP.PG.Q.Value'] = float('nan')
        frame_out['piDIA-CLIP.PG.Passed'] = pd.Series(index=frame_out.index, dtype='boolean')
        frame_out['piDIA-CLIP.Joint.Passed'] = False
        paths = write_reports(frame_out, basename, out)
    operating = []
    points = args.get_config('Refinement', 'operating_points', [0.001, 0.005, 0.01, 0.02, 0.05])
    for threshold in sorted({*points, q}):
        for name, column in [('model_td_raw', 'piDIA-CLIP.Q.Value.TD.Raw'),
                             ('model_td_corrected', 'piDIA-CLIP.Q.Value.TD.Corrected'),
                             ('base_pep', 'q_model_base'), ('pep_protein', 'q_anchor'),
                             ('pep_protein_strict_ties', 'q_anchor_strict'),
                             ('half_context', 'q_anchor_half'), ('without_context_prior', 'q_anchor_without_prior')]:
            take = refined.label.eq(1) & refined[column].le(threshold)
            operating.append(dict(method=name, q=threshold, target_rows=int(take.sum()),
                                  unique_precursors=int(refined.loc[take, 'Precursor.Id'].nunique())))
    path = out / 'operating_points.csv'
    pd.DataFrame(operating).to_csv(path, index=False)
    paths.append(path)
    for name, value in [('calibration.json', models), ('refinement_audit.json', checks),
                        ('summary.json', dict(protocol=params, q_threshold=q,
                         q_method='target cumulative mean refined PEP; original model TD q as secondary tie key; whole two-key ties; decoy q null',
                         candidate_counts=counts, report_candidates=report_rows, valid_scored_candidates=len(frame),
                         accepted_target_rows=len(accepted), unique_target_precursors=int(accepted['Precursor.Id'].nunique()),
                         base_pep_min=float(refined.pep_model_base.min()), refined_pep_min=float(refined.pep_anchor.min()),
                         note='Main PEP q is not multiplied by pool T/D. TD diagnostics are in operating_points.csv. Entrapment remains target; nominal q does not establish true FDR.'))]:
        path = out / name
        atomic_json(path, value)
        paths.append(path)
    logging.info('DONE refinement unique targets=%d PEP q<=%g', accepted['Precursor.Id'].nunique(), q)
    return paths
