"""Validate parent identities and distinguish a missing export from a searched no-match."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from Refinement.Parents import canonical_protein
from .groups import build_groups


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


class Library:
    """Use the original target graph, including families absent from the project library."""

    def __init__(self, parents, library_hash, pattern):
        families, self.groups, self.unique = build_groups(parents, pattern)
        self.hash = library_hash
        self.families = families.set_index('parent_family')
        self.parents = parents.set_index('parent_precursor')
        if not self.parents.index.is_unique or self.parents.index.hasnans:
            raise ValueError('Invalid original library parent IDs')
        self.family = self.parents.parent_sequence.str.replace('I', 'L', regex=False)
        self.eligible = self.family.map(self.families.group_status).eq('specific')
        self.n_eligible = int(self.eligible.sum())

    def annotate(self, df, run):
        for key in ('Precursor.Id', 'parent_precursor', 'parent_index'):
            if df[key].isna().any() or df.duplicated([key, 'Label']).any():
                raise ValueError(f'{run}: duplicate or missing {key} on one side of competition')
        if df[['Run', 'parent_family', 'parent_sequence', 'parent_proteins', 'Stripped.Sequence']].isna().any().any():
            raise ValueError(f'{run}: missing frozen precursor identity')
        if not (df.Run.eq(run).all() and df.Label.isin([0, 1]).all() and
                df.Decoy.isin([0, 1]).all() and df.Label.eq(1 - df.Decoy).all()):
            raise ValueError(f'{run}: inconsistent run or Label/Decoy')
        if not np.isfinite(df['piDIA-CLIP.Logits']).all():
            raise ValueError(f'{run}: non-finite native logit')
        ids = self.parents.index.get_indexer(df.parent_precursor)
        if (ids < 0).any():
            raise ValueError(f'{run}: parent absent from the original library')
        matched = self.parents.iloc[ids].set_axis(df.index)
        target = df.Label.eq(1)
        if not (matched.parent_sequence.eq(df.parent_sequence).all() and
                matched.parent_proteins.map(canonical_protein).eq(df.parent_proteins).all() and
                self.family.iloc[ids].set_axis(df.index).eq(df.parent_family).all() and
                df.loc[target, 'Precursor.Id'].eq(df.loc[target, 'parent_precursor']).all() and
                df.loc[target, 'Stripped.Sequence'].eq(df.loc[target, 'parent_sequence']).all()):
            raise ValueError(f'{run}: invalid original parent mapping')
        # In a cross-round report the rebuilt parent_index is local to that report.
        if 'Source.Search.Round' in df:
            direct = df['Source.Search.Round'].eq(1)
            index = df['Source.Parent.Index']
        else:
            direct = pd.Series(True, index=df.index)
            index = df.parent_index
        if not matched.loc[direct, 'parent_index'].eq(index[direct]).all():
            raise ValueError(f'{run}: original index mismatch')
        if 'Protein.Group' in df:
            df['DIA-NN.Protein.Group'] = df['Protein.Group']
        df['Protein.Group'] = df.parent_family.map(self.families['Protein.Group'])
        df['piDIA-CLIP.PG.Status'] = df.parent_family.map(self.families.group_status)
        df['piDIA-CLIP.Quant.Accession'] = df['Stripped.Sequence'].map(self.unique).where(target)


def _manifest_errors(path, run, library, evidence, version):
    """A full upstream query ledger is required to certify any missing eligible side."""
    queries = pd.read_parquet(path, filters=[('Run', '=', run)])
    required = {'parent_precursor', 'library_sha256', 'candidate_selection_policy',
                'candidate_source', 'target_status', 'decoy_status', 'decoy_precursor'}
    if not required.issubset(queries):
        raise ValueError(f'Protein.query_manifest missing columns {sorted(required - set(queries))}')
    key = queries.parent_precursor
    if not key.is_unique or key.isna().any() or not key.isin(library.parents.index).all():
        return ['invalid_manifest_parent_keys']
    if queries.empty or not (queries.library_sha256.isin([library.hash]).all() and
                             queries.candidate_source.isin([version]).all() and
                             queries.candidate_selection_policy.isin(['symmetric_best_peak']).all()):
        return ['unverified_library_or_candidate_policy']
    q = queries.set_index('parent_precursor')
    q = q.loc[q.index.isin(library.parents.index[library.eligible])]
    if len(q) != library.n_eligible:
        return ['incomplete_query_manifest']
    errors = []
    decoy_ids = q.decoy_precursor.dropna()
    if not decoy_ids.is_unique or decoy_ids.isin(library.parents.index).any():
        errors.append('manifest_decoy_id_collision')
    for side, label in [('target', 1), ('decoy', 0)]:
        matched = evidence[evidence.Label.eq(label)].set_index('parent_precursor')
        status = q[side + '_status']
        if not status.isin(['matched', 'no_match']).all():
            errors.append(side + '_unknown_query_status')
        if not np.array_equal(status.eq('matched').fillna(False), q.index.isin(matched.index)):
            errors.append(side + '_query_status_disagrees_with_scores')
        if not label and not q.loc[matched.index, 'decoy_precursor'].eq(matched['Precursor.Id']).fillna(False).all():
            errors.append('manifest_decoy_id_mismatch')
    return errors


def _sources(opts, run, df):
    """Trace both sides from DIA-NN export through exclusions, raw XIC and scoring."""
    sources = []
    for label, version, number in [(1, opts.policy.target, opts.rounds), (0, opts.policy.decoy, 1)]:
        folder = opts.out / f'round{number}' / run / 'inference'
        selected = Path(json.loads((folder / 'scoring_inputs.json').read_text())['report'])
        manifest = json.loads(selected.with_name('manifest.json').read_text())
        counts = next(c for c in manifest['counts'] if c['Decoy'] == 1 - label and c['version'] == version)
        raw = json.loads((folder / 'raw_pool_counts.json').read_text())
        rows = df[df.Label.eq(label)]
        if not rows['Candidate.Source.Version'].isin([version]).all():
            raise ValueError(f'{run}: candidate version disagrees with search settings')
        if opts.rounds == 2 and not rows['Source.Search.Round'].isin([number]).all():
            raise ValueError(f'{run}: unexpected source round')
        sources.append(dict(**counts, search_round=number, raw_rows=raw['target' if label else 'decoy'],
                            scored_rows=len(rows), selection=manifest['identity'],
                            report_sha256=sha256(selected),
                            manifest=str(selected.with_name('manifest.json'))))
    return sources


def audit(opts, run, library, df):
    pg = opts.details['Protein']
    wanted = df['piDIA-CLIP.PG.Status'].eq('specific')
    evidence = df.loc[wanted]
    sources = _sources(opts, run, df)
    reasons = []
    if pg['q_mode'] == 'exploratory':
        reasons.append('exploratory_requested')
    if opts.rounds != 1:
        reasons.append('different_target_and_decoy_search_rounds')
    if opts.policy.target != opts.policy.decoy:
        reasons.append('different_target_and_decoy_search_versions')
    if opts.details['Loader']['validation_raw_limit'] is not None:
        reasons.append('validation_subset')
    if any(s['report_rows'] != s['selected_report_rows'] or
           s['selected_report_rows'] != s['raw_rows'] or s['raw_rows'] != s['scored_rows'] for s in sources):
        reasons.append('candidate_exclusions_or_unscored_rows')
    # I/L collisions against the entire target library, including unseen targets.
    decoys = evidence.loc[evidence.Label.eq(0), ['Stripped.Sequence', 'parent_family']].copy()
    seq = decoys['Stripped.Sequence'].str.replace('I', 'L', regex=False)
    if seq.str.strip().eq('').any():
        reasons.append('missing_decoy_sequence')
    collisions = int(seq.isin(library.families.index).sum())
    repeated = int(decoys.groupby(seq).parent_family.nunique().gt(1).sum())
    if collisions or repeated:
        reasons.append('decoy_collision')
    n = library.n_eligible
    if not n:
        reasons.append('no_specific_searchable_parents')
    if pg['query_manifest']:
        reasons.extend(_manifest_errors(pg['query_manifest'], run, library, evidence, opts.candidate_source))
    else:
        if opts.mode == 'report':
            reasons.append('imported_candidate_policy_unverified')
        if len(evidence) != 2 * n:
            reasons.append('missing_queries_without_verified_no_match')
    seen = evidence.parent_precursor.nunique()
    both = len(evidence) - seen
    total = df.parent_precursor.nunique()
    status = 'selected_unverified' if reasons else 'verified'
    return dict(candidate_status=status, reasons=reasons, sources=sources,
                n_original_parents=len(library.parents), n_eligible_parents=n,
                n_observed_parents=total, n_paired_parents=len(df) - total,
                paired_parent_fraction=(len(df) - total) / total if total else None,
                n_observed_eligible_parents=seen, n_paired_eligible_parents=both,
                n_eligible_sides_absent=2 * n - len(evidence),
                n_decoy_target_collisions=collisions, n_decoy_sequence_multi_family=repeated,
                observed_mapping_counts=df['piDIA-CLIP.PG.Status'].value_counts().to_dict(),
                score_saturation_fraction=float(df['piDIA-CLIP.Score'].isin([0., 1.]).mean()))
