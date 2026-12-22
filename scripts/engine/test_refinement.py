#!/usr/bin/env python3
"""Small integrity tests for mapping, support exclusion, ties and resume markers."""
from pathlib import Path
import tempfile
import unittest
from copy import deepcopy
import numpy as np
import pandas as pd
from Args import Args
from State import mark, completed, atomic_json
from Refinement.Parents import compact_index, attach_parents, require_unique, sanitize_report
from Refinement.Legacy import protein_folds, protein_support, pep_q
from Refinement.Anchor import ordered_pep_q
from Refinement.Export import prepare_frame

ROOT = Path(__file__).resolve().parents[2]


class IntegrityTests(unittest.TestCase):
    def test_fast_matches_reference_with_custom_protocol(self):
        from threadpoolctl import threadpool_limits
        from Refinement import Core, speed_core
        from unittest.mock import patch

        # Each family has a target/decoy pair. Component folds cannot split them.
        rng = np.random.default_rng(46)
        parent = np.arange(1600) // 2
        labels = np.arange(len(parent)) % 2
        score = 1 / (1 + np.exp(-rng.normal(labels * 1.5, 1.0)))
        df = pd.DataFrame({
            'label': labels, 'candidate_key': np.arange(len(parent)),
            'piDIA-CLIP.Score': score, 'piDIA-CLIP.Q.Value': 1 - score,
            'parent_family': ['F%d' % v for v in parent],
            'parent_proteins': ['P%d' % (v // 4) for v in parent],
            'parent_index': parent, 'refine_eligible': parent % 9 != 0})
        opts = dict(nfold=4, minimum=12, stratum_minimum=100,
                    grid=[2, 0.25], strength=.35, sibling_threshold=.15, fdr=.05)
        with threadpool_limits(limits=1):
            ref, expected = Core.fit_nested(df, **opts)
            for stock in ('0', '1'):
                with patch.dict('os.environ', PIDIA_FDR_USE_STOCK_SOLVER=stock):
                    actual, meta = speed_core.fit_nested(df, workers=1, **opts)
                pd.testing.assert_frame_equal(ref, actual, check_exact=True)
                self.assertEqual(expected, meta)
                self.assertTrue(Core.audit(actual, df, meta)['passed'])

    def test_fast_support_threshold_and_tied_families(self):
        from Refinement.fast_protein import ProteinSupport
        df = pd.DataFrame(dict(parent_family=list('aabcde'),
                               parent_proteins=['p'] * 5 + [''],
                               parent_index=[1, 1, 2, 3, 4, 5],
                               refine_eligible=[True] * 5 + [False]))
        support = ProteinSupport(df)
        pep = np.array([.01, .02, .01, .03, .04, 1.])
        for threshold in (.005, .01, .04):
            pd.testing.assert_frame_equal(protein_support(df, pep, threshold),
                                          support(df, pep, threshold), check_exact=True)

    def test_mapping_and_cache_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            library = folder / 'library.parquet'
            pd.DataFrame({'Precursor.Id': ['ABC2', 'ABC2', 'DEF3'], 'Stripped.Sequence': ['ABC', 'ABC', 'DEF'],
                          'Protein.Ids': ['P1', 'P1', 'P2'], 'Decoy': [0, 0, 0]}).to_parquet(library, index=False)
            index, info = compact_index(library, folder / 'cache')
            stamp = index.stat().st_mtime_ns
            self.assertEqual(compact_index(library, folder / 'cache')[0].stat().st_mtime_ns, stamp)
            parents = pd.read_parquet(index)
            frame = pd.DataFrame({'Precursor.Id': ['ABC2', 'CBA2', 'DEF3'], 'Precursor.Lib.Index': [0, 0, 1],
                                  'Protein.Ids': ['P1', 'P1', 'P2'], 'Decoy': [0, 1, 0]})
            mapped = attach_parents(frame, parents, 'fixture')
            self.assertEqual(mapped.parent_family.tolist(), ['ABC', 'ABC', 'DEF'])
            wrong = frame.copy(); wrong.loc[0, 'Precursor.Id'] = 'wrong'
            with self.assertRaisesRegex(ValueError, 'target IDs'):
                attach_parents(wrong, parents, 'fixture')
            wrong = frame.copy(); wrong.loc[1, 'Protein.Ids'] = 'DECOY_P1'
            with self.assertRaisesRegex(ValueError, 'protein associations'):
                attach_parents(wrong, parents, 'fixture')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                require_unique(pd.concat([frame, frame.iloc[:1]]), 'fixture')
            clean, rejected = sanitize_report(pd.concat([frame, frame.iloc[:1]]), 'fixture')
            self.assertEqual(len(clean), 2)
            self.assertEqual(len(rejected), 2)  # Entire ambiguous group, never select a winner.

    def test_whole_family_exclusion_and_components(self):
        frame = pd.DataFrame({'parent_index': [0, 0, 1, 2, 3], 'parent_family': ['ALL', 'ALL', 'ALL', 'BBB', 'CCC'],
                              'parent_proteins': ['P1', 'P1', 'P1', 'P1', 'P1;P2'],
                              'refine_eligible': [True, True, True, True, False]})
        support = protein_support(frame, np.array([.001, .7, .003, .008, .0001]))
        self.assertEqual(support.support_n_other.tolist(), [1, 1, 1, 1, 0])
        self.assertEqual(support.support_stratum.tolist(), [1, 1, 1, 1, -1])
        folds, components, _ = protein_folds(frame)
        self.assertEqual(len(set(folds)), 1)  # Shared peptide links both proteins; never split.
        self.assertEqual(len(set(components)), 1)

    def test_q_ties_and_marker_integrity(self):
        p = np.array([.01, .01, .1, .1])
        strict = pep_q(p)
        np.testing.assert_array_equal(strict, ordered_pep_q(p, np.zeros(4)))
        self.assertEqual(strict[2], strict[3])
        self.assertAlmostEqual(strict[2], .055)
        secondary = ordered_pep_q(p, np.array([.1, .2, .1, .2]))
        self.assertLess(secondary[2], strict[2])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'data'; path.write_text('a')
            marker = Path(td) / 'complete.json'
            mark(marker, {'protocol': 'test'}, [path])
            self.assertTrue(completed(marker, {'protocol': 'test'}))
            path.write_text('changed')
            self.assertFalse(completed(marker, {'protocol': 'test'}))

    def test_export_join_does_not_use_native_pep(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            args = Args(ROOT / 'scripts/defaults/model.yaml')
            args.set_config('General', 'out_dir', str(folder), is_save=False)
            scores = pd.DataFrame(dict(label=[1, 0, 1], score=[.9, .8, .7], source_file=['raw'] * 3,
                source_record_id=[0, 1, 2], modified_peptide=['ABC', 'CBA', 'DEF'], charge=[2, 2, 3],
                precursor_id=['ABC2', 'CBA2', 'DEF3'], run=['run'] * 3, candidate_rt=[1.] * 3,
                candidate_rt_start=[0.] * 3, candidate_rt_stop=[2.] * 3, quant_result=[1.] * 3,
                feature_distance=[0.] * 3, cos_similarity=[0.] * 3))
            metadata = pd.DataFrame({'Run': ['run'] * 3, 'Precursor.Id': scores.precursor_id,
                'Precursor.Lib.Index': [0, 0, 1], 'Decoy': [0, 1, 0], 'RT': [1.] * 3,
                'RT.Start': [0.] * 3, 'RT.Stop': [2.] * 3, 'Protein.Ids': ['P1', 'P1', 'P2'],
                'PEP': [.3, .4, .5], 'Q.Value': [.6, .7, .8],
                'parent_index': [0, 0, 1], 'parent_family': ['ABC', 'ABC', 'DEF'],
                'parent_proteins': ['P1', 'P1', 'P2'], 'refine_eligible': [True] * 3})
            path = folder / 'mapped.parquet'; metadata.to_parquet(path, index=False)
            frame, counts, _ = prepare_frame(args, scores, path)
            self.assertEqual(counts[0]['correction_T_over_D'], 2)
            self.assertTrue(frame['piDIA-CLIP.Q.Value'].equals(frame['piDIA-CLIP.Q.Value.TD.Raw']))
            self.assertEqual(set(frame.PEP), {.3, .4, .5})
            metadata['PEP'] = [0.001, 0.999, 0.234]
            metadata['Q.Value'] = [0.99, 0.01, 0.5]
            metadata.to_parquet(path, index=False)
            changed, _, _ = prepare_frame(args, scores, path)
            np.testing.assert_array_equal(frame['piDIA-CLIP.Q.Value'], changed['piDIA-CLIP.Q.Value'])
            metadata.loc[0, 'RT'] = 5.; metadata.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, 'exact validated'):
                prepare_frame(args, scores, path)


if __name__ == '__main__':
    unittest.main(verbosity=2)
