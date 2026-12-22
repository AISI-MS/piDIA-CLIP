"""Regression coverage for the compact storage boundary (no training)."""
import unittest
from pathlib import Path
import numpy as np
import pyarrow as pa
from Args import Args
from cache_builder import CacheBuilder
from raw_support import SPLIT_SALT, VERSION, contract_from_args, process_raw_record
from raw_support_schema import (schema, validate_read_schema, REMOVED_COLUMNS,
                                REMOVED_STREAM_FIELDS, STORAGE_LAYOUT)
from test_raw_support import raw, contract
from intensity_info import intensity_record
import xicv8_info


CACHE_CONFIG = Path(__file__).resolve().parent / "configs" / "cache-build.yaml"


class CompactStorage(unittest.TestCase):
    def test_implicit_preprocessing_settings_match_v33(self):
        args = Args(CACHE_CONFIG)
        baseline = contract_from_args(args)
        self.assertEqual(CacheBuilder(args).salt, SPLIT_SALT)
        args.config['XICv8'] = {'enabled': True}
        args.config['RawSupport'].update(enabled=True, version=VERSION)
        args.config['Database'].update(fragment_library_intensity=True, split_salt=SPLIT_SALT)
        self.assertEqual(contract_from_args(args), baseline)

    def test_incompatible_settings_rejected(self):
        for section, key, value in [('RawSupport', 'enabled', False),
                                    ('RawSupport', 'version', 'other'),
                                    ('XICv8', 'enabled', False),
                                    ('Database', 'fragment_library_intensity', False)]:
            with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                args = Args(CACHE_CONFIG)
                args.set_config(section, key, value, is_save=False)
                contract_from_args(args)

    def test_exact_column_removal_and_metadata_validation(self):
        old, new = schema(contract(), compact=False), schema(contract())
        self.assertEqual((len(old), len(new)), (88, 63))
        self.assertEqual(set(old.names) - set(new.names), REMOVED_COLUMNS)
        self.assertEqual(len(REMOVED_COLUMNS), 25)
        removed = 0
        for parent, fields in REMOVED_STREAM_FIELDS.items():
            before = {f.name for f in old.field(parent).type.value_type}
            after = {f.name for f in new.field(parent).type.value_type}
            self.assertEqual(before - after, set(fields))
            removed += len(fields)
        self.assertEqual(removed, 36)
        self.assertEqual(validate_read_schema(new, contract()), STORAGE_LAYOUT)
        self.assertEqual(validate_read_schema(old, contract()), 'legacy-full')
        with self.assertRaises(ValueError):
            validate_read_schema(new.remove_metadata(), contract())
        with self.assertRaises(ValueError):
            validate_read_schema(new.remove(new.get_field_index('fragment_ppm_count')), contract())
        with self.assertRaises(ValueError):
            validate_read_schema(new.append(pa.field('unexpected', pa.int32())), contract())

    def test_removed_statistics_are_not_materialized(self):
        row, _ = process_raw_record(raw(), contract())
        self.assertFalse(REMOVED_COLUMNS.intersection(row))
        for parent, removed in REMOVED_STREAM_FIELDS.items():
            self.assertTrue(row[parent])
            for stream in row[parent]:
                self.assertFalse(set(removed).intersection(stream))
        self.assertTrue(row['precursor_shape_context_valid'])
        self.assertTrue(row['fragment_shape_context_valid'])

    def test_unused_source_annotations_are_not_required(self):
        data = dict(peptide='PEPTIDE', pre_mz=[500], frag_mz=[100, 200],
                    frag_type=['y', 'b'], frag_series_number=[2, 3],
                    frag_charge=[1, 1], frag_loss_type=['none', None])
        row = xicv8_info.record(data, 12)
        self.assertFalse(REMOVED_COLUMNS.intersection(row))
        self.assertEqual(row['fragment_type_id'][:2], [2, 1])
        self.assertEqual(row['fragment_length'][:2], [2, 3])
        self.assertEqual(row['fragment_annotation_valid'][:3], [True, True, False])

    def test_library_alignment_and_nulls_unchanged(self):
        for values in ([.5, np.nan, 1.], None):
            old = intensity_record([100, 200, 0], values, 2)
            new = intensity_record([100, 200, 0], values, 2, compact=True)
            self.assertEqual(new, {k: old[k] for k in new})
            self.assertEqual(set(new), {'fragment_lib_intensity', 'fragment_lib_intensity_valid'})


if __name__ == '__main__':
    unittest.main()
