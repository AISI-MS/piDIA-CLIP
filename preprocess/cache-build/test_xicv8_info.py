"""v3.3 annotation and cache input checks."""
import copy
import unittest

import pyarrow as pa

import xicv8_info as xi


def example():
    return dict(peptide="PEPTIDE", pre_mz=[400., 401.], frag_mz=[200., 300., 400.],
                frag_type=["b", "y", None], frag_charge=[1, 2, None],
                frag_series_number=[2, 4, None], frag_loss_type=["noloss", "H2O", None])


class TestXICv8(unittest.TestCase):
    def test_alignment_padding_and_source_unchanged(self):
        data = example()
        before = copy.deepcopy(data)
        row = xi.record(data, 4)
        self.assertEqual(data, before)
        self.assertEqual(row["fragment_valid"], [True, True, True, False])
        self.assertEqual(row["fragment_type_id"], [1, 2, 0, 0])
        self.assertEqual(row["fragment_length"], [2, 4, 0, 0])
        self.assertEqual(row["fragment_annotation_valid"], [True, True, False, False])
        self.assertEqual(row["fragment_charge"], [1, 2, None, None])

    def test_truncation_and_duplicate_transitions(self):
        data = example()
        data["frag_mz"][1] = data["frag_mz"][0]
        row = xi.record(data, 2)
        self.assertEqual(row["fragment_type_id"], [1, 2])
        self.assertEqual(row["fragment_length"], [2, 4])

    def test_null_annotation(self):
        data = example()
        for source, dtype in xi.RAW_ANNOTATIONS.values():
            data[source] = None
        row = xi.record(data, 4)
        self.assertEqual(row["fragment_charge"], [None] * 4)
        self.assertEqual(row["fragment_annotation_valid"], [False] * 4)

    def test_unknown_type_and_out_of_range_length(self):
        data = example()
        data.update(frag_type=["?", "y", "b"], frag_series_number=[2, 7, 0])
        row = xi.record(data, 4)
        self.assertEqual(row["fragment_annotation_valid"], [False] * 4)
        self.assertEqual(row["fragment_length"], [0] * 4)

    def test_malformed_annotation_rejected(self):
        for charges in ([1], [1.5, 2, None]):
            with self.subTest(charges=charges), self.assertRaises(ValueError):
                xi.record(dict(example(), frag_charge=charges), 4)

    def test_old_schema_rejected(self):
        with self.assertRaises(ValueError):
            xi.check_input(pa.schema([]))


if __name__ == "__main__":
    unittest.main()
