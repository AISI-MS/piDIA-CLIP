import copy
import unittest
import numpy as np
from raw_support import (normalize_raw_record, build_raw_support, build_model_record, inference_adapter,
                         process_raw_record, ppm_moments, RejectRecord)


def contract():
    return dict(version="xicv8-rawsupport-v1", rt_dim=12,
                scan_identity_extra_fields={"pre": [], "frag": []},
                intensity=dict(smooth=True, sigma=.5), float32=dict(rtol=1e-6, atol=1e-6),
                cross_level=dict(enabled=True, tau_seconds=1.))


def raw():
    return dict(project_id="test", file_id="run", _source_file="run.pos.parquet", _source_record_id=0,
                pre_mz=[500], frag_mz=[100, 200], pre_RT=[0., 1.], frag_RT=[.1, 1.1],
                pre_chrom=[[1., 2.]], frag_chrom=[[1., 0.], [0., 2.]],
                pre_ppm=[[10., -10.]], frag_ppm=[[0., 0.], [0., 3.]],
                pre_match_valid=[[True, True]], frag_match_valid=[[True, False], [False, True]],
                pre_scan_id=[1, 2], frag_scan_id=[3, 4], ms1_pair_valid=[True, True],
                ms1_pairing="previous", ms1_ms2_delta_rt_sec=[.1, .1],
                frag_isolation_lower_mz=[400., 400.], frag_isolation_upper_mz=[425., 425.])


def result(r=None, cfg=None):
    r = raw() if r is None else r
    cfg = contract() if cfg is None else cfg
    return process_raw_record(r, cfg)[0]


class RawSemantics(unittest.TestCase):
    def test_nested_fixed_list_sliced_shuffle(self):
        import pyarrow as pa
        from raw_support_cache import safe_take
        dtype = pa.list_(pa.list_(pa.int32(), 12), 4)
        values = [np.full((4, 12), i).tolist() for i in range(53)]
        table = pa.table({"counts": pa.array(values, type=dtype), "streams": pa.array([[dict(x=v)] for v in values],
                         type=pa.list_(pa.struct([("x", dtype)])))})
        sliced = table.slice(20, 22)
        order = np.random.default_rng(1).permutation(22)
        want = [sliced.to_pylist()[i] for i in order]
        self.assertEqual(safe_take(sliced, order).to_pylist(), want)

    def test_real_zero_unmatched_unknown_and_nonfinite_ppm(self):
        r = raw()
        r["frag_chrom"] = [[0., 0.], [1., 0.]]
        r["frag_match_valid"] = [[True, False], [True, None]]
        r["frag_ppm"] = [[0., 0.], [float("nan"), 0.]]
        out = result(r)
        self.assertEqual(out["fragment_ppm_count"].sum(1)[:2].tolist(), [1, 0])
        self.assertEqual(out["fragment_known_count"].sum(1)[:2].tolist(), [2, 1])
        self.assertTrue(out["fragment_valid"][0])
        self.assertFalse(out["fragment_raw_has_signal"][0])
        self.assertTrue(out["fragment_has_match"][0])

    def test_signed_moments_and_std_valid(self):
        m = ppm_moments(np.array([2, 1, 0]), np.array([0., 0., 0.]), np.array([20., 0., 0.]), np.array([200., 0., 0.]))
        np.testing.assert_array_equal(m["ppm_mean"], [0, 0, 0])
        np.testing.assert_array_equal(m["ppm_abs_mean"], [10, 0, 0])
        np.testing.assert_array_equal(m["ppm_std"], [10, 0, 0])
        np.testing.assert_array_equal(m["ppm_valid"], [True, True, False])
        np.testing.assert_array_equal(m["ppm_std_valid"], [True, False, False])

    def test_invalid_ms1_does_not_expand_grid(self):
        r = raw()
        r["pre_RT"][0], r["ms1_pair_valid"][0] = -999., False
        out = result(r)
        self.assertEqual(out["precursor_RT"][0], .1)
        self.assertEqual(out["precursor_acq_count"].sum(), 1)

    def test_ms1_missing_preserves_slot(self):
        r = raw()
        for key in ("pre_RT", "pre_scan_id", "ms1_pair_valid"):
            r[key] = []
        for key in ("pre_chrom", "pre_ppm", "pre_match_valid"):
            r[key] = [[]]
        out = result(r)
        self.assertTrue(out["precursor_valid"][0])
        self.assertFalse(out["precursor_chrom"].any())
        self.assertFalse(out["precursor_context_known"])
        self.assertFalse(out["precursor_independent_count_valid"])
        self.assertFalse(out["cross_level_valid"])

    def test_both_missing_rejected(self):
        r = raw()
        r["pre_RT"] = [None, None]
        r["frag_RT"] = [None, None]
        with self.assertRaisesRegex(RejectRecord, "Neither"):
            result(r)

    def test_null_ms1_layer_and_null_ppm_measurements(self):
        r = raw()
        for key in ("pre_RT", "pre_chrom", "pre_ppm", "pre_match_valid", "pre_scan_id", "ms1_pair_valid"):
            r[key] = None
        r["frag_ppm"] = None
        out = result(r)
        self.assertTrue(out["precursor_valid"][0])
        self.assertFalse(out["precursor_acq_count"].any())
        self.assertTrue(out["fragment_hit_count"].any())
        self.assertFalse(out["fragment_ppm_count"].any())

    def test_negative_intensity_rejected(self):
        r = raw()
        r["frag_chrom"][0][0] = -1
        with self.assertRaisesRegex(RejectRecord, "negative"):
            result(r)

    def test_duplicate_ms1_and_cap(self):
        r = raw()
        r.update(pre_RT=[0., 0.], pre_scan_id=[1, 1], pre_chrom=[[1., 1.]], pre_ppm=[[3., 3.]],
                 ms1_ms2_delta_rt_sec=[.1, 1.1])
        out = result(r)
        self.assertEqual(out["precursor_acq_count"].sum(), 1)
        self.assertLessEqual(sum(s["effective_weight_sum"] for s in out["cross_level_streams"]), 1.)
        r["pre_chrom"][0][1] = 2.
        with self.assertRaisesRegex(RejectRecord, "pre"):
            result(r)

    def test_same_bin_is_not_cohit(self):
        r = raw()
        canonical, _ = normalize_raw_record(r, contract())
        support = build_raw_support(canonical, np.linspace(0, 100, 12), contract())
        self.assertEqual(support["levels"]["frag"]["hit_count"][:2, 0].tolist(), [1, 1])
        self.assertEqual(support["levels"]["frag"]["streams"][0]["raw_cohit_count"][0, 1], 0)

    def test_unknown_identity_not_deduped_by_time(self):
        r = raw()
        r["frag_scan_id"] = [None, None]
        r["frag_RT"] = [.1, .1]
        out = result(r)
        self.assertFalse(out["fragment_independent_count_valid"])
        self.assertEqual(out["fragment_acq_count"].sum(1)[0], 2)
        self.assertFalse(out["cross_level_valid"])

    def test_invalid_window_is_unknown(self):
        r = raw()
        r["frag_isolation_lower_mz"] = [500., 500.]
        out = result(r)
        self.assertFalse(out["fragment_context_known"])
        self.assertFalse(out["fragment_streams"][0]["pair_acq_count"].any())
        self.assertFalse(out["cross_level_valid"])

    def test_multicontext_cadence_disabled(self):
        r = raw()
        r["frag_isolation_lower_mz"][1] = 410.
        out = result(r)
        self.assertEqual(out["fragment_n_contexts"], 2)
        self.assertFalse(out["fragment_cadence_valid"])
        self.assertFalse(out["fragment_shape_context_valid"])
        self.assertEqual(len(out["fragment_streams"]), 2)

    def test_zero_span_single_bin(self):
        r = raw()
        r["pre_RT"] = r["frag_RT"] = [1., 1.]
        r["ms1_ms2_delta_rt_sec"] = [0., 0.]
        out = result(r)
        self.assertEqual(np.flatnonzero(out["fragment_acq_count"][0]).tolist(), [6])
        self.assertNotIn("fragment_span_valid", out)
        self.assertFalse(out["fragment_cadence_valid"])
        self.assertFalse(out["fragment_shape_context_valid"])

    def test_smoothing_does_not_change_support(self):
        a = result()
        cfg = contract()
        cfg["intensity"]["sigma"] = 2.
        b = result(cfg=cfg)
        for p in ("precursor", "fragment"):
            for name in ("acq_count", "known_count", "hit_count", "ppm_count", "ppm_sum", "ppm_abs_sum", "ppm_sq_sum"):
                np.testing.assert_array_equal(a[p+"_"+name], b[p+"_"+name])
        self.assertFalse(np.array_equal(a["fragment_chrom"], b["fragment_chrom"]))

    def test_grid_change_preserves_totals(self):
        c, _ = normalize_raw_record(raw(), contract())
        a = build_raw_support(c, c["grid"], contract())
        b = build_raw_support(c, np.linspace(0, 100, 12), contract())
        for p in ("pre", "frag"):
            for key in ("acq_count", "known_count", "hit_count", "ppm_count", "ppm_sum", "ppm_abs_sum", "ppm_sq_sum"):
                np.testing.assert_allclose(a["levels"][p][key].sum(1), b["levels"][p][key].sum(1))
        with self.assertRaisesRegex(ValueError, "outside"):
            build_raw_support(c, np.linspace(0, .2, 12), contract())

    def test_inference_and_cache_entry_exact(self):
        a = result()
        b = inference_adapter(raw(), contract())
        for p in ("precursor", "fragment"):
            for name in ("chrom", "acq_count", "known_count", "hit_count", "ppm_count", "ppm_sum", "time_coverage"):
                np.testing.assert_array_equal(a[p+"_"+name], b[p+"_"+name])


if __name__ == "__main__":
    unittest.main()
