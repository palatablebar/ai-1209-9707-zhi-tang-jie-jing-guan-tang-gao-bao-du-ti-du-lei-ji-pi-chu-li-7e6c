import unittest

from massecuite_grad.brix_mask_align import BrixMaskAligner
from massecuite_grad.crystal_merge_core import CrystalMergeEngine
from massecuite_grad.pan_lot_intake import PanReading
from massecuite_grad.sugar_rule_wal import RuleProfile


def _sample_rows() -> list[PanReading]:
    data = [
        ("PAN-A1", 75.2, 67.5, 1.08, 31.0, -85.0, 0.31, 1.0),
        ("PAN-A2", 76.8, 68.2, 1.12, 33.5, -84.0, 0.54, 1.25),
        ("PAN-B1", 78.1, 69.0, 1.18, 36.2, -82.5, 0.88, 1.5),
        ("PAN-B2", 79.4, 67.0, 1.22, 38.0, -81.8, 1.12, 1.0),
        ("PAN-C1", 77.0, 68.5, 1.14, 34.8, -83.4, 0.63, 1.2),
        ("PAN-C2", 75.9, 68.1, 1.09, 32.1, -84.6, 0.39, 0.8),
    ]
    return [
        PanReading(
            pan_id=pan,
            lot_id=f"LOT-{idx}",
            sample_ts_ms=10_000 + idx * 50,
            brix_raw=brix,
            temp_c=temp,
            supersaturation=sup,
            crystal_pct=cry,
            vacuum_kpa=vac,
            seeding_target=tgt,
            pan_weight=w,
            seq_no=idx,
        )
        for idx, (pan, brix, temp, sup, cry, vac, tgt, w) in enumerate(data)
    ]


class TestCrystalMergeCore(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = RuleProfile(rule_version="pan-seed-v1", revision=1, ridge_lambda="0.02")
        self.aligner = BrixMaskAligner()
        self.merger = CrystalMergeEngine()
        self.rows = _sample_rows()
        self.moments = self.aligner.compute_moments(self.rows, self.rule)

    def test_exact_fraction_merge_invariance_across_shard_orders(self) -> None:
        aligned_a = self.aligner.align_batch(self.rows[:3], self.rule, moments=self.moments)
        aligned_b = self.aligner.align_batch(self.rows[3:], self.rule, moments=self.moments)
        shard_a = self.merger.build_shard(aligned_a, shard_id="sa")
        shard_b = self.merger.build_shard(aligned_b, shard_id="sb")

        merged_ab = self.merger.merge_shards([shard_a, shard_b], merged_id="ab")
        merged_ba = self.merger.merge_shards([shard_b, shard_a], merged_id="ba")
        self.assertEqual(merged_ab.xtx, merged_ba.xtx)
        self.assertEqual(merged_ab.xty, merged_ba.xty)

        sol_ab = self.merger.solve_ridge(merged_ab, self.rule)
        sol_ba = self.merger.solve_ridge(merged_ba, self.rule)
        self.assertEqual(sol_ab.exact_weights, sol_ba.exact_weights)
        self.assertEqual(sol_ab.exact_bias, sol_ba.exact_bias)

    def test_fraction_and_decimal_cross_check_small_gap(self) -> None:
        aligned = self.aligner.align_batch(self.rows, self.rule, moments=self.moments)
        shard = self.merger.build_shard(aligned, shard_id="full")
        sol = self.merger.solve_ridge(shard, self.rule)
        self.assertTrue(sol.solved)
        self.assertLess(sol.fraction_decimal_gap, 1e-12)

    def test_all_padding_shard_returns_unsolved_zero_weights(self) -> None:
        pad = [
            PanReading(
                pan_id="__PAD__",
                lot_id="PAD-0",
                sample_ts_ms=10_000,
                brix_raw=99.0,
                temp_c=140.0,
                supersaturation=9.0,
                crystal_pct=90.0,
                vacuum_kpa=-90.0,
                seeding_target=999.0,
                pan_weight=0.0,
                is_pad=True,
                seq_no=0,
            )
        ]
        aligned = self.aligner.align_batch(pad, self.rule, moments=self.moments)
        shard = self.merger.build_shard(aligned, shard_id="pad")
        sol = self.merger.solve_ridge(shard, self.rule)
        self.assertFalse(sol.solved)
        self.assertEqual(sol.weights, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(sol.bias, 0.0)

    def test_subtract_shard_matches_rebuilt_without_retracted_pan(self) -> None:
        aligned_all = self.aligner.align_batch(self.rows, self.rule, moments=self.moments)
        shard_all = self.merger.build_shard(aligned_all, shard_id="all")

        retracted_rows = [r for r in self.rows if r.pan_id == "PAN-B1"]
        kept_rows = [r for r in self.rows if r.pan_id != "PAN-B1"]
        shard_ret = self.merger.build_shard(
            self.aligner.align_batch(retracted_rows, self.rule, moments=self.moments),
            shard_id="ret",
        )
        shard_kept = self.merger.build_shard(
            self.aligner.align_batch(kept_rows, self.rule, moments=self.moments),
            shard_id="kept",
        )

        subtracted = self.merger.subtract_shard(shard_all, shard_ret)
        self.assertEqual(subtracted.xtx, shard_kept.xtx)
        self.assertEqual(subtracted.xty, shard_kept.xty)
        self.assertEqual(subtracted.pan_ids, shard_kept.pan_ids)

    def test_single_vs_sharded_ridge_solution_identical(self) -> None:
        full_aligned = self.aligner.align_batch(self.rows, self.rule, moments=self.moments)
        full_sol = self.merger.solve_ridge(self.merger.build_shard(full_aligned, shard_id="full"), self.rule)

        single_shards = [
            self.merger.build_shard(
                self.aligner.align_batch([r], self.rule, moments=self.moments),
                shard_id=f"s-{i}",
            )
            for i, r in enumerate(self.rows)
        ]
        merged = self.merger.merge_shards(single_shards, merged_id="from-singles")
        single_sol = self.merger.solve_ridge(merged, self.rule)
        self.assertEqual(full_sol.exact_weights, single_sol.exact_weights)
        self.assertEqual(full_sol.exact_bias, single_sol.exact_bias)

    def test_mismatched_rule_version_merge_raises(self) -> None:
        rule_v2 = RuleProfile(rule_version="pan-seed-v2", revision=2)
        s1 = self.merger.empty_shard("s1", "pan-seed-v1")
        s2 = self.merger.empty_shard("s2", "pan-seed-v2")
        with self.assertRaises(ValueError):
            self.merger.merge_shards([s1, s2])
        with self.assertRaises(ValueError):
            self.merger.solve_ridge(s1, rule_v2)


if __name__ == "__main__":
    unittest.main()
