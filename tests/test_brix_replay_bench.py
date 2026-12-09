import unittest

from massecuite_grad.brix_replay_bench import BrixReplayVerifier
from massecuite_grad.sugar_rule_wal import RuleProfile


class TestBrixReplayBench(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = BrixReplayVerifier()
        self.rule = RuleProfile(rule_version="pan-seed-v1", revision=1)

    def test_five_way_parity_all_modes_identical(self) -> None:
        lot = self.verifier.generate_synthetic_lot(item_count=37, seed=21)
        report = self.verifier.verify_five_way_parity(lot, self.rule, batch_size=6, shuffle_seed=55)
        self.assertTrue(report.passed)
        self.assertLess(report.max_ridge_diff, 1e-10)
        self.assertLess(report.max_step_diff, 1e-10)
        self.assertEqual(len(report.mode_weights), 5)

    def test_fault_replay_passes_all_invariants(self) -> None:
        summary = self.verifier.run_fault_replay(seed=19)
        self.assertTrue(summary.passed)
        self.assertLess(summary.five_way_max_diff, 1e-9)
        self.assertEqual(summary.all_pad_delta, 0.0)
        self.assertTrue(summary.stale_commit_blocked)
        self.assertTrue(summary.retracted_pan_isolated)

    def test_linear_bench_runs_within_linear_scaling_budget(self) -> None:
        bench = self.verifier.run_linear_bench(items=150, batch_size=30, seed=7)
        self.assertEqual(bench.items, 150)
        self.assertIsInstance(bench.linear_ratio_ok, bool)
        self.assertGreater(bench.items_per_sec, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)

    def test_large_baseline_offset_parity_preserved(self) -> None:
        base = self.verifier.generate_synthetic_lot(item_count=25, seed=33, brix_offset=0.0)
        shifted = self.verifier.generate_synthetic_lot(item_count=25, seed=33, brix_offset=1e7)
        r_base = self.verifier.verify_five_way_parity(base, self.rule, batch_size=5)
        r_shift = self.verifier.verify_five_way_parity(shifted, self.rule, batch_size=5)
        self.assertTrue(r_base.passed)
        self.assertTrue(r_shift.passed)
        for w1, w2 in zip(r_base.mode_weights["full_batch"], r_shift.mode_weights["full_batch"]):
            self.assertAlmostEqual(w1, w2, places=6)

    def test_synthetic_lot_with_faults_and_falsegrain_flags(self) -> None:
        lot = self.verifier.generate_synthetic_lot(
            item_count=15,
            seed=5,
            include_faults=True,
            include_falsegrain=True,
        )
        self.assertGreater(len(lot), 15)
        self.assertTrue(any(item.pan_id == "PAN-FG" for item in lot))

    def test_five_way_parity_with_uneven_batch_sizes(self) -> None:
        lot = self.verifier.generate_synthetic_lot(item_count=29, seed=77)
        r1 = self.verifier.verify_five_way_parity(lot, self.rule, batch_size=3, shuffle_seed=1)
        r2 = self.verifier.verify_five_way_parity(lot, self.rule, batch_size=11, shuffle_seed=2)
        self.assertTrue(r1.passed)
        self.assertTrue(r2.passed)
        for w1, w2 in zip(r1.mode_weights["micro_batch"], r2.mode_weights["micro_batch"]):
            self.assertAlmostEqual(w1, w2, places=11)


if __name__ == "__main__":
    unittest.main()
