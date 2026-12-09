import unittest

from massecuite_grad.brix_replay_bench import BrixReplayVerifier


class TestRecoveryPressureBench(unittest.TestCase):
    def test_recovery_within_original_time_and_memory_envelope(self) -> None:
        verifier = BrixReplayVerifier()
        report = verifier.run_recovery_pressure_benchmark(
            batches=8, items_per_batch=40,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.blocked_batches, ())
        self.assertLessEqual(report.recovery_elapsed_ms, report.original_elapsed_ms)
        self.assertLessEqual(report.recovery_peak_kb, report.original_peak_kb)
        self.assertEqual(report.replay_reference_max_diff, 0.0)

    def test_recovery_replay_scenario_passes_with_tainted_and_clean_batches(self) -> None:
        verifier = BrixReplayVerifier()
        report = verifier.run_pan_retraction_recovery(
            seed=201, batches=5, items_per_batch=22,
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.stale_epoch_blocked)
        self.assertEqual(report.blocked_batches, ())
        self.assertTrue(all(d <= 1e-9 for d in report.segment_max_diffs))
        self.assertLessEqual(report.reference_max_diff, 1e-9)


if __name__ == "__main__":
    unittest.main()
