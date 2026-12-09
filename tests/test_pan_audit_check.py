import unittest

from massecuite_grad.brix_replay_bench import BrixReplayVerifier
from massecuite_grad.pan_audit_check import PanCalibrationWorkbench
from massecuite_grad.sugar_rule_wal import SugarRuleLedger, WalRevisionConflictError


class TestPanAuditCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = BrixReplayVerifier()
        self.ledger = SugarRuleLedger(":memory:")
        self.wb = PanCalibrationWorkbench(self.ledger)

    def tearDown(self) -> None:
        self.wb.close()

    def test_end_to_end_pipeline_quarantines_falsegrain_and_logs_audit(self) -> None:
        records = self.verifier.generate_synthetic_lot(
            item_count=30,
            seed=11,
            include_faults=True,
            include_falsegrain=True,
        )
        base_ts = 1_700_000_000_000
        outcome = self.wb.submit_pan_batch(
            batch_id="WB-01",
            raw_records=records,
            window_start_ms=base_ts,
            window_end_ms=base_ts + 30 * 120 + 1000,
            batch_size=8,
        )
        self.assertTrue(outcome.step_applied)
        self.assertIn("PAN-FG", outcome.reconciliation.quarantined_pans)
        audits = self.ledger.list_audit_records()
        self.assertEqual(len(audits), 1)
        self.assertEqual(audits[0].batch_id, "WB-01")

    def test_pre_post_reconciliation_captures_pad_and_fault_counts(self) -> None:
        records = self.verifier.generate_synthetic_lot(item_count=20, seed=12, include_faults=True)
        base_ts = 1_700_000_000_000
        outcome = self.wb.submit_pan_batch(
            batch_id="WB-02",
            raw_records=records,
            window_start_ms=base_ts,
            window_end_ms=base_ts + 20 * 120 + 1000,
            batch_size=7,
            pad_to_full=True,
        )
        rec = outcome.reconciliation
        self.assertGreater(rec.pad_slots_masked, 0)
        self.assertGreaterEqual(rec.fault_slots_isolated, 2)
        self.assertGreaterEqual(rec.rejected_window_records, 1)
        self.assertGreater(rec.weight_l2_delta, 0.0)

    def test_rollback_audit_records_frozen_batches_and_retracted_pans(self) -> None:
        records = self.verifier.generate_synthetic_lot(item_count=20, seed=13)
        base_ts = 1_700_000_000_000
        self.wb.submit_pan_batch(
            batch_id="WB-V1",
            raw_records=records,
            window_start_ms=base_ts,
            window_end_ms=base_ts + 20 * 120 + 1000,
        )
        v2 = self.ledger.publish_rule_version("pan-seed-v2", base_lr=0.12)
        self.wb.submit_pan_batch(
            batch_id="WB-V2",
            raw_records=records,
            window_start_ms=base_ts,
            window_end_ms=base_ts + 20 * 120 + 1000,
            expected_revision=v2.revision,
        )
        rb = self.wb.rollback_policy(
            target_version="pan-seed-v1",
            retract_pans=("PAN-C1",),
            reason="false_grain_retraction",
        )
        self.assertEqual(rb.restored_version, "pan-seed-v1")
        self.assertIn("WB-V2", rb.frozen_batches)
        self.assertEqual(rb.retracted_pans, ("PAN-C1",))
        audits = self.ledger.list_audit_records()
        self.assertEqual(audits[0].action, "policy_rollback")

    def test_retracted_pan_isolated_on_subsequent_batch_submission(self) -> None:
        records = self.verifier.generate_synthetic_lot(item_count=25, seed=14)
        base_ts = 1_700_000_000_000
        self.wb.rollback_policy(target_version="pan-seed-v1", retract_pans=("PAN-B1",), reason="bad_sensor")
        out = self.wb.submit_pan_batch(
            batch_id="WB-AFTER-RET",
            raw_records=records,
            window_start_ms=base_ts,
            window_end_ms=base_ts + 25 * 120 + 1000,
        )
        self.assertIn("PAN-B1", out.reconciliation.retracted_pans)
        self.assertGreater(out.reconciliation.retracted_slots_isolated, 0)

    def test_micro_vs_full_parity_diff_near_zero_in_workbench(self) -> None:
        records = self.verifier.generate_synthetic_lot(item_count=24, seed=15)
        base_ts = 1_700_000_000_000
        out = self.wb.submit_pan_batch(
            batch_id="WB-PARITY",
            raw_records=records,
            window_start_ms=base_ts,
            window_end_ms=base_ts + 24 * 120 + 1000,
            batch_size=5,
        )
        self.assertLess(out.reconciliation.max_parity_diff, 1e-10)
        self.assertLess(out.reconciliation.fraction_decimal_gap, 1e-10)

    def test_stale_expected_revision_rejected_before_wal_write(self) -> None:
        records = self.verifier.generate_synthetic_lot(item_count=16, seed=16)
        base_ts = 1_700_000_000_000
        with self.assertRaises(WalRevisionConflictError):
            self.wb.submit_pan_batch(
                batch_id="WB-STALE-REV",
                raw_records=records,
                window_start_ms=base_ts,
                window_end_ms=base_ts + 16 * 120 + 1000,
                expected_revision=99,
            )


if __name__ == "__main__":
    unittest.main()
