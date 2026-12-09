import unittest

from massecuite_grad.brix_mask_align import BrixMaskAligner
from massecuite_grad.crystal_merge_core import CrystalMergeEngine
from massecuite_grad.falsegrain_gate import FalseGrainGate
from massecuite_grad.pan_lot_intake import PanReading
from massecuite_grad.sugar_rule_wal import (
    FrozenVersionError,
    RuleProfile,
    SugarRuleLedger,
    WalRevisionConflictError,
)
from massecuite_grad.syrup_grad_sched import SeedingWeightState


class TestFalseGrainGate(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = RuleProfile(rule_version="pan-seed-v1", revision=1, falsegrain_z_limit=3.5, tail_soft_z=2.0)
        self.aligner = BrixMaskAligner()
        self.merger = CrystalMergeEngine()
        self.gate = FalseGrainGate(self.merger)

    def _build_mixed_rows(self) -> list[PanReading]:
        rows: list[PanReading] = []
        normal = [
            ("PAN-A1", 75.5, 1.10, 32.0, -85.0, 0.2),
            ("PAN-A1", 76.2, 1.12, 33.0, -84.5, 0.3),
            ("PAN-A2", 77.0, 1.14, 34.5, -83.8, 0.45),
            ("PAN-A2", 77.8, 1.16, 35.8, -83.2, 0.6),
            ("PAN-B1", 78.3, 1.17, 36.2, -82.9, 0.72),
            ("PAN-B1", 78.9, 1.19, 37.0, -82.5, 0.85),
            ("PAN-TAIL", 77.5, 1.15, 35.0, -83.5, 1.12),
            ("PAN-FG", 77.2, 1.14, 34.8, -83.7, 22.0),
        ]
        for idx, (pan, brix, sup, cry, vac, tgt) in enumerate(normal):
            rows.append(
                PanReading(
                    pan_id=pan,
                    lot_id="LOT-FG",
                    sample_ts_ms=10_000 + idx * 100,
                    brix_raw=brix,
                    temp_c=68.0,
                    supersaturation=sup,
                    crystal_pct=cry,
                    vacuum_kpa=vac,
                    seeding_target=tgt,
                    pan_weight=1.0,
                    seq_no=idx,
                )
            )
        return rows

    def test_falsegrain_outlier_pan_quarantined_while_tail_downweighted(self) -> None:
        rows = self._build_mixed_rows()
        moments = self.aligner.compute_moments(rows, self.rule)
        aligned = self.aligner.align_batch(rows, self.rule, moments=moments)
        baseline = self.merger.solve_ridge(self.merger.build_shard(aligned, shard_id="base"), self.rule)

        decision = self.gate.screen_pan_shards(aligned.slots, baseline, self.rule)
        self.assertIn("PAN-FG", decision.quarantined_pans)
        self.assertEqual(decision.weight_multipliers["PAN-FG"], 0.0)
        self.assertIn("PAN-A1", decision.accepted_pans)
        for pan in decision.downweighted_pans:
            self.assertGreater(decision.weight_multipliers[pan], 0.0)
            self.assertLess(decision.weight_multipliers[pan], 1.0)

    def test_retracted_pan_forced_to_zero_multiplier(self) -> None:
        rows = self._build_mixed_rows()
        aligned = self.aligner.align_batch(rows, self.rule)
        baseline = self.merger.solve_ridge(self.merger.build_shard(aligned, shard_id="base"), self.rule)
        decision = self.gate.screen_pan_shards(aligned.slots, baseline, self.rule, retracted_pans=("PAN-B1",))
        self.assertIn("PAN-B1", decision.retracted_pans)
        self.assertEqual(decision.weight_multipliers["PAN-B1"], 0.0)

    def test_commit_guard_blocks_stale_rule_version(self) -> None:
        ledger = SugarRuleLedger(":memory:")
        try:
            ledger.publish_rule_version("pan-seed-v2")
            state = ledger.get_active_state()
            stale_ws = SeedingWeightState("pan-seed-v1", 1, 0, (0.0, 0.0, 0.0, 0.0), 0.0)
            with self.assertRaises(FrozenVersionError):
                self.gate.verify_commit_guard(
                    rule_version="pan-seed-v1",
                    expected_revision=state.active_rule.revision,
                    weight_state=stale_ws,
                    ledger_state=state,
                )
        finally:
            ledger.close()

    def test_commit_guard_blocks_revision_conflict(self) -> None:
        ledger = SugarRuleLedger(":memory:")
        try:
            state = ledger.get_active_state()
            ws = SeedingWeightState("pan-seed-v1", 1, 0, (0.0, 0.0, 0.0, 0.0), 0.0)
            with self.assertRaises(WalRevisionConflictError):
                self.gate.verify_commit_guard(
                    rule_version="pan-seed-v1",
                    expected_revision=999,
                    weight_state=ws,
                    ledger_state=state,
                )
        finally:
            ledger.close()

    def test_cross_batch_parity_passes_within_tolerance(self) -> None:
        rep = self.gate.check_cross_batch_parity(
            reference_weights=(0.1, 0.2, -0.3, 0.4),
            candidate_weights=(0.1 + 1e-11, 0.2, -0.3, 0.4 - 1e-11),
            reference_bias=0.05,
            candidate_bias=0.05,
        )
        self.assertTrue(rep.passed)
        self.assertLess(rep.max_abs_diff, 1e-9)

    def test_cross_batch_parity_flags_divergent_weights(self) -> None:
        rep = self.gate.check_cross_batch_parity(
            reference_weights=(0.1, 0.2, -0.3, 0.4),
            candidate_weights=(0.15, 0.2, -0.3, 0.4),
            reference_bias=0.05,
            candidate_bias=0.05,
        )
        self.assertFalse(rep.passed)
        self.assertAlmostEqual(rep.max_abs_diff, 0.05, places=10)


if __name__ == "__main__":
    unittest.main()
