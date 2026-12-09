import math
import unittest

from massecuite_grad.brix_mask_align import BrixMaskAligner
from massecuite_grad.crystal_merge_core import CrystalMergeEngine
from massecuite_grad.pan_lot_intake import PanReading
from massecuite_grad.sugar_rule_wal import RuleProfile
from massecuite_grad.syrup_grad_sched import SeedingWeightState, SyrupGradScheduler


def _rows() -> list[PanReading]:
    return [
        PanReading(
            pan_id=f"PAN-{(idx % 3) + 1}",
            lot_id="LOT-G1",
            sample_ts_ms=10_000 + idx * 100,
            brix_raw=75.0 + idx * 0.6,
            temp_c=67.0 + (idx % 3) * 0.5,
            supersaturation=1.08 + idx * 0.02,
            crystal_pct=31.0 + idx * 0.9,
            vacuum_kpa=-85.0 + idx * 0.4,
            seeding_target=0.25 + idx * 0.14,
            pan_weight=1.0 + (idx % 2) * 0.5,
            seq_no=idx,
        )
        for idx in range(7)
    ]


class TestSyrupGradSched(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = RuleProfile(rule_version="pan-seed-v1", revision=1, base_lr=0.1, max_grad_norm=2.5)
        self.aligner = BrixMaskAligner()
        self.merger = CrystalMergeEngine()
        self.sched = SyrupGradScheduler()
        self.rows = _rows()
        self.moments = self.aligner.compute_moments(self.rows, self.rule)

    def test_unnormalized_micro_batch_matches_full_batch_step(self) -> None:
        init = self.sched.initial_state(self.rule)
        full_shard = self.merger.build_shard(
            self.aligner.align_batch(self.rows, self.rule, moments=self.moments),
            shard_id="full",
        )
        full_next, _ = self.sched.step_via_shards([full_shard], init, self.rule)

        micro_shards = [
            self.merger.build_shard(
                self.aligner.align_batch(self.rows[i : i + 2], self.rule, moments=self.moments),
                shard_id=f"m-{i}",
            )
            for i in range(0, len(self.rows), 2)
        ]
        micro_next, _ = self.sched.step_via_shards(micro_shards, init, self.rule)

        for a, b in zip(full_next.weights, micro_next.weights):
            self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(full_next.bias, micro_next.bias, places=12)

    def test_all_padding_chunk_produces_zero_weight_update(self) -> None:
        init = SeedingWeightState(
            rule_version="pan-seed-v1",
            revision=1,
            step_index=3,
            weights=(0.4, -0.2, 0.1, 0.3),
            bias=0.5,
        )
        pad_shard = self.merger.empty_shard("pad-only", "pan-seed-v1")
        next_st, receipt = self.sched.step_via_shards([pad_shard], init, self.rule)
        self.assertFalse(receipt.applied)
        self.assertEqual(next_st, init)

    def test_gradient_norm_clipping_bounds_step_magnitude(self) -> None:
        tight_rule = RuleProfile(rule_version="pan-seed-v1", revision=1, base_lr=0.5, max_grad_norm=0.25)
        init = SeedingWeightState(
            rule_version="pan-seed-v1",
            revision=1,
            step_index=0,
            weights=(4.0, -4.0, 3.0, -3.0),
            bias=2.0,
        )
        shard = self.merger.build_shard(
            self.aligner.align_batch(self.rows, tight_rule, moments=self.moments),
            shard_id="clip",
        )
        next_st, receipt = self.sched.step_via_shards([shard], init, tight_rule)
        self.assertTrue(receipt.clipped)
        step_delta = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(init.weights, next_st.weights))
            + (init.bias - next_st.bias) ** 2
        )
        self.assertAlmostEqual(step_delta, 0.5 * 0.25, places=10)

    def test_versioned_learning_rate_decay_schedule(self) -> None:
        shard = self.merger.build_shard(
            self.aligner.align_batch(self.rows, self.rule, moments=self.moments),
            shard_id="decay",
        )
        st0 = self.sched.initial_state(self.rule)
        st1, rec1 = self.sched.step_via_shards([shard], st0, self.rule)
        _, rec2 = self.sched.step_via_shards([shard], st1, self.rule)
        self.assertGreater(rec1.lr_used, rec2.lr_used)
        self.assertAlmostEqual(rec2.lr_used, self.rule.base_lr / (1.0 + self.rule.lr_decay), places=12)

    def test_stale_rule_version_state_rejected(self) -> None:
        shard = self.merger.empty_shard("s", "pan-seed-v2")
        stale_state = self.sched.initial_state(self.rule)
        with self.assertRaises(ValueError):
            self.sched.accumulate_unnormalized_gradient(shard, stale_state, self.rule)

    def test_zero_weight_shard_produces_zero_grad_sum(self) -> None:
        empty = self.merger.empty_shard("zero", "pan-seed-v1")
        chunk = self.sched.accumulate_unnormalized_gradient(empty, self.sched.initial_state(self.rule), self.rule)
        self.assertEqual(chunk.total_weight, 0)
        self.assertEqual(all(v == 0 for v in chunk.grad_sum_w), True)
        self.assertEqual(chunk.grad_sum_b, 0)


if __name__ == "__main__":
    unittest.main()
