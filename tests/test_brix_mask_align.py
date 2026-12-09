import math
import unittest

from massecuite_grad.brix_mask_align import BrixMaskAligner
from massecuite_grad.pan_lot_intake import PanReading
from massecuite_grad.sugar_rule_wal import RuleProfile


def _mk_reading(
    pan_id: str,
    brix: float,
    temp_c: float = 68.0,
    supersat: float = 1.12,
    crystal: float = 34.0,
    vacuum: float = -84.0,
    target: float = 0.4,
    weight: float = 1.0,
    is_pad: bool = False,
    seq: int = 0,
) -> PanReading:
    return PanReading(
        pan_id=pan_id,
        lot_id="LOT-01",
        sample_ts_ms=10_000 + seq * 10,
        brix_raw=brix,
        temp_c=temp_c,
        supersaturation=supersat,
        crystal_pct=crystal,
        vacuum_kpa=vacuum,
        seeding_target=target,
        pan_weight=weight,
        is_pad=is_pad,
        seq_no=seq,
    )


class TestBrixMaskAlign(unittest.TestCase):
    def setUp(self) -> None:
        self.aligner = BrixMaskAligner()
        self.rule = RuleProfile(rule_version="pan-seed-v1", revision=1, min_scale_floor=1e-5)

    def test_shifted_moments_resist_large_baseline_offset(self) -> None:
        base_rows = [
            _mk_reading("PAN-A1", 75.0, supersat=1.10, crystal=32.0, vacuum=-85.0, seq=0),
            _mk_reading("PAN-A2", 77.5, supersat=1.15, crystal=35.0, vacuum=-83.0, seq=1),
            _mk_reading("PAN-B1", 79.0, supersat=1.20, crystal=38.0, vacuum=-81.0, seq=2),
        ]
        # Shift supersaturation & crystal with huge offset to verify anchor-shifted variance stability
        shifted_rows = [
            PanReading(
                pan_id=r.pan_id,
                lot_id=r.lot_id,
                sample_ts_ms=r.sample_ts_ms,
                brix_raw=r.brix_raw,
                temp_c=r.temp_c,
                supersaturation=r.supersaturation + 1e9,
                crystal_pct=r.crystal_pct + 1e9,
                vacuum_kpa=r.vacuum_kpa,
                seeding_target=r.seeding_target,
                pan_weight=r.pan_weight,
                seq_no=r.seq_no,
            )
            for r in base_rows
        ]
        m_base = self.aligner.compute_moments(base_rows, self.rule)
        m_shift = self.aligner.compute_moments(shifted_rows, self.rule)
        for col in range(4):
            self.assertAlmostEqual(m_base.stds[col], m_shift.stds[col], places=5)

    def test_zero_variance_uses_min_scale_floor(self) -> None:
        rows = [
            _mk_reading("PAN-A1", 76.0, temp_c=68.0, supersat=1.12, crystal=35.0, vacuum=-84.0, seq=0),
            _mk_reading("PAN-A2", 76.0, temp_c=68.0, supersat=1.12, crystal=35.0, vacuum=-84.0, seq=1),
        ]
        aligned = self.aligner.align_batch(rows, self.rule)
        self.assertEqual(aligned.moments.stds, (1e-5, 1e-5, 1e-5, 1e-5))
        self.assertTrue(all(math.isfinite(v) for s in aligned.slots for v in s.aligned_features))

    def test_sentinel_and_non_finite_readings_isolated(self) -> None:
        rows = [
            _mk_reading("PAN-A1", 76.0, seq=0),
            _mk_reading("PAN-A2", -999.0, seq=1),
            _mk_reading("PAN-B1", 78.0, temp_c=float("nan"), seq=2),
            _mk_reading("PAN-B2", 77.5, supersat=float("inf"), seq=3),
        ]
        aligned = self.aligner.align_batch(rows, self.rule)
        self.assertEqual(aligned.active_count, 1)
        self.assertEqual(aligned.fault_count, 3)
        for slot in aligned.slots:
            if not slot.active:
                self.assertEqual(slot.effective_weight, 0.0)
                self.assertEqual(slot.aligned_features, (0.0, 0.0, 0.0, 0.0))

    def test_padding_slots_have_zero_contribution_to_moments_and_features(self) -> None:
        clean = [
            _mk_reading("PAN-A1", 75.5, supersat=1.10, seq=0),
            _mk_reading("PAN-A2", 78.5, supersat=1.18, seq=1),
        ]
        padded = clean + [
            _mk_reading("__PAD__", 99.0, temp_c=145.0, supersat=9.9, crystal=99.0, target=999.0, weight=0.0, is_pad=True, seq=2),
            _mk_reading("__PAD__", 102.0, temp_c=148.0, supersat=8.8, crystal=95.0, target=888.0, weight=0.0, is_pad=True, seq=3),
        ]
        res_clean = self.aligner.align_batch(clean, self.rule)
        res_padded = self.aligner.align_batch(padded, self.rule)
        self.assertEqual(res_clean.moments.means, res_padded.moments.means)
        self.assertEqual(res_clean.moments.stds, res_padded.moments.stds)
        self.assertEqual(res_padded.pad_count, 2)
        for slot in res_padded.slots:
            if slot.reason == "pad_slot":
                self.assertEqual(slot.aligned_features, (0.0, 0.0, 0.0, 0.0))
                self.assertEqual(slot.seeding_target, 0.0)

    def test_retracted_pans_masked_to_zero(self) -> None:
        rows = [
            _mk_reading("PAN-A1", 76.0, seq=0),
            _mk_reading("PAN-BAD", 79.0, seq=1),
        ]
        aligned = self.aligner.align_batch(rows, self.rule, retracted_pans=("PAN-BAD",))
        self.assertEqual(aligned.active_count, 1)
        self.assertEqual(aligned.retracted_count, 1)
        self.assertFalse(aligned.slots[1].active)
        self.assertEqual(aligned.slots[1].reason, "retracted_pan")

    def test_rule_version_mismatch_rejected(self) -> None:
        rows = [_mk_reading("PAN-A1", 76.0, seq=0)]
        moments = self.aligner.compute_moments(rows, self.rule)
        rule_v2 = RuleProfile(rule_version="pan-seed-v2", revision=2)
        with self.assertRaises(ValueError):
            self.aligner.align_batch(rows, rule_v2, moments=moments)


if __name__ == "__main__":
    unittest.main()
