import unittest

from massecuite_grad.pan_lot_intake import (
    IntakeWindowPolicy,
    PanIntakeError,
    PanLotIngestor,
    PanReading,
)


def _reading(pan_id: str, ts_ms: int, seq: int = 0, brix: float = 76.5) -> PanReading:
    return PanReading(
        pan_id=pan_id,
        lot_id="LOT-01",
        sample_ts_ms=ts_ms,
        brix_raw=brix,
        temp_c=68.0,
        supersaturation=1.12,
        crystal_pct=34.0,
        vacuum_kpa=-84.0,
        seeding_target=0.5,
        pan_weight=1.0,
        seq_no=seq,
    )


class TestPanLotIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = PanLotIngestor()
        self.policy = IntakeWindowPolicy(
            window_start_ms=10_000,
            window_end_ms=20_000,
            late_grace_ms=2_000,
            micro_batch_size=4,
            pad_to_full=True,
        )

    def test_window_blocks_future_samples(self) -> None:
        records = [_reading("PAN-A1", 15_000), _reading("PAN-A1", 20_500)]
        summary = self.ingestor.ingest_records(records, self.policy)
        self.assertEqual(summary.accepted_count, 1)
        self.assertEqual(len(summary.rejected_future), 1)
        self.assertEqual(summary.rejected_future[0].sample_ts_ms, 20_500)

    def test_window_blocks_expired_samples_beyond_grace(self) -> None:
        records = [_reading("PAN-A1", 7_999), _reading("PAN-A1", 12_000)]
        summary = self.ingestor.ingest_records(records, self.policy)
        self.assertEqual(summary.accepted_count, 1)
        self.assertEqual(len(summary.rejected_expired), 1)
        self.assertEqual(summary.rejected_expired[0].sample_ts_ms, 7_999)

    def test_late_grace_allows_bounded_arrival(self) -> None:
        records = [_reading("PAN-A1", 8_000), _reading("PAN-B1", 9_500)]
        summary = self.ingestor.ingest_records(records, self.policy)
        self.assertEqual(summary.accepted_count, 2)
        self.assertEqual(summary.rejected_count, 0)

    def test_canonical_pan_ordering_is_deterministic(self) -> None:
        r1 = _reading("PAN-B1", 12_000, seq=2)
        r2 = _reading("PAN-A1", 13_000, seq=1)
        r3 = _reading("PAN-A1", 11_000, seq=0)
        summary = self.ingestor.ingest_records([r1, r2, r3], self.policy)
        keys = [item.canonical_key() for item in summary.accepted]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(summary.pan_ids, ("PAN-A1", "PAN-B1"))

    def test_micro_batch_slicing_adds_padding_slots(self) -> None:
        records = [_reading("PAN-A1", 10_000 + i * 100, seq=i) for i in range(5)]
        slices = self.ingestor.slice_micro_batches(records, batch_size=4, pad_to_full=True)
        self.assertEqual(len(slices), 2)
        self.assertEqual((slices[0].active_count, slices[0].pad_count), (4, 0))
        self.assertEqual((slices[1].active_count, slices[1].pad_count), (1, 3))
        self.assertTrue(all(slot.is_pad and slot.pan_weight == 0.0 for slot in slices[1].readings[1:]))

    def test_group_by_pan_excludes_padding_slots(self) -> None:
        records = [_reading("PAN-A1", 10_000, seq=0), _reading("PAN-B1", 10_100, seq=1)]
        slices = self.ingestor.slice_micro_batches(records, batch_size=4, pad_to_full=True)
        grouped = self.ingestor.group_by_pan(slices[0].readings)
        self.assertEqual(sorted(grouped.keys()), ["PAN-A1", "PAN-B1"])
        with self.assertRaises(PanIntakeError):
            IntakeWindowPolicy(window_start_ms=200, window_end_ms=100)


if __name__ == "__main__":
    unittest.main()
