from __future__ import annotations

from typing import Iterable, Mapping

from .contracts import (
    IntakeSummary,
    IntakeWindowPolicy,
    MicroBatchSlice,
    PanIntakeError,
    PanReading,
    canonical_pan_key,
)


def parse_pan_reading(item: PanReading | Mapping[str, object], default_seq: int = 0) -> PanReading:
    if isinstance(item, PanReading):
        return item
    if not isinstance(item, Mapping):
        raise PanIntakeError(f"Unsupported reading payload type: {type(item).__name__}")
    pan_id = str(item.get("pan_id", "")).strip()
    lot_id = str(item.get("lot_id", "")).strip()
    if not pan_id or not lot_id:
        raise PanIntakeError("pan_id and lot_id are required")
    is_pad = bool(item.get("is_pad", False))
    try:
        sample_ts_ms = int(item["sample_ts_ms"])  # type: ignore[arg-type]
        brix_raw = float(item["brix_raw"])  # type: ignore[arg-type]
        temp_c = float(item["temp_c"])  # type: ignore[arg-type]
        supersaturation = float(item["supersaturation"])  # type: ignore[arg-type]
        crystal_pct = float(item["crystal_pct"])  # type: ignore[arg-type]
        vacuum_kpa = float(item["vacuum_kpa"])  # type: ignore[arg-type]
        seeding_target = float(item["seeding_target"])  # type: ignore[arg-type]
        pan_weight = 0.0 if is_pad else float(item.get("pan_weight", 1.0))  # type: ignore[arg-type]
        seq_no = int(item.get("seq_no", default_seq))  # type: ignore[arg-type]
    except (KeyError, TypeError, ValueError) as exc:
        raise PanIntakeError(f"Invalid pan reading fields: {exc}") from exc
    if not is_pad and pan_weight < 0.0:
        raise PanIntakeError("pan_weight cannot be negative")
    return PanReading(
        pan_id=pan_id,
        lot_id=lot_id,
        sample_ts_ms=sample_ts_ms,
        brix_raw=brix_raw,
        temp_c=temp_c,
        supersaturation=supersaturation,
        crystal_pct=crystal_pct,
        vacuum_kpa=vacuum_kpa,
        seeding_target=seeding_target,
        pan_weight=pan_weight,
        is_pad=is_pad,
        seq_no=seq_no,
    )


def build_padding_slot(anchor_ts_ms: int, slice_idx: int, slot_idx: int) -> PanReading:
    return PanReading(
        pan_id="__PAD__",
        lot_id=f"PAD-SLICE-{slice_idx}",
        sample_ts_ms=anchor_ts_ms,
        brix_raw=99.9,
        temp_c=150.0,
        supersaturation=9.9,
        crystal_pct=99.0,
        vacuum_kpa=-99.0,
        seeding_target=999.0,
        pan_weight=0.0,
        is_pad=True,
        seq_no=slot_idx,
    )


class PanLotIngestor:
    """Ingests vacuum pan readings with window gating, canonical ordering, and padded slicing."""

    def ingest_records(
        self,
        raw_records: Iterable[PanReading | Mapping[str, object]],
        policy: IntakeWindowPolicy,
    ) -> IntakeSummary:
        accepted: list[PanReading] = []
        rejected_future: list[PanReading] = []
        rejected_expired: list[PanReading] = []
        earliest = policy.earliest_allowed_ms
        latest = policy.window_end_ms

        for idx, raw in enumerate(raw_records):
            reading = parse_pan_reading(raw, default_seq=idx)
            if reading.is_pad:
                continue
            if reading.sample_ts_ms > latest:
                rejected_future.append(reading)
            elif reading.sample_ts_ms < earliest:
                rejected_expired.append(reading)
            else:
                accepted.append(reading)

        accepted.sort(key=canonical_pan_key)
        pan_ids = tuple(sorted({item.pan_id for item in accepted}))
        return IntakeSummary(
            accepted=tuple(accepted),
            rejected_future=tuple(rejected_future),
            rejected_expired=tuple(rejected_expired),
            pan_ids=pan_ids,
        )

    def slice_micro_batches(
        self,
        readings: Iterable[PanReading],
        batch_size: int,
        pad_to_full: bool = True,
        window_end_ms: int = 0,
    ) -> tuple[MicroBatchSlice, ...]:
        if batch_size <= 0:
            raise PanIntakeError("batch_size must be positive")
        ordered = sorted(readings, key=canonical_pan_key)
        if not ordered:
            return ()
        slices: list[MicroBatchSlice] = []
        for idx, offset in enumerate(range(0, len(ordered), batch_size)):
            chunk = list(ordered[offset : offset + batch_size])
            active_count = sum(1 for item in chunk if not item.is_pad)
            pad_count = len(chunk) - active_count
            if pad_to_full and len(chunk) < batch_size:
                anchor_ts = window_end_ms if window_end_ms > 0 else chunk[-1].sample_ts_ms
                for slot in range(len(chunk), batch_size):
                    chunk.append(build_padding_slot(anchor_ts, idx, slot))
                    pad_count += 1
            slices.append(
                MicroBatchSlice(
                    batch_index=idx,
                    readings=tuple(chunk),
                    active_count=active_count,
                    pad_count=pad_count,
                )
            )
        return tuple(slices)

    def group_by_pan(self, readings: Iterable[PanReading]) -> dict[str, tuple[PanReading, ...]]:
        buckets: dict[str, list[PanReading]] = {}
        for item in sorted(readings, key=canonical_pan_key):
            if item.is_pad:
                continue
            buckets.setdefault(item.pan_id, []).append(item)
        return {pan_id: tuple(items) for pan_id, items in sorted(buckets.items())}
