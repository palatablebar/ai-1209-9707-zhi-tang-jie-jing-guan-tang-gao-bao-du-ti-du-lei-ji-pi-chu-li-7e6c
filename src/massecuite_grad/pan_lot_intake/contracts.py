from __future__ import annotations

from dataclasses import dataclass, field


class PanIntakeError(ValueError):
    """Raised when vacuum pan lot ingestion violates schema or window rules."""


@dataclass(frozen=True, slots=True)
class PanReading:
    pan_id: str
    lot_id: str
    sample_ts_ms: int
    brix_raw: float
    temp_c: float
    supersaturation: float
    crystal_pct: float
    vacuum_kpa: float
    seeding_target: float
    pan_weight: float = 1.0
    is_pad: bool = False
    seq_no: int = 0

    def canonical_key(self) -> tuple[str, str, int, int]:
        return (self.pan_id, self.lot_id, self.sample_ts_ms, self.seq_no)


@dataclass(frozen=True, slots=True)
class IntakeWindowPolicy:
    window_start_ms: int
    window_end_ms: int
    late_grace_ms: int = 5000
    micro_batch_size: int = 8
    pad_to_full: bool = True

    def __post_init__(self) -> None:
        if self.window_end_ms < self.window_start_ms:
            raise PanIntakeError("window_end_ms must be >= window_start_ms")
        if self.late_grace_ms < 0:
            raise PanIntakeError("late_grace_ms must be non-negative")
        if self.micro_batch_size <= 0:
            raise PanIntakeError("micro_batch_size must be positive")

    @property
    def earliest_allowed_ms(self) -> int:
        return self.window_start_ms - self.late_grace_ms


@dataclass(frozen=True, slots=True)
class MicroBatchSlice:
    batch_index: int
    readings: tuple[PanReading, ...]
    active_count: int
    pad_count: int

    @property
    def total_slots(self) -> int:
        return len(self.readings)


@dataclass(frozen=True, slots=True)
class IntakeSummary:
    accepted: tuple[PanReading, ...]
    rejected_future: tuple[PanReading, ...] = field(default_factory=tuple)
    rejected_expired: tuple[PanReading, ...] = field(default_factory=tuple)
    pan_ids: tuple[str, ...] = field(default_factory=tuple)

    @property
    def accepted_count(self) -> int:
        return len(self.accepted)

    @property
    def rejected_count(self) -> int:
        return len(self.rejected_future) + len(self.rejected_expired)


def canonical_pan_key(reading: PanReading) -> tuple[str, str, int, int]:
    return (reading.pan_id, reading.lot_id, reading.sample_ts_ms, reading.seq_no)
