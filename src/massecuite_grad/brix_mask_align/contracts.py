from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class BrixAlignConfig:
    sentinel_values: tuple[float, ...] = (-999.0, -9999.0)
    min_brix: float = 0.0
    max_brix: float = 105.0
    min_temp_c: float = 10.0
    max_temp_c: float = 150.0
    feature_dim: int = 4


@dataclass(frozen=True, slots=True)
class ShiftScaleMoments:
    rule_version: str
    anchors: tuple[float, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    total_weight: float
    active_count: int


@dataclass(frozen=True, slots=True)
class AlignedPanSlot:
    pan_id: str
    lot_id: str
    sample_ts_ms: int
    seq_no: int
    active: bool
    reason: str
    effective_weight: float
    raw_features: tuple[float, ...]
    aligned_features: tuple[float, ...]
    seeding_target: float


@dataclass(frozen=True, slots=True)
class AlignedBatchResult:
    rule_version: str
    revision: int
    slots: tuple[AlignedPanSlot, ...]
    moments: ShiftScaleMoments
    active_count: int
    pad_count: int
    fault_count: int
    retracted_count: int
    quarantined_reasons: dict[str, int] = field(default_factory=dict)
