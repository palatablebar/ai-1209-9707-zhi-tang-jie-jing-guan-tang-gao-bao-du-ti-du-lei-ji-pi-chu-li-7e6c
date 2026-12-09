from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class FiveWayParityReport:
    passed: bool
    max_ridge_diff: float
    max_step_diff: float
    mode_weights: dict[str, tuple[float, ...]] = field(default_factory=dict)
    mode_biases: dict[str, float] = field(default_factory=dict)
    active_count: int = 0


@dataclass(frozen=True, slots=True)
class LinearBenchReport:
    items: int
    batch_size: int
    elapsed_ms: float
    items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    linear_ratio_ok: bool
    parity_diff: float


@dataclass(frozen=True, slots=True)
class FaultReplaySummary:
    passed: bool
    five_way_max_diff: float
    large_offset_diff: float
    all_pad_delta: float
    isolated_faults: int
    rejected_window_items: int
    quarantined_pans: tuple[str, ...]
    frozen_batches_after_rollback: tuple[str, ...]
    stale_commit_blocked: bool
    retracted_pan_isolated: bool
    recovery_reference_max_diff: float = 0.0
    recovery_segment_max_diffs: tuple[float, ...] = ()
    recovery_blocked_batches: tuple[str, ...] = ()
    recovery_stale_blocked: bool = False


@dataclass(frozen=True, slots=True)
class RecoveryReplayReport:
    passed: bool
    batch_count: int
    tainted_batches: tuple[str, ...]
    clean_batches: tuple[str, ...]
    blocked_batches: tuple[str, ...]
    reference_max_diff: float
    segment_max_diffs: tuple[float, ...]
    final_weights: tuple[float, ...]
    final_bias: float
    stale_epoch_blocked: bool
    bench: "RecoveryBenchSnapshot | None" = None


@dataclass(frozen=True, slots=True)
class RecoveryBenchSnapshot:
    original_elapsed_ms: float
    recovery_elapsed_ms: float
    original_peak_kb: float
    recovery_peak_kb: float
    within_time_budget: bool
    within_memory_budget: bool


@dataclass(frozen=True, slots=True)
class RecoveryPressureReport:
    passed: bool
    batches: int
    items_per_batch: int
    total_items: int
    original_elapsed_ms: float
    recovery_elapsed_ms: float
    original_peak_kb: float
    recovery_peak_kb: float
    within_time_budget: bool
    within_memory_budget: bool
    replay_reference_max_diff: float
    blocked_batches: tuple[str, ...]
