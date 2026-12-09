from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BatchRecoveryPlanItem:
    """System-side eligibility verdict for one frozen batch."""

    batch_id: str
    classification: str  # clean | tainted | blocked
    contains_retracted_pan: bool
    replay_available: bool
    reason: str
    seq_index: int


@dataclass(frozen=True, slots=True)
class RecoveryPlan:
    plan_id: str
    epoch: int
    restored_version: str
    retracted_pans: tuple[str, ...]
    items: tuple[BatchRecoveryPlanItem, ...]
    recoverable_batches: tuple[str, ...]
    blocked_batches: tuple[str, ...]

    @property
    def release_windows(self) -> tuple[tuple[str, ...], ...]:
        """Segmented prefixes the system may release, shortest first."""
        ordered = list(self.recoverable_batches)
        return tuple(tuple(ordered[: i + 1]) for i in range(len(ordered)))


@dataclass(frozen=True, slots=True)
class ReplayedBatchResult:
    batch_id: str
    classification: str
    weights: tuple[float, ...]
    bias: float
    step_index: int
    total_active_weight: float
    max_parity_diff: float
    active_pans: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RecoveryTransaction:
    recovery_id: str
    plan_epoch: int
    finalized_epoch: int
    new_revision: int
    restored_version: str
    retracted_pans: tuple[str, ...]
    replayed: tuple[ReplayedBatchResult, ...]
    blocked_batches: tuple[str, ...]
    final_weights: tuple[float, ...]
    final_bias: float
    final_step_index: int
    max_parity_diff: float
    reference_max_diff: float
    stale: bool = False
    stale_observed_epoch: int | None = None


@dataclass(frozen=True, slots=True)
class RecoveryBenchReport:
    batch_count: int
    items: int
    original_elapsed_ms: float
    recovery_elapsed_ms: float
    original_peak_kb: float
    recovery_peak_kb: float
    within_time_budget: bool
    within_memory_budget: bool
    replay_reference_max_diff: float
    recovered_batch_count: int
    blocked_batch_count: int
