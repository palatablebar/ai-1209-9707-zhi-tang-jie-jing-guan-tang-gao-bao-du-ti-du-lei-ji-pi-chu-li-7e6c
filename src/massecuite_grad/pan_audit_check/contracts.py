from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ReconciliationReport:
    audit_id: str
    batch_id: str
    rule_version: str
    revision: int
    accepted_records: int
    rejected_window_records: int
    pad_slots_masked: int
    fault_slots_isolated: int
    retracted_slots_isolated: int
    quarantined_pans: tuple[str, ...]
    downweighted_pans: tuple[str, ...]
    retracted_pans: tuple[str, ...]
    pre_weights: tuple[float, ...]
    post_weights: tuple[float, ...]
    solved_ridge_weights: tuple[float, ...]
    weight_l2_delta: float
    max_parity_diff: float
    fraction_decimal_gap: float


@dataclass(frozen=True, slots=True)
class BatchProcessOutcome:
    batch_id: str
    rule_version: str
    revision: int
    checkpoint_id: int
    deduplicated: bool
    step_applied: bool
    post_weights: tuple[float, ...]
    post_bias: float
    reconciliation: ReconciliationReport
    extra_metrics: dict[str, float | int | str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RollbackAuditOutcome:
    audit_id: str
    restored_version: str
    new_revision: int
    restored_weights: tuple[float, ...]
    restored_bias: float
    frozen_versions: tuple[str, ...]
    frozen_batches: tuple[str, ...]
    retracted_pans: tuple[str, ...]
