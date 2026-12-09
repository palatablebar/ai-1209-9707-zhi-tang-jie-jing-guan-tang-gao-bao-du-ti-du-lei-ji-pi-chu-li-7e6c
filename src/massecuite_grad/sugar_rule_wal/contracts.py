from __future__ import annotations

from dataclasses import dataclass, field


class WalRevisionConflictError(RuntimeError):
    """Raised when optimistic lock revision does not match active WAL revision."""


class FrozenVersionError(RuntimeError):
    """Raised when an operation targets a frozen or superseded rule version or batch."""


class IdempotencyMismatchError(ValueError):
    """Raised when a batch_id is replayed with a conflicting payload digest."""


@dataclass(frozen=True, slots=True)
class RuleProfile:
    rule_version: str
    revision: int
    reference_temp_c: float = 68.0
    brix_temp_coeff: float = 0.072
    min_scale_floor: float = 1e-6
    ridge_lambda: str = "0.02"
    base_lr: float = 0.08
    lr_decay: float = 0.05
    max_grad_norm: float = 4.0
    falsegrain_z_limit: float = 3.5
    tail_soft_z: float = 2.1
    status: str = "active"


@dataclass(frozen=True, slots=True)
class CheckpointSnapshot:
    checkpoint_id: int
    rule_version: str
    revision: int
    step_index: int
    weights: tuple[float, ...]
    bias: float
    total_active_weight: float
    status: str = "active"
    source_batch_id: str = ""


@dataclass(frozen=True, slots=True)
class CommitReceipt:
    batch_id: str
    rule_version: str
    revision: int
    checkpoint_id: int
    deduplicated: bool
    status: str
    payload_digest: str


@dataclass(frozen=True, slots=True)
class RetractionRecord:
    pan_id: str
    reason: str
    retracted_at_rev: int
    frozen_batch_ids: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class RollbackOutcome:
    restored_version: str
    new_revision: int
    restored_checkpoint: CheckpointSnapshot
    frozen_versions: tuple[str, ...]
    frozen_batches: tuple[str, ...]
    retracted_pans: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AuditEntry:
    audit_id: str
    batch_id: str
    rule_version: str
    revision: int
    action: str
    pre_weights: tuple[float, ...]
    post_weights: tuple[float, ...]
    max_parity_diff: float
    quarantined_pans: tuple[str, ...]
    retracted_pans: tuple[str, ...]
    summary_json: str


@dataclass(frozen=True, slots=True)
class StaleRecoveryEpochError(RuntimeError):
    """Raised when a recovery is finalized against an epoch that another mutation already advanced."""

    message: str
    observed_epoch: int
    expected_epoch: int

    def __str__(self) -> str:
        return f"{self.message} (expected epoch {self.expected_epoch}, observed {self.observed_epoch})"


@dataclass(frozen=True, slots=True)
class LedgerState:
    active_rule: RuleProfile
    latest_checkpoint: CheckpointSnapshot
    frozen_batches: tuple[str, ...]
    frozen_versions: tuple[str, ...]
    retracted_pans: tuple[str, ...]
    commit_count: int
    recovered_batches: tuple[str, ...] = ()
    recovery_epoch: int = 0


@dataclass(frozen=True, slots=True)
class RecoveredBatchEntry:
    batch_id: str
    classification: str  # clean | tainted
    checkpoint_id: int
    revision: int
    step_index: int
    weights: tuple[float, ...]
    bias: float
    total_active_weight: float


@dataclass(frozen=True, slots=True)
class RecoveryFinalization:
    recovery_id: str
    epoch: int
    new_revision: int
    restored_version: str
    recovered_batches: tuple[RecoveredBatchEntry, ...]
    blocked_batches: tuple[str, ...]
    retracted_pans: tuple[str, ...]
    final_weights: tuple[float, ...]
    final_bias: float
    final_step_index: int
