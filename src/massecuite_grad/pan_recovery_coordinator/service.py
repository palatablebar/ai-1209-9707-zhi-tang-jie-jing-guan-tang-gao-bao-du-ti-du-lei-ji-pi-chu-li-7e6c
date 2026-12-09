from __future__ import annotations

import time
import tracemalloc
import uuid
from typing import Iterable, Sequence

from massecuite_grad.pan_audit_check.service import (
    BatchReductionArtifact,
    PanCalibrationWorkbench,
    ReplayReceipt,
)
from massecuite_grad.sugar_rule_wal.contracts import (
    RecoveryFinalization,
    StaleRecoveryEpochError,
)
from massecuite_grad.syrup_grad_sched.contracts import SeedingWeightState

from .contracts import (
    BatchRecoveryPlanItem,
    RecoveryBenchReport,
    RecoveryPlan,
    RecoveryTransaction,
    ReplayedBatchResult,
)


class PanRecoveryCoordinator:
    """System-decided segmented recovery after pan retraction / rule rollback.

    The coordinator never lets an operator choose release order. It classifies every
    frozen batch (clean / tainted / blocked), then replays the recoverable prefix in the
    original commit sequence so that each released segment carries exactly the weights
    the system would have produced had the faulty pan never reported a sample.
    """

    def __init__(self, workbench: PanCalibrationWorkbench) -> None:
        self._wb = workbench
        self._ledger = workbench.ledger

    # ------------------------------------------------------------------ planning
    def _frozen_batches_in_commit_order(self) -> tuple[str, ...]:
        return self._ledger.list_frozen_batches()

    def _batch_pan_ids(self, batch_id: str) -> tuple[str, ...]:
        return self._ledger.get_commit_pan_ids(batch_id)

    def build_recovery_plan(self, *, retracted_pans: Iterable[str] | None = None) -> RecoveryPlan:
        with self._wb._lock:  # noqa: SLF001
            state = self._ledger.get_active_state()
            retracted = tuple(
                sorted(set(retracted_pans) if retracted_pans is not None else set(state.retracted_pans))
            )
            retracted_set = set(retracted)
            items: list[BatchRecoveryPlanItem] = []
            recoverable: list[str] = []
            blocked: list[str] = []
            for seq_index, batch_id in enumerate(self._frozen_batches_in_commit_order()):
                artifact = self._wb.get_artifact(batch_id)
                pans = self._batch_pan_ids(batch_id) or (artifact.pan_ids if artifact else ())
                tainted = bool(retracted_set & set(pans))
                if artifact is None:
                    classification = "blocked"
                    reason = "reduction_artifact_missing"
                    blocked.append(batch_id)
                else:
                    classification = "tainted" if tainted else "clean"
                    reason = "retracted_pan_present" if tainted else "replayable_without_retracted_pan"
                    recoverable.append(batch_id)
                items.append(
                    BatchRecoveryPlanItem(
                        batch_id=batch_id, classification=classification,
                        contains_retracted_pan=tainted, replay_available=artifact is not None,
                        reason=reason, seq_index=seq_index,
                    )
                )
            return RecoveryPlan(
                plan_id=f"PLAN-{uuid.uuid4().hex[:12]}", epoch=state.recovery_epoch,
                restored_version=state.active_rule.rule_version, retracted_pans=retracted,
                items=tuple(items), recoverable_batches=tuple(recoverable),
                blocked_batches=tuple(blocked),
            )

    # ------------------------------------------------------------------ replay
    def _recoverable_artifacts(self, plan: RecoveryPlan) -> list[BatchReductionArtifact]:
        artifacts: list[BatchReductionArtifact] = []
        for batch_id in plan.recoverable_batches:
            artifact = self._wb.get_artifact(batch_id)
            if artifact is None:  # defensive: plan classified it as blocked otherwise
                continue
            artifacts.append(artifact)
        return artifacts

    def preview_recovery(
        self,
        plan: RecoveryPlan,
        *,
        max_batches: int | None = None,
        reference_weights: Sequence[float] | None = None,
        reference_bias: float | None = None,
    ) -> tuple[list[ReplayedBatchResult], SeedingWeightState, float]:
        """Replay the recoverable prefix without touching the ledger.

        Returns per-batch replay results, the ending weight state, and the maximum
        absolute difference against the never-faulted reference (0.0 when absent).

        Gradient steps keep a deterministic LR-schedule position relative to the rollback
        base. The scheduler's LR is ``base_lr / (1 + lr_decay * state.step_index)`` and the
        first step from a base consumes ``step_index = base``; the replay therefore feeds
        ``base_step + ordinal`` while carrying the restored weights/bias, so a full
        replay of the frozen sequence reproduces the never-faulted ledger bit-for-bit
        without restarting or double-counting schedule steps.
        """
        with self._wb._lock:  # noqa: SLF001
            state = self._ledger.get_active_state()
            rule = state.active_rule
            ckpt = state.latest_checkpoint
            base_step = ckpt.step_index
            weight_state = SeedingWeightState(
                rule.rule_version, rule.revision, base_step, ckpt.weights, ckpt.bias,
            )
            artifacts = self._recoverable_artifacts(plan)
            if max_batches is not None:
                artifacts = artifacts[: max(0, max_batches)]
            results: list[ReplayedBatchResult] = []
            max_parity = 0.0
            for ordinal, artifact in enumerate(artifacts):
                receipt: ReplayReceipt = self._wb.replay_batch_reduction(
                    artifact, weight_state=weight_state, rule=rule,
                    retracted_pans=plan.retracted_pans,
                    step_index_override=base_step + ordinal,
                )
                weight_state = SeedingWeightState(
                    rule.rule_version, rule.revision, receipt.step_index, receipt.weights, receipt.bias,
                )
                max_parity = max(max_parity, receipt.max_parity_diff)
                results.append(
                    ReplayedBatchResult(
                        batch_id=receipt.batch_id, classification=receipt.classification,
                        weights=receipt.weights, bias=receipt.bias, step_index=receipt.step_index,
                        total_active_weight=receipt.total_active_weight,
                        max_parity_diff=receipt.max_parity_diff, active_pans=receipt.active_pans,
                    )
                )
            ref_diff = 0.0
            if reference_weights is not None:
                ref_diff = max(
                    (abs(a - b) for a, b in zip(reference_weights, weight_state.weights)),
                    default=0.0,
                )
                if reference_bias is not None:
                    ref_diff = max(ref_diff, abs(reference_bias - weight_state.bias))
            return results, weight_state, max(max_parity, ref_diff)

    def execute_recovery(
        self,
        plan: RecoveryPlan,
        *,
        max_batches: int | None = None,
        reference_weights: Sequence[float] | None = None,
        reference_bias: float | None = None,
        recovery_id: str | None = None,
    ) -> RecoveryTransaction:
        """Replay recoverable frozen batches and atomically install their checkpoints.

        The chosen prefix (``max_batches``) is replayed from the rollback base and
        installed in one transaction; use :meth:`preview_recovery` / ``release_windows``
        to inspect shorter prefixes before committing. Finalization is one-shot per
        prefix: batches already marked ``recovered`` are rejected by the ledger rather
        than double-applied.

        Epoch fencing: if any commit/rollback/audit landed between plan construction and
        finalization, the ledger rejects the write and the stale replay never takes effect.
        """
        recovery_id = recovery_id or f"REC-{uuid.uuid4().hex[:12]}"
        with self._wb._lock:  # noqa: SLF001
            results, end_state, max_parity = self.preview_recovery(
                plan, max_batches=max_batches,
                reference_weights=reference_weights, reference_bias=reference_bias,
            )
            chosen = [r.batch_id for r in results]
            chosen_set = set(chosen)
            remaining_blocked = tuple(
                b for b in (*plan.blocked_batches, *plan.recoverable_batches) if b not in chosen_set
            )
            replay_payloads = [
                {
                    "batch_id": r.batch_id, "classification": r.classification,
                    "weights": r.weights, "bias": r.bias, "step_index": r.step_index,
                    "total_active_weight": r.total_active_weight,
                }
                for r in results
            ]
            try:
                finalized: RecoveryFinalization = self._ledger.finalize_recovery(
                    recovery_id=recovery_id, expected_epoch=plan.epoch,
                    restored_version=plan.restored_version, retracted_pans=plan.retracted_pans,
                    replays=replay_payloads, blocked_batches=remaining_blocked,
                )
            except StaleRecoveryEpochError as exc:
                return RecoveryTransaction(
                    recovery_id=recovery_id, plan_epoch=plan.epoch,
                    finalized_epoch=exc.observed_epoch, new_revision=-1,
                    restored_version=plan.restored_version, retracted_pans=plan.retracted_pans,
                    replayed=tuple(results), blocked_batches=remaining_blocked,
                    final_weights=end_state.weights, final_bias=end_state.bias,
                    final_step_index=end_state.step_index, max_parity_diff=max_parity,
                    reference_max_diff=max_parity, stale=True,
                    stale_observed_epoch=exc.observed_epoch,
                )

            from massecuite_grad.sugar_rule_wal.contracts import AuditEntry
            import json as _json

            self._ledger.append_audit_record(AuditEntry(
                audit_id=f"AUD-{recovery_id}", batch_id="RECOVERY",
                rule_version=finalized.restored_version, revision=finalized.new_revision,
                action="segmented_recovery", pre_weights=(), post_weights=finalized.final_weights,
                max_parity_diff=max_parity, quarantined_pans=(),
                retracted_pans=finalized.retracted_pans,
                summary_json=_json.dumps(
                    {
                        "recovery_id": recovery_id, "epoch": finalized.epoch,
                        "recovered": [r.batch_id for r in finalized.recovered_batches],
                        "blocked": list(finalized.blocked_batches),
                        "reference_max_diff": max_parity,
                    },
                    sort_keys=True,
                ),
            ))
            return RecoveryTransaction(
                recovery_id=recovery_id, plan_epoch=plan.epoch,
                finalized_epoch=finalized.epoch, new_revision=finalized.new_revision,
                restored_version=finalized.restored_version, retracted_pans=finalized.retracted_pans,
                replayed=tuple(results), blocked_batches=remaining_blocked,
                final_weights=finalized.final_weights, final_bias=finalized.final_bias,
                final_step_index=finalized.final_step_index, max_parity_diff=max_parity,
                reference_max_diff=max_parity, stale=False,
            )

    # ------------------------------------------------------------------ benchmark
    def run_recovery_benchmark(
        self,
        plan: RecoveryPlan,
        *,
        original_elapsed_ms: float,
        original_peak_kb: float,
        reference_weights: Sequence[float] | None = None,
        reference_bias: float | None = None,
    ) -> RecoveryBenchReport:
        """Measure recovery cost against the original reduction pressure-test envelope."""
        with self._wb._lock:  # noqa: SLF001
            t0 = time.perf_counter()
            results, _, ref_diff = self.preview_recovery(
                plan, reference_weights=reference_weights, reference_bias=reference_bias,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            tracemalloc.start()
            try:
                self.preview_recovery(
                    plan, reference_weights=reference_weights, reference_bias=reference_bias,
                )
                _, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()

        peak_kb = peak_bytes / 1024.0
        item_count = sum(len(art.accepted) for art in self._recoverable_artifacts(plan))
        return RecoveryBenchReport(
            batch_count=len(results), items=item_count,
            original_elapsed_ms=round(original_elapsed_ms, 3),
            recovery_elapsed_ms=round(elapsed_ms, 3),
            original_peak_kb=round(original_peak_kb, 3), recovery_peak_kb=round(peak_kb, 3),
            within_time_budget=elapsed_ms <= original_elapsed_ms,
            within_memory_budget=peak_kb <= original_peak_kb,
            replay_reference_max_diff=ref_diff,
            recovered_batch_count=len(results),
            blocked_batch_count=len(plan.blocked_batches),
        )
