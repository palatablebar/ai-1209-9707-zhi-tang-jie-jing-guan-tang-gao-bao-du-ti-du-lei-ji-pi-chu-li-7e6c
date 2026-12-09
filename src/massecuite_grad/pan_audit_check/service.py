from __future__ import annotations

from dataclasses import asdict
import json
import math
from typing import Iterable, Mapping

from massecuite_grad.brix_mask_align.service import BrixMaskAligner
from massecuite_grad.crystal_merge_core.service import CrystalMergeEngine
from massecuite_grad.falsegrain_gate.service import FalseGrainGate
from massecuite_grad.pan_lot_intake.contracts import IntakeWindowPolicy, PanReading
from massecuite_grad.pan_lot_intake.service import PanLotIngestor
from massecuite_grad.sugar_rule_wal.contracts import AuditEntry
from massecuite_grad.sugar_rule_wal.service import SugarRuleLedger, compute_batch_digest
from massecuite_grad.syrup_grad_sched.contracts import SeedingWeightState
from massecuite_grad.syrup_grad_sched.service import SyrupGradScheduler

from .contracts import BatchProcessOutcome, ReconciliationReport, RollbackAuditOutcome


class PanCalibrationWorkbench:
    """Orchestrates vacuum pan lot reduction, quality gating, WAL commit, and reconciliation."""

    def __init__(self, ledger: SugarRuleLedger | None = None) -> None:
        self.ledger = ledger or SugarRuleLedger(":memory:")
        self.ingestor = PanLotIngestor()
        self.aligner = BrixMaskAligner()
        self.merger = CrystalMergeEngine()
        self.scheduler = SyrupGradScheduler()
        self.gate = FalseGrainGate(self.merger)

    def close(self) -> None:
        self.ledger.close()

    def submit_pan_batch(
        self, *, batch_id: str, raw_records: Iterable[PanReading | Mapping[str, object]],
        window_start_ms: int, window_end_ms: int, batch_size: int = 8,
        expected_revision: int | None = None, idempotency_key: str | None = None,
        rule_version: str | None = None, late_grace_ms: int = 5000, pad_to_full: bool = True,
    ) -> BatchProcessOutcome:
        state = self.ledger.get_active_state()
        active_rule = state.active_rule
        target_ver = rule_version or active_rule.rule_version
        exp_rev = active_rule.revision if expected_revision is None else expected_revision

        raw_list = list(raw_records)
        digest = compute_batch_digest({
            "batch_id": batch_id, "rule_version": target_ver,
            "window_start_ms": window_start_ms, "window_end_ms": window_end_ms,
            "batch_size": batch_size, "count": len(raw_list),
            "items": [asdict(r) if isinstance(r, PanReading) else dict(r) for r in raw_list],
        })
        idem_key = idempotency_key or f"idem-{batch_id}"

        policy = IntakeWindowPolicy(window_start_ms, window_end_ms, late_grace_ms, batch_size, pad_to_full)
        intake = self.ingestor.ingest_records(raw_list, policy)
        slices = self.ingestor.slice_micro_batches(
            intake.accepted, batch_size=batch_size, pad_to_full=pad_to_full, window_end_ms=window_end_ms,
        )

        moments = self.aligner.compute_moments(intake.accepted, active_rule, retracted_pans=state.retracted_pans)
        aligned_full = self.aligner.align_batch(
            intake.accepted, active_rule, moments=moments, retracted_pans=state.retracted_pans,
        )
        aligned_slices = self.aligner.align_slices(
            slices, active_rule, moments=moments, retracted_pans=state.retracted_pans,
        )

        base_shards = [self.merger.build_shard(al, shard_id=f"{batch_id}-base-{i}") for i, al in enumerate(aligned_slices)]
        base_merged = self.merger.merge_shards(base_shards, merged_id=f"{batch_id}-base", rule_version=active_rule.rule_version)
        base_solution = self.merger.solve_ridge(base_merged, active_rule)
        decision = self.gate.screen_pan_shards(
            aligned_full.slots, base_solution, active_rule, retracted_pans=state.retracted_pans,
        )

        clean_slices = [
            self.merger.build_shard(al, shard_id=f"{batch_id}-clean-{i}", weight_multipliers=decision.weight_multipliers)
            for i, al in enumerate(aligned_slices)
        ]
        clean_micro_merged = self.merger.merge_shards(clean_slices, merged_id=f"{batch_id}-micro", rule_version=active_rule.rule_version)
        clean_full_shard = self.merger.build_shard(
            aligned_full, shard_id=f"{batch_id}-full", weight_multipliers=decision.weight_multipliers,
        )

        micro_ridge = self.merger.solve_ridge(clean_micro_merged, active_rule)
        full_ridge = self.merger.solve_ridge(clean_full_shard, active_rule)
        ridge_parity = self.gate.check_cross_batch_parity(
            reference_weights=full_ridge.weights, candidate_weights=micro_ridge.weights,
            reference_bias=full_ridge.bias, candidate_bias=micro_ridge.bias,
        )

        ckpt = state.latest_checkpoint
        weight_state = SeedingWeightState(active_rule.rule_version, active_rule.revision, ckpt.step_index, ckpt.weights, ckpt.bias)
        self.gate.verify_commit_guard(
            rule_version=target_ver, expected_revision=exp_rev, weight_state=weight_state, ledger_state=state,
        )

        next_micro_state, micro_receipt = self.scheduler.step_via_shards(
            clean_slices, weight_state, active_rule, merge_engine=self.merger,
        )
        next_full_state, _ = self.scheduler.step_via_shards((clean_full_shard,), weight_state, active_rule)
        step_parity = self.gate.check_cross_batch_parity(
            reference_weights=next_full_state.weights, candidate_weights=next_micro_state.weights,
            reference_bias=next_full_state.bias, candidate_bias=next_micro_state.bias,
        )
        max_parity_diff = max(ridge_parity.max_abs_diff, step_parity.max_abs_diff)

        active_pans = sorted(set(decision.accepted_pans) | set(decision.downweighted_pans))
        commit_receipt = self.ledger.record_batch_commit(
            batch_id=batch_id, idempotency_key=idem_key, payload_digest=digest, rule_version=target_ver,
            expected_revision=exp_rev, weights=next_micro_state.weights, bias=next_micro_state.bias,
            step_index=next_micro_state.step_index, total_active_weight=float(clean_micro_merged.total_weight),
            pan_ids=active_pans,
        )

        pad_masked = sum(al.pad_count for al in aligned_slices)
        l2_delta = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(ckpt.weights, next_micro_state.weights))
            + (ckpt.bias - next_micro_state.bias) ** 2
        )
        audit_id = f"AUD-{batch_id}-R{commit_receipt.revision}"
        reconcile = ReconciliationReport(
            audit_id=audit_id, batch_id=batch_id, rule_version=commit_receipt.rule_version,
            revision=commit_receipt.revision, accepted_records=intake.accepted_count,
            rejected_window_records=intake.rejected_count, pad_slots_masked=pad_masked,
            fault_slots_isolated=aligned_full.fault_count, retracted_slots_isolated=aligned_full.retracted_count,
            quarantined_pans=decision.quarantined_pans, downweighted_pans=decision.downweighted_pans,
            retracted_pans=decision.retracted_pans, pre_weights=ckpt.weights,
            post_weights=next_micro_state.weights, solved_ridge_weights=micro_ridge.weights,
            weight_l2_delta=l2_delta, max_parity_diff=max_parity_diff,
            fraction_decimal_gap=micro_ridge.fraction_decimal_gap,
        )

        if not commit_receipt.deduplicated:
            summary_payload = {
                "accepted_records": reconcile.accepted_records,
                "rejected_window_records": reconcile.rejected_window_records,
                "pad_slots_masked": reconcile.pad_slots_masked,
                "fault_slots_isolated": reconcile.fault_slots_isolated,
                "weight_l2_delta": round(reconcile.weight_l2_delta, 10),
                "fraction_decimal_gap": reconcile.fraction_decimal_gap,
            }
            self.ledger.append_audit_record(AuditEntry(
                audit_id=audit_id, batch_id=batch_id, rule_version=commit_receipt.rule_version,
                revision=commit_receipt.revision, action="batch_commit", pre_weights=ckpt.weights,
                post_weights=next_micro_state.weights, max_parity_diff=max_parity_diff,
                quarantined_pans=decision.quarantined_pans, retracted_pans=decision.retracted_pans,
                summary_json=json.dumps(summary_payload, sort_keys=True),
            ))

        return BatchProcessOutcome(
            batch_id=batch_id, rule_version=commit_receipt.rule_version, revision=commit_receipt.revision,
            checkpoint_id=commit_receipt.checkpoint_id, deduplicated=commit_receipt.deduplicated,
            step_applied=micro_receipt.applied, post_weights=next_micro_state.weights,
            post_bias=next_micro_state.bias, reconciliation=reconcile,
            extra_metrics={"lr_used": micro_receipt.lr_used, "raw_grad_norm": micro_receipt.raw_grad_norm, "slice_count": len(slices)},
        )

    def rollback_policy(
        self, *, target_version: str, expected_revision: int | None = None,
        retract_pans: Iterable[str] = (), reason: str = "operator_rollback",
    ) -> RollbackAuditOutcome:
        pre_state = self.ledger.get_active_state()
        outcome = self.ledger.rollback_to_version(
            target_version, expected_revision=expected_revision, retract_pans=retract_pans, reason=reason,
        )
        audit_id = f"AUD-RB-R{outcome.new_revision}"
        self.ledger.append_audit_record(AuditEntry(
            audit_id=audit_id, batch_id="ROLLBACK", rule_version=outcome.restored_version,
            revision=outcome.new_revision, action="policy_rollback",
            pre_weights=pre_state.latest_checkpoint.weights, post_weights=outcome.restored_checkpoint.weights,
            max_parity_diff=0.0, quarantined_pans=(), retracted_pans=outcome.retracted_pans,
            summary_json=json.dumps({
                "reason": reason, "frozen_versions": list(outcome.frozen_versions),
                "frozen_batches": list(outcome.frozen_batches),
            }, sort_keys=True),
        ))
        return RollbackAuditOutcome(
            audit_id=audit_id, restored_version=outcome.restored_version, new_revision=outcome.new_revision,
            restored_weights=outcome.restored_checkpoint.weights, restored_bias=outcome.restored_checkpoint.bias,
            frozen_versions=outcome.frozen_versions, frozen_batches=outcome.frozen_batches,
            retracted_pans=outcome.retracted_pans,
        )
