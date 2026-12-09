from __future__ import annotations

import statistics
from typing import Iterable, Sequence

from massecuite_grad.brix_mask_align.contracts import AlignedPanSlot
from massecuite_grad.crystal_merge_core.contracts import RidgeSolution
from massecuite_grad.crystal_merge_core.service import CrystalMergeEngine
from massecuite_grad.sugar_rule_wal.contracts import (
    FrozenVersionError,
    LedgerState,
    RuleProfile,
    WalRevisionConflictError,
)
from massecuite_grad.syrup_grad_sched.contracts import SeedingWeightState

from .contracts import (
    GateDecision,
    PanQualityVerdict,
    ParityCheckReport,
)


class FalseGrainGate:
    """Quarantines false-grain outlier pans, isolates retracted pans, and enforces parity/version gates."""

    def __init__(self, merge_engine: CrystalMergeEngine | None = None) -> None:
        self._merge = merge_engine or CrystalMergeEngine()

    def screen_pan_shards(
        self,
        slots: Sequence[AlignedPanSlot],
        baseline_solution: RidgeSolution,
        rule: RuleProfile,
        *,
        retracted_pans: Iterable[str] = (),
    ) -> GateDecision:
        retracted_set = {p.strip() for p in retracted_pans if p.strip()}
        if not baseline_solution.solved:
            return GateDecision(
                rule_version=rule.rule_version,
                revision=rule.revision,
                accepted_pans=(),
                downweighted_pans=(),
                quarantined_pans=(),
                retracted_pans=tuple(sorted(retracted_set)),
                weight_multipliers={},
                verdicts=(),
            )

        per_pan_res = self._merge.evaluate_slots_residuals(
            slots,
            baseline_solution.weights,
            baseline_solution.bias,
        )
        all_abs_res = [abs(r) for res_list in per_pan_res.values() for r in res_list]
        if not all_abs_res:
            return GateDecision(
                rule_version=rule.rule_version,
                revision=rule.revision,
                accepted_pans=(),
                downweighted_pans=(),
                quarantined_pans=(),
                retracted_pans=tuple(sorted(retracted_set)),
            )

        med = statistics.median(all_abs_res)
        abs_devs = [abs(v - med) for v in all_abs_res]
        mad = statistics.median(abs_devs) * 1.4826
        scale = max(mad, 0.05)

        accepted: list[str] = []
        downweighted: list[str] = []
        quarantined: list[str] = []
        retracted_hits: list[str] = sorted(retracted_set)
        multipliers: dict[str, float] = {}
        verdicts: list[PanQualityVerdict] = []

        all_pans = sorted(set(per_pan_res.keys()) | retracted_set)
        for pan_id in all_pans:
            if pan_id in retracted_set:
                multipliers[pan_id] = 0.0
                verdicts.append(
                    PanQualityVerdict(
                        pan_id=pan_id,
                        status="retracted",
                        residual_z=0.0,
                        mean_abs_residual=0.0,
                        weight_multiplier=0.0,
                        sample_count=len(per_pan_res.get(pan_id, ())),
                    )
                )
                continue

            res_list = per_pan_res[pan_id]
            pan_mean_abs = sum(abs(r) for r in res_list) / len(res_list)
            z_score = max(0.0, (pan_mean_abs - med) / scale)

            if z_score >= rule.falsegrain_z_limit:
                status = "quarantined"
                mult = 0.0
                quarantined.append(pan_id)
            elif z_score >= rule.tail_soft_z:
                status = "downweighted"
                mult = max(0.35, min(0.95, rule.tail_soft_z / z_score))
                downweighted.append(pan_id)
            else:
                status = "accepted"
                mult = 1.0
                accepted.append(pan_id)

            multipliers[pan_id] = mult
            verdicts.append(
                PanQualityVerdict(
                    pan_id=pan_id,
                    status=status,
                    residual_z=z_score,
                    mean_abs_residual=pan_mean_abs,
                    weight_multiplier=mult,
                    sample_count=len(res_list),
                )
            )

        return GateDecision(
            rule_version=rule.rule_version,
            revision=rule.revision,
            accepted_pans=tuple(accepted),
            downweighted_pans=tuple(downweighted),
            quarantined_pans=tuple(quarantined),
            retracted_pans=tuple(retracted_hits),
            weight_multipliers=multipliers,
            verdicts=tuple(verdicts),
        )

    def verify_commit_guard(
        self,
        *,
        rule_version: str,
        expected_revision: int,
        weight_state: SeedingWeightState,
        ledger_state: LedgerState,
    ) -> None:
        active = ledger_state.active_rule
        if active.status != "active" or rule_version != active.rule_version:
            raise FrozenVersionError(
                f"Commit blocked: rule_version={rule_version} is stale or frozen (active={active.rule_version})"
            )
        if weight_state.rule_version != active.rule_version:
            raise FrozenVersionError(
                f"Weight state version {weight_state.rule_version} mismatches active {active.rule_version}"
            )
        if expected_revision != active.revision:
            raise WalRevisionConflictError(
                f"Expected revision {expected_revision} != active revision {active.revision}"
            )

    def check_cross_batch_parity(
        self,
        *,
        reference_weights: Sequence[float],
        candidate_weights: Sequence[float],
        reference_bias: float,
        candidate_bias: float,
        tolerance: float = 1e-9,
    ) -> ParityCheckReport:
        if len(reference_weights) != len(candidate_weights):
            raise ValueError("Weight vector length mismatch in parity check")
        w_diffs = [abs(a - b) for a, b in zip(reference_weights, candidate_weights)]
        b_diff = abs(reference_bias - candidate_bias)
        max_diff = max(w_diffs + [b_diff], default=0.0)
        return ParityCheckReport(
            passed=max_diff <= tolerance,
            max_abs_diff=max_diff,
            tolerance=tolerance,
            reference_weights=tuple(reference_weights),
            candidate_weights=tuple(candidate_weights),
            reference_bias=reference_bias,
            candidate_bias=candidate_bias,
        )
