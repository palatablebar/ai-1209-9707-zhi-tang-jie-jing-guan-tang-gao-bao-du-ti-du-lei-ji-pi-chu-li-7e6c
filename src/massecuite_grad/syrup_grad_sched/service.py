from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import math
from typing import Iterable

from massecuite_grad.crystal_merge_core.contracts import NormalEquationShard
from massecuite_grad.crystal_merge_core.service import CrystalMergeEngine
from massecuite_grad.sugar_rule_wal.contracts import RuleProfile

from .contracts import (
    GradStepReceipt,
    SeedingWeightState,
    UnnormalizedGradChunk,
)


class SyrupGradScheduler:
    """Accumulates unnormalized exact gradients across shards and applies clipped versioned steps."""

    def __init__(self, feature_dim: int = 4) -> None:
        self._dim = feature_dim

    def initial_state(self, rule: RuleProfile) -> SeedingWeightState:
        return SeedingWeightState(
            rule_version=rule.rule_version,
            revision=rule.revision,
            step_index=0,
            weights=(0.0,) * self._dim,
            bias=0.0,
        )

    def accumulate_unnormalized_gradient(
        self,
        shard: NormalEquationShard,
        state: SeedingWeightState,
        rule: RuleProfile,
    ) -> UnnormalizedGradChunk:
        if shard.rule_version != rule.rule_version or state.rule_version != rule.rule_version:
            raise ValueError(
                f"Version mismatch: shard={shard.rule_version}, state={state.rule_version}, rule={rule.rule_version}"
            )
        if shard.active_count == 0 or shard.total_weight <= 0:
            return UnnormalizedGradChunk(
                rule_version=rule.rule_version,
                feature_dim=self._dim,
                grad_sum_w=(Fraction(0),) * self._dim,
                grad_sum_b=Fraction(0),
                total_weight=Fraction(0),
                active_count=0,
            )

        aug = self._dim + 1
        theta = [Fraction(w) for w in state.weights] + [Fraction(state.bias)]
        ridge_q = Fraction(Decimal(str(rule.ridge_lambda)))
        grad_aug: list[Fraction] = []
        for r in range(aug):
            row_dot = sum((shard.xtx[r][c] * theta[c] for c in range(aug)), Fraction(0))
            g_r = row_dot - shard.xty[r]
            if r < self._dim:
                g_r += ridge_q * shard.total_weight * theta[r]
            grad_aug.append(g_r)

        return UnnormalizedGradChunk(
            rule_version=rule.rule_version,
            feature_dim=self._dim,
            grad_sum_w=tuple(grad_aug[: self._dim]),
            grad_sum_b=grad_aug[self._dim],
            total_weight=shard.total_weight,
            active_count=shard.active_count,
        )

    def merge_gradient_chunks(
        self,
        chunks: Iterable[UnnormalizedGradChunk],
        rule_version: str,
    ) -> UnnormalizedGradChunk:
        chunk_list = list(chunks)
        if not chunk_list:
            return UnnormalizedGradChunk(
                rule_version=rule_version,
                feature_dim=self._dim,
                grad_sum_w=(Fraction(0),) * self._dim,
                grad_sum_b=Fraction(0),
                total_weight=Fraction(0),
                active_count=0,
            )
        acc_w = [Fraction(0)] * self._dim
        acc_b = Fraction(0)
        total_w = Fraction(0)
        active = 0
        for ch in chunk_list:
            if ch.rule_version != rule_version:
                raise ValueError(f"Chunk version {ch.rule_version} != {rule_version}")
            total_w += ch.total_weight
            active += ch.active_count
            acc_b += ch.grad_sum_b
            for idx in range(self._dim):
                acc_w[idx] += ch.grad_sum_w[idx]
        return UnnormalizedGradChunk(
            rule_version=rule_version,
            feature_dim=self._dim,
            grad_sum_w=tuple(acc_w),
            grad_sum_b=acc_b,
            total_weight=total_w,
            active_count=active,
        )

    def step_weights(
        self,
        chunk: UnnormalizedGradChunk,
        state: SeedingWeightState,
        rule: RuleProfile,
    ) -> tuple[SeedingWeightState, GradStepReceipt]:
        if chunk.rule_version != rule.rule_version or state.rule_version != rule.rule_version:
            raise ValueError(
                f"Version mismatch in step_weights: chunk={chunk.rule_version}, state={state.rule_version}, rule={rule.rule_version}"
            )
        if chunk.active_count == 0 or chunk.total_weight <= 0:
            receipt = GradStepReceipt(
                rule_version=rule.rule_version,
                revision=state.revision,
                step_index=state.step_index,
                lr_used=0.0,
                raw_grad_norm=0.0,
                clipped=False,
                applied=False,
                pre_weights=state.weights,
                post_weights=state.weights,
                pre_bias=state.bias,
                post_bias=state.bias,
                total_weight=0.0,
            )
            return state, receipt

        mean_g_w = [float(g / chunk.total_weight) for g in chunk.grad_sum_w]
        mean_g_b = float(chunk.grad_sum_b / chunk.total_weight)
        raw_norm = math.sqrt(sum(v * v for v in mean_g_w) + mean_g_b * mean_g_b)
        max_norm = max(rule.max_grad_norm, 1e-9)
        clipped = raw_norm > max_norm
        scale = (max_norm / raw_norm) if clipped else 1.0

        lr = rule.base_lr / (1.0 + rule.lr_decay * state.step_index)
        new_weights = tuple(
            state.weights[i] - lr * mean_g_w[i] * scale
            for i in range(self._dim)
        )
        new_bias = state.bias - lr * mean_g_b * scale
        next_state = SeedingWeightState(
            rule_version=rule.rule_version,
            revision=state.revision,
            step_index=state.step_index + 1,
            weights=new_weights,
            bias=new_bias,
        )
        receipt = GradStepReceipt(
            rule_version=rule.rule_version,
            revision=state.revision,
            step_index=state.step_index,
            lr_used=lr,
            raw_grad_norm=raw_norm,
            clipped=clipped,
            applied=True,
            pre_weights=state.weights,
            post_weights=new_weights,
            pre_bias=state.bias,
            post_bias=new_bias,
            total_weight=float(chunk.total_weight),
        )
        return next_state, receipt

    def step_via_shards(
        self,
        shards: Iterable[NormalEquationShard],
        state: SeedingWeightState,
        rule: RuleProfile,
        *,
        merge_engine: CrystalMergeEngine | None = None,
    ) -> tuple[SeedingWeightState, GradStepReceipt]:
        chunks = [self.accumulate_unnormalized_gradient(s, state, rule) for s in shards]
        merged_chunk = self.merge_gradient_chunks(chunks, rule.rule_version)
        if merge_engine is not None and len(chunks) > 1:
            _ = merge_engine.empty_shard("verify", rule.rule_version)
        return self.step_weights(merged_chunk, state, rule)
