from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True, slots=True)
class SeedingWeightState:
    rule_version: str
    revision: int
    step_index: int
    weights: tuple[float, ...]
    bias: float


@dataclass(frozen=True, slots=True)
class UnnormalizedGradChunk:
    rule_version: str
    feature_dim: int
    grad_sum_w: tuple[Fraction, ...]
    grad_sum_b: Fraction
    total_weight: Fraction
    active_count: int


@dataclass(frozen=True, slots=True)
class GradStepReceipt:
    rule_version: str
    revision: int
    step_index: int
    lr_used: float
    raw_grad_norm: float
    clipped: bool
    applied: bool
    pre_weights: tuple[float, ...]
    post_weights: tuple[float, ...]
    pre_bias: float
    post_bias: float
    total_weight: float
