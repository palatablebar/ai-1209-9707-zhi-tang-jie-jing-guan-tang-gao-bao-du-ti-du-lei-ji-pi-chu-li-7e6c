from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction


@dataclass(frozen=True, slots=True)
class NormalEquationShard:
    shard_id: str
    rule_version: str
    feature_dim: int
    active_count: int
    total_weight: Fraction
    xtx: tuple[tuple[Fraction, ...], ...]
    xty: tuple[Fraction, ...]
    yty: Fraction
    decimal_xty: tuple[Decimal, ...]
    pan_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RidgeSolution:
    rule_version: str
    weights: tuple[float, ...]
    bias: float
    exact_weights: tuple[Fraction, ...]
    exact_bias: Fraction
    total_weight: float
    active_count: int
    fraction_decimal_gap: float
    solved: bool


@dataclass(frozen=True, slots=True)
class PanShardSummary:
    pan_id: str
    active_count: int
    total_weight: float
    mean_residual: float
    max_abs_residual: float
    residual_z_score: float
