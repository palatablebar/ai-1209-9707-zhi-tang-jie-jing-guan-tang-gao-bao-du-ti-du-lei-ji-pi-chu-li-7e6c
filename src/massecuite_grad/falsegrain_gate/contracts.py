from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class PanQualityVerdict:
    pan_id: str
    status: str  # accepted | downweighted | quarantined | retracted
    residual_z: float
    mean_abs_residual: float
    weight_multiplier: float
    sample_count: int


@dataclass(frozen=True, slots=True)
class GateDecision:
    rule_version: str
    revision: int
    accepted_pans: tuple[str, ...]
    downweighted_pans: tuple[str, ...]
    quarantined_pans: tuple[str, ...]
    retracted_pans: tuple[str, ...]
    weight_multipliers: dict[str, float] = field(default_factory=dict)
    verdicts: tuple[PanQualityVerdict, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class ParityCheckReport:
    passed: bool
    max_abs_diff: float
    tolerance: float
    reference_weights: tuple[float, ...]
    candidate_weights: tuple[float, ...]
    reference_bias: float
    candidate_bias: float
