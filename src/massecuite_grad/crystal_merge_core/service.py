from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Iterable, Sequence

from massecuite_grad.brix_mask_align.contracts import AlignedBatchResult, AlignedPanSlot
from massecuite_grad.sugar_rule_wal.contracts import RuleProfile

from .contracts import NormalEquationShard, RidgeSolution


def _to_fraction(value: float) -> Fraction:
    return Fraction(value)


def _to_decimal(value: float) -> Decimal:
    return Decimal(str(value))


class CrystalMergeEngine:
    """Exact Fraction/Decimal weighted least-squares normal-equation shard builder and merger."""

    def __init__(self, feature_dim: int = 4) -> None:
        self._dim = feature_dim

    def empty_shard(self, shard_id: str, rule_version: str) -> NormalEquationShard:
        aug = self._dim + 1
        zero_row = (Fraction(0),) * aug
        return NormalEquationShard(
            shard_id=shard_id,
            rule_version=rule_version,
            feature_dim=self._dim,
            active_count=0,
            total_weight=Fraction(0),
            xtx=(zero_row,) * aug,
            xty=(Fraction(0),) * aug,
            yty=Fraction(0),
            decimal_xty=(Decimal("0"),) * aug,
            pan_ids=(),
        )

    def build_shard_from_slots(
        self,
        slots: Iterable[AlignedPanSlot],
        *,
        shard_id: str,
        rule_version: str,
        weight_multipliers: dict[str, float] | None = None,
    ) -> NormalEquationShard:
        aug = self._dim + 1
        xtx = [[Fraction(0) for _ in range(aug)] for _ in range(aug)]
        xty = [Fraction(0) for _ in range(aug)]
        yty = Fraction(0)
        total_w = Fraction(0)
        dec_xty = [Decimal("0") for _ in range(aug)]
        active_count = 0
        pan_set: set[str] = set()

        with localcontext() as ctx:
            ctx.prec = 34
            for slot in slots:
                if not slot.active or slot.effective_weight <= 0.0:
                    continue
                mult = 1.0 if weight_multipliers is None else float(weight_multipliers.get(slot.pan_id, 1.0))
                if mult <= 0.0:
                    continue
                eff_w = slot.effective_weight * mult
                w_frac = _to_fraction(eff_w)
                w_dec = _to_decimal(eff_w)

                vec_frac = [_to_fraction(v) for v in slot.aligned_features] + [Fraction(1)]
                vec_dec = [_to_decimal(v) for v in slot.aligned_features] + [Decimal("1")]
                y_frac = _to_fraction(slot.seeding_target)
                y_dec = _to_decimal(slot.seeding_target)

                active_count += 1
                total_w += w_frac
                yty += w_frac * y_frac * y_frac
                pan_set.add(slot.pan_id)

                for r in range(aug):
                    wr_frac = w_frac * vec_frac[r]
                    xty[r] += wr_frac * y_frac
                    dec_xty[r] += w_dec * vec_dec[r] * y_dec
                    for c in range(r, aug):
                        xtx[r][c] += wr_frac * vec_frac[c]

        for r in range(aug):
            for c in range(r):
                xtx[r][c] = xtx[c][r]

        return NormalEquationShard(
            shard_id=shard_id,
            rule_version=rule_version,
            feature_dim=self._dim,
            active_count=active_count,
            total_weight=total_w,
            xtx=tuple(tuple(row) for row in xtx),
            xty=tuple(xty),
            yty=yty,
            decimal_xty=tuple(dec_xty),
            pan_ids=tuple(sorted(pan_set)),
        )

    def build_shard(
        self,
        aligned: AlignedBatchResult,
        *,
        shard_id: str,
        weight_multipliers: dict[str, float] | None = None,
    ) -> NormalEquationShard:
        return self.build_shard_from_slots(
            aligned.slots,
            shard_id=shard_id,
            rule_version=aligned.rule_version,
            weight_multipliers=weight_multipliers,
        )

    def merge_shards(
        self,
        shards: Iterable[NormalEquationShard],
        *,
        merged_id: str = "merged",
        rule_version: str | None = None,
    ) -> NormalEquationShard:
        shard_list = list(shards)
        if not shard_list:
            if rule_version is None:
                raise ValueError("rule_version required when merging empty shard list")
            return self.empty_shard(merged_id, rule_version)

        target_ver = rule_version or shard_list[0].rule_version
        aug = self._dim + 1
        xtx = [[Fraction(0) for _ in range(aug)] for _ in range(aug)]
        xty = [Fraction(0) for _ in range(aug)]
        yty = Fraction(0)
        total_w = Fraction(0)
        dec_xty = [Decimal("0") for _ in range(aug)]
        active_count = 0
        pan_set: set[str] = set()

        with localcontext() as ctx:
            ctx.prec = 34
            for shard in shard_list:
                if shard.rule_version != target_ver:
                    raise ValueError(
                        f"Cannot merge shard {shard.shard_id} version {shard.rule_version} into {target_ver}"
                    )
                if shard.feature_dim != self._dim:
                    raise ValueError(f"Feature dim mismatch: {shard.feature_dim} != {self._dim}")
                active_count += shard.active_count
                total_w += shard.total_weight
                yty += shard.yty
                pan_set.update(shard.pan_ids)
                for r in range(aug):
                    xty[r] += shard.xty[r]
                    dec_xty[r] += shard.decimal_xty[r]
                    for c in range(aug):
                        xtx[r][c] += shard.xtx[r][c]

        return NormalEquationShard(
            shard_id=merged_id,
            rule_version=target_ver,
            feature_dim=self._dim,
            active_count=active_count,
            total_weight=total_w,
            xtx=tuple(tuple(row) for row in xtx),
            xty=tuple(xty),
            yty=yty,
            decimal_xty=tuple(dec_xty),
            pan_ids=tuple(sorted(pan_set)),
        )

    def subtract_shard(
        self,
        total_shard: NormalEquationShard,
        retracted_shard: NormalEquationShard,
        *,
        result_id: str = "retracted-residual",
    ) -> NormalEquationShard:
        if total_shard.rule_version != retracted_shard.rule_version:
            raise ValueError("Version mismatch during shard retraction")
        aug = self._dim + 1
        with localcontext() as ctx:
            ctx.prec = 34
            xtx = tuple(
                tuple(total_shard.xtx[r][c] - retracted_shard.xtx[r][c] for c in range(aug))
                for r in range(aug)
            )
            xty = tuple(total_shard.xty[r] - retracted_shard.xty[r] for r in range(aug))
            dec_xty = tuple(total_shard.decimal_xty[r] - retracted_shard.decimal_xty[r] for r in range(aug))
        remaining_pans = tuple(p for p in total_shard.pan_ids if p not in set(retracted_shard.pan_ids))
        return NormalEquationShard(
            shard_id=result_id,
            rule_version=total_shard.rule_version,
            feature_dim=self._dim,
            active_count=max(0, total_shard.active_count - retracted_shard.active_count),
            total_weight=max(Fraction(0), total_shard.total_weight - retracted_shard.total_weight),
            xtx=xtx,
            xty=xty,
            yty=max(Fraction(0), total_shard.yty - retracted_shard.yty),
            decimal_xty=dec_xty,
            pan_ids=remaining_pans,
        )

    def solve_ridge(
        self,
        shard: NormalEquationShard,
        rule: RuleProfile,
    ) -> RidgeSolution:
        if shard.rule_version != rule.rule_version:
            raise ValueError(
                f"Shard rule_version {shard.rule_version} != active rule {rule.rule_version}"
            )
        if shard.active_count == 0 or shard.total_weight <= 0:
            zeros_f = (0.0,) * self._dim
            zeros_q = (Fraction(0),) * self._dim
            return RidgeSolution(
                rule_version=rule.rule_version,
                weights=zeros_f,
                bias=0.0,
                exact_weights=zeros_q,
                exact_bias=Fraction(0),
                total_weight=0.0,
                active_count=0,
                fraction_decimal_gap=0.0,
                solved=False,
            )

        aug = self._dim + 1
        ridge_q = Fraction(Decimal(str(rule.ridge_lambda)))
        bias_damp = Fraction(1, 1_000_000_000)

        mat = [[shard.xtx[r][c] for c in range(aug)] for r in range(aug)]
        rhs = [shard.xty[r] for r in range(aug)]
        for d in range(self._dim):
            mat[d][d] += ridge_q * shard.total_weight
        mat[self._dim][self._dim] += bias_damp

        for col in range(aug):
            pivot = max(range(col, aug), key=lambda r: abs(mat[r][col]))
            if mat[pivot][col] == 0:
                raise ZeroDivisionError("Singular normal equations matrix")
            if pivot != col:
                mat[col], mat[pivot] = mat[pivot], mat[col]
                rhs[col], rhs[pivot] = rhs[pivot], rhs[col]
            piv_val = mat[col][col]
            for c in range(col, aug):
                mat[col][c] /= piv_val
            rhs[col] /= piv_val
            for r in range(aug):
                if r == col or mat[r][col] == 0:
                    continue
                factor = mat[r][col]
                for c in range(col, aug):
                    mat[r][c] -= factor * mat[col][c]
                rhs[r] -= factor * rhs[col]

        gap = max(
            abs(float(shard.xty[i]) - float(shard.decimal_xty[i]))
            for i in range(aug)
        )
        exact_w = tuple(rhs[: self._dim])
        exact_b = rhs[self._dim]
        return RidgeSolution(
            rule_version=rule.rule_version,
            weights=tuple(float(v) for v in exact_w),
            bias=float(exact_b),
            exact_weights=exact_w,
            exact_bias=exact_b,
            total_weight=float(shard.total_weight),
            active_count=shard.active_count,
            fraction_decimal_gap=gap,
            solved=True,
        )

    def evaluate_slots_residuals(
        self,
        slots: Sequence[AlignedPanSlot],
        weights: Sequence[float],
        bias: float,
    ) -> dict[str, list[float]]:
        per_pan: dict[str, list[float]] = {}
        for slot in slots:
            if not slot.active or slot.effective_weight <= 0.0:
                continue
            pred = bias + sum(w * x for w, x in zip(weights, slot.aligned_features))
            per_pan.setdefault(slot.pan_id, []).append(slot.seeding_target - pred)
        return per_pan
