from __future__ import annotations

import math
from typing import Iterable

from massecuite_grad.pan_lot_intake.contracts import MicroBatchSlice, PanReading, canonical_pan_key
from massecuite_grad.sugar_rule_wal.contracts import RuleProfile

from .contracts import (
    AlignedBatchResult,
    AlignedPanSlot,
    BrixAlignConfig,
    ShiftScaleMoments,
)


class BrixMaskAligner:
    """Applies temperature-corrected Brix scaling, sentinel isolation, and zero-masking."""

    def __init__(self, config: BrixAlignConfig | None = None) -> None:
        self._config = config or BrixAlignConfig()

    def _is_sentinel(self, value: float) -> bool:
        for marker in self._config.sentinel_values:
            if abs(value - marker) <= 1e-9:
                return True
        return False

    def _classify_reading(
        self,
        reading: PanReading,
        retracted_pans: set[str],
    ) -> tuple[bool, str]:
        if reading.is_pad or reading.pan_weight <= 0.0:
            return False, "pad_slot"
        if reading.pan_id in retracted_pans:
            return False, "retracted_pan"
        numeric_fields = (
            reading.brix_raw,
            reading.temp_c,
            reading.supersaturation,
            reading.crystal_pct,
            reading.vacuum_kpa,
            reading.seeding_target,
            reading.pan_weight,
        )
        if not all(math.isfinite(val) for val in numeric_fields):
            return False, "non_finite"
        if any(self._is_sentinel(val) for val in numeric_fields[:6]):
            return False, "sentinel_value"
        if not (self._config.min_brix <= reading.brix_raw <= self._config.max_brix):
            return False, "brix_out_of_range"
        if not (self._config.min_temp_c <= reading.temp_c <= self._config.max_temp_c):
            return False, "temp_out_of_range"
        return True, "ok"

    def _extract_raw_vector(self, reading: PanReading, rule: RuleProfile) -> tuple[float, ...]:
        temp_delta = reading.temp_c - rule.reference_temp_c
        brix_corr = reading.brix_raw + rule.brix_temp_coeff * temp_delta
        return (
            brix_corr,
            reading.supersaturation,
            reading.crystal_pct,
            reading.vacuum_kpa,
        )

    def compute_moments(
        self,
        readings: Iterable[PanReading],
        rule: RuleProfile,
        retracted_pans: Iterable[str] = (),
    ) -> ShiftScaleMoments:
        retracted = set(retracted_pans)
        dim = self._config.feature_dim
        active_items: list[tuple[float, tuple[float, ...]]] = []

        for item in sorted(readings, key=canonical_pan_key):
            ok, _ = self._classify_reading(item, retracted)
            if ok:
                active_items.append((item.pan_weight, self._extract_raw_vector(item, rule)))

        if not active_items:
            zeros = (0.0,) * dim
            ones = (max(1.0, rule.min_scale_floor),) * dim
            return ShiftScaleMoments(
                rule_version=rule.rule_version,
                anchors=zeros,
                means=zeros,
                stds=ones,
                total_weight=0.0,
                active_count=0,
            )

        anchors = active_items[0][1]
        total_w = math.fsum(w for w, _ in active_items)
        mean_deltas: list[float] = []
        means: list[float] = []
        for col in range(dim):
            anchor = anchors[col]
            delta_sum = math.fsum(w * (vec[col] - anchor) for w, vec in active_items)
            delta_mean = delta_sum / total_w
            mean_deltas.append(delta_mean)
            means.append(anchor + delta_mean)

        stds: list[float] = []
        floor = max(rule.min_scale_floor, 1e-12)
        for col in range(dim):
            anchor = anchors[col]
            m_delta = mean_deltas[col]
            sq_sum = math.fsum(w * ((vec[col] - anchor - m_delta) ** 2) for w, vec in active_items)
            var = max(0.0, sq_sum / total_w)
            stds.append(max(math.sqrt(var), floor))

        return ShiftScaleMoments(
            rule_version=rule.rule_version,
            anchors=anchors,
            means=tuple(means),
            stds=tuple(stds),
            total_weight=total_w,
            active_count=len(active_items),
        )

    def align_batch(
        self,
        readings: Iterable[PanReading],
        rule: RuleProfile,
        *,
        moments: ShiftScaleMoments | None = None,
        retracted_pans: Iterable[str] = (),
    ) -> AlignedBatchResult:
        ordered = sorted(readings, key=canonical_pan_key)
        retracted = set(retracted_pans)
        if moments is None:
            moments = self.compute_moments(ordered, rule, retracted_pans=retracted)
        elif moments.rule_version != rule.rule_version:
            raise ValueError(
                f"Moments version {moments.rule_version} mismatches rule {rule.rule_version}"
            )

        dim = self._config.feature_dim
        zeros = (0.0,) * dim
        slots: list[AlignedPanSlot] = []
        pad_count = 0
        fault_count = 0
        retracted_count = 0
        reason_counts: dict[str, int] = {}

        for item in ordered:
            ok, reason = self._classify_reading(item, retracted)
            if not ok:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
                if reason == "pad_slot":
                    pad_count += 1
                elif reason == "retracted_pan":
                    retracted_count += 1
                else:
                    fault_count += 1
                slots.append(
                    AlignedPanSlot(
                        pan_id=item.pan_id,
                        lot_id=item.lot_id,
                        sample_ts_ms=item.sample_ts_ms,
                        seq_no=item.seq_no,
                        active=False,
                        reason=reason,
                        effective_weight=0.0,
                        raw_features=zeros,
                        aligned_features=zeros,
                        seeding_target=0.0,
                    )
                )
                continue

            raw_vec = self._extract_raw_vector(item, rule)
            norm_vec = tuple(
                (raw_vec[col] - moments.means[col]) / moments.stds[col]
                for col in range(dim)
            )
            slots.append(
                AlignedPanSlot(
                    pan_id=item.pan_id,
                    lot_id=item.lot_id,
                    sample_ts_ms=item.sample_ts_ms,
                    seq_no=item.seq_no,
                    active=True,
                    reason="ok",
                    effective_weight=float(item.pan_weight),
                    raw_features=raw_vec,
                    aligned_features=norm_vec,
                    seeding_target=float(item.seeding_target),
                )
            )

        active_count = sum(1 for s in slots if s.active)
        return AlignedBatchResult(
            rule_version=rule.rule_version,
            revision=rule.revision,
            slots=tuple(slots),
            moments=moments,
            active_count=active_count,
            pad_count=pad_count,
            fault_count=fault_count,
            retracted_count=retracted_count,
            quarantined_reasons=reason_counts,
        )

    def align_slices(
        self,
        slices: Iterable[MicroBatchSlice],
        rule: RuleProfile,
        *,
        moments: ShiftScaleMoments | None = None,
        retracted_pans: Iterable[str] = (),
    ) -> tuple[AlignedBatchResult, ...]:
        slice_list = tuple(slices)
        if moments is None:
            all_readings = [r for sl in slice_list for r in sl.readings]
            moments = self.compute_moments(all_readings, rule, retracted_pans=retracted_pans)
        return tuple(
            self.align_batch(
                sl.readings,
                rule,
                moments=moments,
                retracted_pans=retracted_pans,
            )
            for sl in slice_list
        )
