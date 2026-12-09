import threading
import unittest

from massecuite_grad.brix_replay_bench import BrixReplayVerifier
from massecuite_grad.http_api import PanHttpRouter
from massecuite_grad.pan_audit_check import PanCalibrationWorkbench
from massecuite_grad.pan_recovery_coordinator import PanRecoveryCoordinator
from massecuite_grad.sugar_rule_wal import (
    FrozenVersionError,
    StaleRecoveryEpochError,
    SugarRuleLedger,
)
from massecuite_grad.syrup_grad_sched.contracts import SeedingWeightState

FAULTY_PAN = "PAN-B1"
BASE_TS = 1_700_000_000_000


def _window(items: int) -> int:
    return BASE_TS + items * 200 + 1000


class TestPanRecoveryCoordinator(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = BrixReplayVerifier()
        self.ledger = SugarRuleLedger(":memory:")
        self.wb = PanCalibrationWorkbench(self.ledger)
        self.ref_ledger = SugarRuleLedger(":memory:")
        self.ref_wb = PanCalibrationWorkbench(self.ref_ledger)
        self.coordinator = PanRecoveryCoordinator(self.wb)

    def tearDown(self) -> None:
        self.wb.close()
        self.ref_wb.close()

    def _build_parallel_ledgers(self, *, batches: int, items: int, seed: int, clean_at: tuple[int, ...] = ()):
        lots, ids = [], []
        window = _window(items)
        for idx in range(batches):
            lot = self.verifier.generate_synthetic_lot(item_count=items, seed=seed + idx * 101)
            if idx in clean_at:
                lot = [r for r in lot if r.pan_id != FAULTY_PAN]
            lots.append(lot)
            batch_id = f"REC-{idx + 1:02d}"
            ids.append(batch_id)
            self.wb.submit_pan_batch(
                batch_id=batch_id, raw_records=lot,
                window_start_ms=BASE_TS, window_end_ms=window, batch_size=8,
            )
            self.ref_wb.submit_pan_batch(
                batch_id=batch_id,
                raw_records=[r for r in lot if r.pan_id != FAULTY_PAN],
                window_start_ms=BASE_TS, window_end_ms=window, batch_size=8,
            )
        return lots, ids, window

    def _reference_prefixes(self, ids, window):
        """Never-faulted reference prefixes preserving healthy-pan gate multipliers."""
        rule = self.ref_ledger.get_active_state().active_rule
        running = SeedingWeightState(
            rule.rule_version, rule.revision, 0,
            (0.0,) * len(self.ref_ledger.get_active_state().latest_checkpoint.weights), 0.0,
        )
        prefixes = []
        for batch_id in ids:
            fa = self.wb.get_artifact(batch_id)
            ra = self.ref_wb.get_artifact(batch_id)
            healthy = {p: m for p, m in fa.weight_multipliers.items() if p != FAULTY_PAN}
            slices = self.ref_wb.ingestor.slice_micro_batches(
                ra.accepted, batch_size=ra.batch_size, pad_to_full=ra.pad_to_full,
                window_end_ms=ra.window_end_ms,
            )
            aligned = self.ref_wb.aligner.align_slices(slices, rule, moments=ra.moments)
            shards = [
                self.ref_wb.merger.build_shard(
                    al, shard_id=f"ref-{batch_id}-{i}", weight_multipliers=healthy,
                )
                for i, al in enumerate(aligned)
            ]
            nxt, _ = self.ref_wb.scheduler.step_via_shards(shards, running, rule)
            running = SeedingWeightState(
                rule.rule_version, rule.revision, nxt.step_index, nxt.weights, nxt.bias,
            )
            prefixes.append((nxt.weights, nxt.bias))
        return prefixes

    def test_rollback_freezes_full_suffix_not_only_tainted_batches(self) -> None:
        self._build_parallel_ledgers(batches=4, items=24, seed=41, clean_at=(1, 3))
        rb = self.wb.rollback_policy(
            target_version="pan-seed-v1", retract_pans=(FAULTY_PAN,), reason="refractometer",
        )
        # All four batches freeze: healthy suffix batches accumulated on tainted lineage.
        self.assertEqual(sorted(rb.frozen_batches), ["REC-01", "REC-02", "REC-03", "REC-04"])
        plan = self.coordinator.build_recovery_plan()
        classes = {i.batch_id: i.classification for i in plan.items}
        self.assertEqual(classes["REC-01"], "tainted")
        self.assertEqual(classes["REC-02"], "clean")
        self.assertEqual(classes["REC-03"], "tainted")
        self.assertEqual(classes["REC-04"], "clean")
        self.assertEqual(plan.blocked_batches, ())

    def test_recovered_weights_equal_never_faulted_reference_for_every_segment(self) -> None:
        _, ids, window = self._build_parallel_ledgers(
            batches=5, items=20, seed=53, clean_at=(2,),
        )
        self.wb.rollback_policy(
            target_version="pan-seed-v1", retract_pans=(FAULTY_PAN,), reason="refractometer",
        )
        plan = self.coordinator.build_recovery_plan()
        prefixes = self._reference_prefixes(ids, window)
        for ordinal in range(1, len(ids) + 1):
            results, _, _ = self.coordinator.preview_recovery(plan, max_batches=ordinal)
            head = results[-1]
            ref_w, ref_b = prefixes[ordinal - 1]
            self.assertEqual(head.weights, ref_w)
            self.assertEqual(head.bias, ref_b)
            self.assertLessEqual(head.max_parity_diff, 1e-12)

    def test_execute_recovery_installs_checkpoints_and_unfreezes_batches(self) -> None:
        _, ids, _ = self._build_parallel_ledgers(batches=3, items=18, seed=61)
        self.wb.rollback_policy(
            target_version="pan-seed-v1", retract_pans=(FAULTY_PAN,), reason="refractometer",
        )
        plan = self.coordinator.build_recovery_plan()
        prefixes = self._reference_prefixes(ids, _window(18))
        txn = self.coordinator.execute_recovery(
            plan, reference_weights=prefixes[-1][0], reference_bias=prefixes[-1][1],
        )
        self.assertFalse(txn.stale)
        self.assertEqual(txn.final_weights, prefixes[-1][0])
        self.assertEqual(txn.final_bias, prefixes[-1][1])
        state = self.ledger.get_active_state()
        self.assertEqual(state.recovered_batches, tuple(ids))
        self.assertEqual(state.frozen_batches, ())
        events = self.ledger.list_recovery_events()
        self.assertEqual([e.batch_id for e in events], ids)
        # New commits after recovery work and keep the faulty pan isolated.
        lot = self.verifier.generate_synthetic_lot(item_count=16, seed=700)
        out = self.wb.submit_pan_batch(
            batch_id="POST-REC", raw_records=lot,
            window_start_ms=BASE_TS, window_end_ms=_window(16), batch_size=8,
        )
        self.assertIn(FAULTY_PAN, out.reconciliation.retracted_pans)
        self.assertGreater(out.reconciliation.retracted_slots_isolated, 0)

    def test_segmented_release_prefixes_are_stable_and_system_decided(self) -> None:
        _, ids, _ = self._build_parallel_ledgers(batches=4, items=16, seed=71)
        self.wb.rollback_policy(
            target_version="pan-seed-v1", retract_pans=(FAULTY_PAN,), reason="refractometer",
        )
        plan = self.coordinator.build_recovery_plan()
        windows = plan.release_windows
        self.assertEqual(
            [list(w) for w in windows],
            [list(ids[: k + 1]) for k in range(len(ids))],
        )
        # Releasing a shorter segment first must not change already-released weights.
        first, _, _ = self.coordinator.preview_recovery(plan, max_batches=2)
        second, _, _ = self.coordinator.preview_recovery(plan, max_batches=3)
        self.assertEqual(first[0].weights, second[0].weights)
        self.assertEqual(first[1].weights, second[1].weights)

    def test_concurrent_commit_invalidates_recovery_epoch_and_old_result_never_takes_effect(self) -> None:
        _, ids, _ = self._build_parallel_ledgers(batches=3, items=16, seed=83)
        self.wb.rollback_policy(
            target_version="pan-seed-v1", retract_pans=(FAULTY_PAN,), reason="refractometer",
        )
        plan = self.coordinator.build_recovery_plan()
        snapshot_epoch = plan.epoch
        # Another mutation lands while the recovery plan is in flight.
        probe_lot = self.verifier.generate_synthetic_lot(item_count=10, seed=831)
        clean_lot = [r for r in probe_lot if r.pan_id != FAULTY_PAN]
        self.wb.submit_pan_batch(
            batch_id="RACER", raw_records=clean_lot,
            window_start_ms=BASE_TS, window_end_ms=_window(10), batch_size=8,
        )
        txn = self.coordinator.execute_recovery(plan)
        self.assertTrue(txn.stale)
        self.assertEqual(txn.plan_epoch, snapshot_epoch)
        self.assertNotEqual(txn.finalized_epoch, snapshot_epoch)
        # No recovery checkpoints were installed; frozen batches remain frozen.
        state = self.ledger.get_active_state()
        self.assertEqual(state.recovered_batches, ())
        self.assertEqual(set(state.frozen_batches), set(ids))

    def test_finalize_recovery_raises_stale_epoch_error_directly(self) -> None:
        _, ids, _ = self._build_parallel_ledgers(batches=2, items=14, seed=91)
        self.wb.rollback_policy(
            target_version="pan-seed-v1", retract_pans=(FAULTY_PAN,), reason="refractometer",
        )
        plan = self.coordinator.build_recovery_plan()
        self.ledger.publish_rule_version("pan-seed-v-epoch-probe")
        with self.assertRaises(StaleRecoveryEpochError):
            self.ledger.finalize_recovery(
                recovery_id="DIRECT-STALE", expected_epoch=plan.epoch,
                restored_version=plan.restored_version, retracted_pans=plan.retracted_pans,
                replays=(),
            )

    def test_missing_artifact_blocks_batch_and_remaining_suffix(self) -> None:
        _, ids, _ = self._build_parallel_ledgers(batches=4, items=14, seed=101)
        self.wb.rollback_policy(
            target_version="pan-seed-v1", retract_pans=(FAULTY_PAN,), reason="refractometer",
        )
        # Simulate an in-process artifact lost after process restart (ledger row still frozen).
        del self.wb._artifacts[ids[1]]
        plan = self.coordinator.build_recovery_plan()
        self.assertEqual(plan.blocked_batches, (ids[1],))
        recoverable = list(plan.recoverable_batches)
        self.assertEqual(recoverable, [ids[0], ids[2], ids[3]])
        txn = self.coordinator.execute_recovery(plan)
        self.assertFalse(txn.stale)
        self.assertIn(ids[1], txn.blocked_batches)
        self.assertNotIn(ids[1], self.ledger.get_active_state().recovered_batches)

    def test_padding_slots_do_not_change_recovered_weights(self) -> None:
        # Same records, different batch sizes => different padding counts; recovered
        # weights must be identical because pad slots carry zero effective weight.
        lot = self.verifier.generate_synthetic_lot(item_count=22, seed=113)
        clean = [r for r in lot if r.pan_id != FAULTY_PAN]
        results = {}
        for batch_size in (4, 7, 11):
            ledger = SugarRuleLedger(":memory:")
            wb = PanCalibrationWorkbench(ledger)
            try:
                wb.submit_pan_batch(
                    batch_id=f"PAD-{batch_size}", raw_records=lot,
                    window_start_ms=BASE_TS, window_end_ms=_window(22), batch_size=batch_size,
                )
                wb.rollback_policy(
                    target_version="pan-seed-v1", retract_pans=(FAULTY_PAN,), reason="pad",
                )
                plan = PanRecoveryCoordinator(wb).build_recovery_plan()
                replayed, end_state, _ = PanRecoveryCoordinator(wb).preview_recovery(plan)
                results[batch_size] = (end_state.weights, end_state.bias, replayed[0].step_index)
            finally:
                wb.close()
        self.assertEqual(results[4], results[7])
        self.assertEqual(results[7], results[11])

    def test_recovery_runs_under_workbench_lock_under_thread_contention(self) -> None:
        _, ids, _ = self._build_parallel_ledgers(batches=6, items=14, seed=127)
        self.wb.rollback_policy(
            target_version="pan-seed-v1", retract_pans=(FAULTY_PAN,), reason="refractometer",
        )
        plan = self.coordinator.build_recovery_plan()
        errors: list[Exception] = []

        def racer() -> None:
            try:
                for k in range(5):
                    lot = self.verifier.generate_synthetic_lot(item_count=8, seed=900 + k)
                    try:
                        self.wb.submit_pan_batch(
                            batch_id=f"RACE-{k}", raw_records=lot,
                            window_start_ms=BASE_TS, window_end_ms=_window(8), batch_size=8,
                        )
                    except FrozenVersionError:
                        pass
            except Exception as exc:  # pragma: no cover - surfaced as test failure
                errors.append(exc)

        thread = threading.Thread(target=racer)
        thread.start()
        txn = self.coordinator.execute_recovery(plan)
        thread.join(timeout=5)
        self.assertFalse(errors)
        # Either the racer's commits landed first (epoch moved -> stale, no old result)
        # or recovery won the lock and installed; both are valid, never a partial state.
        if not txn.stale:
            self.assertEqual(self.ledger.get_active_state().recovered_batches, tuple(ids))
        else:
            self.assertEqual(self.ledger.get_active_state().recovered_batches, ())

    def test_http_recovery_plan_and_execute_routes(self) -> None:
        self._build_parallel_ledgers(batches=3, items=16, seed=149)
        router = PanHttpRouter(self.wb)
        self.wb.rollback_policy(
            target_version="pan-seed-v1", retract_pans=(FAULTY_PAN,), reason="http",
        )
        code, plan_body = router.dispatch("GET", "/api/v1/pan/recovery/plan")
        self.assertEqual(code, 200)
        self.assertEqual(len(plan_body["items"]), 3)
        self.assertEqual(plan_body["blocked_batches"], [])
        code2, exec_body = router.dispatch(
            "POST", "/api/v1/pan/recovery/execute", b"{}",
        )
        self.assertEqual(code2, 200)
        self.assertFalse(exec_body["stale"])
        self.assertEqual(len(exec_body["replayed"]), 3)
        code3, state = router.dispatch("GET", "/api/v1/pan/state")
        self.assertEqual(code3, 200)
        self.assertEqual(len(state["recovered_batches"]), 3)
        self.assertIn("recovery_epoch", state)

    def test_large_offset_recovery_matches_zero_offset_reference(self) -> None:
        # Large baseline shift must not perturb recovered weights (anchor/scale invariant).
        base_lot = self.verifier.generate_synthetic_lot(item_count=24, seed=157)
        shifted_lot = self.verifier.generate_synthetic_lot(
            item_count=24, seed=157, brix_offset=1_000_000.0,
        )
        endings = []
        for lot in (base_lot, shifted_lot):
            ledger = SugarRuleLedger(":memory:")
            wb = PanCalibrationWorkbench(ledger)
            try:
                wb.submit_pan_batch(
                    batch_id="OFF", raw_records=lot,
                    window_start_ms=BASE_TS, window_end_ms=_window(24), batch_size=8,
                )
                wb.rollback_policy(
                    target_version="pan-seed-v1", retract_pans=(FAULTY_PAN,), reason="off",
                )
                _, end_state, _ = PanRecoveryCoordinator(wb).preview_recovery(
                    PanRecoveryCoordinator(wb).build_recovery_plan(),
                )
                endings.append((end_state.weights, end_state.bias))
            finally:
                wb.close()
        for a, b in zip(endings[0][0], endings[1][0]):
            self.assertAlmostEqual(a, b, places=9)
        self.assertAlmostEqual(endings[0][1], endings[1][1], places=9)


if __name__ == "__main__":
    unittest.main()
