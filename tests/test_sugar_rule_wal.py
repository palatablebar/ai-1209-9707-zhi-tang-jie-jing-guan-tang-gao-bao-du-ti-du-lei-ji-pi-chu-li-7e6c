import tempfile
from pathlib import Path
import unittest

from massecuite_grad.sugar_rule_wal import (
    FrozenVersionError,
    IdempotencyMismatchError,
    SugarRuleLedger,
    WalRevisionConflictError,
    compute_batch_digest,
)


def _commit(ledger: SugarRuleLedger, batch_id: str, key: str, digest: str, version: str, exp_rev: int, weights: tuple[float, ...], bias: float, step: int, pans: tuple[str, ...]):
    return ledger.record_batch_commit(
        batch_id=batch_id, idempotency_key=key, payload_digest=digest, rule_version=version,
        expected_revision=exp_rev, weights=weights, bias=bias, step_index=step,
        total_active_weight=6.0, pan_ids=pans,
    )


class TestSugarRuleWal(unittest.TestCase):
    def test_idempotent_commit_returns_deduplicated_without_advancing_revision(self) -> None:
        ledger = SugarRuleLedger(":memory:")
        try:
            digest = compute_batch_digest({"batch": "B1", "items": [1, 2]})
            rec1 = _commit(ledger, "B1", "k1", digest, "pan-seed-v1", 1, (0.1, 0.2, 0.3, 0.4), 0.05, 1, ("PAN-A1", "PAN-A2"))
            self.assertFalse(rec1.deduplicated)
            self.assertEqual(rec1.revision, 2)

            rec2 = _commit(ledger, "B1", "k1", digest, "pan-seed-v1", 1, (0.1, 0.2, 0.3, 0.4), 0.05, 1, ("PAN-A1", "PAN-A2"))
            self.assertTrue(rec2.deduplicated)
            self.assertEqual(rec2.revision, 2)
            self.assertEqual(ledger.get_active_state().active_rule.revision, 2)
        finally:
            ledger.close()

    def test_idempotency_mismatch_raises_on_altered_digest(self) -> None:
        ledger = SugarRuleLedger(":memory:")
        try:
            _commit(ledger, "B1", "k1", "aaa", "pan-seed-v1", 1, (0.1, 0.0, 0.0, 0.0), 0.0, 1, ("PAN-A1",))
            with self.assertRaises(IdempotencyMismatchError):
                _commit(ledger, "B1", "k1", "bbb", "pan-seed-v1", 2, (0.2, 0.0, 0.0, 0.0), 0.0, 1, ("PAN-A1",))
        finally:
            ledger.close()

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        ledger = SugarRuleLedger(":memory:")
        try:
            _commit(ledger, "B1", "k1", "d1", "pan-seed-v1", 1, (0.1, 0.1, 0.1, 0.1), 0.01, 1, ("PAN-A1",))
            with self.assertRaises(WalRevisionConflictError):
                _commit(ledger, "B2", "k2", "d2", "pan-seed-v1", 1, (0.2, 0.2, 0.2, 0.2), 0.02, 2, ("PAN-A2",))
        finally:
            ledger.close()

    def test_rollback_freezes_superseded_batches_and_restores_checkpoint(self) -> None:
        ledger = SugarRuleLedger(":memory:")
        try:
            r1 = _commit(ledger, "B-V1", "k1", "d1", "pan-seed-v1", 1, (0.2, 0.3, 0.1, -0.1), 0.04, 1, ("PAN-A1",))
            v2 = ledger.publish_rule_version("pan-seed-v2", base_lr=0.15, expected_revision=r1.revision)
            _commit(ledger, "B-V2", "k2", "d2", "pan-seed-v2", v2.revision, (0.9, 0.8, 0.7, 0.6), 0.5, 2, ("PAN-B1",))
            rb = ledger.rollback_to_version("pan-seed-v1", reason="drift_detected")
            self.assertEqual(rb.restored_version, "pan-seed-v1")
            self.assertIn("pan-seed-v2", rb.frozen_versions)
            self.assertIn("B-V2", rb.frozen_batches)
            self.assertEqual(rb.restored_checkpoint.weights, (0.2, 0.3, 0.1, -0.1))
            with self.assertRaises(FrozenVersionError):
                _commit(ledger, "B-V2-NEXT", "k3", "d3", "pan-seed-v2", rb.new_revision, (0.1, 0.1, 0.1, 0.1), 0.0, 3, ("PAN-A1",))
        finally:
            ledger.close()

    def test_late_pan_retraction_freezes_dependent_batches_and_blocks_replay(self) -> None:
        ledger = SugarRuleLedger(":memory:")
        try:
            _commit(ledger, "B-SAFE", "ks", "ds", "pan-seed-v1", 1, (0.15, 0.1, 0.05, 0.0), 0.02, 1, ("PAN-A1",))
            _commit(ledger, "B-TAINTED", "kt", "dt", "pan-seed-v1", 2, (0.8, 0.7, 0.6, 0.5), 0.3, 2, ("PAN-LATE",))
            ret = ledger.retract_pan("PAN-LATE", reason="late_lab_contamination")
            self.assertEqual(ret.frozen_batch_ids, ("B-TAINTED",))
            state = ledger.get_active_state()
            self.assertEqual(state.latest_checkpoint.weights, (0.15, 0.1, 0.05, 0.0))
            with self.assertRaises(FrozenVersionError):
                _commit(ledger, "B-REPLAY-LATE", "kr", "dr", "pan-seed-v1", state.active_rule.revision, (0.3, 0.3, 0.3, 0.3), 0.1, 2, ("PAN-LATE",))
        finally:
            ledger.close()

    def test_wal_persists_across_reopen_in_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "wal_test.sqlite3"
            ledger1 = SugarRuleLedger(db_file)
            _commit(ledger1, "B-PERSIST", "kp", "dp", "pan-seed-v1", 1, (0.11, 0.22, 0.33, 0.44), 0.07, 1, ("PAN-A1",))
            ledger1.close()
            ledger2 = SugarRuleLedger(db_file)
            try:
                state = ledger2.get_active_state()
                self.assertEqual(state.active_rule.revision, 2)
                self.assertEqual(state.latest_checkpoint.weights, (0.11, 0.22, 0.33, 0.44))
            finally:
                ledger2.close()


if __name__ == "__main__":
    unittest.main()
