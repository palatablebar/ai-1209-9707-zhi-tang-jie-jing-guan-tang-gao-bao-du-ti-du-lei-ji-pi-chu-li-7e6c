from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Iterable, Sequence

from .contracts import (
    AuditEntry,
    CheckpointSnapshot,
    CommitReceipt,
    FrozenVersionError,
    IdempotencyMismatchError,
    LedgerState,
    RecoveredBatchEntry,
    RecoveryFinalization,
    RetractionRecord,
    RollbackOutcome,
    RuleProfile,
    StaleRecoveryEpochError,
    WalRevisionConflictError,
)

EPOCH_META_KEY = "recovery_epoch"


def compute_batch_digest(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class SugarRuleLedger:
    """SQLite WAL ledger for crystallization rule versions, checkpoints, and retractions."""

    def __init__(self, db_path: str | Path = ":memory:", default_dims: int = 4) -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._default_dims = default_dims
        self._init_schema()
        self._seed_initial_state()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS rule_versions (
                rule_version TEXT PRIMARY KEY, revision INTEGER NOT NULL,
                reference_temp_c REAL NOT NULL, brix_temp_coeff REAL NOT NULL,
                min_scale_floor REAL NOT NULL, ridge_lambda TEXT NOT NULL,
                base_lr REAL NOT NULL, lr_decay REAL NOT NULL,
                max_grad_norm REAL NOT NULL, falsegrain_z_limit REAL NOT NULL,
                tail_soft_z REAL NOT NULL, status TEXT NOT NULL, created_seq INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS pan_checkpoints (
                checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
                rule_version TEXT NOT NULL, revision INTEGER NOT NULL, step_index INTEGER NOT NULL,
                weights_json TEXT NOT NULL, bias REAL NOT NULL,
                total_active_weight REAL NOT NULL, status TEXT NOT NULL, source_batch_id TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS batch_commits (
                batch_id TEXT PRIMARY KEY, idempotency_key TEXT NOT NULL, payload_digest TEXT NOT NULL,
                rule_version TEXT NOT NULL, revision INTEGER NOT NULL, checkpoint_id INTEGER NOT NULL,
                pan_ids_json TEXT NOT NULL, status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS pan_retractions (
                pan_id TEXT PRIMARY KEY, reason TEXT NOT NULL,
                retracted_at_rev INTEGER NOT NULL, frozen_batches_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_trails (
                seq_id INTEGER PRIMARY KEY AUTOINCREMENT, audit_id TEXT NOT NULL, batch_id TEXT NOT NULL,
                rule_version TEXT NOT NULL, revision INTEGER NOT NULL, action TEXT NOT NULL,
                pre_weights_json TEXT NOT NULL, post_weights_json TEXT NOT NULL,
                max_parity_diff REAL NOT NULL, quarantined_pans_json TEXT NOT NULL,
                retracted_pans_json TEXT NOT NULL, summary_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ledger_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS recovery_events (
                seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                recovery_id TEXT NOT NULL, epoch INTEGER NOT NULL, revision INTEGER NOT NULL,
                restored_version TEXT NOT NULL, batch_id TEXT NOT NULL, classification TEXT NOT NULL,
                checkpoint_id INTEGER NOT NULL, retracted_pans_json TEXT NOT NULL,
                weights_json TEXT NOT NULL, bias REAL NOT NULL, total_active_weight REAL NOT NULL
            );
            """
        )

    def _current_epoch_locked(self) -> int:
        row = self._conn.execute(
            "SELECT value FROM ledger_meta WHERE key = ?", (EPOCH_META_KEY,)
        ).fetchone()
        return 0 if row is None else int(row["value"])

    def _bump_epoch_locked(self) -> int:
        """Advance the monotonic recovery epoch. Must run inside an open write transaction."""
        next_epoch = self._current_epoch_locked() + 1
        self._conn.execute(
            "INSERT OR REPLACE INTO ledger_meta VALUES (?, ?)", (EPOCH_META_KEY, str(next_epoch))
        )
        return next_epoch

    def current_recovery_epoch(self) -> int:
        return self._current_epoch_locked()

    def list_frozen_batches(self) -> tuple[str, ...]:
        """Frozen batch ids in original commit (revision) order."""
        rows = self._conn.execute(
            "SELECT batch_id FROM batch_commits WHERE status = 'frozen' "
            "ORDER BY revision ASC, batch_id ASC"
        ).fetchall()
        return tuple(str(r["batch_id"]) for r in rows)

    def get_commit_pan_ids(self, batch_id: str) -> tuple[str, ...]:
        row = self._conn.execute(
            "SELECT pan_ids_json FROM batch_commits WHERE batch_id = ?", (batch_id,)
        ).fetchone()
        if row is None:
            return ()
        return tuple(sorted(json.loads(row["pan_ids_json"])))

    def _seed_initial_state(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            if self._conn.execute("SELECT COUNT(*) AS cnt FROM rule_versions").fetchone()["cnt"] == 0:
                self._conn.execute(
                    "INSERT INTO rule_versions VALUES (?, 1, 68.0, 0.072, 1e-6, '0.02', 0.08, 0.05, 4.0, 3.5, 2.1, 'active', 1)",
                    ("pan-seed-v1",),
                )
                self._conn.execute(
                    "INSERT INTO pan_checkpoints (rule_version, revision, step_index, weights_json, bias, total_active_weight, status, source_batch_id) "
                    "VALUES ('pan-seed-v1', 1, 0, ?, 0.0, 0.0, 'active', 'INIT')",
                    (json.dumps([0.0] * self._default_dims),),
                )
                self._conn.execute("INSERT OR REPLACE INTO ledger_meta VALUES ('active_version', 'pan-seed-v1')")
                self._conn.execute("INSERT OR REPLACE INTO ledger_meta VALUES ('active_revision', '1')")
                self._conn.execute("INSERT OR REPLACE INTO ledger_meta VALUES (?, '0')", (EPOCH_META_KEY,))
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def _row_to_rule(self, row: sqlite3.Row, active_rev: int | None = None) -> RuleProfile:
        rev = int(row["revision"]) if active_rev is None else active_rev
        return RuleProfile(
            rule_version=row["rule_version"], revision=rev,
            reference_temp_c=float(row["reference_temp_c"]), brix_temp_coeff=float(row["brix_temp_coeff"]),
            min_scale_floor=float(row["min_scale_floor"]), ridge_lambda=str(row["ridge_lambda"]),
            base_lr=float(row["base_lr"]), lr_decay=float(row["lr_decay"]),
            max_grad_norm=float(row["max_grad_norm"]), falsegrain_z_limit=float(row["falsegrain_z_limit"]),
            tail_soft_z=float(row["tail_soft_z"]), status=str(row["status"]),
        )

    def _row_to_ckpt(self, row: sqlite3.Row) -> CheckpointSnapshot:
        return CheckpointSnapshot(
            checkpoint_id=int(row["checkpoint_id"]), rule_version=str(row["rule_version"]),
            revision=int(row["revision"]), step_index=int(row["step_index"]),
            weights=tuple(float(v) for v in json.loads(row["weights_json"])),
            bias=float(row["bias"]), total_active_weight=float(row["total_active_weight"]),
            status=str(row["status"]), source_batch_id=str(row["source_batch_id"]),
        )

    def get_rule_profile(self, rule_version: str) -> RuleProfile:
        row = self._conn.execute("SELECT * FROM rule_versions WHERE rule_version = ?", (rule_version,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown rule_version: {rule_version}")
        return self._row_to_rule(row)

    def get_active_state(self) -> LedgerState:
        meta = {r["key"]: r["value"] for r in self._conn.execute("SELECT key, value FROM ledger_meta").fetchall()}
        active_ver, active_rev = meta["active_version"], int(meta["active_revision"])
        rule_row = self._conn.execute("SELECT * FROM rule_versions WHERE rule_version = ?", (active_ver,)).fetchone()
        rule = self._row_to_rule(rule_row, active_rev=active_rev)
        ckpt_row = self._conn.execute(
            "SELECT * FROM pan_checkpoints WHERE rule_version = ? AND status = 'active' ORDER BY checkpoint_id DESC LIMIT 1",
            (active_ver,),
        ).fetchone()
        if ckpt_row is None:
            ckpt_row = self._conn.execute(
                "SELECT * FROM pan_checkpoints WHERE status = 'active' ORDER BY checkpoint_id DESC LIMIT 1"
            ).fetchone()
        frozen_batches = tuple(
            r["batch_id"]
            for r in self._conn.execute("SELECT batch_id FROM batch_commits WHERE status = 'frozen' ORDER BY revision ASC, batch_id ASC").fetchall()
        )
        frozen_versions = tuple(
            r["rule_version"]
            for r in self._conn.execute("SELECT rule_version FROM rule_versions WHERE status = 'frozen' ORDER BY created_seq ASC").fetchall()
        )
        retracted_pans = tuple(
            r["pan_id"] for r in self._conn.execute("SELECT pan_id FROM pan_retractions ORDER BY pan_id ASC").fetchall()
        )
        cnt = int(self._conn.execute("SELECT COUNT(*) AS cnt FROM batch_commits").fetchone()["cnt"])
        recovered_batches = tuple(
            r["batch_id"]
            for r in self._conn.execute(
                "SELECT DISTINCT batch_id FROM recovery_events ORDER BY seq_id ASC"
            ).fetchall()
        )
        return LedgerState(
            active_rule=rule, latest_checkpoint=self._row_to_ckpt(ckpt_row),
            frozen_batches=frozen_batches, frozen_versions=frozen_versions,
            retracted_pans=retracted_pans, commit_count=cnt,
            recovered_batches=recovered_batches, recovery_epoch=self._current_epoch_locked(),
        )

    def publish_rule_version(
        self, rule_version: str, *, reference_temp_c: float = 68.0, brix_temp_coeff: float = 0.072,
        ridge_lambda: str = "0.02", base_lr: float = 0.08, max_grad_norm: float = 4.0,
        falsegrain_z_limit: float = 3.5, tail_soft_z: float = 2.1, expected_revision: int | None = None,
    ) -> RuleProfile:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            cur_rev = int(self._conn.execute("SELECT value FROM ledger_meta WHERE key = 'active_revision'").fetchone()["value"])
            if expected_revision is not None and expected_revision != cur_rev:
                raise WalRevisionConflictError(f"Expected revision {expected_revision}, active revision is {cur_rev}")
            if self._conn.execute("SELECT 1 FROM rule_versions WHERE rule_version = ?", (rule_version,)).fetchone():
                raise ValueError(f"Rule version already exists: {rule_version}")
            new_rev = cur_rev + 1
            max_seq = int(self._conn.execute("SELECT COALESCE(MAX(created_seq), 0) AS m FROM rule_versions").fetchone()["m"])
            self._conn.execute("UPDATE rule_versions SET status = 'superseded' WHERE status = 'active'")
            self._conn.execute(
                "INSERT INTO rule_versions VALUES (?, ?, ?, ?, 1e-6, ?, ?, 0.05, ?, ?, ?, 'active', ?)",
                (rule_version, new_rev, reference_temp_c, brix_temp_coeff, ridge_lambda, base_lr, max_grad_norm, falsegrain_z_limit, tail_soft_z, max_seq + 1),
            )
            prev = self._conn.execute("SELECT * FROM pan_checkpoints WHERE status = 'active' ORDER BY checkpoint_id DESC LIMIT 1").fetchone()
            self._conn.execute(
                "INSERT INTO pan_checkpoints (rule_version, revision, step_index, weights_json, bias, total_active_weight, status, source_batch_id) "
                "VALUES (?, ?, ?, ?, ?, ?, 'active', 'RULE_PUBLISH')",
                (rule_version, new_rev, int(prev["step_index"]), prev["weights_json"], float(prev["bias"]), float(prev["total_active_weight"])),
            )
            self._conn.execute("INSERT OR REPLACE INTO ledger_meta VALUES ('active_version', ?)", (rule_version,))
            self._conn.execute("INSERT OR REPLACE INTO ledger_meta VALUES ('active_revision', ?)", (str(new_rev),))
            self._bump_epoch_locked()
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        return self.get_active_state().active_rule

    def record_batch_commit(
        self, *, batch_id: str, idempotency_key: str, payload_digest: str, rule_version: str,
        expected_revision: int, weights: Sequence[float], bias: float, step_index: int,
        total_active_weight: float, pan_ids: Iterable[str],
    ) -> CommitReceipt:
        pan_tuple = tuple(sorted(set(pan_ids)))
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
            if existing is not None:
                if existing["status"] == "frozen":
                    raise FrozenVersionError(f"Batch {batch_id} is frozen and cannot be replayed")
                if existing["idempotency_key"] == idempotency_key and existing["payload_digest"] == payload_digest:
                    self._conn.execute("COMMIT")
                    return CommitReceipt(
                        batch_id=batch_id, rule_version=str(existing["rule_version"]),
                        revision=int(existing["revision"]), checkpoint_id=int(existing["checkpoint_id"]),
                        deduplicated=True, status=str(existing["status"]), payload_digest=str(existing["payload_digest"]),
                    )
                raise IdempotencyMismatchError(f"Batch {batch_id} already committed with different digest")

            active_ver = str(self._conn.execute("SELECT value FROM ledger_meta WHERE key = 'active_version'").fetchone()["value"])
            active_rev = int(self._conn.execute("SELECT value FROM ledger_meta WHERE key = 'active_revision'").fetchone()["value"])
            ver_row = self._conn.execute("SELECT status FROM rule_versions WHERE rule_version = ?", (rule_version,)).fetchone()
            if ver_row is None or ver_row["status"] == "frozen" or rule_version != active_ver:
                raise FrozenVersionError(f"Rule version {rule_version} is not active (active={active_ver})")
            if expected_revision != active_rev:
                raise WalRevisionConflictError(f"Stale revision {expected_revision}; current active revision is {active_rev}")

            retracted = {r["pan_id"] for r in self._conn.execute("SELECT pan_id FROM pan_retractions").fetchall()}
            if set(pan_tuple) & retracted:
                raise FrozenVersionError(f"Batch {batch_id} includes retracted pans: {sorted(set(pan_tuple) & retracted)}")

            new_rev = active_rev + 1
            cur = self._conn.execute(
                "INSERT INTO pan_checkpoints (rule_version, revision, step_index, weights_json, bias, total_active_weight, status, source_batch_id) "
                "VALUES (?, ?, ?, ?, ?, ?, 'active', ?)",
                (rule_version, new_rev, step_index, json.dumps([float(w) for w in weights]), float(bias), float(total_active_weight), batch_id),
            )
            ckpt_id = int(cur.lastrowid)
            self._conn.execute(
                "INSERT INTO batch_commits VALUES (?, ?, ?, ?, ?, ?, ?, 'committed')",
                (batch_id, idempotency_key, payload_digest, rule_version, new_rev, ckpt_id, json.dumps(list(pan_tuple))),
            )
            self._conn.execute("INSERT OR REPLACE INTO ledger_meta VALUES ('active_revision', ?)", (str(new_rev),))
            self._bump_epoch_locked()
            self._conn.execute("COMMIT")
            return CommitReceipt(
                batch_id=batch_id, rule_version=rule_version, revision=new_rev,
                checkpoint_id=ckpt_id, deduplicated=False, status="committed", payload_digest=payload_digest,
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def rollback_to_version(
        self, target_version: str, *, expected_revision: int | None = None,
        retract_pans: Iterable[str] = (), reason: str = "policy_rollback",
    ) -> RollbackOutcome:
        retract_list = tuple(sorted({p.strip() for p in retract_pans if p.strip()}))
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            active_rev = int(self._conn.execute("SELECT value FROM ledger_meta WHERE key = 'active_revision'").fetchone()["value"])
            if expected_revision is not None and expected_revision != active_rev:
                raise WalRevisionConflictError(f"Rollback conflict: expected revision {expected_revision}, active is {active_rev}")
            target_row = self._conn.execute("SELECT * FROM rule_versions WHERE rule_version = ?", (target_version,)).fetchone()
            if target_row is None:
                raise KeyError(f"Target rule_version not found: {target_version}")

            later_versions = [
                r["rule_version"]
                for r in self._conn.execute("SELECT rule_version FROM rule_versions WHERE created_seq > ? ORDER BY created_seq ASC", (int(target_row["created_seq"]),)).fetchall()
            ]
            if later_versions:
                ph = ",".join("?" for _ in later_versions)
                for tbl in ("rule_versions", "pan_checkpoints", "batch_commits"):
                    self._conn.execute(f"UPDATE {tbl} SET status = 'frozen' WHERE rule_version IN ({ph})", later_versions)

            frozen_batch_ids = [r["batch_id"] for r in self._conn.execute("SELECT batch_id FROM batch_commits WHERE status = 'frozen'").fetchall()]
            for pan_id in retract_list:
                affected: list[str] = []
                tainted_rows = self._conn.execute(
                    "SELECT batch_id, checkpoint_id, revision, pan_ids_json FROM batch_commits "
                    "WHERE status != 'frozen' ORDER BY revision ASC, batch_id ASC"
                ).fetchall()
                first_tainted_rev: int | None = None
                tainted_batch_ids: set[str] = set()
                for row in tainted_rows:
                    if pan_id in json.loads(row["pan_ids_json"]):
                        tainted_batch_ids.add(str(row["batch_id"]))
                        if first_tainted_rev is None or int(row["revision"]) < first_tainted_rev:
                            first_tainted_rev = int(row["revision"])

                # A retracted pan invalidates its own batches AND every later committed
                # batch, because later checkpoints accumulated on top of the tainted
                # gradient. Freeze the whole suffix from the first tainted batch so the
                # recovery coordinator can replay it in commit order with the pan masked.
                suffix_rows = []
                if first_tainted_rev is not None:
                    suffix_rows = self._conn.execute(
                        "SELECT batch_id, checkpoint_id FROM batch_commits "
                        "WHERE status != 'frozen' AND revision >= ? ORDER BY revision ASC, batch_id ASC",
                        (first_tainted_rev,),
                    ).fetchall()
                for row in suffix_rows:
                    batch_id = str(row["batch_id"])
                    affected.append(batch_id)
                    self._conn.execute(
                        "UPDATE batch_commits SET status = 'frozen' WHERE batch_id = ?", (batch_id,)
                    )
                    self._conn.execute(
                        "UPDATE pan_checkpoints SET status = 'frozen' WHERE checkpoint_id = ?",
                        (int(row["checkpoint_id"]),),
                    )
                self._conn.execute(
                    "INSERT OR REPLACE INTO pan_retractions VALUES (?, ?, ?, ?)",
                    (pan_id, reason, active_rev + 1, json.dumps(affected)),
                )
                frozen_batch_ids.extend(b for b in affected if b not in frozen_batch_ids)
                _ = tainted_batch_ids  # classification is recomputed by the recovery coordinator

            safe_row = self._conn.execute(
                "SELECT * FROM pan_checkpoints WHERE rule_version = ? AND status = 'active' ORDER BY checkpoint_id DESC LIMIT 1",
                (target_version,),
            ).fetchone()
            if safe_row is None:
                safe_row = self._conn.execute("SELECT * FROM pan_checkpoints WHERE status = 'active' ORDER BY checkpoint_id ASC LIMIT 1").fetchone()

            new_rev = active_rev + 1
            self._conn.execute("UPDATE rule_versions SET status = 'active' WHERE rule_version = ?", (target_version,))
            self._conn.execute("INSERT OR REPLACE INTO ledger_meta VALUES ('active_version', ?)", (target_version,))
            self._conn.execute("INSERT OR REPLACE INTO ledger_meta VALUES ('active_revision', ?)", (str(new_rev),))
            self._bump_epoch_locked()
            self._conn.execute("COMMIT")
            return RollbackOutcome(
                restored_version=target_version, new_revision=new_rev,
                restored_checkpoint=self._row_to_ckpt(safe_row),
                frozen_versions=tuple(later_versions), frozen_batches=tuple(sorted(set(frozen_batch_ids))),
                retracted_pans=retract_list,
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def retract_pan(self, pan_id: str, reason: str = "late_pan_retraction", expected_revision: int | None = None) -> RetractionRecord:
        clean_pan = pan_id.strip()
        if not clean_pan:
            raise ValueError("pan_id must be non-empty")
        state = self.get_active_state()
        outcome = self.rollback_to_version(
            state.active_rule.rule_version, expected_revision=expected_revision,
            retract_pans=(clean_pan,), reason=reason,
        )
        return RetractionRecord(pan_id=clean_pan, reason=reason, retracted_at_rev=outcome.new_revision, frozen_batch_ids=outcome.frozen_batches)

    def append_audit_record(self, entry: AuditEntry) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                "INSERT INTO audit_trails (audit_id, batch_id, rule_version, revision, action, pre_weights_json, post_weights_json, "
                "max_parity_diff, quarantined_pans_json, retracted_pans_json, summary_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    entry.audit_id, entry.batch_id, entry.rule_version, entry.revision, entry.action,
                    json.dumps(list(entry.pre_weights)), json.dumps(list(entry.post_weights)), float(entry.max_parity_diff),
                    json.dumps(list(entry.quarantined_pans)), json.dumps(list(entry.retracted_pans)), entry.summary_json,
                ),
            )
            self._bump_epoch_locked()
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def list_audit_records(self, limit: int = 20) -> tuple[AuditEntry, ...]:
        rows = self._conn.execute("SELECT * FROM audit_trails ORDER BY seq_id DESC LIMIT ?", (limit,)).fetchall()
        return tuple(
            AuditEntry(
                audit_id=str(r["audit_id"]), batch_id=str(r["batch_id"]), rule_version=str(r["rule_version"]),
                revision=int(r["revision"]), action=str(r["action"]),
                pre_weights=tuple(float(v) for v in json.loads(r["pre_weights_json"])),
                post_weights=tuple(float(v) for v in json.loads(r["post_weights_json"])),
                max_parity_diff=float(r["max_parity_diff"]),
                quarantined_pans=tuple(json.loads(r["quarantined_pans_json"])),
                retracted_pans=tuple(json.loads(r["retracted_pans_json"])),
                summary_json=str(r["summary_json"]),
            )
            for r in rows
        )

    def finalize_recovery(
        self,
        *,
        recovery_id: str,
        expected_epoch: int,
        restored_version: str,
        retracted_pans: Iterable[str],
        replays: Sequence[Mapping[str, object]],
        blocked_batches: Iterable[str] = (),
    ) -> RecoveryFinalization:
        """Atomically install replay checkpoints for salvaged frozen batches.

        ``replays`` must be ordered by the original commit sequence. Every entry needs
        ``batch_id``, ``classification`` (``clean``/``tainted``), ``weights``, ``bias``,
        ``step_index`` and ``total_active_weight``. Fails with StaleRecoveryEpochError when
        any concurrent commit/rollback/audit advanced the epoch since the plan was built.
        """
        replay_list = list(replays)
        blocked_tuple = tuple(sorted({b for b in blocked_batches if b}))
        retract_tuple = tuple(sorted({p.strip() for p in retracted_pans if p and p.strip()}))
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            observed_epoch = self._current_epoch_locked()
            if observed_epoch != expected_epoch:
                raise StaleRecoveryEpochError(
                    f"Recovery {recovery_id} finalized against a stale epoch",
                    observed_epoch=observed_epoch,
                    expected_epoch=expected_epoch,
                )

            active_ver = str(
                self._conn.execute(
                    "SELECT value FROM ledger_meta WHERE key = 'active_version'"
                ).fetchone()["value"]
            )
            if restored_version != active_ver:
                raise FrozenVersionError(
                    f"Recovery target {restored_version} is no longer active (active={active_ver})"
                )
            retracted_known = {
                r["pan_id"] for r in self._conn.execute("SELECT pan_id FROM pan_retractions").fetchall()
            }
            unknown = sorted(set(retract_tuple) - retracted_known)
            if unknown:
                raise ValueError(f"Recovery references pans that were never retracted: {unknown}")

            cur_rev = int(
                self._conn.execute(
                    "SELECT value FROM ledger_meta WHERE key = 'active_revision'"
                ).fetchone()["value"]
            )
            entries: list[RecoveredBatchEntry] = []
            revision = cur_rev
            last_step = 0
            last_weights: tuple[float, ...] = ()
            last_bias = 0.0
            for replay in replay_list:
                batch_id = str(replay["batch_id"])
                classification = str(replay["classification"])
                if classification not in {"clean", "tainted"}:
                    raise ValueError(f"Invalid recovery classification for {batch_id}: {classification}")
                commit_row = self._conn.execute(
                    "SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)
                ).fetchone()
                if commit_row is None:
                    raise KeyError(f"Unknown batch cannot be recovered: {batch_id}")
                if str(commit_row["status"]) != "frozen":
                    raise FrozenVersionError(
                        f"Batch {batch_id} status is {commit_row['status']}, only frozen batches can be recovered"
                    )
                weights = tuple(float(w) for w in replay["weights"])  # type: ignore[arg-type]
                bias = float(replay["bias"])  # type: ignore[arg-type]
                step_index = int(replay["step_index"])  # type: ignore[arg-type]
                total_w = float(replay["total_active_weight"])  # type: ignore[arg-type]
                revision += 1
                cur = self._conn.execute(
                    "INSERT INTO pan_checkpoints (rule_version, revision, step_index, weights_json, bias, "
                    "total_active_weight, status, source_batch_id) VALUES (?, ?, ?, ?, ?, ?, 'active', ?)",
                    (
                        restored_version, revision, step_index,
                        json.dumps(list(weights)), bias, total_w,
                        f"RECOVERED:{batch_id}",
                    ),
                )
                checkpoint_id = int(cur.lastrowid)
                self._conn.execute(
                    "UPDATE batch_commits SET status = 'recovered', revision = ?, checkpoint_id = ? WHERE batch_id = ?",
                    (revision, checkpoint_id, batch_id),
                )
                self._conn.execute(
                    "INSERT INTO recovery_events (recovery_id, epoch, revision, restored_version, batch_id, "
                    "classification, checkpoint_id, retracted_pans_json, weights_json, bias, total_active_weight) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        recovery_id, observed_epoch, revision, restored_version, batch_id, classification,
                        checkpoint_id, json.dumps(list(retract_tuple)),
                        json.dumps(list(weights)), bias, total_w,
                    ),
                )
                entries.append(
                    RecoveredBatchEntry(
                        batch_id=batch_id, classification=classification, checkpoint_id=checkpoint_id,
                        revision=revision, step_index=step_index, weights=weights, bias=bias,
                        total_active_weight=total_w,
                    )
                )
                last_step, last_weights, last_bias = step_index, weights, bias

            if entries:
                self._conn.execute(
                    "INSERT OR REPLACE INTO ledger_meta VALUES ('active_revision', ?)", (str(revision),)
                )
            new_epoch = self._bump_epoch_locked()
            self._conn.execute("COMMIT")
            return RecoveryFinalization(
                recovery_id=recovery_id, epoch=new_epoch, new_revision=revision,
                restored_version=restored_version, recovered_batches=tuple(entries),
                blocked_batches=blocked_tuple, retracted_pans=retract_tuple,
                final_weights=last_weights, final_bias=last_bias, final_step_index=last_step,
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def list_recovery_events(self, limit: int = 50) -> tuple[RecoveredBatchEntry, ...]:
        rows = self._conn.execute(
            "SELECT * FROM recovery_events ORDER BY seq_id ASC LIMIT ?", (limit,)
        ).fetchall()
        return tuple(
            RecoveredBatchEntry(
                batch_id=str(r["batch_id"]), classification=str(r["classification"]),
                checkpoint_id=int(r["checkpoint_id"]), revision=int(r["revision"]),
                step_index=0,
                weights=tuple(float(v) for v in json.loads(r["weights_json"])),
                bias=float(r["bias"]), total_active_weight=float(r["total_active_weight"]),
            )
            for r in rows
        )
