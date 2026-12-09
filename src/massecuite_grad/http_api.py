from __future__ import annotations

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from massecuite_grad.pan_audit_check.service import PanCalibrationWorkbench
from massecuite_grad.pan_lot_intake.contracts import PanIntakeError
from massecuite_grad.pan_recovery_coordinator import PanRecoveryCoordinator
from massecuite_grad.sugar_rule_wal.contracts import (
    FrozenVersionError,
    IdempotencyMismatchError,
    StaleRecoveryEpochError,
    WalRevisionConflictError,
)
from massecuite_grad.sugar_rule_wal.service import SugarRuleLedger

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and WAL ledger status"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API endpoints"},
    {"method": "GET", "path": "/api/v1/pan/state", "summary": "Active rule version, revision, and seeding weights"},
    {"method": "POST", "path": "/api/v1/pan/batches", "summary": "Submit vacuum pan micro-batch readings"},
    {"method": "POST", "path": "/api/v1/pan/policies/rollback", "summary": "Rollback rule version and isolate retracted pans"},
    {"method": "GET", "path": "/api/v1/pan/recovery/plan", "summary": "System-decided segmented recovery plan for frozen batches"},
    {"method": "POST", "path": "/api/v1/pan/recovery/execute", "summary": "Replay and release recoverable frozen batches under epoch fencing"},
    {"method": "GET", "path": "/api/v1/pan/audit", "summary": "Recent pre/post reduction reconciliation trail"},
)


class PanHttpRouter:
    """In-process HTTP dispatcher for vacuum pan calibration state, batches, rollback, and audit."""

    def __init__(self, workbench: PanCalibrationWorkbench) -> None:
        self.workbench = workbench
        self.coordinator = PanRecoveryCoordinator(workbench)

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        path = urlparse(raw_path).path
        verb = method.upper()

        if verb == "GET" and path == "/healthz":
            state = self.workbench.ledger.get_active_state()
            return HTTPStatus.OK.value, {
                "status": "ok",
                "service": "massecuite_grad",
                "active_version": state.active_rule.rule_version,
                "active_revision": state.active_rule.revision,
                "commit_count": state.commit_count,
                "recovery_epoch": state.recovery_epoch,
            }

        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK.value, {"routes": list(REGISTERED_ROUTES)}

        if verb == "GET" and path == "/api/v1/pan/state":
            state = self.workbench.ledger.get_active_state()
            return HTTPStatus.OK.value, {
                "active_rule": asdict(state.active_rule),
                "latest_checkpoint": asdict(state.latest_checkpoint),
                "frozen_batches": list(state.frozen_batches),
                "frozen_versions": list(state.frozen_versions),
                "retracted_pans": list(state.retracted_pans),
                "recovered_batches": list(state.recovered_batches),
                "recovery_epoch": state.recovery_epoch,
                "commit_count": state.commit_count,
            }

        if verb == "GET" and path == "/api/v1/pan/recovery/plan":
            plan = self.coordinator.build_recovery_plan()
            return HTTPStatus.OK.value, {
                "plan_id": plan.plan_id,
                "epoch": plan.epoch,
                "restored_version": plan.restored_version,
                "retracted_pans": list(plan.retracted_pans),
                "items": [asdict(item) for item in plan.items],
                "recoverable_batches": list(plan.recoverable_batches),
                "blocked_batches": list(plan.blocked_batches),
                "release_windows": [list(window) for window in plan.release_windows],
            }

        if verb == "POST" and path == "/api/v1/pan/recovery/execute":
            try:
                payload = json.loads(body_bytes.decode("utf-8") if body_bytes else "{}")
                if not isinstance(payload, dict):
                    return HTTPStatus.BAD_REQUEST.value, {"error": "JSON object body required"}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return HTTPStatus.BAD_REQUEST.value, {"error": f"Invalid JSON payload: {exc}"}
            try:
                return self._handle_execute_recovery(payload)
            except StaleRecoveryEpochError as exc:
                return HTTPStatus.CONFLICT.value, {"error": str(exc), "stale": True}

        if verb == "GET" and path == "/api/v1/pan/audit":
            entries = self.workbench.ledger.list_audit_records(limit=30)
            return HTTPStatus.OK.value, {
                "count": len(entries),
                "entries": [
                    {
                        "audit_id": e.audit_id,
                        "batch_id": e.batch_id,
                        "rule_version": e.rule_version,
                        "revision": e.revision,
                        "action": e.action,
                        "pre_weights": list(e.pre_weights),
                        "post_weights": list(e.post_weights),
                        "max_parity_diff": e.max_parity_diff,
                        "quarantined_pans": list(e.quarantined_pans),
                        "retracted_pans": list(e.retracted_pans),
                        "summary": json.loads(e.summary_json),
                    }
                    for e in entries
                ],
            }

        if verb == "POST" and path in {"/api/v1/pan/batches", "/api/v1/pan/policies/rollback"}:
            try:
                payload = json.loads(body_bytes.decode("utf-8") if body_bytes else "{}")
                if not isinstance(payload, dict):
                    return HTTPStatus.BAD_REQUEST.value, {"error": "JSON object body required"}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return HTTPStatus.BAD_REQUEST.value, {"error": f"Invalid JSON payload: {exc}"}

            try:
                if path == "/api/v1/pan/batches":
                    return self._handle_submit_batch(payload)
                return self._handle_rollback(payload)
            except (WalRevisionConflictError, FrozenVersionError, IdempotencyMismatchError, StaleRecoveryEpochError) as exc:
                return HTTPStatus.CONFLICT.value, {"error": str(exc)}
            except (PanIntakeError, ValueError, TypeError) as exc:
                return HTTPStatus.UNPROCESSABLE_ENTITY.value, {"error": str(exc)}
            except KeyError as exc:
                return HTTPStatus.NOT_FOUND.value, {"error": str(exc)}

        return HTTPStatus.NOT_FOUND.value, {"error": f"Route not found: {verb} {path}"}

    def _handle_submit_batch(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        records = payload.get("records")
        if not isinstance(records, list) or not records:
            raise ValueError("records must be a non-empty list")
        batch_id = str(payload.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("batch_id is required")

        timestamps = [int(r["sample_ts_ms"]) for r in records if isinstance(r, dict) and "sample_ts_ms" in r]
        default_start = min(timestamps) if timestamps else 0
        default_end = max(timestamps) if timestamps else 0
        win_start = int(payload.get("window_start_ms", default_start))
        win_end = int(payload.get("window_end_ms", default_end))
        batch_size = int(payload.get("batch_size", 8))
        expected_rev = payload.get("expected_revision")
        outcome = self.workbench.submit_pan_batch(
            batch_id=batch_id,
            raw_records=records,
            window_start_ms=win_start,
            window_end_ms=win_end,
            batch_size=batch_size,
            expected_revision=int(expected_rev) if expected_rev is not None else None,
            idempotency_key=payload.get("idempotency_key"),
            rule_version=payload.get("rule_version"),
            late_grace_ms=int(payload.get("late_grace_ms", 5000)),
            pad_to_full=bool(payload.get("pad_to_full", True)),
        )
        return HTTPStatus.OK.value, {
            "batch_id": outcome.batch_id,
            "rule_version": outcome.rule_version,
            "revision": outcome.revision,
            "checkpoint_id": outcome.checkpoint_id,
            "deduplicated": outcome.deduplicated,
            "step_applied": outcome.step_applied,
            "post_weights": list(outcome.post_weights),
            "post_bias": outcome.post_bias,
            "reconciliation": asdict(outcome.reconciliation),
        }

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        target_version = str(payload.get("target_version", "")).strip()
        if not target_version:
            state = self.workbench.ledger.get_active_state()
            target_version = state.active_rule.rule_version
        expected_rev = payload.get("expected_revision")
        retract_pans = payload.get("retract_pans") or ()
        reason = str(payload.get("reason", "http_rollback"))
        outcome = self.workbench.rollback_policy(
            target_version=target_version,
            expected_revision=int(expected_rev) if expected_rev is not None else None,
            retract_pans=[str(p) for p in retract_pans],
            reason=reason,
        )
        return HTTPStatus.OK.value, {
            "audit_id": outcome.audit_id,
            "restored_version": outcome.restored_version,
            "new_revision": outcome.new_revision,
            "restored_weights": list(outcome.restored_weights),
            "restored_bias": outcome.restored_bias,
            "frozen_versions": list(outcome.frozen_versions),
            "frozen_batches": list(outcome.frozen_batches),
            "retracted_pans": list(outcome.retracted_pans),
        }

    def _handle_execute_recovery(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        retract_pans = payload.get("retract_pans")
        plan = self.coordinator.build_recovery_plan(
            retracted_pans=[str(p) for p in retract_pans] if retract_pans else None,
        )
        max_batches = payload.get("max_batches")
        reference_weights = payload.get("reference_weights")
        reference_bias = payload.get("reference_bias")
        txn = self.coordinator.execute_recovery(
            plan,
            max_batches=int(max_batches) if max_batches is not None else None,
            reference_weights=[float(w) for w in reference_weights] if reference_weights else None,
            reference_bias=float(reference_bias) if reference_bias is not None else None,
            recovery_id=str(payload["recovery_id"]) if payload.get("recovery_id") else None,
        )
        status = HTTPStatus.CONFLICT if txn.stale else HTTPStatus.OK
        return status.value, {
            "recovery_id": txn.recovery_id,
            "stale": txn.stale,
            "plan_epoch": txn.plan_epoch,
            "finalized_epoch": txn.finalized_epoch,
            "new_revision": txn.new_revision,
            "restored_version": txn.restored_version,
            "retracted_pans": list(txn.retracted_pans),
            "replayed": [asdict(item) for item in txn.replayed],
            "blocked_batches": list(txn.blocked_batches),
            "final_weights": list(txn.final_weights),
            "final_bias": txn.final_bias,
            "max_parity_diff": txn.max_parity_diff,
        }


def make_http_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | Path | None = None,
) -> tuple[ThreadingHTTPServer, PanCalibrationWorkbench]:
    resolved_db = db_path or os.environ.get("MASSECUITE_DB_PATH")
    if not resolved_db:
        data_dir = Path(os.environ.get("MASSECUITE_DATA_DIR", "/data"))
        resolved_db = str(data_dir / "sugar_rule_wal.sqlite3") if data_dir.exists() else ":memory:"

    ledger = SugarRuleLedger(resolved_db)
    workbench = PanCalibrationWorkbench(ledger)
    router = PanHttpRouter(workbench)

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            status_code, body = router.dispatch("GET", self.path)
            self._send_json(status_code, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            status_code, body = router.dispatch("POST", self.path, raw)
            self._send_json(status_code, body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    return server, workbench
