from dataclasses import asdict
import json
import threading
import unittest
import urllib.request

from massecuite_grad.brix_replay_bench import BrixReplayVerifier
from massecuite_grad.cli import (
    run_bench_command,
    run_demo_command,
    run_fault_replay_command,
)
from massecuite_grad.http_api import PanHttpRouter, make_http_server
from massecuite_grad.pan_audit_check import PanCalibrationWorkbench
from massecuite_grad.sugar_rule_wal import SugarRuleLedger


class TestCliAndHttp(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = BrixReplayVerifier()
        self.ledger = SugarRuleLedger(":memory:")
        self.wb = PanCalibrationWorkbench(self.ledger)
        self.router = PanHttpRouter(self.wb)

    def tearDown(self) -> None:
        self.wb.close()

    def test_http_direct_dispatch_health_and_routes(self) -> None:
        code_h, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")

        code_r, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/api/v1/pan/batches", paths)
        self.assertIn("/api/v1/pan/policies/rollback", paths)

    def test_http_submit_batch_state_and_audit(self) -> None:
        lot = self.verifier.generate_synthetic_lot(item_count=16, seed=9)
        body = json.dumps(
            {
                "batch_id": "HTTP-B1",
                "records": [asdict(r) for r in lot],
                "batch_size": 5,
            }
        ).encode("utf-8")
        code, resp = self.router.dispatch("POST", "/api/v1/pan/batches", body)
        self.assertEqual(code, 200)
        self.assertEqual(resp["batch_id"], "HTTP-B1")

        st_code, state = self.router.dispatch("GET", "/api/v1/pan/state")
        self.assertEqual(st_code, 200)
        self.assertEqual(state["active_rule"]["revision"], 2)

        aud_code, audit = self.router.dispatch("GET", "/api/v1/pan/audit")
        self.assertEqual(aud_code, 200)
        self.assertEqual(audit["count"], 1)

    def test_http_rollback_and_conflict_status(self) -> None:
        lot = self.verifier.generate_synthetic_lot(item_count=12, seed=4)
        body = json.dumps({"batch_id": "HTTP-B1", "records": [asdict(r) for r in lot]}).encode("utf-8")
        self.router.dispatch("POST", "/api/v1/pan/batches", body)

        bad_body = json.dumps(
            {"batch_id": "HTTP-B2", "expected_revision": 1, "records": [asdict(r) for r in lot]}
        ).encode("utf-8")
        conflict_code, _ = self.router.dispatch("POST", "/api/v1/pan/batches", bad_body)
        self.assertEqual(conflict_code, 409)

        rb_body = json.dumps(
            {"target_version": "pan-seed-v1", "retract_pans": ["PAN-B1"], "reason": "api_retract"}
        ).encode("utf-8")
        rb_code, rb_resp = self.router.dispatch("POST", "/api/v1/pan/policies/rollback", rb_body)
        self.assertEqual(rb_code, 200)
        self.assertEqual(rb_resp["retracted_pans"], ["PAN-B1"])

    def test_http_unknown_route_returns_404(self) -> None:
        code, payload = self.router.dispatch("GET", "/api/v1/pan/unknown")
        self.assertEqual(code, 404)
        self.assertIn("error", payload)

    def test_http_ephemeral_port_smoke(self) -> None:
        server, workbench = make_http_server("127.0.0.1", 0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            workbench.close()
            thread.join(timeout=2)

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        demo = run_demo_command()
        self.assertEqual(demo["mode"], "demo")
        self.assertIn("PAN-FG", demo["reconciliation"]["quarantined_pans"])

        bench = run_bench_command(items=100, batch_size=25)
        self.assertEqual(bench["mode"], "bench")
        self.assertIsInstance(bench["linear_ratio_ok"], bool)

        replay = run_fault_replay_command()
        self.assertEqual(replay["mode"], "fault-replay")
        self.assertTrue(replay["passed"])


if __name__ == "__main__":
    unittest.main()
