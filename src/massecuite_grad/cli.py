from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
from typing import Sequence

from massecuite_grad.brix_replay_bench.service import BrixReplayVerifier
from massecuite_grad.http_api import make_http_server
from massecuite_grad.pan_audit_check.service import PanCalibrationWorkbench
from massecuite_grad.sugar_rule_wal.service import SugarRuleLedger


def run_demo_command() -> dict[str, object]:
    verifier = BrixReplayVerifier()
    ledger = SugarRuleLedger(":memory:")
    wb = PanCalibrationWorkbench(ledger)
    try:
        lot = verifier.generate_synthetic_lot(
            item_count=32,
            seed=42,
            include_faults=True,
            include_falsegrain=True,
        )
        base_ts = 1_700_000_000_000
        outcome = wb.submit_pan_batch(
            batch_id="DEMO-PAN-001",
            raw_records=lot,
            window_start_ms=base_ts,
            window_end_ms=base_ts + 32 * 120 + 1000,
            batch_size=8,
        )
        return {
            "mode": "demo",
            "batch_id": outcome.batch_id,
            "rule_version": outcome.rule_version,
            "revision": outcome.revision,
            "post_weights": list(outcome.post_weights),
            "post_bias": outcome.post_bias,
            "reconciliation": asdict(outcome.reconciliation),
        }
    finally:
        wb.close()


def run_bench_command(items: int, batch_size: int) -> dict[str, object]:
    verifier = BrixReplayVerifier()
    report = verifier.run_linear_bench(items=items, batch_size=batch_size)
    return {"mode": "bench", **asdict(report)}


def run_fault_replay_command() -> dict[str, object]:
    verifier = BrixReplayVerifier()
    summary = verifier.run_fault_replay()
    return {"mode": "fault-replay", **asdict(summary)}


def run_recovery_replay_command(
    *, batches: int = 6, items_per_batch: int = 30, benchmark: bool = False
) -> dict[str, object]:
    verifier = BrixReplayVerifier()
    report = verifier.run_pan_retraction_recovery(
        batches=batches, items_per_batch=items_per_batch, include_benchmark=benchmark,
    )
    return {"mode": "recovery-replay", **asdict(report)}


def run_recovery_bench_command(*, batches: int = 12, items_per_batch: int = 60) -> dict[str, object]:
    verifier = BrixReplayVerifier()
    report = verifier.run_recovery_pressure_benchmark(
        batches=batches, items_per_batch=items_per_batch,
    )
    return {"mode": "recovery-bench", **asdict(report)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="massecuite-grad",
        description="Vacuum sugar pan massecuite seeding weight calibration CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run vacuum pan micro-batch demo pipeline")

    bench_p = sub.add_parser("bench", help="Run O(N) linear throughput & tracemalloc benchmark")
    bench_p.add_argument("--items", type=int, default=1500)
    bench_p.add_argument("--batch-size", type=int, default=50)

    sub.add_parser("fault-replay", aliases=["fuzz"], help="Run fault injection & parity replay")

    rec_p = sub.add_parser(
        "recovery-replay",
        help="Replay fault-tank retraction, segmented release, and never-faulted weight parity",
    )
    rec_p.add_argument("--batches", type=int, default=6)
    rec_p.add_argument("--items-per-batch", type=int, default=30)
    rec_p.add_argument("--benchmark", action="store_true")

    rb_p = sub.add_parser(
        "recovery-bench",
        help="Measure recovery wall time and tracemalloc peak against the original reduction envelope",
    )
    rb_p.add_argument("--batches", type=int, default=12)
    rb_p.add_argument("--items-per-batch", type=int, default=60)

    serve_p = sub.add_parser("serve", help="Start HTTP diagnostic & calibration server")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument("--db-path", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo_command(), indent=2, ensure_ascii=False))
        return 0
    if args.command == "bench":
        print(json.dumps(run_bench_command(args.items, args.batch_size), indent=2, ensure_ascii=False))
        return 0
    if args.command in {"fault-replay", "fuzz"}:
        result = run_fault_replay_command()
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["passed"] else 1
    if args.command == "recovery-replay":
        result = run_recovery_replay_command(
            batches=args.batches, items_per_batch=args.items_per_batch, benchmark=args.benchmark,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["passed"] else 1
    if args.command == "recovery-bench":
        result = run_recovery_bench_command(
            batches=args.batches, items_per_batch=args.items_per_batch,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["passed"] else 1
    if args.command == "serve":
        server, workbench = make_http_server(host=args.host, port=args.port, db_path=args.db_path)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            workbench.close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
