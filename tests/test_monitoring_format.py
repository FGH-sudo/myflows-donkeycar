"""New-format validation and real historical run compatibility across consumers."""

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from apps.autopilot.evidence import summarize_attempt
from apps.autopilot.verifier import OnlineMonitor
from apps.console.readers import JsonlTail
from MyFlows.monitoring.schema import record, schema_version
from tests.test_console_backend import make_registry
from tools.check_run_format import check_run, validate_record

FIXTURE = Path(__file__).parent / "fixtures" / "monitoring_v0"


class MonitoringFormatTest(unittest.TestCase):
    def test_report_keeps_available_metrics_when_gpu_samples_are_missing(self):
        from benchmark.report_distributed import resource_stats
        from MyFlows.monitoring.gpu import flat_resource_row

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rank-0").mkdir()
            (root / "rank-0" / "epochs.jsonl").write_text('{"start_s": 1, "end_s": 2}\n')
            samples = [
                flat_resource_row({"backend": "none", "monotonic_s": 1., "unix_s": 10.,
                                   "status": "unavailable", "gpus": []}, {"cpu_utilization_pct": 20.}),
                {"monotonic_s": 2., "gpu_utilization_pct": 30., "gpu_power_w": None, "cpu_utilization_pct": 0.},
            ]
            (root / "resources.jsonl").write_text("\n".join(map(json.dumps, samples)))
            stats = resource_stats(root)
        self.assertEqual(stats["resource_samples"], 2)
        self.assertEqual(stats["cpu_utilization_pct_mean"], 10.)
        self.assertEqual(stats["gpu_utilization_pct_mean"], 30.)
        self.assertIsNone(stats["gpu_power_w_max"])

    def test_real_legacy_run_still_feeds_console_and_autopilot(self):
        result = check_run(FIXTURE)
        self.assertTrue(result["valid"], result["errors"])
        self.assertTrue(result["warnings"])
        rows = JsonlTail(FIXTURE / "metrics.jsonl").poll()
        self.assertEqual(schema_version(rows[0]), 0)
        summary = summarize_attempt(FIXTURE)
        self.assertEqual(summary["steps"], 2)
        self.assertGreater(summary["throughput_sps"], 0)
        self.assertGreater(summary["gpu_util_median"], 0)
        monitor = OnlineMonitor(FIXTURE, {"hang_timeout_s": 1e9, "window_steps": 10}, 1e9,
                                clock=lambda: rows[1]["unix_s"])
        self.assertIsNone(monitor.check())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "console" / "legacy"
            shutil.copytree(FIXTURE, dest)
            job = {"id": "legacy", "type": "single", "label": "fixture", "status": "succeeded", "run_dir": str(dest)}
            registry = make_registry(root, jobs=[job])
            ref = registry.resolve("console/legacy")
            self.assertEqual(registry.steps(ref)["ranks"]["0"]["loss"], [row["loss"] for row in rows[:2]])
            self.assertEqual(registry.detail(ref)["epochs"][0]["loss"], rows[2]["loss"])

    def test_unknown_versions_and_invalid_numbers_fail(self):
        self.assertTrue(validate_record({"schema_version": 2}, "config"))
        self.assertTrue(validate_record({"schema_version": True}, "config"))
        row = record({"kind": "step", "step": 1, "loss": float("nan")}, clocks=True)
        self.assertTrue(any("loss" in e for e in validate_record(row, "metrics")))
        row = record({"sampling_status": "unavailable", "gpus": [], "interval_s": 0.5}, clocks=True)
        errors = validate_record(row, "resources")
        self.assertTrue(any("null requires a reason" in error for error in errors))

    def test_partial_jsonl_is_detected_and_v1_result_requires_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(record({"kind": "single"})), encoding="utf-8")
            (root / "metrics.jsonl").write_text('{"schema_version": 1', encoding="utf-8")
            (root / "result.json").write_text(json.dumps(record({"status": "failed", "exit_code": 1})), encoding="utf-8")
            errors = check_run(root)["errors"]
            self.assertTrue(any("incomplete JSONL" in error for error in errors))
            self.assertTrue(any("environment" in error for error in errors))

    def test_distributed_experiment_resources_uses_v1_and_respects_external_monitor(self):
        from benchmark.distributed_experiment import Resources
        from MyFlows.monitoring.schema import EXTERNAL_MONITOR_ENV

        class _StubSampler:
            backend_name = "stub"

            def sample(self):
                return {
                    "backend": "stub",
                    "monotonic_s": 1.0,
                    "unix_s": 100.0,
                    "status": "ok",
                    "gpus": [{
                        "index": 0, "name": "GPU0", "uuid": "gpu-0",
                        "utilization_pct": 12.0, "memory_used_mib": 256.0, "memory_total_mib": 8192.0,
                        "temperature_c": 45.0, "power_w": 18.0, "power_limit_w": 80.0,
                        "processes": None, "missing": {"processes": "n/a"},
                    }],
                    "error": None,
                }

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            out_active = Path(tmp) / "active"
            out_active.mkdir()
            with mock.patch("benchmark.distributed_experiment.GpuSampler", return_value=_StubSampler()):
                with Resources(out_active, enabled=True, interval_s=0.02) as res:
                    import time
                    deadline = time.monotonic() + 2.0
                    while res._recorder.latest() is None and time.monotonic() < deadline:
                        time.sleep(0.01)
            rows = [json.loads(line) for line in (out_active / "resources.jsonl").read_text(encoding="utf-8").splitlines() if line]
            self.assertGreaterEqual(len(rows), 1)
            self.assertEqual(rows[0]["schema_version"], 1)
            self.assertEqual(validate_record(rows[0], "resources"), [])

            out_ext = Path(tmp) / "external"
            out_ext.mkdir()
            with mock.patch.dict(os.environ, {EXTERNAL_MONITOR_ENV: "1"}):
                with Resources(out_ext, enabled=True, interval_s=0.02):
                    pass
            self.assertFalse((out_ext / "resources.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
