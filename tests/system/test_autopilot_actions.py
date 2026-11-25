"""P0·2 tests: 4 bounded execution actions, persistent dispatch_id crash recovery,
all 4 irreversible-operation confirmation categories, retention scope guardrails,
specialist consumption of structured metrics, and dsh/llm.enabled=false alignment."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from apps.autopilot.actions import (
    ACTION_SPECS,
    EVALUATOR_VERSIONS,
    SIDE_EFFECT_BOUNDED_JOB,
    SIDE_EFFECT_READ_ONLY,
    collect_metrics,
    execute_confirmed_irreversible,
    get_action_registry,
    read_checkpoint,
    request_guarded_cleanup,
    request_irreversible_change,
    run_evaluation,
    start_training,
)
from apps.autopilot.agents.benchmark import Benchmark
from apps.autopilot.agents.gpu_monitor import GpuMonitor
from apps.autopilot.dsh.agent_tools import AgentTools
from apps.autopilot.evidence import Evidence
from apps.autopilot.executor import Executor
from apps.autopilot.scheduler import budget_state
from apps.autopilot.spec import default_spec
from apps.autopilot.state import (
    IRREVERSIBLE_CATEGORIES,
    check_cleanup_authorization,
    classify_irreversible_request,
    format_pending_impact_markdown,
    load_dispatch_ledger,
    make_dispatch_id,
    normalize_retention_policy,
    recover_unrecorded_dispatches,
    snapshot_state_verification,
)
from apps.console.jobs import JobManager
from MyFlows.utils.checkpoint import save_training_state
from tests.system.harness import FAKE_EVAL_MODULE, FAKE_MODULE, Harness, wait_for


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _tree_hashes(directory: Path) -> dict[str, str]:
    out = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(directory))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


class ActionRegistryTest(unittest.TestCase):
    def test_registry_exposes_all_four_bounded_actions_with_schemas_and_side_effects(self):
        registry = get_action_registry()
        self.assertEqual(set(registry.names()), {"start_training", "collect_metrics", "run_evaluation", "read_checkpoint"})
        specs = registry.specs()
        self.assertEqual(set(specs), set(ACTION_SPECS))
        self.assertEqual(registry.side_effect("start_training"), SIDE_EFFECT_BOUNDED_JOB)
        self.assertEqual(registry.side_effect("run_evaluation"), SIDE_EFFECT_BOUNDED_JOB)
        self.assertEqual(registry.side_effect("collect_metrics"), SIDE_EFFECT_READ_ONLY)
        self.assertEqual(registry.side_effect("read_checkpoint"), SIDE_EFFECT_READ_ONLY)
        for name, spec in specs.items():
            self.assertTrue(spec["idempotent"], name)
            self.assertIn("input_schema", spec)
            self.assertIn("output_schema", spec)
            self.assertIn("existing_entry", spec)
        self.assertTrue(specs["start_training"]["requires_dispatch_id"])
        self.assertTrue(specs["run_evaluation"]["requires_dispatch_id"])
        self.assertFalse(specs["collect_metrics"]["requires_dispatch_id"])
        self.assertFalse(specs["read_checkpoint"]["requires_dispatch_id"])
        self.assertTrue(registry.validate_params("start_training", {}))
        self.assertEqual(registry.validate_params("collect_metrics", {"attempt_or_run_dir": "."}), [])


class DispatchIdempotencyCrashRecoveryTest(unittest.TestCase):
    """Mandatory integration test: crash AFTER job submitted and BEFORE attempt write-back."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.h = Harness(Path(self._tmp.name), {"step_s": 0.03}, start=False)

    def tearDown(self):
        self.h.close()
        self._tmp.cleanup()

    def _prepare_queued_trial(self, service, cid: str):
        service.create_campaign(self.h.spec(campaign_id=cid, baseline={"seeds": [1]}, strategy={"max_candidates": 1}))
        res = service.submit_trials(cid, [{"delta": {"lr": 0.001, "batch": 2}}], source="user")
        self.assertTrue(res[0]["queued"], res)
        store = service.store(cid)
        trial = store.load_trial(res[0]["trial_id"])
        return store, trial

    def test_crash_after_job_submit_before_attempt_writeback_recovers_without_double_submit_or_double_budget(self):
        service = self.h.start()
        cid = "crash-writeback"
        store, trial = self._prepare_queued_trial(service, cid)
        dispatch_id = make_dispatch_id("start_training", campaign_id=cid, trial_id=trial["trial_id"], attempt=1)

        # Simulate crash RIGHT AFTER JobManager.submit succeeds and BEFORE bind_dispatch_job / save_trial!
        real_submit = self.h.jobs.submit
        submitted_job_ids: list[str] = []

        def submit_then_crash(**kwargs):
            job = real_submit(**kwargs)
            submitted_job_ids.append(job["id"])
            raise RuntimeError("simulated process crash right after job submission before attempt writeback")

        with mock.patch.object(self.h.jobs, "submit", side_effect=submit_then_crash):
            with self.assertRaisesRegex(RuntimeError, "simulated process crash"):
                start_training(
                    service.executor,
                    store,
                    trial,
                    1,
                    split=store.load()["state"]["provenance"]["split"],
                    dispatch_id=dispatch_id,
                )

        # Verify crash state on disk: job exists in JobManager, ledger has intent, trial.json has ZERO attempts!
        self.assertEqual(len(submitted_job_ids), 1)
        original_job_id = submitted_job_ids[0]
        on_disk_trial = store.load_trial(trial["trial_id"])
        self.assertEqual(on_disk_trial["attempts"], [], "attempt write-back must not have occurred before crash")
        self.assertEqual(on_disk_trial["status"], "queued")
        ledger = load_dispatch_ledger(store.dir)
        self.assertEqual(ledger["dispatches"][dispatch_id]["status"], "submitting")
        self.assertIsNone(ledger["dispatches"][dispatch_id]["job_id"])

        # Simulate full console/service restart (reloading JobManager from *.job.json on disk).
        service.shutdown()
        self.h.jobs.shutdown()
        restarted_jobs = JobManager(self.h.tmp / "console", self.h.repo, python=sys.executable, poll_interval_s=0.05).start()
        self.h.jobs = restarted_jobs
        restarted_executor = Executor(restarted_jobs, python=sys.executable, module=FAKE_MODULE, poll_s=0.05)

        # Now invoke start_training again with the same trial & dispatch_id -> MUST adopt, NEVER submit a 2nd job!
        fresh_trial = store.load_trial(trial["trial_id"])
        adopted_res = start_training(
            restarted_executor,
            store,
            fresh_trial,
            1,
            split=store.load()["state"]["provenance"]["split"],
            dispatch_id=dispatch_id,
        )
        self.assertTrue(adopted_res["ok"], adopted_res)
        self.assertTrue(adopted_res["adopted"], "recovery must adopt the already-submitted job")
        self.assertEqual(adopted_res["job_id"], original_job_id)
        self.assertEqual(adopted_res["dispatch_id"], dispatch_id)

        # Calling start_training a THIRD time for the same attempt is also idempotent.
        third_res = start_training(
            restarted_executor,
            store,
            store.load_trial(trial["trial_id"]),
            1,
            dispatch_id=dispatch_id,
        )
        self.assertTrue(third_res["ok"])
        self.assertTrue(third_res["adopted"])
        self.assertEqual(third_res["job_id"], original_job_id)

        # Queue must contain ONLY 1 job for this attempt!
        all_jobs = restarted_jobs.list()
        self.assertEqual(len(all_jobs), 1, f"expected 1 job in queue, got {all_jobs}")
        self.assertEqual(all_jobs[0]["id"], original_job_id)
        self.assertEqual(all_jobs[0]["dispatch_id"], dispatch_id)

        # Wait for the adopted job to finish and verify single-counted budget & dispatch events!
        doc = store.load()
        reloaded_trial = store.load_trial(trial["trial_id"])
        attempt = restarted_executor.wait(
            store,
            reloaded_trial,
            reloaded_trial["attempts"][0],
            doc["spec"],
            should_stop=lambda: False,
        )
        self.assertEqual(attempt["status"], "succeeded", attempt)
        self.assertGreater(attempt["run_s"], 0.0)

        final_trial = store.load_trial(trial["trial_id"])
        self.assertEqual(len(final_trial["attempts"]), 1)
        self.assertEqual(final_trial["attempts"][0]["job_id"], original_job_id)
        self.assertEqual(final_trial["attempts"][0]["dispatch_id"], dispatch_id)

        used = budget_state([final_trial])
        self.assertEqual(used["trials_started"], 1)
        self.assertEqual(used["attempts"], 1)
        self.assertAlmostEqual(used["run_s"], attempt["run_s"], places=6)

        dispatch_events = store.events(0, ("dispatch",))
        self.assertEqual(len(dispatch_events), 1, "exactly one dispatch event should be recorded")
        self.assertEqual(dispatch_events[0]["job_id"], original_job_id)

    def test_recover_unrecorded_dispatches_reconciles_orphaned_job_at_startup(self):
        service = self.h.start()
        cid = "startup-reconcile"
        store, trial = self._prepare_queued_trial(service, cid)
        dispatch_id = make_dispatch_id("start_training", campaign_id=cid, trial_id=trial["trial_id"], attempt=1)
        real_submit = self.h.jobs.submit

        def submit_and_die(**kwargs):
            real_submit(**kwargs)
            raise RuntimeError("crash before save_trial")

        with mock.patch.object(self.h.jobs, "submit", side_effect=submit_and_die):
            with self.assertRaises(RuntimeError):
                service.executor.submit(store, trial, 1, dispatch_id=dispatch_id)

        self.assertEqual(store.load_trial(trial["trial_id"])["attempts"], [])
        recovered = recover_unrecorded_dispatches(store, self.h.jobs)
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0]["dispatch_id"], dispatch_id)
        reconciled = store.load_trial(trial["trial_id"])
        self.assertEqual(len(reconciled["attempts"]), 1)
        self.assertTrue(reconciled["attempts"][0]["adopted"])
        self.assertEqual(reconciled["status"], "running")
        # Wait cleanly for the spawned subprocess so tearDown leaves no live child process.
        self.assertTrue(wait_for(lambda: self.h.jobs.get(recovered[0]["job_id"])["status"] in ("succeeded", "failed", "cancelled"), timeout=30))

    def test_start_training_guardrails_reject_unprechecked_bad_cause_or_split_mismatch(self):
        service = self.h.start()
        cid = "start-guards"
        store, trial = self._prepare_queued_trial(service, cid)

        r1 = start_training(service.executor, store, trial, 1, prechecked=False)
        self.assertFalse(r1["ok"])
        self.assertEqual(r1["status"], "rejected")

        r2 = start_training(service.executor, store, trial, 1, cause="invalid_cause")
        self.assertFalse(r2["ok"])

        r3 = start_training(service.executor, store, trial, 1, split={"split_file": "other_split.json"})
        self.assertFalse(r3["ok"])
        self.assertIn("split_file", r3["error"])

        r4 = start_training(service.executor, store, trial, 1, config={"unknown_arg_xyz": 1})
        self.assertFalse(r4["ok"])
        self.assertIn("白名单", r4["error"])
        self.assertEqual(self.h.jobs.list(), [])


class CollectMetricsActionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self._tmp.name) / "trials" / "t001" / "attempt-1"
        self.campaign_dir = Path(self._tmp.name)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self._tmp.cleanup()

    def test_cursor_idempotency_units_citations_and_explicit_unknowns(self):
        # Phase 1: only training step rows exist, no epoch validation and no resources.jsonl yet.
        _write_jsonl(
            self.run_dir / "metrics.jsonl",
            [
                {"kind": "step", "epoch": 1, "step": 1, "loss": 0.9, "unix_s": 100.0, "data_load_ms": 2.0, "step_time_ms": 20.0, "batch_size": 4},
                {"kind": "step", "epoch": 1, "step": 2, "loss": 0.7, "unix_s": 101.0, "data_load_ms": 2.0, "step_time_ms": 20.0, "batch_size": 4},
            ],
        )
        c0 = {"metrics_offset": 0, "resources_offset": 0, "log_offset": 0, "metrics_lines": 0, "resources_lines": 0}
        first = collect_metrics(self.run_dir, cursor=c0, campaign_dir=self.campaign_dir, trial_id="t001", attempt_no=1)
        second = collect_metrics(self.run_dir, cursor=c0, campaign_dir=self.campaign_dir, trial_id="t001", attempt_no=1)

        # Idempotent re-read for the same cursor!
        self.assertTrue(first["ok"])
        self.assertEqual(first["side_effect"], SIDE_EFFECT_READ_ONLY)
        self.assertEqual(first["step_rows"], second["step_rows"])
        self.assertEqual(first["next_cursor"], second["next_cursor"])
        self.assertEqual(first["metrics"], second["metrics"])
        self.assertEqual(first["unknowns"], second["unknowns"])
        self.assertEqual((first["steps"], first["new_steps"], first["latest_step"]), (2, 2, 2))
        self.assertEqual(first["metrics"]["loss"]["value"], 0.7)
        self.assertEqual(first["metrics"]["loss"]["unit"], "mse/2")
        self.assertEqual(first["metrics"]["loss"]["evidence_ref"]["line"], 2)
        self.assertEqual(first["metrics"]["loss"]["evidence_ref"]["step"], 2)

        # val_angle_mae is null during training steps and explicitly recorded in unknowns!
        self.assertIsNone(first["metrics"]["val_angle_mae"]["value"])
        unknown_fields = {u["field"] for u in first["unknowns"]}
        self.assertIn("val_angle_mae", unknown_fields)
        self.assertIn("gpu_util_median", unknown_fields)
        self.assertIn("mem_peak_mb", unknown_fields)

        # Phase 2: append step 3, epoch 1 validation, and resources.jsonl; read from next_cursor.
        _write_jsonl(
            self.run_dir / "metrics.jsonl",
            [
                {"kind": "step", "epoch": 1, "step": 3, "loss": 0.5, "unix_s": 102.0, "data_load_ms": 2.0, "step_time_ms": 20.0, "batch_size": 4},
                {"kind": "epoch", "epoch": 1, "loss": 0.5, "val_loss": 0.4, "val_angle_mae": 0.123, "unix_s": 103.0},
            ],
        )
        _write_jsonl(
            self.run_dir / "resources.jsonl",
            [
                {"unix_s": 100.5, "gpu_utilization_pct": 82.0, "gpu_memory_mib": 2048.0, "gpu_temperature_c": 65.0,
                 "gpu_power_w": 70.0, "gpus": [{"memory_used_mib": 2048.0, "memory_total_mib": 8192.0, "power_w": 70.0, "power_limit_w": 80.0}]},
            ],
        )
        third = collect_metrics(self.run_dir, cursor=first["next_cursor"], campaign_dir=self.campaign_dir, trial_id="t001", attempt_no=1)
        self.assertEqual(third["new_steps"], 1)
        self.assertEqual(third["step_rows"][0]["step"], 3)
        self.assertEqual(third["step_rows"][0]["line"], 3)
        self.assertEqual(len(third["epoch_rows"]), 1)
        self.assertEqual(third["metrics"]["val_angle_mae"]["value"], 0.123)
        self.assertEqual(third["metrics"]["val_angle_mae"]["unit"], "rad")
        self.assertEqual(third["metrics"]["val_angle_mae"]["evidence_ref"]["line"], 4)
        self.assertEqual(third["metrics"]["gpu_util_median"]["value"], 82.0)
        self.assertEqual(third["metrics"]["gpu_util_median"]["unit"], "pct")
        self.assertNotIn("val_angle_mae", {u["field"] for u in third["unknowns"]})
        self.assertNotIn("gpu_util_median", {u["field"] for u in third["unknowns"]})


class RunEvaluationActionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.h = Harness(Path(self._tmp.name), {}, start=True)

    def tearDown(self):
        self.h.close()
        self._tmp.cleanup()

    def test_test_split_blocked_until_model_selection_locked_and_whitelists_enforced(self):
        cid = "eval-guards"
        self.h.service.create_campaign(self.h.spec(campaign_id=cid))
        store = self.h.service.store(cid)
        split_file = store.load()["spec"]["fixed"]["split_file"]
        item = {"key": "t001", "checkpoint": str(self.h.tmp / "ckpt" / "best"), "args": {"lr": 0.001, "batch": 2, "split_file": split_file}}

        # Independent test split blocked before model selection lock
        blocked = run_evaluation(
            self.h.jobs, store, items=[item], split="test", module=FAKE_EVAL_MODULE, repo_root=self.h.repo, poll_s=0.05
        )
        self.assertFalse(blocked["ok"])
        self.assertEqual(blocked["status"], "blocked")
        self.assertIn("选模锁定", blocked["error"])
        self.assertEqual(self.h.jobs.list(), [])

        # Unknown item field rejected
        bad_item = {**item, "shell_cmd": "rm -rf /"}
        rej1 = run_evaluation(
            self.h.jobs, store, items=[bad_item], split="val", module=FAKE_EVAL_MODULE, repo_root=self.h.repo, poll_s=0.05
        )
        self.assertFalse(rej1["ok"])
        self.assertEqual(rej1["status"], "rejected")

        # Unknown model arg rejected by validate_single whitelist
        bad_args_item = {**item, "args": {**item["args"], "non_whitelisted_arg": 123}}
        rej2 = run_evaluation(
            self.h.jobs, store, items=[bad_args_item], split="val", module=FAKE_EVAL_MODULE, repo_root=self.h.repo, poll_s=0.05
        )
        self.assertFalse(rej2["ok"])
        self.assertEqual(rej2["status"], "rejected")

        # Mismatched evaluator version rejected
        rej3 = run_evaluation(
            self.h.jobs, store, items=[item], split="test", evaluator_version="evaluate_donkey:v999",
            model_selection_locked=True, module=FAKE_EVAL_MODULE, repo_root=self.h.repo, poll_s=0.05,
        )
        self.assertFalse(rej3["ok"])
        self.assertEqual(rej3["status"], "rejected")

        # Closed-loop unknown arg rejected
        rej4 = run_evaluation(
            self.h.jobs, store, evaluator="udacity_drive", model_path="m.onnx",
            closed_loop_config={"track": "lake", "evil_arg": True}, poll_s=0.05,
        )
        self.assertFalse(rej4["ok"])
        self.assertEqual(rej4["status"], "rejected")
        self.assertEqual(self.h.jobs.list(), [])

    def test_evaluation_runs_when_locked_and_dispatch_id_prevents_double_submit_after_crash(self):
        cid = "eval-idempotent"
        self.h.service.create_campaign(self.h.spec(campaign_id=cid))
        store = self.h.service.store(cid)
        split_file = store.load()["spec"]["fixed"]["split_file"]
        items = [{"key": "t001", "checkpoint": str(self.h.tmp / "ckpt" / "best"), "args": {"lr": 0.001, "batch": 2, "split_file": split_file}}]
        did = make_dispatch_id("run_evaluation", campaign_id=cid, scope="evaluate_donkey:test")

        # Crash right after JobManager.submit before bind_dispatch_job!
        real_submit = self.h.jobs.submit
        submitted = []

        def submit_then_crash(**kwargs):
            job = real_submit(**kwargs)
            submitted.append(job["id"])
            raise RuntimeError("crash after eval submit")

        with mock.patch.object(self.h.jobs, "submit", side_effect=submit_then_crash):
            with self.assertRaisesRegex(RuntimeError, "crash after eval submit"):
                run_evaluation(
                    self.h.jobs, store, items=items, split="test", dispatch_id=did,
                    model_selection_locked=True, module=FAKE_EVAL_MODULE, repo_root=self.h.repo, poll_s=0.05,
                )

        self.assertEqual(len(submitted), 1)
        # Re-run with the same dispatch_id -> adopts existing job cleanly without submitting a second!
        res = run_evaluation(
            self.h.jobs, store, items=items, split="test", dispatch_id=did,
            model_selection_locked=True, module=FAKE_EVAL_MODULE, repo_root=self.h.repo, poll_s=0.05,
        )
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["adopted"])
        self.assertEqual(res["job_id"], submitted[0])
        self.assertEqual(res["status"], "succeeded")
        self.assertEqual(res["exit_code"], 0)
        self.assertEqual(res["samples"], 5)
        self.assertEqual(res["evaluator_version"], EVALUATOR_VERSIONS["evaluate_donkey"])
        self.assertIsNotNone(res["evaluator_fingerprint"].get("sha256"))
        self.assertGreaterEqual(res["gpu_cost_s"], 0.0)
        self.assertIn("t001", res["metrics"]["by_key"])
        self.assertTrue(res["evidence_refs"])
        self.assertEqual(len(self.h.jobs.list()), 1)


class ReadCheckpointActionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.run_dir = self.root / "trials" / "t001" / "attempt-1"
        self.states_dir = self.run_dir / "states"
        self.states_dir.mkdir(parents=True, exist_ok=True)
        save_training_state(
            self.states_dir, [], None, 0,
            {"epoch": 0, "global_step": 0, "loss": 0.6, "running_loss": None, "first_loss": 0.6, "lr": 0.004},
            keep=3,
        )
        save_training_state(
            self.states_dir, [], None, 10,
            {"epoch": 0, "global_step": 10, "loss": 120.0, "running_loss": 100.0, "first_loss": 0.6, "lr": 0.004},
            keep=3,
        )
        self.trial = {
            "trial_id": "t001",
            "status": "running",
            "attempts": [{"attempt": 1, "run_dir": str(self.run_dir)}],
        }

    def tearDown(self):
        self._tmp.cleanup()

    def test_read_checkpoint_is_strictly_readonly_and_checks_anomaly_compatibility(self):
        before = _tree_hashes(self.states_dir)

        res0 = read_checkpoint(self.trial, attempt=1, step=0, campaign_dir=self.root, anomaly_start_step=1)
        self.assertTrue(res0["ok"])
        self.assertEqual(res0["side_effect"], SIDE_EFFECT_READ_ONLY)
        self.assertTrue(res0["found"] and res0["integrity_ok"])
        self.assertEqual(res0["step"], 0)
        self.assertEqual(len(res0["manifest_digest"]), 64)
        self.assertTrue(res0["compatible_with_anomaly"])
        self.assertTrue(res0["evidence_refs"])

        # Step 10 has blown-up running_loss and is after anomaly_start_step=1 -> incompatible
        res10 = read_checkpoint(self.trial, attempt=1, step=10, campaign_dir=self.root, anomaly_start_step=1)
        self.assertTrue(res10["integrity_ok"])
        self.assertFalse(res10["compatible_with_anomaly"])
        self.assertTrue(res10["compatibility_reasons"])

        # Without explicit step, anomaly_start_step=1 selects compatible step 0!
        auto = read_checkpoint(self.trial, campaign_dir=self.root, anomaly_start_step=1)
        self.assertEqual(auto["step"], 0)
        self.assertTrue(auto["compatible_with_anomaly"])

        # Files on disk must be 100% untouched (read-only guarantee)
        self.assertEqual(_tree_hashes(self.states_dir), before)

    def test_corrupted_and_cleaned_checkpoints_report_explicit_errors_and_unknowns(self):
        # Corrupt step-000000010 checkpoint.npz
        corrupt_dir = self.states_dir / "step-000000010"
        (corrupt_dir / "checkpoint.npz").write_bytes(b"corrupted-bytes")
        before = _tree_hashes(corrupt_dir)

        bad = read_checkpoint(self.trial, attempt=1, step=10, campaign_dir=self.root)
        self.assertFalse(bad["ok"])
        self.assertTrue(bad["found"])
        self.assertFalse(bad["integrity_ok"])
        self.assertIn("校验和", bad["integrity_error"])
        self.assertTrue(bad["unknowns"])
        self.assertEqual(_tree_hashes(corrupt_dir), before, "corrupted state must not be mutated or deleted")

        # Snapshot verification before cleanup, then simulate cleaned legacy state
        snaps = snapshot_state_verification(self.trial, campaign_dir=self.root)
        self.assertEqual(len(snaps), 2)
        cleaned_trial = {
            "trial_id": "t003",
            "status": "done",
            "attempts": [{"attempt": 1, "run_dir": str(self.root / "nonexistent" / "attempt-1")}],
            "state_verifications": [snaps[0]],
        }
        cleaned = read_checkpoint(cleaned_trial, attempt=1, step=0)
        self.assertFalse(cleaned["found"])
        self.assertTrue(cleaned["cleaned"])
        self.assertEqual(cleaned["manifest_digest"], snaps[0]["manifest_digest"])
        self.assertTrue(cleaned["unknowns"])


class IrreversibleOperationsAndRetentionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.h = Harness(Path(self._tmp.name), {}, start=False)
        self.service = self.h.start()

    def tearDown(self):
        self.h.close()
        self._tmp.cleanup()

    def test_all_four_irreversible_categories_retention_scope_and_linked_campaigns(self):
        cid = "guardrails-camp"
        self.service.create_campaign(self.h.spec(campaign_id=cid))
        store = self.service.store(cid)
        # Mark campaign as started so objective/split changes require a linked new campaign
        store.update_state(lambda s: s.update(status="paused", started_unix_s=1000.0))

        # --- Category (a): delete_or_overwrite + retention scope policy ---
        keep_all_spec = {**store.load()["spec"], "retention": normalize_retention_policy("keep_all")}
        temp_state_dir = store.dir / "trials" / "t001" / "attempt-1" / "states"
        temp_state_dir.mkdir(parents=True, exist_ok=True)
        (temp_state_dir / "dummy.bin").write_bytes(b"0" * 1024)

        called = []
        guarded = request_guarded_cleanup(
            store,
            keep_all_spec,
            target_kind="trial_states",
            targets=[{"path": str(temp_state_dir), "trial_id": "t001", "attempt": 1}],
            source="executor",
            execute_fn=lambda tgts: called.append(tgts) or len(tgts),
        )
        self.assertFalse(guarded["authorized"])
        self.assertEqual(guarded["executed_count"], 0)
        self.assertEqual(called, [], "unauthorized deletion must NEVER execute silently")
        self.assertTrue(temp_state_dir.is_dir(), "temp states must remain intact until confirmed")
        self.assertEqual(guarded["pending"]["category"], "delete_or_overwrite")
        self.assertEqual(guarded["pending"]["status"], "pending_confirmation")
        self.assertGreaterEqual(guarded["impact_preview"]["estimated_bytes"], 1024)

        # Even under keep_baseline_and_top_k, deleting a baseline checkpoint or raw data is unauthorized!
        default_ret_spec = {**store.load()["spec"], "retention": normalize_retention_policy("keep_baseline_and_top_k")}
        auth_ckpt = check_cleanup_authorization(
            default_ret_spec,
            target_kind="checkpoints",
            targets=[
                {"path": str(store.dir / "t001/ckpt"), "trial_id": "t001", "phase": "baseline"},
                {"path": str(store.dir / "t005/ckpt"), "trial_id": "t005", "phase": "explore"},
            ],
            keep_trial_ids={"t001"},
        )
        self.assertFalse(auth_ckpt["authorized"])
        self.assertEqual([t["trial_id"] for t in auth_ckpt["authorized_targets"]], ["t005"])
        self.assertEqual([t["trial_id"] for t in auth_ckpt["unauthorized_targets"]], ["t001"])

        auth_data = check_cleanup_authorization(
            default_ret_spec, target_kind="data", targets=[{"path": str(self.h.repo / "mycar/data")}]
        )
        self.assertFalse(auth_data["authorized"])

        # Executing the confirmed delete_or_overwrite pending item removes only the confirmed target
        del_out = execute_confirmed_irreversible(store, guarded["pending"], service=self.service)
        self.assertTrue(del_out["executed"])
        self.assertFalse(temp_state_dir.exists())

        # --- Category (b): expand_quota_or_gpu ---
        quota_req = request_irreversible_change(
            store,
            operation="update_campaign",
            payload={"budget": {"max_trials": 50, "wall_time_s": 36000}},
            source="console",
        )
        self.assertEqual(quota_req["classification"]["category"], "expand_quota_or_gpu")
        self.assertFalse(quota_req["classification"]["creates_linked_campaign"])
        self.assertEqual(quota_req["pending"]["status"], "pending_confirmation")
        quota_out = execute_confirmed_irreversible(store, quota_req["pending"], service=self.service)
        self.assertEqual(quota_out["applied_budget"]["max_trials"], 50)
        self.assertEqual(store.load()["spec"]["budget"]["max_trials"], 50)

        # Also verify external GPU occupation classification
        gpu_cls = classify_irreversible_request("occupy_gpu", {"reason": "抢占他人 GPU"}, campaign_doc=store.load())
        self.assertEqual(gpu_cls["category"], "expand_quota_or_gpu")

        # --- Category (c): change_objective_or_metric -> linked new campaign after confirmation ---
        obj_req = request_irreversible_change(
            store,
            operation="update_campaign",
            payload={"objective": {"metric": "val_loss", "direction": "minimize"}},
            source="console",
            new_campaign_id="guardrails-camp-val-loss",
        )
        self.assertEqual(obj_req["classification"]["category"], "change_objective_or_metric")
        self.assertTrue(obj_req["classification"]["creates_linked_campaign"])
        obj_out = execute_confirmed_irreversible(store, obj_req["pending"], service=self.service)
        self.assertTrue(obj_out["creates_linked_campaign"])
        self.assertEqual(obj_out["linked_campaign_id"], "guardrails-camp-val-loss")
        # Original campaign stays unchanged & traceable; new campaign has new objective + lineage!
        self.assertEqual(store.load()["spec"]["objective"]["metric"], "val_angle_mae")
        linked_obj = self.service.get_campaign("guardrails-camp-val-loss")
        self.assertEqual(linked_obj["spec"]["objective"]["metric"], "val_loss")
        self.assertEqual(linked_obj["state"]["provenance"]["lineage"]["parent_campaign_id"], cid)

        # --- Category (d): modify_split_or_test -> linked new campaign with fresh split ---
        split_req = request_irreversible_change(
            store,
            operation="update_campaign",
            payload={"fixed": {"val_size": 12, "split_seed": 99}},
            source="console",
            new_campaign_id="guardrails-camp-split99",
        )
        self.assertEqual(split_req["classification"]["category"], "modify_split_or_test")
        self.assertTrue(split_req["classification"]["creates_linked_campaign"])
        split_out = execute_confirmed_irreversible(store, split_req["pending"], service=self.service)
        self.assertEqual(split_out["linked_campaign_id"], "guardrails-camp-split99")
        orig_split = store.load()["state"]["provenance"]["split"]["split_hash"]
        new_split = self.service.get_campaign("guardrails-camp-split99")["state"]["provenance"]["split"]["split_hash"]
        self.assertNotEqual(orig_split, new_split, "linked campaign must generate its own fresh split")
        self.assertEqual(store.load()["spec"]["fixed"]["split_seed"], 42, "original split remains immutable")

        # Verify all 4 categories exist and Reporter markdown formatter renders them cleanly
        pending_items = store.load()["state"]["pending"]
        self.assertEqual(set(IRREVERSIBLE_CATEGORIES), {p["category"] for p in pending_items})
        md = "\n".join(format_pending_impact_markdown(pending_items))
        self.assertIn("不可逆操作待确认项与影响范围", md)
        self.assertIn("删除或覆盖数据与检查点", md)
        self.assertIn("扩大配额或占用他人 GPU", md)
        self.assertIn("更改评测口径或目标", md)
        self.assertIn("改动划分或测试集", md)


class SpecialistsAndDshAlignmentTest(unittest.TestCase):
    def test_specialists_consume_collect_metrics_action_return_with_units_and_citations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "trials" / "t001" / "attempt-1"
            _write_jsonl(
                run_dir / "metrics.jsonl",
                [
                    {"kind": "step", "epoch": 1, "step": i + 1, "loss": 0.5, "unix_s": 100.0 + i,
                     "data_load_ms": 30.0, "step_time_ms": 20.0, "batch_size": 4}
                    for i in range(10)
                ],
            )
            _write_jsonl(
                run_dir / "resources.jsonl",
                [
                    {"unix_s": 100.5 + i, "gpu_utilization_pct": 25.0, "gpu_memory_mib": 1024.0,
                     "gpus": [{"memory_used_mib": 1024.0, "memory_total_mib": 8192.0}]}
                    for i in range(8)
                ],
            )
            collected = collect_metrics(run_dir, campaign_dir=root, trial_id="t001", attempt_no=1)
            trial = {
                "trial_id": "t001",
                "phase": "baseline",
                "status": "done",
                "params": {"lr": 0.001, "batch": 2, "num_workers": 0, "seed": 1},
                "verdict": {"status": "valid"},
                "result": {"metrics": {"val_angle_mae": 0.15}},
                "attempts": [{"attempt": 1, "run_dir": str(run_dir)}],
            }
            trial2 = {**trial, "trial_id": "t002", "params": {**trial["params"], "seed": 2},
                      "result": {"metrics": {"val_angle_mae": 0.17}}}
            ev = Evidence(spec=default_spec("dev"), state={}, trials=[trial, trial2],
                          summaries={"t001": collected, "t002": collected})

            gpu_findings = GpuMonitor().diagnose(ev)
            data_bound = [f for f in gpu_findings if f.kind == "data_bound"]
            self.assertEqual(len(data_bound), 2)
            # Citations automatically inherit unit/step/line from collect_metrics output!
            ev_item = data_bound[0].evidence[0]
            self.assertEqual(ev_item["metric"], "data_share")
            self.assertEqual(ev_item["unit"], "ratio")
            self.assertEqual(ev_item["step"], 10)
            self.assertEqual(ev_item["line"], 10)

            bench_findings = Benchmark().diagnose(ev)
            self.assertTrue(any(f.kind == "noise_level" for f in bench_findings))

    def test_dsh_agent_tools_surface_irreversible_pending_and_dispatch_id_with_llm_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            h = Harness(Path(tmp), {}, start=True)
            try:
                cid = "dsh-align"
                # Controlled/demo setting: llm.enabled=False
                h.service.create_campaign(h.spec(campaign_id=cid, llm={"enabled": False}))
                store = h.service.store(cid)
                self.assertFalse(store.load()["spec"]["llm"]["enabled"])
                self.assertIn("未启用 LLM", store.load()["state"]["llm"]["disabled_reason"])

                req = request_irreversible_change(
                    store, operation="expand_quota", payload={"budget": {"max_trials": 30}}, source="console"
                )
                tools = AgentTools(h.service)
                view = tools.call("get_campaign", {"campaign_id": cid}, source="llm:headless")
                self.assertEqual(len(view["pending"]), 1)
                self.assertEqual(view["pending"][0]["category"], "expand_quota_or_gpu")
                self.assertEqual(view["pending"][0]["id"], req["pending"]["id"])
                self.assertIn("impact_preview", view["pending"][0])
            finally:
                h.close()


if __name__ == "__main__":
    unittest.main()
