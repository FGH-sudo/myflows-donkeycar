"""P0.1 tests: per-attempt evidence/verdict contract, structured event tracing, idempotent backfill,
strictly read-only legacy replay (real archives), image content digest, and isolated knowledge snapshots."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from apps.autopilot.evidence import (
    ATTEMPT_VERDICT_FILENAME,
    ATTEMPT_VERDICT_SCHEMA_VERSION,
    Evidence,
    build_attempt_verdict,
    load_attempt_verdict,
    make_evidence_ref,
    make_metric,
    make_unknown,
    parse_run_id,
    validate_attempt_verdict,
)
from apps.autopilot.files import write_json
from apps.autopilot.memory import CampaignStore, KnowledgeBase, snapshot_knowledge_base
from apps.autopilot.provenance import data_hash, evaluator_fingerprint, image_content_digest
from apps.autopilot.replay import read_evidence_slice, replay_attempt, replay_campaign, replay_trial

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = REPO_ROOT / "runs" / "autopilot"


def _snapshot_tree_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")


def _base_spec(campaign_id: str = "ev-test-001") -> dict:
    return {
        "schema_version": 3,
        "campaign_id": campaign_id,
        "title": "Evidence Contract Test",
        "mode": "dev",
        "task": "donkey_resnet18_single",
        "objective": {"metric": "val_angle_mae", "direction": "minimize"},
        "baseline": {"lr": 0.001, "batch": 2, "num_workers": 0, "seeds": [1, 2]},
        "fixed": {"max_samples": 100, "epochs": 2, "conv_backend": "cuda_native_register"},
        "space": {"lr": [0.0005, 0.001], "batch": [2]},
        "strategy": {"name": "candidate_list", "max_candidates": 2, "seed": 0},
        "budget": {"max_trials": 6, "trial_timeout_s": 600.0, "wall_time_s": 3600.0,
                   "max_retries": 1, "max_gpu_memory_mb": None},
        "online": {"divergence_windows": 3, "divergence_factor": 3.0, "window_steps": 10,
                   "hang_timeout_s": 120.0, "gpu_idle_pct": 35.0, "explosion_factor": 100.0},
        "rollback": {"enabled": True, "max_rollbacks": 2, "lr_factor": 0.5, "state_every": 10, "oom_half_batch": True},
    }


def _make_fake_state(state_dir: Path, *, step: int = 0) -> Path:
    """Create a real MyFlows-compatible verified TrainingState directory (manifest + checksummed payload)."""
    state_dir.mkdir(parents=True, exist_ok=True)
    payload = b"dummy-weights-and-optimizer-bytes"
    (state_dir / "state.npz").write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    manifest = {
        "schema_version": 1,
        "global_step": step,
        "epoch": 0,
        "lr": 0.005,
        "loss": 0.5,
        "running_loss": 0.5,
        "first_loss": 0.5,
        "files": {"state.npz": {"sha256": sha, "bytes": len(payload)}},
    }
    write_json(state_dir / "manifest.json", manifest)
    return state_dir


class AttemptVerdictContractTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_fresh_attempt_written_before_state_cleanup_and_validated(self):
        store = CampaignStore(self.root, "fresh-001")
        spec = _base_spec("fresh-001")
        split = {"split_file": "splits/s1.json", "split_hash": "sh1", "val_hash": "vh1",
                 "train_count": 80, "val_count": 20, "test_count": 0, "kind": "random",
                 "data_hash": "dh1", "image_content_digest": "imgsha1"}
        store.dir.mkdir(parents=True, exist_ok=True)
        store.save({"schema_version": 3, "spec": spec, "state": {"provenance": {"split": split}}})

        run_dir = store.attempt_dir("t001", 1)
        run_dir.mkdir(parents=True, exist_ok=True)
        _make_fake_state(run_dir / "states" / "step-000000000", step=0)
        _write_jsonl(run_dir / "metrics.jsonl", [
            {"unix_s": 100.1, "kind": "step", "epoch": 1, "step": 1, "loss": 0.65,
             "step_time_ms": 40.0, "data_load_ms": 4.0, "batch_size": 2},
            {"unix_s": 100.2, "kind": "step", "epoch": 1, "step": 2, "loss": 0.42,
             "step_time_ms": 38.0, "data_load_ms": 4.0, "batch_size": 2},
        ])
        _write_jsonl(run_dir / "resources.jsonl", [
            {"unix_s": 100.15, "gpu_utilization_pct": 82.0, "gpu_memory_mib": 2048.0,
             "gpu_temperature_c": 64.0, "gpu_power_w": 55.0,
             "gpus": [{"memory_total_mib": 8188.0, "power_w": 55.0, "power_limit_w": 80.0}]},
        ])
        write_json(run_dir / "result.json", {
            "status": "succeeded", "exit_code": 0, "steps": 2, "global_step": 2, "epochs_completed": 1,
            "stopped_early": False, "stopped_by_file": False,
            "metrics": {"val_angle_mae": 0.045, "val_angle_mae_final": 0.045, "val_loss": 0.003,
                        "last_train_loss": 0.42, "best_epoch": 1},
            "memory": {"source": "cupy_memory_pool", "peak_pool_mb": 1400.0, "device_total_mb": 8188.0},
            "timing": {"run_s": 3.5, "lock_wait_s": 0.01},
            "samples": {"train": 80, "val": 20, "trained": 80, "expected_trained": 80},
            "backend": {"requested": "cuda_native_register", "actual": "cuda_native_register"},
            "data": {"val_hash": "vh1", "data_hash": "dh1", "split_file": "splits/s1.json"},
        })
        trial = {
            "trial_id": "t001", "campaign_id": "fresh-001", "phase": "baseline",
            "params": {"lr": 0.001, "batch": 2, "num_workers": 0, "seed": 1},
            "resolved_args": {"lr": 0.001, "batch": 2, "num_workers": 0, "seed": 1,
                              "conv_backend": "cuda_native_register"},
            "fingerprint": "fp-t001", "code_hash": "ch-1", "status": "done",
            "precheck": {"passed": True, "reasons": [], "warnings": []},
            "attempts": [{"attempt": 1, "job_id": "j-1", "dispatch_id": "train:fresh-001:t001:attempt-1",
                          "run_dir": str(run_dir), "status": "succeeded", "cause": "first",
                          "overrides": {}, "run_s": 3.5, "lock_wait_s": 0.01, "returncode": 0}],
        }
        ev_fp = evaluator_fingerprint(REPO_ROOT)
        rec = build_attempt_verdict(
            campaign_id="fresh-001", trial=trial, attempt=trial["attempts"][0], spec=spec,
            split=split, verdict={"status": "valid", "kind": None, "reasons": []},
            evaluator=ev_fp, campaign_dir=store.dir,
            budget={"phase": "baseline", "remaining_trials": 5, "remaining_seconds": 3596.5,
                    "used_trials": 1, "used_seconds": 3.5, "attempt_run_s": 3.5, "attempt_lock_wait_s": 0.01,
                    "phase_budget": None},
        )
        self.assertEqual(validate_attempt_verdict(rec), [])
        self.assertEqual(rec["schema_version"], ATTEMPT_VERDICT_SCHEMA_VERSION)
        self.assertEqual(rec["run_id"], "autopilot/fresh-001/t001/attempt-1")
        self.assertEqual(parse_run_id(rec["run_id"]), {"campaign_id": "fresh-001", "trial_id": "t001", "attempt": 1})
        self.assertEqual(rec["metrics"]["val_angle_mae"]["value"], 0.045)
        self.assertEqual(rec["metrics"]["val_angle_mae"]["unit"], "rad")
        self.assertEqual(rec["decision"]["verdict"], "pass")
        self.assertEqual(rec["verification"]["status"], "valid")
        self.assertTrue(rec["verification"]["ranking_eligible"])
        self.assertEqual(rec["config"]["evaluator_fingerprint"]["module"], "apps.train.evaluate_donkey")
        self.assertIsNotNone(rec["config"]["evaluator_fingerprint"]["sha256"])

        # State verification metadata was captured BEFORE state cleanup
        states = rec["observation"]["facts"]["checkpoint_states"]
        self.assertEqual(len(states), 1)
        self.assertEqual(states[0]["step"], 0)
        self.assertFalse(states[0]["cleaned"])
        self.assertIsNotNone(states[0]["manifest_sha256"])

        saved_path = store.save_attempt_verdict("t001", 1, rec, emit_event=True)
        self.assertEqual(saved_path.name, ATTEMPT_VERDICT_FILENAME)
        loaded = load_attempt_verdict(run_dir)
        self.assertEqual(loaded["run_id"], rec["run_id"])

        # Saving again with emit_event=True must NOT duplicate the attempt_verdict event
        store.save_attempt_verdict("t001", 1, rec, emit_event=True)
        ev_rows = store.events_for_run(rec["run_id"], judgment_round=1)
        verdict_events = [e for e in ev_rows if e["kind"] == "attempt_verdict"]
        self.assertEqual(len(verdict_events), 1)
        ev0 = verdict_events[0]
        self.assertEqual(ev0["source"], "verifier")
        self.assertEqual(ev0["target"], rec["run_id"])
        self.assertEqual(ev0["judgment_round"], 1)
        self.assertIsNotNone(ev0["evidence_ref"])
        self.assertTrue(ev0["summary"])

    def test_missing_evidence_marks_invalid_and_preserves_unknowns_and_scheduler_statuses(self):
        store = CampaignStore(self.root, "missing-001")
        spec = _base_spec("missing-001")
        run_dir = store.attempt_dir("t001", 1)
        run_dir.mkdir(parents=True, exist_ok=True)
        # No result.json, no metrics.jsonl, no resources.jsonl!
        trial = {
            "trial_id": "t001", "campaign_id": "missing-001", "phase": "explore",
            "params": {"lr": 0.001, "batch": 2, "seed": 1}, "resolved_args": {"lr": 0.001, "batch": 2, "seed": 1},
            "status": "done", "precheck": {"passed": True, "reasons": [], "warnings": []},
            "attempts": [{"attempt": 1, "job_id": "j-missing", "run_dir": str(run_dir),
                          "status": "succeeded", "cause": "first", "overrides": {}}],
        }
        rec = build_attempt_verdict(
            campaign_id="missing-001", trial=trial, attempt=trial["attempts"][0], spec=spec,
            verdict={"status": "valid", "reasons": []}, campaign_dir=store.dir,
        )
        # Required evidence missing MUST demote 'valid' -> 'invalid' and ranking_eligible -> False
        self.assertEqual(validate_attempt_verdict(rec), [])
        self.assertEqual(rec["verification"]["status"], "invalid")
        self.assertFalse(rec["verification"]["ranking_eligible"])
        self.assertIn("result.json", rec["verification"]["missing_evidence"])
        self.assertIn("metrics.jsonl", rec["verification"]["missing_evidence"])
        self.assertIsNone(rec["metrics"]["val_angle_mae"]["value"])
        self.assertIsNone(rec["metrics"]["gpu_mem_peak_mb"]["value"])
        unknown_fields = {u["field"]: u for u in rec["unknowns"]}
        self.assertIn("result.json", unknown_fields)
        self.assertIn("metrics.val_angle_mae", unknown_fields)
        self.assertIn("metrics.gpu_mem_peak_mb", unknown_fields)
        for u in rec["unknowns"]:
            self.assertIsNone(u["value"])
            self.assertTrue(u["reason"])

        # Non-finite values are never allowed in make_metric
        self.assertIsNone(make_metric(float("nan"), unit="rad")["value"])
        self.assertIsNone(make_metric(float("inf"), unit="rad")["value"])
        self.assertIsNone(make_unknown("metrics.x", "missing")["value"])

        # Scheduler statuses preserved for user_cancelled / precheck_rejected / budget_skipped
        cancelled_attempt = {"attempt": 1, "run_dir": str(run_dir), "status": "cancelled", "note": "用户停止"}
        rec_cancel = build_attempt_verdict(
            campaign_id="missing-001", trial={**trial, "attempts": [cancelled_attempt]},
            attempt=cancelled_attempt, spec=spec, campaign_dir=store.dir,
        )
        self.assertEqual(rec_cancel["decision"]["scheduler_status"], "user_cancelled")
        self.assertIsNone(rec_cancel["decision"]["verdict"])
        self.assertEqual(validate_attempt_verdict(rec_cancel), [])

        rec_skipped = build_attempt_verdict(
            campaign_id="missing-001",
            trial={**trial, "status": "skipped", "skip_reason": "预算用完"},
            attempt=trial["attempts"][0], spec=spec, campaign_dir=store.dir,
        )
        self.assertEqual(rec_skipped["decision"]["scheduler_status"], "budget_skipped")

        rec_rejected = build_attempt_verdict(
            campaign_id="missing-001",
            trial={**trial, "precheck": {"passed": False, "reasons": ["超出空间"], "warnings": []}},
            attempt=trial["attempts"][0], spec=spec, campaign_dir=store.dir,
        )
        self.assertEqual(rec_rejected["decision"]["scheduler_status"], "precheck_rejected")

    def test_evidence_valid_honors_ranking_eligible_for_early_stop(self):
        spec = _base_spec("early-rank")
        trials = [
            {"trial_id": "t001", "phase": "baseline", "status": "done", "params": {"lr": 0.001, "batch": 2, "seed": 1},
             "verdict": {"status": "valid", "kind": None, "reasons": []},
             "result": {"metrics": {"val_angle_mae": 0.08}}},
            {"trial_id": "t002", "phase": "explore", "status": "done", "params": {"lr": 0.0005, "batch": 2, "seed": 1},
             "verdict": {"status": "early_stop", "ranking_eligible": True, "reasons": []},
             "result": {"metrics": {"val_angle_mae": 0.05}}},
            {"trial_id": "t003", "phase": "explore", "status": "done", "params": {"lr": 0.0002, "batch": 2, "seed": 1},
             "verdict": {"status": "early_stop", "ranking_eligible": False, "reasons": []},
             "result": {"metrics": {"val_angle_mae": 0.03}}},
        ]
        ev = Evidence(spec=spec, state={}, trials=trials)
        self.assertEqual([t["trial_id"] for t in ev.valid()], ["t001", "t002"])
        self.assertEqual(ev.best()["trial_id"], "t002")

    def test_interrupted_write_backfill_is_idempotent_and_recovers_orphaned_attempt(self):
        store = CampaignStore(self.root, "recover-001")
        spec = _base_spec("recover-001")
        split = {"split_file": "splits/s1.json", "val_hash": "vh1", "train_count": 40, "val_count": 10}
        store.dir.mkdir(parents=True, exist_ok=True)
        store.save({"schema_version": 3, "spec": spec, "state": {"provenance": {"split": split}}})

        # Simulate crash AFTER job ran and wrote command.json/metrics.jsonl/result.json, BEFORE trial.json or
        # attempt_verdict.json were updated!
        run_dir = store.attempt_dir("t001", 1)
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(run_dir / "command.json", {
            "command": ["python", "-m", "apps.train.train_myflows_donkey"],
            "args": {"lr": 0.001, "batch": 2, "num_workers": 0, "seed": 1, "conv_backend": "cuda_native_register"},
            "job_id": "job-orphan-1", "dispatch_id": "train:recover-001:t001:attempt-1",
            "cause": "first", "overrides": {},
        })
        _write_jsonl(run_dir / "metrics.jsonl", [
            {"unix_s": 200.1, "kind": "step", "epoch": 1, "step": 1, "loss": 0.3,
             "step_time_ms": 20.0, "data_load_ms": 2.0, "batch_size": 2},
        ])
        (run_dir / "train.log").write_text("epoch 1 step 1/1 loss=0.3\n", encoding="utf-8")
        write_json(run_dir / "result.json", {
            "status": "succeeded", "exit_code": 0, "steps": 1, "global_step": 1, "epochs_completed": 1,
            "metrics": {"val_angle_mae": 0.055, "val_loss": 0.004, "last_train_loss": 0.3, "best_epoch": 1},
            "timing": {"run_s": 1.2, "lock_wait_s": 0.0},
            "samples": {"train": 40, "val": 10, "trained": 40, "expected_trained": 40},
            "backend": {"requested": "cuda_native_register", "actual": "cuda_native_register"},
            "data": {"val_hash": "vh1"},
        })

        # Also create an incomplete orphaned attempt (t002/attempt-1) that crashed before result.json/train.log
        run_dir_2 = store.attempt_dir("t002", 1)
        run_dir_2.mkdir(parents=True, exist_ok=True)
        write_json(run_dir_2 / "command.json", {
            "command": ["python", "-m", "apps.train.train_myflows_donkey"],
            "args": {"lr": 0.0005, "batch": 2, "num_workers": 0, "seed": 1},
            "job_id": "job-orphan-2", "cause": "first", "overrides": {},
        })

        # First backfill pass recovers both orphaned attempt verdicts and emits one event per attempt
        recovered1 = store.backfill_missing_verdicts(emit_event=True)
        self.assertEqual(len(recovered1), 2)
        rec = next(r for r in recovered1 if r["trial_id"] == "t001")
        rec2 = next(r for r in recovered1 if r["trial_id"] == "t002")
        self.assertEqual(validate_attempt_verdict(rec), [])
        self.assertEqual(validate_attempt_verdict(rec2), [])
        self.assertEqual(rec["provenance"], "backfilled")
        self.assertEqual(rec["job_id"], "job-orphan-1")
        self.assertEqual(rec["dispatch_id"], "train:recover-001:t001:attempt-1")
        self.assertEqual(rec["decision"]["verdict"], "pass")
        self.assertEqual(rec["verification"]["status"], "valid")
        self.assertIsNotNone(store.load_attempt_verdict("t001", 1))

        self.assertEqual(rec2["decision"]["verdict"], "fail")
        self.assertFalse(rec2["verification"]["ranking_eligible"])
        self.assertIn("result.json", rec2["verification"]["missing_evidence"])
        self.assertIn("result.json", {u["field"] for u in rec2["unknowns"]})

        # Second backfill pass must be a no-op (idempotent, zero duplicate events)
        recovered2 = store.backfill_missing_verdicts(emit_event=True)
        self.assertEqual(recovered2, [])
        same = store.backfill_attempt_verdict("t001", 1, emit_event=True)
        self.assertEqual(same["run_id"], rec["run_id"])
        verdict_events = store.events(kinds=("attempt_verdict",))
        self.assertEqual(len(verdict_events), 2)

    def test_event_structured_fields_and_evidence_slice_safety(self):
        store = CampaignStore(self.root, "trace-001")
        store.dir.mkdir(parents=True, exist_ok=True)
        run_dir = store.attempt_dir("t002", 1)
        _write_jsonl(run_dir / "metrics.jsonl", [
            {"unix_s": 1.0, "kind": "step", "step": 1, "loss": 0.5},
            {"unix_s": 2.0, "kind": "step", "step": 2, "loss": 999.0},
            {"unix_s": 3.0, "kind": "step", "step": 3, "loss": 1200.0},
        ])
        ref = make_evidence_ref(
            run_dir / "metrics.jsonl", step=2, line=2, field="loss", value=999.0, campaign_dir=store.dir,
        )
        row = store.event(
            "online_stop", trial_id="t002", attempt=1, step=2, since_step=1,
            kind="diverged", message="loss 爆炸", judgment_round=1, evidence_ref=ref,
        )
        self.assertEqual(row["seq"], 1)
        self.assertEqual(row["source"], "monitor")
        self.assertEqual(row["run_id"], "autopilot/trace-001/t002/attempt-1")
        self.assertEqual(row["target"], "autopilot/trace-001/t002/attempt-1")
        self.assertEqual(row["judgment_round"], 1)
        self.assertEqual(row["online_stop_kind"], "diverged")
        self.assertEqual(row["evidence_ref"]["line"], 2)

        sliced = read_evidence_slice(store.dir, row["evidence_ref"], context_lines=1)
        self.assertTrue(sliced["exists"])
        self.assertEqual(sliced["line"], 2)
        highlighted = [item for item in sliced["lines"] if item["highlighted"]]
        self.assertEqual(len(highlighted), 1)
        self.assertEqual(highlighted[0]["parsed"]["step"], 2)
        self.assertEqual(highlighted[0]["parsed"]["loss"], 999.0)

        # Path traversal must be rejected cleanly and large context_lines clamped by max_lines
        bad = read_evidence_slice(store.dir, {"file": "../../outside.txt", "line": 1})
        self.assertFalse(bad["exists"])
        self.assertIn("escapes", bad.get("error", ""))
        clamped = read_evidence_slice(store.dir, row["evidence_ref"], context_lines=999, max_lines=2)
        self.assertTrue(clamped["exists"])
        self.assertLessEqual(len(clamped["lines"]), 2)

        # Explicit verification dict omitting ranking_eligible still defaults safely
        rec_min = build_attempt_verdict(
            campaign_id="trace-001",
            trial={"trial_id": "t002", "phase": "explore", "params": {"lr": 0.001, "batch": 2, "seed": 1},
                   "resolved_args": {"lr": 0.001, "batch": 2, "seed": 1}, "status": "done",
                   "attempts": [{"attempt": 1, "run_dir": str(run_dir), "status": "succeeded"}]},
            attempt={"attempt": 1, "run_dir": str(run_dir), "status": "succeeded"},
            spec=_base_spec("trace-001"),
            verification={"status": "failed", "failure_kind": "diverged", "failure_category": "training"},
            campaign_dir=store.dir,
        )
        self.assertEqual(validate_attempt_verdict(rec_min), [])
        self.assertFalse(rec_min["verification"]["ranking_eligible"])


def _write_legacy_replay_fixture(root: Path) -> None:
    """Retain the E3 loss trace, retry score and reboot signature in small legacy-format campaigns."""
    losses = [
        0.6013217568397522, 23255958., 164959.5, 6091.64404296875, 69238.7421875, 45392.75,
        2149.413330078125, 3808.82177734375, 231579.78125, 80590.7578125, 18774.783203125,
        13412.111328125, 5277.73388671875, 10943.095703125, 2067.0625, 2911.961669921875,
        3016.0517578125, 1228.8055419921875, 1959.955810546875, 918.3917236328125,
        2122.517822265625, 5818.7587890625, 819.9805297851562, 3562.421142578125, 2513.00927734375,
        2065.892333984375, 854.3790893554688, 1623.8570556640625, 798.2857055664062, 422.9780578613281,
    ]
    for campaign, count, budget in (("e3-rollback-demo", 3, 6), ("formal-full-002", 13, 18), ("tpe-demo", 9, 10)):
        directory = root / campaign
        spec = _base_spec(campaign)
        spec["budget"]["max_trials"] = budget
        if campaign == "tpe-demo":
            spec["strategy"]["name"] = "tpe"
        split = {"val_hash": "fixture-val", "train_count": 80, "val_count": 20}
        state = {"provenance": {"split": split}}
        if campaign == "formal-full-002":
            state["findings"] = {"gpu_idle:t001": {"kind": "gpu_idle", "trial_id": "t001",
                                                   "retracted": "按当前在线规则重放该 trial 记录的 step 与 GPU 采样后不再出现"}}
        write_json(directory / "campaign.json", {"spec": spec, "state": state})
        for number in range(1, count + 1):
            tid = f"t{number:03d}"
            trial_dir = directory / "trials" / tid
            params = {"lr": .001, "batch": 2, "seed": 1}
            attempts = []
            trial = {"trial_id": tid, "campaign_id": campaign, "phase": "baseline", "params": params,
                     "status": "done", "attempts": attempts}
            cause, overrides, score = "first", {}, .05
            if campaign == "e3-rollback-demo" and tid == "t003":
                first = trial_dir / "attempt-1"
                _write_jsonl(first / "metrics.jsonl", [
                    {"kind": "step", "step": step, "unix_s": float(step), "loss": loss}
                    for step, loss in enumerate(losses, 1)
                ])
                write_json(first / "result.json", {"status": "stopped", "exit_code": 0})
                stop = {"kind": "diverged", "step": 30, "since_step": 1, "message": "loss explosion"}
                attempts.append({"attempt": 1, "cause": "first", "status": "failed", "returncode": 0,
                                 "online_stop": stop, "failure": {**stop, "source": "online"}})
                _write_jsonl(directory / "events.jsonl", [{"kind": "online_stop", "seq": 16, "trial_id": tid,
                              "attempt": 1, "step": 30, "since_step": 1, "online_stop_kind": "diverged"}])
                params["lr"] = 5.
                trial["phase"] = "explore"
                overrides = {"lr": .5, "resume_state": "trials/t003/attempt-1/states/step-000000000"}
                trial["rollbacks"] = [{"failed_attempt": 1, "from_attempt": 1, "from_step": 0,
                                       "lr_before": 5., "lr": .5, "kind": "diverged"}]
                cause, score = "rollback", 0.5236128831282258
            elif campaign == "formal-full-002" and tid == "t001":
                # A platform crash leaves an attempt directory without a result.
                (trial_dir / "attempt-1").mkdir(parents=True)
                attempts.append({"attempt": 1, "cause": "first", "status": "failed",
                                 "failure": {"kind": "crash", "message": "训练进程异常结束且没有 result.json：控制台重启时进程已不存在"}})
                cause = "retry"
            no = len(attempts) + 1
            attempts.append({"attempt": no, "status": "succeeded", "returncode": 0, "cause": cause,
                             "overrides": overrides})
            write_json(trial_dir / "trial.json", trial)
            run_dir = trial_dir / f"attempt-{no}"
            _write_jsonl(run_dir / "metrics.jsonl", [{"kind": "step", "step": 1, "unix_s": 1., "loss": .5}])
            (run_dir / "train.log").write_text("completed\n", encoding="utf8")
            write_json(run_dir / "result.json", {"status": "succeeded", "exit_code": 0,
                       "metrics": {"val_angle_mae": score, "val_loss": .004}, "data": {"val_hash": split["val_hash"]},
                       "samples": {"train": 80, "val": 20, "trained": 80, "expected_trained": 80}})


class LegacyArchiveReplayTest(unittest.TestCase):
    """Check the same replay contract on tracked fixture inputs and optional local GPU archives."""

    def test_portable_legacy_archive_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_legacy_replay_fixture(root)
            self._assert_replay_readonly_and_exact_t003_story(root)

    def test_real_archives_replay_readonly_and_exact_t003_story(self):
        missing = [name for name in ("e3-rollback-demo", "formal-full-002", "tpe-demo")
                   if not (RUNS_ROOT / name).is_dir()]
        if missing:
            self.skipTest(f"optional local GPU archives unavailable: {', '.join(missing)}")
        self._assert_replay_readonly_and_exact_t003_story(RUNS_ROOT)

    def _assert_replay_readonly_and_exact_t003_story(self, root):
        e3_dir = root / "e3-rollback-demo"
        formal_dir = root / "formal-full-002"
        tpe_dir = root / "tpe-demo"

        before_e3 = _snapshot_tree_hashes(e3_dir)
        before_formal = _snapshot_tree_hashes(formal_dir)
        before_tpe = _snapshot_tree_hashes(tpe_dir)

        # 1. Replay e3-rollback-demo completely and verify t003 attempts 1 & 2 in detail
        e3_view = replay_campaign(e3_dir)
        self.assertEqual(e3_view["campaign_id"], "e3-rollback-demo")
        self.assertEqual(len(e3_view["trials"]), 3)
        t003 = next(t for t in e3_view["trials"] if t["trial_id"] == "t003")
        self.assertEqual(len(t003["attempts"]), 2)

        a1, a2 = t003["attempts"]
        self.assertEqual(validate_attempt_verdict(a1), [])
        self.assertEqual(validate_attempt_verdict(a2), [])

        # Attempt 1: detected at step 30, anomaly started at step 1, exit_code 0, rollback to step 0, LR 5.0 -> 0.5
        self.assertEqual(a1["run_id"], "autopilot/e3-rollback-demo/t003/attempt-1")
        self.assertEqual(a1["provenance"], "replayed_by_current_rules")
        self.assertEqual(a1["field_provenance"]["observation"], "historical_record")
        self.assertEqual(a1["field_provenance"]["inference"], "replayed_by_current_rules")
        self.assertEqual(a1["config"]["requested_params"]["lr"], 5.0)
        self.assertEqual(a1["config"]["effective_params"]["lr"], 5.0)
        self.assertEqual(a1["config"]["train_seed"], 1)
        self.assertIsNone(a1["metrics"]["val_angle_mae"]["value"])
        self.assertEqual(a1["observation"]["facts"]["exit_code"], 0)
        self.assertEqual(a1["observation"]["facts"]["first_step"], 1)
        self.assertAlmostEqual(a1["observation"]["facts"]["first_loss"], 0.6013217568397522, places=6)
        self.assertEqual(a1["stop"]["source"], "online_monitor")
        self.assertEqual(a1["stop"]["kind"], "diverged")
        self.assertEqual(a1["stop"]["step"], 30)
        self.assertEqual(a1["stop"]["since_step"], 1)
        self.assertEqual(a1["stop"]["exit_code"], 0)
        self.assertEqual(a1["inference"]["detection_step"], 30)
        self.assertEqual(a1["inference"]["anomaly_start_step"], 1)
        self.assertTrue(a1["historical_vs_replayed"]["online_stop_consistent"])
        self.assertEqual(a1["decision"]["verdict"], "fail")
        self.assertEqual(a1["decision"]["scheduler_status"], "rollback_scheduled")
        self.assertEqual(a1["decision"]["action"], "rollback")
        self.assertEqual(a1["verification"]["status"], "failed")
        self.assertFalse(a1["verification"]["ranking_eligible"])
        self.assertEqual(a1["verification"]["failure_kind"], "diverged")
        self.assertEqual(a1["verification"]["failure_category"], "training")

        rb = a1["rollback_target"]
        self.assertIsNotNone(rb)
        self.assertEqual(rb["mode"], "training_state")
        self.assertEqual(rb["target_trial_id"], "t003")
        self.assertEqual(rb["target_attempt"], 1)
        self.assertEqual(rb["target_step"], 0)
        self.assertEqual(rb["param_changes"]["lr"], {"before": 5.0, "after": 0.5})
        self.assertTrue(rb["verification_summary"]["cleaned"])
        self.assertTrue(rb["verification_summary"]["verified"])
        self.assertEqual(rb["resulting_attempt"], 2)

        unknown_fields_a1 = {u["field"] for u in a1["unknowns"]}
        self.assertIn("metrics.val_angle_mae", unknown_fields_a1)
        self.assertIn("rollback_target.verification_summary.manifest_sha256", unknown_fields_a1)

        # Raw evidence tracing for attempt 1 stop -> metrics.jsonl line 30 step 30
        stop_ref = a1["stop"]["evidence_ref"]
        self.assertIsNotNone(stop_ref)
        self.assertEqual(stop_ref["step"], 30)
        self.assertEqual(stop_ref["line"], 30)
        sliced = read_evidence_slice(e3_dir, stop_ref, context_lines=1)
        self.assertTrue(sliced["exists"])
        step30 = next(row for row in sliced["lines"] if row["highlighted"])
        self.assertEqual(step30["parsed"]["step"], 30)

        # Legacy event #16 (online_stop) traces directly to metrics.jsonl step 30 line 30
        ev16 = next(e for e in t003["events"] if e["seq"] == 16)
        self.assertEqual(ev16["run_id"], "autopilot/e3-rollback-demo/t003/attempt-1")
        self.assertEqual(ev16["source"], "monitor")
        self.assertEqual(ev16["evidence_ref"]["step"], 30)
        self.assertEqual(ev16["evidence_ref"]["line"], 30)

        # Attempt 2: resumed from step 0 with effective LR 0.5 and passed verification
        self.assertEqual(a2["run_id"], "autopilot/e3-rollback-demo/t003/attempt-2")
        self.assertEqual(a2["config"]["requested_params"]["lr"], 5.0)
        self.assertEqual(a2["config"]["effective_params"]["lr"], 0.5)
        self.assertEqual(a2["config"]["overrides"]["lr"], 0.5)
        self.assertIn("step-000000000", a2["config"]["overrides"]["resume_state"])
        self.assertAlmostEqual(a2["metrics"]["val_angle_mae"]["value"], 0.5236128831282258, places=6)
        self.assertEqual(a2["metrics"]["val_angle_mae"]["unit"], "rad")
        self.assertEqual(a2["decision"]["verdict"], "pass")
        self.assertEqual(a2["decision"]["scheduler_status"], "done")
        self.assertEqual(a2["verification"]["status"], "valid")
        self.assertTrue(a2["verification"]["ranking_eligible"])
        self.assertIsNone(a2["rollback_target"])

        # Direct replay_trial / replay_attempt parity
        direct_a1 = replay_attempt(e3_dir, "t003", 1)
        self.assertEqual(direct_a1["stop"]["step"], 30)
        direct_t3 = replay_trial(e3_dir, "t003")
        self.assertEqual(len(direct_t3["attempts"]), 2)

        # 2. Replay formal-full-002 (includes reboot crash attempt without result.json + retracted gpu_idle)
        formal_view = replay_campaign(formal_dir)
        self.assertEqual(formal_view["campaign_id"], "formal-full-002")
        self.assertEqual(len(formal_view["trials"]), 13)
        for tv in formal_view["trials"]:
            for att in tv["attempts"]:
                self.assertEqual(validate_attempt_verdict(att), [], f"invalid {att['run_id']}")
        f_t001 = next(t for t in formal_view["trials"] if t["trial_id"] == "t001")
        self.assertEqual(len(f_t001["attempts"]), 2)
        fa1, fa2 = f_t001["attempts"]
        self.assertEqual(fa1["decision"]["verdict"], "fail")
        self.assertEqual(fa1["decision"]["scheduler_status"], "retry_scheduled")
        self.assertEqual(fa1["verification"]["failure_category"], "platform")
        self.assertIn("result.json", fa1["verification"]["missing_evidence"])
        self.assertIn("result.json", {u["field"] for u in fa1["unknowns"]})
        self.assertEqual(fa2["decision"]["verdict"], "pass")
        self.assertTrue(fa2["verification"]["ranking_eligible"])
        self.assertTrue(any(f.get("kind") == "gpu_idle" and f.get("retracted")
                            for f in fa2["historical_vs_replayed"]["historical_findings"]))

        # 3. Replay tpe-demo
        tpe_view = replay_campaign(tpe_dir)
        self.assertEqual(tpe_view["campaign_id"], "tpe-demo")
        self.assertEqual(len(tpe_view["trials"]), 9)
        for tv in tpe_view["trials"]:
            for att in tv["attempts"]:
                self.assertEqual(validate_attempt_verdict(att), [], f"invalid {att['run_id']}")

        # 4. Prove ZERO mutation of any file across all 3 real archives!
        self.assertEqual(_snapshot_tree_hashes(e3_dir), before_e3)
        self.assertEqual(_snapshot_tree_hashes(formal_dir), before_formal)
        self.assertEqual(_snapshot_tree_hashes(tpe_dir), before_tpe)


class ProvenanceAndKnowledgeSnapshotTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_image_content_digest_detects_pixel_change_when_data_hash_does_not(self):
        tub = self.root / "tub"
        (tub / "images").mkdir(parents=True)
        img0 = tub / "images" / "0_0.0000.jpg"
        img1 = tub / "images" / "1_0.1000.jpg"
        img0.write_bytes(b"\xff\xd8\xff\xe0IMAGE_ZERO_BYTES\xff\xd9")
        img1.write_bytes(b"\xff\xd8\xff\xe0IMAGE_ONE_BYTES\xff\xd9")
        (tub / "manifest.json").write_text('["cam/image_array"]\n', encoding="utf-8")
        (tub / "catalog_generated.catalog").write_text(
            json.dumps({"cam/image_array": "0_0.0000.jpg", "user/angle": 0.0, "user/throttle": 0.5}) + "\n"
            + json.dumps({"cam/image_array": "1_0.1000.jpg", "user/angle": 0.1, "user/throttle": 0.5}) + "\n",
            encoding="utf-8",
        )
        (tub / "catalog_generated.catalog_manifest").write_text("{}\n", encoding="utf-8")

        dh_before = data_hash(tub)
        ic_before = image_content_digest(tub)
        self.assertEqual(ic_before["algorithm"], "sha256")
        self.assertEqual(ic_before["image_count"], 2)
        self.assertEqual(ic_before["missing_images"], [])
        self.assertEqual(ic_before["scope"], "catalog")
        self.assertIsNotNone(ic_before["digest"])

        # Prefix subset with max_samples=1 differs from full 2-image batch
        ic_one = image_content_digest(tub, max_samples=1)
        self.assertEqual(ic_one["image_count"], 1)
        self.assertNotEqual(ic_one["digest"], ic_before["digest"])

        # Explicit relative_paths matches max_samples=1
        ic_explicit = image_content_digest(tub, relative_paths=["images/0_0.0000.jpg"])
        self.assertEqual(ic_explicit["digest"], ic_one["digest"])

        # Mutate 1 byte of an image file: data_hash stays identical, image_content_digest changes!
        img1.write_bytes(b"\xff\xd8\xff\xe0IMAGE_ONE_MUTAT\xff\xd9")
        self.assertEqual(data_hash(tub), dh_before)
        ic_after = image_content_digest(tub)
        self.assertNotEqual(ic_after["digest"], ic_before["digest"])

        # Missing image is recorded explicitly and changes digest
        img1.unlink()
        ic_missing = image_content_digest(tub)
        self.assertEqual(ic_missing["image_count"], 1)
        self.assertEqual(ic_missing["missing_images"], ["images/1_0.1000.jpg"])
        self.assertNotEqual(ic_missing["digest"], ic_after["digest"])

    def test_isolated_knowledge_base_snapshots_do_not_leak_across_arms(self):
        shared = KnowledgeBase(self.root / "shared_knowledge.jsonl")
        shared.ensure_seeded()
        snap_path = self.root / "exp_snapshot.jsonl"
        snap_meta = shared.create_snapshot(snap_path)
        self.assertGreater(snap_meta["fact_count"], 0)

        arm_a, meta_a = KnowledgeBase.from_snapshot(snap_path, self.root / "arm_a" / "knowledge.jsonl")
        arm_b, meta_b = snapshot_knowledge_base(snap_path, self.root / "arm_b" / "knowledge.jsonl")
        self.assertEqual(meta_a["initial_sha256"], meta_b["initial_sha256"])
        self.assertEqual(meta_a["fact_count"], meta_b["fact_count"])

        # Treatment arm records a new OOM fact
        arm_a.record_oom("donkey_resnet18_single", {"batch": 8, "base_width": 64, "stem": "cifar"},
                         evidence="runs/arm_a/t001", code_hash="abc")
        self.assertIsNotNone(arm_a.predicted_failure("donkey_resnet18_single", {"batch": 8, "base_width": 64, "stem": "cifar"}))
        # Neither Control arm nor shared KB sees arm_a's new fact!
        self.assertIsNone(arm_b.predicted_failure("donkey_resnet18_single", {"batch": 8, "base_width": 64, "stem": "cifar"}))
        self.assertIsNone(shared.predicted_failure("donkey_resnet18_single", {"batch": 8, "base_width": 64, "stem": "cifar"}))

        # Direct snapshot from KnowledgeBase instance works identically
        arm_c, meta_c = snapshot_knowledge_base(shared, self.root / "arm_c" / "knowledge.jsonl")
        self.assertEqual(meta_c["initial_sha256"], snap_meta["sha256"])
        self.assertEqual(len(arm_c.facts()), len(shared.facts()))


if __name__ == "__main__":
    unittest.main()
