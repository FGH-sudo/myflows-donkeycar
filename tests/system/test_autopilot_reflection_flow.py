"""Comprehensive system & unit tests for P0·3 Monitor/Critic/Rollback/Verifier, service.py wiring,
and PocketFlow classroom demo parity.

Covers:
1. All 4 reflection branches:
   - Normal completion + 5-dimension Verifier (completeness, consistency, anomaly, reproduction, archiving)
   - Policy early stop (``early_stop``) with trained != planned samples, strict distinction from
     ``user_cancelled`` and abnormal ``fail``, and frozen-protocol ``allow_early_stop_ranking``
   - NaN / divergence exact TrainingState rollback (pre-anomaly verified state, reduced LR), unrecoverable
     cases (distributed, corrupted checkpoint, missing snapshot, no healthy pre-anomaly snapshot) with
     exact ``inference`` / ``unknowns``, verified-config fallback (same split & code, optional new-seed trial),
     and controlled-ablation disabling of param-change rollback & OOM derivation
   - OOM half-batch derivation, bounded infra retries, budget exhaustion archiving
2. Separate counters (``judgment_rounds``, ``infra_retries``, ``recovery_attempts``) and max-3-round cap
3. Same-config same-seed reproduction checks (``source_trial_id`` + ``repeat_index``) & restart idempotency
4. Minimal PocketFlow demo: transition completeness validation, stateless node rebuild between rounds from
   persisted shared JSON, and EXACT parity with ``AutoPilotService`` across normal, policy early_stop,
   NaN/divergence (including ``e3-rollback-demo/t003``), and missing-evidence / corrupted-checkpoint inputs
5. ``AutoPilotService`` wiring: 4 bounded actions, ``attempt_verdict.json`` written BEFORE state cleanup,
   retention scope pending confirmations, linked campaign creation on confirmed irreversible changes, and
   isolated experience store in controlled ablation mode.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from MyFlows.utils.checkpoint import save_training_state

from apps.autopilot import actions, pocketflow_demo, rollback, verifier
from apps.autopilot.evidence import Evidence, load_attempt_verdict, validate_attempt_verdict
from apps.autopilot.memory import KnowledgeBase
from apps.autopilot.spec import default_spec, validate_spec
from tests.system.harness import Harness, make_tub

ROOT = Path(__file__).resolve().parents[2]
E3_T003_DIR = ROOT / "runs" / "autopilot" / "e3-rollback-demo"
ROLLBACK_ON = {"enabled": True, "state_every": 1, "max_rollbacks": 2, "lr_factor": 0.5}


def _sha256_tree(directory: Path) -> dict[str, str]:
    hashes = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            hashes[p.relative_to(directory).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_attempt_files(
    run_dir: Path,
    *,
    result: dict | None,
    steps: list[dict] | None = None,
    include_log: bool = True,
    include_metrics: bool = True,
    include_model: bool = False,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    if result is not None:
        (run_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if include_metrics:
        rows = steps if steps is not None else [
            {"kind": "step", "step": 1, "epoch": 1, "loss": 0.5, "unix_s": 100.0,
             "data_load_ms": 2.0, "step_time_ms": 20.0, "batch_size": 2},
            {"kind": "epoch", "epoch": 1, "loss": 0.5, "val_loss": 0.2, "val_angle_mae": 0.1, "unix_s": 101.0},
        ]
        _write_jsonl(run_dir / "metrics.jsonl", rows)
    if include_log:
        (run_dir / "train.log").write_text("epoch 1 step 1/1 loss=0.500000\n", encoding="utf-8")
    if include_model:
        ckpt = run_dir / "checkpoints"
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / "best.json").write_text(json.dumps({"epoch": 1}), encoding="utf-8")
        (ckpt / "best.npz").write_bytes(b"fake-weights")


def _make_state(run_dir: Path, step: int, *, loss: float = 0.5, running_loss: float | None = None,
                first_loss: float = 0.6, lr: float = 0.004, corrupt: bool = False) -> Path:
    path = save_training_state(
        run_dir / "states", [], None, step,
        {"epoch": 0, "epoch_complete": False, "next_step": step, "global_step": step,
         "loss": loss, "running_loss": running_loss if running_loss is not None else (loss if step else None),
         "last_mean_loss": None, "first_loss": first_loss, "lr": lr, "end_epoch": 2},
        keep=10,
    )
    if corrupt:
        # Tamper checkpoint payload after manifest was written so checksum verification fails.
        for candidate in (path / "checkpoint.npz", path / "checkpoint.json"):
            if candidate.is_file():
                candidate.write_bytes(candidate.read_bytes() + b"\x00CORRUPTED")
                break
    return path


class Verifier5DimensionsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.spec = default_spec("dev")
        self.split = {"val_hash": "val-h1", "split_hash": "split-h1", "train_count": 20, "val_count": 10}
        self.trial = {
            "trial_id": "t001", "campaign_id": "c1", "phase": "explore",
            "params": {"lr": 0.001, "batch": 2, "num_workers": 0, "seed": 1},
            "resolved_args": {"lr": 0.001, "batch": 2, "epochs": 2, "conv_backend": "cuda_native_register", "seed": 1},
            "fingerprint": "fp-1", "origin": {"strategy": "candidate_list"}, "code_hash": "code-1",
        }
        self.good_result = {
            "status": "succeeded", "exit_code": 0, "failure": None,
            "stopped_early": False, "stopped_by_file": False, "epochs_completed": 2,
            "metrics": {"val_angle_mae": 0.12, "val_loss": 0.24, "best_epoch": 2},
            "data": {"val_hash": "val-h1"},
            "samples": {"train": 20, "val": 10, "trained": 40, "expected_trained": 40},
            "backend": {"requested": "cuda_native_register", "actual": "cuda_native_register"},
            "memory": {"peak_pool_mb": 200.0},
        }

    def tearDown(self):
        self._tmp.cleanup()

    def test_normal_completion_passes_all_five_dimensions(self):
        run_dir = self.tmp / "attempt-1"
        _write_attempt_files(run_dir, result=self.good_result, include_model=True)
        attempt = {"attempt": 1, "status": "succeeded", "failure": None, "run_dir": str(run_dir), "returncode": 0}
        verdict = verifier.postcheck(
            self.trial, attempt, self.good_result,
            spec=self.spec, split=self.split, require_artifacts=True,
        )
        self.assertEqual(verdict["status"], "valid")
        self.assertEqual(verdict["decision"], "pass")
        self.assertTrue(verdict["ranking_eligible"])
        self.assertEqual(set(verdict["checks"].keys()),
                         {"completeness", "consistency", "anomaly", "reproduction", "archiving"})
        self.assertTrue(all(dim["passed"] for dim in verdict["checks"].values()))
        self.assertEqual(verdict["checks"]["reproduction"]["status"], "not_applicable")

    def test_missing_required_evidence_marks_invalid_and_unrankable(self):
        # Missing metrics.jsonl
        run_dir = self.tmp / "missing-metrics"
        _write_attempt_files(run_dir, result=self.good_result, include_metrics=False)
        v1 = verifier.postcheck(
            self.trial, {"attempt": 1, "status": "succeeded", "run_dir": str(run_dir)},
            self.good_result, spec=self.spec, split=self.split,
        )
        self.assertEqual(v1["status"], "invalid")
        self.assertFalse(v1["ranking_eligible"])
        self.assertFalse(v1["checks"]["completeness"]["passed"])
        self.assertTrue(any(m["field"] == "metrics.jsonl" for m in v1["missing_evidence"]))

        # Missing train.log
        run_dir2 = self.tmp / "missing-log"
        _write_attempt_files(run_dir2, result=self.good_result, include_log=False)
        v2 = verifier.postcheck(
            self.trial, {"attempt": 1, "status": "succeeded", "run_dir": str(run_dir2)},
            self.good_result, spec=self.spec, split=self.split,
        )
        self.assertEqual(v2["status"], "invalid")
        self.assertTrue(any(m["field"] == "train.log" for m in v2["missing_evidence"]))

        # Missing protocol-required model artifacts
        run_dir3 = self.tmp / "missing-model"
        _write_attempt_files(run_dir3, result=self.good_result, include_model=False)
        proto_spec = {**self.spec, "protocol": {"require_model_artifacts": True}}
        v3 = verifier.postcheck(
            self.trial, {"attempt": 1, "status": "succeeded", "run_dir": str(run_dir3)},
            self.good_result, spec=proto_spec, split=self.split,
        )
        self.assertEqual(v3["status"], "invalid")
        self.assertTrue(any(m["field"] == "model_artifact" for m in v3["missing_evidence"]))

    def test_reproduction_check_and_precheck_dedup_idempotency(self):
        repo = self.tmp / "repo"
        make_tub(repo, count=20)
        spec = validate_spec({"experiment": {"reproduction_tolerance": 1e-4}}, repo)
        spec["fixed"]["split_file"] = "split.json"
        (repo / "split.json").write_text("{}", encoding="utf-8")
        kb = KnowledgeBase(repo / "knowledge.jsonl")
        kb.ensure_seeded()

        src_trial = {
            **self.trial, "status": "done",
            "verdict": {"status": "valid", "ranking_eligible": True},
            "result": {"metrics": {"val_angle_mae": 0.12000, "val_loss": 0.24}},
        }
        # Normal candidate with same fingerprint is rejected by precheck.
        dup_normal = verifier.precheck(
            src_trial["params"], spec=spec, repo_root=repo, knowledge=kb,
            trials=[src_trial], fingerprint=src_trial["fingerprint"],
        )
        self.assertFalse(dup_normal["passed"])
        self.assertIn("重复的指纹", dup_normal["reasons"][0])

        # Same-config same-seed reproduction with (source_trial_id, repeat_index=1) passes precheck!
        repro_origin = {"strategy": "reproduction", "source_trial_id": "t001", "repeat_index": 1}
        allowed = verifier.precheck(
            src_trial["params"], spec=spec, repo_root=repo, knowledge=kb,
            trials=[src_trial], fingerprint=src_trial["fingerprint"], origin=repro_origin,
        )
        self.assertTrue(allowed["passed"], allowed["reasons"])

        # Re-queuing the exact same (source_trial_id, repeat_index=1) after restart is deduplicated!
        existing_repro = {
            "trial_id": "t002", "status": "queued", "fingerprint": "repro-fp-1",
            "params": src_trial["params"], "origin": repro_origin,
            "reproduction": {"source_trial_id": "t001", "repeat_index": 1},
        }
        dup_repro = verifier.precheck(
            src_trial["params"], spec=spec, repo_root=repo, knowledge=kb,
            trials=[src_trial, existing_repro], fingerprint=src_trial["fingerprint"], origin=repro_origin,
        )
        self.assertFalse(dup_repro["passed"])
        self.assertIn("重复的复测", dup_repro["reasons"][0])

        # Verifier reproduction dimension: within tolerance -> valid; outside tolerance -> invalid.
        repro_trial = {**self.trial, "trial_id": "t002", "phase": "reproduction", "origin": repro_origin}
        within_res = {**self.good_result, "metrics": {"val_angle_mae": 0.12005, "val_loss": 0.24}}
        v_ok = verifier.postcheck(
            repro_trial, {"attempt": 1, "status": "succeeded"}, within_res,
            spec=spec, split=self.split, trials=[src_trial], check_files=False,
        )
        self.assertEqual(v_ok["status"], "valid")
        self.assertEqual(v_ok["checks"]["reproduction"]["status"], "pass")
        self.assertTrue(v_ok["checks"]["reproduction"]["details"]["within_tolerance"])

        outside_res = {**self.good_result, "metrics": {"val_angle_mae": 0.15000, "val_loss": 0.24}}
        v_bad = verifier.postcheck(
            repro_trial, {"attempt": 1, "status": "succeeded"}, outside_res,
            spec=spec, split=self.split, trials=[src_trial], check_files=False,
        )
        self.assertEqual(v_bad["status"], "invalid")
        self.assertEqual(v_bad["checks"]["reproduction"]["status"], "fail")
        self.assertFalse(v_bad["ranking_eligible"])


class PolicyEarlyStopTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.spec = default_spec("dev")
        self.split = {"val_hash": "val-h1", "split_hash": "split-h1", "train_count": 20, "val_count": 10}
        self.trial = {
            "trial_id": "t001", "campaign_id": "c-es", "phase": "explore",
            "params": {"lr": 0.001, "batch": 2, "num_workers": 0, "seed": 1},
            "resolved_args": {"lr": 0.001, "batch": 2, "epochs": 5, "conv_backend": "cuda_native_register", "seed": 1},
            "fingerprint": "fp-es", "origin": {"strategy": "candidate_list"},
        }
        # Planned: 5 epochs * 20 samples = 100 samples; policy early stop triggered after epoch 2 (40 samples).
        self.es_result = {
            "status": "succeeded", "exit_code": 0, "failure": None,
            "stopped_early": True, "stopped_by_file": False, "epochs_completed": 2,
            "metrics": {"val_angle_mae": 0.095, "best_val_angle_mae": 0.095, "val_loss": 0.19, "best_epoch": 1},
            "data": {"val_hash": "val-h1"},
            "samples": {"train": 20, "val": 10, "trained": 40, "expected_trained": 100},
            "backend": {"requested": "cuda_native_register", "actual": "cuda_native_register"},
            "memory": {"peak_pool_mb": 150.0},
        }

    def tearDown(self):
        self._tmp.cleanup()

    def test_early_stop_with_fewer_trained_samples_respects_frozen_protocol(self):
        run_dir = self.tmp / "es-ok"
        _write_attempt_files(run_dir, result=self.es_result)
        attempt = {"attempt": 1, "status": "succeeded", "failure": None, "run_dir": str(run_dir), "returncode": 0}

        # Default protocol: allow_early_stop_ranking=False -> recorded as early_stop, NOT rankable.
        v_no_rank = verifier.postcheck(self.trial, attempt, self.es_result, spec=self.spec, split=self.split)
        self.assertEqual(v_no_rank["status"], "early_stop")
        self.assertEqual(v_no_rank["decision"], "early_stop")
        self.assertFalse(v_no_rank["ranking_eligible"])
        self.assertTrue(v_no_rank["early_stop"]["samples_differ_from_plan"])
        self.assertEqual(v_no_rank["early_stop"]["trigger_epoch"], 2)
        self.assertEqual(v_no_rank["early_stop"]["best_epoch"], 1)
        self.assertEqual(v_no_rank["early_stop"]["trained_samples"], 40)
        self.assertEqual(v_no_rank["early_stop"]["planned_samples"], 100)

        ev_no = Evidence(spec=self.spec, state={}, trials=[{
            **self.trial, "status": "done", "verdict": v_no_rank,
            "result": {"metrics": self.es_result["metrics"]},
        }])
        self.assertEqual(ev_no.valid(), [])

        # Protocol allows early_stop ranking -> recorded as early_stop AND enters ranking!
        spec_rank = {**self.spec, "experiment": {**self.spec.get("experiment", {}), "allow_early_stop_ranking": True}}
        v_rank = verifier.postcheck(self.trial, attempt, self.es_result, spec=spec_rank, split=self.split)
        self.assertEqual(v_rank["status"], "early_stop")
        self.assertEqual(v_rank["decision"], "early_stop")
        self.assertTrue(v_rank["ranking_eligible"])
        ev_yes = Evidence(spec=spec_rank, state={}, trials=[{
            **self.trial, "status": "done", "verdict": v_rank,
            "result": {"metrics": self.es_result["metrics"]},
        }])
        self.assertEqual([t["trial_id"] for t in ev_yes.ranked()], ["t001"])

    def test_early_stop_strictly_distinguished_from_cancel_fail_and_inconsistent_samples(self):
        # 1. User cancellation via stop file (stopped_by_file=True) -> user_cancelled, NOT early_stop.
        cancelled_res = {**self.es_result, "status": "stopped", "stopped_early": False, "stopped_by_file": True}
        v_cancel = verifier.postcheck(
            self.trial, {"attempt": 1, "status": "cancelled", "note": "用户停止"}, cancelled_res,
            spec=self.spec, split=self.split, check_files=False,
        )
        self.assertEqual((v_cancel["status"], v_cancel["decision"]), ("cancelled", "user_cancelled"))
        self.assertIsNone(v_cancel["early_stop"])

        # 2. Abnormal stop (stopped without stopped_early or stopped_by_file) -> fail / invalid.
        abnormal_res = {**self.es_result, "status": "stopped", "stopped_early": False, "stopped_by_file": False}
        v_abn = verifier.postcheck(
            self.trial, {"attempt": 1, "status": "stopped"}, abnormal_res,
            spec=self.spec, split=self.split, check_files=False,
        )
        self.assertEqual((v_abn["status"], v_abn["decision"]), ("invalid", "fail"))
        self.assertIsNone(v_abn["early_stop"])

        # 3. Inconsistent sample count on early stop (epoch=2 should have 40 samples, got 55) -> invalid!
        bad_samples = {**self.es_result, "samples": {"train": 20, "val": 10, "trained": 55, "expected_trained": 100}}
        v_bad = verifier.postcheck(
            self.trial, {"attempt": 1, "status": "succeeded"}, bad_samples,
            spec=self.spec, split=self.split, check_files=False,
        )
        self.assertEqual((v_bad["status"], v_bad["decision"]), ("invalid", "fail"))
        self.assertFalse(v_bad["ranking_eligible"])


class NaNDivergenceRollbackAndFallbackTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.spec = {**default_spec("dev"), "rollback": dict(ROLLBACK_ON)}
        self.split = {"val_hash": "val-h1", "split_hash": "split-h1", "train_count": 20, "val_count": 10}
        self.verified_baseline = {
            "trial_id": "t001", "campaign_id": "c-rb", "phase": "baseline", "status": "done",
            "params": {"lr": 0.001, "batch": 2, "num_workers": 0, "seed": 1},
            "attempts": [{"attempt": 1, "run_dir": str(self.tmp / "t001-a1")}],
            "verdict": {"status": "valid", "ranking_eligible": True},
            "result": {"metrics": {"val_angle_mae": 0.08}, "data": {"val_hash": "val-h1"}},
            "code_hash": "code-same",
        }

    def tearDown(self):
        self._tmp.cleanup()

    def _failed_trial(self, run_dir: Path, *, distributed: str = "none", since_step: int = 5, step: int = 10):
        attempt = {
            "attempt": 1, "status": "failed", "run_dir": str(run_dir), "cause": "first", "overrides": {},
            "failure": {"kind": "diverged", "message": "loss exploded", "source": "online",
                        "step": step, "since_step": since_step},
            "online_stop": {"kind": "diverged", "message": "loss exploded", "step": step, "since_step": since_step},
            "returncode": 0,
        }
        trial = {
            "trial_id": "t003", "campaign_id": "c-rb", "phase": "explore", "status": "running",
            "params": {"lr": 5.0, "batch": 8, "num_workers": 0, "seed": 1, "distributed": distributed},
            "resolved_args": {"lr": 5.0, "batch": 8, "epochs": 2, "distributed": distributed},
            "attempts": [attempt], "code_hash": "code-same",
        }
        return trial, attempt

    def test_unrecoverable_distributed_corrupted_and_missing_states_record_exact_reasons_and_fallback(self):
        # (a) Distributed trial -> cannot roll back, falls back to verified baseline with same split & code.
        d_dir = self.tmp / "dist-a1"
        d_dir.mkdir(parents=True)
        trial_d, att_d = self._failed_trial(d_dir, distributed="ps")
        ref_d = verifier.evaluate_reflection_step(
            trial_d, att_d, None, spec=self.spec, split=self.split,
            trials=[self.verified_baseline, trial_d], code_hash="code-same", check_files=False,
        )
        self.assertEqual(ref_d["action"], "fallback_verified_config")
        self.assertIn("rollback_unavailable:distributed_no_training_state", ref_d["inference"]["triggered_rules"])
        self.assertTrue(any(u["field"] == "training_state" for u in ref_d["unknowns"]))
        fb = ref_d["rollback_target"]
        self.assertEqual(fb["mode"], "verified_config_fallback")
        self.assertEqual(fb["target_trial_id"], "t001")
        self.assertEqual(fb["verified_config_ref"]["objective_value"], 0.08)

        # (b) Corrupted checkpoint on disk -> exact reason_code & unknown, plus optional new-seed proposal.
        c_dir = self.tmp / "corrupt-a1"
        _make_state(c_dir, 0, loss=0.6, lr=5.0, corrupt=True)
        trial_c, att_c = self._failed_trial(c_dir, since_step=1, step=30)
        ref_c = verifier.evaluate_reflection_step(
            trial_c, att_c, None, spec=self.spec, split=self.split,
            trials=[self.verified_baseline, trial_c], code_hash="code-same",
            check_files=False, require_new_seed_fallback=True,
        )
        self.assertEqual(ref_c["action"], "fallback_verified_config")
        self.assertIn("rollback_unavailable:corrupted_checkpoint", ref_c["inference"]["triggered_rules"])
        self.assertTrue(any("损坏" in u["reason"] or "校验失败" in u["reason"] for u in ref_c["unknowns"]))
        self.assertTrue(ref_c["rollback_target"]["new_seed_proposal"]["counts_in_budget"])
        self.assertNotEqual(ref_c["rollback_target"]["new_seed_proposal"]["params"]["seed"], 1)

        # (c) Mismatched split or code_hash prevents invalid verified-config fallback!
        other_code_baseline = {**self.verified_baseline, "code_hash": "code-different"}
        ref_no_fb = verifier.evaluate_reflection_step(
            trial_c, att_c, None, spec=self.spec, split=self.split,
            trials=[other_code_baseline, trial_c], code_hash="code-same", check_files=False,
        )
        self.assertEqual(ref_no_fb["action"], "fail_terminal")
        self.assertIsNone(ref_no_fb["rollback_target"])

        # (d) Missing snapshot entirely -> no_training_state recorded in inference & unknowns.
        m_dir = self.tmp / "missing-states"
        m_dir.mkdir(parents=True)
        trial_m, att_m = self._failed_trial(m_dir)
        ref_m = verifier.evaluate_reflection_step(
            trial_m, att_m, None, spec=self.spec, split=self.split, trials=[trial_m], check_files=False,
        )
        self.assertEqual(ref_m["action"], "fail_terminal")
        self.assertIn("rollback_unavailable:no_training_state", ref_m["inference"]["triggered_rules"])
        self.assertTrue(any(u["field"] == "training_state" for u in ref_m["unknowns"]))

    def test_controlled_ablation_disables_param_rollback_and_oom_derivation(self):
        ctrl_spec = {
            **self.spec,
            "experiment": {**self.spec.get("experiment", {}), "controlled": True},
            "rollback": dict(ROLLBACK_ON),
        }
        run_dir = self.tmp / "ctrl-a1"
        _make_state(run_dir, 0, loss=0.6, lr=5.0, corrupt=False)
        trial, att = self._failed_trial(run_dir, since_step=1, step=30)
        ref = verifier.evaluate_reflection_step(
            trial, att, None, spec=ctrl_spec, split=self.split, trials=[trial], check_files=False,
        )
        self.assertEqual(ref["action"], "fail_terminal")
        self.assertIn("rollback_unavailable:controlled_ablation_disabled", ref["inference"]["triggered_rules"])

        # OOM derivation is also disabled in controlled ablation mode.
        self.assertIsNone(rollback.oom_proposal(trial, ctrl_spec))
        oom_att = {**att, "failure": {"kind": "oom", "message": "OutOfMemoryError"}, "online_stop": None}
        ref_oom = verifier.evaluate_reflection_step(
            trial, oom_att, None, spec=ctrl_spec, split=self.split, trials=[trial], check_files=False,
        )
        self.assertEqual(ref_oom["action"], "fail_terminal")
        self.assertIn("oom_derive_disabled_controlled_ablation", ref_oom["inference"]["triggered_rules"])


class SeparateCountersBudgetAndRoundCapTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.split = {"val_hash": "v", "train_count": 20}

    def tearDown(self):
        self._tmp.cleanup()

    def test_separate_counters_and_max_three_judgment_rounds_cap(self):
        spec = {
            **default_spec("dev"),
            "budget": {"max_trials": 10, "trial_timeout_s": 60, "wall_time_s": 600, "max_retries": 3},
            "rollback": {"enabled": True, "max_rollbacks": 5, "lr_factor": 0.5, "state_every": 1, "oom_half_batch": True},
            "experiment": {"max_judgment_rounds": 3},
        }
        run1 = self.tmp / "a1"
        _make_state(run1, 0, loss=0.6, lr=0.004)
        trial = {
            "trial_id": "t005", "campaign_id": "c-cap", "phase": "explore",
            "params": {"lr": 0.004, "batch": 2, "seed": 1},
            "resolved_args": {"lr": 0.004, "batch": 2, "epochs": 2},
            "attempts": [], "rollbacks": [],
        }
        # Round 1: infra crash -> retry_infra (judgment_rounds=1, infra_retries=1, recovery_attempts=0)
        att1 = {"attempt": 1, "status": "failed", "run_dir": str(run1), "cause": "first",
                "failure": {"kind": "crash", "message": "transient worker crash"}}
        trial["attempts"].append(att1)
        r1 = verifier.evaluate_reflection_step(trial, att1, None, spec=spec, split=self.split, check_files=False)
        self.assertEqual(r1["action"], "retry_infra")
        self.assertEqual((r1["counters"]["judgment_rounds"], r1["counters"]["infra_retries"],
                          r1["counters"]["recovery_attempts"]), (1, 1, 0))

        # Round 2: NaN failure -> rollback_resume (judgment_rounds=2, infra_retries=1, recovery_attempts=1)
        att2 = {"attempt": 2, "status": "failed", "run_dir": str(run1), "cause": "retry",
                "failure": {"kind": "nan", "message": "loss NaN", "step": 5, "since_step": 5}}
        trial["attempts"].append(att2)
        r2 = verifier.evaluate_reflection_step(
            trial, att2, None, spec=spec, split=self.split, counters=r1["counters"], check_files=False,
        )
        self.assertEqual(r2["action"], "rollback_resume")
        self.assertEqual((r2["counters"]["judgment_rounds"], r2["counters"]["infra_retries"],
                          r2["counters"]["recovery_attempts"]), (2, 1, 1))
        trial["rollbacks"].append(r2["rollback_target"]["plan"])

        # Round 3: NaN again -> hits max_judgment_rounds=3 even though max_rollbacks=5!
        att3 = {"attempt": 3, "status": "failed", "run_dir": str(run1), "cause": "rollback",
                "overrides": {"lr": 0.002},
                "failure": {"kind": "nan", "message": "loss NaN again", "step": 5, "since_step": 5}}
        trial["attempts"].append(att3)
        r3 = verifier.evaluate_reflection_step(
            trial, att3, None, spec=spec, split=self.split, counters=r2["counters"], check_files=False,
        )
        self.assertEqual(r3["action"], "stop_max_rounds")
        self.assertEqual((r3["counters"]["judgment_rounds"], r3["counters"]["infra_retries"],
                          r3["counters"]["recovery_attempts"]), (3, 1, 1))
        self.assertIn("3 轮", r3["decision"]["reason"])

    def test_budget_exhaustion_stops_retries_and_oom_derivation(self):
        spec = {
            **default_spec("dev"),
            "budget": {"max_trials": 10, "trial_timeout_s": 60, "wall_time_s": 100.0, "max_retries": 2},
            "rollback": dict(ROLLBACK_ON),
        }
        trial = {"trial_id": "t006", "phase": "explore", "params": {"lr": 0.001, "batch": 4, "seed": 1},
                 "resolved_args": {"lr": 0.001, "batch": 4}, "attempts": []}
        att_infra = {"attempt": 1, "status": "failed", "failure": {"kind": "crash", "message": "boom"}}
        r_infra = verifier.evaluate_reflection_step(
            trial, att_infra, None, spec=spec, split=self.split,
            budget_info={"run_s": 100.0, "trials_started": 2}, check_files=False,
        )
        self.assertEqual(r_infra["action"], "stop_budget_exhausted")

        att_oom = {"attempt": 1, "status": "failed", "failure": {"kind": "oom", "message": "OOM"}}
        r_oom = verifier.evaluate_reflection_step(
            trial, att_oom, None, spec=spec, split=self.split,
            budget_info={"run_s": 120.0, "trials_started": 2}, check_files=False,
        )
        self.assertEqual(r_oom["action"], "stop_budget_exhausted")

        # Trial slot cap (trials_committed >= max_trials) also stops OOM derivation cleanly.
        r_oom_slots = verifier.evaluate_reflection_step(
            trial, att_oom, None, spec=spec, split=self.split,
            budget_info={"run_s": 10.0, "trials_started": 10, "trials_committed": 10}, check_files=False,
        )
        self.assertEqual(r_oom_slots["action"], "stop_budget_exhausted")

        # precheck allows TPE_KEYS (weight_decay/dropout/augment) under random_search just like TPE.
        repo = self.tmp / "repo-rs"
        make_tub(repo, count=20)
        rs_spec = validate_spec({
            "strategy": {"name": "random_search", "max_candidates": 4, "seed": 0},
            "space": {"lr": [1e-4, 1e-3], "batch": [1, 2], "weight_decay": [0.0, 1e-4], "augment": [False, True]},
        }, repo)
        rs_spec["fixed"]["split_file"] = "split.json"
        (repo / "split.json").write_text("{}", encoding="utf-8")
        rs_check = verifier.precheck(
            {"lr": 3e-4, "batch": 2, "num_workers": 0, "seed": 1, "weight_decay": 1e-4, "augment": True},
            spec=rs_spec, repo_root=repo, knowledge=None, trials=[], fingerprint="fp-rs",
            delta={"lr": 3e-4, "batch": 2, "weight_decay": 1e-4, "augment": True},
        )
        self.assertTrue(rs_check["passed"], rs_check["reasons"])


class PocketFlowParityAndServiceIntegrationTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_pocketflow_transition_completeness_validation(self):
        flow = pocketflow_demo.build_reflection_flow()
        self.assertEqual(flow.validate_transitions(), [])
        # Removing one successor must be caught immediately by validate_transitions().
        critic = next(n for n in flow.reachable_nodes() if n.name == "critic")
        critic.successors.pop("stop_max_rounds")
        errors = flow.validate_transitions()
        self.assertTrue(any("stop_max_rounds" in err for err in errors), errors)
        with self.assertRaises(ValueError):
            flow.assert_valid_transitions()

    def test_parity_real_e3_rollback_demo_t003_and_immutable_archive(self):
        """Replay real historical archive e3-rollback-demo/t003 via pocketflow_demo without mutating disk."""
        if not E3_T003_DIR.is_dir():
            self.skipTest("e3-rollback-demo archive not present")
        before_hashes = _sha256_tree(E3_T003_DIR)

        campaign_doc = json.loads((E3_T003_DIR / "campaign.json").read_text(encoding="utf-8"))
        trial_doc = json.loads((E3_T003_DIR / "trials" / "t003" / "trial.json").read_text(encoding="utf-8"))
        spec = campaign_doc["spec"]
        split = campaign_doc["state"]["provenance"]["split"]

        # Historical archive already cleaned states/step-000000000 after trial completion; provide read-only
        # checkpoint stub mirroring the verified step-0 snapshot preserved in trial["rollbacks"][0].
        rb0 = trial_doc["rollbacks"][0]

        def historical_step0_reader(trial=None, path=None, attempt=None):
            return {
                "verified": [{
                    "path": Path(rb0["resume_state"]),
                    "step": 0,
                    "attempt": 1,
                    "state": {"loss": 0.6013, "running_loss": None, "first_loss": 0.6013, "lr": 5.0},
                    "verified": True,
                    "manifest_digest": "historical-step-0-verified",
                }],
                "corrupted": [],
            }

        state_file = self.tmp / "t003_shared_state.json"
        pf = pocketflow_demo.replay_attempts_with_pocketflow(
            trial=trial_doc,
            attempts=trial_doc["attempts"],
            spec=spec,
            split=split,
            checkpoint_reader=historical_step0_reader,
            state_file=state_file,
            rebuild_between_rounds=True,
        )

        # Verify exact historical t003 facts: step 30 detection, anomaly start step 1, exit_code 0,
        # rollback to step 0, LR 5.0 -> 0.5, attempt 2 pass!
        self.assertTrue(pf["rebuilt_between_rounds"])
        self.assertEqual([d["action"] for d in pf["decision_sequence"]], ["rollback_resume", "accept"])
        self.assertEqual([d["verdict_status"] for d in pf["decision_sequence"]], ["failed", "valid"])
        self.assertEqual(pf["anomaly_start_step"], 1)
        self.assertEqual(pf["recovery_step"], 0)
        self.assertEqual(pf["rounds"][0]["inference"]["detection_step"], 30)
        self.assertEqual(pf["rounds"][0]["counters"], {
            "judgment_rounds": 1, "judgment_round": 1, "infra_retries": 0,
            "recovery_attempts": 1, "max_judgment_rounds": 3,
        })
        self.assertAlmostEqual(pf["effective_params"]["lr"], 0.5)
        self.assertAlmostEqual(pf["final_metrics"]["val_angle_mae"], trial_doc["result"]["metrics"]["val_angle_mae"])
        self.assertEqual(pf["counters"]["judgment_rounds"], 2)
        self.assertEqual(pf["counters"]["recovery_attempts"], 1)
        self.assertEqual(pf["counters"]["infra_retries"], 0)
        # Historical archive must be 100% untouched!
        self.assertEqual(_sha256_tree(E3_T003_DIR), before_hashes)

    def test_parity_service_vs_pocketflow_across_normal_and_t003_style_explosion_rollback(self):
        """Run both normal and t003-style explosion rollback through real AutoPilotService AND pocketflow_demo,
        asserting identical decision sequence, recovery step, effective params, metrics, and counters."""
        h = Harness(self.tmp / "h1", {
            "objective": {"lr_opt": -3.0},
            "rules": [{"when": {"lr": 5.0}, "behavior": "explode"}],
        })
        try:
            campaign = h.run(
                campaign_id="parity-explode",
                timeout=180,
                baseline={"lr": 0.001, "batch": 1, "num_workers": 0, "seeds": [1]},
                fixed={"max_samples": 40, "epochs": 2, "val_size": 10},
                space={"lr": [0.001, 5.0], "batch": [1]},
                strategy={"max_candidates": 1, "seed": 0},
                budget={"max_trials": 5},
                rollback={"enabled": True, "state_every": 5, "max_rollbacks": 2, "lr_factor": 0.1},
                retention={"preset": "keep_all", "cleanup_temp_states": False,
                           "prune_unranked_checkpoints": False, "confirmed_by_operator": False},
            )
            self.assertEqual(campaign["status"], "completed")
            store = h.service.store("parity-explode")
            doc = store.load()
            spec = doc["spec"]
            split = doc["state"]["provenance"]["split"]
            trials = h.service.trials("parity-explode")

            # (1) Normal completion trial (t001 baseline)
            t_norm = next(t for t in trials if t["phase"] == "baseline")
            svc_norm = pocketflow_demo.summarize_service_trial_for_parity(t_norm)
            pf_norm = pocketflow_demo.replay_attempts_with_pocketflow(
                trial=t_norm, attempts=t_norm["attempts"], spec=spec, split=split,
                state_file=self.tmp / "pf_norm.json", rebuild_between_rounds=True,
            )
            self.assertEqual(svc_norm["decision_sequence"], pf_norm["decision_sequence"])
            self.assertEqual(svc_norm["recovery_step"], pf_norm["recovery_step"])
            self.assertEqual(svc_norm["effective_params"], pf_norm["effective_params"])
            self.assertEqual(svc_norm["final_metrics"], pf_norm["final_metrics"])

            # Verify attempt_verdict.json schema compliance!
            av_norm = load_attempt_verdict(Path(t_norm["attempts"][0]["run_dir"]))
            self.assertIsNotNone(av_norm)
            self.assertEqual(validate_attempt_verdict(av_norm), [])

            # (2) t003-style explosion rollback trial (lr=5.0 -> 0.5, step 0 recovery)
            t_exp = next(t for t in trials if t["params"]["lr"] == 5.0)
            # Because retention=keep_all, states/ were NOT deleted silently (a pending confirmation was created instead!),
            # so PocketFlow can verify the REAL step-0 TrainingState directly on disk!
            self.assertTrue(any((Path(a["run_dir"]) / "states").is_dir() for a in t_exp["attempts"]),
                            "retention keep_all must not silently delete states/")
            pending_cleanups = [p for p in h.service.pending("parity-explode")
                                if p.get("kind") == "irreversible_operation" and p.get("category") == "delete_or_overwrite"]
            self.assertTrue(pending_cleanups, "unauthorized state cleanup must create pending_confirmation item")

            svc_exp = pocketflow_demo.summarize_service_trial_for_parity(t_exp)
            pf_exp = pocketflow_demo.replay_attempts_with_pocketflow(
                trial=t_exp, attempts=t_exp["attempts"], spec=spec, split=split,
                state_file=self.tmp / "pf_exp.json", rebuild_between_rounds=True,
            )
            self.assertTrue(pf_exp["rebuilt_between_rounds"])
            self.assertEqual(svc_exp["decision_sequence"], pf_exp["decision_sequence"])
            self.assertEqual([d["action"] for d in svc_exp["decision_sequence"]], ["rollback_resume", "accept"])
            self.assertEqual(svc_exp["recovery_step"], 0)
            self.assertEqual(pf_exp["recovery_step"], 0)
            self.assertEqual(svc_exp["anomaly_start_step"], 1)
            self.assertEqual(pf_exp["anomaly_start_step"], 1)
            self.assertAlmostEqual(svc_exp["effective_params"]["lr"], 0.5)
            self.assertEqual(svc_exp["effective_params"], pf_exp["effective_params"])
            self.assertEqual(svc_exp["final_metrics"], pf_exp["final_metrics"])
            self.assertEqual(svc_exp["counters"]["judgment_rounds"], pf_exp["counters"]["judgment_rounds"])
            self.assertEqual(svc_exp["counters"]["recovery_attempts"], pf_exp["counters"]["recovery_attempts"])

            # Both attempts must have valid schema-v1 attempt_verdict.json written BEFORE cleanup!
            for att in t_exp["attempts"]:
                rec = load_attempt_verdict(Path(att["run_dir"]))
                self.assertIsNotNone(rec)
                self.assertEqual(validate_attempt_verdict(rec), [])
        finally:
            h.close()

    def test_parity_service_vs_pocketflow_for_early_stop_missing_evidence_and_corrupted_checkpoint(self):
        """Drive AutoPilotService._run_trial with fixed inputs for policy early_stop, missing evidence,
        and corrupted checkpoint, asserting exact parity with pocketflow_demo."""
        h = Harness(self.tmp / "h2", {})
        try:
            cid = "parity-branches"
            h.service.create_campaign(h.spec(
                campaign_id=cid,
                fixed={"max_samples": 40, "epochs": 5, "val_size": 10},
                rollback={"enabled": True, "state_every": 1, "max_rollbacks": 2, "lr_factor": 0.5},
                experiment={"allow_early_stop_ranking": True},
            ))
            store = h.service.store(cid)
            doc = store.load()
            spec = doc["spec"]
            split = doc["state"]["provenance"]["split"]

            # --- Scenario A: Policy early_stop (trained=60 != expected_trained=150, 2/5 epochs) ---
            es_sub = h.service.submit_trials(cid, [{"delta": {"lr": 0.0003, "batch": 2}}], source="user")[0]
            es_trial = store.load_trial(es_sub["trial_id"])
            es_run_dir = store.attempt_dir(es_trial["trial_id"], 1)
            es_result = {
                "status": "succeeded", "exit_code": 0, "failure": None,
                "stopped_early": True, "stopped_by_file": False, "epochs_completed": 2,
                "metrics": {"val_angle_mae": 0.11, "best_val_angle_mae": 0.11, "val_loss": 0.22, "best_epoch": 1},
                "data": {"val_hash": split["val_hash"]},
                "samples": {"train": split["train_count"], "val": split["val_count"],
                            "trained": split["train_count"] * 2, "expected_trained": split["train_count"] * 5},
                "backend": {"requested": spec["fixed"]["conv_backend"], "actual": spec["fixed"]["conv_backend"]},
                "memory": {"peak_pool_mb": 120.0},
            }
            _write_attempt_files(es_run_dir, result=es_result)
            es_trial["status"] = "running"
            es_trial["attempts"] = [{"attempt": 1, "status": "running", "cause": "first", "overrides": {},
                                     "run_dir": str(es_run_dir), "log_path": str(es_run_dir / "train.log")}]
            store.save_trial(es_trial)

            def _wait_es(_store, _trial, attempt, _spec, **_kw):
                attempt.update(status="succeeded", failure=None, returncode=0, run_s=0.5)
                return attempt

            with mock.patch.object(h.service.executor, "wait", side_effect=_wait_es):
                h.service._run_trial(store, store.load_trial(es_trial["trial_id"]))

            done_es = store.load_trial(es_trial["trial_id"])
            svc_es = pocketflow_demo.summarize_service_trial_for_parity(done_es)
            pf_es = pocketflow_demo.replay_attempts_with_pocketflow(
                trial=done_es, attempts=done_es["attempts"], spec=spec, split=split,
                state_file=self.tmp / "pf_es.json",
            )
            self.assertEqual(svc_es["decision_sequence"], pf_es["decision_sequence"])
            self.assertEqual(svc_es["decision_sequence"][0]["action"], "accept_early_stop")
            self.assertEqual(svc_es["decision_sequence"][0]["verdict_status"], "early_stop")
            self.assertTrue(svc_es["decision_sequence"][0]["ranking_eligible"])
            self.assertEqual(svc_es["effective_params"], pf_es["effective_params"])
            self.assertEqual(svc_es["final_metrics"], pf_es["final_metrics"])

            # --- Scenario B: Missing evidence (no metrics.jsonl) ---
            miss_sub = h.service.submit_trials(cid, [{"delta": {"lr": 0.0001, "batch": 1}}], source="user")[0]
            miss_trial = store.load_trial(miss_sub["trial_id"])
            miss_dir = store.attempt_dir(miss_trial["trial_id"], 1)
            _write_attempt_files(miss_dir, result=es_result, include_metrics=False)
            miss_trial["status"] = "running"
            miss_trial["attempts"] = [{"attempt": 1, "status": "running", "cause": "first", "overrides": {},
                                       "run_dir": str(miss_dir), "log_path": str(miss_dir / "train.log")}]
            store.save_trial(miss_trial)
            with mock.patch.object(h.service.executor, "wait", side_effect=_wait_es):
                h.service._run_trial(store, store.load_trial(miss_trial["trial_id"]))

            done_miss = store.load_trial(miss_trial["trial_id"])
            svc_miss = pocketflow_demo.summarize_service_trial_for_parity(done_miss)
            pf_miss = pocketflow_demo.replay_attempts_with_pocketflow(
                trial=done_miss, attempts=done_miss["attempts"], spec=spec, split=split,
                state_file=self.tmp / "pf_miss.json",
            )
            self.assertEqual(svc_miss["decision_sequence"], pf_miss["decision_sequence"])
            self.assertEqual(svc_miss["decision_sequence"][0]["verdict_status"], "invalid")
            self.assertFalse(svc_miss["decision_sequence"][0]["ranking_eligible"])

            # --- Scenario C: Corrupted checkpoint on NaN failure (with verified early_stop trial available!) ---
            corrupt_sub = h.service.submit_trials(cid, [{"delta": {"lr": 0.001, "batch": 4}}], source="user")[0]
            corrupt_trial = store.load_trial(corrupt_sub["trial_id"])
            corrupt_dir = store.attempt_dir(corrupt_trial["trial_id"], 1)
            _write_attempt_files(corrupt_dir, result={"status": "failed", "exit_code": 3,
                                                      "failure": {"kind": "nan", "step": 3}})
            _make_state(corrupt_dir, 0, loss=0.5, lr=0.001, corrupt=True)
            corrupt_trial["status"] = "running"
            corrupt_trial["attempts"] = [{"attempt": 1, "status": "running", "cause": "first", "overrides": {},
                                          "run_dir": str(corrupt_dir), "log_path": str(corrupt_dir / "train.log")}]
            store.save_trial(corrupt_trial)

            def _wait_nan(_store, _trial, attempt, _spec, **_kw):
                attempt.update(status="failed", returncode=3, run_s=0.3,
                               failure={"kind": "nan", "message": "NaN at step 3", "step": 3, "since_step": 3})
                return attempt

            with mock.patch.object(h.service.executor, "wait", side_effect=_wait_nan):
                h.service._run_trial(store, store.load_trial(corrupt_trial["trial_id"]))

            done_corrupt = store.load_trial(corrupt_trial["trial_id"])
            # Note: drop_states cleaned states/ after _run_trial; pass explicit corrupted checkpoint reader to
            # mirror disk state at decision time!
            svc_corrupt = pocketflow_demo.summarize_service_trial_for_parity(done_corrupt)
            pf_corrupt = pocketflow_demo.replay_attempts_with_pocketflow(
                trial=done_corrupt, attempts=done_corrupt["attempts"], spec=spec, split=split,
                trials=store.trials(),
                checkpoint_reader=lambda trial=None, path=None, attempt=None: {
                    "verified": [],
                    "corrupted": [{"path": corrupt_dir / "states" / "step-000000000", "step": 0, "attempt": 1,
                                   "error": "checksum mismatch"}],
                },
                state_file=self.tmp / "pf_corrupt.json",
            )
            self.assertEqual(svc_corrupt["decision_sequence"], pf_corrupt["decision_sequence"])
            self.assertEqual(svc_corrupt["decision_sequence"][0]["action"], "fallback_verified_config")
            self.assertEqual(svc_corrupt["recovery_step"], None)
            self.assertEqual(pf_corrupt["recovery_step"], None)
            self.assertEqual(done_corrupt["fallback"]["target_trial_id"], es_trial["trial_id"])
        finally:
            h.close()

    def test_service_wires_bounded_actions_irreversible_linked_campaign_and_isolated_kb(self):
        h = Harness(self.tmp / "h3", {"rules": [{"when": {"batch": 4}, "behavior": "oom"}]})
        try:
            # Controlled ablation campaign uses isolated KnowledgeBase and disables OOM derivation.
            ctrl = h.run(
                campaign_id="ctrl-isolated",
                timeout=120,
                baseline={"lr": 0.001, "batch": 2, "num_workers": 0, "seeds": [1]},
                space={"lr": [0.001], "batch": [2, 4]},
                strategy={"name": "candidate_list", "max_candidates": 1, "seed": 0},
                budget={"max_trials": 4, "search_trial_budget": 1, "confirm_trial_budget": 1},
                confirm={"top_k": 1, "seeds": [2]},
                experiment={"controlled": True, "kind": "feedback_ablation", "arm": "control",
                            "candidate_pool": [{"lr": 0.001, "batch": 4}]},
            )
            self.assertEqual(ctrl["status"], "completed")
            # Provenance has image_content_digest + isolated experience_snapshot.
            prov = ctrl["state"]["provenance"]
            self.assertIsNotNone(prov.get("image_content_digest", {}).get("digest"))
            self.assertIsNotNone(prov.get("experience_snapshot"))
            # OOM trial did NOT derive half-batch child AND did NOT leak into shared KnowledgeBase!
            ctrl_trials = h.service.trials("ctrl-isolated")
            self.assertFalse(any((t.get("origin") or {}).get("strategy") == "rollback" for t in ctrl_trials))
            self.assertIsNone(
                h.service.knowledge.predicted_failure("donkey_resnet18_single",
                                                      {"batch": 4, "stem": "cifar", "base_width": 64}),
                "controlled campaign OOM fact must stay isolated in campaign knowledge.jsonl",
            )
            isolated_kb = KnowledgeBase(h.service.store("ctrl-isolated").dir / "knowledge.jsonl")
            self.assertIsNotNone(
                isolated_kb.predicted_failure("donkey_resnet18_single",
                                              {"batch": 4, "stem": "cifar", "base_width": 64}),
            )

            # Request irreversible objective change on a normal started campaign -> pending -> confirm -> linked campaign!
            started_cid = "normal-started"
            h.run(
                campaign_id=started_cid,
                timeout=120,
                baseline={"lr": 0.001, "batch": 2, "num_workers": 0, "seeds": [1]},
                space={"lr": [0.001], "batch": [2]},
                strategy={"max_candidates": 1, "seed": 0},
                budget={"max_trials": 2},
            )
            pending = h.service.request_irreversible_operation(
                started_cid,
                operation="update_objective",
                payload={"objective": {"metric": "val_loss", "direction": "minimize"},
                         "new_campaign_id": "normal-started-v2", "reason": "切换到 val_loss"},
                source="console",
            )
            self.assertEqual(pending["kind"], "irreversible_operation")
            self.assertEqual(pending["category"], "change_objective_or_metric")
            self.assertEqual(pending["status"], "pending_confirmation")
            self.assertTrue(pending["creates_linked_campaign"])

            # Rejecting a second request does NOT create a linked campaign.
            pending_rej = h.service.request_irreversible_operation(
                started_cid,
                operation="update_objective",
                payload={"objective": {"metric": "val_loss", "direction": "minimize"},
                         "new_campaign_id": "normal-started-rejected", "reason": "test reject"},
                source="console",
            )
            rejected = h.service.resolve_pending(started_cid, pending_rej["id"], confirm=False, source="operator")
            self.assertEqual(rejected["status"], "rejected")
            self.assertNotIn("normal-started-rejected", h.service.campaign_ids())

            resolved = h.service.resolve_pending(started_cid, pending["id"], confirm=True, source="operator")
            self.assertEqual(resolved["status"], "confirmed")
            self.assertEqual(resolved["linked_campaign_id"], "normal-started-v2")
            linked = h.service.get_campaign("normal-started-v2")
            self.assertEqual(linked["objective"]["metric"], "val_loss")
            self.assertEqual((linked.get("lineage") or {}).get("parent_campaign_id"), started_cid)
            # Original campaign's objective stays immutable!
            self.assertEqual(h.service.get_campaign(started_cid)["objective"]["metric"], "val_angle_mae")
        finally:
            h.close()

    def test_service_routes_all_four_bounded_actions_and_writes_verdict_before_cleanup(self):
        h = Harness(self.tmp / "h4", {
            "objective": {"lr_opt": -3.0},
            "rules": [{"when": {"lr": 0.004}, "behavior": "nan"}],
        })
        try:
            with mock.patch.object(actions, "start_training", wraps=actions.start_training) as m_train, \
                    mock.patch.object(actions, "collect_metrics", wraps=actions.collect_metrics) as m_metrics, \
                    mock.patch.object(actions, "read_checkpoint", wraps=actions.read_checkpoint) as m_ckpt, \
                    mock.patch.object(actions, "run_evaluation", wraps=actions.run_evaluation) as m_eval:
                campaign = h.run(
                    campaign_id="bounded-actions-wired",
                    timeout=180,
                    baseline={"lr": 0.001, "batch": 1, "num_workers": 0, "seeds": [1]},
                    fixed={"max_samples": 40, "epochs": 1, "val_size": 8, "test_size": 8,
                           "split_kind": "time_block", "block_size": 4},
                    space={"lr": [0.001, 0.004], "batch": [1]},
                    strategy={"max_candidates": 1, "seed": 0},
                    budget={"max_trials": 5},
                    rollback=ROLLBACK_ON,
                )
            self.assertEqual(campaign["status"], "completed")
            self.assertGreaterEqual(m_train.call_count, 3)
            self.assertGreaterEqual(m_metrics.call_count, 3)
            self.assertGreaterEqual(m_ckpt.call_count, 1)
            self.assertGreaterEqual(m_eval.call_count, 1)
            # Independent test evaluation must record actual non-zero GPU seconds in test_evaluation & state.
            self.assertGreater(campaign["state"]["test_evaluation"]["gpu_cost_s"], 0.0)
            self.assertGreater(campaign["state"]["eval_gpu_s"], 0.0)
            self.assertGreater(campaign["used"]["eval_gpu_s"], 0.0)

            store = h.service.store("bounded-actions-wired")
            ledger = json.loads((store.dir / "dispatches.json").read_text(encoding="utf-8"))
            self.assertTrue(ledger.get("dispatches"))

            # Rollback trial cleaned its states/ (default retention) AFTER writing attempt_verdict.json with
            # preserved checkpoint verification info!
            rb_trial = next(t for t in h.service.trials("bounded-actions-wired") if t["params"]["lr"] == 0.004)
            self.assertFalse(any((Path(a["run_dir"]) / "states").exists() for a in rb_trial["attempts"]))
            av1 = load_attempt_verdict(Path(rb_trial["attempts"][0]["run_dir"]))
            self.assertIsNotNone(av1)
            self.assertEqual(validate_attempt_verdict(av1), [])
            self.assertEqual(av1["rollback_target"]["mode"], "training_state_rollback")
            self.assertEqual(av1["rollback_target"]["target_step"], 4)
            self.assertTrue(av1["rollback_target"]["verification_summary"]["verified"])
            self.assertTrue(av1["observation"]["facts"].get("checkpoint_states"))

            # Idempotent same-config same-seed reproduction scheduling via service.
            first_rep = h.service.schedule_reproduction("bounded-actions-wired", rb_trial["trial_id"], repeat_index=1)
            self.assertTrue(first_rep["queued"])
            dup_rep = h.service.schedule_reproduction("bounded-actions-wired", rb_trial["trial_id"], repeat_index=1)
            self.assertFalse(dup_rep["queued"])
        finally:
            h.close()


if __name__ == "__main__":
    unittest.main()
