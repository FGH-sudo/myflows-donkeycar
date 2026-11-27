"""Unit & system tests for P1·4/P1·5: Random baseline, Experiment A/B protocols,
controlled-mode invariants, explicit search/confirm budget separation, GPU cost & precheck
accounting, reproduction scheduling, cross-campaign comparison aggregator, and reporter."""

from __future__ import annotations

import json
import math
import statistics
import tempfile
import unittest
from pathlib import Path

from apps.autopilot.agents.base import Finding
from apps.autopilot.comparison import compare_campaigns, load_comparison, write_comparison
from apps.autopilot.evidence import Evidence
from apps.autopilot.files import write_json
from apps.autopilot.memory import CampaignStore
from apps.autopilot.planner import Planner
from apps.autopilot.reporter import render_irreversible_impact, write as write_report
from apps.autopilot.scheduler import (
    Scheduler,
    budget_state,
    effective_trial_timeout_s,
    phase_remaining_seconds,
    reproduction_fingerprint,
    reproduction_key,
    search_budget_status,
)
from apps.autopilot.spec import (
    SpecError,
    build_candidate_pool,
    build_paired_experiment,
    build_shared_warm_start,
    default_ablation_lr_grid,
    default_spec,
    in_space,
    validate_spec,
)
from apps.autopilot.strategies import STRATEGY_REGISTRY
from apps.autopilot.strategies.candidate_list import select_next_from_pool
from apps.autopilot.strategies.random_search import RandomSearchStrategy, round_sig
from apps.autopilot.strategies.tpe import TPEStrategy, _accuracy_view, record_rejection, rejected_proposals
from tests.system.harness import Harness, make_tub


def _make_trial(
    tid: str,
    phase: str,
    params: dict,
    *,
    objective: float | None = 0.05,
    final_mae: float | None = None,
    status: str = "done",
    verdict_status: str = "valid",
    verdict_kind: str | None = None,
    run_s: float = 10.0,
    lock_wait_s: float = 1.5,
    attempts: list[dict] | None = None,
    origin: dict | None = None,
    fingerprint: str | None = None,
    rollbacks: list[dict] | None = None,
    run_dir: str = "/tmp/run",
) -> dict:
    if attempts is None:
        attempts = [{
            "attempt": 1,
            "cause": "first",
            "status": "succeeded" if verdict_status == "valid" else "failed",
            "run_s": run_s,
            "lock_wait_s": lock_wait_s,
            "finished_unix_s": 1000.0 + int(tid[1:]) * 10.0 if tid[1:].isdigit() else 1000.0,
            "run_dir": run_dir,
            "failure": {"kind": verdict_kind, "message": f"failed:{verdict_kind}"} if verdict_kind else None,
        }]
    metrics = {}
    if objective is not None:
        metrics["val_angle_mae"] = objective
        metrics["val_loss"] = objective * 1.1
    if final_mae is not None:
        metrics["val_angle_mae_final"] = final_mae
    return {
        "trial_id": tid,
        "phase": phase,
        "status": status,
        "params": dict(params),
        "resolved_args": {**params, "epochs": 3, "conv_backend": "cuda_native_register"},
        "fingerprint": fingerprint or f"fp-{tid}",
        "origin": origin or {"strategy": phase, "agent": "planner", "base_trial": None},
        "attempts": attempts,
        "verdict": {"status": verdict_status, "kind": verdict_kind, "reasons": []} if verdict_status else None,
        "result": {"metrics": metrics, "summary": {"throughput_sps": 30.0}} if metrics else None,
        "rollbacks": list(rollbacks or []),
    }


class RandomSearchAndSpecTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.repo = Path(cls.tmp.name)
        make_tub(cls.repo, count=40)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_random_search_registered_and_validated_with_continuous_bounds(self):
        self.assertIn("random_search", STRATEGY_REGISTRY)
        spec = validate_spec(
            {
                "campaign_id": "rand-cont-01",
                "strategy": {"name": "random_search", "max_candidates": 40, "seed": 7},
                "space": {"lr": [1e-4, 1e-3], "batch": [1, 2, 4]},
                "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10},
            },
            self.repo,
        )
        self.assertEqual(spec["strategy"]["name"], "random_search")
        self.assertEqual(spec["strategy"]["max_candidates"], 40)

    def test_random_search_reproducible_aligned_rounding_and_dedup_with_tpe(self):
        spec = validate_spec(
            {
                "campaign_id": "rand-repro",
                "strategy": {"name": "random_search", "max_candidates": 15, "seed": 42},
                "space": {"lr": [1e-4, 1e-3], "batch": [1, 2, 4]},
                "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10},
            },
            self.repo,
        )
        baseline_t = _make_trial("t001", "baseline", {"lr": 0.001, "batch": 2, "num_workers": 0, "seed": 1}, objective=0.1)

        def draw_sequence(seed_spec):
            strat = RandomSearchStrategy(seed_spec)
            trials = [baseline_t]
            seq = []
            for i in range(12):
                p = strat.ask(Evidence(spec=seed_spec, state={}, trials=trials))
                self.assertIsNotNone(p)
                seq.append(p.delta)
                trials.append(_make_trial(f"t{i + 2:03d}", "explore", {**p.delta, "num_workers": 0, "seed": 1}, objective=0.08))
            return seq

        seq_a = draw_sequence(spec)
        seq_b = draw_sequence(spec)
        self.assertEqual(seq_a, seq_b, "identical seed must produce identical sequence")

        spec_other = validate_spec({**spec, "campaign_id": "rand-repro-2", "strategy": {"name": "random_search", "max_candidates": 15, "seed": 99}}, self.repo)
        seq_c = draw_sequence(spec_other)
        self.assertNotEqual(seq_a, seq_c, "different seeds must explore different sequences")

        views = set()
        for cfg in seq_a:
            self.assertTrue(in_space(spec, "lr", cfg["lr"]))
            self.assertIn(cfg["batch"], [1, 2, 4])
            self.assertEqual(cfg["lr"], round_sig(cfg["lr"], 3), "LR rounding must match TPE's :.3g")
            view = _accuracy_view(cfg)
            self.assertNotIn(view, views, "duplicate accuracy configuration proposed")
            self.assertNotEqual(view, _accuracy_view({"lr": 0.001, "batch": 2}), "baseline must be excluded")
            views.add(view)

    def test_random_search_and_tpe_share_identical_warm_start_and_rejection_dedup(self):
        space = {"lr": [1e-4, 1e-3], "batch": [1, 2, 4]}
        base = {"lr": 0.001, "batch": 2, "num_workers": 0}
        warm = build_shared_warm_start(space, count=3, seed=5, baseline=base)
        self.assertEqual(len(warm), 3)

        common = {
            "space": space,
            "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10},
            "experiment": {"controlled": True, "kind": "search_ablation", "search_seed": 5, "shared_warm_start": warm},
        }
        spec_rand = validate_spec({**common, "campaign_id": "expb-rand", "strategy": {"name": "random_search", "max_candidates": 10, "seed": 5}}, self.repo)
        spec_tpe = validate_spec({**common, "campaign_id": "expb-tpe", "strategy": {"name": "tpe", "max_candidates": 10, "seed": 5}}, self.repo)

        rand_strat = RandomSearchStrategy(spec_rand)
        tpe_strat = TPEStrategy(spec_tpe)
        base_t = _make_trial("t001", "baseline", {**base, "seed": 1}, objective=0.1)

        trials_r, trials_t = [base_t], [base_t]
        warm_r, warm_t = [], []
        for i in range(3):
            pr = rand_strat.ask(Evidence(spec=spec_rand, state={}, trials=trials_r))
            pt = tpe_strat.ask(Evidence(spec=spec_tpe, state={}, trials=trials_t))
            self.assertEqual(pr.delta, pt.delta, f"warm-start sample {i} must match between Random and TPE")
            warm_r.append(pr.delta)
            warm_t.append(pt.delta)
            trials_r.append(_make_trial(f"t{i + 2:03d}", "explore", {**pr.delta, "num_workers": 0, "seed": 1}, objective=0.05 + 0.01 * i))
            trials_t.append(_make_trial(f"t{i + 2:03d}", "explore", {**pt.delta, "num_workers": 0, "seed": 1}, objective=0.05 + 0.01 * i))
        self.assertEqual(warm_r, warm)

        # Rejection of next proposal advances RandomSearch without repeating it and logs 0 GPU seconds.
        state = {}
        first_after = rand_strat.ask(Evidence(spec=spec_rand, state=state, trials=trials_r))
        rec = record_rejection(state, {**first_after.delta, "num_workers": 0, "seed": 1}, ["经验库 OOM"], strategy="random_search")
        self.assertEqual(rec["gpu_seconds"], 0.0)
        second_after = rand_strat.ask(Evidence(spec=spec_rand, state=state, trials=trials_r))
        self.assertIsNotNone(second_after)
        self.assertNotEqual(_accuracy_view(first_after.delta), _accuracy_view(second_after.delta))
        self.assertEqual(len(rejected_proposals(state)), 1)


class ControlledProtocolAndExperimentABTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.repo = Path(cls.tmp.name)
        make_tub(cls.repo, count=40)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_controlled_mode_disables_rollback_oom_derive_llm_and_fixes_best_metric(self):
        # Formal default has rollback.enabled=True, oom_half_batch=True, llm.enabled=True;
        # controlled mode must auto-disable them and fix best_metric=val_angle_mae.
        spec = validate_spec(
            {
                "campaign_id": "ctrl-formal",
                "mode": "formal",
                "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10, "test_size": 8, "split_kind": "time_block", "block_size": 4},
                "experiment": {"controlled": True, "kind": "feedback_ablation"},
            },
            self.repo,
        )
        self.assertFalse(spec["rollback"]["enabled"])
        self.assertFalse(spec["rollback"]["oom_half_batch"])
        self.assertFalse(spec["llm"]["enabled"])
        self.assertEqual(spec["fixed"]["best_metric"], "val_angle_mae")

        # Explicitly turning on rollback, oom_half_batch, or llm in controlled mode must raise SpecError.
        for bad_patch in (
            {"rollback": {"enabled": True}},
            {"rollback": {"oom_half_batch": True}},
            {"llm": {"enabled": True}},
            {"fixed": {"best_metric": "val_loss"}},
            {"objective": {"metric": "val_loss", "direction": "minimize"}},
        ):
            with self.subTest(bad_patch=bad_patch):
                with self.assertRaises(SpecError):
                    validate_spec(
                        {"campaign_id": "ctrl-bad", "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10},
                         "experiment": {"controlled": True}, **bad_patch},
                        self.repo,
                    )

        # Experiment B forbids feedback_reordering and extra regularizer keys.
        with self.assertRaises(SpecError):
            validate_spec(
                {"campaign_id": "expb-bad-fb", "strategy": {"name": "tpe"},
                 "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10},
                 "experiment": {"controlled": True, "kind": "search_ablation", "feedback_reordering": True}},
                self.repo,
            )
        with self.assertRaises(SpecError):
            validate_spec(
                {"campaign_id": "expb-bad-reg", "strategy": {"name": "tpe"},
                 "space": {"lr": [1e-4, 1e-3], "batch": [1, 2, 4], "dropout": [0.1, 0.3]},
                 "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10},
                 "experiment": {"controlled": True, "kind": "search_ablation"}},
                self.repo,
            )

    def test_default_ablation_pool_is_62_and_paired_builder_rotates_order_with_49_trial_budget(self):
        lrs = default_ablation_lr_grid(1e-4, 1e-3, 21)
        self.assertEqual(len(lrs), 21)
        pool = build_candidate_pool({"lr": lrs, "batch": [1, 2, 4]}, baseline={"lr": 0.001, "batch": 2}, seed=0)
        self.assertEqual(len(pool), 62)
        self.assertNotIn({"lr": 0.001, "batch": 2}, pool)

        # Experiment A formal 49-trial layout: 3 baseline + 40 search + 3 candidate confirm + 3 baseline confirm = 49.
        exp_a = build_paired_experiment(
            {
                "kind": "feedback_ablation",
                "group_id": "exp-a-formal",
                "mode": "formal",
                "search_seeds": [0, 1, 2],
                "baseline_seeds": [1, 2, 3],
                "screen_seed": 1,
                "confirm_seeds": [101, 102, 103],
                "search_trial_budget": 40,
                "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10, "test_size": 8, "split_kind": "time_block", "block_size": 4},
            },
            self.repo,
        )
        pb = exp_a["phase_budget"]
        self.assertEqual((pb["baseline_trials"], pb["search_trial_budget"], pb["confirm_trial_budget"], pb["total_max_trials"]),
                         (3, 40, 6, 49))
        self.assertEqual(exp_a["search_space"]["pool_size"], 62)
        self.assertEqual([e["arm_order"] for e in exp_a["execution_order"]],
                         [["control", "treatment"], ["treatment", "control"], ["control", "treatment"]])
        # Both arms for the same search_seed share the EXACT same frozen pool and order.
        s0_arms = {c["arm"]: c["spec"] for c in exp_a["campaigns"] if c["search_seed"] == 0}
        self.assertEqual(s0_arms["control"]["experiment"]["candidate_pool"], s0_arms["treatment"]["experiment"]["candidate_pool"])
        self.assertFalse(s0_arms["control"]["experiment"]["feedback_reordering"])
        self.assertTrue(s0_arms["treatment"]["experiment"]["feedback_reordering"])

        # Experiment B with optional reference arm.
        exp_b = build_paired_experiment(
            {
                "kind": "search_ablation",
                "group_id": "exp-b-dev",
                "mode": "dev",
                "search_seeds": [0, 1],
                "baseline_seeds": [1, 2],
                "confirm_seeds": [101, 102],
                "search_trial_budget": 6,
                "warm_start_count": 3,
                "include_reference": True,
                "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10},
            },
            self.repo,
        )
        s0_b = {c["arm"]: c["spec"] for c in exp_b["campaigns"] if c["search_seed"] == 0}
        self.assertEqual(s0_b["control"]["strategy"]["name"], "random_search")
        self.assertEqual(s0_b["treatment"]["strategy"]["name"], "tpe")
        self.assertEqual(s0_b["reference"]["strategy"]["name"], "candidate_list")
        self.assertEqual(s0_b["control"]["experiment"]["shared_warm_start"], s0_b["treatment"]["experiment"]["shared_warm_start"])
        self.assertEqual(len(s0_b["control"]["experiment"]["shared_warm_start"]), 3)

    def test_experiment_a_feedback_reorders_from_pool_and_falls_back_when_unmatched(self):
        lrs = default_ablation_lr_grid(1e-4, 1e-3, 21)
        space = {"lr": lrs, "batch": [1, 2, 4]}
        base = {"lr": 0.001, "batch": 2, "num_workers": 0}
        pool = build_candidate_pool(space, baseline=base, seed=0)
        spec_ctrl = validate_spec(
            {
                "campaign_id": "expa-ctrl",
                "space": space,
                "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10},
                "experiment": {"controlled": True, "kind": "feedback_ablation", "arm": "control",
                               "feedback_reordering": False, "candidate_pool": pool},
            },
            self.repo,
        )
        spec_treat = validate_spec(
            {
                "campaign_id": "expa-treat",
                "space": space,
                "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10},
                "experiment": {"controlled": True, "kind": "feedback_ablation", "arm": "treatment",
                               "feedback_reordering": True, "candidate_pool": pool},
            },
            self.repo,
        )
        baseline_t = _make_trial("t001", "baseline", {**base, "seed": 1}, objective=0.10)

        # Case 1: No findings and no explore trials -> treatment falls back to exact frozen order (pool[0]).
        p_ctrl, a_ctrl = select_next_from_pool(Evidence(spec=spec_ctrl, state={}, trials=[baseline_t]), [], pool=pool, feedback_reordering=False)
        p_treat, a_treat = select_next_from_pool(Evidence(spec=spec_treat, state={}, trials=[baseline_t]), [], pool=pool, feedback_reordering=True)
        self.assertEqual(p_ctrl.delta, pool[0])
        self.assertEqual(p_treat.delta, pool[0])
        self.assertFalse(a_treat["reordered"])
        self.assertEqual(a_treat["rule"], "fallback_frozen_order")

        # Case 2: Memory pressure finding on batch=4 -> treatment prioritizes smaller batch from pool!
        # Find an explore trial with batch=4 and make sure the next frozen item has batch=4 so reorder is observable.
        b4_idx = next(i for i, pt in enumerate(pool) if pt["batch"] == 4)
        reordered_pool = [pool[b4_idx]] + [pt for i, pt in enumerate(pool) if i != b4_idx]
        t_b4 = _make_trial("t002", "explore", {"lr": 0.0005, "batch": 4, "num_workers": 0, "seed": 1}, objective=0.09)
        mem_finding = Finding(
            id="gpu_monitor:memory_pressure:t002",
            agent="gpu_monitor",
            kind="memory_pressure",
            trial_id="t002",
            severity="action",
            message="显存峰值 > 90%",
            evidence=[{"trial_id": "t002", "file": "resources.jsonl", "metric": "device_mem_share", "value": 0.93}],
            data={"batch": 4, "device_mem_share": 0.93},
        )
        p_c2, _ = select_next_from_pool(Evidence(spec=spec_ctrl, state={}, trials=[baseline_t, t_b4]), [mem_finding],
                                        pool=reordered_pool, feedback_reordering=False)
        p_t2, a_t2 = select_next_from_pool(Evidence(spec=spec_treat, state={}, trials=[baseline_t, t_b4]), [mem_finding],
                                           pool=reordered_pool, feedback_reordering=True)
        self.assertEqual(p_c2.delta["batch"], 4, "control must ignore feedback and keep frozen order")
        self.assertLess(p_t2.delta["batch"], 4, "treatment must choose smaller batch from the same pool")
        self.assertIn(p_t2.delta, reordered_pool)
        self.assertTrue(a_t2["reordered"])
        self.assertEqual(a_t2["rule"], "memory_pressure_smaller_batch")
        self.assertIn("gpu_monitor:memory_pressure:t002", a_t2["finding_ids"])
        self.assertTrue(a_t2["evidence_refs"])

        # Case 3: Accuracy neighborhood feedback when an explore trial beats baseline mean!
        t_good = _make_trial("t003", "explore", {"lr": 0.0002, "batch": 2, "num_workers": 0, "seed": 1}, objective=0.03)
        # Put a far LR (0.001, batch=1) first in pool so accuracy neighborhood definitely reorders.
        far_first = [{"lr": 0.001, "batch": 1}] + [pt for pt in pool if pt != {"lr": 0.001, "batch": 1}]
        p_t3, a_t3 = select_next_from_pool(Evidence(spec=spec_treat, state={}, trials=[baseline_t, t_good]), [],
                                           pool=far_first, feedback_reordering=True)
        self.assertTrue(a_t3["reordered"])
        self.assertEqual(a_t3["rule"], "accuracy_neighborhood_feedback")
        self.assertLessEqual(abs(math.log10(p_t3.delta["lr"]) - math.log10(0.0002)), 0.25)
        self.assertIn(p_t3.delta, far_first)


class BudgetSeparationAndReproductionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.repo = Path(cls.tmp.name)
        make_tub(cls.repo, count=40)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_explicit_search_vs_confirm_budget_prevents_legacy_70pct_cutoff_and_reserves_confirm(self):
        # 3 baseline + 40 search + 6 confirm = 49 total. At 3 baseline + 34 search = 37/49 = 75.5% (> 70%!),
        # controlled mode MUST continue searching up to 40, and stop at 40 leaving 6 slots for confirm!
        exp = build_paired_experiment(
            {
                "kind": "search_ablation",
                "group_id": "budget-split",
                "mode": "formal",
                "search_seeds": [0],
                "baseline_seeds": [1, 2, 3],
                "confirm_seeds": [101, 102, 103],
                "search_trial_budget": 40,
                "search_seconds_budget": 4000.0,
                "confirm_seconds_budget": 600.0,
                "wall_time_s": 5000.0,
                "trial_timeout_s": 120.0,
                "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10, "test_size": 8, "split_kind": "time_block", "block_size": 4},
            },
            self.repo,
        )
        tpe_spec = next(c["spec"] for c in exp["campaigns"] if c["arm"] == "treatment")
        trials = [_make_trial(f"t{i:03d}", "baseline", {"lr": 0.001, "batch": 2, "num_workers": 0, "seed": i}, run_s=50.0) for i in (1, 2, 3)]
        trials += [_make_trial(f"t{i:03d}", "explore", {"lr": 0.0002 + i * 1e-6, "batch": 2, "num_workers": 0, "seed": 1}, run_s=50.0) for i in range(4, 38)]  # 34 search trials
        # 37/49 > 0.70, yet search_budget_status MUST NOT be exhausted!
        exhausted, _ = search_budget_status(tpe_spec, trials, state={})
        self.assertFalse(exhausted, "explicit search budget must NOT trigger legacy 70% cutoff")

        # Add 4 more search trials (38 total) + 2 precheck rejections -> 38 + 2 = 40 search slots used -> exhausted!
        trials += [_make_trial(f"t{i:03d}", "explore", {"lr": 0.0003 + i * 1e-6, "batch": 2, "num_workers": 0, "seed": 1}, run_s=50.0) for i in range(38, 42)]
        state = {}
        record_rejection(state, {"lr": 0.0008, "batch": 4}, ["OOM 预测"], strategy="tpe")
        record_rejection(state, {"lr": 0.0009, "batch": 4}, ["OOM 预测"], strategy="tpe")
        exhausted2, why2 = search_budget_status(tpe_spec, trials, state=state)
        self.assertTrue(exhausted2)
        self.assertIn("40/40", why2)
        self.assertIn("预检拒绝 2 个", why2)

        # Verify GPU cost accounting separates queue wait, eval GPU seconds, and precheck 0s.
        state["test_evaluation"] = {"run_s": 42.5, "lock_wait_s": 3.0}
        bs = budget_state(trials, state=state, spec=tpe_spec)
        self.assertAlmostEqual(bs["gpu_run_s"], 41 * 50.0)
        self.assertAlmostEqual(bs["queue_wait_s"], 41 * 1.5)
        self.assertAlmostEqual(bs["eval_gpu_s"], 42.5)
        self.assertAlmostEqual(bs["total_gpu_s"], 41 * 50.0 + 42.5)
        self.assertEqual(bs["precheck_rejected_count"], 2)
        self.assertEqual(bs["precheck_rejected_gpu_s"], 0.0)
        self.assertEqual(bs["search_used_slots"], 40)

    def test_effective_timeout_enforces_min_of_single_and_remaining_phase_seconds(self):
        spec = validate_spec(
            {
                "campaign_id": "timeout-cap",
                "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10},
                "budget": {
                    "max_trials": 20,
                    "trial_timeout_s": 120.0,
                    "wall_time_s": 500.0,
                    "search_trial_budget": 10,
                    "search_seconds_budget": 200.0,
                    "confirm_trial_budget": 4,
                    "confirm_seconds_budget": 150.0,
                },
                "experiment": {"controlled": True},
            },
            self.repo,
        )
        # Baseline took 50s, explore took 160s -> search remaining is 40s (< trial_timeout_s=120s).
        trials = [
            _make_trial("t001", "baseline", {"lr": 0.001, "batch": 2, "seed": 1}, run_s=50.0),
            _make_trial("t002", "explore", {"lr": 0.0003, "batch": 2, "seed": 1}, run_s=160.0),
        ]
        self.assertAlmostEqual(phase_remaining_seconds(spec, trials, "explore"), 40.0)
        self.assertAlmostEqual(effective_trial_timeout_s(spec, trials, "explore"), 40.0)
        # Confirm phase still has its full 150s reserve (capped by single_timeout=120s).
        self.assertAlmostEqual(phase_remaining_seconds(spec, trials, "confirm"), 150.0)
        self.assertAlmostEqual(effective_trial_timeout_s(spec, trials, "confirm"), 120.0)

        # Also test Scheduler.dispatch stamps effective_timeout_s onto the dispatched trial.
        with tempfile.TemporaryDirectory() as tmp:
            store = CampaignStore(Path(tmp), "timeout-cap")
            store.dir.mkdir(parents=True, exist_ok=True)
            store.save({"schema_version": 3, "spec": spec, "state": {}})
            sched = Scheduler(store, spec)
            queued = sched.enqueue(
                phase="explore",
                params={"lr": 0.0002, "batch": 2, "seed": 1},
                args={"lr": 0.0002, "batch": 2, "seed": 1, "epochs": 1},
                fingerprint="fp-q",
                origin={"strategy": "random_search"},
                precheck={"passed": True, "reasons": [], "warnings": []},
            )
            dispatched = sched.dispatch(trials + [queued], {"train_count": 30})
            self.assertIsNotNone(dispatched)
            self.assertAlmostEqual(dispatched["effective_timeout_s"], 40.0)

    def test_controlled_mode_reuses_manual_baseline_when_no_candidate_beats_it(self):
        spec = validate_spec(
            {
                "campaign_id": "base-rec",
                "baseline": {"lr": 0.001, "batch": 2, "num_workers": 0, "seeds": [1, 2]},
                "confirm": {"top_k": 1, "seeds": [2, 101]},
                "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10},
                "budget": {"max_trials": 8, "search_trial_budget": 1, "confirm_trial_budget": 2},
                "experiment": {"controlled": True, "kind": "search_ablation"},
                "strategy": {"name": "random_search", "max_candidates": 1, "seed": 0},
            },
            self.repo,
        )
        # Baseline seeds 1 & 2 achieved 0.02; explore candidate achieved worse 0.09.
        trials = [
            _make_trial("t001", "baseline", {"lr": 0.001, "batch": 2, "num_workers": 0, "seed": 1}, objective=0.02),
            _make_trial("t002", "baseline", {"lr": 0.001, "batch": 2, "num_workers": 0, "seed": 2}, objective=0.02),
            _make_trial("t003", "explore", {"lr": 0.0002, "batch": 4, "num_workers": 0, "seed": 1}, objective=0.09),
        ]
        ev = Evidence(spec=spec, state={"phase": "explore"}, trials=trials)
        planner = Planner(spec)
        proposals = planner.next(ev, [])
        # Controlled mode must skip exploit, enter confirm, recommend manual baseline,
        # reuse already-valid baseline seed 2, and propose ONLY missing baseline seed 101!
        self.assertEqual(ev.state["phase"], "confirm")
        self.assertTrue(ev.state["confirm_plan"]["recommended_is_baseline"])
        self.assertEqual([p.params["seed"] for p in proposals], [101])
        self.assertEqual(proposals[0].params["lr"], 0.001)
        self.assertEqual(proposals[0].params["batch"], 2)

    def test_reproduction_scheduling_is_idempotent_across_restarts_and_preserves_dedup(self):
        spec = validate_spec({"campaign_id": "repro-test", "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10}}, self.repo)
        with tempfile.TemporaryDirectory() as tmp:
            store = CampaignStore(Path(tmp), "repro-test")
            store.dir.mkdir(parents=True, exist_ok=True)
            store.save({"schema_version": 3, "spec": spec, "state": {}})
            sched = Scheduler(store, spec)
            src = _make_trial("t001", "explore", {"lr": 0.0003, "batch": 2, "num_workers": 0, "seed": 1}, fingerprint="orig-fp")
            store.save_trial(src)

            r1 = sched.enqueue_reproduction(src, repeat_index=1)
            self.assertIsNotNone(r1)
            self.assertEqual(r1["source_trial_id"], "t001")
            self.assertEqual(r1["repeat_index"], 1)
            self.assertEqual(r1["params"], src["params"])
            self.assertNotEqual(r1["fingerprint"], src["fingerprint"], "ordinary candidate fingerprint stays distinct")
            self.assertEqual(r1["fingerprint"], reproduction_fingerprint("orig-fp", "t001", 1))
            self.assertEqual(r1["reproduction"]["reproduction_key"], reproduction_key("t001", 1))

            # Simulating restart: calling again with same (source_trial_id, repeat_index=1) returns None!
            sched_after_restart = Scheduler(CampaignStore(Path(tmp), "repro-test"), spec)
            self.assertIsNone(sched_after_restart.enqueue_reproduction(src, repeat_index=1))
            # repeat_index=2 is distinct and succeeds.
            r2 = sched_after_restart.enqueue_reproduction(src, repeat_index=2)
            self.assertIsNotNone(r2)
            self.assertEqual(r2["repeat_index"], 2)


class ComparisonAndReporterTest(unittest.TestCase):
    def _write_mock_campaign(
        self,
        root: Path,
        cid: str,
        *,
        arm: str,
        kind: str,
        strategy: str,
        confirm_scores: dict[int, float],
        baseline_scores: dict[int, float],
        reorders: list[dict] | None = None,
        eval_gpu_s: float = 5.0,
        image_digest: str = "imgdigest1234567890",
        extra_failed_explore: bool = False,
        incomplete_confirm: bool = False,
    ) -> None:
        store = CampaignStore(root, cid)
        store.dir.mkdir(parents=True, exist_ok=True)
        spec = default_spec("dev")
        spec["campaign_id"] = cid
        spec["strategy"] = {"name": strategy, "max_candidates": 4, "seed": 0}
        spec["baseline"]["seeds"] = [1, 2]
        spec["confirm"] = {"top_k": 1, "seeds": [101, 102, 103]}
        spec["experiment"]["controlled"] = True
        spec["experiment"]["kind"] = kind
        spec["experiment"]["arm"] = arm
        spec["experiment"]["feedback_reordering"] = (kind == "feedback_ablation" and arm == "treatment")
        spec["budget"].update(search_trial_budget=4, confirm_trial_budget=6, search_seconds_budget=500.0, confirm_seconds_budget=300.0)

        trials = []
        # Baseline on [1, 2]
        for idx, (s, val) in enumerate(baseline_scores.items(), start=1):
            trials.append(_make_trial(f"t{idx:03d}", "baseline", {"lr": 0.001, "batch": 2, "num_workers": 0, "seed": s},
                                      objective=val, final_mae=val + 0.002, run_s=10.0, lock_wait_s=1.0,
                                      run_dir=str(store.attempt_dir(f"t{idx:03d}", 1))))
        next_id = len(trials) + 1
        # Optional failed explore attempt to verify GPU seconds advance even on failure
        if extra_failed_explore:
            tid = f"t{next_id:03d}"
            trials.append(_make_trial(tid, "explore", {"lr": 0.0009, "batch": 4, "num_workers": 0, "seed": 1},
                                      objective=None, status="done", verdict_status="failed", verdict_kind="diverged",
                                      run_s=8.0, lock_wait_s=0.5, run_dir=str(store.attempt_dir(tid, 1))))
            next_id += 1
        # Winning explore trial
        win_tid = f"t{next_id:03d}"
        win_params = {"lr": 0.0003, "batch": 2, "num_workers": 0}
        trials.append(_make_trial(win_tid, "explore", {**win_params, "seed": 1},
                                  objective=0.02, final_mae=0.022, run_s=12.0, lock_wait_s=1.0,
                                  run_dir=str(store.attempt_dir(win_tid, 1))))
        next_id += 1
        # Confirm trials for winner and baseline on confirm seeds
        seeds_to_run = [101, 102] if incomplete_confirm else [101, 102, 103]
        for s in seeds_to_run:
            tid = f"t{next_id:03d}"
            trials.append(_make_trial(tid, "confirm", {**win_params, "seed": s},
                                      objective=confirm_scores[s], final_mae=confirm_scores[s] + 0.001,
                                      run_s=11.0, lock_wait_s=0.5,
                                      origin={"strategy": "confirm", "agent": "planner", "base_trial": win_tid},
                                      run_dir=str(store.attempt_dir(tid, 1))))
            next_id += 1
            btid = f"t{next_id:03d}"
            trials.append(_make_trial(btid, "confirm", {"lr": 0.001, "batch": 2, "num_workers": 0, "seed": s},
                                      objective=0.05, final_mae=0.052, run_s=10.0, lock_wait_s=0.5,
                                      origin={"strategy": "confirm", "agent": "planner", "base_trial": None},
                                      run_dir=str(store.attempt_dir(btid, 1))))
            next_id += 1

        # Write a sample attempt_verdict.json for the winning trial to verify reporter citation rendering.
        win_dir = store.attempt_dir(win_tid, 1)
        write_json(win_dir / "attempt_verdict.json", {
            "schema_version": 1,
            "run_id": f"autopilot/{cid}/{win_tid}/attempt-1",
            "observation": {"citations": [{"file": f"trials/{win_tid}/attempt-1/metrics.jsonl", "step": 20, "line": 20}]},
            "decision": {"verdict": "pass"},
            "verification": {"status": "valid", "ranking_eligible": True},
            "unknowns": [{"field": "nvml_process_mem", "reason": "WDDM unavailable", "value": None}],
            "rollback_target": None,
        })

        state = {
            "status": "completed",
            "phase": "done",
            "stop_reason": "所有阶段完成",
            "provenance": {
                "split": {"split_file": "s.json", "split_hash": "sh1", "val_hash": "vh1", "data_hash": "dh1",
                          "image_content_digest": {"algorithm": "sha256", "digest": image_digest, "image_count": 40}},
                "code": {"code_hash": "ch1", "repos": {}},
                "experience_snapshot": {"initial_sha256": "kb1"},
            },
            "noise": {"metric": "val_angle_mae", "seeds": [1, 2], "values": list(baseline_scores.values()),
                      "mean": statistics.fmean(baseline_scores.values()), "std": statistics.stdev(baseline_scores.values())},
            "confirm_plan": {
                "seeds": [101, 102, 103],
                "candidates": [{"trial_id": win_tid, "rank": 1, "value": 0.02, "params": win_params}],
                "recommended_is_baseline": False,
                "recommended_params": win_params,
            },
            "feedback_reorders": list(reorders or []),
            "budget_rejections": [{"params": {"lr": 0.00095, "batch": 4}, "reasons": ["OOM"], "strategy": strategy,
                                   "phase": "explore", "gpu_seconds": 0.0}],
            "test_evaluation": {"run_s": eval_gpu_s, "groups": {}},
            "pending": [
                {
                    "id": "pa-001",
                    "kind": "irreversible_operation",
                    "category": "delete_or_overwrite",
                    "operation": "prune_checkpoints",
                    "status": "pending_confirmation",
                    "impact_preview": {"summary": "将清理 2 个非前二名断点目录", "targets": ["t003/checkpoints", "t004/checkpoints"]},
                }
            ],
        }
        store.save({"schema_version": 3, "spec": spec, "state": state})
        for t in trials:
            store.save_trial(t)
        ev = Evidence(spec=spec, state=state, trials=trials, summaries={t["trial_id"]: {"throughput_sps": 30.0} for t in trials})
        write_report(ev, store)

    def test_cross_campaign_comparison_math_curves_caveats_and_reporter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            # Seed 0: control mean 0.050, treatment mean 0.030 -> diff = -0.020 (with 1 reorder)
            # Seed 1: control mean 0.048, treatment mean 0.038 -> diff = -0.010 (with 2 reorders)
            self._write_mock_campaign(root, "expa-s0-ctrl", arm="control", kind="feedback_ablation",
                                      strategy="candidate_list", confirm_scores={101: 0.04, 102: 0.05, 103: 0.06},
                                      baseline_scores={1: 0.05, 2: 0.054}, extra_failed_explore=True)
            self._write_mock_campaign(root, "expa-s0-treat", arm="treatment", kind="feedback_ablation",
                                      strategy="candidate_list", confirm_scores={101: 0.02, 102: 0.03, 103: 0.04},
                                      baseline_scores={1: 0.05, 2: 0.054},
                                      reorders=[{"step_index": 2, "reordered": True, "rule": "accuracy_neighborhood_feedback",
                                                 "original_next": {"lr": 0.0008, "batch": 1}, "chosen": {"lr": 0.0003, "batch": 2},
                                                 "finding_ids": ["benchmark:noise_level"], "reason": "邻域细化"}])
            self._write_mock_campaign(root, "expa-s1-ctrl", arm="control", kind="feedback_ablation",
                                      strategy="candidate_list", confirm_scores={101: 0.045, 102: 0.048, 103: 0.051},
                                      baseline_scores={1: 0.05, 2: 0.054})
            self._write_mock_campaign(root, "expa-s1-treat", arm="treatment", kind="feedback_ablation",
                                      strategy="candidate_list", confirm_scores={101: 0.035, 102: 0.038, 103: 0.041},
                                      baseline_scores={1: 0.05, 2: 0.054},
                                      reorders=[{"step_index": 2, "reordered": True, "rule": "memory_pressure_smaller_batch",
                                                 "original_next": {"lr": 0.0007, "batch": 4}, "chosen": {"lr": 0.0003, "batch": 2},
                                                 "finding_ids": ["gpu_monitor:memory_pressure:t003"], "reason": "降 batch"}])

            manifest = {
                "group_id": "expa-test",
                "kind": "feedback_ablation",
                "title": "实验 A 单测",
                "pairs": [
                    {"search_seed": 0, "arm_order": ["control", "treatment"], "control": "expa-s0-ctrl", "treatment": "expa-s0-treat"},
                    {"search_seed": 1, "arm_order": ["treatment", "control"], "control": "expa-s1-ctrl", "treatment": "expa-s1-treat"},
                ],
            }
            comp = compare_campaigns(root, manifest)
            self.assertEqual(comp["summary"]["n_complete_pairs"], 2)
            self.assertAlmostEqual(comp["pairs"][0]["paired_diff"], -0.02, places=6)
            self.assertAlmostEqual(comp["pairs"][1]["paired_diff"], -0.01, places=6)
            self.assertAlmostEqual(comp["summary"]["diff_mean"], -0.015, places=6)
            self.assertAlmostEqual(comp["summary"]["diff_std"], statistics.stdev([-0.02, -0.01]), places=6)
            self.assertFalse(comp["summary"]["within_baseline_noise"])
            self.assertTrue(comp["summary"]["feedback_changed_order"])
            self.assertEqual(comp["summary"]["feedback_total_reorders"], 2)
            self.assertTrue(comp["manifest"]["provenance_checks"]["all_consistent"])
            self.assertEqual(comp["manifest"]["provenance_checks"]["image_content_digest"]["values"], ["imgdigest1234567890"])

            # Verify best-so-far curve includes failed attempt's GPU seconds without changing best_so_far.
            ctrl_curve = comp["curves"]["by_campaign"]["expa-s0-ctrl"]
            failed_pt = next(p for p in ctrl_curve if not p["valid"])
            self.assertEqual(failed_pt["trial_gpu_s"], 8.0)
            self.assertGreater(failed_pt["cumulative_gpu_s"], 20.0)

            out = write_comparison(comp, Path(tmp) / "out", generate_figures=True)
            self.assertTrue(Path(out["comparison_path"]).is_file())
            self.assertTrue(Path(out["manifest_path"]).is_file())
            self.assertTrue(Path(out["report_path"]).is_file())
            self.assertIsNotNone(load_comparison(Path(tmp) / "out"))
            self.assertIn("文件 SHA-256 清单", out["markdown"])

            # Check single-campaign report includes per-attempt citations, reorder log, and irreversible preview.
            treat_report = (root / "expa-s0-treat" / "report" / "report.md").read_text(encoding="utf-8")
            for needle in ("逐轮反馈改序记录", "逐次尝试判定与证据引用", "不可逆操作待确认与影响范围", "预检拒绝的候选", "pa-001"):
                self.assertIn(needle, treat_report)
            self.assertIn("delete_or_overwrite", render_irreversible_impact({"id": "pa-1", "category": "delete_or_overwrite"}))

            # Verify honest caveats when feedback did NOT reorder, confirmation is incomplete, and diff is within noise.
            self._write_mock_campaign(root, "caveat-ctrl", arm="control", kind="feedback_ablation",
                                      strategy="candidate_list", confirm_scores={101: 0.05, 102: 0.05, 103: 0.05},
                                      baseline_scores={1: 0.02, 2: 0.08}, incomplete_confirm=True)
            self._write_mock_campaign(root, "caveat-treat", arm="treatment", kind="feedback_ablation",
                                      strategy="candidate_list", confirm_scores={101: 0.049, 102: 0.049, 103: 0.049},
                                      baseline_scores={1: 0.02, 2: 0.08}, reorders=[], incomplete_confirm=True)
            comp2 = compare_campaigns(root, {
                "group_id": "caveat-test", "kind": "feedback_ablation",
                "pairs": [{"search_seed": 0, "control": "caveat-ctrl", "treatment": "caveat-treat"}],
            })
            joined_caveats = "\n".join(comp2["summary"]["caveats"])
            self.assertIn("未改变候选顺序", joined_caveats)
            self.assertIn("确认运行不完整", joined_caveats)
            self.assertIsNone(comp2["summary"]["within_baseline_noise"])
            self.assertIsNone(comp2["summary"]["diff_mean"])
            self.assertEqual(comp2["summary"]["paired_diffs"], [])


    def test_shared_confirmation_seeds_and_experience_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = {"group_id": "reviewed-pair", "kind": "search_ablation", "pairs": [
                {"search_seed": 0, "control": "score-ctrl", "treatment": "score-treat"}]}
            for arm, cid, scores in (("control", "score-ctrl", [0.2, 0.3, 0.4]),
                                     ("treatment", "score-treat", [0.1, 0.2, 0.3])):
                seeds = [101, 102, 103]
                self._write_mock_campaign(root, cid, arm=arm, kind="search_ablation",
                                          strategy="tpe" if arm == "treatment" else "random_search",
                                          confirm_scores=dict(zip(seeds, scores)), baseline_scores={1: 0.3, 2: 0.4})
                store = CampaignStore(root, cid)
                all_scores = {}
                for trial in store.trials():
                    seed = trial["params"]["seed"]
                    if trial["params"]["lr"] == 0.0003:
                        all_scores[trial["trial_id"]] = scores[seeds.index(seed)] if seed in seeds else 10.0
                store.update_state(lambda state: state.update(test_evaluation={
                    "groups": {"best": {"angle_mae": all_scores, "mean": 9.9}}}))
            comparison = compare_campaigns(root, manifest)
            test_scores = comparison["pairs"][0]["test_evaluation"]
            self.assertEqual(test_scores["seeds"], [101, 102, 103])
            self.assertEqual(test_scores["n_pairs"], 3)
            self.assertAlmostEqual(test_scores["treatment_minus_control"], -0.1)

            for arm, seed in (("score-ctrl", "101"), ("score-treat", "103")):
                path = root / arm / "report" / "confirmation.json"
                conf = json.loads(path.read_text(encoding="utf-8"))
                conf["recommended"]["values"] = {seed: conf["recommended"]["values"][seed]}
                path.write_text(json.dumps(conf), encoding="utf-8")
            CampaignStore(root, "score-treat").update_state(
                lambda s: s["provenance"]["experience_snapshot"].update(initial_sha256="other-snapshot"))
            result = compare_campaigns(root, manifest)
            self.assertFalse(result["manifest"]["provenance_checks"]["all_consistent"])
            self.assertEqual(result["pairs"][0]["n_confirm_pairs"], 0)
            self.assertIsNone(result["summary"]["diff_mean"])
            self.assertFalse(result["summary"]["paired_diffs"])


class EndToEndPairedHarnessTest(unittest.TestCase):
    def test_random_search_and_tpe_paired_run_end_to_end_with_fake_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            h = Harness(Path(tmp), {"objective": {"lr_opt": -3.5}, "step_s": 0.005})
            try:
                plan = build_paired_experiment(
                    {
                        "kind": "search_ablation",
                        "group_id": "e2e-expb",
                        "mode": "dev",
                        "search_seeds": [0],
                        "baseline_seeds": [1, 2],
                        "confirm_seeds": [101, 102],
                        "search_trial_budget": 4,
                        "warm_start_count": 2,
                        "trial_timeout_s": 60.0,
                        "wall_time_s": 600.0,
                        "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10},
                        "online": {"hang_timeout_s": 10, "window_steps": 2, "divergence_windows": 3},
                    },
                    h.repo,
                )
                for item in plan["campaigns"]:
                    cid = item["campaign_id"]
                    h.service.create_campaign(item["spec"])
                    h.service.start_campaign(cid)
                    done = h.wait(cid, timeout=180)
                    self.assertEqual(done["status"], "completed", (cid, done.get("stop_reason")))

                comp = compare_campaigns(h.tmp / "autopilot", plan["manifest"], repo_root=h.repo)
                self.assertEqual(comp["summary"]["n_complete_pairs"], 1)
                self.assertIsNotNone(comp["pairs"][0]["paired_diff"])
                # Verify first 2 explore trials (shared_warm_start) had identical (lr, batch) across arms!
                ctrl_exp = [t for t in h.service.trials(plan["manifest"]["pairs"][0]["control"]) if t["phase"] == "explore"]
                treat_exp = [t for t in h.service.trials(plan["manifest"]["pairs"][0]["treatment"]) if t["phase"] == "explore"]
                self.assertEqual(len(ctrl_exp), 4)
                self.assertEqual(len(treat_exp), 4)
                self.assertEqual(
                    [(t["params"]["lr"], t["params"]["batch"]) for t in ctrl_exp[:2]],
                    [(t["params"]["lr"], t["params"]["batch"]) for t in treat_exp[:2]],
                )
            finally:
                h.close()

    def test_experiment_a_feedback_reordering_vs_frozen_control_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Make lr near 3e-4 clearly beat baseline (lr=1e-3), so once treatment sees a good explore trial
            # it reorders remaining unrun configs from the identical frozen pool toward the log-LR neighborhood!
            h = Harness(Path(tmp), {"objective": {"lr_opt": -3.5, "batch": {"2": -0.02}}, "step_s": 0.005})
            try:
                plan = build_paired_experiment(
                    {
                        "kind": "feedback_ablation",
                        "group_id": "e2e-expa",
                        "mode": "dev",
                        "search_seeds": [0],
                        "baseline_seeds": [1, 2],
                        "confirm_seeds": [101, 102],
                        "search_trial_budget": 5,
                        "trial_timeout_s": 60.0,
                        "wall_time_s": 600.0,
                        "fixed": {"max_samples": 40, "epochs": 1, "val_size": 10},
                        "online": {"hang_timeout_s": 10, "window_steps": 2, "divergence_windows": 3},
                    },
                    h.repo,
                )
                for item in plan["campaigns"]:
                    cid = item["campaign_id"]
                    h.service.create_campaign(item["spec"])
                    h.service.start_campaign(cid)
                    done = h.wait(cid, timeout=180)
                    self.assertEqual(done["status"], "completed", (cid, done.get("stop_reason")))

                ctrl_cid = plan["manifest"]["pairs"][0]["control"]
                treat_cid = plan["manifest"]["pairs"][0]["treatment"]
                ctrl_doc = h.service.get_campaign(ctrl_cid)
                treat_doc = h.service.get_campaign(treat_cid)

                pool = ctrl_doc["spec"]["experiment"]["candidate_pool"]
                self.assertEqual(len(pool), 62)
                self.assertEqual(pool, treat_doc["spec"]["experiment"]["candidate_pool"])

                # Control must execute strictly the first 5 entries of the frozen pool with 0 reorders.
                ctrl_exp = [t for t in h.service.trials(ctrl_cid) if t["phase"] == "explore"]
                treat_exp = [t for t in h.service.trials(treat_cid) if t["phase"] == "explore"]
                self.assertEqual(len(ctrl_exp), 5)
                self.assertEqual(len(treat_exp), 5)
                self.assertEqual(
                    [{"lr": t["params"]["lr"], "batch": t["params"]["batch"]} for t in ctrl_exp],
                    pool[:5],
                    "control must strictly follow frozen initial pool order",
                )
                # Every treatment candidate must come from the same frozen pool, and feedback must reorder at least once.
                for t in treat_exp:
                    self.assertIn({"lr": t["params"]["lr"], "batch": t["params"]["batch"]}, pool)
                self.assertEqual(ctrl_doc["state"].get("feedback_reorders") or [], [])
                treat_reorders = treat_doc["state"].get("feedback_reorders") or []
                self.assertTrue(any(r.get("reordered") for r in treat_reorders), treat_reorders)
                self.assertTrue(h.service.events(treat_cid, kinds=("feedback_reorder",)))

                # Isolated experience store per arm.
                self.assertTrue((h.tmp / "autopilot" / ctrl_cid / "knowledge.jsonl").is_file())
                self.assertTrue((h.tmp / "autopilot" / treat_cid / "knowledge.jsonl").is_file())

                comp = compare_campaigns(h.tmp / "autopilot", plan["manifest"], repo_root=h.repo)
                self.assertEqual(comp["summary"]["n_complete_pairs"], 1)
                self.assertTrue(comp["summary"]["feedback_changed_order"])
                self.assertGreaterEqual(comp["summary"]["feedback_total_reorders"], 1)
                written = write_comparison(comp, Path(tmp) / "expa-report", generate_figures=True)
                self.assertTrue(Path(written["report_path"]).is_file())
                self.assertTrue(Path(written["figure_path"]).is_file())
            finally:
                h.close()


if __name__ == "__main__":
    unittest.main()
