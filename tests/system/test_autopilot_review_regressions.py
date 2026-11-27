"""Regression coverage for durable training, queue ownership, and frozen experiment protocols."""

import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from apps.autopilot import actions
from apps.autopilot.files import read_json
from apps.autopilot.service import CampaignError
from apps.autopilot.spec import build_paired_experiment
from apps.console.jobs import JobManager
from scripts.run_autopilot_ablation import _run_service_campaigns
from tests.system.harness import FAKE_MODULE, ROOT, Harness, wait_for


class InterruptedWrite(Exception):
    pass


class RecoveryContractsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.h = Harness(Path(self.tmp.name))
        self.addCleanup(self.h.close)

    def test_completed_attempt_is_settled_once_after_crash(self):
        svc = self.h.service
        cid = "interrupted-settlement"
        svc.create_campaign(self.h.spec(campaign_id=cid, baseline={"seeds": [1]}, budget={"max_trials": 1}))
        store = svc.store(cid)
        store.update_state(lambda s: s.update(status="running", started_unix_s=time.time()))
        with mock.patch.object(store, "save_attempt_verdict", side_effect=InterruptedWrite):
            with self.assertRaises(InterruptedWrite):
                svc._drive(store)
        self.assertEqual(store.trials()[0]["attempts"][0]["status"], "succeeded")
        svc = self.h.restart()
        self.assertEqual(self.h.wait(cid)["status"], "completed")
        store = svc.store(cid)
        trial, = store.trials()
        self.assertEqual(len(trial["attempts"]), 1)
        self.assertEqual(trial["verdict"]["status"], "valid")
        self.assertEqual(trial["counters"]["judgment_rounds"], 1)
        for kind in ("dispatch", "attempt_verdict", "verdict"):
            self.assertEqual(len(store.events(kinds=(kind,))), 1, kind)
        self.assertFalse(any(e.get("title") == "恢复未写回派发记录出错" for e in store.events()))

    def test_rollback_decision_survives_restart_before_dispatch(self):
        self.h.set_scenario({"rules": [{"when": {"lr": 0.004}, "behavior": "nan"}]})
        svc = self.h.service
        cid = "interrupted-rollback"
        svc.create_campaign(self.h.spec(campaign_id=cid, baseline={"seeds": [1]},
                            space={"lr": [0.001, 0.004], "batch": [2]}, strategy={"max_candidates": 1},
                            rollback={"enabled": True, "state_every": 1}))
        store = svc.store(cid)
        store.update_state(lambda s: s.update(status="running", started_unix_s=time.time()))
        start = svc._start_attempt_via_action

        def cut(st, trial, attempt_no, **kwargs):
            if kwargs["next_attempt"]["cause"] == "rollback":
                raise InterruptedWrite
            return start(st, trial, attempt_no, **kwargs)

        with mock.patch.object(svc, "_start_attempt_via_action", side_effect=cut):
            with self.assertRaises(InterruptedWrite):
                svc._drive(store)
        self.h.restart()
        self.assertEqual(self.h.wait(cid)["status"], "completed")
        trial = next(t for t in store.trials() if t["params"]["lr"] == 0.004)
        self.assertEqual([a["cause"] for a in trial["attempts"]], ["first", "rollback"])
        self.assertEqual(trial["attempts"][1]["overrides"]["lr"], 0.002)
        self.assertEqual(trial["counters"]["recovery_attempts"], 1)
        self.assertEqual(len(trial["rollbacks"]), 1)
        self.assertEqual(len(store.events(kinds=("rollback",))), 1)

    def test_rejection_from_training_action_never_dispatches(self):
        svc = self.h.service
        cid = "split-changed"
        svc.create_campaign(self.h.spec(campaign_id=cid))
        tid = svc.submit_trials(cid, [{"delta": {"lr": 0.001, "batch": 2}}], source="user")[0]["trial_id"]
        st = svc.store(cid)
        trial = st.load_trial(tid)
        trial["resolved_args"]["split_file"] = str(st.dir / "old-split.json")
        st.save_trial(trial)
        with mock.patch.object(svc.jobs, "submit") as submit:
            svc._run_trial(st, trial)
        submit.assert_not_called()
        saved = st.load_trial(tid)
        self.assertEqual(saved["status"], "skipped")
        self.assertIn("split_file", saved["skip_reason"])
        self.assertEqual(saved["attempts"], [])

    def test_every_retry_uses_remaining_phase_time(self):
        for used, expected in ((9.0, [10., 1.]), (10.0, [10.])):
            with self.subTest(used=used):
                svc = self.h.service
                group = f"retry-budget-{int(used)}"
                plan = build_paired_experiment({
                    "kind": "feedback_ablation", "group_id": group, "search_seeds": [0],
                    "baseline_seeds": [1], "confirm_seeds": [3], "search_trial_budget": 1,
                    "search_seconds_budget": 10, "confirm_seconds_budget": 30, "trial_timeout_s": 30,
                    "wall_time_s": 120, "fixed": {"max_samples": 40, "val_size": 8, "test_size": 0, "epochs": 1},
                }, self.h.repo)
                spec = plan["campaigns"][0]["spec"]
                cid = svc.create_campaign(spec)["campaign_id"]
                caps = []
                wait = svc.executor.wait

                def finish(st, trial, attempt, wait_spec, *, wait=wait, caps=caps, used=used, **kwargs):
                    out = wait(st, trial, attempt, wait_spec, **kwargs)
                    if trial["phase"] == "explore":
                        caps.append(wait_spec["budget"]["trial_timeout_s"])
                        if len(caps) == 1:
                            out.update(status="failed", failure={"kind": "crash", "message": "temporary"}, run_s=used)
                            st.save_trial(trial)
                    return out

                with mock.patch.object(svc.executor, "wait", side_effect=finish):
                    svc.start_campaign(cid)
                    self.assertEqual(self.h.wait(cid)["status"], "completed")
                self.assertEqual(caps, expected)

    def test_requested_reproduction_runs_once_and_has_no_search_rank(self):
        cid = "verify-repeat"
        c = self.h.run(campaign_id=cid, experiment={"reproduction_repeats": 1}, budget={"max_trials": 22})
        self.assertEqual(c["status"], "completed")
        records = self.h.service.trials(cid)
        rpt, = [t for t in records if t["phase"] == "reproduction"]
        orig = next(t for t in records if t["trial_id"] == rpt["source_trial_id"])
        self.assertEqual(rpt["params"], orig["params"])
        self.assertEqual(rpt["repeat_index"], 1)
        self.assertEqual(rpt["verdict"]["status"], "valid")
        self.assertIsNone(rpt["rank"])

    def test_paired_queue_recovers_pause_and_respects_stop(self):
        for stop in (False, True):
            with self.subTest(stop=stop):
                svc = self.h.service
                gid = "paired-stop" if stop else "paired-resume"
                ids = [gid + "-control", gid + "-treatment"]
                for cid in ids:
                    svc.create_campaign(self.h.spec(campaign_id=cid, baseline={"seeds": [1]}, budget={"max_trials": 2}))
                svc.start_paired_sequence(gid, ids)
                svc.pause_campaign(ids[0])
                self.h.wait(ids[0], statuses=("paused",))
                svc = self.h.restart()
                self.assertEqual(svc.get_campaign(ids[0])["status"], "paused")
                self.assertEqual(svc.get_campaign(ids[1])["status"], "draft")
                if stop:
                    svc.stop_campaign(ids[0])
                else:
                    svc.start_campaign(ids[0])
                    self.assertEqual(self.h.wait(ids[1])["status"], "completed")
                sequence = svc.root / "comparisons" / gid / "sequence.json"
                terminal = "stopped" if stop else "completed"
                self.assertTrue(wait_for(lambda path=sequence, status=terminal: read_json(path)["status"] == status))
                if stop:
                    self.assertEqual(svc.get_campaign(ids[1])["status"], "draft")

    def test_cli_reuses_only_the_original_protocol(self):
        cid = "cli-reuse"
        snapshot = self.h.tmp / "frozen-knowledge.jsonl"
        snapshot.write_bytes(b"")
        self.h.run(campaign_id=cid, fixed={"epochs": 1}, budget={"max_trials": 1},
                   experiment={"experience_snapshot": str(snapshot)})
        store = self.h.service.store(cid)
        old = store.load()["spec"]
        self.h.service.shutdown()
        self.h.jobs.shutdown()
        opts = dict(repo_root=self.h.repo, autopilot_root=self.h.tmp / "autopilot",
                    console_root=self.h.tmp / "console", module=FAKE_MODULE, poll_s=.05,
                    img_digest=None, snap_meta=None, per_campaign_timeout_s=10)
        original = store.campaign_path.read_bytes()
        self.assertEqual(_run_service_campaigns([old], **opts)[0]["status"], "completed")
        changed = {**old, "fixed": {**old["fixed"], "epochs": 9}}
        with self.assertRaisesRegex(ValueError, "协议"):
            _run_service_campaigns([changed], **opts)
        snapshot.write_bytes(b"\n")
        with self.assertRaisesRegex(ValueError, "快照"):
            _run_service_campaigns([old], **opts)
        snapshot.write_bytes(b"")
        image = next((self.h.repo / "mycar/data/images").glob("*.jpg"))
        image.write_bytes(image.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "图像内容"):
            _run_service_campaigns([old], **opts)
        self.assertEqual(store.campaign_path.read_bytes(), original)
        store.update_state(lambda s: s.update(status="stopped"))
        with self.assertRaisesRegex(ValueError, "停止或失败"):
            _run_service_campaigns([old], **opts)

    def test_cleanup_uses_displayed_paths_and_retention_is_strict(self):
        svc = self.h.service
        for invalid in ("keep_all_typo", {"confirmed_by_operator": "false"}, {"cleanup_temp_states": 0}):
            with self.subTest(policy=invalid), self.assertRaises(CampaignError):
                svc.create_campaign({**self.h.spec(campaign_id="bad-policy"), "retention": invalid})
        cid = svc.create_campaign({**self.h.spec(campaign_id="cleanup-review"), "retention": "keep_all"})["campaign_id"]
        store = svc.store(cid)
        target = store.attempt_dir("t001", 1) / "checkpoints" / "temporary"
        target.parent.mkdir(parents=True)
        target.touch()
        req = svc.request_irreversible_operation(cid, operation="cleanup_checkpoints", category="delete_or_overwrite",
                         targets=[str(target)], payload={"target_kind": "checkpoints"})
        self.assertEqual(req["approved_deletion_paths"], req["impact_preview"]["affected_files"])
        with mock.patch.object(actions, "remove_deletion_targets", wraps=actions.remove_deletion_targets) as remove:
            svc.resolve_pending(cid, req["id"], confirm=True)
        self.assertEqual([t["path"] for t in remove.call_args.args[0]], [str(target.resolve())])
        self.assertFalse(target.exists())


class QueueOwnershipTest(unittest.TestCase):
    def test_second_process_refuses_queue_and_crash_releases_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = JobManager(root, root)
            code = (
                "import os,sys\nfrom pathlib import Path\nfrom apps.console.jobs import JobManager\n"
                "p=Path(sys.argv[1])\ntry: manager=JobManager(p,p)\n"
                "except RuntimeError: sys.exit(3)\nos._exit(0)"
            )
            cmd = [sys.executable, "-c", code, tmp]
            try:
                self.assertEqual(subprocess.run(cmd, cwd=ROOT, timeout=15).returncode, 3)
            finally:
                mgr.shutdown()
            self.assertEqual(subprocess.run(cmd, cwd=ROOT, timeout=15).returncode, 0)
            new_owner = JobManager(root, root)
            new_owner.shutdown()
