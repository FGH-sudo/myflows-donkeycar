"""Console routes of AutoPilot (spec §9 + reflection / paired ablation extensions) over a real app."""

import hashlib
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from apps.console.server import REPO_ROOT, create_app
from tests.system.harness import FAKE_MODULE, Harness, wait_for


class _Sampler:
    backend_name = "fake"
    driver_version = None
    errors = []

    def sample(self):
        return {"backend": "fake", "unix_s": time.time(), "monotonic_s": time.perf_counter(), "gpus": []}

    def close(self):
        pass


class AutoPilotApiTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.h = Harness(Path(self._tmp.name), {"data_bound": True, "objective": {"lr_opt": -3.5}}, start=False)
        self.app = create_app(repo_root=self.h.repo, console_root=self.h.tmp / "console", sampler=_Sampler(),
                              web_dist=self.h.tmp / "no-dist", autopilot_root=self.h.tmp / "autopilot",
                              train_module=FAKE_MODULE, enable_dsh=False)
        self.app.state.autopilot.executor.poll_s = 0.05
        self.app.state.jobs.poll_interval_s = 0.05
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.h.close()
        self._tmp.cleanup()

    def test_create_run_inspect_and_report(self):
        c = self.client
        defaults = c.get("/api/autopilot/defaults").json()
        self.assertEqual(defaults["spec"]["baseline"]["lr"], 0.001)
        self.assertFalse(defaults["specialists"]["transfer"]["available"])
        bad = c.post("/api/autopilot/campaigns", json={"space": {"lr": [0.1], "batch": [2], "dropout": [0.1]}})
        self.assertEqual(bad.status_code, 422)
        spec = self.h.spec(campaign_id="api-campaign")
        created = c.post("/api/autopilot/campaigns", json=spec).json()
        self.assertEqual((created["status"], created["phase"]), ("draft", "baseline"))
        self.assertEqual(c.post("/api/autopilot/campaigns", json=spec).status_code, 409)
        patched = c.patch("/api/autopilot/campaigns/api-campaign", json={"title": "接口测试"}).json()
        self.assertEqual(patched["title"], "接口测试")
        pending = c.get("/api/autopilot/campaigns/api-campaign/pending").json()
        self.assertEqual(pending, [])
        self.assertEqual(c.post("/api/autopilot/campaigns/api-campaign/start").json()["status"], "running")
        self.assertEqual(c.patch("/api/autopilot/campaigns/api-campaign", json={"title": "x"}).status_code, 409)
        done = wait_for(lambda: c.get("/api/autopilot/campaigns/api-campaign").json()["status"] == "completed",
                        timeout=120)
        self.assertTrue(done)
        listing = c.get("/api/autopilot/campaigns").json()
        self.assertEqual(listing[0]["campaign_id"], "api-campaign")
        self.assertIsNotNone(listing[0]["best"])
        trials = c.get("/api/autopilot/campaigns/api-campaign/trials").json()
        self.assertTrue(all(t["verdict"]["status"] == "valid" for t in trials))
        self.assertTrue(any(t["rank"] == 1 for t in trials))
        findings = c.get("/api/autopilot/campaigns/api-campaign/findings").json()
        self.assertEqual(findings["chains"][0]["decision"], "adopted")
        report = c.get("/api/autopilot/campaigns/api-campaign/report").json()
        self.assertIn("诊断链", report["markdown"])
        self.assertIn("objective.png", report["figures"])
        figure = c.get("/api/autopilot/campaigns/api-campaign/report/figures/objective.png")
        self.assertEqual(figure.headers["content-type"], "image/png")
        self.assertEqual(c.get("/api/autopilot/campaigns/api-campaign/report/figures/..%2Fcampaign.json").status_code,
                         404)
        events = c.get("/api/autopilot/campaigns/api-campaign/events", params={"kinds": "verdict"}).json()
        self.assertEqual(len(events), len(trials))
        with c.stream("GET", "/api/autopilot/campaigns/api-campaign/stream") as response:
            body = "".join(response.iter_text())
        self.assertIn("event: summary", body)
        self.assertIn("event: end", body)
        # Trials are ordinary console jobs: the run list shows them.
        runs = c.get("/api/runs", params={"source": "console"}).json()
        self.assertGreaterEqual(len(runs), len(trials))
        self.assertTrue(any("AutoPilot" in r["label"] for r in runs))

    def test_pending_routes_and_stop(self):
        c = self.client
        c.post("/api/autopilot/campaigns", json=self.h.spec(campaign_id="pending-campaign"))
        service = self.app.state.autopilot
        item = service.request_trials("pending-campaign", [{"delta": {"lr": 0.0003}}])
        listed = c.get("/api/autopilot/campaigns/pending-campaign/pending").json()
        self.assertEqual(listed[0]["status"], "pending_confirmation")
        rejected = c.post(f"/api/autopilot/campaigns/pending-campaign/pending/{item['id']}/reject").json()
        self.assertEqual(rejected["status"], "rejected")
        self.assertEqual(c.post(f"/api/autopilot/campaigns/pending-campaign/pending/{item['id']}/confirm").status_code,
                         409)
        self.assertEqual(c.post("/api/autopilot/campaigns/pending-campaign/pending/pa-999/confirm").status_code, 404)
        stopped = c.post("/api/autopilot/campaigns/pending-campaign/stop").json()
        self.assertEqual(stopped["status"], "stopped")
        self.assertEqual(c.post("/api/autopilot/campaigns/pending-campaign/start").status_code, 409)
        self.assertEqual(c.get("/api/autopilot/campaigns/missing").status_code, 404)
        status = c.get("/api/autopilot/dsh/status").json()
        self.assertFalse(status["llm_ready"])

    def test_ids_cannot_leave_the_autopilot_root_and_stray_folders_do_not_break_the_list(self):
        c = self.client
        root = self.h.tmp / "autopilot"
        outside = self.h.tmp / "console" / "campaign.json"
        outside.parent.mkdir(parents=True, exist_ok=True)
        outside.write_text('{"spec": {}, "state": {}}', encoding="utf-8")
        for cid in ("..%2Fconsole", "..%5Cconsole", "%2E%2E", "UPPER-case", "a", "x" * 65, "has.dot", "has%20space"):
            for route in ("", "/trials", "/findings", "/events", "/report", "/pending", "/report/figures/a.png"):
                response = c.get(f"/api/autopilot/campaigns/{cid}{route}")
                self.assertEqual(response.status_code, 404, (cid, route, response.text))
            # An encoded slash makes the path match no POST route at all (405 from the page fallback).
            self.assertIn(c.post(f"/api/autopilot/campaigns/{cid}/start").status_code, (404, 405), cid)
            self.assertEqual(c.get(f"/api/autopilot/campaigns/{cid}/stream").status_code, 404, cid)
        for cid in ("../escape", "Bad Id", "x" * 65, "a.b", 12, None if False else ["list"]):
            created = c.post("/api/autopilot/campaigns", json=self.h.spec(campaign_id=cid))
            self.assertEqual(created.status_code, 422, (cid, created.text))
        self.assertFalse((self.h.tmp / "escape").exists())
        for body in ({"llm": {"enabled": "yes"}}, {"rollback": {"enabled": 1}}, {"fixed": [1]}, {"mode": ["dev"]},
                     {"task": {"x": 1}}, {"specialists": [1]}, {"objective": {"metric": ["val_angle_mae"]}}):
            response = c.post("/api/autopilot/campaigns", json=self.h.spec(campaign_id="typed-values", **body))
            self.assertEqual(response.status_code, 422, (body, response.text))
        c.post("/api/autopilot/campaigns", json=self.h.spec(campaign_id="kept-campaign"))
        for name in ("Copied By Hand", "x" * 70):
            stray = root / name
            stray.mkdir()
            (stray / "campaign.json").write_text((root / "kept-campaign" / "campaign.json").read_text("utf-8"), "utf-8")
        listed = c.get("/api/autopilot/campaigns")
        self.assertEqual(listed.status_code, 200, listed.text)
        self.assertEqual([item["campaign_id"] for item in listed.json()], ["kept-campaign"])
        self.assertEqual(c.post("/api/autopilot/campaigns/kept-campaign/trials/..%5Cx/stop").status_code, 404)
        self.assertEqual(c.post("/api/autopilot/campaigns/kept-campaign/trials/t1x/stop").status_code, 404)

    def test_stream_emits_event_ids_and_honors_last_event_id(self):
        c = self.client
        c.post("/api/autopilot/campaigns", json=self.h.spec(campaign_id="stream-id-test"))
        store = self.app.state.autopilot.store("stream-id-test")
        e1 = store.event("note", title="first", text="n1")
        e2 = store.event("note", title="second", text="n2")
        e3 = store.event("note", title="third", text="n3")
        store.update_state(lambda s: s.update(status="stopped"))

        with c.stream("GET", "/api/autopilot/campaigns/stream-id-test/stream") as r1:
            body1 = "".join(r1.iter_text())
        self.assertIn(f"id: {e1['seq']}\nevent: event", body1)
        self.assertIn(f"id: {e3['seq']}\nevent: event", body1)

        with c.stream("GET", "/api/autopilot/campaigns/stream-id-test/stream",
                      headers={"Last-Event-ID": str(e2["seq"])}) as r2:
            body2 = "".join(r2.iter_text())
        self.assertNotIn('"first"', body2)
        self.assertNotIn('"second"', body2)
        self.assertIn('"third"', body2)

    def test_defaults_single_preview_and_paired_preview_are_dry_run(self):
        c = self.client
        defaults = c.get("/api/autopilot/defaults").json()
        self.assertIn("random_search", defaults["strategies"])
        self.assertIn("keep_baseline_and_top_k", defaults["retention_presets"])
        self.assertIn("require_confirmation", defaults["retention_presets"])
        self.assertEqual(
            set(defaults["irreversible_categories"].keys()),
            {"delete_or_overwrite", "expand_quota_or_gpu", "change_objective_or_metric", "modify_split_or_test"},
        )

        # Single campaign dry-run preview with random_search & retention policy
        single_spec = self.h.spec(
            campaign_id="preview-rand-only",
            strategy={"name": "random_search", "max_candidates": 4, "seed": 7},
            retention="require_confirmation",
        )
        prev = c.post("/api/autopilot/campaigns/preview", json=single_spec)
        self.assertEqual(prev.status_code, 200, prev.text)
        pdata = prev.json()
        self.assertEqual(pdata["search_space"]["strategy"], "random_search")
        self.assertFalse(pdata["retention"]["confirmed_by_operator"])
        self.assertFalse((self.h.tmp / "autopilot" / "preview-rand-only").exists())

        # Experiment A preview (feedback ablation: 21x3-1 = 62 pool)
        exp_a = c.post(
            "/api/autopilot/experiments/preview",
            json={
                "kind": "feedback_ablation",
                "group_id": "exp-a-preview",
                "mode": "dev",
                "search_seeds": [0, 1, 2],
                "baseline_seeds": [1, 2],
                "confirm_seeds": [101, 102],
                "search_trial_budget": 6,
                "fixed": {"max_samples": 40, "val_size": 8, "epochs": 1, "device": "cpu", "conv_backend": "numpy"},
            },
        )
        self.assertEqual(exp_a.status_code, 200, exp_a.text)
        a_data = exp_a.json()
        self.assertEqual(a_data["search_space"]["pool_size"], 62)
        self.assertIn("反馈", a_data["varying_factor"])
        self.assertEqual(a_data["phase_budget"]["baseline_trials"], 2)
        self.assertEqual(a_data["phase_budget"]["search_trial_budget"], 6)
        self.assertEqual(a_data["phase_budget"]["confirm_trial_budget"], 4)
        self.assertEqual(a_data["execution_order"][0]["arm_order"], ["control", "treatment"])
        self.assertEqual(a_data["execution_order"][1]["arm_order"], ["treatment", "control"])
        self.assertEqual(len(a_data["campaigns"]), 6)
        self.assertFalse((self.h.tmp / "autopilot" / "comparisons" / "exp-a-preview").exists())

        # Experiment B preview (TPE vs random_search, formal 3 + 40 + 6 = 49 trial split)
        exp_b = c.post(
            "/api/autopilot/experiments/preview",
            json={
                "kind": "search_ablation",
                "group_id": "exp-b-preview",
                "mode": "formal",
                "search_seeds": [0, 1],
                "baseline_seeds": [1, 2, 3],
                "confirm_seeds": [101, 102, 103],
                "search_trial_budget": 40,
                "warm_start_count": 3,
                "fixed": {
                    "max_samples": 40,
                    "val_size": 8,
                    "test_size": 4,
                    "split_kind": "time_block",
                    "block_size": 4,
                    "epochs": 1,
                    "device": "cpu",
                    "conv_backend": "numpy",
                },
            },
        )
        self.assertEqual(exp_b.status_code, 200, exp_b.text)
        b_data = exp_b.json()
        self.assertEqual(b_data["phase_budget"]["total_max_trials"], 49)
        self.assertEqual(b_data["search_space"]["warm_start_count"], 3)
        self.assertIn("TPE", b_data["varying_factor"])
        self.assertEqual(c.get("/api/autopilot/campaigns").json(), [])

    def test_paired_creation_execution_comparison_and_manifest_hashes(self):
        c = self.client
        created = c.post(
            "/api/autopilot/experiments/paired",
            json={
                "kind": "search_ablation",
                "group_id": "pair-b-api",
                "mode": "dev",
                "search_seeds": [0],
                "baseline_seeds": [1],
                "screen_seed": 1,
                "confirm_seeds": [101],
                "search_trial_budget": 2,
                "warm_start_count": 1,
                "trial_timeout_s": 60,
                "fixed": {"max_samples": 40, "val_size": 8, "epochs": 1, "device": "cpu", "conv_backend": "numpy"},
                "retention": "keep_all",
                "auto_start": True,
            },
        )
        self.assertEqual(created.status_code, 200, created.text)
        cdata = created.json()
        self.assertEqual(cdata["group_id"], "pair-b-api")
        self.assertEqual(len(cdata["campaigns"]), 2)
        ordered_cids = cdata["execution_queue"]
        self.assertEqual(len(ordered_cids), 2)
        # Only the first arm starts immediately; remaining arms advance serially in rotated order.
        self.assertEqual(cdata["started_campaign_ids"], [ordered_cids[0]])
        self.assertEqual(cdata["queued_campaign_ids"], ordered_cids[1:])

        # Re-creating the same paired group returns 409 cleanly.
        dup = c.post(
            "/api/autopilot/experiments/paired",
            json={
                "kind": "search_ablation",
                "group_id": "pair-b-api",
                "mode": "dev",
                "search_seeds": [0],
                "baseline_seeds": [1],
                "confirm_seeds": [101],
                "search_trial_budget": 2,
                "warm_start_count": 1,
                "fixed": {"max_samples": 40, "val_size": 8, "epochs": 1, "device": "cpu", "conv_backend": "numpy"},
            },
        )
        self.assertEqual(dup.status_code, 409)

        # Wait for both arms to finish and verify strict serial non-overlapping rotated execution.
        for cid in ordered_cids:
            ok = wait_for(
                lambda cid=cid: c.get(f"/api/autopilot/campaigns/{cid}").json()["status"] == "completed",
                timeout=120,
            )
            self.assertTrue(ok, cid)
        first_detail = c.get(f"/api/autopilot/campaigns/{ordered_cids[0]}").json()
        second_detail = c.get(f"/api/autopilot/campaigns/{ordered_cids[1]}").json()
        self.assertIsNotNone(first_detail["finished_unix_s"])
        self.assertIsNotNone(second_detail["started_unix_s"])
        self.assertGreaterEqual(
            second_detail["started_unix_s"],
            first_detail["finished_unix_s"],
            "second arm must start only after the first arm completes (no concurrent trial interleaving)",
        )

        # Comparison listing & live calculation
        listed = c.get("/api/autopilot/comparisons").json()
        self.assertEqual([item["group_id"] for item in listed], ["pair-b-api"])

        comp = c.get("/api/autopilot/comparisons/pair-b-api").json()
        self.assertEqual(comp["group_id"], "pair-b-api")
        self.assertEqual(len(comp["pairs"]), 1)
        self.assertIn("by_arm", comp["curves"])
        self.assertIn("control", comp["curves"]["by_arm"])
        self.assertIn("treatment", comp["curves"]["by_arm"])
        self.assertTrue(comp["manifest"]["file_hashes"])
        self.assertIn("markdown", comp)

        # Persist comparison report + figure via /comparisons/evaluate
        saved = c.post(
            "/api/autopilot/comparisons/evaluate",
            json={**comp["manifest"], "title": comp["title"], "save": True},
        )
        self.assertEqual(saved.status_code, 200, saved.text)
        sdata = saved.json()
        self.assertTrue(sdata["saved_paths"]["report_path"])
        if sdata["figures"]:
            fig = c.get(f"/api/autopilot/comparisons/pair-b-api/figures/{sdata['figures'][0]}")
            self.assertEqual(fig.status_code, 200)
            self.assertEqual(fig.headers["content-type"], "image/png")

        # Invalid group IDs and figure traversal are rejected.
        for bad in ("..%2Fescape", "UPPER", "has.dot", "missing-group"):
            self.assertEqual(c.get(f"/api/autopilot/comparisons/{bad}").status_code, 404, bad)
        self.assertEqual(c.get("/api/autopilot/comparisons/pair-b-api/figures/..%2Fmanifest.json").status_code, 404)

    def test_irreversible_confirm_creates_linked_campaign_and_reject_leaves_clean(self):
        c = self.client
        spec = self.h.spec(
            campaign_id="irrev-parent",
            budget={"max_trials": 4, "trial_timeout_s": 60, "wall_time_s": 600, "max_retries": 0},
        )
        c.post("/api/autopilot/campaigns", json=spec)
        c.post("/api/autopilot/campaigns/irrev-parent/start")
        self.assertTrue(
            wait_for(lambda: c.get("/api/autopilot/campaigns/irrev-parent").json()["status"] == "completed", timeout=120)
        )

        # 1. Request objective change on started campaign -> approve -> creates linked campaign
        req = c.post(
            "/api/autopilot/campaigns/irrev-parent/irreversible",
            json={
                "operation": "change_objective_or_metric",
                "category": "change_objective_or_metric",
                "payload": {
                    "objective": {"metric": "val_loss", "direction": "minimize"},
                    "new_campaign_id": "irrev-linked-obj",
                    "reason": "改用 val_loss 复核",
                },
            },
        )
        self.assertEqual(req.status_code, 200, req.text)
        item = req.json()
        self.assertEqual(item["kind"], "irreversible_operation")
        self.assertTrue(item["creates_linked_campaign"])
        self.assertIn("summary", item["impact_preview"])
        self.assertIn("impact_markdown", item)

        pending_list = c.get("/api/autopilot/campaigns/irrev-parent/pending").json()
        self.assertEqual(len(pending_list), 1)
        self.assertEqual(pending_list[0]["id"], item["id"])

        confirmed = c.post(f"/api/autopilot/campaigns/irrev-parent/pending/{item['id']}/confirm")
        self.assertEqual(confirmed.status_code, 200, confirmed.text)
        cdata = confirmed.json()
        self.assertEqual(cdata["status"], "confirmed")
        self.assertEqual(cdata["linked_campaign_id"], "irrev-linked-obj")

        linked = c.get("/api/autopilot/campaigns/irrev-linked-obj").json()
        self.assertEqual(linked["objective"]["metric"], "val_loss")
        self.assertEqual(linked["lineage"]["parent_campaign_id"], "irrev-parent")
        # Original campaign remains untouched!
        orig = c.get("/api/autopilot/campaigns/irrev-parent").json()
        self.assertEqual(orig["objective"]["metric"], "val_angle_mae")

        # 2. Request split modification -> reject -> no linked campaign created
        req2 = c.post(
            "/api/autopilot/campaigns/irrev-parent/irreversible",
            json={
                "operation": "modify_split_or_test",
                "category": "modify_split_or_test",
                "payload": {"fixed": {"val_size": 12}, "new_campaign_id": "irrev-rejected-split"},
            },
        )
        self.assertEqual(req2.status_code, 200, req2.text)
        pid2 = req2.json()["id"]
        rej = c.post(f"/api/autopilot/campaigns/irrev-parent/pending/{pid2}/reject").json()
        self.assertEqual(rej["status"], "rejected")
        self.assertEqual(c.get("/api/autopilot/campaigns/irrev-rejected-split").status_code, 404)

        # 3. Expand quota -> confirm -> updates spec.budget
        req3 = c.post(
            "/api/autopilot/campaigns/irrev-parent/irreversible",
            json={
                "operation": "expand_quota_or_gpu",
                "category": "expand_quota_or_gpu",
                "payload": {"budget": {"max_trials": 9}},
            },
        )
        self.assertEqual(req3.status_code, 200, req3.text)
        pid3 = req3.json()["id"]
        conf3 = c.post(f"/api/autopilot/campaigns/irrev-parent/pending/{pid3}/confirm").json()
        self.assertEqual(conf3["status"], "confirmed")
        self.assertEqual(c.get("/api/autopilot/campaigns/irrev-parent").json()["budget"]["max_trials"], 9)

    def test_attempts_evidence_slice_stop_resume_and_regenerate_report(self):
        c = self.client
        spec = self.h.spec(
            campaign_id="trace-flow",
            budget={"max_trials": 4, "trial_timeout_s": 60, "wall_time_s": 600, "max_retries": 0},
        )
        c.post("/api/autopilot/campaigns", json=spec)
        # Pause/resume/stop lifecycle check on draft->running->paused->resume->completed
        c.post("/api/autopilot/campaigns/trace-flow/start")
        c.post("/api/autopilot/campaigns/trace-flow/pause")
        wait_for(
            lambda: c.get("/api/autopilot/campaigns/trace-flow").json()["status"] in ("paused", "completed"),
            timeout=60,
        )
        st = c.get("/api/autopilot/campaigns/trace-flow").json()["status"]
        if st == "paused":
            resumed = c.post("/api/autopilot/campaigns/trace-flow/resume")
            self.assertEqual(resumed.status_code, 200)
        self.assertTrue(
            wait_for(lambda: c.get("/api/autopilot/campaigns/trace-flow").json()["status"] == "completed", timeout=120)
        )

        trials_before = c.get("/api/autopilot/campaigns/trace-flow/trials").json()
        self.assertTrue(trials_before)
        tid = trials_before[0]["trial_id"]

        # Fetch attempt verdicts & enriched events
        trial_view = c.get(f"/api/autopilot/campaigns/trace-flow/trials/{tid}/attempts").json()
        self.assertEqual(trial_view["trial_id"], tid)
        self.assertGreaterEqual(len(trial_view["attempts"]), 1)
        a1 = c.get(f"/api/autopilot/campaigns/trace-flow/trials/{tid}/attempts/1").json()
        self.assertEqual(a1["run_id"], f"autopilot/trace-flow/{tid}/attempt-1")
        self.assertIn("checks", a1["verification"])

        # Raw evidence slice & path traversal rejection
        citations = a1["observation"]["citations"]
        self.assertTrue(citations)
        sl = c.post(
            "/api/autopilot/campaigns/trace-flow/evidence-slice",
            json={"evidence_ref": citations[0], "context_lines": 2},
        )
        self.assertEqual(sl.status_code, 200, sl.text)
        self.assertTrue(sl.json()["exists"])
        esc = c.post(
            "/api/autopilot/campaigns/trace-flow/evidence-slice",
            json={"evidence_ref": {"file": "../../console/secret.txt"}, "context_lines": 2},
        )
        self.assertEqual(esc.status_code, 404)

        enriched_events = c.get("/api/autopilot/campaigns/trace-flow/events", params={"enriched": "true"}).json()
        self.assertTrue(all("source" in e and "summary" in e for e in enriched_events))

        # Regenerate report preserves exact same trial & attempt records
        regen = c.post("/api/autopilot/campaigns/trace-flow/report")
        self.assertEqual(regen.status_code, 200, regen.text)
        trials_after = c.get("/api/autopilot/campaigns/trace-flow/trials").json()
        self.assertEqual([t["trial_id"] for t in trials_after], [t["trial_id"] for t in trials_before])
        a1_after = c.get(f"/api/autopilot/campaigns/trace-flow/trials/{tid}/attempts/1").json()
        self.assertEqual(a1_after["run_id"], a1["run_id"])
        self.assertEqual(c.get(f"/api/autopilot/campaigns/trace-flow/trials/{tid}/attempts/99").status_code, 404)
        self.assertEqual(c.get("/api/autopilot/campaigns/trace-flow/trials/..%2Fbad/attempts").status_code, 404)


class LegacyArchiveReplayApiTest(unittest.TestCase):
    """Read-only HTTP replay of the real historical ``e3-rollback-demo`` archive with SHA-256 invariance proof."""

    @staticmethod
    def _tree_hashes(root: Path) -> dict[str, str]:
        out = {}
        for p in sorted(root.rglob("*")):
            if p.is_file():
                out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
        return out

    def test_e3_rollback_demo_t003_replay_and_evidence_slice_never_mutates_disk(self):
        archive_dir = REPO_ROOT / "runs" / "autopilot" / "e3-rollback-demo"
        if not (archive_dir / "campaign.json").is_file():
            self.skipTest("historical e3-rollback-demo archive not present")
        before = self._tree_hashes(archive_dir)
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(
                repo_root=REPO_ROOT,
                console_root=Path(tmp) / "console",
                sampler=_Sampler(),
                start_background=False,
                web_dist=Path(tmp) / "no-dist",
                autopilot_root=REPO_ROOT / "runs" / "autopilot",
                enable_dsh=False,
            )
            try:
                with TestClient(app) as client:
                    replay_all = client.get("/api/autopilot/campaigns/e3-rollback-demo/replay")
                    self.assertEqual(replay_all.status_code, 200, replay_all.text)

                    t003 = client.get("/api/autopilot/campaigns/e3-rollback-demo/trials/t003/attempts")
                    self.assertEqual(t003.status_code, 200, t003.text)
                    data = t003.json()
                    self.assertEqual(data["provenance"], "replayed_by_current_rules")
                    self.assertEqual(len(data["attempts"]), 2)

                    a1, a2 = data["attempts"]
                    # Attempt 1: step 30 detection, anomaly start step 1, exit_code 0, rollback to step 0, LR 5.0 -> 0.5
                    self.assertEqual(a1["provenance"], "replayed_by_current_rules")
                    self.assertEqual(a1["field_provenance"]["observation"], "historical_record")
                    self.assertEqual(a1["field_provenance"]["inference"], "replayed_by_current_rules")
                    self.assertEqual(a1["stop"]["step"], 30)
                    self.assertEqual(a1["stop"]["since_step"], 1)
                    self.assertEqual(a1["stop"]["exit_code"], 0)
                    self.assertEqual(a1["inference"]["detection_step"], 30)
                    self.assertEqual(a1["inference"]["anomaly_start_step"], 1)
                    self.assertEqual(a1["decision"]["verdict"], "fail")
                    self.assertEqual(a1["rollback_target"]["target_step"], 0)
                    self.assertEqual(a1["rollback_target"]["param_changes"]["lr"], {"before": 5.0, "after": 0.5})
                    self.assertIsNone(a1["metrics"]["val_angle_mae"]["value"])
                    self.assertTrue(any(u["field"] == "metrics.val_angle_mae" for u in a1["unknowns"]))

                    # Attempt 2: effective LR 0.5, pass, ranking_eligible
                    self.assertEqual(a2["config"]["effective_params"]["lr"], 0.5)
                    self.assertEqual(a2["decision"]["verdict"], "pass")
                    self.assertTrue(a2["verification"]["ranking_eligible"])
                    self.assertIsNotNone(a2["metrics"]["val_angle_mae"]["value"])

                    # Clickable raw evidence slice on step 30
                    rule_refs = a1["inference"]["triggered_rules"][0]["evidence_refs"]
                    sl = client.post(
                        "/api/autopilot/campaigns/e3-rollback-demo/evidence-slice",
                        json={"evidence_ref": rule_refs[0], "context_lines": 1},
                    )
                    self.assertEqual(sl.status_code, 200, sl.text)
                    sdata = sl.json()
                    self.assertTrue(sdata["exists"])
                    self.assertEqual(sdata["line"], 30)
                    self.assertTrue(any(row["line_no"] == 30 and row["highlighted"] for row in sdata["lines"]))

                    # Enriched events endpoint
                    ev = client.get("/api/autopilot/campaigns/e3-rollback-demo/events", params={"enriched": "true"})
                    self.assertEqual(ev.status_code, 200)
                    self.assertTrue(any(row.get("evidence_ref") for row in ev.json()))
            finally:
                app.state.jobs.shutdown()

        after = self._tree_hashes(archive_dir)
        self.assertEqual(after, before, "read-only replay endpoints must NEVER modify historical archive files")


if __name__ == "__main__":
    unittest.main()
