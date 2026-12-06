"""AutoPilotService: campaigns, their driver threads, bounded actions, reflection loop and recovery (spec §5, §9, P0·3).

One driver thread per running campaign runs the closed loop:

    evidence → findings → proposals → pre-check → queue → dispatch →
    start_training → monitor / collect_metrics → verifier (5D) / critic →
    attempt_verdict (before cleanup) → retry / read_checkpoint+rollback / fallback / OOM derive → record

Trials are submitted through the 4 bounded actions (``start_training``, ``collect_metrics``, ``run_evaluation``,
``read_checkpoint``) onto the console's JobManager with persistent ``dispatch_id`` idempotency. Irreversible
operations (unauthorized deletions, quota expansion, objective/split changes on started campaigns) wait in
``state.pending`` until an operator confirms them.
"""

from __future__ import annotations

import sys
import threading
import time
import traceback
from pathlib import Path

import psutil

from apps.common.datasets import DEFAULT_DATA
from apps.console.presets import TRAIN_MODULE
from apps.train.common.outcome import categorized_failure

from . import reporter, rollback, verifier
from . import state as state_mod
from .agents import build_specialists
from .agents.base import Finding
from .agents.benchmark import noise
from .data import ensure_split
from .evidence import (
    Evidence,
    build_attempt_verdict,
    effective_params,
    make_run_id,
    summarize_attempt,
)
from .executor import FINISHED, Executor
from .files import read_json, write_json
from .memory import (
    CampaignStore,
    KnowledgeBase,
    snapshot_knowledge_base,
    valid_campaign_id,
)
from .planner import Planner
from .provenance import (
    code_state,
    environment,
    evaluator_fingerprint,
    fingerprint,
    image_content_digest,
)
from .scheduler import (
    Scheduler,
    budget_state,
    effective_trial_timeout_s,
    reproduction_fingerprint,
    reproduction_key,
)
from .spec import SpecError, resolve_args, validate_spec
from .state import drop_states
from .strategies.tpe import record_rejection
from .verifier import ONLINE_FINDING_KINDS, precheck, replay_online_findings

ACTIVE = ("running", "pausing", "stopping", "finishing")
EDITABLE = ("draft", "paused")
PLANNER_KEYS = (
    "phase", "phase_log", "proposed", "explore_proposed", "confirm_plan", "chains", "adopted",
    "stop_reason", "noise", "findings", "best", "budget_used", "tpe", "unavailable",
    "feedback_reorders", "budget_rejections", "reproductions",
)
KEEP_TOP = 2
# Scores kept models on the independent test set when the campaign's split has one (formal campaigns).
LLM_EVENT_KINDS = ("llm_action", "llm_call", "llm_error", "llm_skip", "llm_disabled")
EVAL_MODULE = "apps.train.evaluate_donkey"
DRIVE_MODULE = "apps.sim.udacity_drive"
EVAL_TIMEOUT_S = 3600.0


def _actions_module():
    """Return ``apps.autopilot.actions`` when present."""
    try:
        from . import actions as actions_mod

        return actions_mod
    except ImportError:
        return None


def _is_controlled_spec(spec: dict) -> bool:
    return bool(rollback.controlled_ablation_guards(spec)["controlled_mode"])


def _budget_snapshot(trials: list[dict], *, state: dict | None = None, spec: dict | None = None) -> dict:
    try:
        return budget_state(trials, state=state, spec=spec)
    except TypeError:
        return budget_state(trials)


def machine_boot_time() -> float:
    """When this machine last booted (Unix seconds)."""
    return psutil.boot_time()


class CampaignError(Exception):
    def __init__(self, message: str, status: int = 409):
        super().__init__(message)
        self.status = status


def _check_split(spec: dict, split: dict) -> None:
    if not split.get("train_count") or not split.get("val_count"):
        raise CampaignError("训练集与验证集不能为空", 422)
    if spec["mode"] == "formal" and (split.get("kind") != "time_block" or not split.get("test_count")):
        raise CampaignError("正式 campaign 的实际划分必须为 time_block，且包含独立测试集", 422)


def initial_state() -> dict:
    return {
        "status": "draft", "phase": "baseline", "created_unix_s": time.time(), "started_unix_s": None,
        "finished_unix_s": None, "stop_requested": False, "pause_requested": False, "stop_reason": None,
        "provenance": {}, "adopted": {}, "findings": {}, "chains": [], "proposed": [], "pending": [],
        "explore_proposed": False, "confirm_plan": None, "budget_used": {}, "best": None, "noise": None,
        "feedback_reorders": [], "budget_rejections": [], "reproductions": [],
        "eval_gpu_s": 0.0, "eval_lock_wait_s": 0.0,
        "llm": {"session_id": None, "calls": 0, "tokens": 0, "failures": 0, "consecutive_failures": 0,
                "disabled_reason": None, "decision_points": []},
        "notes": [], "phase_log": [], "unavailable": {}, "test_eval_job_id": None,
        "test_eval_dispatch_id": None,
        "closed_loop_evaluation": None, "closed_loop_job_ids": {}, "closed_loop_dispatch_ids": {},
    }


class AutoPilotService:
    def __init__(self, root: Path, *, jobs, repo_root: Path, python: str | None = None,
                 module: str = TRAIN_MODULE, poll_s: float = 1.0, advisor=None, record_environment: bool = True,
                 eval_module: str = EVAL_MODULE, drive_module: str = DRIVE_MODULE):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs = jobs
        self.repo_root = Path(repo_root)
        self.python = python or sys.executable
        self.executor = Executor(jobs, python=self.python, module=module, poll_s=poll_s)
        self.poll_s = float(poll_s)
        self.knowledge = KnowledgeBase(self.root / "knowledge.jsonl")
        self.knowledge.ensure_seeded()
        self._campaign_kbs: dict[str, KnowledgeBase] = {}
        self.advisor = advisor
        self.record_environment = record_environment
        self.eval_module = eval_module
        self.drive_module = drive_module
        self._stores: dict[str, CampaignStore] = {}
        self._drivers: dict[str, threading.Thread] = {}
        self._sequences: dict[str, threading.Thread] = {}
        self._lock = threading.RLock()
        self._closing = threading.Event()

    # ---- per-campaign isolated experience store ---------------------------------------------
    def _knowledge_for(self, store: CampaignStore, doc: dict | None = None) -> KnowledgeBase:
        """Return an isolated per-campaign KnowledgeBase for controlled/snapshotted campaigns, else shared KB."""
        isolated_path = store.dir / "knowledge.jsonl"
        with self._lock:
            if store.campaign_id in self._campaign_kbs:
                return self._campaign_kbs[store.campaign_id]
            if isolated_path.is_file():
                kb = KnowledgeBase(isolated_path)
                self._campaign_kbs[store.campaign_id] = kb
                return kb
            spec = (doc or {}).get("spec") or {}
            exp = spec.get("experiment") or {}
            snapshot_src = exp.get("experience_snapshot")
            if snapshot_src or _is_controlled_spec(spec):
                if snapshot_src:
                    src_path = Path(snapshot_src)
                    if not src_path.is_absolute():
                        src_path = (self.repo_root / src_path).resolve()
                    if not src_path.is_file():
                        raise CampaignError(f"找不到初始经验快照：{src_path}", 422)
                    source = src_path
                else:
                    source = self.knowledge
                kb, manifest = snapshot_knowledge_base(source, isolated_path)
                self._campaign_kbs[store.campaign_id] = kb
                if store.exists():
                    store.update_state(lambda s: s.setdefault("provenance", {}).setdefault("experience_snapshot", manifest))
                return kb
            return self.knowledge

    def _recover_store(self, store: CampaignStore) -> None:
        """Recover unrecorded dispatched jobs (crash-after-submit) and backfill any missing attempt verdicts."""
        try:
            self.executor.recover_unrecorded(store)
        except Exception as exc:
            store.event("note", source="executor", title="恢复未写回派发记录出错", text=str(exc))
        try:
            store.backfill_missing_verdicts(jobs=self.jobs, emit_event=True, skip_active=True)
        except (OSError, ValueError) as exc:
            store.event("note", source="memory", title="补齐缺失尝试判定出错", text=str(exc))

    # ---- lifecycle --------------------------------------------------------------------------
    def start(self) -> AutoPilotService:
        """Resume the drivers of campaigns that were running when the console stopped.

        A console restart re-attaches to the trials that kept running. After a machine restart no trial survived
        and nobody may be expecting the GPU to be busy, so a campaign last written before the boot is paused
        instead of starting training on its own; the user continues it from the console.
        """
        boot = machine_boot_time()
        for cid in self.campaign_ids():
            store = self.store(cid)
            try:
                doc = store.load()
            except FileNotFoundError:
                continue
            status = doc["state"].get("status")
            if status not in ACTIVE:
                continue
            self._recover_store(store)
            doc = store.load()
            if status in ("running", "pausing") and (doc.get("updated_unix_s") or 0) < boot:
                store.update_state(lambda s: s.update(status="paused", pause_requested=False))
                store.event("campaign", status="paused", source="reboot",
                            note="机器重启后暂停：开机时不自动开始训练，在控制台点“继续”接着跑")
                continue
            store.event("campaign", status="recovered", note="控制台重启后恢复")
            self._spawn(cid)
        self._recover_paired_sequences(boot)
        return self

    def shutdown(self, timeout: float = 10.0) -> None:
        """Stop the drivers; running trials keep running and are re-attached on the next start."""
        self._closing.set()
        with self._lock:
            sequence_threads = list(self._sequences.values())
        for thread in sequence_threads:
            thread.join(timeout=timeout)
        with self._lock:
            drivers = list(self._drivers.values())
        for thread in drivers:
            thread.join(timeout=timeout)

    def start_paired_sequence(self, group_id: str, ordered_cids: list[str]) -> tuple[list[str], list[str]]:
        if (not valid_campaign_id(group_id) or not ordered_cids or not all(map(valid_campaign_id, ordered_cids))
                or len(set(ordered_cids)) != len(ordered_cids)):
            raise CampaignError("配对实验的编号或执行顺序无效", 422)
        for cid in ordered_cids:
            self._existing(cid)
        root = (self.root / "comparisons").resolve()
        path = root / group_id / "sequence.json"
        if path.parent.resolve().parent != root:
            raise CampaignError("配对实验的存储位置无效", 422)
        with self._lock:
            if path.exists():
                raise CampaignError("配对实验队列已经存在")
            seq = {"campaigns": list(ordered_cids), "cursor": 0, "status": "active"}
            write_json(path, seq)
            self.start_campaign(ordered_cids[0], source="console:paired")
            self._watch_sequence(path)
        return ordered_cids[:1], ordered_cids[1:]

    def _recover_paired_sequences(self, boot: float) -> None:
        root = self.root / "comparisons"
        for directory in sorted(root.iterdir()) if root.is_dir() else ():
            if not directory.is_dir() or not valid_campaign_id(directory.name) or directory.resolve().parent != root.resolve():
                continue
            path = directory / "sequence.json"
            seq = read_json(path)
            if seq is None and not path.exists():
                # Older consoles recorded the ordered pairs and who started the first arm.
                manifest = read_json(directory / "manifest.json") or {}
                order = [p.get(arm) for p in manifest.get("pairs", []) if isinstance(p, dict)
                         for arm in p.get("arm_order", []) if arm in ("control", "treatment", "reference")]
                if not order or not all(valid_campaign_id(cid) and self.store(cid).exists() for cid in order):
                    continue
                statuses = [self.store(cid).load()["state"]["status"] for cid in order]
                if "draft" not in statuses or not any(e.get("source") == "console:paired"
                        for e in self.store(order[0]).events(kinds=("campaign",))):
                    continue
                seq = {"campaigns": order, "cursor": 0, "status": "active"}
                seq["created_before_boot"] = (directory / "manifest.json").stat().st_mtime < boot
                write_json(path, seq)
            if not isinstance(seq, dict) or seq.get("status") != "active":
                continue
            order, cursor = seq.get("campaigns"), seq.get("cursor")
            if (not isinstance(order, list) or not all(map(valid_campaign_id, order))
                    or type(cursor) is not int or not 0 <= cursor < len(order)):
                seq.update(status="failed", error="配对实验的持久队列记录无效")
                write_json(path, seq)
                continue
            if seq.get("created_before_boot") or path.stat().st_mtime < boot:
                for cid in seq["campaigns"][seq["cursor"]:]:
                    st = self._existing(cid)
                    status = st.load()["state"]["status"]
                    if status == "completed":
                        continue
                    if status == "draft":
                        st.update_state(lambda s: s.update(status="paused", pause_requested=False))
                        st.event("campaign", status="paused", source="reboot", note="等待操作者继续配对实验")
                    break
                seq.pop("created_before_boot", None)
                write_json(path, seq)
            self._watch_sequence(path)

    def _watch_sequence(self, path: Path) -> None:
        with self._lock:
            existing = self._sequences.get(path.parent.name)
            if self._closing.is_set() or (existing and existing.is_alive()):
                return
            thread = threading.Thread(target=self._advance_sequence, args=(path,),
                                      name=f"autopilot-paired-{path.parent.name}", daemon=True)
            self._sequences[path.parent.name] = thread
            thread.start()

    def _advance_sequence(self, path: Path) -> None:
        seq = read_json(path)
        while not self._closing.is_set() and seq["status"] == "active":
            cid = seq["campaigns"][seq["cursor"]]
            try:
                status = self._existing(cid).load()["state"]["status"]
                if status == "draft":
                    self.start_campaign(cid, source="console:paired")
                elif status == "completed":
                    seq["cursor"] += 1
                    if seq["cursor"] == len(seq["campaigns"]):
                        seq["status"] = "completed"
                    write_json(path, seq)
                    continue
                elif status in ("stopped", "failed"):
                    seq["status"] = status
                    write_json(path, seq)
                    return
            except (CampaignError, FileNotFoundError) as exc:
                seq.update(status="failed", error=str(exc))
                write_json(path, seq)
                return
            self._closing.wait(min(max(self.poll_s, 0.05), 0.5))

    def campaign_ids(self) -> list[str]:
        """Campaign directories under the root. A directory whose name is not a campaign id (copied by hand,
        renamed) is left out, so one stray folder cannot break the list or the start of the console."""
        return sorted(p.parent.name for p in self.root.glob("*/campaign.json") if valid_campaign_id(p.parent.name))

    def store(self, cid: str) -> CampaignStore:
        with self._lock:
            try:
                if cid not in self._stores:
                    self._stores[cid] = CampaignStore(self.root, cid)
            except (TypeError, ValueError) as exc:
                raise CampaignError("campaign_id 无效", 404) from exc
            return self._stores[cid]

    def _existing(self, cid: str) -> CampaignStore:
        store = self.store(cid)
        if not store.exists():
            raise CampaignError(f"campaign 不存在：{cid}", 404)
        return store

    def _check_current_time_split(self, doc):
        saved = doc["state"]["provenance"].get("split") or {}
        if saved.get("kind") != "time_block":
            return
        from .data import describe_split

        fixed = doc["spec"]["fixed"]
        try:
            current = describe_split(self.repo_root, fixed["split_file"], max_samples=fixed["max_samples"],
                                     data=fixed.get("data"), learn_speed=fixed.get("learn_speed", False))
        except (OSError, ValueError) as exc:
            raise CampaignError(f"时间划分无效，不能继续 campaign：{exc}", 422) from exc
        if current["split_hash"] != saved.get("split_hash"):
            raise CampaignError("时间划分文件已变化，不能混用已有 trial 的结果；请新建 campaign", 422)

    # ---- queries ----------------------------------------------------------------------------
    def list_campaigns(self) -> list[dict]:
        out = []
        for cid in self.campaign_ids():
            try:
                out.append(self._summary(self.store(cid)))
            except (FileNotFoundError, KeyError):
                continue
        return sorted(out, key=lambda c: c.get("created_unix_s") or 0, reverse=True)

    def _summary(self, store: CampaignStore) -> dict:
        doc = store.load()
        spec, state = doc["spec"], doc["state"]
        trials = store.trials()
        ev = self._evidence(store, doc, trials)
        best = ev.best()
        used = _budget_snapshot(trials, state=state, spec=spec)
        return {
            "campaign_id": spec["campaign_id"], "title": spec.get("title"), "task": spec["task"],
            "mode": spec["mode"], "status": state["status"], "phase": state["phase"],
            "created_by": spec["created_by"], "created_unix_s": state.get("created_unix_s"),
            "started_unix_s": state.get("started_unix_s"), "finished_unix_s": state.get("finished_unix_s"),
            "objective": spec["objective"], "budget": spec["budget"], "used": used,
            "strategy": spec.get("strategy"),
            "experiment": spec.get("experiment"),
            "retention": spec.get("retention"),
            "lineage": spec.get("lineage"),
            "trials": len(trials), "valid": len(ev.valid()),
            "best": {"trial_id": best["trial_id"], "value": ev.objective(best), "params": best["params"]}
            if best else None,
            "pending": sum(1 for p in state.get("pending") or [] if p["status"] == "pending_confirmation"),
            "llm": {"enabled": spec["llm"]["enabled"], "calls": state["llm"].get("calls", 0),
                    "disabled_reason": state["llm"].get("disabled_reason")},
            "closed_loop_evaluation": state.get("closed_loop_evaluation"),
            "stop_reason": state.get("stop_reason"),
        }

    def get_campaign(self, cid: str) -> dict:
        store = self._existing(cid)
        doc = store.load()
        out = self._summary(store)
        out.update(spec=doc["spec"], state={k: v for k, v in doc["state"].items() if k not in ("proposed",)})
        report = store.report_dir / "report.md"
        out["report_available"] = report.exists()
        return out

    def trials(self, cid: str) -> list[dict]:
        store = self._existing(cid)
        doc = store.load()
        trials = store.trials()
        ev = self._evidence(store, doc, trials)
        rows = {r["trial_id"]: r for r in reporter.leaderboard(ev)}
        return [{**t, "rank": rows.get(t["trial_id"], {}).get("rank"), "objective": ev.objective(t)} for t in trials]

    def get_attempt_verdicts(self, cid: str, trial_id: str) -> list[dict]:
        """Return per-attempt judgment/evidence records for a trial (using read-only legacy replay when absent)."""
        store = self._existing(cid)
        trial = store.load_trial(trial_id)
        if trial is None:
            raise CampaignError(f"trial 不存在：{trial_id}", 404)
        stored = store.attempt_verdicts(trial_id) if hasattr(store, "attempt_verdicts") else []
        by_attempt = {int(r["attempt"]): r for r in stored if isinstance(r.get("attempt"), int)}
        attempts = trial.get("attempts") or []
        if len(by_attempt) >= len(attempts) and by_attempt:
            return [by_attempt[k] for k in sorted(by_attempt)]
        from . import replay as replay_mod

        replayed = replay_mod.replay_trial(store.dir, trial_id)
        return replayed.get("attempts") or []

    def get_attempt_verdict(self, cid: str, trial_id: str, attempt_no: int) -> dict:
        store = self._existing(cid)
        trial = store.load_trial(trial_id)
        if trial is None:
            raise CampaignError(f"trial 不存在：{trial_id}", 404)
        rec = store.load_attempt_verdict(trial_id, attempt_no) if hasattr(store, "load_attempt_verdict") else None
        if rec is not None:
            return rec
        from . import replay as replay_mod

        return replay_mod.replay_attempt(store.dir, trial_id, int(attempt_no))

    def findings(self, cid: str) -> dict:
        doc = self._existing(cid).load()
        return {"findings": list((doc["state"].get("findings") or {}).values()),
                "chains": doc["state"].get("chains") or [], "noise": doc["state"].get("noise"),
                "unavailable": doc["state"].get("unavailable") or {}}

    def events(self, cid: str, since: int = 0, kinds: tuple[str, ...] | None = None) -> list[dict]:
        return self._existing(cid).events(since, kinds)

    def pending(self, cid: str) -> list[dict]:
        return list(self._existing(cid).load()["state"].get("pending") or [])

    def report(self, cid: str) -> dict:
        store = self._existing(cid)
        path = store.report_dir / "report.md"
        if not path.exists():
            raise CampaignError("报告尚未生成", 404)
        return {"markdown": path.read_text(encoding="utf-8"), "path": str(path),
                "figures": sorted(p.name for p in (store.report_dir / "figures").glob("*.png")),
                "confirmation": read_json(store.report_dir / "confirmation.json")}

    # ---- campaign writes ----------------------------------------------------------------------
    def create_campaign(self, raw: dict, *, created_by: str = "user", source: str = "console") -> dict:
        raw = dict(raw or {})
        raw["created_by"] = created_by
        try:
            spec = validate_spec(raw, self.repo_root)
        except SpecError as exc:
            raise CampaignError(str(exc), 422) from exc
        store = self.store(spec["campaign_id"])
        if store.exists():
            raise CampaignError(f"campaign 已存在：{spec['campaign_id']}")
        fixed = spec["fixed"]
        try:
            if fixed.get("split_file"):
                from .data import describe_split

                split = describe_split(self.repo_root, fixed["split_file"], max_samples=fixed["max_samples"],
                                       data=fixed.get("data"), learn_speed=fixed.get("learn_speed", False))
            else:
                split = ensure_split(self.repo_root, self.root / "splits", max_samples=fixed["max_samples"],
                                     val_size=fixed["val_size"], split_seed=fixed["split_seed"],
                                     kind=fixed.get("split_kind", "random"), test_size=fixed.get("test_size", 0),
                                     block_size=fixed.get("block_size", 50), data=fixed.get("data"),
                                     learn_speed=fixed.get("learn_speed", False))
                fixed["split_file"] = split["split_file"]
        except (OSError, ValueError) as exc:
            raise CampaignError(f"无法准备数据划分：{exc}", 422) from exc
        _check_split(spec, split)

        # Compute image content digest alongside data_hash (Section 3 provenance requirement).
        data_rel = fixed.get("data") or DEFAULT_DATA
        data_dir = (self.repo_root / data_rel).resolve()
        img_digest = None
        if data_dir.is_dir():
            try:
                img_digest = image_content_digest(data_dir, max_samples=fixed.get("max_samples") or None)
            except (OSError, ValueError):
                img_digest = None
        if img_digest is not None:
            split = {**split, "image_content_digest": img_digest}

        state = initial_state()
        state["provenance"]["split"] = split
        if img_digest is not None:
            state["provenance"]["image_content_digest"] = img_digest
        state["provenance"]["evaluator"] = evaluator_fingerprint(self.repo_root, module=self.eval_module)
        if not spec["llm"]["enabled"]:
            state["llm"]["disabled_reason"] = "本 campaign 未启用 LLM"
        doc = {"schema_version": spec["schema_version"], "spec": spec, "state": state}
        store.dir.mkdir(parents=True, exist_ok=True)
        # Initialize isolated experience-store snapshot when controlled or explicitly requested.
        exp = spec.get("experiment") or {}
        if exp.get("experience_snapshot") or _is_controlled_spec(spec):
            snap_src = exp.get("experience_snapshot")
            if snap_src:
                src_path = Path(snap_src)
                if not src_path.is_absolute():
                    src_path = (self.repo_root / src_path).resolve()
                if not src_path.is_file():
                    raise CampaignError(f"找不到初始经验快照：{src_path}", 422)
                source_kb = src_path
            else:
                source_kb = self.knowledge
            kb, manifest = snapshot_knowledge_base(source_kb, store.dir / "knowledge.jsonl")
            state["provenance"]["experience_snapshot"] = manifest
            with self._lock:
                self._campaign_kbs[spec["campaign_id"]] = kb
        store.save(doc)
        store.event("campaign", status="created", created_by=created_by, source=source,
                    spec_summary={"objective": spec["objective"], "space": spec["space"], "budget": spec["budget"]})
        return self.get_campaign(spec["campaign_id"])

    def update_campaign(self, cid: str, patch: dict, *, source: str = "console") -> dict:
        store = self._existing(cid)
        doc = store.load()
        if doc["state"]["status"] not in EDITABLE:
            raise CampaignError(f"campaign 状态为 {doc['state']['status']}，只能在草稿或暂停时修改")
        patch = dict(patch or {})
        if patch.get("campaign_id", cid) != cid:
            raise CampaignError("不能修改 campaign_id", 422)
        locked = {"task", "objective", "fixed", "baseline"} if doc["state"].get("started_unix_s") else set()
        changed_locked = [k for k in locked if k in patch and patch[k] != doc["spec"].get(k)]
        if changed_locked:
            raise CampaignError(f"campaign 已开始运行，不能修改 {', '.join(changed_locked)}", 422)
        raw = {k: v for k, v in doc["spec"].items() if k != "schema_version"}
        for key, value in patch.items():
            if key == "retention" and isinstance(value, dict):
                previous = raw.get(key) or {}
                if "preset" in value and value["preset"] != previous.get("preset"):
                    raw[key] = dict(value)
                    continue
                previous = dict(previous)
                for canonical, alias in (("cleanup_temp_states", "drop_trial_states_on_finish"),
                                         ("prune_unranked_checkpoints", "prune_checkpoints_on_finish")):
                    if canonical in value:
                        previous.pop(alias, None)
                    if alias in value:
                        previous.pop(canonical, None)
                raw[key] = {**previous, **value}
                continue
            if isinstance(value, dict) and isinstance(raw.get(key), dict):
                raw[key] = {**raw[key], **value}
            else:
                raw[key] = value
        try:
            spec = validate_spec(raw, self.repo_root)
        except SpecError as exc:
            raise CampaignError(str(exc), 422) from exc
        if spec["fixed"] != doc["spec"]["fixed"]:
            raise CampaignError("修改数据或固定参数请新建 campaign", 422)
        _check_split(spec, doc["state"]["provenance"].get("split") or {})
        doc = store.load()
        doc["spec"] = spec
        store.save(doc)
        store.event("campaign", status="updated", source=source, fields=sorted(patch))
        return self.get_campaign(cid)

    def start_campaign(self, cid: str, *, source: str = "console") -> dict:
        store = self._existing(cid)
        doc = store.load()
        status = doc["state"]["status"]
        if status in ACTIVE and cid in self._drivers and self._drivers[cid].is_alive():
            return self.get_campaign(cid)
        if status not in ("draft", "paused") and status not in ACTIVE:
            raise CampaignError(f"campaign 已结束（{status}），不能再启动")
        if status == "finishing":
            self._spawn(cid)
            return self.get_campaign(cid)
        _check_split(doc["spec"], doc["state"]["provenance"].get("split") or {})

        self._check_current_time_split(doc)

        def mark(state):
            state.update(status="running", stop_requested=False, pause_requested=False)
            state["started_unix_s"] = state.get("started_unix_s") or time.time()

        store.update_state(mark)
        store.event("campaign", status="running", source=source)
        self._spawn(cid)
        return self.get_campaign(cid)

    def pause_campaign(self, cid: str, *, source: str = "console") -> dict:
        store = self._existing(cid)
        doc = store.load()
        if doc["state"]["status"] not in ("running", "pausing"):
            raise CampaignError(f"campaign 状态为 {doc['state']['status']}，不能暂停")
        store.update_state(lambda s: s.update(pause_requested=True, status="pausing"))
        store.event("campaign", status="pausing", source=source, note="当前 trial 跑完后暂停")
        return self.get_campaign(cid)

    def stop_campaign(self, cid: str, *, source: str = "console") -> dict:
        store = self._existing(cid)
        alive = cid in self._drivers and self._drivers[cid].is_alive()

        def request_stop(state):
            if state["status"] not in ("completed", "stopped", "failed"):
                state.update(stop_requested=True, status="stopping", stop_reason="用户停止")

        state = store.update_state(request_stop)["state"]
        if state["status"] != "stopping":
            return self.get_campaign(cid)
        store.event("campaign", status="stopping", source=source)
        if not alive:
            self._finalize(store, "stopped", "用户停止")
        return self.get_campaign(cid)

    def stop_trial(self, cid: str, trial_id: str, *, source: str = "console") -> dict:
        store = self._existing(cid)
        trial = store.load_trial(trial_id)
        if trial is None:
            raise CampaignError(f"trial 不存在：{trial_id}", 404)
        if trial["status"] == "queued":
            trial.update(status="cancelled", verdict={"status": "cancelled", "kind": None,
                                                      "decision": "user_cancelled", "ranking_eligible": False,
                                                      "reasons": [f"排队时被停止（{source}）"]})
            store.save_trial(trial)
        elif trial["status"] == "running":
            job_id = (trial.get("attempts") or [{}])[-1].get("job_id")
            if job_id:
                self.jobs.stop(job_id)
        else:
            raise CampaignError(f"trial {trial_id} 状态为 {trial['status']}，不在运行")
        store.event("trial_stop", trial_id=trial_id, source=source)
        return store.load_trial(trial_id)

    def add_note(self, cid: str, text: str, *, title: str | None = None, source: str = "llm") -> dict:
        """Add a report note. A note with the same title from the same source replaces the earlier one, so a
        model that rewrites its interpretation (too long, corrected) leaves one version in the report; the
        event log keeps every write."""
        store = self._existing(cid)
        note = {"text": str(text)[:8000], "title": title, "source": source, "unix_s": time.time()}
        replaced = []

        def put(state):
            notes = state.setdefault("notes", [])
            same = [i for i, n in enumerate(notes) if title and n.get("title") == title and n.get("source") == source]
            if same:
                notes[same[-1]] = note
                replaced.append(True)
            else:
                notes.append(note)

        store.update_state(put)
        store.event("note", source=source, title=title, chars=len(note["text"]), replaced=bool(replaced))
        return note

    # ---- trial submission & reproduction scheduling -------------------------------------------
    def _params_from(self, store, doc: dict, delta: dict, base_trial: str | None) -> tuple[dict, str | None]:
        from .spec import baseline_params

        trials = store.trials()
        ev = self._evidence(store, doc, trials)
        base = None
        if base_trial:
            base = next((t for t in trials if t["trial_id"] == base_trial), None)
            if base is None:
                raise CampaignError(f"trial 不存在：{base_trial}", 404)
        else:
            base = ev.best()
        params = effective_params(base) if base else baseline_params(doc["spec"], doc["spec"]["baseline"]["seeds"][0])
        params.update(doc["state"].get("adopted") or {})
        params.update(delta)
        return params, base["trial_id"] if base else None

    def check_proposals(self, cid: str, proposals: list[dict]) -> list[dict]:
        """Pre-check proposals without queueing them (``{"delta", "base_trial"?}`` each)."""
        store = self._existing(cid)
        doc = store.load()
        out = []
        for item in proposals:
            delta = dict(item.get("delta") or {})
            params, base = self._params_from(store, doc, delta, item.get("base_trial"))
            out.append(self._precheck(store, doc, params, delta, origin=item.get("origin")))
        return out

    def _precheck(self, store, doc: dict, params: dict, delta: dict | None, *, origin: dict | None = None) -> dict:
        spec = doc["spec"]
        trials = store.trials()
        split = doc["state"]["provenance"].get("split") or {}
        code = (doc["state"]["provenance"].get("code") or {}).get("code_hash")
        try:
            args = resolve_args(spec, params)
        except SpecError as exc:
            return {"passed": False, "reasons": [str(exc)], "warnings": [], "args": None, "fingerprint": None}
        fp = fingerprint(args, split.get("data_hash"), split.get("split_hash"), code)
        if origin and origin.get("source_trial_id") is not None and origin.get("repeat_index") is not None:
            fp = reproduction_fingerprint(fp, str(origin["source_trial_id"]), int(origin["repeat_index"]))
        unavailable = doc["state"].get("unavailable") or {}
        kb = self._knowledge_for(store, doc)
        result = precheck(
            params, spec=spec, repo_root=self.repo_root, knowledge=kb, trials=trials,
            fingerprint=fp, delta=delta, budget_state=_budget_snapshot(trials, state=doc["state"], spec=spec),
            capabilities={name: (False, why) for name, why in unavailable.items()},
            origin=origin,
        )
        result["fingerprint"] = fp
        return result

    def _admit(self, store, doc: dict, *, phase: str, params: dict, delta: dict | None,
               origin: dict) -> tuple[dict | None, dict]:
        """Pre-check and queue one trial; returns ``(record or None, pre-check)``. Rejections are recorded."""
        check = self._precheck(store, doc, params, delta, origin=origin)
        store.event("proposal", phase=phase, params=params, origin=origin)
        store.event("precheck", phase=phase, passed=check["passed"], reasons=check["reasons"],
                    warnings=check["warnings"], source=origin.get("source"))
        summary = {k: check[k] for k in ("passed", "reasons", "warnings")}
        if not check["passed"]:
            return None, summary
        code = (doc["state"]["provenance"].get("code") or {}).get("code_hash")
        repro = None
        if origin.get("source_trial_id") is not None and origin.get("repeat_index") is not None:
            repro = {
                "source_trial_id": origin["source_trial_id"],
                "repeat_index": int(origin["repeat_index"]),
                "tolerance": verifier.reproduction_tolerance(doc["spec"])["abs_tol"],
            }
        scheduler = Scheduler(store, doc["spec"])
        try:
            record = scheduler.enqueue(
                phase=phase, params=params, args=check["args"], fingerprint=check["fingerprint"], origin=origin,
                precheck=summary, reproduction=repro,
            )
        except TypeError:
            record = scheduler.enqueue(
                phase=phase, params=params, args=check["args"], fingerprint=check["fingerprint"], origin=origin,
                precheck=summary,
            )
        record["code_hash"] = code
        store.save_trial(record)
        return record, summary

    def schedule_reproduction(
        self,
        cid: str,
        source_trial_id: str,
        *,
        repeat_index: int = 1,
        reason: str = "",
        source: str = "console",
    ) -> dict:
        """Schedule an idempotent same-config same-seed reproduction trial for Verifier tolerance checks."""
        store = self._existing(cid)
        doc = store.load()
        source_trial = store.load_trial(source_trial_id)
        if source_trial is None:
            raise CampaignError(f"trial 不存在：{source_trial_id}", 404)
        scheduler = Scheduler(store, doc["spec"])
        existing = store.trials()
        origin = {
            "strategy": "reproduction", "agent": "verifier", "source": source,
            "base_trial": source_trial_id, "source_trial_id": source_trial_id, "repeat_index": int(repeat_index),
            "rationale": reason or f"同配置同 seed 复测 {source_trial_id}（第 {repeat_index} 次）",
            "expected": "在预定容差内复现原指标", "delta": {}, "kind": "reproduction",
        }
        check = self._precheck(store, doc, source_trial["params"], {}, origin=origin)
        if not check["passed"]:
            return {"queued": False, "trial": None, "precheck": {k: check[k] for k in ("passed", "reasons", "warnings")}}
        rec = scheduler.enqueue_reproduction(
            source_trial, repeat_index=int(repeat_index), trials=existing,
            precheck={k: check[k] for k in ("passed", "reasons", "warnings")},
            reason=origin["rationale"],
        )
        if rec is None:
            return {"queued": False, "trial": None, "precheck": {"passed": False, "reasons": ["复测已存在"], "warnings": []}}
        rec["code_hash"] = (doc["state"]["provenance"].get("code") or {}).get("code_hash")
        store.save_trial(rec)
        store.event("reproduction_scheduled", trial_id=rec["trial_id"], source_trial_id=source_trial_id,
                    repeat_index=int(repeat_index), source=source)
        return {"queued": True, "trial": rec, "precheck": {k: check[k] for k in ("passed", "reasons", "warnings")}}

    def submit_trials(self, cid: str, proposals: list[dict], *, source: str = "llm") -> list[dict]:
        """Queue trials directly (an LLM after dsh approval, or a person); each goes through the pre-check."""
        store = self._existing(cid)
        doc = store.load()
        if doc["state"]["status"] not in ("running", "paused", "draft", "pausing"):
            raise CampaignError(f"campaign 状态为 {doc['state']['status']}，不能再提交 trial")
        out = []
        for item in proposals:
            delta = dict(item.get("delta") or {})
            params, base = self._params_from(store, doc, delta, item.get("base_trial"))
            origin = {"strategy": "llm" if source.startswith("llm") else "user", "source": source,
                      "agent": source, "base_trial": base, "delta": delta, "kind": item.get("kind", "accuracy"),
                      "rationale": item.get("rationale") or "", "expected": item.get("expected") or "",
                      "finding_ids": item.get("finding_ids") or [], "pending_id": item.get("pending_id")}
            if item.get("source_trial_id") is not None:
                origin["source_trial_id"] = item["source_trial_id"]
                origin["repeat_index"] = item.get("repeat_index", 1)
            record, check = self._admit(store, doc, phase="exploit", params=params, delta=delta, origin=origin)
            out.append({"queued": record is not None, "trial_id": record["trial_id"] if record else None,
                        "params": params, "precheck": check})
        return out

    def request_trials(self, cid: str, proposals: list[dict], *, source: str = "llm") -> dict:
        """An LLM asks to run trials: the console shows a pending item; nothing runs until a person confirms."""
        store = self._existing(cid)
        doc = store.load()
        checks = self.check_proposals(cid, proposals)
        reasons = [r for c in checks for r in c["reasons"]]
        item = {"id": self._pending_id(doc), "kind": "trials", "campaign_id": cid, "source": source,
                "proposals": [{"delta": p.get("delta") or {}, "base_trial": p.get("base_trial"),
                               "rationale": p.get("rationale") or "", "expected": p.get("expected") or "",
                               "precheck": {k: c[k] for k in ("passed", "reasons", "warnings")}}
                              for p, c in zip(proposals, checks)],
                "precheck": {"passed": all(c["passed"] for c in checks), "reasons": reasons},
                "status": "pending_confirmation", "created_unix_s": time.time()}
        store.update_state(lambda s: s.setdefault("pending", []).append(item))
        store.event("pending", pending_id=item["id"], pending_kind="trials", source=source,
                    passed=item["precheck"]["passed"], count=len(proposals))
        return item

    def request_campaign_start(self, cid: str, *, source: str = "llm") -> dict:
        store = self._existing(cid)
        doc = store.load()
        if doc["state"]["status"] not in ("draft", "paused"):
            raise CampaignError(f"campaign 状态为 {doc['state']['status']}，不需要启动")
        item = {"id": self._pending_id(doc), "kind": "campaign_start", "campaign_id": cid, "source": source,
                "proposals": [], "precheck": {"passed": True, "reasons": []}, "status": "pending_confirmation",
                "created_unix_s": time.time()}
        store.update_state(lambda s: s.setdefault("pending", []).append(item))
        store.event("pending", pending_id=item["id"], pending_kind="campaign_start", source=source)
        return item

    def request_irreversible_operation(
        self,
        cid: str,
        *,
        operation: str,
        payload: dict | None = None,
        category: str | None = None,
        targets: list | None = None,
        source: str = "console",
        new_campaign_id: str | None = None,
    ) -> dict:
        """Create a pending-confirmation item with impact preview for one of the 4 irreversible categories:
        delete/overwrite data or checkpoints, expand quota or GPU, change objective/metric, modify split/test.
        """
        store = self._existing(cid)
        from .actions import request_irreversible_change

        result = request_irreversible_change(
            store, operation=operation, payload=payload, category=category, targets=targets, source=source,
            new_campaign_id=new_campaign_id, repo_root=self.repo_root,
        )
        if result.get("pending") is None:
            raise CampaignError(f"未识别的不可逆操作类型：{operation}", 422)
        return result["pending"]

    @staticmethod
    def _pending_id(doc: dict) -> str:
        return f"pa-{len(doc['state'].get('pending') or []) + 1:03d}"

    def resolve_pending(self, cid: str, pid: str, *, confirm: bool, source: str = "console") -> dict:
        store = self._existing(cid)
        with store.confirmation_lock:
            return self._resolve_pending(store, pid, confirm=confirm, source=source)

    def _resolve_pending(self, store: CampaignStore, pid: str, *, confirm: bool, source: str) -> dict:
        cid = store.campaign_id
        doc = store.load()
        item = next((p for p in doc["state"].get("pending") or [] if p["id"] == pid), None)
        if item is None:
            raise CampaignError(f"待确认项不存在：{pid}", 404)
        if item["status"] != "pending_confirmation":
            raise CampaignError(f"待确认项已处理（{item['status']}）")
        outcome = {}
        if confirm:
            if item["kind"] == "campaign_start":
                self.start_campaign(cid, source=f"{item['source']}→{source}")
            elif item["kind"] == "irreversible_operation":
                from .actions import execute_confirmed_irreversible

                outcome = execute_confirmed_irreversible(store, item, service=self, source=source)
            else:
                outcome["trials"] = self.submit_trials(
                    cid, [{**p, "pending_id": pid} for p in item["proposals"]], source=item["source"])
        status = "confirmed" if confirm else "rejected"
        linked_cid = outcome.get("linked_campaign_id") if isinstance(outcome, dict) else None

        def mark(state):
            for p in state.get("pending") or []:
                if p["id"] == pid:
                    p.update(status=status, resolved_unix_s=time.time(), resolved_by=source, outcome=outcome)
                    if linked_cid:
                        p["linked_campaign_id"] = linked_cid

        store.update_state(mark)
        store.event("confirmation", pending_id=pid, status=status, source=source, outcome=outcome,
                    linked_campaign_id=linked_cid)
        return next(p for p in store.load()["state"]["pending"] if p["id"] == pid)

    # ---- evidence and diagnosis -----------------------------------------------------------------
    def _evidence(self, store, doc: dict, trials: list[dict] | None = None) -> Evidence:
        trials = store.trials() if trials is None else trials
        summaries = {t["trial_id"]: (t.get("result") or {}).get("summary") or {} for t in trials}
        return Evidence(spec=doc["spec"], state=doc["state"], trials=trials, summaries=summaries)

    def _diagnose(self, store, ev: Evidence, specialists) -> list[Finding]:
        findings, known = [], ev.state.setdefault("findings", {})
        unavailable = {}
        for specialist in specialists:
            ok, why = specialist.available(ev)
            if not ok:
                unavailable[specialist.name] = why
                continue
            try:
                found = specialist.diagnose(ev)
            except Exception as exc:  # a broken rule must not stop the campaign
                store.event("note", source="planner", title=f"{specialist.name} 诊断出错", text=str(exc))
                continue
            for finding in found:
                findings.append(finding)
                if finding.id not in known:
                    known[finding.id] = {**finding.to_dict(), "first_seen_unix_s": time.time()}
                    store.event("finding", **finding.to_dict())
                else:  # a conclusion moves as more evidence arrives: keep the latest wording and data
                    known[finding.id] = {**finding.to_dict(), "first_seen_unix_s": known[finding.id].get("first_seen_unix_s")}
        for fid, data in known.items():
            if data.get("agent") == "verifier":
                findings.append(Finding(**{k: data[k] for k in ("id", "agent", "kind", "message", "trial_id",
                                                                "severity", "evidence", "data") if k in data}))
        ev.state["unavailable"] = unavailable
        return findings

    # ---- the driver ----------------------------------------------------------------------------
    def _spawn(self, cid: str) -> None:
        with self._lock:
            thread = self._drivers.get(cid)
            if thread is not None and thread.is_alive():
                return
            thread = threading.Thread(target=self._drive_safe, args=(cid,), name=f"autopilot-{cid}", daemon=True)
            self._drivers[cid] = thread
            thread.start()

    def _drive_safe(self, cid: str) -> None:
        store = self.store(cid)
        try:
            self._drive(store)
        except Exception as exc:
            store.event("campaign", status="error", error=f"{type(exc).__name__}: {exc}",
                        traceback=traceback.format_exc())
            try:
                self._finalize(store, "failed", f"驱动线程出错：{exc}")
            except Exception:
                pass

    def _commit(self, store, state: dict) -> None:
        store.update_state(lambda s: s.update({k: state[k] for k in PLANNER_KEYS if k in state}))

    def _drive(self, store: CampaignStore) -> None:
        self._recover_store(store)
        doc = store.load()
        spec = doc["spec"]
        _check_split(spec, doc["state"]["provenance"].get("split") or {})
        kb = self._knowledge_for(store, doc)
        specialists = build_specialists(spec["specialists"], repo_root=self.repo_root)
        tpe = None
        random_search = None
        if spec["strategy"]["name"] == "tpe":
            from .strategies.tpe import TPEStrategy

            tpe = TPEStrategy(spec, knowledge=kb)
        elif spec["strategy"]["name"] == "random_search":
            from .strategies.random_search import RandomSearchStrategy

            random_search = RandomSearchStrategy(spec, knowledge=kb)
        try:
            planner = Planner(spec, specialists=specialists, tpe=tpe, random_search=random_search, knowledge=kb)
        except TypeError:
            planner = Planner(spec, specialists=specialists, tpe=tpe)
        scheduler = Scheduler(store, spec)
        if doc["state"].get("status") == "finishing" or doc["state"].get("finishing_as"):
            self._finalize(store, doc["state"].get("finishing_as") or "stopped", doc["state"].get("stop_reason"))
            return
        self._check_current_time_split(doc)
        provenance = {"code": code_state(self.repo_root)}
        if self.record_environment and not doc["state"]["provenance"].get("environment"):
            provenance["environment"] = environment()
        if not doc["state"]["provenance"].get("evaluator"):
            provenance["evaluator"] = evaluator_fingerprint(self.repo_root, module=self.eval_module)
        store.update_state(lambda s: s["provenance"].update(provenance))
        idle_rounds = 0
        while not self._closing.is_set():
            doc = store.load()
            state = doc["state"]
            if state.get("stop_requested"):
                self._finalize(store, "stopped", state.get("stop_reason") or "用户停止")
                return
            trials = store.trials()
            running = [t for t in trials if t["status"] == "running"]
            if running:
                self._run_trial(store, running[0])
                continue
            if state.get("pause_requested"):
                store.update_state(lambda s: s.update(status="paused", pause_requested=False))
                store.event("campaign", status="paused")
                return
            ev = self._evidence(store, doc, trials)
            ev.state["noise"] = noise(ev)
            findings = self._diagnose(store, ev, specialists)
            phase_before = ev.state.get("phase")
            reorders_before = len(ev.state.get("feedback_reorders") or [])
            proposals = planner.next(ev, findings)
            best = ev.best()
            ev.state["best"] = {"trial_id": best["trial_id"], "value": ev.objective(best)} if best else None
            ev.state["budget_used"] = _budget_snapshot(trials, state=ev.state, spec=spec)
            self._commit(store, ev.state)
            reorders = ev.state.get("feedback_reorders") or []
            for audit in reorders[reorders_before:]:
                store.event(
                    "feedback_reorder", source="planner",
                    reordered=audit.get("reordered"), rule=audit.get("rule"),
                    chosen=audit.get("chosen"), original_next=audit.get("original_next"),
                    finding_ids=audit.get("finding_ids"), reason=audit.get("reason"),
                    evidence_ref=(audit.get("evidence_refs") or [None])[0],
                )
            if ev.state.get("phase") != phase_before:
                store.event("phase", phase=ev.state["phase"], previous=phase_before,
                            note=(ev.state.get("phase_log") or [{}])[-1].get("note"))
                self._decision_point(store, ev, f"phase:{phase_before}->{ev.state['phase']}")
            for p in proposals:
                if p.phase == "reproduction":
                    result = self.schedule_reproduction(store.campaign_id, p.base_trial, repeat_index=p.repeat_index,
                                                        reason=p.rationale, source="planner")
                    if not result["queued"]:
                        key = reproduction_key(p.base_trial, p.repeat_index)
                        reasons = result["precheck"]["reasons"]
                        store.update_state(lambda s, k=key, why=reasons:
                                           s.setdefault("reproduction_rejections", {}).update({k: why}))
                    continue
                origin = {"strategy": p.strategy, "agent": p.agent, "source": "rule", "base_trial": p.base_trial,
                          "finding_ids": p.finding_ids, "rationale": p.rationale, "expected": p.expected,
                          "delta": p.delta, "kind": p.kind}
                record, check = self._admit(store, doc, phase=p.phase, params=p.params, delta=p.delta or None,
                                            origin=origin)
                if record is None and p.phase == "explore":
                    # Record precheck rejection for ALL explore strategies (TPE, RandomSearch, CandidateList)
                    # so rejected proposals consume candidate slots at 0 GPU seconds and are never re-asked.
                    fp = check.get("fingerprint")
                    def _rec_reject(s, p=p, check=check, fp=fp):
                        try:
                            record_rejection(s, p.params, check["reasons"], strategy=p.strategy,
                                             phase=p.phase, fingerprint=fp)
                        except TypeError:
                            record_rejection(s, p.params, check["reasons"], strategy=p.strategy)
                    store.update_state(_rec_reject)
            trials = store.trials()
            doc = store.load()
            used = _budget_snapshot(trials, state=doc["state"], spec=spec)
            if used["trials_started"] >= spec["budget"]["max_trials"] or used["run_s"] >= spec["budget"]["wall_time_s"]:
                if not any(t["status"] == "running" for t in trials):
                    why = "trial 数" if used["trials_started"] >= spec["budget"]["max_trials"] else "总时长"
                    self._finalize(store, "completed", f"预算用完（{why}）")
                    return
            try:
                trial = scheduler.dispatch(trials, (doc["state"]["provenance"].get("split") or {}), state=doc["state"])
            except TypeError:
                trial = scheduler.dispatch(trials, (doc["state"]["provenance"].get("split") or {}))
            if trial is None:
                doc = store.load()
                if doc["state"].get("phase") == "done":
                    self._finalize(store, "completed", doc["state"].get("stop_reason") or "所有阶段完成")
                    return
                idle_rounds = idle_rounds + 1 if not proposals else 0
                if idle_rounds > len(("baseline", "explore", "exploit", "confirm")) + 2:
                    self._finalize(store, "completed", "没有可运行的候选")
                    return
                continue
            idle_rounds = 0
            self._run_trial(store, trial)

    def _start_attempt_via_action(self, store: CampaignStore, trial: dict, attempt_no: int, *,
                                  split: dict, next_attempt: dict) -> dict:
        from .actions import start_training

        response = start_training(
            self.executor, store, trial, attempt_no, split=split,
            overrides=next_attempt.get("overrides"), cause=next_attempt["cause"],
            prechecked=(trial.get("precheck") or {}).get("passed", True),
        )
        if not response["ok"]:
            raise CampaignError(response.get("error") or "训练动作被拒绝", 422)
        return response["attempt"]

    def _build_checkpoint_reader(self, store: CampaignStore, trial: dict, spec: dict):
        """Build a strictly read-only checkpoint reader wrapping ``actions.read_checkpoint`` when available."""
        actions_mod = _actions_module()
        if actions_mod is None or not hasattr(actions_mod, "read_checkpoint"):
            return None

        def _reader(trial: dict | None = None, path: Path | None = None, attempt: int | None = None):
            div_factor = float((spec.get("online") or {}).get("divergence_factor", 3.0))
            if path is not None:
                res = actions_mod.read_checkpoint(
                    trial=trial, state_path=path, attempt=attempt,
                    campaign_dir=store.dir, divergence_factor=div_factor,
                )
                return {
                    "path": Path(res.get("path") or path),
                    "step": res.get("step"),
                    "attempt": res.get("attempt", attempt),
                    "state": res.get("state_metadata") or {},
                    "verified": bool(res.get("integrity_ok")),
                    "manifest_digest": res.get("manifest_digest"),
                    "error": res.get("integrity_error"),
                    "evidence_ref": (res.get("evidence_refs") or [None])[0],
                }
            if trial is not None:
                res = actions_mod.read_checkpoint(
                    trial=trial, campaign_dir=store.dir, divergence_factor=div_factor,
                )
                verified_list, corrupted_list = [], []
                for item in res.get("available_states") or []:
                    detail = actions_mod.read_checkpoint(
                        trial=trial, state_path=item["path"], attempt=item.get("attempt"),
                        campaign_dir=store.dir, divergence_factor=div_factor,
                    )
                    entry = {
                        "path": Path(detail.get("path") or item["path"]),
                        "step": detail.get("step", item.get("step")),
                        "attempt": detail.get("attempt", item.get("attempt")),
                        "state": detail.get("state_metadata") or {},
                        "verified": bool(detail.get("integrity_ok")),
                        "manifest_digest": detail.get("manifest_digest") or item.get("manifest_digest"),
                        "error": detail.get("integrity_error"),
                        "evidence_ref": (detail.get("evidence_refs") or [None])[0],
                    }
                    (verified_list if entry["verified"] else corrupted_list).append(entry)
                return {"verified": verified_list, "corrupted": corrupted_list}
            return None

        return _reader

    def _judge_attempt(self, store, trial, attempt, spec, split, eval_fp):
        """Publish the verified result and its continuation before executing any follow-up action."""
        from .actions import collect_metrics

        record = store.load_attempt_verdict(trial["trial_id"], attempt["attempt"])
        if record and "resolution" in record:
            return record
        # Old trial.json may already include counters/rollback for this attempt. Reconstruct the
        # inputs from its predecessors only when an authoritative resolution is unavailable.
        prior = [a for a in trial["attempts"] if a["attempt"] < attempt["attempt"]]
        earlier_rollbacks = [r for r in trial.get("rollbacks", []) if r.get("failed_attempt", 0) < attempt["attempt"]]
        trial = {**trial, "rollbacks": earlier_rollbacks}
        counters = verifier.initial_counters({"attempts": prior})
        counters["judgment_rounds"] = len(prior)
        # A retry/rollback is charged when its own attempt has been dispatched.
        counters["infra_retries"] += int(attempt.get("cause") == "retry")
        counters["recovery_attempts"] += int(attempt.get("cause") == "rollback")
        run_dir = Path(attempt["run_dir"])
        result = read_json(run_dir / "result.json")
        collected = collect_metrics(attempt, campaign_dir=store.dir, trial_id=trial["trial_id"],
                                    attempt_no=attempt["attempt"])
        failure = attempt.get("failure") or {}
        paging = self._paging_share(attempt) if failure.get("kind") == "hang" else None
        if paging is not None:
            failure.update(category="platform", gpu_memory_share=paging)

        # Snapshot checkpoint verification BEFORE any cleanup or next attempt.
        snap_fn = getattr(state_mod, "snapshot_state_verification", None)
        checkpoint_states = snap_fn(trial, campaign_dir=store.dir) if snap_fn is not None else None
        checkpoint_reader = self._build_checkpoint_reader(store, trial, spec)

        cur_doc = store.load()
        all_trials = store.trials()
        used_budget = _budget_snapshot(all_trials, state=cur_doc["state"], spec=spec)
        used_budget["attempt_time_available"] = effective_trial_timeout_s(
            spec, all_trials, trial["phase"], state=cur_doc["state"])

        reflection = verifier.evaluate_reflection_step(
            trial, attempt, result,
            spec=spec, split=split, trials=all_trials,
            budget_info=used_budget,
            stop_requested=cur_doc["state"].get("stop_requested", False),
            paging_share=paging,
            checkpoint_reader=checkpoint_reader,
            counters=counters,
            code_hash=trial.get("code_hash") or attempt.get("code_hash"),
        )
        counters = reflection["counters"]

        # Build & persist per-attempt versioned verdict/evidence record BEFORE recovery state cleanup!
        budget_block = {
            "phase": trial.get("phase") or "unknown",
            "remaining_trials": max(0, int(spec["budget"]["max_trials"]) - used_budget["trials_started"]),
            "remaining_seconds": max(0.0, float(spec["budget"]["wall_time_s"]) - used_budget["run_s"]),
            "used_trials": used_budget["trials_started"],
            "used_seconds": used_budget["run_s"],
            "max_trials": spec["budget"]["max_trials"],
            "wall_time_s": spec["budget"]["wall_time_s"],
            "attempt_run_s": attempt.get("run_s"),
            "attempt_lock_wait_s": attempt.get("lock_wait_s"),
            "phase_budget": (used_budget.get("by_phase") or {}).get(trial.get("phase")),
        }
        rt_for_record = None
        if reflection.get("rollback_target") is not None:
            rt_for_record = {k: v for k, v in reflection["rollback_target"].items() if k != "plan"}
        attempt_verdict_rec = build_attempt_verdict(
            campaign_id=store.campaign_id,
            trial=trial,
            attempt=attempt,
            spec=spec,
            split=split,
            verdict=reflection["verdict"],
            decision=reflection["decision"],
            inference=reflection["inference"],
            budget=budget_block,
            stop=reflection["stop"],
            rollback_target=rt_for_record,
            verification=reflection["verification"],
            unknowns=reflection["unknowns"],
            judgment_round=counters["judgment_rounds"],
            counters=counters,
            evaluator=eval_fp,
            campaign_dir=store.dir,
            checkpoint_states=checkpoint_states,
            run_dir=run_dir,
        )
        attempt_verdict_rec["resolution"] = {
            "verdict": reflection["verdict"],
            "summary": collected.get("summary") or summarize_attempt(run_dir),
            "next_attempt": reflection["next_attempt"],
            "rollback_plan": (reflection.get("rollback_target") or {}).get("plan"),
            "events": reflection["events"],
        }
        store.save_attempt_verdict(trial["trial_id"], attempt["attempt"], attempt_verdict_rec, emit_event=True)
        return attempt_verdict_rec

    @staticmethod
    def _apply_attempt_decision(store, trial, attempt, record):
        resolution = record["resolution"]
        decision = record["decision"]
        counters = record["counters"]
        trial["counters"] = counters
        attempt["judgment_round"] = record["judgment_round"]
        attempt["decision"] = decision

        def emit(event_type, **fields):
            fields.pop("trial_id", None)
            fields.pop("attempt", None)
            store.attempt_event_once(event_type, trial["trial_id"], attempt["attempt"],
                                     judgment_round=record["judgment_round"], **fields)

        for item in resolution.get("events") or []:
            fields = dict(item)
            event_type = fields.pop("kind")
            if event_type == "retry_skipped" and "retry_kind" in fields:
                fields["kind"] = fields.pop("retry_kind")
            emit(event_type, **fields)

        action = decision["action"]
        next_attempt = resolution["next_attempt"]
        if action == "retry_infra":
            failure = attempt.get("failure") or {}
            emit("retry", kind=failure.get("kind"),
                 message=failure.get("message"), evidence_ref=record["stop"].get("evidence_ref"))
        elif action == "rollback_resume":
            plan = resolution["rollback_plan"]
            if not any(r.get("failed_attempt") == attempt["attempt"] for r in trial.get("rollbacks", [])):
                trial.setdefault("rollbacks", []).append({**plan, "failed_attempt": attempt["attempt"]})
            emit("rollback", failure=plan["kind"], from_step=plan["from_step"], from_attempt=plan["from_attempt"],
                 lr_before=plan["lr_before"], lr=plan["lr"], reason=plan["reason"],
                 evidence_ref=(plan.get("checkpoint_verification") or {}).get("evidence_ref"))
        elif action == "fallback_verified_config":
            trial["fallback"] = record["rollback_target"]
            emit("config_fallback", target_trial_id=trial["fallback"].get("target_trial_id"),
                 reason=trial["fallback"].get("reason"))
        elif action in ("stop_max_rounds", "stop_budget_exhausted"):
            trial["reflection_stop_reason"] = decision["reason"]
            emit("reflection_stop", action=action, reason=decision["reason"])
        return next_attempt

    def _run_trial(self, store: CampaignStore, trial: dict) -> None:
        doc = store.load()
        spec = doc["spec"]
        split = doc["state"]["provenance"].get("split") or {}
        eval_fp = (doc["state"].get("provenance") or {}).get("evaluator") or evaluator_fingerprint(
            self.repo_root, module=self.eval_module,
        )
        def should_stop():
            return bool(store.load()["state"].get("stop_requested"))

        def on_finding(item: dict):
            fid = f"verifier:{item['kind']}:{item['trial_id']}"
            finding = {"id": fid, "agent": "verifier", "kind": item["kind"], "message": item["message"],
                       "trial_id": item["trial_id"], "severity": "warning", "evidence": [], "data": item}
            store.update_state(lambda s: s.setdefault("findings", {}).setdefault(fid, finding))
            store.event("finding", **finding)

        attempts = trial.get("attempts") or []
        attempt = attempts[-1] if attempts else None
        next_attempt = {"cause": "first", "overrides": None} if attempt is None else None

        while True:
            if next_attempt is not None:
                cap = effective_trial_timeout_s(spec, store.trials(), trial["phase"], state=store.load()["state"])
                reason = None
                if cap <= 0 or should_stop():
                    reason = "停止请求或本阶段剩余训练时间已用完"
                else:
                    trial["effective_timeout_s"] = cap
                    try:
                        attempt = self._start_attempt_via_action(
                            store, trial, len(trial.get("attempts") or []) + 1, split=split, next_attempt=next_attempt,
                        )
                    except CampaignError as exc:
                        reason = str(exc)
                if reason:
                    if attempt is None:
                        trial.update(status="skipped", skip_reason=reason, finished_unix_s=time.time())
                        store.save_trial(trial)
                        store.event("skip", trial_id=trial["trial_id"], reason=reason, phase=trial["phase"])
                        return
                    trial["reflection_stop_reason"] = reason
                    store.attempt_event_once("reflection_stop", trial["trial_id"], attempt["attempt"], reason=reason)
                    break
                next_attempt = None

            if attempt["status"] == "running":
                cap = attempt.get("timeout_s") or trial.get("effective_timeout_s") or spec["budget"]["trial_timeout_s"]
                wait_spec = {**spec, "budget": {**spec["budget"], "trial_timeout_s": cap}}
                attempt = self.executor.wait(store, trial, attempt, wait_spec, should_stop=should_stop,
                                             on_finding=on_finding, abort=self._closing.is_set)
                if attempt["status"] == "running":
                    return

            record = self._judge_attempt(store, trial, attempt, spec, split, eval_fp)
            next_attempt = self._apply_attempt_decision(store, trial, attempt, record)
            if next_attempt is None:
                break
            store.save_trial(trial)

        # Guarded temporary state cleanup AFTER all per-attempt verdicts are safely persisted.
        self._drop_states(trial, store=store, doc=store.load())

        run_dir = Path(attempt["run_dir"])
        result = read_json(run_dir / "result.json")
        resolution = record["resolution"]
        counters = record["counters"]
        verdict = resolution["verdict"]
        summary = resolution["summary"]
        run_id = make_run_id(store.campaign_id, trial["trial_id"], attempt["attempt"])
        trial_result = {
            "schema_version": 1, "run_id": run_id,
            "trial_id": trial["trial_id"], "attempt": attempt["attempt"], "phase": trial["phase"],
            "fingerprint": trial["fingerprint"], "origin": trial["origin"], "resolved_config": trial["resolved_args"],
            "command": (read_json(run_dir / "command.json") or {}).get("command"), "status": attempt["status"],
            "verdict": verdict, "metrics": (result or {}).get("metrics") or {},
            "counters": dict(counters),
            "resources": {"memory": (result or {}).get("memory"), **{k: summary.get(k) for k in (
                "gpu_util_median", "data_share", "mem_peak_mb", "mem_share", "host_overhead_share", "throttled")}},
            "timing": {"run_s": attempt.get("run_s"), "lock_wait_s": attempt.get("lock_wait_s"),
                       **((result or {}).get("timing") or {})},
            "paths": {"run_dir": str(run_dir), "result": str(run_dir / "result.json"),
                      "metrics": str(run_dir / "metrics.jsonl"), "resources": str(run_dir / "resources.jsonl"),
                      "log": str(run_dir / "train.log"),
                      "attempt_verdict": str(run_dir / "attempt_verdict.json")},
            "failure": categorized_failure(attempt.get("failure")), "job_id": attempt.get("job_id"),
            "dispatch_id": attempt.get("dispatch_id"),
        }
        write_json(run_dir / "verdict.json", verdict)
        write_json(run_dir / "trial_result.json", trial_result)
        trial.update(
            status="done" if verdict["status"] != "cancelled" else "cancelled",
            verdict=verdict,
            counters=dict(counters),
            finished_unix_s=time.time(),
            result={
                "metrics": trial_result["metrics"], "summary": summary, "timing": trial_result["timing"],
                "data": (result or {}).get("data"), "memory": (result or {}).get("memory"),
                "samples": (result or {}).get("samples"), "backend": (result or {}).get("backend"),
                "epochs": (result or {}).get("epochs"),
                "epochs_completed": (result or {}).get("epochs_completed"),
                "stopped_early": bool((result or {}).get("stopped_early")),
                "early_stop": verdict.get("early_stop"),
            },
        )
        store.attempt_event_once("verdict", trial["trial_id"], attempt["attempt"], run_id=run_id,
                                 judgment_round=counters["judgment_rounds"], **verdict,
                                 objective=(trial_result["metrics"] or {}).get(spec["objective"]["metric"]))
        if verdict["status"] == "failed" and verdict.get("kind") == "oom":
            kb = self._knowledge_for(store, store.load())
            fact = kb.record_oom(spec["task"], trial["resolved_args"], evidence=str(run_dir),
                                 code_hash=trial.get("code_hash"))
            store.attempt_event_once("note", trial["trial_id"], attempt["attempt"], source="memory",
                                     title="经验库新增显存不足记录", text=fact.get("fact"))
        if record["decision"]["action"] == "derive_oom":
            self._derive_after_oom(store, trial)
        store.save_trial(trial)
        if verdict["status"] == "failed" and verdict.get("kind") in ("nan", "diverged", "oom"):
            self._decision_point(store, None, f"failure:{verdict['kind']}:{trial['trial_id']}")

    def _wait_evaluation_job(self, store: CampaignStore, job_id: str, timeout: float) -> bool:
        """Wait for the job to release its resources, including on a user stop or timeout."""
        deadline = time.monotonic() + timeout
        while True:
            current = self.jobs.get(job_id)
            if current is None or current["status"] in FINISHED:
                return True
            if current["status"] != "stopping" and (
                    store.load()["state"].get("stop_requested") or time.monotonic() >= deadline):
                self.jobs.stop(job_id)
            if self._closing.wait(self.poll_s):
                return False  # recover and reattach on startup

    @staticmethod
    def _eval_job_timing(job: dict | None, out_dir: Path) -> tuple[float, float]:
        """Compute ``(gpu_cost_s, lock_wait_s)`` for an evaluation job."""
        eval_doc = read_json(out_dir / "evaluation.json") or read_json(out_dir / "drive" / "summary.json") or {}
        actions_mod = _actions_module()
        if actions_mod is not None and hasattr(actions_mod, "_eval_gpu_timing"):
            gpu_s, wait_s = actions_mod._eval_gpu_timing(out_dir, job, eval_doc)
            if gpu_s and gpu_s > 0.0:
                return float(gpu_s), float(wait_s or 0.0)
        timing = eval_doc.get("timing") if isinstance(eval_doc.get("timing"), dict) else {}
        run_s = timing.get("run_s")
        wait_s = float(timing.get("lock_wait_s") or 0.0)
        if run_s is None and isinstance(job, dict):
            started = job.get("started_unix_s")
            finished = job.get("finished_unix_s")
            if isinstance(started, (int, float)) and isinstance(finished, (int, float)) and finished >= started:
                run_s = float(finished - started)
        return float(run_s or 0.0), wait_s

    def _evaluate_test_set(self, store: CampaignStore, ev: Evidence) -> bool:
        """Score the final recommendation, baseline, and screening diagnostics on the held-out split.

        The test set never takes part in ranking or confirmation; this is the final, independent check.
        """
        baseline = [t for t in ev.valid() if ev.is_baseline(t)]
        others = [t for t in ev.ranked() if not ev.is_baseline(t)]
        groups = {"baseline": baseline}
        if others:
            key = ev.accuracy_key(others[0])
            groups["best"] = [t for t in ev.valid() if ev.accuracy_key(t) == key]
        confirmation = reporter.confirmation(ev)
        recommended = reporter.confirmation_trials(ev, confirmation["recommended"], confirmation["seeds"])
        included = {t["trial_id"] for trials in groups.values() for t in trials}
        extras = [t for t in recommended.values() if t["trial_id"] not in included]
        if extras:
            groups["recommended"] = extras
        items = []
        for group, trials in groups.items():
            for t in trials:
                attempt = (t.get("attempts") or [{}])[-1]
                items.append({"key": t["trial_id"], "group": group, "args": t["resolved_args"],
                              "checkpoint": str(Path(attempt.get("run_dir", "")) / "checkpoints" / "best")})
        if not items:
            return True
        out_dir = store.report_dir / "test-eval"
        cur_state = store.load()["state"]
        existing_job_id = cur_state.get("test_eval_job_id")
        eval_round = int(cur_state.get("test_eval_round") or 0)
        scope = "test" if eval_round == 0 else f"test:r{eval_round}"
        actions_mod = _actions_module()
        dispatch_id = (
            cur_state.get("test_eval_dispatch_id")
            or (state_mod.make_dispatch_id("eval", campaign_id=store.campaign_id, scope=scope)
                if hasattr(state_mod, "make_dispatch_id") else f"eval:{store.campaign_id}:{scope}")
        )
        job = self.jobs.get(existing_job_id) if existing_job_id else None
        already_done_on_disk = bool(existing_job_id and job is None and (out_dir / "evaluation.json").is_file())
        eval_res = None

        if not already_done_on_disk:
            if actions_mod is not None and hasattr(actions_mod, "run_evaluation") and eval_round == 0:
                eval_res = actions_mod.run_evaluation(
                    self.jobs, store, items=items, split="test", evaluator="evaluate_donkey",
                    dispatch_id=dispatch_id, python=self.python, module=self.eval_module,
                    repo_root=self.repo_root, out_dir=out_dir, model_selection_locked=True,
                    wait=False, poll_s=self.poll_s, timeout_s=EVAL_TIMEOUT_S,
                    should_stop=lambda: bool(store.load()["state"].get("stop_requested")),
                    abort=self._closing.is_set,
                )
                if eval_res.get("status") == "cancelled" and not eval_res.get("job_id"):
                    return True
                job_id = eval_res.get("job_id")
                if job_id:
                    store.update_state(lambda s: s.update(test_eval_dispatch_id=dispatch_id))
                if job_id and not eval_res.get("adopted"):
                    store.event("test_eval", status="started", job_id=job_id, dispatch_id=dispatch_id,
                                items=len(items))
                if job_id and not (eval_res.get("adopted") and self.jobs.get(job_id) is None
                                   and (out_dir / "evaluation.json").is_file()):
                    if not self._wait_evaluation_job(store, job_id, EVAL_TIMEOUT_S):
                        return False
            else:
                if job is None:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    write_json(out_dir / "items.json", {"split": "test", "items": items})
                    job = store.start_evaluation_job(lambda: self.jobs.submit(
                        job_type="single", label=f"AutoPilot · {store.campaign_id} · 测试集评估",
                        task="donkey_resnet18_single", run_dir=out_dir,
                        command=[self.python, "-m", self.eval_module, "--items", str(out_dir / "items.json"),
                                 "--out", str(out_dir / "evaluation.json"), "--run-dir", "{run_dir}"],
                        extra={"campaign_id": store.campaign_id, "record_resources": False,
                               "dispatch_id": dispatch_id}))
                    if job is None:
                        return True
                    store.event("test_eval", status="started", job_id=job["id"], dispatch_id=dispatch_id,
                                items=len(items))
                job_id = job["id"]
                if not self._wait_evaluation_job(store, job_id, EVAL_TIMEOUT_S):
                    return False
        else:
            job_id = existing_job_id

        payload = read_json(out_dir / "evaluation.json") or {}
        by_key = {r["key"]: r for r in payload.get("results") or []}
        finished_job = self.jobs.get(job_id) if job_id else None
        if (eval_res is not None and eval_res.get("status") in FINISHED
                and float(eval_res.get("gpu_cost_s") or 0.0) > 0.0):
            gpu_cost_s = float(eval_res["gpu_cost_s"])
            lock_wait_s = float(eval_res.get("lock_wait_s") or 0.0)
        else:
            gpu_cost_s, lock_wait_s = self._eval_job_timing(finished_job, out_dir)
        if job_id and hasattr(state_mod, "bind_dispatch_job"):
            state_mod.bind_dispatch_job(
                store.dir, dispatch_id, job_id=job_id, run_dir=out_dir,
                status="succeeded" if payload and not (payload.get("failures") or []) else "failed",
                extra={"gpu_cost_s": gpu_cost_s, "lock_wait_s": lock_wait_s},
            )
        eval_fp = (eval_res or {}).get("evaluator_fingerprint") or evaluator_fingerprint(
            self.repo_root, module=self.eval_module,
        )
        summary = {
            "split": "test", "job_id": job_id, "dispatch_id": dispatch_id,
            "evaluator_fingerprint": eval_fp,
            "gpu_cost_s": gpu_cost_s, "run_s": gpu_cost_s, "lock_wait_s": lock_wait_s,
            "failures": payload.get("failures") or [], "groups": {},
        }
        for group, trials in groups.items():
            values = {t["trial_id"]: by_key[t["trial_id"]]["angle_mae"] for t in trials if t["trial_id"] in by_key}
            summary["groups"][group] = {
                "trials": [t["trial_id"] for t in trials], "angle_mae": values,
                "mean": sum(values.values()) / len(values) if values else None,
                "samples": next((by_key[k]["samples"] for k in values), None),
                "params": {k: v for k, v in effective_params(trials[0]).items() if k != "seed"} if trials else {}}

        def _save_test_eval(s):
            s.update(
                test_evaluation=summary, test_eval_job_id=None, test_eval_dispatch_id=None,
                test_eval_round=int(s.get("test_eval_round") or 0) + 1,
            )
            s["eval_gpu_s"] = float(s.get("eval_gpu_s") or 0.0) + gpu_cost_s
            s["eval_lock_wait_s"] = float(s.get("eval_lock_wait_s") or 0.0) + lock_wait_s

        store.update_state(_save_test_eval)
        store.event("test_eval", status="done" if payload else "failed", job_id=job_id, dispatch_id=dispatch_id,
                    gpu_cost_s=gpu_cost_s,
                    groups={g: v["mean"] for g, v in summary["groups"].items()}, failures=len(summary["failures"]))
        return True

    def _select_closed_loop_candidates(self, ev: Evidence, limit: int) -> list[tuple[str, dict]]:
        valid = ev.valid()
        baseline_trials = [t for t in valid if ev.is_baseline(t)]
        other_trials = [t for t in ev.ranked() if not ev.is_baseline(t)]
        selected: list[tuple[str, dict]] = []
        seen_ids: set[str] = set()
        if other_trials:
            best_trial = other_trials[0]
            selected.append(("best", best_trial))
            seen_ids.add(best_trial["trial_id"])
        if baseline_trials:
            ordered = sorted(
                baseline_trials,
                key=lambda t: ev.objective(t) if ev.minimize else -ev.objective(t),
            )
            base_trial = ordered[0]
            if base_trial["trial_id"] not in seen_ids:
                selected.append(("baseline", base_trial))
                seen_ids.add(base_trial["trial_id"])
        for t in ev.ranked():
            if len(selected) >= limit:
                break
            if t["trial_id"] not in seen_ids:
                selected.append((f"rank-{len(selected) + 1}", t))
                seen_ids.add(t["trial_id"])
        return selected[:limit]

    @staticmethod
    def _resolve_trial_model(attempt_dir: Path) -> tuple[str | None, str | None]:
        ckpt_dir = attempt_dir / "checkpoints"
        onnx_candidates = sorted(ckpt_dir.glob("best*.onnx"))
        if onnx_candidates:
            dyn = [p for p in onnx_candidates if p.name.endswith("_dynamic.onnx")]
            chosen = dyn[0] if dyn else onnx_candidates[0]
            return str(chosen), None
        best_stem = ckpt_dir / "best"
        if best_stem.with_suffix(".json").is_file() and best_stem.with_suffix(".npz").is_file():
            cfg = attempt_dir / "config.json"
            return str(best_stem), (str(cfg) if cfg.is_file() else None)
        return None, None

    def _evaluate_closed_loop(self, store: CampaignStore, ev: Evidence) -> bool:
        """Run optional closed-loop simulator checks on the winning candidate and baseline before pruning."""
        cl = dict(ev.spec.get("closed_loop") or {})
        selected = self._select_closed_loop_candidates(ev, int(cl.get("max_models", 2)))
        if not selected:
            return True

        existing_ids = dict(store.load()["state"].get("closed_loop_job_ids") or {})
        groups: dict[str, dict] = {}
        failures: list[dict] = []
        cl_root = store.report_dir / "closed-loop"
        total_cl_gpu_s = 0.0
        total_cl_wait_s = 0.0

        for group, trial in selected:
            if store.load()["state"].get("stop_requested"):
                break
            attempt = (trial.get("attempts") or [{}])[-1]
            attempt_dir = Path(attempt.get("run_dir", ""))
            model_path, cfg_path = self._resolve_trial_model(attempt_dir)
            if not model_path:
                err = f"{trial['trial_id']} 缺少可用模型产物（{attempt_dir / 'checkpoints'}）"
                groups[group] = {"trial_id": trial["trial_id"], "group": group, "status": "failed",
                                 "passed": False, "error": err,
                                 "params": {k: v for k, v in effective_params(trial).items() if k != "seed"}}
                failures.append({"group": group, "trial_id": trial["trial_id"], "error": err})
                continue

            item_dir = cl_root / f"{group}-{trial['trial_id']}"
            drive_out = item_dir / "drive"
            summary_path = drive_out / "summary.json"
            existing_job_id = existing_ids.get(group)
            job = self.jobs.get(existing_job_id) if existing_job_id else None
            already_done = bool(existing_job_id and job is None and summary_path.is_file())
            dispatch_id = (
                state_mod.make_dispatch_id("eval", campaign_id=store.campaign_id, scope=f"closed-loop:{group}")
                if hasattr(state_mod, "make_dispatch_id") else f"eval:{store.campaign_id}:closed-loop:{group}"
            )

            if not already_done:
                if job is None:
                    item_dir.mkdir(parents=True, exist_ok=True)
                    cmd = [
                        self.python, "-m", self.drive_module,
                        "--model", model_path,
                        "--speed", str(cl.get("speed_mph", 12.0)),
                        "--seconds", str(cl.get("seconds", 60.0)),
                        "--track", str(cl.get("track", "lake")),
                        "--device", str(cl.get("device", "auto")),
                        "--out", str(drive_out),
                    ]
                    if cl.get("sim"):
                        cmd += ["--sim", str(cl["sim"])]
                    if cfg_path:
                        cmd += ["--config", cfg_path]
                    job = store.start_evaluation_job(lambda: self.jobs.submit(
                        job_type="single",
                        label=f"AutoPilot · {store.campaign_id} · 闭环验证 ({group})",
                        task=ev.spec["task"],
                        run_dir=item_dir,
                        command=cmd,
                        extra={"campaign_id": store.campaign_id, "record_resources": False,
                               "dispatch_id": dispatch_id},
                    ), group=group)
                    if job is None:
                        break
                    store.event("closed_loop_eval", status="started", group=group,
                                trial_id=trial["trial_id"], job_id=job["id"], dispatch_id=dispatch_id)
                job_id = job["id"]
                if not self._wait_evaluation_job(store, job_id, float(cl.get("timeout_s", 600.0))):
                    return False
            else:
                job_id = existing_job_id

            g_gpu_s, g_wait_s = self._eval_job_timing(self.jobs.get(job_id) if job_id else None, item_dir)
            total_cl_gpu_s += g_gpu_s
            total_cl_wait_s += g_wait_s

            payload = read_json(summary_path) if summary_path.is_file() else None
            if payload:
                entry = {
                    "trial_id": trial["trial_id"],
                    "group": group,
                    "params": {k: v for k, v in effective_params(trial).items() if k != "seed"},
                    "model": model_path,
                    "job_id": job_id,
                    "dispatch_id": dispatch_id,
                    "gpu_cost_s": g_gpu_s,
                    "run_s": g_gpu_s,
                    "lock_wait_s": g_wait_s,
                    "status": payload.get("status"),
                    "passed": bool(payload.get("passed")),
                    "termination": payload.get("termination"),
                    "survival_s": payload.get("survival_s"),
                    "distance_units": payload.get("distance_units"),
                    "mean_abs_cte": payload.get("mean_abs_cte"),
                    "max_abs_cte": payload.get("max_abs_cte"),
                    "excursions": payload.get("excursions"),
                    "cte_coverage": payload.get("cte_coverage"),
                    "inference_p50_ms": payload.get("inference_p50_ms"),
                    "inference_p95_ms": payload.get("inference_p95_ms"),
                    "environment": payload.get("environment"),
                    "error": payload.get("error"),
                    "summary_path": str(summary_path),
                }
            else:
                cur = self.jobs.get(job_id) or {}
                err = cur.get("error") or f"闭环验证未生成 summary.json（job={job_id}, status={cur.get('status')}）"
                entry = {
                    "trial_id": trial["trial_id"],
                    "group": group,
                    "params": {k: v for k, v in effective_params(trial).items() if k != "seed"},
                    "model": model_path,
                    "job_id": job_id,
                    "dispatch_id": dispatch_id,
                    "gpu_cost_s": g_gpu_s,
                    "run_s": g_gpu_s,
                    "lock_wait_s": g_wait_s,
                    "status": "failed",
                    "passed": False,
                    "error": err,
                    "summary_path": str(summary_path),
                }
                failures.append({"group": group, "trial_id": trial["trial_id"], "error": err})
            groups[group] = entry

        summary = {
            "track": cl.get("track", "lake"),
            "sim": cl.get("sim"),
            "speed_mph": cl.get("speed_mph", 12.0),
            "seconds": cl.get("seconds", 60.0),
            "gpu_cost_s": total_cl_gpu_s,
            "run_s": total_cl_gpu_s,
            "lock_wait_s": total_cl_wait_s,
            "groups": groups,
            "failures": failures,
        }

        def record(state):
            state["closed_loop_evaluation"] = summary
            state["eval_gpu_s"] = float(state.get("eval_gpu_s") or 0.0) + total_cl_gpu_s
            state["eval_lock_wait_s"] = float(state.get("eval_lock_wait_s") or 0.0) + total_cl_wait_s
            if not state.get("stop_requested"):
                state["closed_loop_job_ids"] = {}

        stopped = store.update_state(record)["state"].get("stop_requested")
        store.event(
            "closed_loop_eval",
            status="cancelled" if stopped else ("partial" if failures else "done"),
            gpu_cost_s=total_cl_gpu_s,
            groups={g: {"passed": v.get("passed"), "mean_abs_cte": v.get("mean_abs_cte")} for g, v in groups.items()},
            failures=len(failures),
        )
        return True

    @staticmethod
    def _paging_share(attempt: dict) -> float | None:
        """The attempt's GPU memory share when it is high enough to explain a hang by paging, else None."""
        from .agents.gpu_monitor import PAGING_MEMORY

        summary = summarize_attempt(Path(attempt["run_dir"]))
        shares = [v for v in (summary.get("mem_share"), summary.get("device_mem_share")) if v is not None]
        return max(shares) if shares and max(shares) > PAGING_MEMORY else None

    def _drop_states(self, trial: dict, *, store: CampaignStore | None = None, doc: dict | None = None) -> None:
        """Clean temporary TrainingStates only when authorized by the confirmed retention policy;
        otherwise create a pending-confirmation item instead of deleting silently."""
        state_targets = [
            {
                "path": str(state_mod.states_dir(a)),
                "trial_id": trial.get("trial_id"),
                "attempt": a.get("attempt"),
                "phase": trial.get("phase"),
                "description": f"{trial.get('trial_id')} attempt-{a.get('attempt')} TrainingStates",
            }
            for a in trial.get("attempts") or []
            if a.get("run_dir") and state_mod.states_dir(a).is_dir()
        ]
        if not state_targets:
            return
        if store is None:
            drop_states(trial)
            return
        from .actions import request_guarded_cleanup

        spec = (doc or store.load())["spec"]
        request_guarded_cleanup(
            store, spec, target_kind="trial_states", targets=state_targets, source="executor",
            execute_fn=lambda targets: len(state_mod.remove_deletion_targets(targets)),
        )

    def _derive_after_oom(self, store, trial: dict) -> None:
        """E3: an OOM trial derives one trial with half the batch (disabled in controlled ablation mode)."""
        doc = store.load()
        delta = rollback.oom_proposal(trial, doc["spec"])
        if delta is None or (trial.get("origin") or {}).get("strategy") == "rollback":
            return
        params = {**effective_params(trial), **delta}
        origin = {"strategy": "rollback", "agent": "verifier", "source": "rule", "base_trial": trial["trial_id"],
                  "delta": delta, "kind": "accuracy", "finding_ids": [],
                  "rationale": f"{trial['trial_id']} 显存不足：batch {trial['params'].get('batch')} → {delta['batch']}",
                  "expected": "不再 OOM；精度需重新评估"}
        phase = trial["phase"] if trial["phase"] in ("explore", "exploit") else "exploit"
        record = next((t for t in store.trials() if (t.get("origin") or {}).get("strategy") == "rollback"
                       and t["origin"].get("base_trial") == trial["trial_id"]), None)
        if record is None:
            record, check = self._admit(store, doc, phase=phase, params=params, delta=delta, origin=origin)
        else:
            check = record["precheck"]
        store.attempt_event_once("oom_derived", trial["trial_id"], trial["attempts"][-1]["attempt"],
                                 derived=record["trial_id"] if record else None, delta=delta, precheck=check)

    def _decision_point(self, store, ev, reason: str) -> None:
        """Hook for the LLM advisor (after the baseline, after explore batches, after OOM/NaN failures)."""
        if self.advisor is None:
            return
        try:
            self.advisor.consult(self, store, reason)
        except Exception as exc:
            store.event("llm_error", reason=reason, error=f"{type(exc).__name__}: {exc}")

    # ---- the end of a campaign -------------------------------------------------------------------
    def _finalize(self, store: CampaignStore, status: str, reason: str | None) -> None:
        now = time.time()
        for trial in store.trials():
            if trial["status"] == "queued":
                trial.update(status="skipped", skip_reason=f"campaign 结束（{reason}）", finished_unix_s=now)
                store.save_trial(trial)

        def mark(state):
            state.update(status="stopping" if state.get("stop_requested") else "finishing",
                         finishing_as=status, finished_unix_s=now, pause_requested=False)
            if reason and not state.get("stop_reason"):
                state["stop_reason"] = reason
            for item in state.get("pending") or []:
                if item["status"] == "pending_confirmation" and item.get("kind") != "irreversible_operation":
                    item.update(status="expired", resolved_unix_s=now)

        store.update_state(mark)
        doc = store.load()
        ev = self._evidence(store, doc)
        ev.state["noise"] = noise(ev)
        self._commit(store, ev.state)
        if (status == "completed" and not doc["state"].get("stop_requested")
                and ((doc["state"].get("provenance") or {}).get("split") or {}).get("test_count")):
            if doc["state"].get("test_evaluation") is None:
                if not self._evaluate_test_set(store, ev):
                    return
                doc = store.load()
                ev = self._evidence(store, doc)
        if (status == "completed" and not doc["state"].get("stop_requested")
                and (doc["spec"].get("closed_loop") or {}).get("enabled")):
            if doc["state"].get("closed_loop_evaluation") is None:
                if not self._evaluate_closed_loop(store, ev):
                    return
                doc = store.load()
                ev = self._evidence(store, doc)
        if self._closing.is_set():
            return
        state = store.load()["state"]
        if state.get("stop_requested"):
            # Recovery can enter finishing after the stop was persisted but before an evaluation exited.
            job_ids = [state.get("test_eval_job_id"), *(state.get("closed_loop_job_ids") or {}).values()]
            for jid in job_ids:
                if jid and not self._wait_evaluation_job(store, jid, 0):
                    return
        self._prune_checkpoints(store, ev)
        if self.advisor is not None:
            self._decision_point(store, ev, "report")
            doc = store.load()
            ev = self._evidence(store, doc)

        def publish(state):
            if state.get("stop_requested") and status != "stopped":
                return  # the report was rendered while the stop request arrived
            state.update(status=status, finishing_as=status, stop_requested=False, test_eval_job_id=None,
                         closed_loop_job_ids={}, stop_reason=reason, report={"path": str(path),
                                                                            "generated_unix_s": time.time()})

        while True:
            state = store.load()["state"]
            if state.get("stop_requested"):
                status, reason = "stopped", "用户停止"
            else:
                reason = state.get("stop_reason") or reason
            ev.state.update(status=status, stop_reason=reason)
            path = self._write_report(store, ev)
            if store.update_state(publish)["state"]["status"] == status:
                break
        store.event("campaign", status=status, reason=reason, report=str(path))

    def _write_report(self, store: CampaignStore, ev: Evidence) -> Path:
        specialists = build_specialists(ev.spec["specialists"], repo_root=self.repo_root)
        status_map = {s.name: s.available(ev) for s in specialists}
        findings = list((ev.state.get("findings") or {}).values())
        sections = []
        for specialist in specialists:
            render = getattr(specialist, "report_section", None)
            if render is not None and status_map[specialist.name][0]:
                try:
                    text = render(ev, [f for f in findings if f.get("agent") == specialist.name])
                except Exception as exc:  # a broken section must not cost the report
                    text = f"### {specialist.label}\n\n- 生成失败：{type(exc).__name__}: {exc}\n"
                if text:
                    sections.append(text)
        return reporter.write(ev, store, llm_events=store.events(0, LLM_EVENT_KINDS), specialists_status=status_map,
                              sections=sections)

    def regenerate_report(self, cid: str) -> dict:
        """Re-render a finished campaign's report with the current rules.

        The specialists diagnose the recorded evidence again (findings are refreshed in place; no trial is
        started, recorded chains and decisions stay as they were), then report.md is written again.
        """
        store = self._existing(cid)
        doc = store.load()
        if doc["state"]["status"] not in ("completed", "stopped", "failed"):
            raise CampaignError("只有已结束的 campaign 能重新生成报告", 409)
        # The evidence summaries are recomputed from the run directories too (they are derived data).
        for trial in store.trials():
            attempts = trial.get("attempts") or []
            if trial.get("result") and attempts and Path(attempts[-1]["run_dir"]).is_dir():
                trial["result"]["summary"] = summarize_attempt(Path(attempts[-1]["run_dir"]))
                store.save_trial(trial)
        self._recheck_online_findings(store, doc)
        doc = store.load()
        ev = self._evidence(store, doc)
        ev.state["noise"] = noise(ev)
        known = ev.state.setdefault("findings", {})
        for specialist in build_specialists(doc["spec"]["specialists"], repo_root=self.repo_root):
            if not specialist.available(ev)[0]:
                continue
            try:
                found = specialist.diagnose(ev)
            except Exception as exc:  # a broken rule must not cost the report
                store.event("note", source="reporter", title=f"{specialist.name} 诊断出错", text=str(exc))
                continue
            for finding in found:
                first = (known.get(finding.id) or {}).get("first_seen_unix_s", time.time())
                known[finding.id] = {**finding.to_dict(), "first_seen_unix_s": first}
        store.update_state(lambda s: s.update(findings=known, noise=ev.state["noise"]))
        path = self._write_report(store, ev)
        store.update_state(lambda s: s.update(report={"path": str(path), "generated_unix_s": time.time(),
                                                      "regenerated": True}))
        store.event("note", source="reporter", title="重新生成报告", text="按当前规则重新诊断已记录的证据并重写报告")
        return self.report(cid)

    def _recheck_online_findings(self, store: CampaignStore, doc: dict) -> None:
        """Replay each trial's recorded attempts with the current online rules. A recorded online finding that no
        attempt reproduces stays in the record, marked retracted with the reason; the report lists it apart."""
        spec = doc["spec"]
        reproduced: dict[str, set] = {}
        for trial in store.trials():
            for attempt in trial.get("attempts") or []:
                run_dir = Path(attempt.get("run_dir") or "")
                if attempt.get("run_dir") and (run_dir / "metrics.jsonl").is_file():
                    found = replay_online_findings(run_dir, spec["online"], spec["budget"]["trial_timeout_s"])
                    reproduced.setdefault(trial["trial_id"], set()).update(f["kind"] for f in found)
        retracted = []

        def mark(state):
            for f in (state.get("findings") or {}).values():
                if (f.get("agent") != "verifier" or f.get("kind") not in ONLINE_FINDING_KINDS
                        or f.get("trial_id") not in reproduced):
                    continue
                if f["kind"] in reproduced[f["trial_id"]]:
                    f.pop("retracted", None)
                else:
                    f["retracted"] = "按当前在线规则重放该 trial 记录的 step 与 GPU 采样后不再出现"
                    retracted.append(f["id"])

        store.update_state(mark)
        if retracted:
            store.event("note", source="reporter", title="撤回在线发现",
                        text=f"重放后不再成立：{', '.join(sorted(retracted))}")

    def _prune_checkpoints(self, store: CampaignStore, ev: Evidence) -> None:
        """Keep the best models of the baseline and the top-k trials; unauthorized deletions generate a
        pending-confirmation item instead of deleting silently."""
        try:
            ret = state_mod.normalize_retention_policy(ev.spec.get("retention"))
        except ValueError:
            ret = state_mod.normalize_retention_policy("require_confirmation")
        keep_top_val = ret.get("keep_top_k", KEEP_TOP)
        keep_top = KEEP_TOP if keep_top_val is None else int(keep_top_val)
        keep = set()
        if ret.get("keep_baseline", True):
            keep |= {t["trial_id"] for t in ev.trials if t.get("phase") == "baseline"}
        if keep_top_val is None:
            keep |= {t["trial_id"] for t in ev.trials}
        else:
            keep |= {t["trial_id"] for t in ev.ranked()[:keep_top]}

        targets: list[dict] = []
        for trial in ev.trials:
            for attempt in trial.get("attempts") or []:
                ckpt = Path(attempt["run_dir"]) / "checkpoints"
                if not ckpt.is_dir():
                    continue
                if trial["trial_id"] in keep:
                    for path in ckpt.glob("checkpoint.*"):
                        targets.append({
                            "path": str(path), "trial_id": trial["trial_id"], "attempt": attempt.get("attempt"),
                            "phase": trial.get("phase"), "resume_only": True, "is_dir": False,
                            "description": f"{trial['trial_id']} resume checkpoint {path.name}",
                        })
                else:
                    targets.append({
                        "path": str(ckpt), "trial_id": trial["trial_id"], "attempt": attempt.get("attempt"),
                        "phase": trial.get("phase"), "resume_only": False, "is_dir": True,
                        "description": f"{trial['trial_id']} attempt-{attempt.get('attempt')} checkpoints",
                    })

        if not targets:
            return

        from .actions import request_guarded_cleanup

        res = request_guarded_cleanup(
            store, ev.spec, target_kind="checkpoints", targets=targets, keep_trial_ids=keep, source="executor",
            execute_fn=lambda items: len(state_mod.remove_deletion_targets(items)),
        )
        removed = res["executed_count"]

        if removed:
            store.event("note", source="executor", title="清理断点",
                        text=f"保留基线与前 {keep_top} 名的最佳模型，删除其余 {removed} 个尝试的断点")
