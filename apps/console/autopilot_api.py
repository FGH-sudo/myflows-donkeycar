"""AutoPilot routes of the training console (spec §9 + reflection / paired ablation extensions).

``/api/autopilot/*`` serves the console pages; ``/api/autopilot/agent/*`` serves the dsh tool server only and
requires the token generated at console start (see apps/console/autopilot_agent_api.py).
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse

from apps.autopilot import comparison as comparison_mod
from apps.autopilot import replay as replay_mod
from apps.autopilot import reporter as reporter_mod
from apps.autopilot import state as state_mod
from apps.autopilot.agents import build_specialists
from apps.autopilot.files import read_json, write_json
from apps.autopilot.memory import valid_campaign_id
from apps.autopilot.planner import confirm_seeds
from apps.autopilot.service import ACTIVE as ACTIVE_CAMPAIGN_STATUSES
from apps.autopilot.service import AutoPilotService, CampaignError
from apps.autopilot.spec import (
    MODES,
    RETENTION_PRESETS,
    SPECIALISTS,
    STRATEGIES,
    TASKS,
    SpecError,
    build_paired_experiment,
    default_spec,
    is_controlled,
    validate_spec,
)
from apps.common.datasets import list_datasets

from .api import SafeJSONResponse, _sse

RETENTION_PRESET_LABELS: dict[str, dict[str, str]] = {
    "keep_baseline_and_top_k": {
        "label": "保留基线与前 K 名（默认）",
        "description": "trial 结束后清理临时 TrainingState；campaign 结束后仅保留人工基线与排名前 K 名的最佳模型。",
    },
    "keep_all": {
        "label": "全部保留（不自动清理）",
        "description": "保留所有 TrainingState 与模型检查点，任何删除均需操作者手动确认。",
    },
    "keep_states_prune_models": {
        "label": "保留回滚状态、裁剪非前 K 模型",
        "description": "保留所有 trial 的临时 TrainingState 便于事后复核，仅裁剪非基线且非前 K 名的模型检查点。",
    },
    "require_confirmation": {
        "label": "全部清理均需人工确认",
        "description": "未提前授权自动删除；临时 TrainingState 清理与检查点裁剪均生成待确认项并展示影响范围。",
    },
}

EXPERIMENT_KIND_META: dict[str, dict[str, str]] = {
    "feedback_ablation": {
        "label": "实验 A：逐轮反馈消融",
        "description": "固定 62 组候选池与初始顺序；对照组按冻结顺序运行，实验组依据每轮 Finding 与规则动态改序池内未运行配置。",
    },
    "search_ablation": {
        "label": "实验 B：TPE vs 同分布随机搜索",
        "description": "同一连续对数均匀 lr 范围、batch 集合与共同预热样本，关闭规则改序与自适应回滚，仅比较搜索算法。",
    },
}


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except CampaignError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    except SpecError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _validate_group_id(group_id: str, *, status: int = 404) -> str:
    if not valid_campaign_id(group_id):
        raise HTTPException(status, "实验组 group_id 无效")
    return group_id


def _comparisons_root(service: AutoPilotService) -> Path:
    return service.root / "comparisons"


def _comparison_dir(service: AutoPilotService, group_id: str) -> Path:
    _validate_group_id(group_id, status=404)
    root = _comparisons_root(service).resolve()
    target = (root / group_id).resolve()
    if target.parent != root:
        raise HTTPException(404, "实验组目录无效")
    return target


def _enrich_pending_item(item: dict) -> dict:
    out = dict(item)
    if out.get("kind") == "irreversible_operation" or out.get("category"):
        render_fn = getattr(reporter_mod, "render_irreversible_impact", None)
        if callable(render_fn):
            try:
                out["impact_markdown"] = render_fn(out)
            except Exception:
                pass
    return out


def _single_campaign_preview(raw: dict, repo_root: Path) -> dict:
    payload = dict(raw or {})
    payload.setdefault("created_by", "user")
    spec = validate_spec(payload, repo_root)
    space = spec["space"]
    strategy = spec["strategy"]
    budget = spec["budget"]
    base = spec["baseline"]
    exp = spec.get("experiment") or {}
    controlled = is_controlled(spec)

    keys = sorted(space.keys())
    grid_size = 1
    for vals in space.values():
        grid_size *= max(1, len(vals))
    continuous = strategy["name"] in ("tpe", "random_search") and len(space.get("lr") or []) > 1
    pool = exp.get("candidate_pool")
    pool_size = len(pool) if isinstance(pool, list) else (None if continuous else grid_size)

    baseline_seeds = list(base["seeds"])
    c_seeds = confirm_seeds(spec)
    screen_seed = exp.get("screen_seed")
    if screen_seed is None:
        screen_seed = baseline_seeds[0]
    baseline_trials = len(baseline_seeds)
    search_trial_budget = (
        budget.get("search_trial_budget")
        if budget.get("search_trial_budget") is not None
        else strategy.get("max_candidates")
    )
    extra_base_confirm = sum(1 for s in c_seeds if s not in baseline_seeds)
    confirm_top_k = int((spec.get("confirm") or {}).get("top_k", 2))
    confirm_trial_budget = (
        budget.get("confirm_trial_budget")
        if budget.get("confirm_trial_budget") is not None
        else (confirm_top_k * len(c_seeds) + extra_base_confirm if confirm_top_k > 0 else 0)
    )
    retention = state_mod.normalize_retention_policy(spec.get("retention"), mode=spec["mode"])
    preset_key = retention.get("preset") or "keep_baseline_and_top_k"
    retention_meta = RETENTION_PRESET_LABELS.get(preset_key, {})

    varying_factor = None
    if controlled:
        if exp.get("kind") == "feedback_ablation":
            varying_factor = "逐轮反馈改序开关（开启）" if exp.get("feedback_reordering") else "逐轮反馈改序开关（关闭·冻结顺序）"
        elif exp.get("kind") == "search_ablation":
            varying_factor = f"搜索策略（{strategy['name']}）"

    return {
        "spec": spec,
        "controlled": controlled,
        "varying_factor": varying_factor,
        "search_space": {
            "keys": keys,
            "lr_bounds": [min(space["lr"]), max(space["lr"])],
            "lr_values": list(space["lr"]),
            "batch": list(space["batch"]),
            "grid_size": grid_size,
            "pool_size": pool_size,
            "continuous": continuous,
            "strategy": strategy["name"],
            "max_candidates": strategy["max_candidates"],
        },
        "seeds": {
            "search_seed": exp.get("search_seed") if exp.get("search_seed") is not None else strategy.get("seed", 0),
            "baseline_seeds": baseline_seeds,
            "screen_seed": screen_seed,
            "confirm_seeds": c_seeds,
        },
        "phase_budget": {
            "baseline_trials": baseline_trials,
            "search_trial_budget": search_trial_budget,
            "confirm_trial_budget": confirm_trial_budget,
            "confirm_candidate_trials": confirm_top_k * len(c_seeds),
            "confirm_baseline_extra_trials": extra_base_confirm,
            "total_max_trials": budget["max_trials"],
            "search_seconds_budget": budget.get("search_seconds_budget"),
            "confirm_seconds_budget": budget.get("confirm_seconds_budget"),
            "eval_seconds_budget": budget.get("eval_seconds_budget"),
            "total_wall_time_s": budget["wall_time_s"],
            "trial_timeout_s": budget["trial_timeout_s"],
            "explicit_phase_split": bool(
                controlled
                or budget.get("search_trial_budget") is not None
                or budget.get("search_seconds_budget") is not None
                or budget.get("confirm_trial_budget") is not None
            ),
        },
        "retention": {
            **retention,
            "label": retention_meta.get("label", preset_key),
            "description": retention_meta.get("description", ""),
        },
    }


def _discover_comparisons(service: AutoPilotService) -> dict[str, dict[str, Any]]:
    """Find comparison manifests both from ``runs/autopilot/comparisons/<group_id>/manifest.json``
    and auto-discovered from campaigns tagged with ``spec.experiment.group_id``."""
    groups: dict[str, dict[str, Any]] = {}
    comp_root = _comparisons_root(service)
    if comp_root.is_dir():
        for child in sorted(comp_root.iterdir()):
            if not child.is_dir() or not valid_campaign_id(child.name):
                continue
            manifest = read_json(child / "manifest.json")
            if isinstance(manifest, dict) and isinstance(manifest.get("pairs"), list):
                gid = manifest.get("group_id") or child.name
                if not valid_campaign_id(gid):
                    continue
                groups[gid] = {
                    "group_id": gid,
                    "source": "saved",
                    "dir": child,
                    "manifest": manifest,
                    "has_saved_comparison": (child / "comparison.json").is_file(),
                    "has_saved_report": (child / "report.md").is_file(),
                }

    # Auto-discover paired campaigns created without an explicit manifest file.
    by_group: dict[str, list[dict]] = {}
    for cid in service.campaign_ids():
        try:
            doc = service.store(cid).load()
        except (FileNotFoundError, KeyError, CampaignError):
            continue
        spec = doc.get("spec") or {}
        exp = spec.get("experiment") or {}
        gid = exp.get("group_id")
        if isinstance(gid, str) and valid_campaign_id(gid) and gid not in groups:
            by_group.setdefault(gid, []).append(doc)

    for gid, docs in by_group.items():
        by_seed: dict[int, dict[str, Any]] = {}
        kind = None
        title = None
        for doc in docs:
            spec = doc.get("spec") or {}
            exp = spec.get("experiment") or {}
            kind = kind or exp.get("kind") or "search_ablation"
            title = title or spec.get("title") or gid
            sseed = int(exp.get("search_seed") if exp.get("search_seed") is not None else (spec.get("strategy") or {}).get("seed", 0))
            arm = exp.get("arm") or "control"
            entry = by_seed.setdefault(sseed, {"search_seed": sseed, "arm_order": []})
            entry[arm] = spec["campaign_id"]
            if arm not in entry["arm_order"]:
                entry["arm_order"].append(arm)
        pairs = [by_seed[k] for k in sorted(by_seed) if "control" in by_seed[k] and "treatment" in by_seed[k]]
        if not pairs:
            continue
        manifest = {
            "group_id": gid,
            "kind": kind,
            "title": title,
            "pairs": pairs,
        }
        groups[gid] = {
            "group_id": gid,
            "source": "discovered",
            "dir": comp_root / gid,
            "manifest": manifest,
            "has_saved_comparison": False,
            "has_saved_report": False,
        }
    return groups


def _validate_manifest_campaigns(service: AutoPilotService, manifest: dict) -> None:
    pairs = manifest.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise HTTPException(422, "manifest.pairs 必须是非空列表")
    for idx, pair in enumerate(pairs):
        if not isinstance(pair, dict):
            raise HTTPException(422, f"manifest.pairs[{idx}] 必须是 JSON 对象")
        if "control" not in pair or "treatment" not in pair:
            raise HTTPException(422, f"manifest.pairs[{idx}] 必须包含 control 和 treatment")
        for arm in ("control", "treatment", "reference"):
            cid = pair.get(arm)
            if cid is None:
                continue
            if not valid_campaign_id(cid):
                raise HTTPException(422, f"无效的 campaign_id：{cid}")
            if not service.store(cid).exists():
                raise HTTPException(404, f"campaign 不存在：{cid}")


def _start_paired_sequence(service: AutoPilotService, group_id: str, ordered_cids: list[str]) -> tuple[list[str], list[str]]:
    """Start the first campaign immediately and advance remaining arms serially in rotated order.

    Waiting for each campaign to leave ``ACTIVE`` before starting the next prevents concurrent driver
    threads from interleaving trials across arms or accumulating cross-campaign queue-wait time.
    """
    if not ordered_cids:
        return [], []
    first = ordered_cids[0]
    _call(service.start_campaign, first, source="console:paired")
    queued = list(ordered_cids[1:])
    if not queued:
        return [first], []

    closing = getattr(service, "_closing", None)
    poll_s = min(max(float(getattr(service, "poll_s", 0.5)), 0.05), 0.5)

    def _runner() -> None:
        prev_cid = first
        for next_cid in queued:
            while True:
                if closing is not None and closing.is_set():
                    return
                try:
                    prev = service.get_campaign(prev_cid)
                except CampaignError:
                    return
                status = prev.get("status")
                if status not in ACTIVE_CAMPAIGN_STATUSES:
                    if status == "paused":
                        # Respect user pause on the current arm before advancing.
                        if closing is not None:
                            if closing.wait(poll_s):
                                return
                        else:
                            time.sleep(poll_s)
                        continue
                    break
                if closing is not None:
                    if closing.wait(poll_s):
                        return
                else:
                    time.sleep(poll_s)
            if closing is not None and closing.is_set():
                return
            try:
                nxt = service.get_campaign(next_cid)
                if nxt.get("status") == "draft":
                    service.start_campaign(next_cid, source="console:paired")
            except CampaignError:
                return
            prev_cid = next_cid

    thread = threading.Thread(target=_runner, name=f"autopilot-paired-{group_id}", daemon=True)
    thread.start()
    return [first], queued


def build_autopilot_router(service: AutoPilotService, *, dsh_host=None) -> APIRouter:
    router = APIRouter(prefix="/api/autopilot", default_response_class=SafeJSONResponse)

    @router.get("/defaults")
    def defaults():
        specialists = build_specialists(list(SPECIALISTS), repo_root=service.repo_root)
        availability = {}
        for specialist in specialists:
            ok, why = specialist.available(None)
            availability[specialist.name] = {"label": SPECIALISTS[specialist.name], "available": ok, "reason": why}
        retention_presets = {
            key: {
                **state_mod.normalize_retention_policy(key),
                "label": RETENTION_PRESET_LABELS.get(key, {}).get("label", key),
                "description": RETENTION_PRESET_LABELS.get(key, {}).get("description", ""),
            }
            for key in RETENTION_PRESETS
        }
        return {
            "spec": default_spec("dev"),
            "formal": default_spec("formal"),
            "tasks": [{"task": k, "label": v["label"], "metrics": v["metrics"]} for k, v in TASKS.items()],
            "modes": MODES,
            "strategies": list(STRATEGIES),
            "specialists": availability,
            "datasets": list_datasets(service.repo_root),
            "llm_available": bool(dsh_host is not None and dsh_host.status().get("llm_ready")),
            "retention_presets": retention_presets,
            "irreversible_categories": state_mod.IRREVERSIBLE_CATEGORY_META,
            "experiment_kinds": EXPERIMENT_KIND_META,
            "experiment_presets": {
                "feedback_ablation": {
                    "kind": "feedback_ablation",
                    "mode": "dev",
                    "search_seeds": [0, 1, 2],
                    "baseline_seeds": [1, 2],
                    "screen_seed": 1,
                    "confirm_seeds": [101, 102],
                    "lr_min": 1e-4,
                    "lr_max": 1e-3,
                    "lr_grid_count": 21,
                    "batches": [1, 2, 4],
                    "search_trial_budget": 6,
                    "confirm_top_k": 1,
                    "trial_timeout_s": 1800,
                    "retention": "keep_baseline_and_top_k",
                },
                "search_ablation": {
                    "kind": "search_ablation",
                    "mode": "dev",
                    "search_seeds": [0, 1, 2],
                    "baseline_seeds": [1, 2],
                    "screen_seed": 1,
                    "confirm_seeds": [101, 102],
                    "lr_min": 1e-4,
                    "lr_max": 1e-3,
                    "batches": [1, 2, 4],
                    "search_trial_budget": 6,
                    "warm_start_count": 3,
                    "include_reference": False,
                    "confirm_top_k": 1,
                    "trial_timeout_s": 1800,
                    "retention": "keep_baseline_and_top_k",
                },
            },
        }

    @router.get("/campaigns")
    def campaigns():
        return service.list_campaigns()

    @router.post("/campaigns/preview")
    def preview_single(body: dict = Body(...)):
        return _call(_single_campaign_preview, body, service.repo_root)

    @router.post("/campaigns")
    def create(body: dict = Body(...)):
        return _call(service.create_campaign, body, created_by="user", source="console")

    @router.post("/experiments/preview")
    def preview_paired(body: dict = Body(...)):
        cfg = {k: v for k, v in (body or {}).items() if k != "auto_start"}
        return _call(build_paired_experiment, cfg, service.repo_root)

    @router.post("/experiments/paired")
    def create_paired(body: dict = Body(...)):
        if not isinstance(body, dict):
            raise HTTPException(422, "配对实验配置必须是 JSON 对象")
        auto_start = bool(body.get("auto_start", False))
        cfg = {k: v for k, v in body.items() if k != "auto_start"}
        preview = _call(build_paired_experiment, cfg, service.repo_root)

        # Pre-check collisions before writing anything to disk so creation stays clean.
        for item in preview["campaigns"]:
            cid = item["campaign_id"]
            if _call(service.store, cid).exists():
                raise HTTPException(409, f"campaign 已存在：{cid}")

        created: list[dict] = []
        for item in preview["campaigns"]:
            spec_payload = {k: v for k, v in item["spec"].items() if k != "schema_version"}
            created.append(_call(service.create_campaign, spec_payload, created_by="user", source="console"))

        group_id = preview["group_id"]
        comp_dir = _comparison_dir(service, group_id)
        comp_dir.mkdir(parents=True, exist_ok=True)
        write_json(comp_dir / "manifest.json", preview["manifest"])

        ordered_cids = [cid for block in preview["execution_order"] for cid in block["campaign_ids"]]
        started_ids: list[str] = []
        queued_ids: list[str] = []
        if auto_start and ordered_cids:
            started_ids, queued_ids = _start_paired_sequence(service, group_id, ordered_cids)

        return {
            "group_id": group_id,
            "kind": preview["kind"],
            "title": preview["title"],
            "varying_factor": preview["varying_factor"],
            "manifest": preview["manifest"],
            "preview": preview,
            "campaigns": created,
            "started_campaign_ids": started_ids,
            "queued_campaign_ids": queued_ids,
            "execution_queue": ordered_cids,
        }

    @router.get("/campaigns/{cid}")
    def detail(cid: str):
        return _call(service.get_campaign, cid)

    @router.patch("/campaigns/{cid}")
    def update(cid: str, body: dict = Body(...)):
        return _call(service.update_campaign, cid, body, source="console")

    @router.post("/campaigns/{cid}/start")
    def start(cid: str):
        return _call(service.start_campaign, cid, source="console")

    @router.post("/campaigns/{cid}/resume")
    def resume(cid: str):
        return _call(service.start_campaign, cid, source="console")

    @router.post("/campaigns/{cid}/pause")
    def pause(cid: str):
        return _call(service.pause_campaign, cid, source="console")

    @router.post("/campaigns/{cid}/stop")
    def stop(cid: str):
        return _call(service.stop_campaign, cid, source="console")

    @router.get("/campaigns/{cid}/trials")
    def trials(cid: str):
        return _call(service.trials, cid)

    @router.post("/campaigns/{cid}/trials/{tid}/stop")
    def stop_trial(cid: str, tid: str):
        return _call(service.stop_trial, cid, tid, source="console")

    @router.get("/campaigns/{cid}/replay")
    def replay_campaign_route(cid: str, force_replay: bool = Query(False)):
        store = _call(service._existing, cid)
        try:
            return replay_mod.replay_campaign(store.dir.resolve(), force_replay=force_replay)
        except FileNotFoundError as exc:
            raise HTTPException(404, f"campaign 档案不存在：{cid}") from exc

    @router.get("/campaigns/{cid}/trials/{tid}/attempts")
    def trial_attempts(cid: str, tid: str, force_replay: bool = Query(False)):
        store = _call(service._existing, cid)
        try:
            store.trial_dir(tid)
        except ValueError as exc:
            raise HTTPException(404, f"trial_id 无效：{tid}") from exc
        if store.load_trial(tid) is None:
            raise HTTPException(404, f"trial 不存在：{tid}")
        try:
            return replay_mod.replay_trial(store.dir.resolve(), tid, force_replay=force_replay)
        except FileNotFoundError as exc:
            raise HTTPException(404, f"trial 不存在：{tid}") from exc

    @router.get("/campaigns/{cid}/trials/{tid}/attempts/{attempt_no}")
    def trial_attempt_detail(cid: str, tid: str, attempt_no: int, force_replay: bool = Query(False)):
        if attempt_no < 1:
            raise HTTPException(404, f"attempt 编号无效：{attempt_no}")
        store = _call(service._existing, cid)
        try:
            store.trial_dir(tid)
        except ValueError as exc:
            raise HTTPException(404, f"trial_id 无效：{tid}") from exc
        trial = store.load_trial(tid)
        if trial is None:
            raise HTTPException(404, f"trial 不存在：{tid}")
        known_attempts = {int(a["attempt"]) for a in (trial.get("attempts") or []) if isinstance(a.get("attempt"), int)}
        local_attempt_dir = store.attempt_dir(tid, attempt_no)
        if attempt_no not in known_attempts and not local_attempt_dir.is_dir():
            raise HTTPException(404, f"attempt 不存在：{tid}/attempt-{attempt_no}")
        try:
            return replay_mod.replay_attempt(store.dir.resolve(), tid, attempt_no, force_replay=force_replay)
        except FileNotFoundError as exc:
            raise HTTPException(404, f"attempt 不存在：{tid}/attempt-{attempt_no}") from exc

    @router.post("/campaigns/{cid}/evidence-slice")
    def evidence_slice(cid: str, body: dict = Body(...)):
        store = _call(service._existing, cid)
        if not isinstance(body, dict) or "evidence_ref" not in body:
            raise HTTPException(422, "请求体必须包含 evidence_ref")
        ref = body.get("evidence_ref")
        context_lines = body.get("context_lines", 3)
        max_lines = body.get("max_lines", 40)
        if isinstance(context_lines, bool) or not isinstance(context_lines, int) or context_lines < 0 or context_lines > 50:
            raise HTTPException(422, "context_lines 必须是 0～50 的整数")
        if isinstance(max_lines, bool) or not isinstance(max_lines, int) or max_lines < 1 or max_lines > 200:
            raise HTTPException(422, "max_lines 必须是 1～200 的整数")
        result = replay_mod.read_evidence_slice(store.dir.resolve(), ref, context_lines=context_lines, max_lines=max_lines)
        if result.get("error") == "evidence path escapes campaign directory":
            raise HTTPException(404, "证据路径超出 campaign 目录")
        return result

    @router.get("/campaigns/{cid}/findings")
    def findings(cid: str):
        return _call(service.findings, cid)

    @router.get("/campaigns/{cid}/pending")
    def pending(cid: str):
        items = _call(service.pending, cid)
        return [_enrich_pending_item(item) for item in items]

    @router.post("/campaigns/{cid}/irreversible")
    def request_irreversible(cid: str, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise HTTPException(422, "请求体必须是 JSON 对象")
        operation = body.get("operation")
        if not isinstance(operation, str) or not operation.strip():
            raise HTTPException(422, "operation 必须是非空字符串")
        payload = body.get("payload")
        if payload is not None and not isinstance(payload, dict):
            raise HTTPException(422, "payload 必须是 JSON 对象")
        category = body.get("category")
        if category is not None and (not isinstance(category, str) or category not in state_mod.IRREVERSIBLE_CATEGORIES):
            raise HTTPException(422, f"category 只能是 {', '.join(state_mod.IRREVERSIBLE_CATEGORIES)}")
        targets = body.get("targets")
        if targets is not None and not isinstance(targets, list):
            raise HTTPException(422, "targets 必须是列表")
        source = body.get("source") if isinstance(body.get("source"), str) and body.get("source").strip() else "console"
        item = _call(
            service.request_irreversible_operation,
            cid,
            operation=operation.strip(),
            payload=dict(payload or {}),
            category=category,
            targets=targets,
            source=source,
        )
        return _enrich_pending_item(item)

    @router.post("/campaigns/{cid}/pending/{pid}/confirm")
    def confirm(cid: str, pid: str):
        item = _call(service.resolve_pending, cid, pid, confirm=True, source="console")
        return _enrich_pending_item(item)

    @router.post("/campaigns/{cid}/pending/{pid}/reject")
    def reject(cid: str, pid: str):
        item = _call(service.resolve_pending, cid, pid, confirm=False, source="console")
        return _enrich_pending_item(item)

    @router.get("/campaigns/{cid}/events")
    def events(
        cid: str,
        since: int = Query(0, ge=0),
        kinds: str | None = None,
        enriched: bool = Query(False),
    ):
        rows = _call(service.events, cid, since, tuple(kinds.split(",")) if kinds else None)
        if not enriched:
            return rows
        store = _call(service._existing, cid)
        line_cache: dict[Path, dict[int, int]] = {}
        return [
            replay_mod.enrich_event(row, campaign_id=cid, campaign_dir=store.dir, _line_cache=line_cache)
            for row in rows
        ]

    @router.get("/campaigns/{cid}/report")
    def report(cid: str):
        return _call(service.report, cid)

    @router.post("/campaigns/{cid}/report")
    def regenerate_report(cid: str):
        return _call(service.regenerate_report, cid)

    @router.get("/campaigns/{cid}/report/figures/{name}")
    def figure(cid: str, name: str):
        store = _call(service._existing, cid)
        path = (store.report_dir / "figures" / name).resolve()
        if path.parent != (store.report_dir / "figures").resolve() or path.suffix != ".png" or not path.is_file():
            raise HTTPException(404, "图表不存在")
        return FileResponse(path, media_type="image/png")

    # ---- cross-campaign paired comparisons ----------------------------------------------------
    @router.get("/comparisons")
    def list_comparisons():
        discovered = _discover_comparisons(service)
        out = []
        for gid, entry in sorted(discovered.items(), reverse=True):
            manifest = entry["manifest"]
            pairs = manifest.get("pairs") or []
            cids: list[str] = []
            for p in pairs:
                for arm in ("control", "treatment", "reference"):
                    if p.get(arm) and p[arm] not in cids:
                        cids.append(p[arm])
            out.append({
                "group_id": gid,
                "kind": manifest.get("kind"),
                "title": manifest.get("title") or gid,
                "varying_factor": manifest.get("varying_factor"),
                "n_pairs": len(pairs),
                "campaign_ids": cids,
                "source": entry["source"],
                "has_saved_comparison": entry["has_saved_comparison"],
                "has_saved_report": entry["has_saved_report"],
                "manifest": manifest,
            })
        return out

    @router.get("/comparisons/{group_id}")
    def get_comparison(group_id: str, refresh: bool = Query(True)):
        _validate_group_id(group_id, status=404)
        discovered = _discover_comparisons(service)
        entry = discovered.get(group_id)
        if entry is None:
            raise HTTPException(404, f"配对实验组不存在：{group_id}")
        comp_dir = _comparison_dir(service, group_id)
        cached = None if refresh else comparison_mod.load_comparison(comp_dir)
        if cached is not None:
            result = cached
        else:
            manifest = entry["manifest"]
            _validate_manifest_campaigns(service, manifest)
            try:
                result = comparison_mod.compare_campaigns(service.root, manifest, repo_root=service.repo_root)
            except FileNotFoundError as exc:
                raise HTTPException(404, str(exc)) from exc
        figures_dir = comp_dir / "figures"
        figures = sorted(p.name for p in figures_dir.glob("*.png")) if figures_dir.is_dir() else []
        fig_rel = f"figures/{figures[0]}" if figures else None
        return {
            **result,
            "markdown": comparison_mod.render_comparison_markdown(result, figure_rel=fig_rel),
            "figures": figures,
        }

    @router.post("/comparisons/evaluate")
    def evaluate_comparison(body: dict = Body(...)):
        if not isinstance(body, dict):
            raise HTTPException(422, "请求体必须是 JSON 对象")
        save = bool(body.get("save", False))
        manifest = {k: v for k, v in body.items() if k != "save"}
        gid = manifest.get("group_id")
        if gid is not None:
            _validate_group_id(str(gid), status=422)
        _validate_manifest_campaigns(service, manifest)
        try:
            result = comparison_mod.compare_campaigns(service.root, manifest, repo_root=service.repo_root)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except (ValueError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc

        if save:
            target_gid = result["group_id"]
            _validate_group_id(target_gid, status=422)
            out_dir = _comparison_dir(service, target_gid)
            written = comparison_mod.write_comparison(result, out_dir, generate_figures=True)
            figures_dir = out_dir / "figures"
            figures = sorted(p.name for p in figures_dir.glob("*.png")) if figures_dir.is_dir() else []
            return {
                **result,
                "markdown": written["markdown"],
                "figures": figures,
                "saved_paths": {
                    "comparison_path": written["comparison_path"],
                    "manifest_path": written["manifest_path"],
                    "report_path": written["report_path"],
                    "figure_path": written["figure_path"],
                },
            }
        return {
            **result,
            "markdown": comparison_mod.render_comparison_markdown(result),
            "figures": [],
        }

    @router.get("/comparisons/{group_id}/figures/{name}")
    def comparison_figure(group_id: str, name: str):
        comp_dir = _comparison_dir(service, group_id)
        figures_dir = (comp_dir / "figures").resolve()
        path = (figures_dir / name).resolve()
        if path.parent != figures_dir or path.suffix != ".png" or not path.is_file():
            raise HTTPException(404, "图表不存在")
        return FileResponse(path, media_type="image/png")

    @router.get("/campaigns/{cid}/stream")
    async def stream(cid: str, request: Request, since: int = Query(0, ge=0)):
        store = _call(service._existing, cid)
        initial_since = since
        raw_last = request.headers.get("last-event-id")
        if raw_last is not None:
            try:
                parsed = int(raw_last.strip())
                if parsed >= 0:
                    initial_since = max(since, parsed)
            except ValueError:
                pass
        state = {"since": initial_since, "status": None}

        async def gen():
            loop = asyncio.get_running_loop()
            wakeup = asyncio.Event()

            def on_event(_row: dict) -> None:
                try:
                    loop.call_soon_threadsafe(wakeup.set)
                except RuntimeError:
                    pass

            store.listeners.append(on_event)
            try:
                while not await request.is_disconnected():
                    wakeup.clear()
                    rows = await asyncio.to_thread(service.events, cid, state["since"])
                    for row in rows:
                        state["since"] = row["seq"]
                        yield _sse("event", row, str(row["seq"]))
                    summary = await asyncio.to_thread(service._summary, store)
                    key = (summary["status"], summary["phase"], summary["trials"], summary["pending"])
                    if key != state["status"]:
                        state["status"] = key
                        yield _sse("summary", summary)
                    if summary["status"] in ("completed", "stopped", "failed", "draft", "paused"):
                        yield _sse("end", {"status": summary["status"]})
                        break
                    if not wakeup.is_set():
                        try:
                            await asyncio.wait_for(wakeup.wait(), timeout=5.0)
                        except asyncio.TimeoutError:
                            pass
            finally:
                try:
                    store.listeners.remove(on_event)
                except ValueError:
                    pass

        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    # ---- the embedded dsh web UI --------------------------------------------------------------
    @router.get("/dsh/status")
    def dsh_status(campaign: str | None = None):
        if dsh_host is None:
            return {"available": False, "llm_ready": False, "reason": "控制台未启用 dsh 接入"}
        if campaign:
            _call(service.store, campaign)
        return dsh_host.status(ensure_web=False)

    @router.post("/dsh/start")
    def dsh_start(body: dict = Body(default_factory=dict)):
        if dsh_host is None:
            raise HTTPException(409, "控制台未启用 dsh 接入")
        cid = (body or {}).get("campaign_id") or None
        if cid:
            if not _call(service.store, cid).exists():
                raise HTTPException(404, f"campaign 不存在：{cid}")
            dsh_host.context_campaign = cid
        return dsh_host.status(ensure_web=True)

    @router.post("/dsh/context")
    def dsh_context(body: dict = Body(default_factory=dict)):
        """The campaign the assistant page was opened for; tools use it when a call names no campaign."""
        if dsh_host is None:
            raise HTTPException(409, "控制台未启用 dsh 接入")
        cid = body.get("campaign_id") or None
        if cid and not _call(service.store, cid).exists():
            raise HTTPException(404, f"campaign 不存在：{cid}")
        dsh_host.context_campaign = cid
        return {"campaign_id": cid}

    @router.post("/dsh/restart")
    def dsh_restart():
        if dsh_host is None:
            raise HTTPException(409, "控制台未启用 dsh 接入")
        return dsh_host.restart_web()

    return router
