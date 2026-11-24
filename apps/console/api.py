"""FastAPI routes for the training console (REST + Server-Sent Events)."""

from __future__ import annotations

import asyncio
import json
import math
import sys
from pathlib import Path
from typing import Any

import psutil
from MyFlows.distributed.sync import max_socket_resnet_width
from MyFlows.layers.resnet import BASIC_RESNETS
from fastapi import APIRouter, Body, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse

from apps.common.datasets import list_datasets

from .closed_loop import ARCHIVE as CLOSED_LOOP_ARCHIVE
from .closed_loop import ClosedLoopArchive, ClosedLoopError
from .jobs import JobManager
from .presets import (
    MAX_WORKERS,
    MODE_LABELS,
    TASK_LABELS,
    ValidationError,
    conv_backends,
    distributed_presets,
    modes,
    native_library,
    single_job,
    single_presets,
    validate_distributed,
    validate_single,
)
from .readers import read_json, tail_text
from .registry import ACTIVE_STATUSES, RunRef, RunRegistry


MAX_LABEL_CHARS = 200


def _clean(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


class SafeJSONResponse(JSONResponse):
    def render(self, content: Any) -> bytes:
        return json.dumps(_clean(content), ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _sse(event: str, data: Any, event_id: str | None = None) -> str:
    prefix = f"id: {event_id}\n" if event_id is not None else ""
    return prefix + f"event: {event}\ndata: {json.dumps(_clean(data), ensure_ascii=False, separators=(',', ':'))}\n\n"


def _parse_cursor(raw: str | None) -> dict:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except ValueError:
        raise HTTPException(400, "cursor 必须是 JSON 对象")
    if not isinstance(value, dict):
        raise HTTPException(400, "cursor 必须是 JSON 对象")
    if any(type(v) is not int or v < 0 for v in value.values()):
        raise HTTPException(400, "cursor 的值必须是非负整数")
    return value


def _csv(raw: str | None, cast=str) -> list | None:
    if not raw:
        return None
    try:
        return [cast(x) for x in raw.split(",") if x.strip() != ""]
    except ValueError:
        raise HTTPException(400, f"参数格式错误：{raw}")


def build_router(*, registry: RunRegistry, jobs: JobManager, live, sampler, repo_root: Path,
                 archive_root: Path | None, python: str | None = None) -> APIRouter:
    router = APIRouter(prefix="/api", default_response_class=SafeJSONResponse)
    python = python or sys.executable
    closed_loop = ClosedLoopArchive(repo_root / CLOSED_LOOP_ARCHIVE)

    def ref_or_404(run_id: str) -> RunRef:
        ref = registry.resolve(run_id)
        if ref is None:
            raise HTTPException(404, f"运行不存在：{run_id}")
        return ref

    def pid_owners() -> dict[int, dict]:
        owners = {}
        for job in jobs.list():
            if job["status"] not in ("running", "stopping") or not job.get("pid"):
                continue
            base = {"job_id": job["id"], "label": job["label"]}
            try:
                root = psutil.Process(job["pid"])
                for proc in [root, *root.children(recursive=True)]:
                    owners[proc.pid] = dict(base)
            except psutil.NoSuchProcess:
                continue
            for rank_dir in Path(job["run_dir"]).glob("rank-*"):
                prepared = read_json(rank_dir / "prepare.json") or {}
                if prepared.get("pid") in owners:
                    owners[prepared["pid"]]["rank"] = int(rank_dir.name.split("-", 1)[1])
        return owners

    def gpu_payload(history_since: float | None = None, include_history: bool = True) -> dict:
        latest = live.latest()
        owners = pid_owners()
        if latest:
            latest = dict(latest)
            gpus = []
            for gpu in latest.get("gpus", []):
                gpu = dict(gpu)
                if gpu.get("processes"):
                    gpu["processes"] = [dict(p, owner=owners.get(p["pid"])) for p in gpu["processes"]]
                gpus.append(gpu)
            latest["gpus"] = gpus
        payload = {"backend": sampler.backend_name, "driver_version": sampler.driver_version,
                   "backend_errors": sampler.errors, "interval_s": live.interval_s, "latest": latest}
        if include_history:
            payload["history"] = [{k: r.get(k) for k in ("unix_s", "cpu_utilization_pct", "ram_used_bytes",
                                                         "ram_total_bytes", "gpus")} for r in live.history(history_since)]
        return payload

    # ---- health / gpu --------------------------------------------------------------
    @router.get("/health")
    def health():
        return {"ok": True, "gpu_backend": sampler.backend_name, "jobs": len(jobs.list())}

    @router.get("/gpu")
    def gpu():
        return gpu_payload()

    @router.get("/gpu/stream")
    async def gpu_stream(request: Request):
        async def gen():
            last = None
            while not await request.is_disconnected():
                latest = live.latest()
                if latest and latest.get("unix_s") != last:
                    last = latest.get("unix_s")
                    payload = await asyncio.to_thread(gpu_payload, None, False)
                    yield _sse("gpu", payload)
                await asyncio.sleep(max(0.2, live.interval_s / 2))
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    # ---- runs ------------------------------------------------------------------------
    @router.get("/sources")
    def sources():
        return registry.sources()

    @router.get("/framework-comparisons")
    def framework_comparisons():
        folder = repo_root / "docs/experiments/semester_2026_fall/frameworks"
        studies = []
        for path in sorted(folder.glob("*/summary.json")):
            data = read_json(path) or {}
            if data.get("task") != "framework_resnet18" or not isinstance(data.get("runs"), list):
                continue
            rows = []
            for run in data["runs"]:
                if run.get("status") != "succeeded" or run.get("mode") not in ("fixed", "e2e", "quality"):
                    continue
                epochs = run.get("epochs") or []
                resources = run.get("resources") or {}
                allocator = run.get("allocator") or {}
                rows.append({"framework": run["framework"], "mode": run["mode"], "seed": run["seed"],
                             "step_ms": run.get("median_step_ms"), "samples_per_s": run.get("samples_per_s"),
                             "val_mae": epochs[-1].get("val_angle_mae") if epochs else None,
                             "device_mib": resources.get("gpu_device_mib_sampled_peak"),
                             "allocator_mib": allocator.get("peak_used_mib"), "allocator_kind": allocator.get("allocator"),
                             "cpu_pct": resources.get("cpu_util_pct_mean"), "gpu_pct": resources.get("gpu_util_pct_median"),
                             "rss_bytes": resources.get("rss_bytes_sampled_peak"),
                             "curve": [[e["epoch"], e.get("val_angle_mae")] for e in epochs]})
            protocol = data.get("protocol") or {}
            if rows:
                studies.append({"id": path.parent.name, "runs": rows, "protocol":
                                {k: protocol.get(k) for k in ("architecture", "train", "val", "batch", "epochs", "seeds")}})
        return studies

    # ---- closed-loop evaluations (archived apps.eval.closed_loop outputs; read-only) -------------
    def closed_loop_call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ClosedLoopError as exc:
            raise HTTPException(exc.status, str(exc)) from exc

    @router.get("/closed-loop")
    def closed_loop_evaluations():
        return closed_loop.evaluations()

    @router.get("/closed-loop/{evaluation_id}")
    def closed_loop_detail(evaluation_id: str):
        return closed_loop_call(closed_loop.detail, evaluation_id)

    @router.get("/closed-loop/{evaluation_id}/trace")
    def closed_loop_trace(evaluation_id: str, model: str, scenario: str,
                          max_points: int = Query(1500, ge=2, le=5000)):
        return closed_loop_call(closed_loop.trace, evaluation_id, model, scenario, max_points)

    @router.get("/runs")
    def runs(source: str | None = None, kind: str | None = None, task: str | None = None, mode: str | None = None,
             status: str | None = None, q: str | None = None):
        items = registry.list_runs(source)
        if kind:
            items = [r for r in items if r.get("kind") == kind]
        if task:
            items = [r for r in items if r.get("task") == task]
        if mode:
            items = [r for r in items if r.get("mode") == mode]
        if status:
            items = [r for r in items if r.get("status") == status]
        if q:
            needle = q.lower()
            items = [r for r in items if needle in (r.get("label") or "").lower() or needle in r["id"].lower()]
        return items

    @router.get("/runs/{run_id:path}/steps")
    def run_steps(run_id: str, ranks: str | None = None, fields: str | None = None,
                  max_points: int = Query(3000, ge=0, le=200000), cursor: str | None = None):
        return registry.steps(ref_or_404(run_id), ranks=_csv(ranks, int), fields=_csv(fields),
                              max_points=max_points or None, cursor=_parse_cursor(cursor))

    @router.get("/runs/{run_id:path}/epochs")
    def run_epochs(run_id: str, cursor: str | None = None):
        return registry.rank_epochs(ref_or_404(run_id), cursor=_parse_cursor(cursor))

    @router.get("/runs/{run_id:path}/resources")
    def run_resources(run_id: str, max_points: int = Query(3000, ge=0, le=200000), cursor: str | None = None):
        return registry.resources(ref_or_404(run_id), max_points=max_points or None, cursor=_parse_cursor(cursor))

    @router.get("/runs/{run_id:path}/log")
    def run_log(run_id: str, tail_kb: int = Query(64, ge=1, le=4096)):
        ref = ref_or_404(run_id)
        path = registry.log_path(ref)
        return {"path": str(path) if path else None, "text": tail_text(path, tail_kb * 1024) if path else ""}

    @router.get("/runs/{run_id:path}/stream")
    async def run_stream(run_id: str, request: Request, cursor: str | None = None, fields: str | None = None,
                         interval_s: float = Query(1.0, ge=0.2, le=30),
                         max_points: int = Query(3000, ge=0, le=200000)):
        ref = ref_or_404(run_id)
        state = {"cursor": _parse_cursor(request.headers.get("last-event-id") or cursor)}
        field_list = _csv(fields)
        point_limit = max_points or None

        def collect():
            fresh = registry.resolve(run_id) or ref
            steps = registry.steps(fresh, fields=field_list, max_points=point_limit, cursor=state["cursor"])
            epochs = registry.rank_epochs(fresh, cursor=state["cursor"])
            resources = registry.resources(fresh, max_points=point_limit, cursor=state["cursor"])
            summary = registry.summary(fresh)
            data = registry.data(fresh)
            state["cursor"].update(steps["cursor"])
            state["cursor"].update(epochs["cursor"])
            state["cursor"].update(resources["cursor"])
            return {
                "steps": steps if any(len(s.get("x", [])) for s in steps["ranks"].values()) else None,
                "epochs": epochs if any(epochs["ranks"].values()) else None,
                "resources": resources if resources["series"]["t"] else None,
                "status": {"summary": summary, "ranks": data.series_ranks(),
                           "rank_status": data.rank_status(active=summary.get("status") in ACTIVE_STATUSES)},
                "cursor": dict(state["cursor"]),
            }

        async def gen():
            last_status = None
            sent_cursor = dict(state["cursor"])
            while not await request.is_disconnected():
                update = await asyncio.to_thread(collect)
                for key in ("steps", "epochs", "resources"):
                    if update[key] is not None:
                        # A reconnect may happen between event types; acknowledge
                        # only rows already sent to the browser.
                        sent_cursor.update(update[key]["cursor"])
                        yield _sse(key, update[key], json.dumps(sent_cursor, separators=(",", ":")))
                status = json.dumps(_clean(update["status"]), sort_keys=True, default=str)
                if status != last_status:
                    last_status = status
                    yield _sse("status", dict(update["status"], cursor=update["cursor"]))
                if update["status"]["summary"].get("status") not in ACTIVE_STATUSES:
                    yield _sse("end", {"status": update["status"]["summary"].get("status")})
                    break
                await asyncio.sleep(interval_s)
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @router.get("/runs/{run_id:path}")
    def run_detail(run_id: str):
        return registry.detail(ref_or_404(run_id))

    # ---- presets / jobs -----------------------------------------------------------------
    @router.get("/presets")
    def presets():
        return {
            "modes": modes(), "tasks": [{"task": t, "label": l} for t, l in TASK_LABELS.items()],
            "max_workers": MAX_WORKERS, "worker_choices": [1, 2, 4], "conv_backends": conv_backends(),
            "socket_max_widths": {arch: max_socket_resnet_width(arch) for arch in BASIC_RESNETS},
            "native_library": native_library(),
            "distributed": distributed_presets(repo_root, archive_root), "single": single_presets(repo_root),
            "datasets": list_datasets(repo_root),
        }

    @router.get("/datasets")
    def datasets():
        """Data sets a training job or a campaign may name: the default one and every collected one."""
        return list_datasets(repo_root)

    @router.get("/jobs")
    def list_jobs():
        return jobs.list()

    @router.post("/jobs")
    def submit_job(body: dict = Body(...)):
        job_type = body.get("type")
        label = body.get("label")
        if label is not None and (not isinstance(label, str) or len(label) > MAX_LABEL_CHARS):
            raise HTTPException(422, f"label 必须是不超过 {MAX_LABEL_CHARS} 个字符的字符串")
        try:
            if job_type == "distributed":
                config = validate_distributed(body.get("config") or {})
                label = body.get("label") or (
                    f"{config['task']} · {MODE_LABELS.get((config['mode'], config['transport']), config['mode'])}"
                    f" · {config['train_workers']}w")
                command = [python, "-m", "benchmark.distributed_experiment", "--config", "{config_path}",
                           "--out", "{run_dir}"]
                return jobs.submit(job_type="distributed", label=label, task=config["task"], command=command,
                                   config=config)
            if job_type == "single":
                args = validate_single(body.get("args") or {}, repo_root)
                return jobs.submit(**single_job(args, python, label=body.get("label")))
        except ValidationError as exc:
            raise HTTPException(422, str(exc))
        raise HTTPException(422, "type 必须是 distributed 或 single")

    @router.post("/jobs/{job_id}/stop")
    def stop_job(job_id: str):
        try:
            return jobs.stop(job_id)
        except KeyError:
            raise HTTPException(404, f"任务不存在：{job_id}")

    return router
