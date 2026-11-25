"""Unified bounded internal execution actions & guardrail wrappers (Work 2, P0·2).

Provides 4 bounded actions with explicit parameter/return schemas, raw evidence citations,
unknowns reporting, side-effect classification, and persistent ``dispatch_id`` idempotency:

1. ``start_training``  — bounded GPU job (delegates to ``Executor.submit`` / ``JobManager``)
2. ``collect_metrics`` — read-only cursor-based collection (delegates to ``OnlineMonitor`` / ``summarize_attempt``)
3. ``run_evaluation``  — bounded GPU job (delegates to ``apps.train.evaluate_donkey`` / ``apps.sim.udacity_drive``)
4. ``read_checkpoint`` — strictly read-only inspection (delegates to ``state.inspect_training_state`` / ``verify_training_state``)

Consumable by ``AutoPilotService``, the 5 specialist sub-agents, and ``Reporter``.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from apps.common.gpu_lock import acquired_unix_s, read_events as read_gpu_lock_events
from apps.console.presets import ValidationError, validate_single

from .evidence import summarize_attempt
from .executor import FINISHED
from .files import read_json, write_json
from .provenance import file_hash
from .state import (
    BUDGET_QUOTA_KEYS,
    IRREVERSIBLE_CATEGORIES,
    bind_dispatch_job,
    build_impact_preview,
    build_linked_campaign_spec,
    check_cleanup_authorization,
    classify_irreversible_request,
    create_irreversible_pending,
    drop_states,
    inspect_training_state,
    list_all_trial_states,
    lookup_dispatch,
    make_dispatch_id,
    record_dispatch_intent,
)
from .verifier import replay_online_findings

ACTION_SCHEMA_VERSION = 1

SIDE_EFFECT_READ_ONLY = "read_only"
SIDE_EFFECT_BOUNDED_JOB = "bounded_job"
SIDE_EFFECT_IRREVERSIBLE = "irreversible"

EVAL_DONKEY_MODULE = "apps.train.evaluate_donkey"
UDACITY_DRIVE_MODULE = "apps.sim.udacity_drive"

EVALUATOR_VERSIONS = {
    "evaluate_donkey": "evaluate_donkey:v1",
    "udacity_drive": "udacity_drive:v1",
}

EVAL_DONKEY_ALLOWED_SPLITS = ("train", "val", "test")
EVAL_DONKEY_WHITELIST = frozenset({"items", "out", "run_dir", "gpu_lock_timeout"})
CLOSED_LOOP_WHITELIST = frozenset({"sim", "track", "speed_mph", "seconds", "device", "timeout_s", "max_models"})
CLOSED_LOOP_TRACKS = ("lake", "jungle")
CLOSED_LOOP_DEVICES = ("auto", "cuda", "cpu")


# ---- Shared contract helpers (aligned with evidence.py & provenance.py) ------------------------

def _rel_or_str(path: Path, campaign_dir: Path | None) -> str:
    if campaign_dir is not None:
        try:
            return path.resolve().relative_to(Path(campaign_dir).resolve()).as_posix()
        except ValueError:
            pass
    return str(path)


def _make_evidence_ref(
    file: str | Path,
    *,
    step: int | None = None,
    line: int | None = None,
    field: str | None = None,
    value: Any = None,
    note: str | None = None,
    campaign_dir: Path | None = None,
) -> dict[str, Any]:
    path = Path(file)
    try:
        from . import evidence as _ev

        if hasattr(_ev, "make_evidence_ref"):
            return _ev.make_evidence_ref(
                _rel_or_str(path, campaign_dir),
                step=step,
                line=line,
                field=field,
                value=value,
                note=note,
                abs_path=str(path.resolve()) if path.exists() else str(path),
                campaign_dir=campaign_dir,
            )
    except Exception:
        pass
    return {
        "file": _rel_or_str(path, campaign_dir),
        "abs_path": str(path.resolve()) if path.exists() else str(path),
        "step": step,
        "line": line,
        "field": field,
        "value": value,
        "note": note,
    }


def _make_metric(
    value: Any,
    *,
    unit: str,
    source: str | None = None,
    evidence_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        from . import evidence as _ev

        if hasattr(_ev, "make_metric"):
            return _ev.make_metric(value, unit=unit, source=source, evidence_ref=evidence_ref)
    except Exception:
        pass
    clean_val = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None
    return {"value": clean_val, "unit": unit, "source": source, "evidence_ref": evidence_ref}


def _make_unknown(field: str, reason: str, *, source: str | None = None) -> dict[str, Any]:
    try:
        from . import evidence as _ev

        if hasattr(_ev, "make_unknown"):
            return _ev.make_unknown(field, reason, source=source)
    except Exception:
        pass
    return {"field": field, "reason": reason, "value": None, "source": source}


def _evaluator_fingerprint(repo_root: Path | None, module: str) -> dict[str, Any]:
    try:
        from . import provenance as _prov

        if hasattr(_prov, "evaluator_fingerprint"):
            fp = _prov.evaluator_fingerprint(repo_root or Path.cwd(), module=module)
            if isinstance(fp, dict) and fp.get("sha256"):
                return fp
    except Exception:
        pass
    mod_path: Path | None = None
    try:
        spec = importlib.util.find_spec(module)
        if spec and spec.origin and spec.origin not in ("built-in", "frozen"):
            mod_path = Path(spec.origin)
    except (ImportError, ValueError, AttributeError):
        mod_path = None
    if mod_path is None and repo_root is not None:
        candidate = Path(repo_root) / (module.replace(".", "/") + ".py")
        if candidate.is_file():
            mod_path = candidate
    return {
        "module": module,
        "path": str(mod_path) if mod_path else None,
        "sha256": file_hash(mod_path) if mod_path else None,
    }


def _envelope(
    action: str,
    *,
    ok: bool,
    side_effect: str,
    evidence_refs: list[dict[str, Any]] | None = None,
    unknowns: list[dict[str, Any]] | None = None,
    error: str | None = None,
    **fields: Any,
) -> dict[str, Any]:
    return {
        "schema_version": ACTION_SCHEMA_VERSION,
        "action": action,
        "ok": ok,
        "side_effect": side_effect,
        "evidence_refs": list(evidence_refs or []),
        "unknowns": list(unknowns or []),
        "error": error,
        "unix_s": time.time(),
        **fields,
    }


# ---- Action Registry & Schemas -----------------------------------------------------------------

ACTION_SPECS: dict[str, dict[str, Any]] = {
    "start_training": {
        "name": "start_training",
        "side_effect": SIDE_EFFECT_BOUNDED_JOB,
        "idempotent": True,
        "requires_dispatch_id": True,
        "requires_confirmation": False,  # Rules self-enqueue inside confirmed budget; dsh uses its own approval flow
        "existing_entry": "apps.autopilot.executor.Executor.submit / apps.console.jobs.JobManager",
        "description": "提交已预检配置的单次训练尝试到串行 GPU 队列；按持久化 dispatch_id 保证重启或重入时同一作业只提交一次。",
        "input_schema": {
            "type": "object",
            "required": ["trial", "attempt_no"],
            "properties": {
                "trial": {"type": "object", "description": "trial 记录（含 trial_id、resolved_args）"},
                "attempt_no": {"type": "integer", "minimum": 1},
                "config": {"type": ["object", "null"], "description": "可选覆盖/校验配置"},
                "split": {"type": ["object", "null"], "description": "campaign 固定数据划分描述"},
                "overrides": {"type": ["object", "null"], "description": "回滚或重试覆盖参数（经白名单校验）"},
                "cause": {"type": "string", "enum": ["first", "retry", "rollback"]},
                "dispatch_id": {"type": ["string", "null"], "description": "持久化派发标识；省略时按 campaign/trial/attempt 确定性生成"},
                "prechecked": {"type": "boolean", "description": "是否已通过预检"},
            },
        },
        "output_schema": {
            "type": "object",
            "required": ["schema_version", "action", "ok", "side_effect", "dispatch_id", "job_id", "run_dir", "status", "adopted"],
            "properties": {
                "dispatch_id": {"type": "string"},
                "job_id": {"type": ["string", "null"]},
                "run_dir": {"type": ["string", "null"]},
                "status": {"type": "string"},
                "job_status": {"type": ["string", "null"]},
                "adopted": {"type": "boolean"},
                "attempt": {"type": ["object", "null"]},
                "evidence_refs": {"type": "array"},
                "unknowns": {"type": "array"},
            },
        },
    },
    "collect_metrics": {
        "name": "collect_metrics",
        "side_effect": SIDE_EFFECT_READ_ONLY,
        "idempotent": True,
        "requires_dispatch_id": False,
        "requires_confirmation": False,
        "existing_entry": "apps.autopilot.verifier.OnlineMonitor / apps.autopilot.evidence.summarize_attempt",
        "description": "按游标只读采集训练与 GPU 指标（含单位、步数、原始文件行引用与显式缺测原因），相同游标可幂等重读。",
        "input_schema": {
            "type": "object",
            "required": ["attempt_or_run_dir"],
            "properties": {
                "attempt_or_run_dir": {"type": ["object", "string"], "description": "attempt 字典或运行目录路径"},
                "cursor": {"type": ["object", "null"], "description": "读取游标 {metrics_offset, resources_offset, log_offset, metrics_lines, resources_lines}"},
                "online_config": {"type": ["object", "null"], "description": "可选在线监控规则配置"},
                "trial_timeout_s": {"type": ["number", "null"]},
            },
        },
        "output_schema": {
            "type": "object",
            "required": ["schema_version", "action", "ok", "side_effect", "run_dir", "cursor", "next_cursor", "steps", "metrics", "summary"],
            "properties": {
                "run_dir": {"type": "string"},
                "cursor": {"type": "object"},
                "next_cursor": {"type": "object"},
                "steps": {"type": "integer"},
                "new_steps": {"type": "integer"},
                "latest_step": {"type": ["integer", "null"]},
                "metrics": {"type": "object"},
                "summary": {"type": "object"},
                "evidence_refs": {"type": "array"},
                "unknowns": {"type": "array"},
            },
        },
    },
    "run_evaluation": {
        "name": "run_evaluation",
        "side_effect": SIDE_EFFECT_BOUNDED_JOB,
        "idempotent": True,
        "requires_dispatch_id": True,
        "requires_confirmation": False,
        "existing_entry": "apps.train.evaluate_donkey / apps.sim.udacity_drive",
        "description": "用固定版本评测器和白名单参数评估已登记模型；独立测试集仅在选模锁定后允许运行，按 dispatch_id 幂等。",
        "input_schema": {
            "type": "object",
            "properties": {
                "items": {"type": ["array", "null"], "description": "evaluate_donkey 评估条目 [{key, checkpoint, args, group?}]"},
                "split": {"type": "string", "enum": ["train", "val", "test", "closed_loop"]},
                "evaluator": {"type": "string", "enum": ["evaluate_donkey", "udacity_drive"]},
                "evaluator_version": {"type": ["string", "null"]},
                "dispatch_id": {"type": ["string", "null"]},
                "model_selection_locked": {"type": ["boolean", "null"], "description": "选模是否已锁定（test split 必需）"},
                "closed_loop_config": {"type": ["object", "null"]},
            },
        },
        "output_schema": {
            "type": "object",
            "required": ["schema_version", "action", "ok", "side_effect", "dispatch_id", "evaluator", "evaluator_version", "split", "status", "samples", "metrics", "exit_code", "gpu_cost_s"],
            "properties": {
                "dispatch_id": {"type": "string"},
                "evaluator": {"type": "string"},
                "evaluator_version": {"type": "string"},
                "evaluator_fingerprint": {"type": "object"},
                "split": {"type": "string"},
                "job_id": {"type": ["string", "null"]},
                "adopted": {"type": "boolean"},
                "status": {"type": "string"},
                "exit_code": {"type": ["integer", "null"]},
                "samples": {"type": ["integer", "null"]},
                "metrics": {"type": "object"},
                "results": {"type": "array"},
                "failures": {"type": "array"},
                "gpu_cost_s": {"type": "number"},
                "lock_wait_s": {"type": ["number", "null"]},
                "evidence_refs": {"type": "array"},
                "unknowns": {"type": "array"},
            },
        },
    },
    "read_checkpoint": {
        "name": "read_checkpoint",
        "side_effect": SIDE_EFFECT_READ_ONLY,
        "idempotent": True,
        "requires_dispatch_id": False,
        "requires_confirmation": False,
        "existing_entry": "apps.autopilot.state.inspect_training_state / MyFlows.utils.checkpoint.verify_training_state",
        "description": "只读检查 TrainingState 的步数、清单摘要与完整性校验结果，永不修改磁盘状态（实际恢复由下一次 start_training 执行）。",
        "input_schema": {
            "type": "object",
            "properties": {
                "trial": {"type": ["object", "null"]},
                "attempt": {"type": ["integer", "null"]},
                "step": {"type": ["integer", "null"]},
                "state_path": {"type": ["string", "null"]},
                "anomaly_start_step": {"type": ["integer", "null"]},
            },
        },
        "output_schema": {
            "type": "object",
            "required": ["schema_version", "action", "ok", "side_effect", "found", "step", "manifest_digest", "integrity_ok"],
            "properties": {
                "found": {"type": "boolean"},
                "trial_id": {"type": ["string", "null"]},
                "attempt": {"type": ["integer", "null"]},
                "step": {"type": ["integer", "null"]},
                "path": {"type": ["string", "null"]},
                "manifest_digest": {"type": ["string", "null"]},
                "integrity_ok": {"type": "boolean"},
                "integrity_error": {"type": ["string", "null"]},
                "cleaned": {"type": "boolean"},
                "state_metadata": {"type": "object"},
                "compatible_with_anomaly": {"type": ["boolean", "null"]},
                "available_states": {"type": "array"},
                "evidence_refs": {"type": "array"},
                "unknowns": {"type": "array"},
            },
        },
    },
}


# ---- Action 1: start_training ------------------------------------------------------------------

def start_training(
    executor,
    store,
    trial: dict[str, Any],
    attempt_no: int,
    *,
    config: dict[str, Any] | None = None,
    split: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
    cause: str = "first",
    dispatch_id: str | None = None,
    prechecked: bool = True,
) -> dict[str, Any]:
    """Bounded training launch action with persistent ``dispatch_id`` idempotency."""
    if not prechecked:
        return _envelope(
            "start_training",
            ok=False,
            side_effect=SIDE_EFFECT_BOUNDED_JOB,
            error="训练配置未通过预检（prechecked=False），拒绝入队",
            dispatch_id=dispatch_id,
            job_id=None,
            run_dir=None,
            status="rejected",
            job_status=None,
            adopted=False,
            attempt=None,
            trial_id=trial.get("trial_id"),
            attempt_no=int(attempt_no),
            campaign_id=store.campaign_id,
            split_hash=(split or {}).get("split_hash"),
            code_hash=None,
        )

    if cause not in ("first", "retry", "rollback"):
        return _envelope(
            "start_training",
            ok=False,
            side_effect=SIDE_EFFECT_BOUNDED_JOB,
            error=f"非法 cause：{cause}（仅支持 first / retry / rollback）",
            dispatch_id=dispatch_id,
            job_id=None,
            run_dir=None,
            status="rejected",
            job_status=None,
            adopted=False,
            attempt=None,
            trial_id=trial.get("trial_id"),
            attempt_no=int(attempt_no),
            campaign_id=store.campaign_id,
            split_hash=(split or {}).get("split_hash"),
            code_hash=None,
        )

    repo_root = Path(getattr(getattr(executor, "jobs", None), "repo_root", Path.cwd()))
    if config is not None:
        try:
            validated = validate_single(dict(config), repo_root)
        except ValidationError as exc:
            return _envelope(
                "start_training",
                ok=False,
                side_effect=SIDE_EFFECT_BOUNDED_JOB,
                error=f"训练参数未通过白名单校验：{exc}",
                dispatch_id=dispatch_id,
                job_id=None,
                run_dir=None,
                status="rejected",
                job_status=None,
                adopted=False,
                attempt=None,
                trial_id=trial.get("trial_id"),
                attempt_no=int(attempt_no),
                campaign_id=store.campaign_id,
                split_hash=(split or {}).get("split_hash"),
                code_hash=None,
            )
        trial = dict(trial)
        trial["resolved_args"] = validated

    if not isinstance(trial.get("resolved_args"), dict):
        return _envelope(
            "start_training",
            ok=False,
            side_effect=SIDE_EFFECT_BOUNDED_JOB,
            error="缺少已校验的训练参数（resolved_args）",
            dispatch_id=dispatch_id,
            job_id=None,
            run_dir=None,
            status="rejected",
            job_status=None,
            adopted=False,
            attempt=None,
            trial_id=trial.get("trial_id"),
            attempt_no=int(attempt_no),
            campaign_id=store.campaign_id,
            split_hash=(split or {}).get("split_hash"),
            code_hash=None,
        )

    # Verify fixed split consistency when split is supplied
    if split and split.get("split_file") and trial["resolved_args"].get("split_file"):
        if str(Path(trial["resolved_args"]["split_file"])) != str(Path(split["split_file"])):
            try:
                same = Path(trial["resolved_args"]["split_file"]).resolve() == Path(split["split_file"]).resolve()
            except OSError:
                same = False
            if not same:
                return _envelope(
                    "start_training",
                    ok=False,
                    side_effect=SIDE_EFFECT_BOUNDED_JOB,
                    error="训练配置中的 split_file 与 campaign 固定划分不一致",
                    dispatch_id=dispatch_id,
                    job_id=None,
                    run_dir=None,
                    status="rejected",
                    job_status=None,
                    adopted=False,
                    attempt=None,
                    trial_id=trial.get("trial_id"),
                    attempt_no=int(attempt_no),
                    campaign_id=store.campaign_id,
                    split_hash=split.get("split_hash"),
                    code_hash=None,
                )

    resolved_dispatch_id = dispatch_id or make_dispatch_id(
        "start_training",
        campaign_id=store.campaign_id,
        trial_id=trial["trial_id"],
        attempt=attempt_no,
    )

    # Keep exact kwargs compatibility when Executor.submit is mocked in legacy tests (e.g. test_autopilot_e3.py).
    if dispatch_id is not None:
        attempt = executor.submit(
            store,
            trial,
            int(attempt_no),
            overrides=overrides,
            cause=cause,
            dispatch_id=resolved_dispatch_id,
        )
    else:
        attempt = executor.submit(store, trial, int(attempt_no), overrides=overrides, cause=cause)

    run_dir = Path(attempt["run_dir"]) if attempt.get("run_dir") else store.attempt_dir(trial["trial_id"], int(attempt_no))
    job = None
    jobs = getattr(executor, "jobs", None)
    if jobs is not None and attempt.get("job_id") and callable(getattr(jobs, "get", None)):
        job = jobs.get(attempt["job_id"])

    evidence_refs = []
    if (run_dir / "command.json").is_file():
        evidence_refs.append(
            _make_evidence_ref(
                run_dir / "command.json",
                field="dispatch_id",
                value=attempt.get("dispatch_id") or resolved_dispatch_id,
                campaign_dir=store.dir,
            )
        )
    if (store.dir / "dispatches.json").is_file():
        evidence_refs.append(
            _make_evidence_ref(
                store.dir / "dispatches.json",
                field=attempt.get("dispatch_id") or resolved_dispatch_id,
                value=attempt.get("job_id"),
                campaign_dir=store.dir,
            )
        )

    return _envelope(
        "start_training",
        ok=True,
        side_effect=SIDE_EFFECT_BOUNDED_JOB,
        evidence_refs=evidence_refs,
        unknowns=[],
        dispatch_id=attempt.get("dispatch_id") or resolved_dispatch_id,
        job_id=attempt.get("job_id"),
        run_dir=str(run_dir),
        status=attempt.get("status") or "running",
        job_status=(job or {}).get("status") or attempt.get("status"),
        adopted=bool(attempt.get("adopted", False)),
        attempt=attempt,
        trial_id=trial["trial_id"],
        attempt_no=int(attempt_no),
        campaign_id=store.campaign_id,
        split_hash=(split or {}).get("split_hash"),
        code_hash=attempt.get("code_hash"),
    )


# ---- Action 2: collect_metrics -----------------------------------------------------------------

def _read_jsonl_from_cursor(path: Path, byte_offset: int, start_line: int) -> tuple[list[tuple[int, dict]], int, int]:
    """Read complete JSONL lines from ``byte_offset`` without mutating anything.

    Returns ``([(line_no, row), ...], next_byte_offset, next_line_count)``.
    """
    if not path.is_file():
        return [], max(0, int(byte_offset)), max(0, int(start_line))
    size = path.stat().st_size
    offset = max(0, int(byte_offset))
    line_no = max(0, int(start_line))
    if size < offset:
        offset, line_no = 0, 0
    if size == offset:
        return [], offset, line_no

    rows: list[tuple[int, dict]] = []
    consumed = offset
    with path.open("rb") as f:
        f.seek(offset)
        raw = f.read()

    pos = 0
    while True:
        nl = raw.find(b"\n", pos)
        if nl == -1:
            break  # incomplete trailing line: leave for next poll
        chunk = raw[pos : nl + 1]
        consumed = offset + nl + 1
        pos = nl + 1
        line_no += 1
        text = chunk.strip()
        if not text:
            continue
        try:
            parsed = json.loads(text.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if isinstance(parsed, dict):
            rows.append((line_no, parsed))
    return rows, consumed, line_no


def _default_cursor(cursor: dict[str, Any] | None) -> dict[str, int]:
    src = dict(cursor or {})
    return {
        "metrics_offset": max(0, int(src.get("metrics_offset") or 0)),
        "resources_offset": max(0, int(src.get("resources_offset") or 0)),
        "log_offset": max(0, int(src.get("log_offset") or 0)),
        "metrics_lines": max(0, int(src.get("metrics_lines") or 0)),
        "resources_lines": max(0, int(src.get("resources_lines") or 0)),
    }


def collect_metrics(
    attempt_or_run_dir: dict[str, Any] | str | Path,
    *,
    cursor: dict[str, Any] | None = None,
    campaign_dir: Path | None = None,
    trial_id: str | None = None,
    attempt_no: int | None = None,
    online_config: dict[str, Any] | None = None,
    trial_timeout_s: float | None = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Read-only cursor-based collection of training & GPU metrics with citations and unknowns.

    Idempotent: calling with the same ``cursor`` returns the exact same incremental rows and
    metric snapshot without advancing any hidden internal state.
    """
    attempt_dict = attempt_or_run_dir if isinstance(attempt_or_run_dir, dict) else {}
    run_dir = Path(attempt_dict["run_dir"] if attempt_dict else attempt_or_run_dir)
    resolved_attempt = attempt_no if attempt_no is not None else attempt_dict.get("attempt")
    in_cursor = _default_cursor(cursor)

    metrics_path = run_dir / "metrics.jsonl"
    resources_path = run_dir / "resources.jsonl"
    result_path = run_dir / "result.json"
    effective_log = Path(log_path) if log_path else (
        Path(attempt_dict["log_path"]) if attempt_dict.get("log_path") else run_dir / "train.log"
    )

    # Read incremental slice from cursor
    inc_metrics, next_m_off, next_m_lines = _read_jsonl_from_cursor(
        metrics_path, in_cursor["metrics_offset"], in_cursor["metrics_lines"]
    )
    inc_resources, next_r_off, next_r_lines = _read_jsonl_from_cursor(
        resources_path, in_cursor["resources_offset"], in_cursor["resources_lines"]
    )

    next_log_off = in_cursor["log_offset"]
    if effective_log.is_file():
        log_size = effective_log.stat().st_size
        next_log_off = log_size if log_size >= in_cursor["log_offset"] else log_size

    next_cursor = {
        "metrics_offset": next_m_off,
        "resources_offset": next_r_off,
        "log_offset": next_log_off,
        "metrics_lines": next_m_lines,
        "resources_lines": next_r_lines,
    }

    # Also read full step/epoch line index for accurate summary & citations
    all_metrics_lines, _, _ = _read_jsonl_from_cursor(metrics_path, 0, 0)
    all_resource_lines, _, _ = _read_jsonl_from_cursor(resources_path, 0, 0)
    all_steps = [(ln, r) for ln, r in all_metrics_lines if r.get("kind") == "step"]
    all_epochs = [(ln, r) for ln, r in all_metrics_lines if r.get("kind") == "epoch"]

    step_rows = [{"line": ln, **r} for ln, r in inc_metrics if r.get("kind") == "step"]
    epoch_rows = [{"line": ln, **r} for ln, r in inc_metrics if r.get("kind") == "epoch"]
    resource_rows = [{"line": ln, **r} for ln, r in inc_resources]

    summary = summarize_attempt(run_dir) if run_dir.is_dir() else {"run_dir": str(run_dir), "steps": 0, "sources": {}}
    result = read_json(result_path) or {}
    result_metrics = result.get("metrics") or {}

    evidence_refs: list[dict[str, Any]] = []
    unknowns: list[dict[str, Any]] = []
    metrics: dict[str, dict[str, Any]] = {}

    latest_step_line, latest_step_row = all_steps[-1] if all_steps else (None, None)
    latest_step = latest_step_row.get("step") if isinstance((latest_step_row or {}).get("step"), int) else None
    latest_epoch_line, latest_epoch_row = all_epochs[-1] if all_epochs else (None, None)
    latest_res_line = all_resource_lines[-1][0] if all_resource_lines else None

    # 1. Step loss
    if latest_step_row is not None:
        loss_ref = _make_evidence_ref(
            metrics_path,
            step=latest_step,
            line=latest_step_line,
            field="loss",
            value=latest_step_row.get("loss"),
            campaign_dir=campaign_dir,
        )
        evidence_refs.append(loss_ref)
        metrics["loss"] = _make_metric(latest_step_row.get("loss"), unit="mse/2", source="metrics.jsonl", evidence_ref=loss_ref)
        if metrics["loss"]["value"] is None:
            unknowns.append(_make_unknown("loss", f"第 {latest_step} 步 loss 非有限或缺失", source="metrics.jsonl"))
    else:
        metrics["loss"] = _make_metric(None, unit="mse/2", source="metrics.jsonl")
        unknowns.append(_make_unknown("loss", "尚无 step 指标行（metrics.jsonl 为空或不存在）", source="metrics.jsonl"))

    # 2. Validation metrics (explicitly null + unknown during training steps before validation runs)
    def _record_val_metric(key: str, unit: str, absent_reason: str) -> None:
        val = result_metrics.get(key)
        ref = None
        src = "result.json"
        if val is not None and result_path.is_file():
            ref = _make_evidence_ref(result_path, field=f"metrics.{key}", value=val, campaign_dir=campaign_dir)
            evidence_refs.append(ref)
        elif latest_epoch_row is not None and latest_epoch_row.get(key) is not None:
            val = latest_epoch_row.get(key)
            src = "metrics.jsonl"
            ref = _make_evidence_ref(
                metrics_path,
                step=latest_step,
                line=latest_epoch_line,
                field=key,
                value=val,
                campaign_dir=campaign_dir,
            )
            evidence_refs.append(ref)
        metrics[key] = _make_metric(val, unit=unit, source=src, evidence_ref=ref)
        if metrics[key]["value"] is None:
            unknowns.append(_make_unknown(key, absent_reason, source=src))

    _record_val_metric("val_angle_mae", "rad", "训练步间尚无验证结果（未产生 epoch 验证行或 result.json）")
    _record_val_metric("val_loss", "mse/2", "尚无验证集 loss（未产生 epoch 验证行或 result.json）")
    if "val_angle_mae_final" in result_metrics:
        ref = _make_evidence_ref(
            result_path,
            field="metrics.val_angle_mae_final",
            value=result_metrics.get("val_angle_mae_final"),
            campaign_dir=campaign_dir,
        )
        evidence_refs.append(ref)
        metrics["val_angle_mae_final"] = _make_metric(
            result_metrics.get("val_angle_mae_final"), unit="rad", source="result.json", evidence_ref=ref
        )

    # 3. Throughput & step timing metrics from summarize_attempt
    step_metric_specs = (
        ("throughput_sps", "samples/s", "metrics.jsonl", "无足够 step 计时数据以计算吞吐"),
        ("compute_sps", "samples/s", "metrics.jsonl", "无足够 step 计算耗时数据"),
        ("data_share", "ratio", "metrics.jsonl", "无 data_load_ms / step_time_ms 采样"),
        ("step_ms_median", "ms", "metrics.jsonl", "无 step_time_ms 采样"),
        ("data_ms_median", "ms", "metrics.jsonl", "无 data_load_ms 采样"),
        ("host_overhead_share", "ratio", "metrics.jsonl", "未启用 phase_timing（缺少 forward/backward/optimizer 耗时）"),
    )
    for key, unit, src, missing_reason in step_metric_specs:
        val = summary.get(key)
        ref = None
        if val is not None and metrics_path.is_file():
            ref = _make_evidence_ref(metrics_path, step=latest_step, line=latest_step_line, field=key, value=val, campaign_dir=campaign_dir)
            evidence_refs.append(ref)
        metrics[key] = _make_metric(val, unit=unit, source=src, evidence_ref=ref)
        if metrics[key]["value"] is None:
            unknowns.append(_make_unknown(key, missing_reason, source=src))

    # 4. GPU & memory metrics from resources.jsonl / result.json
    gpu_metric_specs = (
        ("gpu_util_median", "pct", "resources.jsonl", "GPU 利用率采样不可用（resources.jsonl 无有效采样）"),
        ("mem_peak_mb", "MiB", "result.json" if result.get("memory") else "resources.jsonl", "显存峰值采样不可用"),
        ("mem_total_mb", "MiB", "result.json" if result.get("memory") else "resources.jsonl", "GPU 总显存信息不可用"),
        ("mem_share", "ratio", "result.json" if result.get("memory") else "resources.jsonl", "显存占比不可用（缺少峰值或总显存）"),
        ("device_mem_max_mb", "MiB", "resources.jsonl", "整卡显存占用采样不可用（resources.jsonl 无 gpu_memory_mib）"),
        ("device_mem_share", "ratio", "resources.jsonl", "整卡显存占比不可用"),
        ("temp_max_c", "C", "resources.jsonl", "GPU 温度采样不可用"),
        ("power_max_w", "W", "resources.jsonl", "GPU 功耗采样不可用"),
        ("power_capped_share", "ratio", "resources.jsonl", "GPU 功耗上限采样不可用"),
    )
    for key, unit, src, missing_reason in gpu_metric_specs:
        val = summary.get(key)
        src_path = result_path if src == "result.json" else resources_path
        ref = None
        if val is not None and src_path.is_file():
            ref = _make_evidence_ref(
                src_path,
                line=latest_res_line if src == "resources.jsonl" else None,
                field=key,
                value=val,
                campaign_dir=campaign_dir,
            )
            evidence_refs.append(ref)
        metrics[key] = _make_metric(val, unit=unit, source=src, evidence_ref=ref)
        if metrics[key]["value"] is None:
            unknowns.append(_make_unknown(key, missing_reason, source=src))

    # 5. Timing metrics (run_s, lock_wait_s)
    timing = result.get("timing") or {}
    run_s = timing.get("run_s") if timing.get("run_s") is not None else attempt_dict.get("run_s")
    lock_wait_s = timing.get("lock_wait_s") if timing.get("lock_wait_s") is not None else attempt_dict.get("lock_wait_s")
    metrics["run_s"] = _make_metric(
        run_s,
        unit="s",
        source="result.json" if timing.get("run_s") is not None else "attempt",
        evidence_ref=_make_evidence_ref(result_path, field="timing.run_s", value=run_s, campaign_dir=campaign_dir)
        if timing.get("run_s") is not None and result_path.is_file()
        else None,
    )
    metrics["lock_wait_s"] = _make_metric(
        lock_wait_s,
        unit="s",
        source="result.json" if timing.get("lock_wait_s") is not None else "attempt",
        evidence_ref=_make_evidence_ref(result_path, field="timing.lock_wait_s", value=lock_wait_s, campaign_dir=campaign_dir)
        if timing.get("lock_wait_s") is not None and result_path.is_file()
        else None,
    )

    # 6. Optional read-only online findings / stop replay
    findings: list[dict[str, Any]] = []
    online_stop = attempt_dict.get("online_stop")
    if online_config and metrics_path.is_file():
        findings = replay_online_findings(run_dir, online_config, float(trial_timeout_s or 1800.0))

    return _envelope(
        "collect_metrics",
        ok=run_dir.is_dir(),
        side_effect=SIDE_EFFECT_READ_ONLY,
        evidence_refs=evidence_refs,
        unknowns=unknowns,
        error=None if run_dir.is_dir() else f"运行目录不存在：{run_dir}",
        run_dir=str(run_dir),
        trial_id=trial_id or attempt_dict.get("trial_id"),
        attempt=resolved_attempt,
        cursor=in_cursor,
        next_cursor=next_cursor,
        steps=len(all_steps),
        new_steps=len(step_rows),
        latest_step=latest_step,
        metrics=metrics,
        summary=summary,
        step_rows=step_rows,
        epoch_rows=epoch_rows,
        resource_rows=resource_rows,
        online_stop=online_stop,
        findings=findings,
    )


# ---- Action 3: run_evaluation ------------------------------------------------------------------

def _eval_gpu_timing(run_dir: Path, job: dict[str, Any] | None, payload: dict[str, Any] | None) -> tuple[float, float | None]:
    """Compute actual GPU runtime seconds (excluding lock wait) and queue/lock wait seconds."""
    lock_events = read_gpu_lock_events(run_dir)
    wait_ev = next((e for e in lock_events if e.get("event") == "wait"), None)
    acq_ev = next((e for e in lock_events if e.get("event") == "acquired"), None)
    rel_ev = next((e for e in lock_events if e.get("event") == "released"), None)

    lock_wait_s: float | None = None
    if wait_ev and acq_ev and isinstance(wait_ev.get("unix_s"), (int, float)) and isinstance(acq_ev.get("unix_s"), (int, float)):
        lock_wait_s = max(0.0, float(acq_ev["unix_s"]) - float(wait_ev["unix_s"]))

    if acq_ev and rel_ev and isinstance(acq_ev.get("unix_s"), (int, float)) and isinstance(rel_ev.get("unix_s"), (int, float)):
        return max(0.0, float(rel_ev["unix_s"]) - float(acq_ev["unix_s"])), lock_wait_s

    result = read_json(run_dir / "result.json") or {}
    timing = result.get("timing") or {}
    if isinstance(timing.get("run_s"), (int, float)):
        return max(0.0, float(timing["run_s"])), timing.get("lock_wait_s", lock_wait_s)

    if isinstance((payload or {}).get("elapsed_s"), (int, float)):
        elapsed = max(0.0, float(payload["elapsed_s"]))
        if lock_wait_s is not None:
            return max(0.0, elapsed - lock_wait_s), lock_wait_s
        return elapsed, lock_wait_s

    if job and isinstance(job.get("started_unix_s"), (int, float)) and isinstance(job.get("finished_unix_s"), (int, float)):
        return max(0.0, float(job["finished_unix_s"]) - float(job["started_unix_s"])), lock_wait_s

    acq = acquired_unix_s(run_dir)
    if acq is not None and job and isinstance(job.get("finished_unix_s"), (int, float)):
        return max(0.0, float(job["finished_unix_s"]) - acq), lock_wait_s
    return 0.0, lock_wait_s


def _wait_job(
    jobs,
    job_id: str,
    *,
    poll_s: float,
    timeout_s: float,
    should_stop: Callable[[], bool] | None,
    abort: Callable[[], bool] | None,
) -> tuple[dict[str, Any] | None, bool]:
    """Wait for an evaluation job to finish; returns ``(job, completed_without_abort)``."""
    deadline = time.monotonic() + float(timeout_s)
    while True:
        current = jobs.get(job_id) if callable(getattr(jobs, "get", None)) else None
        if current is None or current.get("status") in FINISHED:
            return current, True
        if current.get("status") != "stopping" and (
            (should_stop is not None and should_stop()) or time.monotonic() >= deadline
        ):
            if callable(getattr(jobs, "stop", None)):
                jobs.stop(job_id)
        if abort is not None and abort():
            return current, False
        time.sleep(float(poll_s))


def run_evaluation(
    jobs,
    store,
    *,
    items: list[dict[str, Any]] | None = None,
    split: str = "test",
    evaluator: str = "evaluate_donkey",
    evaluator_version: str | None = None,
    dispatch_id: str | None = None,
    python: str | None = None,
    module: str | None = None,
    repo_root: Path | None = None,
    out_dir: Path | None = None,
    model_selection_locked: bool | None = None,
    wait: bool = True,
    poll_s: float = 0.2,
    timeout_s: float = 3600.0,
    should_stop: Callable[[], bool] | None = None,
    abort: Callable[[], bool] | None = None,
    closed_loop_config: dict[str, Any] | None = None,
    group: str | None = None,
    trial_id: str | None = None,
    model_path: str | None = None,
    config_path: str | None = None,
    allow_eval_without_lock: bool = False,
    gpu_lock_timeout_s: float = 0.0,
) -> dict[str, Any]:
    """Bounded model evaluation action (``evaluate_donkey`` or ``udacity_drive``).

    Enforces:
    - Fixed evaluator version + code fingerprint.
    - Whitelisted arguments only (both evaluator flags and each model's ``validate_single`` args).
    - Independent ``test`` split can only run after model selection is locked.
    - Persistent ``dispatch_id`` idempotency across crashes/restarts.
    """
    if evaluator not in EVALUATOR_VERSIONS:
        return _envelope(
            "run_evaluation",
            ok=False,
            side_effect=SIDE_EFFECT_BOUNDED_JOB,
            error=f"不支持的评测器：{evaluator}（仅支持 {', '.join(EVALUATOR_VERSIONS)}）",
            dispatch_id=dispatch_id,
            evaluator=evaluator,
            evaluator_version=evaluator_version or "",
            evaluator_fingerprint={},
            split=split,
            job_id=None,
            adopted=False,
            status="rejected",
            exit_code=None,
            samples=None,
            metrics={},
            results=[],
            failures=[],
            gpu_cost_s=0.0,
            lock_wait_s=None,
            run_dir=None,
            out_path=None,
        )

    expected_version = EVALUATOR_VERSIONS[evaluator]
    if evaluator_version is not None and evaluator_version != expected_version:
        return _envelope(
            "run_evaluation",
            ok=False,
            side_effect=SIDE_EFFECT_BOUNDED_JOB,
            error=f"评测器版本不匹配：请求 {evaluator_version}，固定版本为 {expected_version}",
            dispatch_id=dispatch_id,
            evaluator=evaluator,
            evaluator_version=evaluator_version,
            evaluator_fingerprint={},
            split=split,
            job_id=None,
            adopted=False,
            status="rejected",
            exit_code=None,
            samples=None,
            metrics={},
            results=[],
            failures=[],
            gpu_cost_s=0.0,
            lock_wait_s=None,
            run_dir=None,
            out_path=None,
        )

    resolved_version = expected_version
    resolved_python = python or sys.executable
    resolved_repo = Path(repo_root or getattr(jobs, "repo_root", Path.cwd()))
    resolved_module = module or (EVAL_DONKEY_MODULE if evaluator == "evaluate_donkey" else UDACITY_DRIVE_MODULE)
    eval_fp = _evaluator_fingerprint(resolved_repo, resolved_module)

    # Guardrail: independent test evaluation runs ONLY after model selection is locked.
    doc = store.load() if store is not None and store.exists() else {"spec": {}, "state": {}}
    state = doc.get("state") or {}
    if evaluator == "evaluate_donkey" and split == "test" and not allow_eval_without_lock:
        locked = (
            bool(model_selection_locked)
            if model_selection_locked is not None
            else bool(
                state.get("model_selection_locked")
                or state.get("status") in ("finishing", "completed")
                or state.get("phase") == "done"
            )
        )
        if not locked:
            return _envelope(
                "run_evaluation",
                ok=False,
                side_effect=SIDE_EFFECT_BOUNDED_JOB,
                error="独立测试集只能在选模锁定后运行（model_selection_locked=False）",
                dispatch_id=dispatch_id,
                evaluator=evaluator,
                evaluator_version=resolved_version,
                evaluator_fingerprint=eval_fp,
                split=split,
                job_id=None,
                adopted=False,
                status="blocked",
                exit_code=None,
                samples=None,
                metrics={},
                results=[],
                failures=[],
                gpu_cost_s=0.0,
                lock_wait_s=None,
                run_dir=None,
                out_path=None,
            )

    if evaluator == "evaluate_donkey":
        return _run_evaluate_donkey(
            jobs=jobs,
            store=store,
            doc=doc,
            items=items,
            split=split,
            resolved_version=resolved_version,
            eval_fp=eval_fp,
            dispatch_id=dispatch_id,
            python=resolved_python,
            module=resolved_module,
            repo_root=resolved_repo,
            out_dir=out_dir,
            wait=wait,
            poll_s=poll_s,
            timeout_s=timeout_s,
            should_stop=should_stop,
            abort=abort,
            gpu_lock_timeout_s=gpu_lock_timeout_s,
        )

    return _run_closed_loop_eval(
        jobs=jobs,
        store=store,
        doc=doc,
        resolved_version=resolved_version,
        eval_fp=eval_fp,
        dispatch_id=dispatch_id,
        python=resolved_python,
        module=resolved_module,
        out_dir=out_dir,
        wait=wait,
        poll_s=poll_s,
        timeout_s=timeout_s,
        should_stop=should_stop,
        abort=abort,
        closed_loop_config=closed_loop_config,
        group=group,
        trial_id=trial_id,
        model_path=model_path,
        config_path=config_path,
    )


def _run_evaluate_donkey(
    *,
    jobs,
    store,
    doc: dict[str, Any],
    items: list[dict[str, Any]] | None,
    split: str,
    resolved_version: str,
    eval_fp: dict[str, Any],
    dispatch_id: str | None,
    python: str,
    module: str,
    repo_root: Path,
    out_dir: Path | None,
    wait: bool,
    poll_s: float,
    timeout_s: float,
    should_stop: Callable[[], bool] | None,
    abort: Callable[[], bool] | None,
    gpu_lock_timeout_s: float,
) -> dict[str, Any]:
    if split not in EVAL_DONKEY_ALLOWED_SPLITS:
        return _envelope(
            "run_evaluation",
            ok=False,
            side_effect=SIDE_EFFECT_BOUNDED_JOB,
            error=f"非法数据划分：{split}（evaluate_donkey 仅支持 {', '.join(EVAL_DONKEY_ALLOWED_SPLITS)}）",
            dispatch_id=dispatch_id,
            evaluator="evaluate_donkey",
            evaluator_version=resolved_version,
            evaluator_fingerprint=eval_fp,
            split=split,
            job_id=None,
            adopted=False,
            status="rejected",
            exit_code=None,
            samples=None,
            metrics={},
            results=[],
            failures=[],
            gpu_cost_s=0.0,
            lock_wait_s=None,
            run_dir=None,
            out_path=None,
        )

    if not isinstance(items, list) or not items:
        return _envelope(
            "run_evaluation",
            ok=False,
            side_effect=SIDE_EFFECT_BOUNDED_JOB,
            error="evaluate_donkey 需要非空 items 列表",
            dispatch_id=dispatch_id,
            evaluator="evaluate_donkey",
            evaluator_version=resolved_version,
            evaluator_fingerprint=eval_fp,
            split=split,
            job_id=None,
            adopted=False,
            status="rejected",
            exit_code=None,
            samples=None,
            metrics={},
            results=[],
            failures=[],
            gpu_cost_s=0.0,
            lock_wait_s=None,
            run_dir=None,
            out_path=None,
        )

    if gpu_lock_timeout_s < 0:
        return _envelope(
            "run_evaluation",
            ok=False,
            side_effect=SIDE_EFFECT_BOUNDED_JOB,
            error="gpu_lock_timeout_s 不能为负数",
            dispatch_id=dispatch_id,
            evaluator="evaluate_donkey",
            evaluator_version=resolved_version,
            evaluator_fingerprint=eval_fp,
            split=split,
            job_id=None,
            adopted=False,
            status="rejected",
            exit_code=None,
            samples=None,
            metrics={},
            results=[],
            failures=[],
            gpu_cost_s=0.0,
            lock_wait_s=None,
            run_dir=None,
            out_path=None,
        )

    # Whitelist-validate every item's model arguments
    sanitized_items: list[dict[str, Any]] = []
    allowed_item_keys = {"key", "checkpoint", "args", "group"}
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            return _envelope(
                "run_evaluation",
                ok=False,
                side_effect=SIDE_EFFECT_BOUNDED_JOB,
                error=f"items[{idx}] 必须是对象",
                dispatch_id=dispatch_id,
                evaluator="evaluate_donkey",
                evaluator_version=resolved_version,
                evaluator_fingerprint=eval_fp,
                split=split,
                job_id=None,
                adopted=False,
                status="rejected",
                exit_code=None,
                samples=None,
                metrics={},
                results=[],
                failures=[],
                gpu_cost_s=0.0,
                lock_wait_s=None,
                run_dir=None,
                out_path=None,
            )
        extra_keys = set(item.keys()) - allowed_item_keys
        if extra_keys:
            return _envelope(
                "run_evaluation",
                ok=False,
                side_effect=SIDE_EFFECT_BOUNDED_JOB,
                error=f"items[{idx}] 包含未在白名单中的字段：{', '.join(sorted(extra_keys))}",
                dispatch_id=dispatch_id,
                evaluator="evaluate_donkey",
                evaluator_version=resolved_version,
                evaluator_fingerprint=eval_fp,
                split=split,
                job_id=None,
                adopted=False,
                status="rejected",
                exit_code=None,
                samples=None,
                metrics={},
                results=[],
                failures=[],
                gpu_cost_s=0.0,
                lock_wait_s=None,
                run_dir=None,
                out_path=None,
            )
        if not item.get("key") or not item.get("checkpoint"):
            return _envelope(
                "run_evaluation",
                ok=False,
                side_effect=SIDE_EFFECT_BOUNDED_JOB,
                error=f"items[{idx}] 缺少 key 或 checkpoint",
                dispatch_id=dispatch_id,
                evaluator="evaluate_donkey",
                evaluator_version=resolved_version,
                evaluator_fingerprint=eval_fp,
                split=split,
                job_id=None,
                adopted=False,
                status="rejected",
                exit_code=None,
                samples=None,
                metrics={},
                results=[],
                failures=[],
                gpu_cost_s=0.0,
                lock_wait_s=None,
                run_dir=None,
                out_path=None,
            )
        raw_args = item.get("args") or {}
        if raw_args:
            try:
                checked_args = validate_single(raw_args, repo_root)
            except ValidationError as exc:
                return _envelope(
                    "run_evaluation",
                    ok=False,
                    side_effect=SIDE_EFFECT_BOUNDED_JOB,
                    error=f"items[{idx}] 模型参数未通过白名单校验：{exc}",
                    dispatch_id=dispatch_id,
                    evaluator="evaluate_donkey",
                    evaluator_version=resolved_version,
                    evaluator_fingerprint=eval_fp,
                    split=split,
                    job_id=None,
                    adopted=False,
                    status="rejected",
                    exit_code=None,
                    samples=None,
                    metrics={},
                    results=[],
                    failures=[],
                    gpu_cost_s=0.0,
                    lock_wait_s=None,
                    run_dir=None,
                    out_path=None,
                )
        else:
            checked_args = {}
        entry = {"key": str(item["key"]), "checkpoint": str(item["checkpoint"]), "args": checked_args}
        if item.get("group"):
            entry["group"] = str(item["group"])
        sanitized_items.append(entry)

    target_dir = Path(out_dir) if out_dir else (store.report_dir / (f"{split}-eval"))
    items_path = target_dir / "items.json"
    out_path = target_dir / "evaluation.json"
    resolved_dispatch_id = dispatch_id or make_dispatch_id(
        "run_evaluation", campaign_id=store.campaign_id, scope=f"evaluate_donkey:{split}"
    )

    existing = lookup_dispatch(
        store.dir,
        resolved_dispatch_id,
        jobs,
        run_dir=target_dir,
        campaign_id=store.campaign_id,
    )
    # Also check legacy state["test_eval_job_id"] for seamless continuity with older runs.
    if existing is None and split == "test" and (doc.get("state") or {}).get("test_eval_job_id"):
        legacy_jid = doc["state"]["test_eval_job_id"]
        legacy_job = jobs.get(legacy_jid) if callable(getattr(jobs, "get", None)) else None
        if legacy_job is not None or out_path.is_file():
            existing = {
                "dispatch_id": resolved_dispatch_id,
                "job_id": legacy_jid,
                "job": legacy_job,
                "run_dir": str(target_dir),
                "source": "legacy_state_job_id",
            }

    adopted = False
    job = None
    job_id: str | None = None

    if existing is not None:
        adopted = True
        job = existing.get("job")
        job_id = existing["job_id"]
        bind_dispatch_job(
            store.dir,
            resolved_dispatch_id,
            job_id=job_id,
            run_dir=target_dir,
            status="adopted",
            extra={"evaluator": "evaluate_donkey", "split": split, "adopted": True},
        )
    else:
        target_dir.mkdir(parents=True, exist_ok=True)
        write_json(
            items_path,
            {
                "split": split,
                "evaluator_version": resolved_version,
                "evaluator_fingerprint": eval_fp,
                "dispatch_id": resolved_dispatch_id,
                "items": sanitized_items,
            },
        )
        record_dispatch_intent(
            store.dir,
            resolved_dispatch_id,
            action="run_evaluation",
            target={"campaign_id": store.campaign_id, "evaluator": "evaluate_donkey", "split": split, "run_dir": str(target_dir)},
            payload_summary={"items": len(sanitized_items), "evaluator_version": resolved_version},
        )
        cmd = [
            python,
            "-m",
            module,
            "--items",
            str(items_path),
            "--out",
            str(out_path),
            "--run-dir",
            "{run_dir}",
        ]
        if gpu_lock_timeout_s > 0:
            cmd += ["--gpu-lock-timeout", str(gpu_lock_timeout_s)]

        def _submit():
            return jobs.submit(
                job_type="single",
                label=f"AutoPilot · {store.campaign_id} · {split} 评估",
                task=(doc.get("spec") or {}).get("task", "donkey_resnet18_single"),
                run_dir=target_dir,
                command=cmd,
                extra={
                    "campaign_id": store.campaign_id,
                    "dispatch_id": resolved_dispatch_id,
                    "evaluator": "evaluate_donkey",
                    "evaluator_version": resolved_version,
                    "split": split,
                    "record_resources": False,
                },
            )

        if split == "test" and callable(getattr(store, "start_evaluation_job", None)):
            job = store.start_evaluation_job(_submit)
            if job is None:
                return _envelope(
                    "run_evaluation",
                    ok=False,
                    side_effect=SIDE_EFFECT_BOUNDED_JOB,
                    error="campaign 已请求停止，未提交测试集评估任务",
                    dispatch_id=resolved_dispatch_id,
                    evaluator="evaluate_donkey",
                    evaluator_version=resolved_version,
                    evaluator_fingerprint=eval_fp,
                    split=split,
                    job_id=None,
                    adopted=False,
                    status="cancelled",
                    exit_code=None,
                    samples=0,
                    metrics={},
                    results=[],
                    failures=[],
                    gpu_cost_s=0.0,
                    lock_wait_s=None,
                    run_dir=str(target_dir),
                    out_path=str(out_path),
                )
        else:
            job = _submit()
        job_id = job["id"]
        bind_dispatch_job(
            store.dir,
            resolved_dispatch_id,
            job_id=job_id,
            run_dir=target_dir,
            status="submitted",
            extra={"evaluator": "evaluate_donkey", "split": split},
        )

    completed = True
    if wait and job_id is not None and not (adopted and job is None and out_path.is_file()):
        job, completed = _wait_job(
            jobs,
            job_id,
            poll_s=poll_s,
            timeout_s=timeout_s,
            should_stop=should_stop,
            abort=abort,
        )
        if not completed:
            return _envelope(
                "run_evaluation",
                ok=True,
                side_effect=SIDE_EFFECT_BOUNDED_JOB,
                dispatch_id=resolved_dispatch_id,
                evaluator="evaluate_donkey",
                evaluator_version=resolved_version,
                evaluator_fingerprint=eval_fp,
                split=split,
                job_id=job_id,
                adopted=adopted,
                status="running",
                exit_code=None,
                samples=None,
                metrics={},
                results=[],
                failures=[],
                gpu_cost_s=0.0,
                lock_wait_s=None,
                run_dir=str(target_dir),
                out_path=str(out_path),
            )

    payload = read_json(out_path) or {}
    results = list(payload.get("results") or [])
    failures = list(payload.get("failures") or [])
    gpu_cost_s, lock_wait_s = _eval_gpu_timing(target_dir, job, payload)
    exit_code = (job or {}).get("returncode")
    if exit_code is None and payload:
        exit_code = 1 if failures else 0

    samples_list = [int(r["samples"]) for r in results if isinstance(r.get("samples"), int)]
    sample_count = samples_list[0] if len(set(samples_list)) == 1 else (sum(samples_list) if samples_list else None)

    by_key = {}
    for r in results:
        by_key[r["key"]] = {
            "angle_mae": _make_metric(
                r.get("angle_mae"),
                unit="rad",
                source="evaluation.json",
                evidence_ref=_make_evidence_ref(out_path, field=f"results[{r['key']}].angle_mae", value=r.get("angle_mae"), campaign_dir=store.dir),
            ),
            "loss": _make_metric(
                r.get("loss"),
                unit="mse/2",
                source="evaluation.json",
                evidence_ref=_make_evidence_ref(out_path, field=f"results[{r['key']}].loss", value=r.get("loss"), campaign_dir=store.dir),
            ),
            "samples": r.get("samples"),
        }

    evidence_refs = []
    unknowns = []
    if out_path.is_file():
        evidence_refs.append(
            _make_evidence_ref(out_path, field="evaluation", value={"split": split, "count": len(results)}, campaign_dir=store.dir)
        )
    else:
        unknowns.append(_make_unknown("evaluation.json", "评测未生成 evaluation.json 输出文件", source=str(out_path)))
    if items_path.is_file():
        evidence_refs.append(_make_evidence_ref(items_path, field="items", value=len(sanitized_items), campaign_dir=store.dir))
    if sample_count is None:
        unknowns.append(_make_unknown("samples", "评测结果中未返回样本数", source="evaluation.json"))

    if (job or {}).get("status") == "cancelled":
        status = "cancelled"
    elif payload and not failures and (exit_code in (0, None)):
        status = "succeeded"
    elif not wait:
        status = (job or {}).get("status") or "running"
    else:
        status = "failed"

    if wait and job_id is not None:
        bind_dispatch_job(
            store.dir,
            resolved_dispatch_id,
            job_id=job_id,
            run_dir=target_dir,
            status=status,
            extra={"exit_code": exit_code, "gpu_cost_s": gpu_cost_s, "lock_wait_s": lock_wait_s},
        )

    return _envelope(
        "run_evaluation",
        ok=status in ("succeeded", "running"),
        side_effect=SIDE_EFFECT_BOUNDED_JOB,
        evidence_refs=evidence_refs,
        unknowns=unknowns,
        error=None if status in ("succeeded", "running") else ((job or {}).get("error") or (failures[0].get("error") if failures else "评测失败")),
        dispatch_id=resolved_dispatch_id,
        evaluator="evaluate_donkey",
        evaluator_version=resolved_version,
        evaluator_fingerprint=eval_fp,
        split=split,
        job_id=job_id,
        adopted=adopted,
        status=status,
        exit_code=exit_code,
        samples=sample_count,
        metrics={"by_key": by_key, "gpu_cost_s": _make_metric(gpu_cost_s, unit="s", source="gpu_lock")},
        results=results,
        failures=failures,
        gpu_cost_s=gpu_cost_s,
        lock_wait_s=lock_wait_s,
        run_dir=str(target_dir),
        out_path=str(out_path),
    )


def _run_closed_loop_eval(
    *,
    jobs,
    store,
    doc: dict[str, Any],
    resolved_version: str,
    eval_fp: dict[str, Any],
    dispatch_id: str | None,
    python: str,
    module: str,
    out_dir: Path | None,
    wait: bool,
    poll_s: float,
    timeout_s: float,
    should_stop: Callable[[], bool] | None,
    abort: Callable[[], bool] | None,
    closed_loop_config: dict[str, Any] | None,
    group: str | None,
    trial_id: str | None,
    model_path: str | None,
    config_path: str | None,
) -> dict[str, Any]:
    cl = dict(closed_loop_config or (doc.get("spec") or {}).get("closed_loop") or {})
    unknown_keys = set(cl.keys()) - (CLOSED_LOOP_WHITELIST | {"enabled"})
    if unknown_keys:
        return _envelope(
            "run_evaluation",
            ok=False,
            side_effect=SIDE_EFFECT_BOUNDED_JOB,
            error=f"闭环评测包含未在白名单中的参数：{', '.join(sorted(unknown_keys))}",
            dispatch_id=dispatch_id,
            evaluator="udacity_drive",
            evaluator_version=resolved_version,
            evaluator_fingerprint=eval_fp,
            split="closed_loop",
            job_id=None,
            adopted=False,
            status="rejected",
            exit_code=None,
            samples=None,
            metrics={},
            results=[],
            failures=[],
            gpu_cost_s=0.0,
            lock_wait_s=None,
            run_dir=None,
            out_path=None,
        )
    if not model_path:
        return _envelope(
            "run_evaluation",
            ok=False,
            side_effect=SIDE_EFFECT_BOUNDED_JOB,
            error="闭环评测需要已登记的模型路径（model_path）",
            dispatch_id=dispatch_id,
            evaluator="udacity_drive",
            evaluator_version=resolved_version,
            evaluator_fingerprint=eval_fp,
            split="closed_loop",
            job_id=None,
            adopted=False,
            status="rejected",
            exit_code=None,
            samples=None,
            metrics={},
            results=[],
            failures=[],
            gpu_cost_s=0.0,
            lock_wait_s=None,
            run_dir=None,
            out_path=None,
        )

    track = str(cl.get("track", "lake"))
    device = str(cl.get("device", "auto"))
    speed_mph = float(cl.get("speed_mph", 12.0))
    seconds = float(cl.get("seconds", 60.0))
    if track not in CLOSED_LOOP_TRACKS or device not in CLOSED_LOOP_DEVICES or speed_mph <= 0 or seconds <= 0:
        return _envelope(
            "run_evaluation",
            ok=False,
            side_effect=SIDE_EFFECT_BOUNDED_JOB,
            error="闭环评测参数超出合法白名单范围（track/device/speed_mph/seconds）",
            dispatch_id=dispatch_id,
            evaluator="udacity_drive",
            evaluator_version=resolved_version,
            evaluator_fingerprint=eval_fp,
            split="closed_loop",
            job_id=None,
            adopted=False,
            status="rejected",
            exit_code=None,
            samples=None,
            metrics={},
            results=[],
            failures=[],
            gpu_cost_s=0.0,
            lock_wait_s=None,
            run_dir=None,
            out_path=None,
        )

    grp = group or "best"
    target_dir = Path(out_dir) if out_dir else (store.report_dir / "closed-loop" / f"{grp}-{trial_id or 'model'}")
    drive_out = target_dir / "drive"
    summary_path = drive_out / "summary.json"
    resolved_dispatch_id = dispatch_id or make_dispatch_id(
        "run_evaluation",
        campaign_id=store.campaign_id,
        trial_id=trial_id,
        scope=f"udacity_drive:{grp}",
    )

    existing = lookup_dispatch(store.dir, resolved_dispatch_id, jobs, run_dir=target_dir, campaign_id=store.campaign_id)
    if existing is None:
        legacy_jid = ((doc.get("state") or {}).get("closed_loop_job_ids") or {}).get(grp)
        if legacy_jid:
            legacy_job = jobs.get(legacy_jid) if callable(getattr(jobs, "get", None)) else None
            if legacy_job is not None or summary_path.is_file():
                existing = {
                    "dispatch_id": resolved_dispatch_id,
                    "job_id": legacy_jid,
                    "job": legacy_job,
                    "run_dir": str(target_dir),
                    "source": "legacy_closed_loop_job_id",
                }

    adopted = False
    job = None
    job_id: str | None = None
    if existing is not None:
        adopted = True
        job = existing.get("job")
        job_id = existing["job_id"]
        bind_dispatch_job(
            store.dir,
            resolved_dispatch_id,
            job_id=job_id,
            run_dir=target_dir,
            status="adopted",
            extra={"evaluator": "udacity_drive", "group": grp, "adopted": True},
        )
    else:
        target_dir.mkdir(parents=True, exist_ok=True)
        record_dispatch_intent(
            store.dir,
            resolved_dispatch_id,
            action="run_evaluation",
            target={"campaign_id": store.campaign_id, "evaluator": "udacity_drive", "group": grp, "run_dir": str(target_dir)},
            payload_summary={"track": track, "speed_mph": speed_mph, "seconds": seconds, "model_path": model_path},
        )
        cmd = [
            python,
            "-m",
            module,
            "--model",
            str(model_path),
            "--speed",
            str(speed_mph),
            "--seconds",
            str(seconds),
            "--track",
            track,
            "--device",
            device,
            "--out",
            str(drive_out),
        ]
        if cl.get("sim"):
            cmd += ["--sim", str(cl["sim"])]
        if config_path:
            cmd += ["--config", str(config_path)]

        def _submit():
            return jobs.submit(
                job_type="single",
                label=f"AutoPilot · {store.campaign_id} · 闭环验证 ({grp})",
                task=(doc.get("spec") or {}).get("task", "donkey_resnet18_single"),
                run_dir=target_dir,
                command=cmd,
                extra={
                    "campaign_id": store.campaign_id,
                    "dispatch_id": resolved_dispatch_id,
                    "evaluator": "udacity_drive",
                    "evaluator_version": resolved_version,
                    "group": grp,
                    "record_resources": False,
                },
            )

        if callable(getattr(store, "start_evaluation_job", None)):
            job = store.start_evaluation_job(_submit, group=grp)
            if job is None:
                return _envelope(
                    "run_evaluation",
                    ok=False,
                    side_effect=SIDE_EFFECT_BOUNDED_JOB,
                    error="campaign 已请求停止，未提交闭环评估任务",
                    dispatch_id=resolved_dispatch_id,
                    evaluator="udacity_drive",
                    evaluator_version=resolved_version,
                    evaluator_fingerprint=eval_fp,
                    split="closed_loop",
                    job_id=None,
                    adopted=False,
                    status="cancelled",
                    exit_code=None,
                    samples=0,
                    metrics={},
                    results=[],
                    failures=[],
                    gpu_cost_s=0.0,
                    lock_wait_s=None,
                    run_dir=str(target_dir),
                    out_path=str(summary_path),
                )
        else:
            job = _submit()
        job_id = job["id"]
        bind_dispatch_job(
            store.dir,
            resolved_dispatch_id,
            job_id=job_id,
            run_dir=target_dir,
            status="submitted",
            extra={"evaluator": "udacity_drive", "group": grp},
        )

    if wait and job_id is not None and not (adopted and job is None and summary_path.is_file()):
        job, completed = _wait_job(
            jobs,
            job_id,
            poll_s=poll_s,
            timeout_s=float(cl.get("timeout_s", timeout_s)),
            should_stop=should_stop,
            abort=abort,
        )
        if not completed:
            return _envelope(
                "run_evaluation",
                ok=True,
                side_effect=SIDE_EFFECT_BOUNDED_JOB,
                dispatch_id=resolved_dispatch_id,
                evaluator="udacity_drive",
                evaluator_version=resolved_version,
                evaluator_fingerprint=eval_fp,
                split="closed_loop",
                job_id=job_id,
                adopted=adopted,
                status="running",
                exit_code=None,
                samples=None,
                metrics={},
                results=[],
                failures=[],
                gpu_cost_s=0.0,
                lock_wait_s=None,
                run_dir=str(target_dir),
                out_path=str(summary_path),
            )

    payload = read_json(summary_path) if summary_path.is_file() else None
    gpu_cost_s, lock_wait_s = _eval_gpu_timing(target_dir, job, payload)
    exit_code = (job or {}).get("returncode")
    evidence_refs = []
    unknowns = []
    failures = []
    metrics: dict[str, Any] = {}
    results: list[dict[str, Any]] = []

    if payload:
        evidence_refs.append(
            _make_evidence_ref(summary_path, field="summary", value={"passed": payload.get("passed")}, campaign_dir=store.dir)
        )
        metrics = {
            "survival_s": _make_metric(payload.get("survival_s"), unit="s", source="summary.json"),
            "mean_abs_cte": _make_metric(payload.get("mean_abs_cte"), unit="m", source="summary.json"),
            "excursions": _make_metric(payload.get("excursions"), unit="count", source="summary.json"),
            "gpu_cost_s": _make_metric(gpu_cost_s, unit="s", source="gpu_lock"),
        }
        results = [payload]
        status = "succeeded" if payload.get("passed") is not None else "failed"
    else:
        unknowns.append(_make_unknown("summary.json", "闭环验证未生成 summary.json", source=str(summary_path)))
        err = (job or {}).get("error") or f"闭环验证未生成 summary.json（job={job_id}）"
        failures.append({"group": grp, "trial_id": trial_id, "error": err})
        status = "cancelled" if (job or {}).get("status") == "cancelled" else ("running" if not wait else "failed")

    if wait and job_id is not None:
        bind_dispatch_job(
            store.dir,
            resolved_dispatch_id,
            job_id=job_id,
            run_dir=target_dir,
            status=status,
            extra={"exit_code": exit_code, "gpu_cost_s": gpu_cost_s},
        )

    return _envelope(
        "run_evaluation",
        ok=status in ("succeeded", "running"),
        side_effect=SIDE_EFFECT_BOUNDED_JOB,
        evidence_refs=evidence_refs,
        unknowns=unknowns,
        error=None if status in ("succeeded", "running") else (failures[0]["error"] if failures else "闭环评测失败"),
        dispatch_id=resolved_dispatch_id,
        evaluator="udacity_drive",
        evaluator_version=resolved_version,
        evaluator_fingerprint=eval_fp,
        split="closed_loop",
        job_id=job_id,
        adopted=adopted,
        status=status,
        exit_code=exit_code,
        samples=(payload or {}).get("frames") or (payload or {}).get("steps"),
        metrics=metrics,
        results=results,
        failures=failures,
        gpu_cost_s=gpu_cost_s,
        lock_wait_s=lock_wait_s,
        run_dir=str(target_dir),
        out_path=str(summary_path),
    )


# ---- Action 4: read_checkpoint (strictly read-only) --------------------------------------------

def _finite_or_none(*values: Any) -> bool:
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values if v is not None)


def _check_anomaly_compatibility(
    inspected: dict[str, Any],
    *,
    anomaly_start_step: int | None,
    divergence_factor: float,
) -> tuple[bool | None, list[str]]:
    if anomaly_start_step is None:
        return None, []
    reasons: list[str] = []
    if not inspected.get("integrity_ok"):
        reasons.append(f"完整性校验未通过：{inspected.get('integrity_error') or 'unknown'}")
    step = inspected.get("step")
    if not isinstance(step, int) or step >= anomaly_start_step:
        reasons.append(f"断点步数 {step} 不早于异常起点 {anomaly_start_step}")
    meta = inspected.get("state_metadata") or {}
    if not _finite_or_none(meta.get("loss"), meta.get("running_loss"), meta.get("last_mean_loss")):
        reasons.append("断点记录的 loss 包含非有限值")
    first_loss = meta.get("first_loss")
    running_loss = meta.get("running_loss")
    if (
        isinstance(first_loss, (int, float))
        and first_loss > 0
        and isinstance(running_loss, (int, float))
        and math.isfinite(running_loss)
        and running_loss > float(divergence_factor) * float(first_loss)
    ):
        reasons.append(f"断点处 running_loss ({running_loss:.4g}) 已超过首步 loss ({first_loss:.4g}) 的 {divergence_factor:g} 倍")
    return len(reasons) == 0, reasons


def read_checkpoint(
    trial: dict[str, Any] | None = None,
    *,
    attempt: int | None = None,
    step: int | None = None,
    state_path: str | Path | None = None,
    campaign_dir: Path | None = None,
    anomaly_start_step: int | None = None,
    divergence_factor: float = 3.0,
) -> dict[str, Any]:
    """Strictly read-only checkpoint/TrainingState verification and inspection.

    Never mutates disk files or trial state (actual recovery happens on the next ``start_training``).
    """
    trial_id = (trial or {}).get("trial_id")
    available: list[dict[str, Any]] = []

    if state_path is not None:
        chosen = inspect_training_state(state_path, campaign_dir=campaign_dir)
        chosen["attempt"] = attempt
        available = [chosen] if chosen["found"] else []
    elif trial is not None:
        available = list_all_trial_states(trial, campaign_dir=campaign_dir)
        filtered = available
        if attempt is not None:
            filtered = [s for s in filtered if s.get("attempt") == int(attempt)]
        if step is not None:
            filtered = [s for s in filtered if s.get("step") == int(step)]

        if filtered:
            if step is None and anomaly_start_step is not None:
                compatible_list = [
                    s
                    for s in filtered
                    if _check_anomaly_compatibility(
                        s, anomaly_start_step=anomaly_start_step, divergence_factor=divergence_factor
                    )[0]
                ]
                chosen = compatible_list[-1] if compatible_list else filtered[-1]
            else:
                verified = [s for s in filtered if s.get("integrity_ok")]
                chosen = verified[-1] if verified else filtered[-1]
        else:
            chosen = None
    else:
        return _envelope(
            "read_checkpoint",
            ok=False,
            side_effect=SIDE_EFFECT_READ_ONLY,
            error="read_checkpoint 需要提供 trial 或 state_path",
            found=False,
            trial_id=None,
            attempt=attempt,
            step=step,
            path=None,
            manifest_digest=None,
            manifest=None,
            integrity_ok=False,
            integrity_error="缺少查询目标",
            cleaned=False,
            state_metadata={},
            compatible_with_anomaly=None,
            compatibility_reasons=[],
            available_states=[],
        )

    # Handle missing / already-cleaned states (e.g. legacy trials whose TrainingStates were dropped)
    if chosen is None or not chosen.get("found"):
        preserved = None
        if trial is not None:
            for snap in trial.get("state_verifications") or []:
                if (attempt is None or snap.get("attempt") == attempt) and (step is None or snap.get("step") == step):
                    preserved = snap
            if preserved is None:
                for rb in trial.get("rollbacks") or []:
                    if (attempt is None or rb.get("from_attempt") == attempt) and (step is None or rb.get("from_step") == step):
                        preserved = {
                            "attempt": rb.get("from_attempt"),
                            "step": rb.get("from_step"),
                            "path": rb.get("resume_state"),
                            "manifest_digest": rb.get("manifest_digest"),
                            "integrity_ok": None,
                            "note": "历史记录：TrainingState 已在 trial 结束后清理，仅保留当时回滚记录",
                        }
        cleaned = preserved is not None or (
            trial is not None and trial.get("status") in ("done", "cancelled") and not available
        )
        unknowns = list((chosen or {}).get("unknowns") or [])
        if not unknowns:
            unknowns.append(
                _make_unknown(
                    "checkpoint_state",
                    "TrainingState 已清理，当前仅展示保留的历史核验信息" if cleaned else "未找到匹配的 TrainingState",
                    source=str((preserved or {}).get("path") or state_path or trial_id or ""),
                )
            )
        return _envelope(
            "read_checkpoint",
            ok=False,
            side_effect=SIDE_EFFECT_READ_ONLY,
            evidence_refs=list((preserved or {}).get("evidence_refs") or []),
            unknowns=unknowns,
            error=(chosen or {}).get("integrity_error") or ("TrainingState 已被清理" if cleaned else "未找到匹配的 TrainingState"),
            found=False,
            trial_id=trial_id,
            attempt=(preserved or {}).get("attempt", attempt),
            step=(preserved or {}).get("step", step),
            path=(preserved or {}).get("path") or (str(state_path) if state_path else None),
            manifest_digest=(preserved or {}).get("manifest_digest"),
            manifest=None,
            integrity_ok=False,
            integrity_error=(chosen or {}).get("integrity_error") or ("TrainingState 已被清理" if cleaned else "未找到匹配的 TrainingState"),
            cleaned=cleaned,
            preserved_verification=preserved,
            state_metadata=dict((preserved or {}).get("state_metadata") or {}),
            compatible_with_anomaly=False if anomaly_start_step is not None else None,
            compatibility_reasons=["TrainingState 不在磁盘上，无法验证"] if anomaly_start_step is not None else [],
            available_states=[
                {"attempt": s.get("attempt"), "step": s.get("step"), "path": s.get("path"), "integrity_ok": s.get("integrity_ok")}
                for s in available
            ],
        )

    compatible, compat_reasons = _check_anomaly_compatibility(
        chosen, anomaly_start_step=anomaly_start_step, divergence_factor=divergence_factor
    )
    return _envelope(
        "read_checkpoint",
        ok=bool(chosen["integrity_ok"]),
        side_effect=SIDE_EFFECT_READ_ONLY,
        evidence_refs=chosen.get("evidence_refs") or [],
        unknowns=chosen.get("unknowns") or [],
        error=chosen.get("integrity_error"),
        found=True,
        trial_id=trial_id,
        attempt=chosen.get("attempt", attempt),
        step=chosen.get("step"),
        path=chosen.get("path"),
        manifest_digest=chosen.get("manifest_digest"),
        manifest=chosen.get("manifest"),
        integrity_ok=bool(chosen["integrity_ok"]),
        integrity_error=chosen.get("integrity_error"),
        cleaned=False,
        state_metadata=chosen.get("state_metadata") or {},
        compatible_with_anomaly=compatible,
        compatibility_reasons=compat_reasons,
        available_states=[
            {
                "attempt": s.get("attempt"),
                "step": s.get("step"),
                "path": s.get("path"),
                "manifest_digest": s.get("manifest_digest"),
                "integrity_ok": s.get("integrity_ok"),
            }
            for s in available
        ],
    )


# ---- Guardrail Wrappers for Irreversible Operations --------------------------------------------

def request_guarded_cleanup(
    store,
    spec: dict[str, Any],
    *,
    target_kind: str,
    targets: list[dict[str, Any]],
    keep_trial_ids: set[str] | None = None,
    source: str = "executor",
    execute_fn: Callable[[list[dict[str, Any]]], int] | None = None,
) -> dict[str, Any]:
    """Execute cleanup ONLY on targets authorized by the confirmed retention scope.

    Unauthorized deletions never execute silently: they create a ``pending_confirmation`` item
    with full ``impact_preview`` in ``state['pending']``.
    """
    auth = check_cleanup_authorization(spec, target_kind=target_kind, targets=targets, keep_trial_ids=keep_trial_ids)
    executed_count = 0
    if auth["authorized_targets"] and execute_fn is not None:
        executed_count = int(execute_fn(auth["authorized_targets"]) or 0)

    pending_item = None
    if auth["unauthorized_targets"]:
        pending_item = create_irreversible_pending(
            store,
            category="delete_or_overwrite",
            operation=f"cleanup_{target_kind}",
            payload={"target_kind": target_kind, "targets": auth["unauthorized_targets"]},
            impact_preview=auth["impact_preview"],
            source=source,
        )

    return {
        "schema_version": ACTION_SCHEMA_VERSION,
        "action": "guarded_cleanup",
        "side_effect": SIDE_EFFECT_IRREVERSIBLE,
        "authorized": auth["authorized"],
        "executed_count": executed_count,
        "authorized_targets": auth["authorized_targets"],
        "unauthorized_targets": auth["unauthorized_targets"],
        "pending": pending_item,
        "impact_preview": auth["impact_preview"],
        "reason": auth["reason"],
    }


def request_irreversible_change(
    store,
    *,
    operation: str,
    payload: dict[str, Any] | None = None,
    category: str | None = None,
    targets: list[dict[str, Any]] | None = None,
    source: str = "console",
    new_campaign_id: str | None = None,
) -> dict[str, Any]:
    """Classify an irreversible request and register a pending confirmation item with impact preview."""
    doc = store.load()
    effective_payload = dict(payload or {})
    if targets is not None and "targets" not in effective_payload:
        effective_payload["targets"] = list(targets)
    if new_campaign_id:
        effective_payload["new_campaign_id"] = new_campaign_id
    classification = classify_irreversible_request(operation, effective_payload, campaign_doc=doc)
    if classification is None and category in IRREVERSIBLE_CATEGORIES:
        classification = classify_irreversible_request(category, effective_payload, campaign_doc=doc)
    if classification is None:
        return {
            "status": "not_irreversible",
            "classification": None,
            "pending": None,
            "impact_preview": None,
        }
    preview = build_impact_preview(
        classification["category"],
        campaign_doc=doc,
        payload=effective_payload,
        targets=effective_payload.get("targets") or effective_payload.get("delete_targets") or [],
        operation=operation,
    )
    pending_item = create_irreversible_pending(
        store,
        category=classification["category"],
        operation=operation,
        payload=effective_payload,
        impact_preview=preview,
        source=source,
    )
    return {
        "status": "pending_confirmation",
        "classification": classification,
        "pending": pending_item,
        "impact_preview": preview,
    }


def execute_confirmed_irreversible(
    store,
    pending_item: dict[str, Any],
    *,
    service=None,
    source: str = "console",
) -> dict[str, Any]:
    """Execute a confirmed ``irreversible_operation`` pending item safely and traceably.

    - ``change_objective_or_metric`` / ``modify_split_or_test`` on a started campaign:
      creates a linked new campaign (keeping the original immutable & traceable).
    - ``expand_quota_or_gpu``: applies the confirmed budget update on the campaign spec.
    - ``delete_or_overwrite``: executes deletion ONLY for the explicitly confirmed target paths.
    """
    import shutil

    category = pending_item.get("category")
    if category not in IRREVERSIBLE_CATEGORIES:
        raise ValueError(f"未知不可逆操作类别：{category}")

    doc = store.load()
    payload = dict(pending_item.get("payload") or {})

    if category in ("change_objective_or_metric", "modify_split_or_test") and pending_item.get("creates_linked_campaign"):
        patch = {k: v for k, v in payload.items() if k not in ("new_campaign_id", "reason")}
        built = build_linked_campaign_spec(
            doc,
            patch,
            new_campaign_id=payload.get("new_campaign_id"),
            pending_id=pending_item.get("id"),
            category=category,
            reason=str(payload.get("reason") or (pending_item.get("impact_preview") or {}).get("summary") or ""),
        )
        linked_campaign = None
        if service is not None:
            linked_campaign = service.create_campaign(built["spec"], created_by="user", source=f"linked:{source}")
            linked_store = service.store(linked_campaign["campaign_id"])
            linked_store.update_state(lambda s: s.setdefault("provenance", {}).update(lineage=built["lineage"]))
            store.update_state(
                lambda s: s.setdefault("linked_campaigns", []).append(
                    {
                        "campaign_id": linked_campaign["campaign_id"],
                        "pending_id": pending_item.get("id"),
                        "category": category,
                        "created_unix_s": time.time(),
                    }
                )
            )
            store.event(
                "linked_campaign",
                parent_campaign_id=store.campaign_id,
                linked_campaign_id=linked_campaign["campaign_id"],
                pending_id=pending_item.get("id"),
                category=category,
                source=source,
            )
        return {
            "executed": True,
            "category": category,
            "creates_linked_campaign": True,
            "linked_campaign_id": (linked_campaign or {}).get("campaign_id") or built["campaign_id"],
            "linked_spec": built["spec"],
            "lineage": built["lineage"],
        }

    if category == "expand_quota_or_gpu":
        budget_patch = payload.get("budget") if isinstance(payload.get("budget"), dict) else {
            k: v for k, v in payload.items() if k in BUDGET_QUOTA_KEYS
        }
        if budget_patch:
            def _apply_budget(s: dict[str, Any]) -> None:
                s.setdefault("approved_quota_expansions", []).append(
                    {"pending_id": pending_item.get("id"), "patch": budget_patch, "unix_s": time.time(), "source": source}
                )

            cur = store.load()
            cur["spec"].setdefault("budget", {}).update(budget_patch)
            store.save(cur)
            store.update_state(_apply_budget)
        return {"executed": True, "category": category, "applied_budget": budget_patch}

    if category == "delete_or_overwrite":
        targets = payload.get("targets") or payload.get("delete_targets") or []
        removed: list[str] = []
        target_kind = payload.get("target_kind")
        if target_kind == "trial_states" and payload.get("trial"):
            drop_states(payload["trial"])
        for item in targets:
            raw_path = item.get("path") if isinstance(item, dict) else item
            if not raw_path:
                continue
            p = Path(raw_path)
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
                removed.append(str(p))
            elif p.is_file():
                p.unlink(missing_ok=True)
                removed.append(str(p))
        return {"executed": True, "category": category, "removed": removed, "count": len(removed)}

    # Non-started campaign objective/split patch
    patch = {k: v for k, v in payload.items() if k not in ("new_campaign_id", "reason")}
    if service is not None and patch:
        updated = service.update_campaign(store.campaign_id, patch, source=source)
        return {"executed": True, "category": category, "creates_linked_campaign": False, "campaign": updated}
    return {"executed": True, "category": category, "creates_linked_campaign": False, "patch": patch}


# ---- Registry wrapper for Service, Specialists, and Reporter -----------------------------------

class ActionRegistry:
    """Registry exposing the 4 bounded internal actions, their schemas, and uniform invocation."""

    def __init__(self) -> None:
        self._handlers: dict[str, Callable[..., dict[str, Any]]] = {
            "start_training": start_training,
            "collect_metrics": collect_metrics,
            "run_evaluation": run_evaluation,
            "read_checkpoint": read_checkpoint,
        }

    def names(self) -> tuple[str, ...]:
        return tuple(self._handlers.keys())

    def specs(self) -> dict[str, dict[str, Any]]:
        return {k: dict(v) for k, v in ACTION_SPECS.items()}

    def spec(self, name: str) -> dict[str, Any]:
        if name not in ACTION_SPECS:
            raise KeyError(f"未知动作：{name}")
        return dict(ACTION_SPECS[name])

    def side_effect(self, name: str) -> str:
        return self.spec(name)["side_effect"]

    def validate_params(self, name: str, params: dict[str, Any]) -> list[str]:
        spec = self.spec(name)
        schema = spec.get("input_schema") or {}
        errors: list[str] = []
        for req in schema.get("required") or []:
            if req not in params or params[req] is None:
                errors.append(f"缺少必需参数：{req}")
        return errors

    def invoke(self, name: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if name not in self._handlers:
            raise KeyError(f"未知动作：{name}")
        return self._handlers[name](*args, **kwargs)


DEFAULT_ACTION_REGISTRY = ActionRegistry()


def get_action_registry() -> ActionRegistry:
    return DEFAULT_ACTION_REGISTRY


__all__ = [
    "ACTION_SCHEMA_VERSION",
    "ACTION_SPECS",
    "ActionRegistry",
    "CLOSED_LOOP_DEVICES",
    "CLOSED_LOOP_TRACKS",
    "CLOSED_LOOP_WHITELIST",
    "DEFAULT_ACTION_REGISTRY",
    "EVALUATOR_VERSIONS",
    "EVAL_DONKEY_ALLOWED_SPLITS",
    "EVAL_DONKEY_MODULE",
    "EVAL_DONKEY_WHITELIST",
    "SIDE_EFFECT_BOUNDED_JOB",
    "SIDE_EFFECT_IRREVERSIBLE",
    "SIDE_EFFECT_READ_ONLY",
    "UDACITY_DRIVE_MODULE",
    "collect_metrics",
    "execute_confirmed_irreversible",
    "get_action_registry",
    "read_checkpoint",
    "request_guarded_cleanup",
    "request_irreversible_change",
    "run_evaluation",
    "start_training",
]
