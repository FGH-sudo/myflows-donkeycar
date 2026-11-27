"""TrainingStates, persistent dispatch ledger, and irreversible-action guardrails (P0·2).

Responsibilities:
1. TrainingState inspection & management (``trial_states``, ``verify``, ``drop_states``, plus read-only
   ``inspect_training_state``, ``list_all_trial_states``, and ``snapshot_state_verification``).
2. Persistent ``dispatch_id`` ledger (``<campaign_dir>/dispatches.json``) so training/evaluation jobs
   are recorded before submission and adopted idempotently across crashes or console restarts.
3. Retention scope policy & classification/impact-preview helpers for the 4 irreversible operation
   categories from Work 2:
   - ``delete_or_overwrite`` (删除或覆盖数据与检查点)
   - ``expand_quota_or_gpu`` (扩大配额或占用他人 GPU)
   - ``change_objective_or_metric`` (更改评测口径或目标)
   - ``modify_split_or_test`` (改动划分或测试集)
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from MyFlows.utils.checkpoint import (
    TrainingStateError,
    list_training_states,
    read_checkpoint_metadata,
    verify_training_state,
)
from apps.common.datasets import normalize as normalize_dataset

from .files import read_json, write_json

STATES_DIR = "states"
DISPATCH_LEDGER_FILE = "dispatches.json"
DISPATCH_LEDGER_SCHEMA_VERSION = 1

_STATE_DIR_RE = re.compile(r"step-(\d{9,})(?:-(\d+))?")
_LEDGER_LOCK = threading.RLock()

# ---- Irreversible operations & retention scope -------------------------------------------------

IRREVERSIBLE_CATEGORIES = (
    "delete_or_overwrite",
    "expand_quota_or_gpu",
    "change_objective_or_metric",
    "modify_split_or_test",
)

IRREVERSIBLE_CATEGORY_META: dict[str, dict[str, Any]] = {
    "delete_or_overwrite": {
        "label": "删除或覆盖数据与检查点",
        "risk_level": "high",
        "creates_linked_campaign": False,
        "description": "删除或覆盖原始数据、临时 TrainingState 或超出已确认保留范围的模型检查点。",
    },
    "expand_quota_or_gpu": {
        "label": "扩大配额或占用他人 GPU",
        "risk_level": "high",
        "creates_linked_campaign": False,
        "description": "超出已确认预算（trial 数、总时长、单次超时或显存上限）或绕过串行队列占用他人 GPU。",
    },
    "change_objective_or_metric": {
        "label": "更改评测口径或目标",
        "risk_level": "high",
        "creates_linked_campaign": True,
        "description": "修改已开跑实验的目标指标、优化方向或评测器口径；确认后将创建关联的新 campaign 以保留原记录可追溯。",
    },
    "modify_split_or_test": {
        "label": "改动划分或测试集",
        "risk_level": "high",
        "creates_linked_campaign": True,
        "description": "修改已开跑实验的数据集、样本上限或训练/验证/测试划分；确认后将创建关联的新 campaign 以防止口径混用。",
    },
}

RETENTION_PRESETS: dict[str, dict[str, Any]] = {
    "keep_baseline_and_top_k": {
        "preset": "keep_baseline_and_top_k",
        "keep_baseline": True,
        "keep_top_k": 2,
        "cleanup_temp_states": True,
        "prune_unranked_checkpoints": True,
        "allow_overwrite_artifacts": False,
        "confirmed_by_operator": True,
    },
    "keep_all": {
        "preset": "keep_all",
        "keep_baseline": True,
        "keep_top_k": None,
        "cleanup_temp_states": False,
        "prune_unranked_checkpoints": False,
        "allow_overwrite_artifacts": False,
        "confirmed_by_operator": True,
    },
    "keep_states_prune_models": {
        "preset": "keep_states_prune_models",
        "keep_baseline": True,
        "keep_top_k": 2,
        "cleanup_temp_states": False,
        "prune_unranked_checkpoints": True,
        "allow_overwrite_artifacts": False,
        "confirmed_by_operator": True,
    },
    "require_confirmation": {
        "preset": "require_confirmation",
        "keep_baseline": True,
        "keep_top_k": 2,
        "cleanup_temp_states": False,
        "prune_unranked_checkpoints": False,
        "allow_overwrite_artifacts": False,
        "confirmed_by_operator": False,
    },
}

SPLIT_AFFECTING_FIXED_KEYS = (
    "data",
    "max_samples",
    "val_size",
    "test_size",
    "split_seed",
    "split_kind",
    "block_size",
    "split_file",
)

OBJECTIVE_AFFECTING_FIXED_KEYS = ("best_metric",)

BUDGET_QUOTA_KEYS = (
    "max_trials",
    "trial_timeout_s",
    "wall_time_s",
    "max_retries",
    "max_gpu_memory_mb",
    "search_trial_budget",
    "search_seconds_budget",
    "confirm_trial_budget",
    "confirm_seconds_budget",
    "eval_seconds_budget",
)


# ---- Shared evidence/unknown formatting helpers (aligned with evidence.py contract) ------------

def _rel_or_str(path: Path, campaign_dir: Path | None) -> str:
    if campaign_dir is not None:
        try:
            return path.resolve().relative_to(Path(campaign_dir).resolve()).as_posix()
        except ValueError:
            pass
    return str(path)


def _evidence_ref(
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


def _unknown(field: str, reason: str, *, source: str | None = None) -> dict[str, Any]:
    try:
        from . import evidence as _ev

        if hasattr(_ev, "make_unknown"):
            return _ev.make_unknown(field, reason, source=source)
    except Exception:
        pass
    return {"field": field, "reason": reason, "value": None, "source": source}


def _sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            try:
                total += child.stat().st_size
            except OSError:
                pass
    return total


# ---- TrainingStates (existing + read-only inspection) ------------------------------------------

def states_dir(attempt: dict) -> Path:
    return Path(attempt["run_dir"]) / STATES_DIR


def trial_states(trial: dict) -> list[dict]:
    """Every verified state of the trial, oldest first: ``{path, step, state, attempt}``."""
    out = []
    for attempt in trial.get("attempts") or []:
        if not attempt.get("run_dir"):
            continue
        for state in list_training_states(states_dir(attempt)):
            out.append({**state, "attempt": attempt["attempt"]})
    return sorted(out, key=lambda s: (s["step"], s["attempt"]))


def verify(path: str | Path) -> bool:
    """True when the state at ``path`` still matches its manifest (checked again right before a resume)."""
    try:
        verify_training_state(Path(path))
        return True
    except (TrainingStateError, OSError, ValueError):
        return False


def drop_states(trial: dict) -> int:
    """Delete the trial's states (they only serve rollbacks inside the trial); returns how many attempts had some."""
    dropped = 0
    for attempt in trial.get("attempts") or []:
        if not attempt.get("run_dir"):
            continue
        directory = states_dir(attempt)
        if directory.is_dir():
            shutil.rmtree(directory, ignore_errors=True)
            dropped += 1
    return dropped


def _step_from_dirname(path: Path) -> int | None:
    match = _STATE_DIR_RE.fullmatch(path.name)
    return int(match.group(1)) if match else None


def inspect_training_state(path: str | Path, *, campaign_dir: Path | None = None) -> dict[str, Any]:
    """Strictly read-only inspection of one TrainingState directory.

    Returns step, manifest digest, manifest contents, integrity check result, training metadata,
    raw evidence citations, and explicit unknowns. Never modifies disk files.
    """
    state_dir = Path(path)
    step = _step_from_dirname(state_dir)
    evidence_refs: list[dict[str, Any]] = []
    unknowns: list[dict[str, Any]] = []

    if not state_dir.is_dir():
        reason = f"TrainingState 目录不存在（可能尚未保存或已被清理）：{state_dir}"
        unknowns.append(_unknown("checkpoint_state", reason, source=str(state_dir)))
        return {
            "found": False,
            "path": str(state_dir),
            "step": step,
            "manifest_digest": None,
            "manifest": None,
            "integrity_ok": False,
            "integrity_error": reason,
            "files": {},
            "state_metadata": {},
            "evidence_refs": evidence_refs,
            "unknowns": unknowns,
        }

    manifest_path = state_dir / "manifest.json"
    manifest_digest = _sha256_file(manifest_path) if manifest_path.is_file() else None
    manifest: dict[str, Any] | None = None
    integrity_ok = False
    integrity_error: str | None = None

    try:
        manifest = verify_training_state(state_dir)
        integrity_ok = True
        if isinstance(manifest.get("step"), int):
            step = manifest["step"]
    except (TrainingStateError, OSError, ValueError) as exc:
        integrity_error = str(exc)
        raw_manifest = read_json(manifest_path) if manifest_path.is_file() else None
        if isinstance(raw_manifest, dict):
            manifest = raw_manifest
            if isinstance(raw_manifest.get("step"), int):
                step = raw_manifest["step"]

    if manifest_path.is_file():
        evidence_refs.append(
            _evidence_ref(
                manifest_path,
                step=step,
                field="manifest_digest",
                value=manifest_digest,
                note="verified" if integrity_ok else f"integrity_failed: {integrity_error}",
                campaign_dir=campaign_dir,
            )
        )
    else:
        unknowns.append(_unknown("manifest.json", "缺少 manifest.json（写入未完成或文件损坏）", source=str(state_dir)))

    checkpoint_json = state_dir / "checkpoint.json"
    checkpoint_npz = state_dir / "checkpoint.npz"
    meta = read_checkpoint_metadata(state_dir / "checkpoint")
    if meta is None and checkpoint_json.is_file():
        meta = read_json(checkpoint_json)
    state_metadata = dict((meta or {}).get("training") or {}) if isinstance(meta, dict) else {}
    if step is None and isinstance(state_metadata.get("global_step"), int):
        step = state_metadata["global_step"]

    if checkpoint_json.is_file():
        evidence_refs.append(
            _evidence_ref(
                checkpoint_json,
                step=step,
                field="training",
                value={"step": step, "loss": state_metadata.get("loss"), "lr": state_metadata.get("lr")},
                campaign_dir=campaign_dir,
            )
        )
    else:
        unknowns.append(_unknown("checkpoint.json", "缺少 checkpoint.json 元数据", source=str(state_dir)))

    if checkpoint_npz.is_file():
        npz_sha = ((manifest or {}).get("files") or {}).get("checkpoint.npz", {}).get("sha256")
        evidence_refs.append(
            _evidence_ref(
                checkpoint_npz,
                step=step,
                field="checkpoint_weights",
                value=npz_sha,
                campaign_dir=campaign_dir,
            )
        )
    else:
        unknowns.append(_unknown("checkpoint.npz", "缺少 checkpoint.npz 权重数组", source=str(state_dir)))

    if not integrity_ok and integrity_error:
        unknowns.append(_unknown("integrity", integrity_error, source=str(manifest_path)))

    return {
        "found": True,
        "path": str(state_dir),
        "step": step,
        "manifest_digest": manifest_digest,
        "manifest": manifest,
        "integrity_ok": integrity_ok,
        "integrity_error": integrity_error,
        "files": dict((manifest or {}).get("files") or {}),
        "state_metadata": state_metadata,
        "evidence_refs": evidence_refs,
        "unknowns": unknowns,
    }


def list_all_trial_states(trial: dict, *, campaign_dir: Path | None = None) -> list[dict[str, Any]]:
    """List every TrainingState directory across a trial's attempts (both valid and corrupted), read-only."""
    out: list[dict[str, Any]] = []
    for attempt in trial.get("attempts") or []:
        if not attempt.get("run_dir"):
            continue
        root = states_dir(attempt)
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or not _STATE_DIR_RE.fullmatch(entry.name):
                continue
            inspected = inspect_training_state(entry, campaign_dir=campaign_dir)
            inspected["attempt"] = attempt.get("attempt")
            out.append(inspected)
    out.sort(key=lambda item: (item["step"] if isinstance(item.get("step"), int) else -1, item.get("attempt") or 0))
    return out


def snapshot_state_verification(trial: dict, *, campaign_dir: Path | None = None) -> list[dict[str, Any]]:
    """Capture compact verification records of a trial's TrainingStates before cleanup."""
    records = []
    for item in list_all_trial_states(trial, campaign_dir=campaign_dir):
        records.append({
            "attempt": item.get("attempt"),
            "step": item.get("step"),
            "path": item.get("path"),
            "manifest_digest": item.get("manifest_digest"),
            "integrity_ok": item.get("integrity_ok"),
            "integrity_error": item.get("integrity_error"),
            "state_metadata": {
                k: item["state_metadata"].get(k)
                for k in ("epoch", "global_step", "loss", "running_loss", "first_loss", "lr")
                if k in item.get("state_metadata", {})
            },
            "verified_unix_s": time.time(),
            "evidence_refs": item.get("evidence_refs") or [],
        })
    return records


# ---- Persistent dispatch_id ledger -------------------------------------------------------------

def make_dispatch_id(
    action: str,
    *,
    campaign_id: str,
    trial_id: str | None = None,
    attempt: int | None = None,
    scope: str | None = None,
) -> str:
    """Deterministic dispatch identifier for idempotent job submission and crash recovery."""
    if action in ("start_training", "train"):
        base = f"train:{campaign_id}:{trial_id}:attempt-{int(attempt or 1)}"
        return f"{base}:{scope}" if scope else base
    if action in ("run_evaluation", "eval"):
        parts = ["eval", campaign_id, scope or "test"]
        if trial_id:
            parts.append(str(trial_id))
        return ":".join(parts)
    parts = [str(action), campaign_id]
    if trial_id:
        parts.append(str(trial_id))
    if attempt is not None:
        parts.append(f"attempt-{int(attempt)}")
    if scope:
        parts.append(str(scope))
    return ":".join(parts)


def dispatch_ledger_path(campaign_dir: str | Path) -> Path:
    return Path(campaign_dir) / DISPATCH_LEDGER_FILE


def load_dispatch_ledger(campaign_dir: str | Path) -> dict[str, Any]:
    with _LEDGER_LOCK:
        raw = read_json(dispatch_ledger_path(campaign_dir))
        if isinstance(raw, dict) and isinstance(raw.get("dispatches"), dict):
            return raw
        return {"schema_version": DISPATCH_LEDGER_SCHEMA_VERSION, "dispatches": {}}


def _save_dispatch_ledger(campaign_dir: str | Path, ledger: dict[str, Any]) -> None:
    ledger["schema_version"] = DISPATCH_LEDGER_SCHEMA_VERSION
    ledger["updated_unix_s"] = time.time()
    write_json(dispatch_ledger_path(campaign_dir), ledger)


def record_dispatch_intent(
    campaign_dir: str | Path,
    dispatch_id: str,
    *,
    action: str,
    target: dict[str, Any],
    payload_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist dispatch intent BEFORE calling ``JobManager.submit``."""
    now = time.time()
    with _LEDGER_LOCK:
        ledger = load_dispatch_ledger(campaign_dir)
        existing = ledger["dispatches"].get(dispatch_id)
        if existing is not None:
            existing["last_seen_unix_s"] = now
            if target and not existing.get("target"):
                existing["target"] = dict(target)
            if payload_summary and not existing.get("payload_summary"):
                existing["payload_summary"] = dict(payload_summary)
            entry = existing
        else:
            entry = {
                "dispatch_id": dispatch_id,
                "action": action,
                "status": "submitting",
                "job_id": None,
                "run_dir": str(target["run_dir"]) if target.get("run_dir") else None,
                "target": dict(target),
                "payload_summary": dict(payload_summary or {}),
                "created_unix_s": now,
                "updated_unix_s": now,
            }
            ledger["dispatches"][dispatch_id] = entry
        _save_dispatch_ledger(campaign_dir, ledger)
        return copy.deepcopy(entry)


def bind_dispatch_job(
    campaign_dir: str | Path,
    dispatch_id: str,
    *,
    job_id: str,
    run_dir: str | Path,
    status: str = "submitted",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bind the concrete ``job_id`` to an existing dispatch intent record."""
    now = time.time()
    with _LEDGER_LOCK:
        ledger = load_dispatch_ledger(campaign_dir)
        entry = ledger["dispatches"].setdefault(
            dispatch_id,
            {
                "dispatch_id": dispatch_id,
                "action": "unknown",
                "status": status,
                "job_id": job_id,
                "run_dir": str(run_dir),
                "target": {},
                "payload_summary": {},
                "created_unix_s": now,
            },
        )
        entry["job_id"] = job_id
        entry["run_dir"] = str(run_dir)
        entry["status"] = status
        entry["updated_unix_s"] = now
        if extra:
            entry.update(extra)
        _save_dispatch_ledger(campaign_dir, ledger)
        return copy.deepcopy(entry)


def _same_path(a: str | Path | None, b: str | Path | None) -> bool:
    if not a or not b:
        return False
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return str(a) == str(b)


def _has_completed_disk_artifact(run_dir: Path) -> bool:
    return (
        (run_dir / "result.json").is_file()
        or (run_dir / "evaluation.json").is_file()
        or (run_dir / "drive" / "summary.json").is_file()
    )


def lookup_dispatch(
    campaign_dir: str | Path,
    dispatch_id: str,
    jobs=None,
    *,
    run_dir: str | Path | None = None,
    campaign_id: str | None = None,
    trial_id: str | None = None,
    attempt: int | None = None,
) -> dict[str, Any] | None:
    """Locate an already-submitted job by ``dispatch_id`` (or matching campaign/trial/attempt/run_dir).

    Checks:
    1. Live/recovered ``JobManager`` jobs (``jobs.list()``) — catches crash-after-submit before write-back!
    2. Persistent dispatch ledger (``<campaign_dir>/dispatches.json``).
    3. ``<run_dir>/command.json`` on disk.
    """
    ledger = load_dispatch_ledger(campaign_dir)
    entry = ledger["dispatches"].get(dispatch_id)
    target_run_dir = Path(run_dir) if run_dir else (Path(entry["run_dir"]) if entry and entry.get("run_dir") else None)

    # 1. Inspect JobManager jobs first (authoritative queue state across crashes/restarts).
    job_list = []
    if jobs is not None and callable(getattr(jobs, "list", None)):
        try:
            job_list = jobs.list() or []
        except Exception:
            job_list = []

    for job in job_list:
        if job.get("dispatch_id") == dispatch_id:
            return {
                "dispatch_id": dispatch_id,
                "job_id": job["id"],
                "job": dict(job),
                "run_dir": job.get("run_dir") or (str(target_run_dir) if target_run_dir else None),
                "ledger_entry": copy.deepcopy(entry) if entry else None,
                "source": "job_manager_dispatch_id",
            }

    if campaign_id and trial_id and attempt is not None:
        for job in job_list:
            if (
                job.get("campaign_id") == campaign_id
                and job.get("trial_id") == trial_id
                and job.get("attempt") == attempt
            ):
                return {
                    "dispatch_id": dispatch_id,
                    "job_id": job["id"],
                    "job": dict(job),
                    "run_dir": job.get("run_dir") or (str(target_run_dir) if target_run_dir else None),
                    "ledger_entry": copy.deepcopy(entry) if entry else None,
                    "source": "job_manager_attempt",
                }

    if target_run_dir is not None:
        for job in job_list:
            if _same_path(job.get("run_dir"), target_run_dir) and (
                campaign_id is None or job.get("campaign_id") in (None, campaign_id)
            ):
                return {
                    "dispatch_id": dispatch_id,
                    "job_id": job["id"],
                    "job": dict(job),
                    "run_dir": job.get("run_dir") or str(target_run_dir),
                    "ledger_entry": copy.deepcopy(entry) if entry else None,
                    "source": "job_manager_run_dir",
                }

    # 2. Check ledger binding against jobs.get() or finished disk artifacts.
    if entry and entry.get("job_id"):
        job_id = entry["job_id"]
        job = None
        if jobs is not None and callable(getattr(jobs, "get", None)):
            try:
                job = jobs.get(job_id)
            except Exception:
                job = None
        if job is not None:
            return {
                "dispatch_id": dispatch_id,
                "job_id": job_id,
                "job": dict(job),
                "run_dir": job.get("run_dir") or entry.get("run_dir"),
                "ledger_entry": copy.deepcopy(entry),
                "source": "ledger_job",
            }
        if target_run_dir is not None and _has_completed_disk_artifact(target_run_dir):
            return {
                "dispatch_id": dispatch_id,
                "job_id": job_id,
                "job": None,
                "run_dir": str(target_run_dir),
                "ledger_entry": copy.deepcopy(entry),
                "source": "disk_artifact",
            }

    # 3. Fallback: command.json inside run_dir.
    if target_run_dir is not None and (target_run_dir / "command.json").is_file():
        cmd = read_json(target_run_dir / "command.json") or {}
        cmd_job_id = cmd.get("job_id")
        cmd_did = cmd.get("dispatch_id")
        if cmd_job_id and (cmd_did is None or cmd_did == dispatch_id):
            job = None
            if jobs is not None and callable(getattr(jobs, "get", None)):
                try:
                    job = jobs.get(cmd_job_id)
                except Exception:
                    job = None
            if job is not None or _has_completed_disk_artifact(target_run_dir):
                return {
                    "dispatch_id": dispatch_id,
                    "job_id": cmd_job_id,
                    "job": dict(job) if job is not None else None,
                    "run_dir": str(target_run_dir),
                    "ledger_entry": copy.deepcopy(entry) if entry else None,
                    "source": "command_json",
                }

    return None


def recover_unrecorded_dispatches(store, jobs) -> list[dict[str, Any]]:
    """Reconcile jobs already submitted to ``JobManager`` whose attempt write-back was interrupted.

    When a crash occurs AFTER ``JobManager.submit`` and BEFORE ``store.save_trial(trial)``, this
    helper locates the orphaned job via ``dispatch_id`` / ``campaign_id``+``trial_id``+``attempt``,
    attaches the attempt record onto ``trial.json``, updates the dispatch ledger, and ensures
    ``command.json`` exists — guaranteeing the job is never submitted twice or double-billed.
    """
    recovered: list[dict[str, Any]] = []
    if jobs is None or not callable(getattr(jobs, "list", None)):
        return recovered
    ledger = load_dispatch_ledger(store.dir)
    job_list = jobs.list() or []

    for job in job_list:
        if job.get("campaign_id") != store.campaign_id:
            continue
        trial_id = job.get("trial_id")
        attempt_no = job.get("attempt")
        if not trial_id or attempt_no is None:
            # Evaluation job reconciliation
            did = job.get("dispatch_id")
            if did and did in ledger["dispatches"] and not ledger["dispatches"][did].get("job_id"):
                bind_dispatch_job(
                    store.dir,
                    did,
                    job_id=job["id"],
                    run_dir=job.get("run_dir") or "",
                    status="adopted",
                    extra={"adopted": True},
                )
                recovered.append({"action": "run_evaluation", "dispatch_id": did, "job_id": job["id"]})
            continue

        trial = store.load_trial(trial_id)
        if trial is None:
            continue
        attempt_no = int(attempt_no)
        did = job.get("dispatch_id") or make_dispatch_id(
            "start_training", campaign_id=store.campaign_id, trial_id=trial_id, attempt=attempt_no
        )
        attempts = trial.setdefault("attempts", [])
        existing_attempt = next(
            (
                a
                for a in attempts
                if a.get("attempt") == attempt_no
                or a.get("job_id") == job["id"]
                or (a.get("dispatch_id") and a.get("dispatch_id") == did)
            ),
            None,
        )
        if existing_attempt is not None:
            if not existing_attempt.get("dispatch_id"):
                existing_attempt["dispatch_id"] = did
                store.save_trial(trial)
            if (ledger["dispatches"].get(did) or {}).get("job_id") == job["id"]:
                continue
            bind_dispatch_job(
                store.dir,
                did,
                job_id=job["id"],
                run_dir=existing_attempt.get("run_dir") or job.get("run_dir") or str(store.attempt_dir(trial_id, attempt_no)),
                status=existing_attempt.get("status") or "submitted",
                extra={"trial_id": trial_id, "attempt": attempt_no},
            )
            continue

        entry = ledger["dispatches"].get(did) or {}
        target = entry.get("target") or {}
        payload = entry.get("payload_summary") or {}
        run_dir = Path(job.get("run_dir") or store.attempt_dir(trial_id, attempt_no))
        run_dir.mkdir(parents=True, exist_ok=True)
        cause = target.get("cause") or "first"
        overrides = dict(target.get("overrides") or {})
        args = payload.get("args") or ((job.get("config") or {}).get("args")) or trial.get("resolved_args") or {}
        if not (run_dir / "command.json").is_file():
            write_json(
                run_dir / "command.json",
                {
                    "command": job.get("command"),
                    "args": args,
                    "job_id": job["id"],
                    "dispatch_id": did,
                    "cause": cause,
                    "overrides": overrides,
                    "adopted": True,
                },
            )
        attempt = {
            "attempt": attempt_no,
            "job_id": job["id"],
            "dispatch_id": did,
            "run_dir": str(run_dir),
            "status": "running",
            "failure": None,
            "submitted_unix_s": job.get("created_unix_s") or entry.get("created_unix_s") or time.time(),
            "finished_unix_s": None,
            "online_stop": None,
            "log_path": job.get("log_path"),
            "cause": cause,
            "overrides": overrides,
            "code_hash": payload.get("code_hash") or trial.get("code_hash"),
            "timeout_s": target.get("timeout_s") or trial.get("effective_timeout_s"),
            "adopted": True,
        }
        attempts.append(attempt)
        attempts.sort(key=lambda a: int(a.get("attempt") or 0))
        if trial.get("status") in ("queued", "running", None):
            trial["status"] = "running"
        store.save_trial(trial)
        bind_dispatch_job(
            store.dir,
            did,
            job_id=job["id"],
            run_dir=run_dir,
            status="adopted",
            extra={"trial_id": trial_id, "attempt": attempt_no, "adopted": True},
        )
        existing_dispatch_events = store.events(0, ("dispatch",))
        if not any(e.get("job_id") == job["id"] or e.get("dispatch_id") == did for e in existing_dispatch_events):
            store.event(
                "dispatch",
                trial_id=trial_id,
                attempt=attempt_no,
                job_id=job["id"],
                dispatch_id=did,
                adopted=True,
                phase=trial.get("phase"),
                params=trial.get("params"),
            )
        else:
            store.event(
                "dispatch_adopted",
                trial_id=trial_id,
                attempt=attempt_no,
                job_id=job["id"],
                dispatch_id=did,
            )
        recovered.append(
            {
                "action": "start_training",
                "trial_id": trial_id,
                "attempt": attempt_no,
                "dispatch_id": did,
                "job_id": job["id"],
                "run_dir": str(run_dir),
            }
        )
    return recovered


# ---- Retention scope & irreversible operation guardrails ---------------------------------------

def normalize_retention_policy(raw: dict[str, Any] | str | None, *, mode: str = "dev") -> dict[str, Any]:
    """Normalize a campaign's retention policy (supports both preset strings and explicit dicts).

    Aligned with ``spec.py`` keys (``cleanup_temp_states``, ``prune_unranked_checkpoints``) while
    accepting aliases (``drop_trial_states_on_finish``, ``prune_checkpoints_on_finish``).
    """
    _ = mode  # reserved for mode-specific future defaults
    if raw is not None and not isinstance(raw, (str, dict)):
        raise ValueError("retention 必须是 JSON 对象或预设名称")
    raw_dict = {"preset": raw} if isinstance(raw, str) else (raw or {})
    preset_name = raw_dict.get("preset")
    if "preset" in raw_dict and (not isinstance(preset_name, str) or preset_name not in RETENTION_PRESETS):
        raise ValueError(f"retention.preset 只能是 {', '.join(RETENTION_PRESETS)}")
    base = copy.deepcopy(RETENTION_PRESETS[preset_name or "keep_baseline_and_top_k"])
    aliases = {"cleanup_temp_states": "drop_trial_states_on_finish",
               "prune_unranked_checkpoints": "prune_checkpoints_on_finish"}
    flags = ("keep_baseline", "cleanup_temp_states", "prune_unranked_checkpoints",
             "allow_overwrite_artifacts", "confirmed_by_operator", "require_confirmation_for_delete")
    unknown = raw_dict.keys() - {"preset", "keep_top_k", "confirmed_unix_s", "label", "description",
                                *flags, *aliases.values()}
    if unknown:
        raise ValueError(f"未知的保留策略字段：{', '.join(sorted(unknown))}")
    for key in (*flags, *aliases.values()):
        if key in raw_dict and type(raw_dict[key]) is not bool:
            raise ValueError(f"retention.{key} 必须是布尔值")
    for key in flags:
        if key in raw_dict:
            base[key] = raw_dict[key]
        elif aliases.get(key) in raw_dict:
            base[key] = raw_dict[aliases[key]]
    for key, alias in aliases.items():
        if key in raw_dict and alias in raw_dict and raw_dict[key] != raw_dict[alias]:
            raise ValueError(f"retention.{key} 与 {alias} 的设置不一致")
    keep_top = raw_dict.get("keep_top_k", base["keep_top_k"])
    if keep_top is not None and (type(keep_top) is not int or not 0 <= keep_top <= 999):
        raise ValueError("retention.keep_top_k 必须是 0～999 的整数或 null")
    base["keep_top_k"] = keep_top

    # Infer preset name if custom flags were supplied without preset
    if not preset_name:
        if not base["confirmed_by_operator"]:
            base["preset"] = "require_confirmation"
        elif not base["cleanup_temp_states"] and not base["prune_unranked_checkpoints"]:
            base["preset"] = "keep_all"
        elif not base["cleanup_temp_states"] and base["prune_unranked_checkpoints"]:
            base["preset"] = "keep_states_prune_models"
        else:
            base["preset"] = "keep_baseline_and_top_k"

    confirmed = raw_dict.get("confirmed_unix_s")
    if confirmed is not None and (type(confirmed) not in (float, int) or not math.isfinite(confirmed) or confirmed < 0):
        raise ValueError("retention.confirmed_unix_s 必须是非负时间戳或 null")
    base["confirmed_unix_s"] = confirmed
    base["drop_trial_states_on_finish"] = base["cleanup_temp_states"]
    base["prune_checkpoints_on_finish"] = base["prune_unranked_checkpoints"]
    return base


def check_cleanup_authorization(
    spec: dict[str, Any],
    *,
    target_kind: str,
    targets: list[dict[str, Any]],
    keep_trial_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Verify whether deleting/overwriting ``targets`` is permitted by the confirmed retention scope.

    ``target_kind``: ``"trial_states"`` | ``"checkpoints"`` | ``"data"`` | ``"artifact_overwrite"``.
    Each target dict may contain ``path``, ``trial_id``, ``attempt``, ``phase``, ``resume_only``, ``description``.
    """
    try:
        policy = normalize_retention_policy(spec.get("retention"), mode=spec.get("mode", "dev"))
    except ValueError:
        # Old persisted configurations with invalid fields require explicit operator approval.
        policy = normalize_retention_policy("require_confirmation")
    auto_cleanup = policy["confirmed_by_operator"] and not policy.get("require_confirmation_for_delete")
    keep_ids = set(keep_trial_ids or ())
    authorized: list[dict[str, Any]] = []
    unauthorized: list[dict[str, Any]] = []
    reasons: list[str] = []

    for item in targets:
        target = dict(item)
        tid = target.get("trial_id")
        if target_kind == "trial_states":
            if auto_cleanup and policy["cleanup_temp_states"]:
                authorized.append(target)
            else:
                unauthorized.append(target)
        elif target_kind == "checkpoints":
            protected_baseline = policy["keep_baseline"] and target.get("phase") == "baseline"
            protected_keep = tid is not None and tid in keep_ids
            resume_only = bool(target.get("resume_only"))
            if (
                auto_cleanup
                and policy["prune_unranked_checkpoints"]
                and (resume_only or (not protected_baseline and not protected_keep))
            ):
                authorized.append(target)
            else:
                unauthorized.append(target)
        elif target_kind == "artifact_overwrite":
            if auto_cleanup and policy["allow_overwrite_artifacts"]:
                authorized.append(target)
            else:
                unauthorized.append(target)
        else:
            # "data" or unknown deletion targets always require explicit confirmation
            unauthorized.append(target)

    if unauthorized:
        if target_kind == "trial_states":
            reasons.append("当前保留策略未授权自动清理临时 TrainingState，需操作者确认后执行")
        elif target_kind == "checkpoints":
            reasons.append("包含超出已确认保留范围的检查点（或未授权裁剪检查点），需操作者确认")
        elif target_kind == "artifact_overwrite":
            reasons.append("当前策略禁止静默覆盖已有产物，需操作者确认")
        else:
            reasons.append("删除或覆盖数据集属于不可逆操作，必须经过操作者确认")

    reason = "；".join(reasons) if reasons else "在已确认的保留与清理策略范围内"
    impact = build_impact_preview(
        "delete_or_overwrite",
        campaign_doc={"spec": spec, "state": {}},
        payload={"target_kind": target_kind, "policy": policy},
        targets=unauthorized if unauthorized else targets,
        operation=f"cleanup_{target_kind}",
    )
    return {
        "authorized": len(unauthorized) == 0,
        "category": "delete_or_overwrite",
        "policy": policy,
        "authorized_targets": authorized,
        "unauthorized_targets": unauthorized,
        "reason": reason,
        "impact_preview": impact,
    }


def classify_irreversible_request(
    operation: str,
    payload: dict[str, Any] | None,
    *,
    campaign_doc: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Classify whether an operation falls into one of the 4 irreversible Work-2 categories.

    Returns ``None`` when the operation is safe / reversible / within confirmed policy.
    """
    payload = dict(payload or {})
    doc = campaign_doc or {}
    spec = doc.get("spec") or {}
    state = doc.get("state") or {}
    started = bool(state.get("started_unix_s") or state.get("status") not in (None, "draft"))

    def _result(category: str, *, reason: str, affected_fields: list[str], linked: bool | None = None) -> dict[str, Any]:
        meta = IRREVERSIBLE_CATEGORY_META[category]
        creates_linked = bool(meta["creates_linked_campaign"] and started) if linked is None else bool(linked)
        return {
            "category": category,
            "category_label": meta["label"],
            "irreversible": True,
            "requires_confirmation": True,
            "creates_linked_campaign": creates_linked,
            "reason": reason,
            "affected_fields": affected_fields,
        }

    op = str(operation or "").strip().lower()
    if op in ("delete_or_overwrite", "delete_data", "overwrite_data", "cleanup_states", "cleanup_trial_states",
              "cleanup_checkpoints", "prune_checkpoints", "delete_checkpoint"):
        return _result(
            "delete_or_overwrite",
            reason=payload.get("reason") or "请求删除或覆盖数据/检查点/状态目录，超出已确认自动清理范围",
            affected_fields=[str(payload.get("target_kind") or op)],
            linked=False,
        )
    if op in ("expand_quota_or_gpu", "expand_quota", "occupy_gpu", "bypass_gpu_lock"):
        return _result(
            "expand_quota_or_gpu",
            reason=payload.get("reason") or "请求扩大已确认配额或占用外部 GPU 资源",
            affected_fields=sorted(str(k) for k in payload.keys() if k != "reason"),
            linked=False,
        )
    if op in ("change_objective_or_metric", "change_objective", "change_metric", "update_objective", "update_metric"):
        return _result(
            "change_objective_or_metric",
            reason=payload.get("reason") or "请求更改评测指标、优化方向或评测口径",
            affected_fields=sorted(str(k) for k in (payload.get("objective") or payload).keys()),
        )
    if op in ("modify_split_or_test", "modify_split", "change_split", "update_split", "modify_test_set",
              "update_dataset"):
        return _result(
            "modify_split_or_test",
            reason=payload.get("reason") or "请求改动数据集、样本范围或训练/验证/测试划分",
            affected_fields=sorted(str(k) for k in (payload.get("fixed") or payload).keys()),
        )

    if op == "update_campaign":
        # Check split / test set changes first (highest comparability impact)
        fixed_patch = payload.get("fixed") if isinstance(payload.get("fixed"), dict) else {}
        cur_fixed = spec.get("fixed") or {}
        changed_split = [
            f"fixed.{k}" for k in SPLIT_AFFECTING_FIXED_KEYS if k in fixed_patch and fixed_patch[k] != cur_fixed.get(k)
        ]
        if changed_split:
            return _result(
                "modify_split_or_test",
                reason="修改数据或划分参数（" + "、".join(changed_split) + "）会破坏已有结果的同口径可比性",
                affected_fields=changed_split,
            )

        # Check objective / evaluation metric changes
        obj_patch = payload.get("objective") if isinstance(payload.get("objective"), dict) else {}
        cur_obj = spec.get("objective") or {}
        changed_obj = [f"objective.{k}" for k in obj_patch if obj_patch[k] != cur_obj.get(k)]
        changed_obj += [
            f"fixed.{k}" for k in OBJECTIVE_AFFECTING_FIXED_KEYS if k in fixed_patch and fixed_patch[k] != cur_fixed.get(k)
        ]
        if "evaluator" in payload or "evaluator_version" in payload:
            changed_obj.append("evaluator")
        if changed_obj:
            return _result(
                "change_objective_or_metric",
                reason="修改评测口径或目标（" + "、".join(changed_obj) + "）会影响已有排序与确认结论",
                affected_fields=changed_obj,
            )

        # Check quota expansion / external GPU occupation
        budget_patch = payload.get("budget") if isinstance(payload.get("budget"), dict) else {}
        cur_budget = spec.get("budget") or {}
        expanded: list[str] = []
        for k in BUDGET_QUOTA_KEYS:
            if k not in budget_patch:
                continue
            new_v, old_v = budget_patch[k], cur_budget.get(k)
            if new_v == old_v:
                continue
            if k == "max_gpu_memory_mb":
                # Raising memory limit or removing an existing cap expands GPU quota
                if old_v is not None and (new_v is None or float(new_v) > float(old_v)):
                    expanded.append(f"budget.{k}")
            elif isinstance(new_v, (int, float)) and (old_v is None or float(new_v) > float(old_v)):
                expanded.append(f"budget.{k}")
        if payload.get("bypass_gpu_lock") or payload.get("occupy_external_gpu"):
            expanded.append("gpu_exclusivity")
        if expanded:
            return _result(
                "expand_quota_or_gpu",
                reason="扩大预算配额或 GPU 占用权限（" + "、".join(expanded) + "）需操作者确认",
                affected_fields=expanded,
                linked=False,
            )

        # Check delete / overwrite directives
        if payload.get("delete_targets") or payload.get("overwrite_artifacts"):
            return _result(
                "delete_or_overwrite",
                reason="请求删除或覆盖已有产物/检查点，需操作者确认",
                affected_fields=["delete_targets" if payload.get("delete_targets") else "overwrite_artifacts"],
                linked=False,
            )

    return None


def build_impact_preview(
    category: str,
    *,
    campaign_doc: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
    targets: list[dict[str, Any]] | None = None,
    operation: str | None = None,
) -> dict[str, Any]:
    """Build structured impact preview for Reporter Markdown and Console pending confirmation UI."""
    meta = IRREVERSIBLE_CATEGORY_META.get(
        category,
        {"label": category, "risk_level": "high", "creates_linked_campaign": False, "description": ""},
    )
    doc = campaign_doc or {}
    spec = doc.get("spec") or {}
    state = doc.get("state") or {}
    cid = spec.get("campaign_id")
    started = bool(state.get("started_unix_s") or state.get("status") not in (None, "draft"))
    creates_linked = bool(meta.get("creates_linked_campaign") and started)
    payload = dict(payload or {})
    targets = list(targets or [])

    affected_files: list[str] = []
    affected_trials: list[str] = []
    estimated_bytes = 0
    for item in targets:
        if item.get("path"):
            p = Path(item["path"])
            affected_files.append(str(item["path"]))
            estimated_bytes += _dir_bytes(p)
        if item.get("trial_id") and item["trial_id"] not in affected_trials:
            affected_trials.append(str(item["trial_id"]))

    before: dict[str, Any] = {}
    after: dict[str, Any] = {}
    if category == "expand_quota_or_gpu":
        before = dict(spec.get("budget") or {})
        after = {**before, **(payload.get("budget") or {k: v for k, v in payload.items() if k in BUDGET_QUOTA_KEYS})}
        if payload.get("bypass_gpu_lock") or payload.get("occupy_external_gpu"):
            after["gpu_exclusivity"] = "external_gpu_requested"
    elif category == "change_objective_or_metric":
        before = {"objective": spec.get("objective"), "best_metric": (spec.get("fixed") or {}).get("best_metric")}
        after = {
            "objective": {**(spec.get("objective") or {}), **(payload.get("objective") or {})},
            "best_metric": (payload.get("fixed") or {}).get("best_metric", before["best_metric"]),
        }
    elif category == "modify_split_or_test":
        cur_fixed = spec.get("fixed") or {}
        fixed_patch = payload.get("fixed") if isinstance(payload.get("fixed"), dict) else payload
        before = {k: cur_fixed.get(k) for k in SPLIT_AFFECTING_FIXED_KEYS if k in cur_fixed or k in fixed_patch}
        after = {**before, **{k: fixed_patch[k] for k in SPLIT_AFFECTING_FIXED_KEYS if k in fixed_patch}}
    elif category == "delete_or_overwrite":
        before = {"target_kind": payload.get("target_kind") or operation, "target_count": len(targets)}
        after = {"action": "delete_or_overwrite", "estimated_bytes": estimated_bytes}

    if category == "delete_or_overwrite":
        size_mb = estimated_bytes / (1024 * 1024)
        summary = (
            f"将删除或覆盖 {len(affected_files) or len(targets)} 项目标"
            + (f"（涉及 trial: {', '.join(affected_trials[:6])}）" if affected_trials else "")
            + (f"，预计释放/影响 {size_mb:.2f} MiB" if estimated_bytes else "")
        )
        recommendation = "确认前请核对保留范围，避免误删基线、前 K 名模型或尚需回放的检查点。"
    elif category == "expand_quota_or_gpu":
        summary = f"将扩大配额或 GPU 占用权限（campaign={cid or '未指定'}）"
        recommendation = "确认机时与 GPU 空闲窗口后再批准，避免干扰其他训练任务。"
    elif category == "change_objective_or_metric":
        summary = (
            f"更改评测口径或目标（{before.get('objective')} → {after.get('objective')}）"
            + ("；确认后将创建关联新 campaign，原 campaign 保持只读可追溯" if creates_linked else "")
        )
        recommendation = "已开跑实验应通过关联新 campaign 切换目标指标，保留原实验证据链完整。"
    elif category == "modify_split_or_test":
        summary = (
            f"改动数据或划分设置（{', '.join(sorted(after.keys())) or 'split'}）"
            + ("；确认后将创建关联新 campaign，原 campaign 保持只读可追溯" if creates_linked else "")
        )
        recommendation = "测试集与划分在选模期间必须冻结；确认后将以新 campaign 记录新划分结果。"
    else:
        summary = meta.get("description") or f"不可逆操作：{category}"
        recommendation = "请操作者复核影响范围后再确认。"

    return {
        "category": category,
        "category_label": meta["label"],
        "operation": operation or category,
        "summary": summary,
        "risk_level": meta["risk_level"],
        "creates_linked_campaign": creates_linked,
        "parent_campaign_id": cid,
        "affected_files": affected_files,
        "affected_trials": affected_trials,
        "estimated_bytes": estimated_bytes,
        "before": before,
        "after": after,
        "reversible": False,
        "recommendation": recommendation,
    }


def normalize_deletion_targets(store, targets, *, kind: str | None = None, repo_root: Path | None = None,
                               frozen: bool = False) -> list[dict[str, Any]]:
    """Resolve and validate target paths before preview, or verify previously displayed absolute paths."""
    if not isinstance(targets, list):
        raise ValueError("删除目标必须是路径列表")
    if not targets:
        return []
    campaign = store.dir.resolve()
    data_root = None
    if kind == "data":
        if repo_root is None:
            raise ValueError("删除数据需要已知的项目目录")
        repo_root = repo_root.resolve()
        data_root = repo_root / normalize_dataset(store.load()["spec"].get("fixed", {}).get("data"))
        if data_root.resolve() != data_root:
            raise ValueError("数据目录已被重定向")
    normalized = {}
    for item in targets:
        raw_path = item.get("path") if isinstance(item, dict) else item
        if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
            raise ValueError("每个删除目标必须有有效路径")
        path = Path(raw_path)
        if not path.is_absolute():
            if path.anchor:
                raise ValueError(f"删除目标需要完整路径：{raw_path}")
            if frozen:
                # Old requests executed relative paths from the process working directory.
                path = Path.cwd() / path
            elif data_root is not None:
                from_repo = repo_root / path
                path = from_repo if from_repo.is_relative_to(data_root) else data_root / path
            else:
                path = campaign / path
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"无法解析删除目标：{raw_path}") from exc
        if frozen and resolved != Path(os.path.abspath(path)):
            raise ValueError(f"审批后的删除路径发生重定向：{raw_path}")

        target = {**(item if isinstance(item, dict) else {}), "path": str(resolved)}
        if data_root is not None:
            if not resolved.is_relative_to(data_root):
                raise ValueError(f"删除目标超出本 campaign 的数据目录：{raw_path}")
        else:
            trials_root = campaign / "trials"
            parts = resolved.relative_to(trials_root).parts if resolved.is_relative_to(trials_root) else ()
            under_attempt = len(parts) >= 3 and re.fullmatch(r"attempt-[1-9][0-9]*", parts[1]) is not None
            if under_attempt:
                store.trial_dir(parts[0])
                target.update(trial_id=parts[0], attempt=int(parts[1].removeprefix("attempt-")))
            required = {"trial_states": "states", "checkpoints": "checkpoints"}.get(kind)
            if required is not None:
                allowed = under_attempt and parts[2] == required
            else:
                allowed = under_attempt or (
                    resolved != campaign / "report" and resolved.is_relative_to(campaign / "report")
                )
            if not allowed:
                raise ValueError(f"删除目标超出本 campaign 的产物目录：{raw_path}")
        normalized.setdefault(resolved, target)
    return list(normalized.values())


def remove_deletion_targets(targets: list[dict[str, Any]]) -> list[str]:
    """Remove the canonical paths previously validated for this operation."""
    removed = []
    for target in targets:
        path = Path(target["path"])
        if path.resolve() != path:
            raise ValueError(f"删除目标已被重定向：{path}")
        if path.is_dir():
            shutil.rmtree(path)
            removed.append(str(path))
        elif path.is_file():
            path.unlink()
            removed.append(str(path))
    return removed


def create_irreversible_pending(
    store,
    *,
    category: str,
    operation: str,
    payload: dict[str, Any],
    impact_preview: dict[str, Any] | None = None,
    targets: list | None = None,
    repo_root: Path | None = None,
    source: str = "system",
    precheck: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a pending-confirmation entry in ``state['pending']`` for an irreversible operation."""
    if category not in IRREVERSIBLE_CATEGORIES:
        raise ValueError(f"未知不可逆操作类别：{category}")

    deletion_paths = None
    if category == "delete_or_overwrite":
        kind = payload.get("target_kind")
        if kind is not None and not isinstance(kind, str):
            raise ValueError("target_kind 必须是字符串")
        if kind is None and operation in ("delete_data", "overwrite_data"):
            kind = "data"
        raw_targets = targets if targets is not None else payload.get("targets", payload.get("delete_targets", []))
        targets = normalize_deletion_targets(store, raw_targets, kind=kind, repo_root=repo_root)
        deletion_paths = [t["path"] for t in targets]
        payload = {k: v for k, v in payload.items() if k not in ("targets", "delete_targets", "trial")}
        payload.update(target_kind=kind, targets=[{"path": path} for path in deletion_paths])
        impact_preview = None
    if impact_preview is None:
        impact_preview = build_impact_preview(
            category, campaign_doc=store.load(), payload=payload, targets=targets, operation=operation,
        )

    created_item: dict[str, Any] = {}
    is_duplicate = False

    def put(state: dict[str, Any]) -> None:
        nonlocal created_item, is_duplicate
        pending = state.setdefault("pending", [])
        for existing in pending:
            if (
                existing.get("status") == "pending_confirmation"
                and existing.get("kind") == "irreversible_operation"
                and existing.get("category") == category
                and existing.get("operation") == operation
                and existing.get("payload") == payload
            ):
                created_item = dict(existing)
                is_duplicate = True
                return
        pid = f"pa-{len(pending) + 1:03d}"
        item = {
            "id": pid,
            "kind": "irreversible_operation",
            "campaign_id": store.campaign_id,
            "source": source,
            "category": category,
            "category_label": IRREVERSIBLE_CATEGORY_META[category]["label"],
            "operation": operation,
            "payload": copy.deepcopy(payload),
            "impact_preview": copy.deepcopy(impact_preview),
            "creates_linked_campaign": bool(impact_preview.get("creates_linked_campaign")),
            "linked_campaign_id": None,
            "proposals": [],
            "precheck": precheck or {"passed": True, "reasons": []},
            "status": "pending_confirmation",
            "created_unix_s": time.time(),
        }
        if deletion_paths is not None:
            item["approved_deletion_paths"] = deletion_paths
        pending.append(item)
        created_item = dict(item)

    store.update_state(put)
    if not is_duplicate:
        store.event(
            "pending",
            pending_id=created_item["id"],
            pending_kind="irreversible_operation",
            category=category,
            operation=operation,
            creates_linked_campaign=created_item["creates_linked_campaign"],
            summary=impact_preview.get("summary"),
            impact_preview=impact_preview,
            source=source,
        )
    return created_item


def _sanitize_campaign_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", raw.lower()).strip("-_")
    if len(cleaned) < 3:
        cleaned = (cleaned + "-linked")[:64]
    if not re.match(r"[a-z0-9]", cleaned):
        cleaned = "c-" + cleaned
    return cleaned[:64]


def build_linked_campaign_spec(
    parent_doc: dict[str, Any],
    patch: dict[str, Any],
    *,
    new_campaign_id: str | None = None,
    pending_id: str | None = None,
    category: str | None = None,
    reason: str = "",
) -> dict[str, Any]:
    """Build a derived campaign spec for confirmed objective/split changes on a started campaign.

    Keeps the original campaign untouched and traceable. Returns a validated-ready raw spec dict
    plus ``_lineage`` metadata if ``spec.py`` does not yet declare a top-level ``lineage`` key.
    """
    parent_spec = copy.deepcopy(parent_doc.get("spec") or {})
    parent_id = str(parent_spec.get("campaign_id") or "campaign")
    base = {k: v for k, v in parent_spec.items() if k != "schema_version"}

    for key, value in (patch or {}).items():
        if key == "campaign_id":
            continue
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = {**base[key], **copy.deepcopy(value)}
        else:
            base[key] = copy.deepcopy(value)

    # If split parameters changed without explicitly specifying a new split_file, clear the parent's
    # split_file so create_campaign generates a fresh split matching the updated settings.
    fixed_patch = (patch or {}).get("fixed") if isinstance((patch or {}).get("fixed"), dict) else {}
    parent_fixed = parent_spec.get("fixed") or {}
    split_changed = any(
        k in fixed_patch and fixed_patch[k] != parent_fixed.get(k)
        for k in SPLIT_AFFECTING_FIXED_KEYS
        if k != "split_file"
    )
    if split_changed and "split_file" not in fixed_patch:
        base.setdefault("fixed", {})["split_file"] = None

    if new_campaign_id:
        derived_id = _sanitize_campaign_id(new_campaign_id)
    else:
        suffix = time.strftime("%H%M%S")
        derived_id = _sanitize_campaign_id(f"{parent_id[:46]}-linked-{suffix}")
    base["campaign_id"] = derived_id

    if not (patch or {}).get("title"):
        parent_title = parent_spec.get("title") or parent_id
        tag = IRREVERSIBLE_CATEGORY_META.get(category or "", {}).get("label") or "变更配置"
        base["title"] = f"{parent_title}（关联衍生 · {tag} · 源自 {parent_id}）"

    lineage = {
        "parent_campaign_id": parent_id,
        "derived_from_pending_id": pending_id,
        "change_category": category,
        "change_reason": reason,
        "created_unix_s": time.time(),
    }

    # Include `lineage` directly in spec only when spec.default_spec() recognizes it, filtering to allowed keys.
    try:
        from .spec import default_spec

        defaults = default_spec()
        if "lineage" in defaults:
            allowed_lin = set(defaults["lineage"]) if isinstance(defaults["lineage"], dict) else set(lineage)
            base["lineage"] = {k: v for k, v in lineage.items() if k in allowed_lin}
    except Exception:
        pass

    return {"spec": base, "lineage": lineage, "campaign_id": derived_id, "parent_campaign_id": parent_id}


def format_pending_impact_markdown(pending_items: list[dict[str, Any]]) -> list[str]:
    """Format irreversible pending-confirmation items with impact scope for Reporter."""
    irreversible = [p for p in (pending_items or []) if p.get("kind") == "irreversible_operation" or p.get("category")]
    if not irreversible:
        return []
    lines = [
        "### 不可逆操作待确认项与影响范围",
        "",
        "| 编号 | 类别 | 操作 | 状态 | 影响范围 | 关联新 campaign |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in irreversible:
        preview = item.get("impact_preview") or {}
        cat_label = item.get("category_label") or IRREVERSIBLE_CATEGORY_META.get(item.get("category") or "", {}).get(
            "label", item.get("category") or "—"
        )
        linked = item.get("linked_campaign_id") or ("确认后新建" if item.get("creates_linked_campaign") else "—")
        summary = str(preview.get("summary") or "—").replace("|", "\\|")
        lines.append(
            f"| {item.get('id') or '—'} | {cat_label} | {item.get('operation') or item.get('kind') or '—'} | "
            f"{item.get('status') or '—'} | {summary} | {linked} |"
        )
    lines.append("")
    return lines
