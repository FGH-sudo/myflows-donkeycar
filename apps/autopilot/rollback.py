"""Exact rollback, checkpoint inspection, OOM derivation and verified-config fallback (spec §6.5, E3, P0·3).

A trial that ends ``nan`` or ``diverged`` while the campaign has ``rollback.enabled`` (and is not in controlled
ablation mode) gets a new attempt that resumes, bit for bit, from the newest healthy state any of its attempts
saved (``apps.train --resume-state``), with the learning rate multiplied by ``rollback.lr_factor``. A state is
healthy when it was saved before the anomaly began (the online monitor records ``since_step``: the NaN row, the
trough before a rising loss, or the first window of an explosion), its losses are finite, its running loss is at
most ``divergence_factor`` times the run's first loss, and its manifest checksum verifies cleanly.

When exact TrainingState rollback is unavailable (distributed run, corrupted checkpoint, missing snapshot, or
rollback cap reached), the exact reason is recorded in structured fields/unknowns, and a read-only
``verified_config_fallback`` can reference an already-verified configuration on the same data split and code
version (spawning a fresh trial counted in budget only when new-seed verification is explicitly requested).

An OOM is not rolled back: the trial stays failed and a new trial with half the batch is derived instead (unless
disabled in controlled ablation mode).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Callable

from MyFlows.utils.checkpoint import TrainingStateError, verify_training_state

from .files import read_json, read_jsonl
from .state import states_dir, trial_states, verify

ROLLBACK_KINDS = ("nan", "diverged")
DEFAULTS = {"enabled": False, "max_rollbacks": 2, "lr_factor": 0.5, "state_every": 20, "oom_half_batch": True}


def settings(spec: dict) -> dict:
    return {**DEFAULTS, **(spec.get("rollback") or {})}


def controlled_ablation_guards(spec: dict) -> dict:
    """Return whether controlled ablation mode disables param-change rollback and/or automatic OOM derivation."""
    spec = spec or {}
    ablation = spec.get("ablation") or {}
    experiment = spec.get("experiment") or {}
    protocol = spec.get("protocol") or {}
    rb = spec.get("rollback") or {}
    controlled = bool(
        spec.get("controlled_mode")
        or ablation.get("enabled")
        or ablation.get("controlled_mode")
        or experiment.get("controlled_mode")
        or experiment.get("controlled")
        or protocol.get("controlled_mode")
    )
    disable_param_rollback = bool(
        controlled
        or ablation.get("disable_param_rollback")
        or experiment.get("disable_param_rollback")
        or protocol.get("disable_param_rollback")
        or rb.get("disable_param_rollback")
    )
    disable_oom_derive = bool(
        controlled
        or ablation.get("disable_oom_derive")
        or experiment.get("disable_oom_derive")
        or protocol.get("disable_oom_derive")
        or rb.get("disable_oom_derive")
    )
    reason = None
    if controlled:
        reason = "对照消融模式关闭参数变更型回滚与自动 OOM 派生，防止静态对照组变为自适应组"
    elif disable_param_rollback and disable_oom_derive:
        reason = "实验协议关闭参数变更型回滚与自动 OOM 派生"
    elif disable_param_rollback:
        reason = "实验协议关闭参数变更型回滚"
    elif disable_oom_derive:
        reason = "实验协议关闭自动 OOM 派生"
    return {
        "controlled_mode": controlled,
        "disable_param_rollback": disable_param_rollback,
        "disable_oom_derive": disable_oom_derive,
        "reason": reason,
    }


def failure_step(attempt: dict) -> int | None:
    """The global step at which the attempt failed: from result.json, attempt failure/online_stop, or metrics.jsonl."""
    run_dir = Path(attempt["run_dir"]) if attempt.get("run_dir") else None
    result_failure = (read_json(run_dir / "result.json") or {}).get("failure") if run_dir else None
    failure = result_failure or attempt.get("failure") or attempt.get("online_stop") or {}
    if isinstance(failure.get("step"), int):
        return failure["step"]
    if isinstance((attempt.get("online_stop") or {}).get("step"), int):
        return attempt["online_stop"]["step"]
    if run_dir is None:
        return None
    steps = [r.get("step") for r in read_jsonl(run_dir / "metrics.jsonl") if r.get("kind") == "step"]
    steps = [s for s in steps if isinstance(s, int)]
    return max(steps) if steps else None


def anomaly_start_step(attempt: dict) -> int | None:
    """First step of the anomaly (``since_step`` for divergence/explosion, or failure step for NaN)."""
    failure = attempt.get("failure") or {}
    online = attempt.get("online_stop") or {}
    if isinstance(failure.get("since_step"), int):
        return failure["since_step"]
    if isinstance(online.get("since_step"), int):
        return online["since_step"]
    if failure.get("kind") == "nan":
        return failure_step(attempt)
    return None


def _finite(*values) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values if v is not None)


def _manifest_digest(state_path: Path) -> str | None:
    manifest = state_path / "manifest.json"
    try:
        return hashlib.sha256(manifest.read_bytes()).hexdigest()
    except OSError:
        return None


def _parse_step_dir_name(name: str) -> int | None:
    if name.startswith("step-"):
        raw = name[5:]
        if raw.isdigit():
            return int(raw)
    return None


def _read_single_checkpoint(path: Path, *, attempt_no: int, checkpoint_reader: Callable | None = None) -> dict:
    """Read and verify one TrainingState directory without mutating anything."""
    if checkpoint_reader is not None:
        try:
            info = checkpoint_reader(path=path, attempt=attempt_no)
            if isinstance(info, dict):
                return info
        except TypeError:
            pass
    step_guess = _parse_step_dir_name(path.name)
    manifest_path = path / "manifest.json"
    evidence_ref = {"file": str(manifest_path), "step": step_guess, "line": None, "field": "training_state"}
    try:
        manifest = verify_training_state(path)
        meta = read_json(path / "checkpoint.json") or {}
        training = meta.get("training") or {}
        step = manifest.get("step") if isinstance(manifest, dict) and isinstance(manifest.get("step"), int) else step_guess
        if step is None and isinstance(training.get("global_step"), int):
            step = training["global_step"]
        evidence_ref["step"] = step
        return {
            "path": path,
            "step": step,
            "attempt": attempt_no,
            "state": training,
            "verified": True,
            "manifest_digest": _manifest_digest(path),
            "error": None,
            "evidence_ref": evidence_ref,
        }
    except (TrainingStateError, OSError, ValueError) as exc:
        return {
            "path": path,
            "step": step_guess,
            "attempt": attempt_no,
            "state": {},
            "verified": False,
            "manifest_digest": _manifest_digest(path),
            "error": str(exc),
            "evidence_ref": evidence_ref,
        }


def inspect_trial_checkpoints(trial: dict, *, checkpoint_reader: Callable | None = None) -> dict:
    """Inspect all TrainingStates across a trial's attempts (read-only), separating verified and corrupted states."""
    verified: list[dict] = []
    corrupted: list[dict] = []
    seen_paths: set[str] = set()

    # First check via explicit checkpoint_reader if it accepts (trial=...) batch form.
    if checkpoint_reader is not None:
        try:
            batch = checkpoint_reader(trial=trial)
            if isinstance(batch, dict) and ("verified" in batch or "states" in batch):
                for item in batch.get("verified") or batch.get("states") or []:
                    p = Path(item["path"])
                    key = str(p)
                    seen_paths.add(key)
                    is_ok = bool(item.get("verified", item.get("ok", True)))
                    entry = {
                        "path": p,
                        "step": item.get("step"),
                        "attempt": item.get("attempt"),
                        "state": item.get("state") or {},
                        "verified": is_ok,
                        "manifest_digest": item.get("manifest_digest") or _manifest_digest(p),
                        "error": item.get("error"),
                        "evidence_ref": item.get("evidence_ref") or {
                            "file": str(p / "manifest.json"), "step": item.get("step"), "line": None,
                            "field": "training_state",
                        },
                    }
                    (verified if is_ok else corrupted).append(entry)
                for item in batch.get("corrupted") or []:
                    p = Path(item["path"])
                    seen_paths.add(str(p))
                    corrupted.append({
                        "path": p,
                        "step": item.get("step"),
                        "attempt": item.get("attempt"),
                        "state": item.get("state") or {},
                        "verified": False,
                        "manifest_digest": item.get("manifest_digest"),
                        "error": item.get("error") or "checkpoint integrity verification failed",
                        "evidence_ref": item.get("evidence_ref") or {
                            "file": str(p / "manifest.json"), "step": item.get("step"), "line": None,
                            "field": "training_state",
                        },
                    })
                verified.sort(key=lambda c: (c["step"] if isinstance(c.get("step"), int) else -1, c.get("attempt") or 0))
                corrupted.sort(key=lambda c: (c["step"] if isinstance(c.get("step"), int) else -1, c.get("attempt") or 0))
                return {"verified": verified, "corrupted": corrupted, "total_found": len(verified) + len(corrupted)}
        except TypeError:
            pass

    # Standard read-only discovery via state.trial_states + raw disk scan to expose corrupted snapshots.
    for item in trial_states(trial):
        p = Path(item["path"])
        key = str(p)
        seen_paths.add(key)
        verified.append({
            **item,
            "path": p,
            "verified": True,
            "manifest_digest": _manifest_digest(p),
            "error": None,
            "evidence_ref": {"file": str(p / "manifest.json"), "step": item["step"], "line": None,
                             "field": "training_state"},
        })

    for attempt in trial.get("attempts") or []:
        if not attempt.get("run_dir"):
            continue
        directory = states_dir(attempt)
        if not directory.is_dir():
            continue
        for child in sorted(directory.iterdir()):
            if not child.is_dir() or not child.name.startswith("step-"):
                continue
            if str(child) in seen_paths:
                continue
            seen_paths.add(str(child))
            info = _read_single_checkpoint(child, attempt_no=attempt.get("attempt", 1),
                                           checkpoint_reader=checkpoint_reader)
            (verified if info["verified"] else corrupted).append(info)

    verified.sort(key=lambda c: (c["step"] if isinstance(c.get("step"), int) else -1, c.get("attempt") or 0))
    corrupted.sort(key=lambda c: (c["step"] if isinstance(c.get("step"), int) else -1, c.get("attempt") or 0))
    return {"verified": verified, "corrupted": corrupted, "total_found": len(verified) + len(corrupted)}


def find_healthy_state(trial: dict, attempt: dict, spec: dict, *, checkpoint_reader: Callable | None = None) -> dict:
    """Detailed healthy-state lookup returning state, reason, reason_code, checkpoint_summary, and unknowns."""
    failure = attempt.get("failure") or {}
    kind = failure.get("kind")
    fail = failure_step(attempt)
    online = spec.get("online") or {}
    margin = int(online.get("window_steps", 10)) * int(online.get("divergence_windows", 3)) if kind == "diverged" else 0
    factor = float(online.get("divergence_factor", 3.0))
    since = anomaly_start_step(attempt)
    cutoff = since - 1 if isinstance(since, int) else (fail - 1 - margin if fail is not None else None)

    inspected = inspect_trial_checkpoints(trial, checkpoint_reader=checkpoint_reader)
    candidates = inspected["verified"]
    corrupted = inspected["corrupted"]
    summary = {
        "total_found": inspected["total_found"],
        "verified_count": len(candidates),
        "corrupted_count": len(corrupted),
        "corrupted_states": [
            {"path": str(c["path"]), "step": c.get("step"), "attempt": c.get("attempt"), "error": c.get("error")}
            for c in corrupted
        ],
        "cutoff_step": cutoff,
        "anomaly_start_step": since,
        "failure_step": fail,
        "selected": None,
        "compatible_with_anomaly_start": False,
    }
    unknowns: list[dict] = []

    if not candidates and not corrupted:
        reason = "没有可用的 TrainingState（trial 未开启 --state-every，或失败前还没保存过）"
        unknowns.append({"field": "training_state", "reason": reason, "value": None})
        return {
            "state": None, "reason": reason, "reason_code": "no_training_state",
            "cutoff": cutoff, "fail_step": fail, "anomaly_start_step": since,
            "checkpoint_summary": summary, "unknowns": unknowns,
        }

    if not candidates and corrupted:
        err = corrupted[-1].get("error") or "manifest/checksum mismatch"
        reason = f"检测到 {len(corrupted)} 个 TrainingState，但全部校验失败（状态损坏：{err}），无法精确回滚"
        unknowns.append({"field": "training_state", "reason": reason, "value": None})
        return {
            "state": None, "reason": reason, "reason_code": "corrupted_checkpoint",
            "cutoff": cutoff, "fail_step": fail, "anomaly_start_step": since,
            "checkpoint_summary": summary, "unknowns": unknowns,
        }

    healthy = []
    for c in candidates:
        s = c.get("state") or {}
        if cutoff is not None and isinstance(c.get("step"), int) and c["step"] > cutoff:
            continue
        if not _finite(s.get("loss"), s.get("running_loss"), s.get("last_mean_loss")):
            continue
        # A state whose loss had already blown up is finite but not healthy (for NaN as well as divergence).
        if s.get("first_loss") and s.get("running_loss") is not None \
                and s["running_loss"] > factor * float(s["first_loss"]):
            continue
        healthy.append(c)

    if not healthy:
        pre_cutoff_corrupted = [
            c for c in corrupted
            if cutoff is None or (isinstance(c.get("step"), int) and c["step"] <= cutoff)
        ]
        if pre_cutoff_corrupted:
            err = pre_cutoff_corrupted[-1].get("error") or "manifest/checksum mismatch"
            reason = f"异常起点前仅有损坏的 TrainingState（共 {len(pre_cutoff_corrupted)} 个校验失败：{err}）"
            unknowns.append({"field": "training_state", "reason": reason, "value": None})
            return {
                "state": None, "reason": reason, "reason_code": "corrupted_checkpoint",
                "cutoff": cutoff, "fail_step": fail, "anomaly_start_step": since,
                "checkpoint_summary": summary, "unknowns": unknowns,
            }
        reason = f"失败步 {fail} 之前没有健康的 TrainingState（已检查 {len(candidates)} 个）"
        unknowns.append({"field": "healthy_training_state", "reason": reason, "value": None})
        return {
            "state": None, "reason": reason, "reason_code": "no_healthy_state_before_anomaly",
            "cutoff": cutoff, "fail_step": fail, "anomaly_start_step": since,
            "checkpoint_summary": summary, "unknowns": unknowns,
        }

    best = max(healthy, key=lambda c: (c["step"], c["attempt"]))
    # Re-verify right before selection (guards against corruption or mocked verify failure).
    if checkpoint_reader is None and not verify(best["path"]):
        reason = f"第 {best['step']} 步的 TrainingState 校验失败（状态损坏），放弃回滚"
        summary["corrupted_count"] += 1
        summary["corrupted_states"].append({
            "path": str(best["path"]), "step": best["step"], "attempt": best["attempt"],
            "error": "verify_training_state failed",
        })
        unknowns.append({"field": "training_state", "reason": reason, "value": None})
        return {
            "state": None, "reason": reason, "reason_code": "corrupted_checkpoint",
            "cutoff": cutoff, "fail_step": fail, "anomaly_start_step": since,
            "checkpoint_summary": summary, "unknowns": unknowns,
        }

    began = f"，异常始于第 {since} 步" if isinstance(since, int) else ""
    target = "初始权重（第 0 步）" if best["step"] == 0 else f"第 {best['step']} 步的健康状态"
    why = f"失败于第 {fail} 步{began}；回到{target}（attempt {best['attempt']}）"
    summary["selected"] = {
        "path": str(best["path"]),
        "step": best["step"],
        "attempt": best["attempt"],
        "verified": True,
        "manifest_digest": best.get("manifest_digest"),
        "loss": (best.get("state") or {}).get("loss"),
        "running_loss": (best.get("state") or {}).get("running_loss"),
        "evidence_ref": best.get("evidence_ref"),
    }
    summary["compatible_with_anomaly_start"] = cutoff is None or best["step"] <= cutoff
    if corrupted:
        unknowns.append({
            "field": "skipped_corrupted_states",
            "reason": f"跳过 {len(corrupted)} 个校验失败的 TrainingState，已改用第 {best['step']} 步健康快照",
            "value": None,
        })
    return {
        "state": best, "reason": why, "reason_code": "ok",
        "cutoff": cutoff, "fail_step": fail, "anomaly_start_step": since,
        "checkpoint_summary": summary, "unknowns": unknowns,
    }


def healthy_state(trial: dict, attempt: dict, spec: dict) -> tuple[dict | None, str]:
    """The newest healthy state of the trial (``{path, step, state, attempt}``) and why, or ``(None, reason)``."""
    found = find_healthy_state(trial, attempt, spec)
    return found["state"], found["reason"]


def _effective_params_local(trial: dict) -> dict:
    params = dict(trial.get("params") or {})
    for att in reversed(trial.get("attempts") or []):
        lr = (att.get("overrides") or {}).get("lr")
        if lr is not None:
            params["lr"] = float(lr)
            return params
    rollbacks = trial.get("rollbacks") or []
    if rollbacks and rollbacks[-1].get("lr") is not None:
        params["lr"] = float(rollbacks[-1]["lr"])
    return params


def _is_ranking_eligible(trial: dict) -> bool:
    verdict = trial.get("verdict") or {}
    if "ranking_eligible" in verdict:
        return bool(verdict["ranking_eligible"])
    return verdict.get("status") == "valid"


def _trial_split_signature(trial: dict) -> tuple[str | None, str | None]:
    data = (trial.get("result") or {}).get("data") or {}
    return data.get("val_hash"), data.get("split_file")


def verified_config_fallback(
    trial: dict,
    trials: list[dict],
    *,
    spec: dict,
    split: dict | None = None,
    code_hash: str | None = None,
    require_new_seed: bool = False,
    new_seed: int | None = None,
) -> dict | None:
    """Find an already-verified configuration with the same split and code version to fall back to.

    Returns a structured ``rollback_target`` dict referencing the original verified result (without re-running),
    and attaches ``new_seed_proposal`` when new-seed verification is explicitly requested (which spawns a fresh
    trial counted in budget).
    """
    if not trials:
        return None
    metric = (spec.get("objective") or {}).get("metric", "val_angle_mae")
    minimize = (spec.get("objective") or {}).get("direction", "minimize") == "minimize"
    target_val_hash = (split or {}).get("val_hash") or ((trial.get("result") or {}).get("data") or {}).get("val_hash")
    target_split_hash = (split or {}).get("split_hash")
    target_code = code_hash or trial.get("code_hash")
    failed_params = {k: v for k, v in _effective_params_local(trial).items() if k != "seed"}
    current_id = trial.get("trial_id")

    candidates = []
    for other in trials:
        if other.get("trial_id") == current_id:
            continue
        if not _is_ranking_eligible(other):
            continue
        val = ((other.get("result") or {}).get("metrics") or {}).get(metric)
        if not isinstance(val, (int, float)) or not math.isfinite(val):
            continue
        other_val_hash, _other_split_file = _trial_split_signature(other)
        if target_val_hash and other_val_hash and other_val_hash != target_val_hash:
            continue
        other_code = other.get("code_hash")
        if target_code and other_code and other_code != target_code:
            continue
        other_eff = _effective_params_local(other)
        other_cfg = {k: v for k, v in other_eff.items() if k != "seed"}
        if other_cfg == failed_params:
            continue
        candidates.append((val, other, other_eff, other_cfg))

    if not candidates:
        return None

    sign = 1.0 if minimize else -1.0
    best_val, best_trial, best_eff, best_cfg = min(candidates, key=lambda item: (sign * item[0], item[1]["trial_id"]))
    best_attempts = best_trial.get("attempts") or []
    best_attempt = best_attempts[-1] if best_attempts else {}
    best_attempt_no = best_attempt.get("attempt", 1)
    campaign_id = best_trial.get("campaign_id") or trial.get("campaign_id")
    run_id = f"autopilot/{campaign_id}/{best_trial['trial_id']}/attempt-{best_attempt_no}" if campaign_id else None
    result_path = str(Path(best_attempt["run_dir"]) / "result.json") if best_attempt.get("run_dir") else None

    param_changes = {}
    for k in sorted(set(failed_params) | set(best_cfg)):
        if failed_params.get(k) != best_cfg.get(k):
            param_changes[k] = {"before": failed_params.get(k), "after": best_cfg.get(k)}

    new_seed_proposal = None
    if require_new_seed:
        used_seeds = {
            int(t["params"]["seed"])
            for t in trials
            if isinstance((t.get("params") or {}).get("seed"), int)
        }
        chosen_seed = int(new_seed) if new_seed is not None else (max(used_seeds, default=0) + 1)
        new_seed_proposal = {
            "params": {**best_cfg, "seed": chosen_seed},
            "delta": {**{k: v["after"] for k, v in param_changes.items() if v["after"] is not None}, "seed": chosen_seed},
            "base_trial": best_trial["trial_id"],
            "source_failed_trial": current_id,
            "counts_in_budget": True,
            "rationale": f"退回已验证配置 {best_trial['trial_id']} 并以新 seed {chosen_seed} 从头验证",
        }

    return {
        "mode": "verified_config_fallback",
        "target_trial_id": best_trial["trial_id"],
        "target_attempt": best_attempt_no,
        "target_step": None,
        "resume_state": None,
        "params": best_eff,
        "verification_summary": {
            "verified": True,
            "status": (best_trial.get("verdict") or {}).get("status"),
            "ranking_eligible": True,
            "same_split": True,
            "same_code": True,
            "split_hash": target_split_hash,
            "val_hash": target_val_hash,
            "code_hash": target_code or best_trial.get("code_hash"),
        },
        "param_changes": param_changes,
        "verified_config_ref": {
            "trial_id": best_trial["trial_id"],
            "attempt": best_attempt_no,
            "run_id": run_id,
            "params": best_eff,
            "objective_metric": metric,
            "objective_value": float(best_val),
            "result_path": result_path,
            "split_hash": target_split_hash,
            "val_hash": target_val_hash,
            "code_hash": target_code or best_trial.get("code_hash"),
        },
        "require_new_seed": bool(require_new_seed),
        "new_seed_proposal": new_seed_proposal,
        "reason": f"退回同划分同代码的已验证配置 {best_trial['trial_id']}（{metric}={best_val:.5g}），引用原结果",
        "resulting_attempt": None,
    }


def plan_detailed(
    trial: dict,
    attempt: dict,
    spec: dict,
    *,
    checkpoint_reader: Callable | None = None,
    trials: list[dict] | None = None,
    split: dict | None = None,
    code_hash: str | None = None,
    require_new_seed_fallback: bool = False,
    new_seed: int | None = None,
) -> dict:
    """Compute rollback plan with exact failure/skip reason code, checkpoint verification, unknowns, and fallback."""
    cfg = settings(spec)
    guards = controlled_ablation_guards(spec)
    kind = (attempt.get("failure") or {}).get("kind")
    fail = failure_step(attempt)
    since = anomaly_start_step(attempt)

    def _no_rollback(reason: str, reason_code: str, *, checkpoint_summary: dict | None = None,
                     unknowns: list[dict] | None = None, allow_fallback: bool = True) -> dict:
        fb = None
        if allow_fallback and kind in ROLLBACK_KINDS and trials:
            fb = verified_config_fallback(
                trial, trials, spec=spec, split=split, code_hash=code_hash,
                require_new_seed=(require_new_seed_fallback and not guards["disable_param_rollback"]),
                new_seed=new_seed,
            )
        return {
            "can_rollback": False,
            "plan": None,
            "reason": reason,
            "reason_code": reason_code,
            "anomaly_start_step": since,
            "detection_step": fail,
            "checkpoint_summary": checkpoint_summary,
            "unknowns": list(unknowns or []),
            "fallback": fb,
        }

    if kind not in ROLLBACK_KINDS:
        return _no_rollback(f"{kind} 不回滚", "unsupported_kind", allow_fallback=False)
    if guards["disable_param_rollback"]:
        why = guards["reason"] or "对照消融模式关闭参数变更型回滚"
        return _no_rollback(why, "controlled_ablation_disabled")
    if not cfg["enabled"]:
        return _no_rollback("未开启回滚", "disabled")
    if (trial.get("params") or {}).get("distributed", "none") != "none":
        why = "数据并行训练没有 TrainingState，不能精确回滚"
        return _no_rollback(
            why, "distributed_no_training_state",
            unknowns=[{"field": "training_state", "reason": why, "value": None}],
        )
    used = len(trial.get("rollbacks") or [])
    if used >= int(cfg["max_rollbacks"]):
        return _no_rollback(f"已回滚 {used} 次，达到上限 {cfg['max_rollbacks']}", "max_rollbacks_reached")

    found = find_healthy_state(trial, attempt, spec, checkpoint_reader=checkpoint_reader)
    state = found["state"]
    if state is None:
        return _no_rollback(
            found["reason"], found["reason_code"],
            checkpoint_summary=found["checkpoint_summary"],
            unknowns=found["unknowns"],
        )

    lr_before = float((attempt.get("overrides") or {}).get("lr")
                      or (state.get("state") or {}).get("lr")
                      or (trial.get("resolved_args") or {}).get("lr")
                      or (trial.get("params") or {}).get("lr"))
    lr = lr_before * float(cfg["lr_factor"])
    why = found["reason"]
    plan_obj = {
        "resume_state": str(state["path"]),
        "lr": lr,
        "from_step": state["step"],
        "from_attempt": state["attempt"],
        "lr_before": lr_before,
        "kind": kind,
        "reason": why,
        "anomaly_start_step": since,
        "detection_step": fail,
        "checkpoint_verification": found["checkpoint_summary"]["selected"],
        "param_changes": {"lr": {"before": lr_before, "after": lr}},
    }
    return {
        "can_rollback": True,
        "plan": plan_obj,
        "reason": why,
        "reason_code": "ok",
        "anomaly_start_step": since,
        "detection_step": fail,
        "checkpoint_summary": found["checkpoint_summary"],
        "unknowns": found["unknowns"],
        "fallback": None,
    }


def plan(trial: dict, attempt: dict, spec: dict, *, checkpoint_reader: Callable | None = None) -> tuple[dict | None, str]:
    """Overrides for the rollback attempt (``resume_state`` and the reduced ``lr``), or ``(None, reason)``."""
    detail = plan_detailed(trial, attempt, spec, checkpoint_reader=checkpoint_reader)
    return detail["plan"], detail["reason"]


def oom_proposal(trial: dict, spec: dict) -> dict | None:
    """Delta of the trial derived after an OOM (half the batch), or None when disabled or unable to shrink."""
    guards = controlled_ablation_guards(spec)
    if guards["disable_oom_derive"]:
        return None
    cfg = settings(spec)
    if not cfg["enabled"] or not cfg["oom_half_batch"]:
        return None
    batch = int((trial.get("params") or {}).get("batch", 1))
    if batch < 2:
        return None
    return {"batch": batch // 2}
