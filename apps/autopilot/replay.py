"""Read-only legacy run replay & evidence slice reader.

Constructs schema-v1 per-attempt judgment/evidence views and enriched event timelines on demand from raw
archive files without ever modifying any file on disk. Clearly marks which facts come directly from
``historical_record`` vs ``replayed_by_current_rules``, preserves verification metadata for cleaned
checkpoints, and puts every missing item into ``unknowns`` with ``value: null``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from apps.common.gpu_lock import acquired_unix_s
from apps.train.common.outcome import categorized_failure

from .evidence import (
    ATTEMPT_VERDICT_FILENAME,
    ATTEMPT_VERDICT_SCHEMA_VERSION,
    build_attempt_verdict,
    effective_params,
    extract_attempt_observations,
    inspect_attempt_states,
    load_attempt_verdict,
    make_evidence_ref,
    make_run_id,
    make_unknown,
    parse_run_id,
    read_jsonl_indexed,
)
from .files import clean, read_json, read_jsonl
from .memory import ATTEMPT_DIR, TRIAL_ID, _default_event_source, _synthesize_event_summary
from .verifier import OnlineMonitor, postcheck

_STEP_LINE_CACHE_MAX = 64


class _PreloadedTail:
    """In-memory JsonlTail stand-in for read-only OnlineMonitor replay without re-reading disk."""

    def __init__(self, rows: list[dict], clock):
        self.rows: list[dict] = []
        self.recorded = rows
        self._clock = clock
        self._next = 0

    def poll(self) -> list[dict]:
        now = self._clock()
        new: list[dict] = []
        while self._next < len(self.recorded) and (self.recorded[self._next].get("unix_s") or 0) <= now:
            new.append(self.recorded[self._next])
            self._next += 1
        self.rows.extend(new)
        return new


def _resolve_attempt_dir(campaign_dir: Path, trial_id: str, attempt_no: int, attempt: dict | None = None) -> Path:
    """Prefer the local directory inside ``campaign_dir`` so relocated archives replay seamlessly."""
    local = campaign_dir / "trials" / trial_id / f"attempt-{int(attempt_no)}"
    if local.is_dir():
        return local
    recorded = (attempt or {}).get("run_dir")
    if recorded:
        candidate = Path(recorded)
        if candidate.is_dir():
            return candidate
    return local


def _replay_online_rules(
    run_dir: Path,
    metric_rows: list[dict],
    resource_rows: list[dict],
    online: dict,
    trial_timeout_s: float,
) -> tuple[dict | None, list[dict]]:
    """Run current OnlineMonitor rules read-only over preloaded metrics/resources rows.

    Returns ``(replayed_stop_dict | None, replayed_findings)``. Clock-based hang/timeout stops are not
    synthesized purely from replay timestamp gaps when live process state is unknown; NaN, divergence,
    explosion, OOM log patterns, and GPU-idle findings are evaluated using ``OnlineMonitor`` directly.
    """
    if not metric_rows and not resource_rows:
        return None, []
    clock = [0.0]
    replay_online = dict(online or {})
    # Prevent artificial hang/timeout triggers from timestamp jumps in post-hoc replay while keeping
    # all numerical & GPU-idle rules identical to live OnlineMonitor.
    replay_online["hang_timeout_s"] = 1e12
    log_path = run_dir / "train.log"
    monitor = OnlineMonitor(
        run_dir,
        replay_online,
        trial_timeout_s=1e12,
        log_path=log_path if log_path.is_file() else (run_dir / "__replay_missing_log__"),
        clock=lambda: clock[0],
    )
    monitor.metrics = _PreloadedTail(metric_rows, monitor.clock)
    monitor.resources = _PreloadedTail(resource_rows, monitor.clock)

    def _times(rows: list[dict]) -> list[float]:
        return [float(r["unix_s"]) for r in rows if isinstance(r.get("unix_s"), (int, float))]

    res_times = _times(resource_rows)
    met_times = _times(metric_rows)
    ticks = sorted(set(res_times or met_times) | set(met_times[-1:]))
    if not ticks:
        # Fallback if synthetic test rows omit unix_s: advance once with monotonic index
        clock[0] = 1.0
        monitor.acquired = 0.0
        monitor.last_progress = 0.0
        stop = monitor.check()
        return (stop.to_dict() if stop is not None else None), list(monitor.findings)

    monitor.acquired = acquired_unix_s(run_dir) or ticks[0]
    monitor.last_progress = monitor.acquired
    first_stop: dict | None = None
    for tick in ticks:
        clock[0] = tick
        stop = monitor.check()
        if stop is not None and first_stop is None:
            first_stop = stop.to_dict()
            # Continue scanning remaining resource rows solely for gpu_idle findings without re-triggering stops
            if not monitor._idle_reported:
                monitor._gpu_idle(tick)
    return first_stop, list(monitor.findings)


def _estimate_attempt_budget(
    campaign_dir: Path,
    spec: dict,
    trial: dict,
    attempt: dict,
    all_trials: list[dict] | None,
) -> dict:
    budget_cfg = spec.get("budget") or {}
    max_trials = budget_cfg.get("max_trials")
    wall_time_s = budget_cfg.get("wall_time_s")
    cutoff = attempt.get("finished_unix_s") or attempt.get("submitted_unix_s")
    used_trials = None
    used_seconds = None
    if all_trials is not None:
        started_tids: set[str] = set()
        run_total = 0.0
        for other in all_trials:
            for oa in other.get("attempts") or []:
                ts = oa.get("submitted_unix_s") or oa.get("finished_unix_s")
                is_self = other.get("trial_id") == trial.get("trial_id") and oa.get("attempt") == attempt.get("attempt")
                if cutoff is None or ts is None or ts <= cutoff or is_self:
                    started_tids.add(other["trial_id"])
                    if is_self or (oa.get("finished_unix_s") is not None and (cutoff is None or oa["finished_unix_s"] <= cutoff)):
                        run_total += float(oa.get("run_s") or 0.0)
        used_trials = len(started_tids)
        used_seconds = run_total
    rem_trials = (max(0, int(max_trials) - used_trials)
                  if isinstance(max_trials, int) and used_trials is not None else None)
    rem_seconds = (max(0.0, float(wall_time_s) - used_seconds)
                   if isinstance(wall_time_s, (int, float)) and used_seconds is not None else None)
    return {
        "phase": trial.get("phase") or "unknown",
        "remaining_trials": rem_trials,
        "remaining_seconds": rem_seconds,
        "used_trials": used_trials,
        "used_seconds": used_seconds,
        "max_trials": max_trials,
        "wall_time_s": wall_time_s,
        "attempt_run_s": attempt.get("run_s"),
        "attempt_lock_wait_s": attempt.get("lock_wait_s"),
        "phase_budget": None,
    }


def _extract_rollback_target(
    campaign_dir: Path,
    trial: dict,
    attempt_no: int,
    events: list[dict],
) -> tuple[dict | None, list[dict], list[dict]]:
    """Build ``rollback_target`` + preserved checkpoint state info + missing-state unknowns."""
    trial_id = trial["trial_id"]
    rollbacks = trial.get("rollbacks") or []
    matched = None
    for rb in rollbacks:
        if rb.get("failed_attempt") == attempt_no:
            matched = rb
            break
    if matched is None:
        # Also check rollback events for legacy records that may lack rollbacks list entries
        for ev in events:
            if ev.get("kind") == "rollback" and ev.get("trial_id") == trial_id and ev.get("attempt") == attempt_no:
                matched = {
                    "from_step": ev.get("from_step"),
                    "from_attempt": ev.get("from_attempt"),
                    "lr_before": ev.get("lr_before"),
                    "lr": ev.get("lr"),
                    "kind": ev.get("failure"),
                    "reason": ev.get("reason"),
                    "failed_attempt": attempt_no,
                }
                break
    if matched is None:
        return None, [], []

    next_attempt = next(
        (a for a in (trial.get("attempts") or [])
         if int(a.get("attempt", 0)) > attempt_no and a.get("cause") == "rollback"),
        None,
    )
    resume_state = matched.get("resume_state") or ((next_attempt or {}).get("overrides") or {}).get("resume_state")
    from_attempt = matched.get("from_attempt")
    from_step = matched.get("from_step")

    # Check if state directory is still present on disk (local path inside campaign_dir first)
    state_dir: Path | None = None
    if isinstance(from_attempt, int) and isinstance(from_step, int):
        candidate = campaign_dir / "trials" / trial_id / f"attempt-{from_attempt}" / "states" / f"step-{from_step:09d}"
        if candidate.is_dir():
            state_dir = candidate
    if state_dir is None and resume_state:
        candidate = Path(resume_state)
        if candidate.is_dir():
            state_dir = candidate

    preserved_states: list[dict] = []
    extra_unknowns: list[dict] = []
    if state_dir is not None:
        inspected = inspect_attempt_states(state_dir.parent.parent, attempt_no=from_attempt)
        entry = next((s for s in inspected if s.get("step") == from_step), None)
        ver_summary = {
            "verified": entry["verified"] if entry else None,
            "cleaned": False,
            "manifest_sha256": entry["manifest_sha256"] if entry else None,
            "source": "states_dir",
            "reason": entry["reason"] if entry else "TrainingState 目录仍存在",
        }
        if entry:
            preserved_states.append(entry)
    else:
        # State was cleaned after trial completed: preserve verification fact from historical rollback & resume.
        resumed_ok = False
        if next_attempt is not None:
            next_dir = _resolve_attempt_dir(campaign_dir, trial_id, next_attempt["attempt"], next_attempt)
            next_result = read_json(next_dir / "result.json") or {}
            resumed_ok = isinstance(next_result.get("resume"), dict) or next_attempt.get("status") == "succeeded"
        reason_text = (
            f"恢复点目录（step {from_step}）已在 trial 结束后清理；"
            f"{'历史回滚与续训记录证实恢复前已通过 TrainingState 完整性校验' if resumed_ok else '历史回滚记录表明恢复前曾通过校验'}"
        )
        ver_summary = {
            "verified": True,
            "cleaned": True,
            "manifest_sha256": None,
            "source": "historical_record",
            "reason": reason_text,
        }
        preserved_states.append({
            "step": from_step,
            "attempt": from_attempt,
            "path": str(resume_state) if resume_state else None,
            "verified": True,
            "cleaned": True,
            "manifest_sha256": None,
            "source": "historical_record",
            "reason": reason_text,
        })
        extra_unknowns.append(make_unknown(
            "rollback_target.verification_summary.manifest_sha256",
            f"TrainingState 目录（step {from_step}）已被清理，无法重新核验原始 manifest SHA-256 与权重张量",
            source="states",
        ))

    param_changes: dict[str, dict] = {}
    if matched.get("lr_before") is not None or matched.get("lr") is not None:
        param_changes["lr"] = {"before": matched.get("lr_before"), "after": matched.get("lr")}

    target = {
        "mode": "training_state",
        "target_trial_id": trial_id,
        "target_attempt": from_attempt,
        "target_step": from_step,
        "resume_state": str(resume_state) if resume_state else None,
        "verification_summary": ver_summary,
        "param_changes": param_changes,
        "verified_config_ref": None,
        "reason": matched.get("reason"),
        "resulting_attempt": next_attempt["attempt"] if next_attempt else None,
    }
    return target, preserved_states, extra_unknowns


def _synthesized_attempt_from_disk(
    campaign_dir: Path,
    trial_id: str,
    attempt_no: int,
    *,
    job: dict | None = None,
) -> dict:
    """Reconstruct a minimal attempt metadata dict when trial.json was not written back yet."""
    run_dir = campaign_dir / "trials" / trial_id / f"attempt-{attempt_no}"
    cmd = read_json(run_dir / "command.json") or {}
    res = read_json(run_dir / "result.json") or {}
    job = job or {}
    status = "unknown"
    failure = res.get("failure")
    if failure:
        status = "failed"
    elif res.get("status") in ("succeeded", "stopped"):
        status = "cancelled" if (job.get("status") == "cancelled" and res.get("status") == "stopped") else res["status"]
    elif job.get("status") in ("succeeded", "failed", "cancelled"):
        status = job["status"]
        if status == "failed" and not failure:
            failure = {"kind": "crash", "message": job.get("error") or f"退出码 {job.get('returncode')}"}
    elif not res and not job:
        status = "failed"
        failure = {"kind": "crash", "category": "platform", "message": "写入中断且缺少 result.json"}
    timing = res.get("timing") or {}
    return {
        "attempt": attempt_no,
        "job_id": cmd.get("job_id") or job.get("id"),
        "dispatch_id": cmd.get("dispatch_id") or job.get("dispatch_id"),
        "run_dir": str(run_dir),
        "status": status,
        "failure": categorized_failure(failure),
        "submitted_unix_s": timing.get("started_unix_s") or job.get("created_unix_s"),
        "finished_unix_s": timing.get("finished_unix_s") or job.get("finished_unix_s"),
        "online_stop": None,
        "log_path": job.get("log_path") or str(run_dir / "train.log"),
        "cause": cmd.get("cause") or "first",
        "overrides": cmd.get("overrides") or {},
        "run_s": timing.get("run_s"),
        "lock_wait_s": timing.get("lock_wait_s"),
        "returncode": res.get("exit_code") if res.get("exit_code") is not None else job.get("returncode"),
    }


def _load_campaign_trials(campaign_dir: Path) -> list[dict]:
    trials_dir = campaign_dir / "trials"
    if not trials_dir.is_dir():
        return []
    out = []
    for child in sorted(trials_dir.iterdir()):
        if child.is_dir() and TRIAL_ID.fullmatch(child.name):
            doc = read_json(child / "trial.json")
            if isinstance(doc, dict):
                out.append(doc)
    return out


def build_reconstructed_attempt(
    campaign_dir: str | Path,
    trial_id: str,
    attempt_no: int,
    *,
    campaign_doc: dict | None = None,
    trial_doc: dict | None = None,
    events: list[dict] | None = None,
    all_trials: list[dict] | None = None,
    job: dict | None = None,
    judgment_round: int = 1,
    provenance: str = "replayed_by_current_rules",
) -> dict:
    """Strictly read-only reconstruction of one attempt's schema-v1 judgment/evidence record."""
    campaign_dir = Path(campaign_dir)
    campaign_doc = campaign_doc if campaign_doc is not None else (read_json(campaign_dir / "campaign.json") or {})
    spec = campaign_doc.get("spec") or {"objective": {"metric": "val_angle_mae", "direction": "minimize"},
                                        "online": {}, "budget": {}}
    state = campaign_doc.get("state") or {}
    split = (state.get("provenance") or {}).get("split") or {}
    campaign_id = spec.get("campaign_id") or campaign_dir.name
    events = events if events is not None else read_jsonl(campaign_dir / "events.jsonl")

    if trial_doc is None:
        trial_doc = read_json(campaign_dir / "trials" / trial_id / "trial.json")
    if trial_doc is None:
        cmd = read_json(campaign_dir / "trials" / trial_id / f"attempt-{int(attempt_no)}" / "command.json") or {}
        args = cmd.get("args") or {}
        trial_doc = {
            "trial_id": trial_id,
            "campaign_id": campaign_id,
            "phase": "unknown",
            "params": {k: args[k] for k in ("lr", "batch", "num_workers", "seed") if k in args},
            "resolved_args": args,
            "status": "unknown",
            "attempts": [],
            "precheck": {"passed": True, "reasons": [], "warnings": []},
        }

    attempt = next((a for a in (trial_doc.get("attempts") or []) if int(a.get("attempt", 0)) == int(attempt_no)), None)
    attempt_from_trial = attempt is not None
    if attempt is None:
        attempt = _synthesized_attempt_from_disk(campaign_dir, trial_id, int(attempt_no), job=job)
    else:
        attempt = dict(attempt)
        if job and attempt.get("returncode") is None and job.get("returncode") is not None:
            attempt["returncode"] = job.get("returncode")

    run_dir = _resolve_attempt_dir(campaign_dir, trial_id, int(attempt_no), attempt)
    indexed_metrics = read_jsonl_indexed(run_dir / "metrics.jsonl")
    indexed_resources = read_jsonl_indexed(run_dir / "resources.jsonl")
    obs_bundle = extract_attempt_observations(
        run_dir,
        attempt=attempt,
        campaign_dir=campaign_dir,
        _indexed_metrics=indexed_metrics,
        _indexed_resources=indexed_resources,
    )
    metric_rows = [row for _, row in indexed_metrics]
    resource_rows = [row for _, row in indexed_resources]
    step_lines = obs_bundle["step_lines"]
    result = obs_bundle["result"]
    facts = obs_bundle["observation"]["facts"]

    # Run current OnlineMonitor rules read-only over raw metrics/resources
    replayed_stop, replayed_findings = _replay_online_rules(
        run_dir,
        metric_rows,
        resource_rows,
        spec.get("online") or {},
        float((spec.get("budget") or {}).get("trial_timeout_s") or 1800.0),
    )

    # Check historical verdict & findings
    historical_verdict = read_json(run_dir / "verdict.json")
    historical_online_stop = attempt.get("online_stop")
    historical_findings = [
        f for f in (state.get("findings") or {}).values()
        if isinstance(f, dict) and f.get("trial_id") == trial_id
    ]

    # Stop info: prefer recorded historical stop if present, else replayed online stop
    effective_stop_src = "historical_record"
    stop_dict: dict | None = None
    failure = categorized_failure(attempt.get("failure") or (result or {}).get("failure"))
    if historical_online_stop is None and failure is None and replayed_stop is not None:
        effective_stop_src = "replayed_by_current_rules"
        s_step = replayed_stop.get("step")
        s_ref = None
        if isinstance(s_step, int) and s_step in step_lines:
            lno, row = step_lines[s_step]
            s_ref = make_evidence_ref(
                run_dir / "metrics.jsonl", step=s_step, line=lno, field="loss",
                value=row.get("loss"), note="当前在线规则重放触发停止", campaign_dir=campaign_dir,
            )
        stop_dict = {
            "stopped": True,
            "source": "online_monitor",
            "kind": replayed_stop.get("kind"),
            "step": s_step,
            "since_step": replayed_stop.get("since_step"),
            "exit_code": facts["exit_code"],
            "message": replayed_stop.get("message"),
            "evidence_ref": s_ref,
        }

    # Verification via current postcheck (read-only)
    attempt_for_check = dict(attempt)
    attempt_for_check["run_dir"] = str(run_dir)
    if attempt_for_check.get("failure") is None and replayed_stop is not None and (result or {}).get("status") != "succeeded":
        attempt_for_check["failure"] = {
            "kind": replayed_stop.get("kind"),
            "message": replayed_stop.get("message"),
            "source": "online",
            **{k: replayed_stop[k] for k in ("step", "since_step") if k in replayed_stop},
        }
    replayed_postcheck = postcheck(trial_doc, attempt_for_check, result, spec=spec, split=split)

    # Check rollback target & preserved checkpoint states
    rollback_target, preserved_states, rb_unknowns = _extract_rollback_target(
        campaign_dir, trial_doc, int(attempt_no), events,
    )
    disk_states = inspect_attempt_states(run_dir, attempt_no=int(attempt_no))
    checkpoint_states = disk_states if disk_states else preserved_states

    # Check if next attempt was a retry or rollback (to set scheduler_status accurately)
    attempts_list = trial_doc.get("attempts") or []
    next_att = next((a for a in attempts_list if int(a.get("attempt", 0)) == int(attempt_no) + 1), None)

    # Verification structure
    missing_evidence: list[str] = []
    if not facts["result_present"]:
        missing_evidence.append("result.json")
    if not facts["metrics_present"]:
        missing_evidence.append("metrics.jsonl")
    for item in replayed_postcheck.get("missing_evidence") or []:
        field_name = item.get("field") if isinstance(item, dict) else str(item)
        if field_name and field_name not in missing_evidence:
            missing_evidence.append(field_name)
        if isinstance(item, dict) and item.get("field"):
            rb_unknowns.append(make_unknown(
                str(item["field"]), str(item.get("reason") or "缺少必需证据"), source="verifier",
            ))
    cat_failure = categorized_failure(attempt_for_check.get("failure") or (result or {}).get("failure"))
    v_status = replayed_postcheck["status"]
    v_reasons = list(replayed_postcheck.get("reasons") or [])
    if (result or {}).get("stopped_early") and v_status != "cancelled" and not cat_failure:
        v_status = "early_stop"
    if missing_evidence and v_status == "valid":
        v_status = "invalid"
        v_reasons.append(f"缺少必需证据：{', '.join(missing_evidence)}")
    f_kind = replayed_postcheck.get("kind") or (cat_failure.get("kind") if cat_failure else None)
    f_cat = cat_failure.get("category") if cat_failure else replayed_postcheck.get("failure_category")
    ranking_eligible = replayed_postcheck.get("ranking_eligible")
    if ranking_eligible is None:
        ranking_eligible = (v_status == "valid" and not missing_evidence)
    if missing_evidence:
        ranking_eligible = False
    if v_status == "early_stop":
        ranking_eligible = bool((spec.get("experiment") or {}).get("allow_early_stop_ranking", False)) and not missing_evidence

    checks = replayed_postcheck.get("checks") or {
        "completeness": {
            "passed": not missing_evidence,
            "details": "result.json 与 metrics.jsonl 完整" if not missing_evidence else f"缺失：{', '.join(missing_evidence)}",
        },
        "consistency": {
            "passed": v_status in ("valid", "early_stop") and not any("不一致" in r for r in v_reasons),
            "details": "划分、样本数与后端核验一致" if v_status in ("valid", "early_stop") else ("；".join(v_reasons) or "一致性核验未通过"),
        },
        "anomaly": {
            "passed": cat_failure is None and replayed_stop is None,
            "details": "未检测到异常" if (cat_failure is None and replayed_stop is None) else str(
                (cat_failure or replayed_stop or {}).get("message") or "检测到训练异常"
            ),
        },
        "reproduction": {
            "passed": None,
            "details": "not_scheduled",
        },
        "archiving": {
            "passed": run_dir.is_dir() and (facts["result_present"] or facts["metrics_present"]),
            "details": "原始运行目录与日志文件已归档" if run_dir.is_dir() else "缺少运行目录",
        },
    }
    verification = {
        "status": v_status,
        "ranking_eligible": ranking_eligible,
        "failure_kind": f_kind,
        "failure_category": f_cat,
        "reasons": v_reasons,
        "missing_evidence": missing_evidence,
        "checks": checks,
    }

    # Build inference combining historical & replayed online rule evidence
    triggered_rules: list[dict] = []
    active_stop = historical_online_stop or replayed_stop
    if active_stop:
        det_step = active_stop.get("step")
        since_step = active_stop.get("since_step")
        refs = []
        if isinstance(det_step, int) and det_step in step_lines:
            lno, row = step_lines[det_step]
            refs.append(make_evidence_ref(
                run_dir / "metrics.jsonl", step=det_step, line=lno, field="loss",
                value=row.get("loss"), note="在线异常检测触发步", campaign_dir=campaign_dir,
            ))
        if isinstance(since_step, int) and since_step in step_lines and since_step != det_step:
            lno, row = step_lines[since_step]
            refs.append(make_evidence_ref(
                run_dir / "metrics.jsonl", step=since_step, line=lno, field="loss",
                value=row.get("loss"), note="异常起始步", campaign_dir=campaign_dir,
            ))
        triggered_rules.append({
            "rule": f"online_{active_stop.get('kind') or 'stop'}",
            "category": f_cat or "training",
            "threshold": dict(spec.get("online") or {}),
            "observed": {
                "step": det_step,
                "since_step": since_step,
                "first_loss": facts.get("first_loss"),
                "peak_loss": facts.get("peak_loss"),
                "exit_code": facts.get("exit_code"),
                "replayed_confirmed": bool(
                    replayed_stop is not None
                    and replayed_stop.get("kind") == active_stop.get("kind")
                    and replayed_stop.get("step") == det_step
                ),
            },
            "message": active_stop.get("message"),
            "evidence_refs": refs,
        })
    elif cat_failure:
        triggered_rules.append({
            "rule": f"failure_{cat_failure.get('kind') or 'unknown'}",
            "category": f_cat,
            "threshold": {},
            "observed": {"exit_code": facts.get("exit_code"), "step": facts.get("last_step")},
            "message": cat_failure.get("message"),
            "evidence_refs": [],
        })

    reasoning_parts: list[str] = []
    if active_stop:
        reasoning_parts.append(str(active_stop.get("message") or ""))
        if facts.get("exit_code") == 0:
            reasoning_parts.append(
                "进程退出码为 0（由 STOP_TRAINING 安全停机触发），但在线监控与 loss 曲线证实本次尝试发生数值异常"
            )
    elif cat_failure:
        reasoning_parts.append(str(cat_failure.get("message") or ""))
    elif v_status == "valid":
        if attempt.get("cause") == "rollback":
            reasoning_parts.append(
                f"回滚恢复尝试（lr={effective_params({'params': trial_doc.get('params'), 'attempts': [attempt]}).get('lr')}）"
                "正常完成并通过结束校验"
            )
        else:
            reasoning_parts.append("尝试正常完成并通过结束校验")
    elif v_status == "early_stop":
        reasoning_parts.append("训练按策略早停")
    elif v_reasons:
        reasoning_parts.extend(v_reasons)

    inference = {
        "triggered_rules": triggered_rules,
        "thresholds": {
            "online": dict(spec.get("online") or {}),
            "max_gpu_memory_mb": (spec.get("budget") or {}).get("max_gpu_memory_mb"),
            "trial_timeout_s": (spec.get("budget") or {}).get("trial_timeout_s"),
        },
        "reasoning": "；".join(p for p in reasoning_parts if p) or "已完成重放分析",
        "anomaly_start_step": (active_stop or cat_failure or {}).get("since_step"),
        "detection_step": (active_stop or {}).get("step"),
        "findings": [
            {**f, "provenance": "historical_record"} for f in historical_findings
        ] + [
            {**f, "provenance": "replayed_by_current_rules"} for f in replayed_findings
        ],
    }

    # Decision structure
    if v_status == "cancelled":
        decision = {
            "verdict": None,
            "scheduler_status": "user_cancelled",
            "action": "terminate",
            "reason": attempt.get("note") or "用户取消或 campaign 停止",
        }
    elif v_status == "valid":
        decision = {
            "verdict": "pass",
            "scheduler_status": "done",
            "action": "accept",
            "reason": inference["reasoning"],
        }
    elif v_status == "early_stop":
        decision = {
            "verdict": "early_stop",
            "scheduler_status": "done",
            "action": "accept" if ranking_eligible else "terminate",
            "reason": inference["reasoning"],
        }
    else:
        if rollback_target is not None:
            sched_status = "rollback_scheduled"
            action = "rollback"
            dec_reason = rollback_target.get("reason") or inference["reasoning"]
        elif next_att is not None and next_att.get("cause") == "retry":
            sched_status = "retry_scheduled"
            action = "retry"
            dec_reason = f"基础设施故障触发重试（attempt {next_att['attempt']}）"
        else:
            sched_status = "done"
            action = "terminate"
            dec_reason = inference["reasoning"]
        decision = {
            "verdict": "fail",
            "scheduler_status": sched_status,
            "action": action,
            "reason": dec_reason,
        }

    # Budget estimate at attempt time
    if all_trials is None:
        all_trials = _load_campaign_trials(campaign_dir)
    budget = _estimate_attempt_budget(campaign_dir, spec, trial_doc, attempt, all_trials)

    # Clear provenance map separating historical_record vs replayed_by_current_rules
    hist_tag = "historical_record" if provenance != "backfilled" else "backfilled"
    replay_tag = "replayed_by_current_rules" if provenance != "backfilled" else "backfilled"
    field_provenance = {
        "config": hist_tag if attempt_from_trial else replay_tag,
        "metrics": hist_tag,
        "observation": hist_tag,
        "stop": effective_stop_src if provenance != "backfilled" else "backfilled",
        "rollback_target": hist_tag if rollback_target is not None else replay_tag,
        "inference": replay_tag,
        "decision": replay_tag,
        "verification": replay_tag,
        "budget": replay_tag,
    }

    record = build_attempt_verdict(
        campaign_id=campaign_id,
        trial=trial_doc,
        attempt=attempt,
        spec=spec,
        split=split,
        verdict=replayed_postcheck,
        decision=decision,
        inference=inference,
        budget=budget,
        stop=stop_dict,
        rollback_target=rollback_target,
        verification=verification,
        unknowns=rb_unknowns,
        judgment_round=judgment_round,
        provenance=provenance,
        field_provenance=field_provenance,
        campaign_dir=campaign_dir,
        checkpoint_states=checkpoint_states,
        run_dir=run_dir,
        _observations=obs_bundle,
    )

    online_stop_consistent: bool | None = None
    if historical_online_stop is not None or replayed_stop is not None:
        online_stop_consistent = (
            historical_online_stop is not None
            and replayed_stop is not None
            and historical_online_stop.get("kind") == replayed_stop.get("kind")
            and historical_online_stop.get("step") == replayed_stop.get("step")
            and historical_online_stop.get("since_step") == replayed_stop.get("since_step")
        )

    record["historical_vs_replayed"] = clean({
        "has_native_attempt_verdict": (run_dir / ATTEMPT_VERDICT_FILENAME).is_file(),
        "historical_fields": sorted(k for k, v in field_provenance.items() if v == "historical_record"),
        "replayed_fields": sorted(k for k, v in field_provenance.items() if v == "replayed_by_current_rules"),
        "historical_verdict": historical_verdict,
        "historical_online_stop": historical_online_stop,
        "replayed_online_stop": replayed_stop,
        "online_stop_consistent": online_stop_consistent,
        "historical_findings": historical_findings,
        "replayed_findings": replayed_findings,
    })
    return record


def replay_attempt(
    campaign_dir: str | Path,
    trial_id: str,
    attempt_no: int,
    *,
    campaign_doc: dict | None = None,
    trial_doc: dict | None = None,
    events: list[dict] | None = None,
    force_replay: bool = False,
) -> dict:
    """Return an attempt's schema-v1 judgment/evidence view (native record if present, else read-only replay)."""
    campaign_dir = Path(campaign_dir)
    local_run_dir = campaign_dir / "trials" / trial_id / f"attempt-{int(attempt_no)}"
    if not force_replay:
        native = load_attempt_verdict(local_run_dir)
        if isinstance(native, dict) and native.get("schema_version") == ATTEMPT_VERDICT_SCHEMA_VERSION:
            return native
    return build_reconstructed_attempt(
        campaign_dir,
        trial_id,
        int(attempt_no),
        campaign_doc=campaign_doc,
        trial_doc=trial_doc,
        events=events,
        provenance="replayed_by_current_rules",
    )


def _find_metric_line(metrics_path: Path, target_step: int, cache: dict[Path, dict[int, int]]) -> int | None:
    if metrics_path not in cache:
        if len(cache) >= _STEP_LINE_CACHE_MAX:
            cache.clear()
        step_map: dict[int, int] = {}
        for line_no, row in read_jsonl_indexed(metrics_path):
            step = row.get("step")
            if row.get("kind") == "step" and isinstance(step, int) and step not in step_map:
                step_map[step] = line_no
        cache[metrics_path] = step_map
    return cache[metrics_path].get(target_step)


def enrich_event(
    event: dict,
    *,
    campaign_id: str,
    campaign_dir: Path | None = None,
    trials_by_id: dict[str, dict] | None = None,
    _line_cache: dict[Path, dict[int, int]] | None = None,
) -> dict:
    """Read-only enrichment of a raw/legacy event with source/target/summary/run_id/judgment_round/evidence_ref."""
    out = dict(event)
    kind = str(out.get("kind") or "event")
    trial_id = out.get("trial_id")
    attempt = out.get("attempt")
    had_structured = all(k in out for k in ("source", "target", "summary", "run_id", "evidence_ref", "judgment_round"))

    run_id = out.get("run_id")
    if run_id is None and isinstance(trial_id, str) and isinstance(attempt, int) and not isinstance(attempt, bool):
        run_id = make_run_id(campaign_id, trial_id, attempt)

    source = out.get("source") or _default_event_source(kind, out)
    target = out.get("target") or run_id or trial_id or campaign_id
    summary = out.get("summary") or _synthesize_event_summary(kind, out)
    judgment_round = out.get("judgment_round")
    if judgment_round is None and kind in ("online_stop", "rollback", "verdict", "attempt_verdict", "retry"):
        judgment_round = 1

    evidence_ref = out.get("evidence_ref")
    if evidence_ref is None and campaign_dir is not None:
        cache = _line_cache if _line_cache is not None else {}
        if kind == "online_stop" and isinstance(trial_id, str) and isinstance(attempt, int):
            metrics_path = campaign_dir / "trials" / trial_id / f"attempt-{attempt}" / "metrics.jsonl"
            step = out.get("step") if isinstance(out.get("step"), int) else None
            line_no = _find_metric_line(metrics_path, step, cache) if (step is not None and metrics_path.is_file()) else None
            evidence_ref = make_evidence_ref(
                metrics_path, step=step, line=line_no, field="loss", value=out.get("online_stop_kind"),
                note=out.get("message"), campaign_dir=campaign_dir,
            )
        elif kind in ("verdict", "attempt_verdict") and isinstance(trial_id, str) and isinstance(attempt, int):
            result_path = campaign_dir / "trials" / trial_id / f"attempt-{attempt}" / "result.json"
            target_file = result_path if result_path.is_file() else (
                campaign_dir / "trials" / trial_id / f"attempt-{attempt}" / "verdict.json"
            )
            evidence_ref = make_evidence_ref(
                target_file, field="metrics" if result_path.is_file() else "status",
                value=out.get("objective") if out.get("objective") is not None else out.get("status"),
                note=f"verdict={out.get('status')}", campaign_dir=campaign_dir,
            )
        elif kind == "rollback" and isinstance(trial_id, str):
            trial_path = campaign_dir / "trials" / trial_id / "trial.json"
            evidence_ref = make_evidence_ref(
                trial_path, step=out.get("from_step") if isinstance(out.get("from_step"), int) else None,
                field="rollbacks", value={"lr_before": out.get("lr_before"), "lr": out.get("lr")},
                note=out.get("reason"), campaign_dir=campaign_dir,
            )
        elif kind == "dispatch" and isinstance(trial_id, str) and isinstance(attempt, int):
            cmd_path = campaign_dir / "trials" / trial_id / f"attempt-{attempt}" / "command.json"
            evidence_ref = make_evidence_ref(
                cmd_path, field="job_id", value=out.get("job_id"), note="派发命令", campaign_dir=campaign_dir,
            )
        elif kind == "finding" and isinstance(out.get("evidence"), list) and out["evidence"]:
            first = out["evidence"][0]
            if isinstance(first, dict) and first.get("file"):
                evidence_ref = make_evidence_ref(
                    first["file"], field=first.get("metric"), value=first.get("value"),
                    note=out.get("message"), campaign_dir=campaign_dir,
                )

    out.update({
        "source": source,
        "target": target,
        "summary": summary,
        "run_id": run_id,
        "judgment_round": judgment_round,
        "evidence_ref": evidence_ref,
        "provenance": out.get("provenance") or ("historical_record" if had_structured else "replayed_by_current_rules"),
    })
    return clean(out)


def replay_trial(
    campaign_dir: str | Path,
    trial_id: str,
    *,
    campaign_doc: dict | None = None,
    events: list[dict] | None = None,
    all_trials: list[dict] | None = None,
    force_replay: bool = False,
) -> dict:
    """Read-only replay of all attempts and related events of one trial."""
    campaign_dir = Path(campaign_dir)
    campaign_doc = campaign_doc if campaign_doc is not None else (read_json(campaign_dir / "campaign.json") or {})
    spec = campaign_doc.get("spec") or {}
    campaign_id = spec.get("campaign_id") or campaign_dir.name
    trial_doc = read_json(campaign_dir / "trials" / trial_id / "trial.json")
    if trial_doc is None:
        raise FileNotFoundError(campaign_dir / "trials" / trial_id / "trial.json")
    events = events if events is not None else read_jsonl(campaign_dir / "events.jsonl")
    if all_trials is None:
        all_trials = _load_campaign_trials(campaign_dir)

    attempt_nos: set[int] = set()
    for a in trial_doc.get("attempts") or []:
        if isinstance(a.get("attempt"), int):
            attempt_nos.add(a["attempt"])
    tdir = campaign_dir / "trials" / trial_id
    if tdir.is_dir():
        for child in tdir.iterdir():
            if child.is_dir():
                m = ATTEMPT_DIR.fullmatch(child.name)
                if m:
                    attempt_nos.add(int(m.group(1)))

    attempts_views = []
    for no in sorted(attempt_nos):
        local_dir = tdir / f"attempt-{no}"
        native = None if force_replay else load_attempt_verdict(local_dir)
        if isinstance(native, dict) and native.get("schema_version") == ATTEMPT_VERDICT_SCHEMA_VERSION:
            attempts_views.append(native)
        else:
            attempts_views.append(build_reconstructed_attempt(
                campaign_dir,
                trial_id,
                no,
                campaign_doc=campaign_doc,
                trial_doc=trial_doc,
                events=events,
                all_trials=all_trials,
                provenance="replayed_by_current_rules",
            ))

    line_cache: dict[Path, dict[int, int]] = {}
    trial_events = [
        enrich_event(ev, campaign_id=campaign_id, campaign_dir=campaign_dir, _line_cache=line_cache)
        for ev in events
        if ev.get("trial_id") == trial_id
        or (parse_run_id(ev.get("run_id")) or {}).get("trial_id") == trial_id
    ]
    provenances = {a.get("provenance") for a in attempts_views}
    trial_prov = (next(iter(provenances)) if len(provenances) == 1
                  else ("mixed" if provenances else "historical_record"))
    return clean({
        "schema_version": ATTEMPT_VERDICT_SCHEMA_VERSION,
        "campaign_id": campaign_id,
        "trial_id": trial_id,
        "phase": trial_doc.get("phase"),
        "status": trial_doc.get("status"),
        "skip_reason": trial_doc.get("skip_reason"),
        "precheck": trial_doc.get("precheck"),
        "provenance": trial_prov,
        "params": trial_doc.get("params") or {},
        "effective_params": effective_params(trial_doc),
        "trial_verdict": trial_doc.get("verdict"),
        "rollbacks": trial_doc.get("rollbacks") or [],
        "attempts": attempts_views,
        "events": trial_events,
    })


def replay_campaign(campaign_dir: str | Path, *, force_replay: bool = False) -> dict:
    """Read-only full replay of a campaign (every trial, attempt, and enriched event)."""
    campaign_dir = Path(campaign_dir)
    campaign_doc = read_json(campaign_dir / "campaign.json")
    if not isinstance(campaign_doc, dict):
        raise FileNotFoundError(campaign_dir / "campaign.json")
    spec = campaign_doc.get("spec") or {}
    state = campaign_doc.get("state") or {}
    campaign_id = spec.get("campaign_id") or campaign_dir.name
    raw_events = read_jsonl(campaign_dir / "events.jsonl")
    all_trials = _load_campaign_trials(campaign_dir)
    trials_by_id = {t["trial_id"]: t for t in all_trials}

    trial_views = [
        replay_trial(
            campaign_dir,
            t["trial_id"],
            campaign_doc=campaign_doc,
            events=raw_events,
            all_trials=all_trials,
            force_replay=force_replay,
        )
        for t in all_trials
    ]
    line_cache: dict[Path, dict[int, int]] = {}
    enriched_events = [
        enrich_event(
            ev,
            campaign_id=campaign_id,
            campaign_dir=campaign_dir,
            trials_by_id=trials_by_id,
            _line_cache=line_cache,
        )
        for ev in raw_events
    ]
    provenances = {tv["provenance"] for tv in trial_views}
    camp_prov = (next(iter(provenances)) if len(provenances) == 1
                 else ("mixed" if provenances else "historical_record"))

    campaign_unknowns: list[dict] = []
    split = (state.get("provenance") or {}).get("split") or {}
    if not split.get("image_content_digest"):
        campaign_unknowns.append(make_unknown(
            "provenance.split.image_content_digest",
            "历史 campaign 仅保存清单 data_hash，未记录图像像素内容摘要",
            source="campaign.json#state.provenance.split",
        ))

    return clean({
        "schema_version": ATTEMPT_VERDICT_SCHEMA_VERSION,
        "campaign_id": campaign_id,
        "title": spec.get("title"),
        "mode": spec.get("mode"),
        "status": state.get("status"),
        "phase": state.get("phase"),
        "provenance": camp_prov,
        "spec_summary": {
            "task": spec.get("task"),
            "objective": spec.get("objective"),
            "strategy": spec.get("strategy"),
            "budget": spec.get("budget"),
            "rollback": spec.get("rollback"),
        },
        "trials": trial_views,
        "events": enriched_events,
        "unknowns": campaign_unknowns,
    })


def read_evidence_slice(
    campaign_dir: str | Path,
    evidence_ref: dict | str,
    *,
    context_lines: int = 2,
    max_lines: int = 40,
) -> dict:
    """Safely read raw lines around an ``evidence_ref`` inside ``campaign_dir`` (strictly read-only)."""
    root = Path(campaign_dir).resolve()
    if isinstance(evidence_ref, str):
        file_str, target_line, target_step = evidence_ref, None, None
    elif isinstance(evidence_ref, dict):
        file_str = str(evidence_ref.get("file") or "")
        target_line = evidence_ref.get("line") if isinstance(evidence_ref.get("line"), int) else None
        target_step = evidence_ref.get("step") if isinstance(evidence_ref.get("step"), int) else None
    else:
        return {"file": "", "line": None, "step": None, "lines": [], "exists": False, "error": "invalid evidence_ref"}

    if not file_str:
        return {"file": "", "line": target_line, "step": target_step, "lines": [], "exists": False, "error": "empty file"}

    raw_path = Path(file_str)
    candidate = raw_path.resolve() if raw_path.is_absolute() else (root / raw_path).resolve()
    if not candidate.is_relative_to(root):
        return {
            "file": file_str,
            "line": target_line,
            "step": target_step,
            "lines": [],
            "exists": False,
            "error": "evidence path escapes campaign directory",
        }
    rel_posix = candidate.relative_to(root).as_posix()
    if not candidate.is_file():
        return {"file": rel_posix, "line": target_line, "step": target_step, "lines": [], "exists": False}

    is_jsonl = candidate.suffix.lower() == ".jsonl"
    try:
        all_lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return {"file": rel_posix, "line": target_line, "step": target_step, "lines": [], "exists": False, "error": str(exc)}

    if target_line is None and target_step is not None and is_jsonl:
        for idx, text in enumerate(all_lines, start=1):
            try:
                parsed = json.loads(text)
            except ValueError:
                continue
            if isinstance(parsed, dict) and parsed.get("step") == target_step:
                target_line = idx
                break

    cap = max(1, int(max_lines))
    ctx = min(max(0, int(context_lines)), max(0, (cap - 1) // 2))
    if target_line is not None and 1 <= target_line <= len(all_lines):
        start = max(1, target_line - ctx)
        end = min(len(all_lines), target_line + ctx)
        if end - start + 1 > cap:
            end = start + cap - 1
    else:
        start = 1
        end = min(len(all_lines), cap)

    sliced: list[dict[str, Any]] = []
    for line_no in range(start, end + 1):
        text = all_lines[line_no - 1]
        parsed = None
        if is_jsonl:
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
        sliced.append({
            "line_no": line_no,
            "text": text,
            "parsed": clean(parsed) if parsed is not None else None,
            "highlighted": target_line is not None and line_no == target_line,
        })

    return {
        "file": rel_posix,
        "line": target_line,
        "step": target_step,
        "total_lines": len(all_lines),
        "lines": sliced,
        "exists": True,
    }
