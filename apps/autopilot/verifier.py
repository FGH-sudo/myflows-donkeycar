"""Critic / Verifier (spec §6.5, P0·3): pre-check, online monitoring, 5-dimension post-check, and reflection rules.

Rule proposals and LLM-initiated writes go through the same pre-check. Online clocks (timeout, hang) start
when the trial gets the GPU lock, so time spent queueing behind other training never counts.

P0·3 extends the Critic/Verifier core with:
- 5-dimension verification (completeness, consistency, anomaly, reproduction, archiving)
- Policy ``early_stop`` classification distinct from ``user_cancelled`` and abnormal ``fail``, with ranking
  eligibility governed by the frozen protocol (``allow_early_stop_ranking``)
- Same-config same-seed reproduction checks (``source_trial_id`` + ``repeat_index``) within tolerance
- Shared pure reflection decision engine (``evaluate_reflection_step``) with separate counters
  (``judgment_rounds``, ``infra_retries``, ``recovery_attempts``) and bounded rounds (default max 3)
  reused identically by both ``AutoPilotService`` and ``pocketflow_demo``.
"""

from __future__ import annotations

import bisect
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from apps.common.gpu_lock import acquired_unix_s
from apps.console.presets import ValidationError, validate_single
from apps.console.readers import JsonlTail
from apps.train.common.outcome import categorized_failure

from . import rollback
from .spec import (ACCURACY_KEYS, THROUGHPUT_KEYS, TPE_KEYS, TRANSFER_KEYS, SpecError, in_space, resolve_args,
                   unavailable_keys)

# Failures caused by the configuration itself: never retried with the same configuration.
CONFIG_FAILURES = ("nan", "diverged", "oom", "timeout")
# Infrastructure failures: bounded retries within budget (spec §6.2).
INFRA_FAILURES = ("hang", "crash", "error", "lock_timeout")
OOM_PATTERN = re.compile(r"OutOfMemoryError|out of memory|显存不足|cudaErrorMemoryAllocation", re.IGNORECASE)

DEFAULT_MAX_JUDGMENT_ROUNDS = 3
DEFAULT_REPRODUCTION_TOLERANCE = {"abs_tol": 1e-4, "rel_tol": 1e-3}


# ---- protocol / spec helpers -----------------------------------------------------------------
def allow_early_stop_ranking(spec: dict | None) -> bool:
    """Whether policy early-stopped trials are eligible for ranking under the frozen experiment protocol."""
    spec = spec or {}
    for container in (
        spec.get("protocol"),
        spec.get("early_stop"),
        spec.get("objective"),
        spec.get("experiment"),
        spec.get("verifier"),
    ):
        if isinstance(container, dict):
            if "allow_early_stop_ranking" in container and container["allow_early_stop_ranking"] is not None:
                return bool(container["allow_early_stop_ranking"])
            if "allow_ranking" in container and container["allow_ranking"] is not None:
                return bool(container["allow_ranking"])
    return bool(spec.get("allow_early_stop_ranking", False))


def max_judgment_rounds(spec: dict | None) -> int:
    """Maximum reflection/judgment rounds per issue (default 3 in course demo mode)."""
    spec = spec or {}
    for container in (
        spec.get("experiment"),
        spec.get("reflection"),
        spec.get("protocol"),
        spec.get("verifier"),
        spec.get("rollback"),
        spec.get("budget"),
    ):
        if isinstance(container, dict) and container.get("max_judgment_rounds") is not None:
            return max(1, int(container["max_judgment_rounds"]))
    if spec.get("max_judgment_rounds") is not None:
        return max(1, int(spec["max_judgment_rounds"]))
    return DEFAULT_MAX_JUDGMENT_ROUNDS


def require_model_artifacts(spec: dict | None) -> bool:
    """Whether the frozen protocol requires model checkpoint/ONNX artifacts for a valid attempt."""
    spec = spec or {}
    for container in (spec.get("protocol"), spec.get("verifier"), spec.get("experiment")):
        if isinstance(container, dict) and container.get("require_model_artifacts") is not None:
            return bool(container["require_model_artifacts"])
    return bool(spec.get("require_model_artifacts", False))


def reproduction_tolerance(spec: dict | None) -> dict:
    """Absolute/relative tolerance for same-config same-seed reproduction checks."""
    spec = spec or {}
    raw = None
    for candidate in (
        (spec.get("experiment") or {}).get("reproduction_tolerance"),
        spec.get("reproduction"),
        (spec.get("protocol") or {}).get("reproduction_tolerance"),
        (spec.get("verifier") or {}).get("reproduction_tolerance"),
    ):
        if candidate is not None:
            raw = candidate
            break
    if raw is None:
        return dict(DEFAULT_REPRODUCTION_TOLERANCE)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return {"abs_tol": float(raw), "rel_tol": DEFAULT_REPRODUCTION_TOLERANCE["rel_tol"]}
    if isinstance(raw, dict):
        return {
            "abs_tol": float(raw.get("abs_tol", DEFAULT_REPRODUCTION_TOLERANCE["abs_tol"])),
            "rel_tol": float(raw.get("rel_tol", DEFAULT_REPRODUCTION_TOLERANCE["rel_tol"])),
        }
    return dict(DEFAULT_REPRODUCTION_TOLERANCE)


def _reproduction_identity(trial: dict | None, origin: dict | None = None) -> tuple[str | None, int | None]:
    """Extract ``(source_trial_id, repeat_index)`` from trial, trial['reproduction'], or origin."""
    sources = [origin or {}]
    if isinstance(trial, dict):
        sources.extend([trial.get("origin") or {}, trial.get("reproduction") or {}, trial])
    src_id = next((s.get("source_trial_id") for s in sources if s.get("source_trial_id") is not None), None)
    rep_idx = next((s.get("repeat_index") for s in sources if s.get("repeat_index") is not None), None)
    return src_id, rep_idx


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


# ---- precheck --------------------------------------------------------------------------------
def precheck(params: dict, *, spec: dict, repo_root: Path, knowledge, trials: list[dict], fingerprint: str | None,
             delta: dict | None = None, budget_state: dict | None = None, capabilities: dict | None = None,
             origin: dict | None = None) -> dict:
    """Is this trial worth queueing? Returns ``{"passed", "reasons", "warnings", "args"}``."""
    reasons, warnings = [], []
    allowed = set(ACCURACY_KEYS) | set(THROUGHPUT_KEYS) | set(TRANSFER_KEYS) | {"seed"}
    if spec["strategy"]["name"] in ("tpe", "random_search"):
        allowed |= set(TPE_KEYS)
    unavailable = unavailable_keys(spec, repo_root)
    for key in (delta or params):
        if key in unavailable:
            reasons.append(f"能力不可用：{key}（{unavailable[key]}）")
        elif key not in allowed:
            reasons.append(f"参数 {key} 不在可调范围内（精度只搜 {'、'.join(ACCURACY_KEYS)}，"
                           f"吞吐参数 {'、'.join(THROUGHPUT_KEYS)}）")
    for key, value in (delta or {}).items():
        if key in spec["space"] and not in_space(spec, key, value):
            values = spec["space"][key]
            reasons.append(f"{key}={value} 超出搜索空间 [{min(values)}, {max(values)}]")
    for name, (ok, why) in (capabilities or {}).items():
        if not ok and name in (delta or {}):
            reasons.append(f"能力不可用：{name}（{why}）")
    args = None
    if not reasons:
        try:
            args = validate_single(resolve_args(spec, params), repo_root)
        except (ValidationError, SpecError) as exc:
            reasons.append(f"参数校验失败：{exc}")
    if args is not None:
        fact = knowledge.predicted_failure(spec["task"], args) if knowledge is not None else None
        if fact is not None:
            reasons.append(f"经验库预测会失败（{fact.get('outcome')}）：{fact.get('fact')}")
        if knowledge is not None:
            warnings += [f"经验库提示：{f.get('fact')}" for f in knowledge.warnings(spec["task"], args)]

    # Same-config same-seed reproduction trials carry (source_trial_id, repeat_index): bypass normal fingerprint
    # dedup against the source trial, while deduplicating identical repeat slots across restarts.
    source_trial_id, repeat_index = _reproduction_identity(None, origin)
    is_reproduction = source_trial_id is not None and repeat_index is not None

    if is_reproduction:
        for trial in trials:
            t_src, t_rep = _reproduction_identity(trial)
            if t_src != source_trial_id or t_rep != repeat_index:
                continue
            verdict = (trial.get("verdict") or {}).get("status")
            kind = (trial.get("verdict") or {}).get("kind")
            if trial.get("status") in ("queued", "running", "pending_confirmation"):
                reasons.append(f"重复的复测：{trial['trial_id']} 已排队执行 {source_trial_id} 第 {repeat_index} 次复测")
                break
            if verdict in ("valid", "invalid", "early_stop") or (verdict == "failed" and kind in CONFIG_FAILURES):
                reasons.append(f"重复的复测：{trial['trial_id']} 已完成 {source_trial_id} 第 {repeat_index} 次复测"
                               f"（{verdict}{'·' + kind if kind else ''}）")
                break
    elif fingerprint is not None:
        for trial in trials:
            if trial.get("fingerprint") != fingerprint:
                continue
            verdict = (trial.get("verdict") or {}).get("status")
            kind = (trial.get("verdict") or {}).get("kind")
            if trial.get("status") in ("queued", "running", "pending_confirmation"):
                reasons.append(f"重复的指纹：与排队中的 {trial['trial_id']} 相同")
            elif verdict in ("valid", "invalid", "early_stop") or (verdict == "failed" and kind in CONFIG_FAILURES):
                reasons.append(f"重复的指纹：{trial['trial_id']} 已用相同配置跑过（{verdict}"
                               f"{'·' + kind if kind else ''}）")
            if reasons and reasons[-1].startswith("重复"):
                break
    if budget_state is not None:
        if budget_state["trials_committed"] >= spec["budget"]["max_trials"]:
            reasons.append(f"预算：trial 数已达上限 {spec['budget']['max_trials']}")
        if budget_state["run_s"] >= spec["budget"]["wall_time_s"]:
            reasons.append("预算：总时长已用完")
    return {"passed": not reasons, "reasons": reasons, "warnings": warnings, "args": args}


# ---- online monitor --------------------------------------------------------------------------
@dataclass
class OnlineStop:
    kind: str       # nan | diverged | oom | hang | timeout
    message: str
    unix_s: float
    step: int | None = None        # the step row that triggered the stop
    since_step: int | None = None  # first step of the anomaly: a rollback goes to a state saved before it
    evidence_ref: dict | None = None

    def to_dict(self) -> dict:
        out = {"kind": self.kind, "message": self.message, "unix_s": self.unix_s}
        out.update({k: v for k, v in (
            ("step", self.step), ("since_step", self.since_step), ("evidence_ref", self.evidence_ref)
        ) if v is not None})
        return out


class OnlineMonitor:
    """Incremental reads of metrics.jsonl / resources.jsonl / train.log about once a second."""

    def __init__(self, run_dir: Path, online: dict, trial_timeout_s: float, *, log_path: Path | None = None,
                 clock=time.time):
        self.run_dir = Path(run_dir)
        self.online = online
        self.trial_timeout_s = float(trial_timeout_s)
        self.clock = clock
        self.metrics = JsonlTail(self.run_dir / "metrics.jsonl")
        self.resources = JsonlTail(self.run_dir / "resources.jsonl")
        self.log_path = Path(log_path) if log_path else self.run_dir / "train.log"
        self._log_offset = 0
        self._log_lines_seen = 0
        self._metrics_lines_seen = 0
        self.acquired: float | None = None
        self.last_progress: float | None = None
        self.ema: float | None = None
        self.window_emas: list[float] = []
        self.window_end_steps: list[int] = []
        self.steps_seen = 0
        self.last_step: int | None = None
        self.last_loss: float | None = None
        self.first_loss: float | None = None
        self.first_step: int | None = None
        self.first_step_unix: float | None = None
        self.step_unix: list[float] = []  # recent step rows, for the GPU-idle rule
        self.findings: list[dict] = []
        self._idle_reported = False

    def _new_log_text(self) -> str:
        try:
            with self.log_path.open("rb") as f:
                f.seek(self._log_offset)
                data = f.read()
        except OSError:
            return ""
        self._log_offset += len(data)
        return data.decode("utf-8", errors="replace")

    def check(self) -> OnlineStop | None:
        now = self.clock()
        if self.acquired is None:
            self.acquired = acquired_unix_s(self.run_dir)
            if self.acquired is None:
                return None  # still waiting for the GPU: no hang or timeout clock yet
            self.last_progress = self.acquired
        rows = self.metrics.poll()
        if rows:
            self.last_progress = now
        window = int(self.online.get("window_steps", 10))
        metrics_file = str(self.run_dir / "metrics.jsonl")
        for row in rows:
            self._metrics_lines_seen += 1
            if row.get("kind") != "step":
                continue
            loss, step = row.get("loss"), row.get("step")
            step = step if isinstance(step, int) else None
            self.last_step = step
            if loss is None or not isinstance(loss, (int, float)) or not math.isfinite(loss):
                ref = {"file": metrics_file, "step": step, "line": self._metrics_lines_seen, "field": "loss",
                       "value": None if loss is None else str(loss)}
                return OnlineStop("nan", f"第 {row.get('step')} 步 loss 为 {loss}", now, step=step, since_step=step,
                                  evidence_ref=ref)
            self.last_loss = float(loss)
            self.step_unix.append(float(row.get("unix_s") or now))
            if self.first_step_unix is None:
                self.first_step_unix = self.step_unix[-1]
                self.first_loss, self.first_step = float(loss), step
            alpha = 2.0 / (window + 1.0)
            self.ema = float(loss) if self.ema is None else (1.0 - alpha) * self.ema + alpha * float(loss)
            self.steps_seen += 1
            if self.steps_seen % window == 0:
                self.window_emas.append(self.ema)
                self.window_end_steps.append(step if step is not None else self.steps_seen)
                stop = self._diverged(now, metrics_file=metrics_file, line=self._metrics_lines_seen)
                if stop is not None:
                    return stop
        new_log = self._new_log_text()
        if new_log:
            match = OOM_PATTERN.search(new_log)
            if match:
                oom_line = self._log_lines_seen + new_log[:match.start()].count("\n") + 1
                self._log_lines_seen += new_log.count("\n")
                ref = {"file": str(self.log_path), "step": self.last_step, "line": oom_line, "field": "log",
                       "value": match.group(0)}
                return OnlineStop("oom", "训练日志出现显存不足错误", now, step=self.last_step, evidence_ref=ref)
            self._log_lines_seen += new_log.count("\n")
        if now - self.last_progress > float(self.online["hang_timeout_s"]):
            return OnlineStop("hang", f"获得 GPU 锁后 {now - self.last_progress:.0f} s 没有新的 step 行"
                                      f"（阈值 {self.online['hang_timeout_s']} s）", now, step=self.last_step)
        if now - self.acquired > self.trial_timeout_s:
            return OnlineStop("timeout", f"获得 GPU 锁后已运行 {now - self.acquired:.0f} s，"
                                         f"超过单 trial 上限 {self.trial_timeout_s:.0f} s", now, step=self.last_step)
        self._gpu_idle(now)
        return None

    def _since(self, index: int) -> int | None:
        """First step after window ``index - 1`` ended (the run's first step for index 0)."""
        if index <= 0:
            return self.first_step
        return self.window_end_steps[index - 1] + 1

    def _diverged(self, now: float, *, metrics_file: str | None = None, line: int | None = None) -> OnlineStop | None:
        k = int(self.online["divergence_windows"])
        emas = self.window_emas
        step = self.window_end_steps[-1] if self.window_end_steps else None
        if len(emas) >= k + 1:
            recent = emas[-(k + 1):]
            rising = all(b > a for a, b in zip(recent, recent[1:]))
            initial = emas[0]
            factor = float(self.online["divergence_factor"])
            if rising and initial > 0 and recent[-1] > factor * initial:
                since = self._since(len(emas) - k)
                ref = {"file": metrics_file, "step": step, "line": line, "field": "loss_ema",
                       "value": recent[-1]} if metrics_file else None
                return OnlineStop("diverged", f"loss 的 EMA 连续 {k} 个窗口上升，{recent[-1]:.4g} 超过初始值 "
                                              f"{initial:.4g} 的 {factor:g} 倍", now, step=step,
                                  since_step=since, evidence_ref=ref)
        # Explosion: with Adam a too-large lr blows the loss up on the first updates and it stays orders of
        # magnitude above the start without a rising trend, which the rule above never sees.
        explode = float(self.online.get("explosion_factor", 100.0) or 0.0)
        if explode > 0 and self.first_loss and self.first_loss > 0 and len(emas) >= k:
            limit = explode * self.first_loss
            if all(e > limit for e in emas[-k:]):
                first = len(emas) - k
                while first > 0 and emas[first - 1] > limit:
                    first -= 1
                since = self._since(first)
                ref = {"file": metrics_file, "step": step, "line": line, "field": "loss_ema",
                       "value": emas[-1]} if metrics_file else None
                return OnlineStop("diverged", f"loss 爆炸：EMA 连续 {k} 个窗口都超过首步 loss {self.first_loss:.4g} 的 "
                                              f"{explode:g} 倍（当前 {emas[-1]:.4g}）", now, step=step,
                                  since_step=since, evidence_ref=ref)
        return None

    def _gpu_idle(self, now: float) -> None:
        self.resources.poll()
        if self._idle_reported or self.steps_seen < 5:
            return
        del self.step_unix[:-4096]
        times = self.step_unix
        recent = times[-51:]
        intervals = sorted(b - a for a, b in zip(recent, recent[1:]))
        if not intervals:
            return
        gap = max(2.0, 5.0 * intervals[len(intervals) // 2])

        def between_steps(t: float) -> bool:
            i = bisect.bisect_right(times, t)
            return 0 < i < len(times) and times[i] - times[i - 1] <= gap

        rows = [r for r in self.resources.rows[-400:] if r.get("unix_s") and between_steps(float(r["unix_s"]))]
        values = [r.get("gpu_utilization_pct") for r in rows[-20:] if r.get("gpu_utilization_pct") is not None]
        if len(values) < 10:
            return
        values.sort()
        median = values[len(values) // 2]
        threshold = float(self.online.get("gpu_idle_pct", 35.0))
        if median < threshold and now - times[-1] < 5.0:
            self._idle_reported = True
            self.findings.append({"kind": "gpu_idle", "message": f"step 仍在推进，但 GPU 利用率中位数只有 "
                                  f"{median:.0f}%（阈值 {threshold:.0f}%）", "gpu_util_median": median,
                                  "unix_s": now})


# Findings the online monitor records while a trial runs (stops are verdicts, not findings).
ONLINE_FINDING_KINDS = ("gpu_idle",)


class _RecordedTail:
    """Stand-in for JsonlTail that releases a finished run's rows up to the replay clock."""

    def __init__(self, path: Path, clock):
        from .files import read_jsonl

        self.rows: list[dict] = []
        self.recorded = read_jsonl(path)
        self._clock = clock
        self._next = 0

    def poll(self) -> list[dict]:
        now, new = self._clock(), []
        while self._next < len(self.recorded) and (self.recorded[self._next].get("unix_s") or 0) <= now:
            new.append(self.recorded[self._next])
            self._next += 1
        self.rows.extend(new)
        return new


def replay_online_findings(run_dir: Path, online: dict, trial_timeout_s: float) -> list[dict]:
    """The findings the current online rules raise on a finished attempt: its recorded metrics and GPU samples
    are fed to an OnlineMonitor in time order. A regenerated report uses it to re-check the findings recorded
    while the trial ran."""
    run_dir = Path(run_dir)
    clock = [0.0]
    monitor = OnlineMonitor(run_dir, online, trial_timeout_s, log_path=run_dir / "__replay_without_log__",
                            clock=lambda: clock[0])
    monitor.metrics = _RecordedTail(run_dir / "metrics.jsonl", monitor.clock)
    monitor.resources = _RecordedTail(run_dir / "resources.jsonl", monitor.clock)

    def times(tail):
        return [float(r["unix_s"]) for r in tail.recorded if isinstance(r.get("unix_s"), (int, float))]

    ticks = sorted(set(times(monitor.resources) or times(monitor.metrics)) | set(times(monitor.metrics)[-1:]))
    if not ticks:
        return []
    monitor.acquired = acquired_unix_s(run_dir) or ticks[0]
    monitor.last_progress = monitor.acquired
    for tick in ticks:
        clock[0] = tick
        monitor.check()
    return monitor.findings


def replay_online_monitor(run_dir: Path, online: dict, trial_timeout_s: float, *,
                          log_path: Path | None = None) -> dict:
    """Replay recorded metrics/resources/log through OnlineMonitor and return any stop plus findings."""
    run_dir = Path(run_dir)
    clock = [0.0]
    log = Path(log_path) if log_path else run_dir / "train.log"
    monitor = OnlineMonitor(run_dir, online, trial_timeout_s, log_path=log, clock=lambda: clock[0])
    monitor.metrics = _RecordedTail(run_dir / "metrics.jsonl", monitor.clock)
    monitor.resources = _RecordedTail(run_dir / "resources.jsonl", monitor.clock)

    def times(tail):
        return [float(r["unix_s"]) for r in tail.recorded if isinstance(r.get("unix_s"), (int, float))]

    ticks = sorted(set(times(monitor.resources) or times(monitor.metrics)) | set(times(monitor.metrics)[-1:]))
    if not ticks:
        # Still allow log-only OOM inspection if a log exists without step rows.
        monitor.acquired = acquired_unix_s(run_dir) or 0.0
        monitor.last_progress = monitor.acquired
        stop = monitor.check()
        return {"online_stop": stop.to_dict() if stop is not None else None, "findings": list(monitor.findings)}
    monitor.acquired = acquired_unix_s(run_dir) or ticks[0]
    monitor.last_progress = monitor.acquired
    stop = None
    for tick in ticks:
        clock[0] = tick
        hit = monitor.check()
        if hit is not None and stop is None:
            stop = hit
            break
    return {"online_stop": stop.to_dict() if stop is not None else None, "findings": list(monitor.findings)}


# ---- policy early-stop & 5-dimension Verifier ------------------------------------------------
def classify_early_stop(trial: dict, attempt: dict, result: dict | None, spec: dict) -> dict | None:
    """Identify a legitimate policy early stop, strictly distinct from user cancellation and abnormal failures."""
    if not result:
        return None
    if attempt.get("status") == "cancelled":
        return None
    if attempt.get("failure") or attempt.get("online_stop") or result.get("failure"):
        return None
    if result.get("stopped_by_file"):
        return None
    if result.get("status") != "succeeded":
        return None
    if not result.get("stopped_early"):
        return None

    metrics = result.get("metrics") or {}
    samples = result.get("samples") or {}
    metric_name = spec["objective"]["metric"]
    best_metric = metrics.get(f"best_{metric_name}")
    if best_metric is None:
        best_metric = metrics.get(metric_name)
    trained = samples.get("trained")
    planned = samples.get("expected_trained")
    trigger_epoch = result.get("epochs_completed")
    if trigger_epoch is None and isinstance(result.get("epochs"), list) and result["epochs"]:
        trigger_epoch = result["epochs"][-1].get("epoch")
    return {
        "stopped_early": True,
        "trigger_epoch": trigger_epoch,
        "best_epoch": metrics.get("best_epoch"),
        "best_metric_name": metric_name,
        "best_metric": best_metric,
        "trained_samples": trained,
        "planned_samples": planned,
        "samples_differ_from_plan": trained is not None and planned is not None and trained != planned,
        "ranking_allowed_by_protocol": allow_early_stop_ranking(spec),
    }


def _has_model_artifact(run_dir: Path, result: dict | None) -> bool:
    ckpt_dir = run_dir / "checkpoints"
    if (ckpt_dir / "best.json").is_file() and (ckpt_dir / "best.npz").is_file():
        return True
    if ckpt_dir.is_dir() and any(ckpt_dir.glob("best*.onnx")):
        return True
    best_base = ((result or {}).get("paths") or {}).get("best")
    if best_base:
        p = Path(best_base)
        if p.with_suffix(".json").is_file() and p.with_suffix(".npz").is_file():
            return True
        if p.with_suffix(".onnx").is_file():
            return True
    return False


def _has_log_file(run_dir: Path, attempt: dict, result: dict | None) -> tuple[bool, str | None]:
    candidates = [
        attempt.get("log_path"),
        ((result or {}).get("paths") or {}).get("log"),
        str(run_dir / "train.log"),
    ]
    for raw in candidates:
        if raw and Path(raw).is_file():
            return True, str(raw)
    return False, None


def verify_five_dimensions(
    trial: dict,
    attempt: dict,
    result: dict | None,
    *,
    spec: dict,
    split: dict,
    trials: list[dict] | None = None,
    require_artifacts: bool | None = None,
    check_files: bool | None = None,
) -> dict:
    """Run Lecture 23's 5-dimension read-only Verifier checks:
    completeness (完整性), consistency (一致性), anomaly (异常), reproduction (复现), archiving (归档).
    """
    metric = spec["objective"]["metric"]
    run_dir = Path(attempt["run_dir"]) if attempt.get("run_dir") else None
    do_file_checks = bool(run_dir is not None) if check_files is None else bool(check_files)
    need_artifacts = require_model_artifacts(spec) if require_artifacts is None else bool(require_artifacts)

    failure = categorized_failure(attempt.get("failure") or (result or {}).get("failure"))
    if failure is None and attempt.get("online_stop"):
        os_stop = attempt["online_stop"]
        failure = categorized_failure({
            "kind": os_stop.get("kind"),
            "message": os_stop.get("message") or "",
            "source": "online",
            **{k: os_stop[k] for k in ("step", "since_step") if k in os_stop},
        })

    is_user_cancelled = bool(
        attempt.get("status") == "cancelled"
        or (result is not None and result.get("stopped_by_file") and not failure and not result.get("stopped_early"))
    )
    early_stop_info = None if (is_user_cancelled or failure) else classify_early_stop(trial, attempt, result, spec)

    missing_evidence: list[dict] = []
    comp_reasons: list[str] = []
    cons_reasons: list[str] = []
    anom_reasons: list[str] = []
    repro_reasons: list[str] = []
    arch_reasons: list[str] = []

    # ---- 1. Completeness (完整性) ---------------------------------------------------------
    comp_details: dict = {"checked_files": do_file_checks, "require_model_artifacts": need_artifacts}
    if not is_user_cancelled and not failure:
        if not result:
            comp_reasons.append("缺少必需的 result.json 结束记录")
            missing_evidence.append({"field": "result.json", "reason": "attempt 缺少 result.json"})
        if do_file_checks and run_dir is not None:
            result_exists = (run_dir / "result.json").is_file()
            metrics_path = run_dir / "metrics.jsonl"
            metrics_exists = metrics_path.is_file() and metrics_path.stat().st_size > 0
            log_ok, log_found = _has_log_file(run_dir, attempt, result)
            comp_details.update(result_json=result_exists, metrics_jsonl=metrics_exists, log_file=log_found)
            if not result_exists:
                comp_reasons.append("缺少必需的 result.json 文件")
                missing_evidence.append({"field": "result.json", "reason": f"{run_dir / 'result.json'} 不存在"})
            if not metrics_exists:
                comp_reasons.append("缺少必需的训练曲线 metrics.jsonl")
                missing_evidence.append({"field": "metrics.jsonl", "reason": f"{metrics_path} 缺失或为空"})
            if not log_ok:
                comp_reasons.append("缺少必需的训练日志文件")
                missing_evidence.append({"field": "train.log", "reason": f"{run_dir / 'train.log'} 与任务日志均不存在"})
            if need_artifacts:
                has_model = _has_model_artifact(run_dir, result)
                comp_details["model_artifacts"] = has_model
                if not has_model:
                    comp_reasons.append("缺少协议要求的模型产物（checkpoints/best 或 ONNX）")
                    missing_evidence.append({"field": "model_artifact", "reason": "协议要求保存最佳模型但未找到"})

    # ---- 2. Consistency (一致性) ----------------------------------------------------------
    cons_details: dict = {}
    res = result or {}
    if not is_user_cancelled and not failure:
        data = res.get("data") or {}
        if split.get("val_hash") and data.get("val_hash") != split["val_hash"]:
            cons_reasons.append("验证集指纹与本 campaign 的固定划分不一致")
        samples = res.get("samples") or {}
        if split.get("train_count") is not None and samples.get("train") != split["train_count"]:
            cons_reasons.append(f"训练样本数 {samples.get('train')} 与划分 {split['train_count']} 不一致")

        trained = samples.get("trained")
        expected = samples.get("expected_trained")
        if early_stop_info is not None:
            cons_details["early_stop_samples"] = {"trained": trained, "expected_trained": expected,
                                                  "epochs_completed": early_stop_info.get("trigger_epoch")}
            if trained is None or not isinstance(trained, int) or trained <= 0:
                cons_reasons.append(f"按策略早停但已训练样本数无效：{trained}")
            elif expected is not None and trained > expected:
                cons_reasons.append(f"按策略早停的实际训练样本 {trained} 超过原计划 {expected}")
            else:
                planned_epochs = (trial.get("resolved_args") or {}).get("epochs") or (res.get("config") or {}).get("epochs")
                done_epochs = early_stop_info.get("trigger_epoch")
                if (isinstance(planned_epochs, int) and planned_epochs > 0
                        and isinstance(done_epochs, int) and done_epochs > 0):
                    if done_epochs > planned_epochs:
                        cons_reasons.append(f"早停触发 epoch {done_epochs} 超过计划 epoch {planned_epochs}")
                    elif (isinstance(expected, int) and expected > 0 and expected % planned_epochs == 0
                          and not res.get("resume")):
                        expected_by_epoch = (expected // planned_epochs) * done_epochs
                        if trained != expected_by_epoch:
                            cons_reasons.append(
                                f"早停实际训练样本 {trained} 与已完成 {done_epochs} 个 epoch 应训练样本 {expected_by_epoch} 不一致"
                            )
        elif expected is not None and trained != expected:
            cons_reasons.append(f"实际训练样本 {trained} 与配置应训练的 {expected} 不一致")

        requested = (trial.get("resolved_args") or {}).get("conv_backend", "auto")
        actual = (res.get("backend") or {}).get("actual")
        if requested != "auto" and actual != requested:
            cons_reasons.append(f"实际卷积后端 {actual} 与请求的 {requested} 不一致")

        transfer = res.get("transfer") or {}
        if transfer.get("frozen_unchanged") is False:
            cons_reasons.append("冻结阶段的参数或 BN buffer 在训练中被改动（冻结失效）")
        report = transfer.get("load_report") or {}
        if report and (report.get("missing") or report.get("shape_mismatch") or report.get("unexpected")):
            cons_reasons.append("预训练权重没有完整载入（有缺失、多余或形状不符的张量）")

    # ---- 3. Anomaly (异常) ----------------------------------------------------------------
    anom_details: dict = {
        "attempt_status": attempt.get("status"),
        "result_status": res.get("status"),
        "exit_code": res.get("exit_code", attempt.get("returncode")),
        "online_stop": attempt.get("online_stop"),
        "failure_kind": failure.get("kind") if failure else None,
        "failure_category": failure.get("category") if failure else None,
    }
    if is_user_cancelled:
        anom_reasons.append(attempt.get("note") or "campaign 停止或用户取消")
    elif failure:
        anom_reasons.append(failure.get("message") or f"训练失败：{failure.get('kind')}")
    else:
        if res and res.get("status") != "succeeded":
            anom_reasons.append(f"训练状态为 {res.get('status')}（被停止或未跑完）")
        metrics = res.get("metrics") or {}
        for key in {metric, "val_loss"}:
            value = metrics.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                anom_reasons.append(f"指标 {key} 不是有限值：{value}")
                if value is None:
                    missing_evidence.append({"field": f"metrics.{key}", "reason": f"缺少有限指标 {key}"})
        limit = (spec.get("budget") or {}).get("max_gpu_memory_mb")
        peak = (res.get("memory") or {}).get("peak_pool_mb")
        if limit and peak is not None and peak > limit:
            anom_reasons.append(f"显存峰值 {peak:.0f} MB 超出预算 {limit:.0f} MB")

    # ---- 4. Reproduction (复现) -----------------------------------------------------------
    source_trial_id, repeat_index = _reproduction_identity(trial)
    repro_details: dict = {"applicable": False}
    repro_status = "not_applicable"
    if source_trial_id is not None:
        repro_details = {
            "applicable": True,
            "source_trial_id": source_trial_id,
            "repeat_index": repeat_index,
            "tolerance": reproduction_tolerance(spec),
        }
        if is_user_cancelled or failure:
            repro_status = "fail"
            repro_reasons.append(f"复测未正常完成，无法与原 trial {source_trial_id} 核对复现容差")
        else:
            source_trial = next((t for t in (trials or []) if t.get("trial_id") == source_trial_id), None)
            if source_trial is None:
                repro_status = "fail"
                repro_reasons.append(f"复现核验失败：找不到原 trial {source_trial_id}")
                missing_evidence.append({"field": "reproduction.source_trial", "reason": f"缺少原 trial {source_trial_id}"})
            else:
                src_metrics = (source_trial.get("result") or {}).get("metrics") or {}
                src_val = src_metrics.get(metric)
                cur_val = (res.get("metrics") or {}).get(metric)
                src_params = _effective_params_local(source_trial)
                cur_params = _effective_params_local(trial)
                same_seed = src_params.get("seed") == cur_params.get("seed")
                same_cfg = {k: v for k, v in src_params.items() if k != "seed"} == {
                    k: v for k, v in cur_params.items() if k != "seed"
                }
                tol = repro_details["tolerance"]
                repro_details.update(source_value=src_val, actual_value=cur_val, same_seed=same_seed,
                                     same_config=same_cfg)
                if not same_seed or not same_cfg:
                    repro_status = "fail"
                    repro_reasons.append(
                        f"复测配置或 seed 与原 trial {source_trial_id} 不一致（要求同配置同 seed）"
                    )
                elif (not isinstance(src_val, (int, float)) or not math.isfinite(src_val)
                      or not isinstance(cur_val, (int, float)) or not math.isfinite(cur_val)):
                    repro_status = "fail"
                    repro_reasons.append(f"复现核验缺少有限指标 {metric}（原值 {src_val}，复测 {cur_val}）")
                else:
                    abs_diff = abs(float(cur_val) - float(src_val))
                    scale = max(abs(float(cur_val)), abs(float(src_val)), 1e-12)
                    rel_diff = abs_diff / scale
                    limit_tol = max(tol["abs_tol"], tol["rel_tol"] * max(abs(float(cur_val)), abs(float(src_val))))
                    within = abs_diff <= limit_tol
                    repro_details.update(abs_diff=abs_diff, rel_diff=rel_diff, within_tolerance=within)
                    if within:
                        repro_status = "pass"
                    else:
                        repro_status = "fail"
                        repro_reasons.append(
                            f"同配置同 seed 复测偏差 {abs_diff:.6g} 超过容差 {limit_tol:.6g}"
                            f"（原 {source_trial_id}={src_val:.6g}，复测={cur_val:.6g}）"
                        )

    # ---- 5. Archiving (归档) --------------------------------------------------------------
    arch_details: dict = {"checked": do_file_checks}
    arch_status = "not_applicable"
    if do_file_checks and run_dir is not None:
        if not run_dir.is_dir():
            arch_status = "fail"
            arch_reasons.append(f"归档目录不存在：{run_dir}")
            missing_evidence.append({"field": "run_dir", "reason": f"归档目录 {run_dir} 不存在"})
        else:
            archived_files = [
                name for name in ("result.json", "metrics.jsonl", "resources.jsonl", "command.json", "config.json",
                                  "train.log", "attempt_verdict.json", "verdict.json", "trial_result.json")
                if (run_dir / name).is_file()
            ]
            arch_details.update(run_dir=str(run_dir), archived_files=archived_files)
            arch_status = "pass"

    def _dim(reasons_list: list[str], details: dict, status_override: str | None = None) -> dict:
        passed = not reasons_list
        if status_override is not None:
            st = status_override
            passed = st in ("pass", "not_applicable")
        else:
            st = "pass" if passed else "fail"
        return {"passed": passed, "status": st, "reasons": list(reasons_list), "details": details}

    checks = {
        "completeness": _dim(comp_reasons, comp_details),
        "consistency": _dim(cons_reasons, cons_details),
        "anomaly": _dim(anom_reasons, anom_details),
        "reproduction": _dim(repro_reasons, repro_details, status_override=repro_status),
        "archiving": _dim(arch_reasons, arch_details, status_override=arch_status),
    }

    # Preserve exact top-level reasons list without duplicating messages.
    all_reasons: list[str] = []
    for dim_name in ("anomaly", "completeness", "consistency", "reproduction", "archiving"):
        for r in checks[dim_name]["reasons"]:
            if r and r not in all_reasons:
                all_reasons.append(r)

    return {
        "checks": checks,
        "reasons": all_reasons,
        "missing_evidence": missing_evidence,
        "failure": failure,
        "is_user_cancelled": is_user_cancelled,
        "early_stop": early_stop_info,
    }


def postcheck(
    trial: dict,
    attempt: dict,
    result: dict | None,
    *,
    spec: dict,
    split: dict,
    trials: list[dict] | None = None,
    require_artifacts: bool | None = None,
    check_files: bool | None = None,
) -> dict:
    """Read-only 5-dimension verdict of a finished attempt.

    Backward-compatible keys: ``status``, ``kind``, ``reasons``.
    P0·3 keys: ``decision``, ``ranking_eligible``, ``failure_category``, ``early_stop``, ``checks``,
    ``missing_evidence``.
    """
    v5 = verify_five_dimensions(
        trial, attempt, result, spec=spec, split=split, trials=trials,
        require_artifacts=require_artifacts, check_files=check_files,
    )
    checks = v5["checks"]
    reasons = v5["reasons"]
    failure = v5["failure"]
    early_stop_info = v5["early_stop"]
    missing = v5["missing_evidence"]

    if v5["is_user_cancelled"]:
        return {
            "status": "cancelled",
            "kind": None,
            "reasons": reasons or ["campaign 停止或用户取消"],
            "decision": "user_cancelled",
            "ranking_eligible": False,
            "failure_category": None,
            "early_stop": None,
            "checks": checks,
            "missing_evidence": missing,
        }
    if failure:
        return {
            "status": "failed",
            "kind": failure.get("kind"),
            "reasons": [failure.get("message") or ""],
            "decision": "fail",
            "ranking_eligible": False,
            "failure_category": failure.get("category"),
            "early_stop": None,
            "checks": checks,
            "missing_evidence": missing,
        }
    if early_stop_info is not None:
        if reasons:
            return {
                "status": "invalid",
                "kind": "early_stop",
                "reasons": reasons,
                "decision": "fail",
                "ranking_eligible": False,
                "failure_category": None,
                "early_stop": early_stop_info,
                "checks": checks,
                "missing_evidence": missing,
            }
        return {
            "status": "early_stop",
            "kind": "early_stop",
            "reasons": [],
            "decision": "early_stop",
            "ranking_eligible": bool(early_stop_info["ranking_allowed_by_protocol"]),
            "failure_category": None,
            "early_stop": early_stop_info,
            "checks": checks,
            "missing_evidence": missing,
        }
    if reasons:
        return {
            "status": "invalid",
            "kind": None,
            "reasons": reasons,
            "decision": "fail",
            "ranking_eligible": False,
            "failure_category": None,
            "early_stop": None,
            "checks": checks,
            "missing_evidence": missing,
        }
    return {
        "status": "valid",
        "kind": None,
        "reasons": [],
        "decision": "pass",
        "ranking_eligible": True,
        "failure_category": None,
        "early_stop": None,
        "checks": checks,
        "missing_evidence": missing,
    }


# ---- Shared Critic / Reflection Decision Engine (AutoPilotService + pocketflow_demo parity) ---
def initial_counters(trial: dict | None = None) -> dict:
    """Separate counters for judgment rounds, infrastructure retries, and parameter-change recovery attempts."""
    saved = (trial or {}).get("counters") or {}
    attempts = (trial or {}).get("attempts") or []
    infra = saved.get("infra_retries")
    if infra is None:
        infra = sum(1 for a in attempts if a.get("cause") == "retry")
    recovery = saved.get("recovery_attempts")
    if recovery is None:
        recovery = sum(1 for a in attempts if a.get("cause") == "rollback")
    rounds = saved.get("judgment_rounds", saved.get("judgment_round", 0))
    return {
        "judgment_rounds": int(rounds),
        "judgment_round": int(rounds),
        "infra_retries": int(infra),
        "recovery_attempts": int(recovery),
    }


def evaluate_reflection_step(
    trial: dict,
    attempt: dict,
    result: dict | None,
    *,
    spec: dict,
    split: dict,
    trials: list[dict] | None = None,
    budget_info: dict | None = None,
    stop_requested: bool = False,
    paging_share: float | None = None,
    checkpoint_reader: Callable | None = None,
    counters: dict | None = None,
    code_hash: str | None = None,
    require_artifacts: bool | None = None,
    check_files: bool | None = None,
    require_new_seed_fallback: bool = False,
) -> dict:
    """Pure Critic + Verifier + Rollback reflection step shared by ``AutoPilotService`` and ``pocketflow_demo``.

    Evaluates a finished attempt across all 4 reflection branches:
    1. Normal completion (``accept`` / ``fail_terminal`` on invalid/missing evidence)
    2. Policy early stop (``accept_early_stop`` / ``fail_terminal`` on invalid sample count)
    3. NaN or divergence (``rollback_resume`` / ``fallback_verified_config`` / ``fail_terminal`` / ``stop_max_rounds``)
    4. OOM, infra interruption, budget exhaustion (``derive_oom`` / ``retry_infra`` / ``stop_budget_exhausted``)

    Returns a deterministic decision payload containing ``action``, ``verdict``, ``decision``, ``inference``,
    ``unknowns``, ``stop``, ``rollback_target``, ``oom_delta``, ``next_attempt``, ``counters``, and ``events``.
    """
    cnt = dict(initial_counters(trial) if counters is None else counters)
    current_round = int(cnt.get("judgment_rounds", cnt.get("judgment_round", 0))) + 1
    round_cap = max_judgment_rounds(spec)
    cnt["judgment_rounds"] = current_round
    cnt["judgment_round"] = current_round
    cnt["max_judgment_rounds"] = round_cap

    verdict = postcheck(
        trial, attempt, result, spec=spec, split=split, trials=trials,
        require_artifacts=require_artifacts, check_files=check_files,
    )
    failure = categorized_failure(attempt.get("failure"))
    online_stop = attempt.get("online_stop") or {}
    res = result or {}
    triggered_rules: list[str] = []
    thresholds = {
        "max_judgment_rounds": round_cap,
        "max_retries": int((spec.get("budget") or {}).get("max_retries", 1)),
        "max_rollbacks": int(rollback.settings(spec)["max_rollbacks"]),
        "lr_factor": float(rollback.settings(spec)["lr_factor"]),
        "divergence_windows": int((spec.get("online") or {}).get("divergence_windows", 3)),
        "divergence_factor": float((spec.get("online") or {}).get("divergence_factor", 3.0)),
        "explosion_factor": float((spec.get("online") or {}).get("explosion_factor", 100.0)),
        "allow_early_stop_ranking": allow_early_stop_ranking(spec),
    }
    unknowns: list[dict] = [
        {"field": item["field"], "reason": item["reason"], "value": None}
        for item in verdict.get("missing_evidence") or []
    ]
    events: list[dict] = []

    stop_info = {
        "stopped": bool(
            attempt.get("status") in ("cancelled", "failed", "stopped")
            or res.get("stopped_early")
            or res.get("stopped_by_file")
            or online_stop
        ),
        "source": (
            "online" if online_stop else
            ("user" if verdict["decision"] == "user_cancelled" else
             ("early_stopping_policy" if verdict["decision"] == "early_stop" else
              (failure.get("source") if failure else ("result" if res else "executor"))))
        ),
        "kind": (
            online_stop.get("kind") or (failure.get("kind") if failure else None)
            or ("early_stop" if verdict["decision"] == "early_stop" else
                ("user_cancelled" if verdict["decision"] == "user_cancelled" else None))
        ),
        "step": online_stop.get("step") if online_stop.get("step") is not None else rollback.failure_step(attempt),
        "since_step": rollback.anomaly_start_step(attempt),
        "exit_code": res.get("exit_code", attempt.get("returncode")),
        "message": (failure or {}).get("message") or (verdict["reasons"][0] if verdict["reasons"] else ""),
        "evidence_ref": online_stop.get("evidence_ref"),
    }

    # Helper to detect budget exhaustion for spawning follow-up work.
    budget = spec.get("budget") or {}
    remaining_s = None
    budget_exhausted = False
    trial_slots_exhausted = False
    if budget_info is not None:
        if budget_info.get("attempt_time_available") == 0:
            budget_exhausted = True
        used_s = float(budget_info.get("run_s") or 0.0)
        wall_s = float(budget.get("wall_time_s") or 0.0)
        if wall_s > 0:
            remaining_s = max(0.0, wall_s - used_s)
            if remaining_s <= 0.0:
                budget_exhausted = True
        max_trials = budget.get("max_trials")
        if max_trials is not None and int(max_trials) > 0:
            committed = int(budget_info.get("trials_committed") or 0)
            started = int(budget_info.get("trials_started") or 0)
            if max(committed, started) >= int(max_trials):
                trial_slots_exhausted = True

    action = "fail_terminal"
    reasoning = ""
    rollback_target = None
    oom_delta = None
    next_attempt = None
    scheduler_status = "done"

    # ---- Branch 0: User cancellation -----------------------------------------------------
    if verdict["decision"] == "user_cancelled" or stop_requested:
        triggered_rules.append("user_cancelled")
        action = "cancel"
        scheduler_status = "user_cancelled"
        reasoning = "用户主动取消或 campaign 停止，不重试也不回滚"

    # ---- Branch 1: Normal verified completion --------------------------------------------
    elif verdict["status"] == "valid":
        triggered_rules.append("verifier_5d_pass")
        action = "accept"
        scheduler_status = "done"
        reasoning = "通过五维核验（完整性、一致性、异常、复现、归档），进入排名"

    # ---- Branch 2: Policy early stop -----------------------------------------------------
    elif verdict["status"] == "early_stop":
        triggered_rules.append("policy_early_stop")
        action = "accept_early_stop"
        scheduler_status = "done"
        es = verdict["early_stop"] or {}
        rank_note = "按冻结协议允许参评" if verdict["ranking_eligible"] else "按冻结协议单列不参评"
        reasoning = (
            f"策略早停（epoch={es.get('trigger_epoch')}, best_epoch={es.get('best_epoch')}, "
            f"trained={es.get('trained_samples')}/{es.get('planned_samples')}），{rank_note}"
        )

    # ---- Branch 3 & 4: Failures (infra, NaN/diverged, OOM, invalid) ----------------------
    elif verdict["status"] == "failed" and failure is not None:
        kind = failure.get("kind")
        # Check round cap BEFORE scheduling another retry or rollback attempt.
        round_cap_reached = current_round >= round_cap

        # Handle WDDM paging override on hang (same logic as service.py).
        if kind == "hang" and paging_share is not None:
            triggered_rules.append("wddm_paging_hang")
            failure["category"] = "platform"
            failure["gpu_memory_share"] = paging_share
            verdict["failure_category"] = "platform"
            events.append({
                "kind": "retry_skipped",
                "trial_id": trial.get("trial_id"),
                "attempt": attempt.get("attempt"),
                "retry_kind": "hang",
                "reason": f"卡死时显存占整张 GPU 的 {paging_share:.0%}，是换页而不是基础设施故障，重试同一配置没有意义",
            })
            action = "fail_terminal"
            reasoning = f"hang 发生在显存占用 {paging_share:.0%} 时（WDDM 换页），跳过基础设施重试"

        # Branch 4a: Infrastructure interruption -> bounded retries within budget
        elif kind in INFRA_FAILURES:
            retries_left = int(budget.get("max_retries", 1)) - cnt["infra_retries"]
            if budget_exhausted:
                triggered_rules.append("budget_exhausted_no_retry")
                action = "stop_budget_exhausted"
                reasoning = f"基础设施故障（{kind}）但剩余时长预算已耗尽，归档已完成证据并终止"
            elif retries_left > 0 and round_cap_reached:
                triggered_rules.append("max_judgment_rounds_reached")
                action = "stop_max_rounds"
                reasoning = f"基础设施故障（{kind}），已达单问题最大判定轮次上限（{round_cap} 轮），停止重试并归档"
                events.append({
                    "kind": "retry_skipped",
                    "trial_id": trial.get("trial_id"),
                    "attempt": attempt.get("attempt"),
                    "retry_kind": kind,
                    "reason": reasoning,
                })
            elif retries_left > 0:
                triggered_rules.append("infra_bounded_retry")
                action = "retry_infra"
                scheduler_status = "retrying"
                cnt["infra_retries"] += 1
                next_attempt = {"cause": "retry", "overrides": attempt.get("overrides")}
                reasoning = f"基础设施故障（{kind}），在预算内执行第 {cnt['infra_retries']} 次有限重试"
            else:
                triggered_rules.append("infra_retries_exhausted")
                action = "fail_terminal"
                reasoning = f"基础设施故障（{kind}），已达到最大重试次数 {budget.get('max_retries', 1)}"

        # Branch 3: NaN or divergence -> exact TrainingState rollback or verified-config fallback
        elif kind in rollback.ROLLBACK_KINDS:
            if budget_exhausted:
                triggered_rules.append("budget_exhausted_no_rollback")
                action = "stop_budget_exhausted"
                reasoning = f"数值异常（{kind}），但预算已用尽，归档已完成证据并终止"
            else:
                rb_detail = rollback.plan_detailed(
                    trial, attempt, spec,
                    checkpoint_reader=checkpoint_reader,
                    trials=trials, split=split, code_hash=code_hash,
                    require_new_seed_fallback=require_new_seed_fallback,
                )
                for u in rb_detail.get("unknowns") or []:
                    if u not in unknowns:
                        unknowns.append(u)
                if rb_detail["can_rollback"]:
                    if round_cap_reached:
                        triggered_rules.append("max_judgment_rounds_reached")
                        action = "stop_max_rounds"
                        reasoning = f"数值异常（{kind}），已达单问题最大判定轮次上限（{round_cap} 轮），停止回滚并结束处理"
                        events.append({
                            "kind": "rollback_skipped",
                            "trial_id": trial.get("trial_id"),
                            "attempt": attempt.get("attempt"),
                            "failure": kind,
                            "reason": reasoning,
                        })
                    else:
                        triggered_rules.append("exact_training_state_rollback")
                        plan_obj = rb_detail["plan"]
                        action = "rollback_resume"
                        scheduler_status = "recovering"
                        cnt["recovery_attempts"] += 1
                        next_attempt_no = int(attempt.get("attempt", 1)) + 1
                        rollback_target = {
                            "mode": "training_state_rollback",
                            "target_trial_id": trial.get("trial_id"),
                            "target_attempt": plan_obj["from_attempt"],
                            "target_step": plan_obj["from_step"],
                            "resume_state": plan_obj["resume_state"],
                            "verification_summary": plan_obj.get("checkpoint_verification"),
                            "param_changes": plan_obj.get("param_changes"),
                            "verified_config_ref": None,
                            "reason": plan_obj["reason"],
                            "resulting_attempt": next_attempt_no,
                            # Also preserve rollback plan fields for trial["rollbacks"] compatibility.
                            "plan": plan_obj,
                        }
                        next_attempt = {
                            "cause": "rollback",
                            "overrides": {"resume_state": plan_obj["resume_state"], "lr": plan_obj["lr"]},
                        }
                        reasoning = (
                            f"数值异常（{kind}，异常起点 step={rb_detail['anomaly_start_step']}，"
                            f"检测步 step={rb_detail['detection_step']}）：{plan_obj['reason']}，"
                            f"lr {plan_obj['lr_before']} → {plan_obj['lr']}"
                        )
                else:
                    triggered_rules.append(f"rollback_unavailable:{rb_detail['reason_code']}")
                    if rollback.settings(spec)["enabled"] or rb_detail["reason_code"] == "controlled_ablation_disabled":
                        events.append({
                            "kind": "rollback_skipped",
                            "trial_id": trial.get("trial_id"),
                            "attempt": attempt.get("attempt"),
                            "failure": kind,
                            "reason": rb_detail["reason"],
                            "reason_code": rb_detail["reason_code"],
                        })
                    if rb_detail.get("fallback") is not None:
                        triggered_rules.append("verified_config_fallback")
                        rollback_target = rb_detail["fallback"]
                        action = "fallback_verified_config"
                        reasoning = f"{rb_detail['reason']}；{rollback_target['reason']}"
                    else:
                        action = "fail_terminal"
                        reasoning = rb_detail["reason"]

        # Branch 4b: OOM -> derive half-batch trial (unless disabled in controlled ablation)
        elif kind == "oom":
            guards = rollback.controlled_ablation_guards(spec)
            already_derived = (trial.get("origin") or {}).get("strategy") == "rollback"
            if guards["disable_oom_derive"]:
                triggered_rules.append("oom_derive_disabled_controlled_ablation")
                action = "fail_terminal"
                reasoning = guards["reason"] or "对照消融模式关闭自动 OOM 派生"
            elif budget_exhausted or trial_slots_exhausted:
                triggered_rules.append("budget_exhausted_no_oom_derive")
                action = "stop_budget_exhausted"
                reasoning = "OOM 失败但预算已耗尽，归档已完成证据并不再派生减半 batch trial"
            elif already_derived:
                triggered_rules.append("oom_no_recursive_derive")
                action = "fail_terminal"
                reasoning = "当前 trial 本身已是 OOM 派生 trial，不再递归派生"
            else:
                delta = rollback.oom_proposal(trial, spec)
                if delta is not None:
                    triggered_rules.append("oom_half_batch_derive")
                    oom_delta = delta
                    action = "derive_oom"
                    reasoning = (
                        f"显存不足（OOM），按规则派生减半 batch 的新 trial"
                        f"（batch {(trial.get('params') or {}).get('batch')} → {delta['batch']}）"
                    )
                else:
                    triggered_rules.append("oom_cannot_shrink_batch")
                    action = "fail_terminal"
                    reasoning = "显存不足（OOM），但未开启 OOM 派生或 batch 已无法继续减半"

        # Other config failures (e.g. timeout)
        else:
            triggered_rules.append(f"config_failure:{kind}")
            action = "fail_terminal"
            reasoning = f"配置或训练超时失败（{kind}）：{failure.get('message') or ''}"

    # ---- Invalid verdict (missing evidence / failed 5D checks) ---------------------------
    else:
        triggered_rules.append("verifier_invalid")
        if verdict.get("missing_evidence"):
            triggered_rules.append("missing_required_evidence")
        action = "fail_terminal"
        reasoning = "核验未通过（invalid）：" + "；".join(verdict["reasons"])

    decision_block = {
        "verdict": verdict["decision"] if verdict["decision"] in ("pass", "early_stop", "fail") else None,
        "scheduler_status": scheduler_status,
        "action": action,
        "reason": reasoning,
    }
    inference_block = {
        "triggered_rules": triggered_rules,
        "thresholds": thresholds,
        "reasoning": reasoning,
        "anomaly_start_step": rollback.anomaly_start_step(attempt),
        "detection_step": rollback.failure_step(attempt),
        "findings": list(attempt.get("findings") or []),
    }
    verification_block = {
        "status": verdict["status"],
        "ranking_eligible": verdict["ranking_eligible"],
        "failure_kind": verdict.get("kind"),
        "failure_category": verdict.get("failure_category"),
        "reasons": list(verdict.get("reasons") or []),
        "missing_evidence": list(verdict.get("missing_evidence") or []),
        "checks": verdict["checks"],
    }

    return {
        "action": action,
        "verdict": verdict,
        "decision": decision_block,
        "verification": verification_block,
        "inference": inference_block,
        "unknowns": unknowns,
        "stop": stop_info,
        "rollback_target": rollback_target,
        "oom_delta": oom_delta,
        "next_attempt": next_attempt,
        "counters": cnt,
        "events": events,
    }
