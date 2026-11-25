"""Scheduler (spec §6.2): priority queue of trials, explicit phase budgets, GPU cost accounting,
duration estimates, and idempotent reproduction trial scheduling.

All trials go to the console's JobManager, which runs one job at a time; the training entry additionally
takes the machine-wide GPU lock, so trials, console jobs and terminal runs never share the GPU.
"""

from __future__ import annotations

import hashlib
import math
import statistics
import time

from .evidence import effective_params
from .strategies.tpe import rejected_proposals

PRIORITY = {"baseline": 0, "confirm": 1, "reproduction": 1, "exploit": 2, "explore": 3}
PHASES_TRACKED = ("baseline", "explore", "exploit", "confirm", "reproduction")
STARTUP_S = 20.0
LEGACY_EXPLORE_BUDGET_SHARE = 0.7


def reproduction_key(source_trial_id: str, repeat_index: int) -> str:
    """Canonical idempotency key for a same-config, same-seed reproduction trial."""
    return f"repro:{source_trial_id}:r{int(repeat_index)}"


def reproduction_fingerprint(base_fingerprint: str, source_trial_id: str, repeat_index: int) -> str:
    """Deterministic fingerprint for a reproduction trial so ordinary candidates stay deduped on
    ``base_fingerprint`` while the same ``(source_trial_id, repeat_index)`` is only queued once."""
    payload = f"{base_fingerprint}:{reproduction_key(source_trial_id, repeat_index)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _eval_gpu_seconds(state: dict | None) -> tuple[float, float]:
    """Return ``(eval_gpu_s, eval_lock_wait_s)`` from campaign state's independent evaluations."""
    if not isinstance(state, dict):
        return 0.0, 0.0
    test_eval = state.get("test_evaluation") if isinstance(state.get("test_evaluation"), dict) else {}
    cl_eval = state.get("closed_loop_evaluation") if isinstance(state.get("closed_loop_evaluation"), dict) else {}

    test_run_s = float(test_eval.get("run_s") or test_eval.get("gpu_cost_s") or 0.0)
    test_wait_s = float(test_eval.get("lock_wait_s") or 0.0)

    cl_run_s = float(cl_eval.get("run_s") or cl_eval.get("gpu_cost_s") or 0.0)
    cl_wait_s = float(cl_eval.get("lock_wait_s") or 0.0)
    if cl_run_s == 0.0 and isinstance(cl_eval.get("groups"), dict):
        cl_run_s = sum(
            float(g.get("run_s") or g.get("gpu_cost_s") or 0.0)
            for g in cl_eval["groups"].values()
            if isinstance(g, dict)
        )
    if cl_wait_s == 0.0 and isinstance(cl_eval.get("groups"), dict):
        cl_wait_s = sum(
            float(g.get("lock_wait_s") or 0.0)
            for g in cl_eval["groups"].values()
            if isinstance(g, dict)
        )

    explicit_eval_s = float(state.get("eval_gpu_s") or 0.0)
    explicit_wait_s = float(state.get("eval_lock_wait_s") or 0.0)
    return max(explicit_eval_s, test_run_s + cl_run_s), max(explicit_wait_s, test_wait_s + cl_wait_s)


def budget_state(trials: list[dict], *, state: dict | None = None, spec: dict | None = None) -> dict:
    """Actual GPU/trial cost accounting across all attempts (including failures & retries),
    separating queue wait time, independent evaluation GPU seconds, and 0-GPU-second precheck rejections."""
    started = [t for t in trials if t.get("attempts")]
    gpu_run_s = sum(float(a.get("run_s") or 0.0) for t in trials for a in t.get("attempts") or [])
    queue_wait_s = sum(float(a.get("lock_wait_s") or 0.0) for t in trials for a in t.get("attempts") or [])
    committed = [t for t in trials if t.get("status") in ("queued", "running") or t.get("attempts")]
    eval_gpu_s, eval_wait_s = _eval_gpu_seconds(state)
    rejected = rejected_proposals(state or {})

    by_phase: dict[str, dict] = {}
    all_phases = list(PHASES_TRACKED)
    for t in trials:
        ph = t.get("phase")
        if ph and ph not in all_phases:
            all_phases.append(ph)
    for ph in all_phases:
        pts = [t for t in trials if t.get("phase") == ph]
        prej = [r for r in rejected if r.get("phase", "explore") == ph]
        by_phase[ph] = {
            "trials_started": sum(1 for t in pts if t.get("attempts")),
            "trials_committed": sum(1 for t in pts if t.get("status") in ("queued", "running") or t.get("attempts")),
            "trials_done": sum(1 for t in pts if t.get("status") in ("done", "skipped", "cancelled")),
            "attempts": sum(len(t.get("attempts") or []) for t in pts),
            "run_s": sum(float(a.get("run_s") or 0.0) for t in pts for a in t.get("attempts") or []),
            "queue_wait_s": sum(float(a.get("lock_wait_s") or 0.0) for t in pts for a in t.get("attempts") or []),
            "precheck_rejected": len(prej),
            "precheck_rejected_gpu_s": 0.0,
        }

    explore_stats = by_phase["explore"]
    confirm_stats = by_phase["confirm"]
    search_used_slots = explore_stats["trials_committed"] + explore_stats["precheck_rejected"]
    search_done_slots = explore_stats["trials_done"] + explore_stats["precheck_rejected"]
    search_run_s = explore_stats["run_s"]
    confirm_used_trials = confirm_stats["trials_committed"]
    confirm_run_s = confirm_stats["run_s"]

    out = {
        # Legacy fields preserved verbatim
        "trials_started": len(started),
        "trials_committed": len(committed),
        "attempts": sum(len(t.get("attempts") or []) for t in trials),
        "run_s": gpu_run_s,
        # Detailed GPU & phase cost accounting
        "gpu_run_s": gpu_run_s,
        "queue_wait_s": queue_wait_s,
        "eval_gpu_s": eval_gpu_s,
        "eval_lock_wait_s": eval_wait_s,
        "total_gpu_s": gpu_run_s + eval_gpu_s,
        "precheck_rejected_count": len(rejected),
        "precheck_rejected_gpu_s": 0.0,
        "by_phase": by_phase,
        "search_used_slots": search_used_slots,
        "search_done_slots": search_done_slots,
        "search_run_s": search_run_s,
        "confirm_used_trials": confirm_used_trials,
        "confirm_run_s": confirm_run_s,
    }

    if spec is not None:
        budget = spec["budget"]
        search_trial_limit = budget.get("search_trial_budget")
        search_sec_limit = budget.get("search_seconds_budget")
        confirm_trial_limit = budget.get("confirm_trial_budget")
        confirm_sec_limit = budget.get("confirm_seconds_budget")
        out["remaining"] = {
            "total_trials": max(0, int(budget["max_trials"]) - len(started)),
            "total_committed_trials": max(0, int(budget["max_trials"]) - len(committed)),
            "total_wall_s": max(0.0, float(budget["wall_time_s"]) - gpu_run_s),
            "search_trials": (
                max(0, int(search_trial_limit) - search_used_slots) if search_trial_limit is not None else None
            ),
            "search_seconds": (
                max(0.0, float(search_sec_limit) - search_run_s) if search_sec_limit is not None else None
            ),
            "confirm_trials": (
                max(0, int(confirm_trial_limit) - confirm_used_trials) if confirm_trial_limit is not None else None
            ),
            "confirm_seconds": (
                max(0.0, float(confirm_sec_limit) - confirm_run_s) if confirm_sec_limit is not None else None
            ),
        }
    return out


def budget_fraction(spec: dict, trials: list[dict], *, state: dict | None = None) -> float:
    bs = budget_state(trials, state=state)
    budget = spec["budget"]
    return max(bs["trials_started"] / budget["max_trials"], bs["run_s"] / budget["wall_time_s"])


def uses_explicit_phase_budgets(spec: dict) -> bool:
    """Whether the campaign separates search vs confirm budgets explicitly instead of using the legacy 70% share."""
    if (spec.get("experiment") or {}).get("controlled"):
        return True
    budget = spec.get("budget") or {}
    return any(
        budget.get(k) is not None
        for k in ("search_trial_budget", "search_seconds_budget", "confirm_trial_budget", "confirm_seconds_budget")
    )


def phase_remaining_seconds(spec: dict, trials: list[dict], phase: str, *, state: dict | None = None) -> float:
    """Remaining GPU running seconds available to ``phase`` without violating total or reserved confirm budgets."""
    bs = budget_state(trials, state=state)
    budget = spec["budget"]
    total_rem = max(0.0, float(budget["wall_time_s"]) - bs["gpu_run_s"])
    confirm_reserve_s = float(budget.get("confirm_seconds_budget") or 0.0)

    if phase == "explore":
        caps = [total_rem]
        if budget.get("search_seconds_budget") is not None:
            caps.append(max(0.0, float(budget["search_seconds_budget"]) - bs["search_run_s"]))
        if confirm_reserve_s > 0.0:
            confirm_still_needed = max(0.0, confirm_reserve_s - bs["confirm_run_s"])
            caps.append(max(0.0, total_rem - confirm_still_needed))
        return max(0.0, min(caps))

    if phase == "confirm":
        if budget.get("confirm_seconds_budget") is not None:
            return max(0.0, min(total_rem, float(budget["confirm_seconds_budget"]) - bs["confirm_run_s"]))
        return total_rem

    if phase == "exploit" and confirm_reserve_s > 0.0:
        confirm_still_needed = max(0.0, confirm_reserve_s - bs["confirm_run_s"])
        return max(0.0, total_rem - confirm_still_needed)

    return total_rem


def effective_trial_timeout_s(spec: dict, trials: list[dict], phase: str, *, state: dict | None = None) -> float:
    """Enforce ``min(single_trial_timeout, remaining_phase_seconds)``."""
    single_timeout = float(spec["budget"]["trial_timeout_s"])
    rem = phase_remaining_seconds(spec, trials, phase, state=state)
    return max(0.0, min(single_timeout, rem))


def search_budget_status(spec: dict, trials: list[dict], *, state: dict | None = None) -> tuple[bool, str | None]:
    """Return ``(exhausted, reason)`` for the explore/search phase.

    - In controlled mode or when explicit phase budgets are configured, uses ``search_trial_budget``,
      ``search_seconds_budget``, and reserved ``confirm_trial_budget`` / ``confirm_seconds_budget`` so the
      legacy 70% explore threshold never cuts TPE/RandomSearch/CandidateList short.
    - Otherwise falls back to the legacy 70% share for full backward compatibility.
    """
    if not uses_explicit_phase_budgets(spec):
        if budget_fraction(spec, trials, state=state) >= LEGACY_EXPLORE_BUDGET_SHARE:
            return True, f"预算已用 {LEGACY_EXPLORE_BUDGET_SHARE:.0%}，探索结束"
        return False, None

    bs = budget_state(trials, state=state, spec=spec)
    budget = spec["budget"]
    search_trial_limit = budget.get("search_trial_budget")
    if search_trial_limit is None:
        search_trial_limit = int(spec["strategy"]["max_candidates"])
    refused = bs["by_phase"]["explore"]["precheck_rejected"]
    if bs["search_used_slots"] >= int(search_trial_limit):
        extra = f"（含预检拒绝 {refused} 个，0 GPU 秒）" if refused else ""
        return True, f"搜索名额已用完（{bs['search_used_slots']}/{search_trial_limit}{extra}），转入确认"

    confirm_reserve_trials = int(budget.get("confirm_trial_budget") or 0)
    if confirm_reserve_trials > 0:
        confirm_needed = max(0, confirm_reserve_trials - bs["confirm_used_trials"])
        remaining_total_trials = int(budget["max_trials"]) - bs["trials_committed"]
        if remaining_total_trials <= confirm_needed:
            return True, f"已为确认阶段预留 {confirm_needed} 个 trial 名额，搜索结束"

    rem_s = phase_remaining_seconds(spec, trials, "explore", state=state)
    if rem_s <= 0.0:
        return True, f"搜索阶段时长预算已用完（已用 {bs['search_run_s']:.1f} s），转入确认"

    return False, None


def estimate_s(trial: dict, trials: list[dict], split: dict) -> float | None:
    """Expected run time from the per-sample cost of finished attempts (closest batch size first)."""
    args = trial.get("resolved_args") or {}
    batch = int(args.get("batch", 1))
    epochs = int(args.get("epochs", 1))
    train = int(split.get("train_count") or 0)
    if not train:
        return None
    rates = []
    for other in trials:
        summary = (other.get("result") or {}).get("summary") or {}
        sps = summary.get("throughput_sps")
        if not sps:
            continue
        other_batch = int((other.get("resolved_args") or {}).get("batch", 1))
        rates.append((abs(math.log2(other_batch) - math.log2(batch)), sps))
    if not rates:
        return None
    closest = min(r[0] for r in rates)
    sps = statistics.median([r[1] for r in rates if r[0] == closest])
    steps = math.ceil(train / batch)
    return STARTUP_S + epochs * (steps * batch / sps) * 1.15


class Scheduler:
    def __init__(self, store, spec: dict):
        self.store = store
        self.spec = spec

    def enqueue(
        self,
        *,
        phase: str,
        params: dict,
        args: dict,
        fingerprint: str,
        origin: dict,
        precheck: dict,
        status: str = "queued",
        reproduction: dict | None = None,
    ) -> dict:
        trial_id = self.store.next_trial_id()
        record = {
            "schema_version": 1,
            "trial_id": trial_id,
            "campaign_id": self.store.campaign_id,
            "phase": phase,
            "priority": PRIORITY.get(phase, 9),
            "params": params,
            "resolved_args": args,
            "fingerprint": fingerprint,
            "origin": origin,
            "precheck": precheck,
            "status": status,
            "attempts": [],
            "verdict": None,
            "result": None,
            "created_unix_s": time.time(),
        }
        if reproduction is not None:
            record["reproduction"] = dict(reproduction)
            record["source_trial_id"] = reproduction.get("source_trial_id")
            record["repeat_index"] = reproduction.get("repeat_index")
        self.store.save_trial(record)
        return record

    def enqueue_reproduction(
        self,
        source_trial: dict,
        *,
        repeat_index: int,
        trials: list[dict] | None = None,
        precheck: dict | None = None,
        reason: str = "",
        tolerance: float | None = None,
    ) -> dict | None:
        """Schedule a same-config, same-seed reproduction trial for Verifier tolerance checks.

        Idempotent across restarts: if ``(source_trial_id, repeat_index)`` already exists in ``trials``
        (or on disk in ``self.store``), returns ``None`` without creating a duplicate trial.
        """
        source_id = source_trial["trial_id"]
        repeat_index = int(repeat_index)
        if repeat_index < 1:
            raise ValueError("repeat_index must be >= 1")
        existing = self.store.trials() if trials is None else trials
        for t in existing:
            orig = t.get("origin") or {}
            repro = t.get("reproduction") or {}
            sid = t.get("source_trial_id") or repro.get("source_trial_id") or orig.get("source_trial_id")
            ridx = t.get("repeat_index") or repro.get("repeat_index") or orig.get("repeat_index")
            if sid == source_id and ridx == repeat_index:
                return None

        params = effective_params(source_trial)
        args = dict(source_trial.get("resolved_args") or {})
        if "lr" in params:
            args["lr"] = params["lr"]
        base_fp = str(source_trial.get("fingerprint") or "")
        repro_fp = reproduction_fingerprint(base_fp, source_id, repeat_index)
        if any(t.get("fingerprint") == repro_fp for t in existing):
            return None

        tol = (
            float(tolerance)
            if tolerance is not None
            else float((self.spec.get("experiment") or {}).get("reproduction_tolerance", 1e-4))
        )
        repro_meta = {
            "source_trial_id": source_id,
            "repeat_index": repeat_index,
            "base_fingerprint": base_fp,
            "reproduction_key": reproduction_key(source_id, repeat_index),
            "tolerance": tol,
        }
        origin = {
            "strategy": "reproduction",
            "agent": "verifier",
            "source": "rule",
            "base_trial": source_id,
            "source_trial_id": source_id,
            "repeat_index": repeat_index,
            "reproduction_key": repro_meta["reproduction_key"],
            "delta": {},
            "kind": "reproduction",
            "finding_ids": [],
            "rationale": reason or f"同配置同 seed 复现核验 {source_id}（第 {repeat_index} 次）",
            "expected": f"与原 trial {source_id} 指标差在容差 {tol:g} 内",
        }
        check_summary = precheck or {"passed": True, "reasons": [], "warnings": []}
        record = self.enqueue(
            phase="reproduction",
            params=params,
            args=args,
            fingerprint=repro_fp,
            origin=origin,
            precheck=check_summary,
            reproduction=repro_meta,
        )
        if source_trial.get("code_hash"):
            record["code_hash"] = source_trial["code_hash"]
            self.store.save_trial(record)
        self.store.event(
            "reproduction_enqueued",
            trial_id=record["trial_id"],
            source_trial_id=source_id,
            repeat_index=repeat_index,
            reproduction_key=repro_meta["reproduction_key"],
            tolerance=tol,
        )
        return record

    def is_campaign_budget_exhausted(self, trials: list[dict], *, state: dict | None = None) -> tuple[bool, str | None]:
        """Check whether the campaign's overall trial or wall-time budget is exhausted."""
        bs = budget_state(trials, state=state, spec=self.spec)
        budget = self.spec["budget"]
        if bs["trials_started"] >= int(budget["max_trials"]):
            return True, f"trial 数已达上限 {budget['max_trials']}"
        if bs["gpu_run_s"] >= float(budget["wall_time_s"]):
            return True, f"总时长预算已用完（{bs['gpu_run_s']:.1f}/{budget['wall_time_s']:.0f} s）"
        return False, None

    def dispatch(self, trials: list[dict], split: dict, *, state: dict | None = None) -> dict | None:
        """Next queued trial that fits the remaining budget; trials that do not fit are skipped with a reason.

        Stamps ``trial["effective_timeout_s"] = min(trial_timeout_s, remaining_phase_seconds)`` on the
        dispatched trial so execution strictly respects both the per-trial and per-phase time caps.
        """
        queued = sorted(
            (t for t in trials if t.get("status") == "queued"),
            key=lambda t: (t.get("priority", 9), t["trial_id"]),
        )
        budget = self.spec["budget"]
        explicit = uses_explicit_phase_budgets(self.spec)
        controlled = bool((self.spec.get("experiment") or {}).get("controlled"))
        for trial in queued:
            bs = budget_state(trials, state=state, spec=self.spec)
            phase = trial.get("phase") or "explore"
            reason = None
            if bs["trials_started"] >= int(budget["max_trials"]):
                reason = f"trial 数已达上限 {budget['max_trials']}"
            elif explicit and phase == "explore":
                # Enforce search_trial_budget and confirm trial reserve before dispatching an explore trial.
                search_limit = budget.get("search_trial_budget")
                if search_limit is None:
                    search_limit = int(self.spec["strategy"]["max_candidates"])
                explore_started_plus_rej = (
                    bs["by_phase"]["explore"]["trials_started"] + bs["by_phase"]["explore"]["precheck_rejected"]
                )
                confirm_reserve = int(budget.get("confirm_trial_budget") or 0)
                confirm_needed = max(0, confirm_reserve - bs["by_phase"]["confirm"]["trials_started"])
                if explore_started_plus_rej >= int(search_limit):
                    reason = f"搜索名额已达上限 {search_limit}"
                elif confirm_reserve > 0 and (int(budget["max_trials"]) - bs["trials_started"]) <= confirm_needed:
                    reason = f"剩余名额已预留给确认阶段（需要 {confirm_needed} 个）"
            elif explicit and phase == "confirm" and budget.get("confirm_trial_budget") is not None:
                if bs["by_phase"]["confirm"]["trials_started"] >= int(budget["confirm_trial_budget"]):
                    reason = f"确认名额已达上限 {budget['confirm_trial_budget']}"

            if reason is None:
                total_rem = float(budget["wall_time_s"]) - bs["gpu_run_s"]
                phase_rem = phase_remaining_seconds(self.spec, trials, phase, state=state)
                expected = estimate_s(trial, trials, split)
                if total_rem <= 0:
                    reason = "总时长预算已用完"
                elif phase_rem <= 0:
                    reason = f"{phase} 阶段时长预算已用完"
                elif not controlled and expected is not None and expected > phase_rem:
                    reason = f"预计用时 {expected:.0f} s 超过剩余预算 {phase_rem:.0f} s"
                elif not controlled and expected is not None and expected > float(budget["trial_timeout_s"]):
                    reason = f"预计用时 {expected:.0f} s 超过单 trial 上限 {budget['trial_timeout_s']:.0f} s"

            if reason is None:
                trial["effective_timeout_s"] = effective_trial_timeout_s(self.spec, trials, phase, state=state)
                self.store.save_trial(trial)
                return trial

            trial.update(status="skipped", skip_reason=reason, finished_unix_s=time.time())
            self.store.save_trial(trial)
            self.store.event("skip", trial_id=trial["trial_id"], reason=reason, phase=phase)
        return None
