"""Minimal PocketFlow classroom demo (Lecture 23 pp. 55–65, P0·3).

Encapsulates the EXACT SAME Monitor, Verifier, Critic, and Rollback rules used by ``AutoPilotService`` into
small, unit-testable PocketFlow-style nodes (``Node`` with ``prep`` / ``exec`` / ``post`` returning explicit
``action`` strings, routed by ``Flow`` via ``node - action >> next_node``).

Design invariants:
1. Every node declares ``declared_actions``; ``Flow.validate_transitions()`` verifies every emitted action
   has either a registered successor ``Node`` or an explicit ``TerminalState``.
2. Nodes carry zero cross-round instance state: tearing down and rebuilding the entire ``Flow`` between
   rounds recovers cleanly from persisted shared JSON records (``shared_state.json`` / ``attempt_verdict.json``).
3. Replaying identical inputs (normal completion, policy ``early_stop``, NaN/divergence based on ``t003``,
   missing evidence / corrupted checkpoint) through ``AutoPilotService`` and ``pocketflow_demo`` produces
   identical decision sequences, recovery steps, effective parameters, and final metrics.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable

from . import rollback, verifier
from .evidence import effective_params, summarize_attempt
from .files import read_json, write_json

DEFAULT_SHARED_STATE_FILENAME = "pocketflow_shared_state.json"


# ---- Minimal PocketFlow Runtime --------------------------------------------------------------
class _ConditionalTransition:
    """Intermediate handle returned by ``node - action`` to support ``node - action >> target``."""

    def __init__(self, source: "Node", action: str):
        self.source = source
        self.action = action

    def __rshift__(self, target: "Node") -> "Node":
        return self.source.connect(self.action, target)


class Node:
    """Minimal PocketFlow-style node: ``prep(shared) -> exec(prep_res) -> post(shared, prep_res, exec_res) -> action``."""

    name: str = "node"
    declared_actions: tuple[str, ...] = ()
    is_terminal: bool = False

    def __init__(self, name: str | None = None):
        if name is not None:
            self.name = name
        self.successors: dict[str, Node] = {}

    def connect(self, action: str, target: "Node") -> "Node":
        if not isinstance(action, str) or not action:
            raise ValueError("transition action must be a non-empty string")
        if not isinstance(target, Node):
            raise TypeError(f"transition target must be a Node/TerminalState, got {type(target).__name__}")
        self.successors[action] = target
        return target

    def __sub__(self, action: str) -> _ConditionalTransition:
        return _ConditionalTransition(self, action)

    def __rshift__(self, target: "Node") -> "Node":
        return self.connect("default", target)

    def prep(self, shared: dict) -> Any:
        return None

    def exec(self, prep_res: Any) -> Any:
        return prep_res

    def post(self, shared: dict, prep_res: Any, exec_res: Any) -> str:
        return "default"

    def run(self, shared: dict) -> str:
        prep_res = self.prep(shared)
        exec_res = self.exec(prep_res)
        action = self.post(shared, prep_res, exec_res)
        if not isinstance(action, str) or not action:
            raise RuntimeError(f"Node {self.name} returned invalid action: {action!r}")
        if self.declared_actions and action not in self.declared_actions:
            raise RuntimeError(
                f"Node {self.name} emitted undeclared action {action!r} (declared={self.declared_actions})"
            )
        return action


class TerminalState(Node):
    """Explicit terminal state in a PocketFlow graph."""

    is_terminal: bool = True
    declared_actions: tuple[str, ...] = ()

    def __init__(self, state_name: str):
        super().__init__(name=f"terminal:{state_name}")
        self.state_name = state_name

    def post(self, shared: dict, prep_res: Any, exec_res: Any) -> str:
        return self.state_name


class Flow:
    """Directed graph runner enforcing registered transitions and explicit terminal states."""

    def __init__(self, start: Node, *, max_hops: int = 32):
        self.start = start
        self.max_hops = int(max_hops)

    def reachable_nodes(self) -> list[Node]:
        visited: list[Node] = []
        seen: set[int] = set()
        queue: list[Node] = [self.start]
        while queue:
            node = queue.pop(0)
            if id(node) in seen:
                continue
            seen.add(id(node))
            visited.append(node)
            for nxt in node.successors.values():
                if id(nxt) not in seen:
                    queue.append(nxt)
        return visited

    def validate_transitions(self) -> list[str]:
        """Verify every declared action on every reachable non-terminal node leads to a node or TerminalState."""
        errors: list[str] = []
        for node in self.reachable_nodes():
            if node.is_terminal:
                continue
            if not node.declared_actions:
                errors.append(f"Node {node.name} declares no actions")
                continue
            for action in node.declared_actions:
                target = node.successors.get(action)
                if target is None:
                    errors.append(f"Node {node.name} missing transition for action '{action}'")
                elif not isinstance(target, Node):
                    errors.append(f"Node {node.name} action '{action}' has non-Node successor {target!r}")
            for action in node.successors:
                if action not in node.declared_actions:
                    errors.append(f"Node {node.name} has transition for undeclared action '{action}'")
        return errors

    def assert_valid_transitions(self) -> None:
        errors = self.validate_transitions()
        if errors:
            raise ValueError("Invalid PocketFlow transitions:\n- " + "\n- ".join(errors))

    def run_round(self, shared: dict) -> dict:
        """Execute one full Monitor -> Verifier -> Critic -> [Rollback] round until a TerminalState."""
        self.assert_valid_transitions()
        trace: list[dict] = []
        current: Node = self.start
        hops = 0
        while not current.is_terminal:
            hops += 1
            if hops > self.max_hops:
                raise RuntimeError(f"Flow exceeded max_hops={self.max_hops} at node {current.name}")
            action = current.run(shared)
            nxt = current.successors.get(action)
            if nxt is None:
                raise RuntimeError(f"Node {current.name} emitted unregistered action '{action}'")
            trace.append({
                "node": current.name,
                "action": action,
                "next": nxt.state_name if isinstance(nxt, TerminalState) else nxt.name,
            })
            current = nxt
        terminal = current.state_name if isinstance(current, TerminalState) else current.name
        shared["last_terminal_state"] = terminal
        shared["last_trace"] = trace
        return {"terminal_state": terminal, "trace": trace}


# ---- Concrete Reflection Nodes (exact parity with AutoPilotService) --------------------------
class MonitorNode(Node):
    """Collects attempt observations, online-monitor anomaly stops, result.json, and paging share."""

    name = "monitor"
    declared_actions = ("observed", "missing_attempt")

    def prep(self, shared: dict) -> dict:
        attempt = shared.get("attempt")
        spec = shared.get("spec") or {}
        run_dir = Path(attempt["run_dir"]) if (attempt and attempt.get("run_dir")) else None
        return {
            "attempt": attempt,
            "result_override": shared.get("result"),
            "run_dir": run_dir,
            "spec": spec,
            "paging_share_override": shared.get("paging_share"),
        }

    def exec(self, prep_res: dict) -> dict:
        attempt = prep_res["attempt"]
        if not isinstance(attempt, dict):
            return {"ok": False}
        attempt_copy = copy.deepcopy(attempt)
        run_dir: Path | None = prep_res["run_dir"]
        spec = prep_res["spec"]
        result = prep_res["result_override"]
        if result is None and run_dir is not None and (run_dir / "result.json").is_file():
            result = read_json(run_dir / "result.json")

        # If attempt did not record online_stop/failure yet, replay OnlineMonitor on recorded metrics/log.
        replayed_findings: list[dict] = []
        if run_dir is not None and run_dir.is_dir():
            online_cfg = spec.get("online") or {}
            timeout_s = float((spec.get("budget") or {}).get("trial_timeout_s", 1800.0))
            log_path = Path(attempt_copy["log_path"]) if attempt_copy.get("log_path") else None
            if attempt_copy.get("online_stop") is None and attempt_copy.get("failure") is None:
                replay = verifier.replay_online_monitor(run_dir, online_cfg, timeout_s, log_path=log_path)
                replayed_findings = replay["findings"]
                if replay["online_stop"] is not None:
                    os_stop = replay["online_stop"]
                    attempt_copy["online_stop"] = os_stop
                    attempt_copy["status"] = "failed"
                    attempt_copy["failure"] = {
                        "kind": os_stop["kind"],
                        "message": os_stop["message"],
                        "source": "online",
                        **{k: os_stop[k] for k in ("step", "since_step") if k in os_stop},
                    }
            else:
                replayed_findings = verifier.replay_online_findings(run_dir, online_cfg, timeout_s)

        summary = summarize_attempt(run_dir) if (run_dir is not None and run_dir.is_dir()) else {}
        paging_share = prep_res["paging_share_override"]
        if paging_share is None and (attempt_copy.get("failure") or {}).get("kind") == "hang" and summary:
            from .agents.gpu_monitor import PAGING_MEMORY

            shares = [v for v in (summary.get("mem_share"), summary.get("device_mem_share")) if v is not None]
            if shares and max(shares) > PAGING_MEMORY:
                paging_share = max(shares)

        return {
            "ok": True,
            "attempt": attempt_copy,
            "result": result,
            "summary": summary,
            "findings": replayed_findings,
            "paging_share": paging_share,
        }

    def post(self, shared: dict, prep_res: dict, exec_res: dict) -> str:
        if not exec_res.get("ok"):
            return "missing_attempt"
        shared["attempt"] = exec_res["attempt"]
        shared["result"] = exec_res["result"]
        shared["attempt_summary"] = exec_res["summary"]
        shared["monitor_findings"] = exec_res["findings"]
        shared["paging_share"] = exec_res["paging_share"]
        return "observed"


class VerifierNode(Node):
    """Read-only 5-dimension Verifier node (completeness, consistency, anomaly, reproduction, archiving)."""

    name = "verifier"
    declared_actions = (
        "verified_pass",
        "verified_early_stop",
        "verified_cancelled",
        "verified_failed",
        "verified_invalid",
    )

    def prep(self, shared: dict) -> dict:
        return {
            "trial": shared["trial"],
            "attempt": shared["attempt"],
            "result": shared.get("result"),
            "spec": shared["spec"],
            "split": shared.get("split") or {},
            "trials": shared.get("trials") or [],
            "require_artifacts": shared.get("require_artifacts"),
            "check_files": shared.get("check_files"),
        }

    def exec(self, prep_res: dict) -> dict:
        return verifier.postcheck(
            prep_res["trial"],
            prep_res["attempt"],
            prep_res["result"],
            spec=prep_res["spec"],
            split=prep_res["split"],
            trials=prep_res["trials"],
            require_artifacts=prep_res["require_artifacts"],
            check_files=prep_res["check_files"],
        )

    def post(self, shared: dict, prep_res: dict, exec_res: dict) -> str:
        shared["verdict"] = exec_res
        status = exec_res.get("status")
        mapping = {
            "valid": "verified_pass",
            "early_stop": "verified_early_stop",
            "cancelled": "verified_cancelled",
            "failed": "verified_failed",
            "invalid": "verified_invalid",
        }
        return mapping.get(status, "verified_invalid")


class CriticNode(Node):
    """Applies the shared reflection/judgment rules, enforcing separate counters and max-3-round cap."""

    name = "critic"
    declared_actions = (
        "accept",
        "accept_early_stop",
        "cancel",
        "rollback_resume",
        "retry_infra",
        "derive_oom",
        "fallback_verified_config",
        "stop_budget_exhausted",
        "stop_max_rounds",
        "fail_terminal",
    )

    def prep(self, shared: dict) -> dict:
        return {
            "trial": shared["trial"],
            "attempt": shared["attempt"],
            "result": shared.get("result"),
            "spec": shared["spec"],
            "split": shared.get("split") or {},
            "trials": shared.get("trials") or [],
            "budget_info": shared.get("budget_info"),
            "stop_requested": bool(shared.get("stop_requested", False)),
            "paging_share": shared.get("paging_share"),
            "checkpoint_reader": shared.get("checkpoint_reader"),
            "counters": shared.get("counters"),
            "code_hash": shared.get("code_hash") or shared["trial"].get("code_hash"),
            "require_artifacts": shared.get("require_artifacts"),
            "check_files": shared.get("check_files"),
            "require_new_seed_fallback": bool(shared.get("require_new_seed_fallback", False)),
        }

    def exec(self, prep_res: dict) -> dict:
        return verifier.evaluate_reflection_step(
            prep_res["trial"],
            prep_res["attempt"],
            prep_res["result"],
            spec=prep_res["spec"],
            split=prep_res["split"],
            trials=prep_res["trials"],
            budget_info=prep_res["budget_info"],
            stop_requested=prep_res["stop_requested"],
            paging_share=prep_res["paging_share"],
            checkpoint_reader=prep_res["checkpoint_reader"],
            counters=prep_res["counters"],
            code_hash=prep_res["code_hash"],
            require_artifacts=prep_res["require_artifacts"],
            check_files=prep_res["check_files"],
            require_new_seed_fallback=prep_res["require_new_seed_fallback"],
        )

    def post(self, shared: dict, prep_res: dict, exec_res: dict) -> str:
        shared["reflection"] = exec_res
        shared["verdict"] = exec_res["verdict"]
        shared["counters"] = dict(exec_res["counters"])
        shared["trial"]["counters"] = dict(exec_res["counters"])
        shared.setdefault("history", []).append({
            "round": exec_res["counters"]["judgment_rounds"],
            "attempt": shared["attempt"].get("attempt"),
            "action": exec_res["action"],
            "decision": exec_res["decision"],
            "verdict": exec_res["verdict"],
            "inference": exec_res["inference"],
            "unknowns": exec_res["unknowns"],
            "stop": exec_res["stop"],
            "rollback_target": exec_res["rollback_target"],
            "oom_delta": exec_res["oom_delta"],
            "counters": dict(exec_res["counters"]),
        })
        return exec_res["action"]


class RollbackNode(Node):
    """Materializes rollback/retry/OOM-derive/verified-config-fallback actions onto the shared record."""

    name = "rollback"
    declared_actions = (
        "spawn_rollback_attempt",
        "spawn_retry_attempt",
        "spawn_oom_trial",
        "record_fallback",
        "no_recovery",
    )

    def prep(self, shared: dict) -> dict:
        return {
            "trial": shared["trial"],
            "attempt": shared["attempt"],
            "reflection": shared["reflection"],
        }

    def exec(self, prep_res: dict) -> dict:
        reflection = prep_res["reflection"]
        action = reflection["action"]
        trial = prep_res["trial"]
        attempt = prep_res["attempt"]

        if action == "rollback_resume" and reflection.get("rollback_target"):
            rt = reflection["rollback_target"]
            plan_obj = rt.get("plan") or {
                "resume_state": rt["resume_state"],
                "lr": (reflection.get("next_attempt") or {}).get("overrides", {}).get("lr"),
                "from_step": rt["target_step"],
                "from_attempt": rt["target_attempt"],
                "lr_before": (rt.get("param_changes") or {}).get("lr", {}).get("before"),
                "kind": (attempt.get("failure") or {}).get("kind"),
                "reason": rt.get("reason"),
            }
            return {
                "emit": "spawn_rollback_attempt",
                "rollback_record": {**plan_obj, "failed_attempt": attempt.get("attempt")},
                "next_attempt": reflection.get("next_attempt"),
                "recovery_step": plan_obj.get("from_step"),
                "effective_lr": plan_obj.get("lr"),
            }
        if action == "retry_infra" and reflection.get("next_attempt"):
            return {
                "emit": "spawn_retry_attempt",
                "next_attempt": reflection["next_attempt"],
                "parent_trial_id": trial.get("trial_id"),
                "reason": reflection["decision"]["reason"],
            }
        if action == "derive_oom" and reflection.get("oom_delta"):
            delta = reflection["oom_delta"]
            derived_params = {**effective_params(trial), **delta}
            return {
                "emit": "spawn_oom_trial",
                "derived_trial_proposal": {
                    "parent_trial_id": trial.get("trial_id"),
                    "delta": delta,
                    "params": derived_params,
                    "reason": reflection["decision"]["reason"],
                },
            }
        if action == "fallback_verified_config" and reflection.get("rollback_target"):
            return {
                "emit": "record_fallback",
                "fallback": reflection["rollback_target"],
            }
        return {"emit": "no_recovery"}

    def post(self, shared: dict, prep_res: dict, exec_res: dict) -> str:
        shared["recovery"] = exec_res
        if exec_res["emit"] == "spawn_rollback_attempt":
            rb_rec = exec_res["rollback_record"]
            existing = shared["trial"].setdefault("rollbacks", [])
            if not any(r.get("failed_attempt") == rb_rec.get("failed_attempt") for r in existing):
                existing.append(rb_rec)
            shared["pending_next_attempt"] = exec_res["next_attempt"]
        elif exec_res["emit"] == "spawn_retry_attempt":
            shared["pending_next_attempt"] = exec_res["next_attempt"]
        elif exec_res["emit"] == "spawn_oom_trial":
            shared["derived_trial_proposal"] = exec_res["derived_trial_proposal"]
        elif exec_res["emit"] == "record_fallback":
            shared["verified_config_fallback"] = exec_res["fallback"]
        return exec_res["emit"]


def build_reflection_flow() -> Flow:
    """Build a fresh PocketFlow graph with every action wired to a successor Node or TerminalState."""
    monitor = MonitorNode()
    verifier_node = VerifierNode()
    critic = CriticNode()
    rollback_node = RollbackNode()

    t_done = TerminalState("done")
    t_early_stop = TerminalState("early_stop")
    t_cancelled = TerminalState("cancelled")
    t_failed = TerminalState("failed")
    t_budget = TerminalState("budget_exhausted")
    t_max_rounds = TerminalState("max_rounds_reached")
    t_await_rollback = TerminalState("await_rollback_attempt")
    t_await_retry = TerminalState("await_retry_attempt")
    t_oom_derived = TerminalState("derived_oom_trial")
    t_fallback = TerminalState("fallback_recorded")

    monitor - "observed" >> verifier_node
    monitor - "missing_attempt" >> t_failed

    verifier_node - "verified_pass" >> critic
    verifier_node - "verified_early_stop" >> critic
    verifier_node - "verified_cancelled" >> critic
    verifier_node - "verified_failed" >> critic
    verifier_node - "verified_invalid" >> critic

    critic - "accept" >> t_done
    critic - "accept_early_stop" >> t_early_stop
    critic - "cancel" >> t_cancelled
    critic - "rollback_resume" >> rollback_node
    critic - "retry_infra" >> rollback_node
    critic - "derive_oom" >> rollback_node
    critic - "fallback_verified_config" >> rollback_node
    critic - "stop_budget_exhausted" >> t_budget
    critic - "stop_max_rounds" >> t_max_rounds
    critic - "fail_terminal" >> t_failed

    rollback_node - "spawn_rollback_attempt" >> t_await_rollback
    rollback_node - "spawn_retry_attempt" >> t_await_retry
    rollback_node - "spawn_oom_trial" >> t_oom_derived
    rollback_node - "record_fallback" >> t_fallback
    rollback_node - "no_recovery" >> t_failed

    flow = Flow(monitor)
    flow.assert_valid_transitions()
    return flow


# ---- Shared-State Persistence & Service Parity Replay ----------------------------------------
def save_shared_state(path: Path, shared: dict) -> Path:
    """Persist only JSON-serializable shared reflection state (no in-memory node/callable handles)."""
    payload = {
        "schema_version": 1,
        "spec": shared.get("spec"),
        "split": shared.get("split"),
        "trial": shared.get("trial"),
        "trials": shared.get("trials") or [],
        "counters": shared.get("counters") or verifier.initial_counters(shared.get("trial")),
        "history": shared.get("history") or [],
        "pending_next_attempt": shared.get("pending_next_attempt"),
        "derived_trial_proposal": shared.get("derived_trial_proposal"),
        "verified_config_fallback": shared.get("verified_config_fallback"),
        "last_terminal_state": shared.get("last_terminal_state"),
        "last_trace": shared.get("last_trace") or [],
        "code_hash": shared.get("code_hash"),
        "require_artifacts": shared.get("require_artifacts"),
        "check_files": shared.get("check_files"),
        "require_new_seed_fallback": bool(shared.get("require_new_seed_fallback", False)),
    }
    write_json(path, payload)
    return path


def load_shared_state(path: Path) -> dict:
    """Reload shared reflection state purely from disk so rebuilt nodes resume seamlessly."""
    data = read_json(path)
    if not isinstance(data, dict):
        raise FileNotFoundError(f"Shared state not found or invalid JSON: {path}")
    return data


def _effective_params_for_replay(trial: dict, history: list[dict], attempts: list[dict]) -> dict:
    params = dict(trial.get("params") or {})
    for att in reversed(attempts):
        lr = (att.get("overrides") or {}).get("lr")
        if lr is not None:
            params["lr"] = float(lr)
            return params
    for entry in reversed(history):
        rt = entry.get("rollback_target") or {}
        if rt.get("mode") == "training_state_rollback":
            after_lr = ((rt.get("param_changes") or {}).get("lr") or {}).get("after")
            if after_lr is not None:
                params["lr"] = float(after_lr)
                return params
    return params


def replay_attempts_with_pocketflow(
    *,
    trial: dict,
    attempts: list[dict],
    spec: dict,
    split: dict,
    results_by_attempt: dict[int, dict | None] | None = None,
    trials: list[dict] | None = None,
    budget_info: dict | None = None,
    stop_requested: bool = False,
    paging_shares: dict[int, float | None] | None = None,
    checkpoint_reader: Callable | None = None,
    state_file: Path | None = None,
    rebuild_between_rounds: bool = True,
    require_artifacts: bool | None = None,
    check_files: bool | None = None,
    require_new_seed_fallback: bool = False,
) -> dict:
    """Replay a trial's sequence of attempts through PocketFlow nodes.

    When ``rebuild_between_rounds=True`` and ``state_file`` is provided, every round builds a brand-new
    ``Flow`` and reloads all state purely from ``state_file`` on disk, proving stateless node recovery.
    """
    trial_copy = copy.deepcopy(trial)
    # Start without pre-populated rollbacks/counters so the flow derives them from scratch.
    trial_copy["rollbacks"] = []
    trial_copy["counters"] = {"judgment_rounds": 0, "judgment_round": 0, "infra_retries": 0, "recovery_attempts": 0}
    trial_copy["attempts"] = []

    shared: dict = {
        "spec": copy.deepcopy(spec),
        "split": copy.deepcopy(split),
        "trial": trial_copy,
        "trials": copy.deepcopy(trials or []),
        "counters": dict(trial_copy["counters"]),
        "history": [],
        "code_hash": trial.get("code_hash"),
        "require_artifacts": require_artifacts,
        "check_files": check_files,
        "require_new_seed_fallback": require_new_seed_fallback,
    }
    if state_file is not None:
        save_shared_state(state_file, shared)

    flow = build_reflection_flow()
    processed_attempts: list[dict] = []
    round_records: list[dict] = []
    final_metrics: dict = {}
    final_verdict: dict | None = None

    for idx, raw_attempt in enumerate(attempts):
        if idx > 0 and rebuild_between_rounds:
            flow = build_reflection_flow()
            if state_file is not None:
                shared = load_shared_state(state_file)
        attempt_copy = copy.deepcopy(raw_attempt)
        att_no = int(attempt_copy.get("attempt", idx + 1))
        shared["trial"].setdefault("attempts", []).append(attempt_copy)
        processed_attempts.append(attempt_copy)
        shared["attempt"] = attempt_copy
        shared["result"] = None if results_by_attempt is None else copy.deepcopy(results_by_attempt.get(att_no))
        shared["budget_info"] = budget_info
        shared["stop_requested"] = stop_requested
        shared["paging_share"] = None if paging_shares is None else paging_shares.get(att_no)
        shared["checkpoint_reader"] = checkpoint_reader
        shared.pop("pending_next_attempt", None)

        run_out = flow.run_round(shared)
        if state_file is not None:
            save_shared_state(state_file, shared)

        reflection = shared["reflection"]
        res = shared.get("result") or {}
        final_metrics = dict(res.get("metrics") or {})
        final_verdict = reflection["verdict"]
        round_records.append({
            "round": reflection["counters"]["judgment_rounds"],
            "attempt": att_no,
            "action": reflection["action"],
            "decision": reflection["decision"]["verdict"],
            "verdict_status": reflection["verdict"]["status"],
            "ranking_eligible": reflection["verdict"]["ranking_eligible"],
            "terminal_state": run_out["terminal_state"],
            "trace": run_out["trace"],
            "rollback_target": reflection.get("rollback_target"),
            "oom_delta": reflection.get("oom_delta"),
            "unknowns": reflection.get("unknowns") or [],
            "counters": dict(reflection["counters"]),
            "inference": reflection["inference"],
        })
        # Stop processing further attempts if the flow reached a true terminal state (not awaiting retry/rollback).
        if run_out["terminal_state"] not in ("await_rollback_attempt", "await_retry_attempt"):
            break

    recovery_steps = [
        (r["rollback_target"] or {}).get("target_step")
        for r in round_records
        if (r.get("rollback_target") or {}).get("mode") == "training_state_rollback"
    ]
    anomaly_starts = [
        (r.get("inference") or {}).get("anomaly_start_step")
        for r in round_records
        if (r.get("inference") or {}).get("anomaly_start_step") is not None
    ]
    return {
        "decision_sequence": [
            {
                "round": r["round"],
                "attempt": r["attempt"],
                "action": r["action"],
                "decision": r["decision"],
                "verdict_status": r["verdict_status"],
                "ranking_eligible": r["ranking_eligible"],
            }
            for r in round_records
        ],
        "recovery_step": recovery_steps[-1] if recovery_steps else None,
        "recovery_steps": recovery_steps,
        "anomaly_start_step": anomaly_starts[0] if anomaly_starts else None,
        "effective_params": _effective_params_for_replay(trial, shared["history"], processed_attempts),
        "final_metrics": final_metrics,
        "final_verdict": final_verdict,
        "counters": dict(shared["counters"]),
        "rounds": round_records,
        "derived_trial_proposal": shared.get("derived_trial_proposal"),
        "verified_config_fallback": shared.get("verified_config_fallback"),
        "rebuilt_between_rounds": bool(rebuild_between_rounds and len(round_records) > 1),
    }


def summarize_service_trial_for_parity(trial: dict, attempt_verdicts: list[dict] | None = None) -> dict:
    """Extract canonical comparison fields from a trial executed by ``AutoPilotService`` for parity assertions."""
    verdicts = list(attempt_verdicts or [])
    if not verdicts:
        for att in trial.get("attempts") or []:
            if att.get("run_dir"):
                rec = read_json(Path(att["run_dir"]) / "attempt_verdict.json")
                if rec:
                    verdicts.append(rec)
    seq = []
    recovery_steps = []
    anomaly_starts = []
    for idx, rec in enumerate(verdicts, start=1):
        dec = rec.get("decision") or {}
        ver = rec.get("verification") or {}
        inf = rec.get("inference") or {}
        rt = rec.get("rollback_target") or {}
        seq.append({
            "round": rec.get("judgment_round", idx),
            "attempt": rec.get("attempt", idx),
            "action": dec.get("action"),
            "decision": dec.get("verdict"),
            "verdict_status": ver.get("status"),
            "ranking_eligible": ver.get("ranking_eligible"),
        })
        if rt.get("mode") == "training_state_rollback" and rt.get("target_step") is not None:
            recovery_steps.append(rt["target_step"])
        if inf.get("anomaly_start_step") is not None:
            anomaly_starts.append(inf["anomaly_start_step"])
    if not recovery_steps and trial.get("rollbacks"):
        recovery_steps = [rb.get("from_step") for rb in trial["rollbacks"] if rb.get("from_step") is not None]
    final_metrics = dict(((trial.get("result") or {}).get("metrics")) or {})
    return {
        "decision_sequence": seq,
        "recovery_step": recovery_steps[-1] if recovery_steps else None,
        "recovery_steps": recovery_steps,
        "anomaly_start_step": anomaly_starts[0] if anomaly_starts else None,
        "effective_params": effective_params(trial),
        "final_metrics": final_metrics,
        "final_verdict": trial.get("verdict"),
        "counters": dict(trial.get("counters") or verifier.initial_counters(trial)),
    }
