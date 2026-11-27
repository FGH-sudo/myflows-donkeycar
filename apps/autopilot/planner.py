"""Planner (spec §6.1): phase management, controlled ablation protocols, and proposal merging.

Legacy phases: baseline (manual baseline × seeds) → explore (≤ N grid candidates, until 70 % of the budget) →
exploit (specialist / LLM refinements backed by evidence) → confirm (top 1–2 rerun with fresh seeds, paired
with the baseline on the same seeds) → done.

Controlled ablation mode (``experiment.controlled=True``):
- Separates search budget (``search_trial_budget`` / ``search_seconds_budget``) and reserved confirm budget
  (``confirm_trial_budget`` / ``confirm_seconds_budget``), preventing the legacy 70 % cutoff from shortening search.
- Skips ``exploit`` so neither arm silently alters throughput knobs or adds extra adaptive trials.
- Supports Experiment A (frozen candidate pool vs Finding/rule-guided pool reordering with full reorder audit log)
  and Experiment B (TPE vs RandomSearch with identical ``shared_warm_start`` and log-uniform LR × discrete batch).
- When no search candidate beats the manual baseline mean, recommends the manual baseline and measures/reuses
  its values on ``confirm_seeds`` so paired cross-arm comparison is always complete.
"""

from __future__ import annotations

import hashlib
import json

from .agents.base import Proposal
from .evidence import effective_params
from .scheduler import reproduction_key, search_budget_status
from .spec import TRANSFER_DEFAULTS, baseline_params, is_controlled
from .strategies.candidate_list import CandidateList, select_next_from_pool
from .strategies.random_search import RandomSearchStrategy
from .strategies.rule_refine import RuleRefine
from .strategies.tpe import rejected_proposals

EXPLORE_BUDGET_SHARE = 0.7
PHASES = ("baseline", "explore", "exploit", "confirm", "reproduction", "done")


def proposal_key(phase: str, params: dict) -> str:
    return hashlib.sha256(json.dumps([phase, params], sort_keys=True, default=str).encode()).hexdigest()[:16]


def confirm_seeds(spec: dict) -> list[int]:
    """Seeds for confirmation: never the explore seed (the candidate was selected on it), as many as the
    baseline has, reusing the remaining baseline seeds first so the pairing needs few extra baseline runs."""
    if spec["confirm"].get("seeds"):
        return list(spec["confirm"]["seeds"])
    seeds = spec["baseline"]["seeds"]
    count = len(seeds)
    out = [s for s in seeds[1:]]
    nxt = max(seeds) + 1
    while len(out) < count:
        out.append(nxt)
        nxt += 1
    return out[:count]


def screen_seed(spec: dict) -> int:
    """Training seed used during screening/explore (explicit ``experiment.screen_seed`` or first baseline seed)."""
    explicit = (spec.get("experiment") or {}).get("screen_seed")
    if explicit is not None:
        return int(explicit)
    return int(spec["baseline"]["seeds"][0])


class Planner:
    def __init__(self, spec: dict, *, specialists=(), tpe=None, random_search=None, knowledge=None):
        self.spec = spec
        self.specialists = list(specialists)
        self.candidates = CandidateList()
        self.refine = RuleRefine()
        self.knowledge = knowledge
        self.tpe = tpe
        self.random_search = random_search
        if spec["strategy"]["name"] == "random_search" and self.random_search is None:
            self.random_search = RandomSearchStrategy(spec, knowledge=knowledge)

    # ---- helpers ------------------------------------------------------------------------
    def base_params(self, ev, seed: int) -> dict:
        params = baseline_params(self.spec, seed)
        if not is_controlled(self.spec):
            params.update(ev.state.get("adopted") or {})
        return params

    def _new(self, ev, proposals: list[Proposal]) -> list[Proposal]:
        proposed = ev.state.setdefault("proposed", [])
        out = []
        for p in proposals:
            key = proposal_key(p.phase, p.params)
            if key in proposed:
                continue
            proposed.append(key)
            out.append(p)
        return out

    @staticmethod
    def _open(ev, phase: str) -> list[dict]:
        return [t for t in ev.trials if t.get("phase") == phase and t.get("status") in ("queued", "running")]

    def _phase(self, ev, phase: str, note: str | None = None) -> None:
        ev.state["phase"] = phase
        ev.state.setdefault("phase_log", []).append({"phase": phase, "note": note})

    def _after_explore_phase(self) -> str:
        return "confirm" if is_controlled(self.spec) else "exploit"

    def _search_limit(self) -> int:
        explicit = (self.spec.get("budget") or {}).get("search_trial_budget")
        if explicit is not None:
            return int(explicit)
        return int(self.spec["strategy"]["max_candidates"])

    # ---- main entry -----------------------------------------------------------------------
    def next(self, ev, findings: list) -> list[Proposal]:
        """Proposals for the current phase (new ones only); advances the phase when it is finished."""
        for _ in range(len(PHASES)):
            phase = ev.state.get("phase", "baseline")
            handler = getattr(self, f"_{phase}", None)
            if handler is None:
                return []
            proposals = handler(ev, findings)
            if phase == "reproduction" and proposals:
                # The scheduler deduplicates by (source trial, repeat index) on disk.
                return proposals
            if proposals or ev.state.get("phase") == phase:
                return self._new(ev, proposals)
        return []

    def _baseline(self, ev, findings) -> list[Proposal]:
        seeds = self.spec["baseline"]["seeds"]
        have = {t["params"].get("seed") for t in ev.baseline()}
        proposed = ev.state.get("proposed", [])
        missing = [s for s in seeds if s not in have
                   and proposal_key("baseline", baseline_params(self.spec, s)) not in proposed]
        if missing:
            return [Proposal(delta={}, params=baseline_params(self.spec, s), phase="baseline", strategy="baseline",
                             agent="planner", rationale=f"人工基线（lr={self.spec['baseline']['lr']:g}、batch="
                             f"{self.spec['baseline']['batch']}、num_workers={self.spec['baseline']['num_workers']}）"
                             f" seed {s}", expected="基线与噪声水平") for s in missing]
        if self._open(ev, "baseline") or any(t.get("status") == "pending_confirmation" for t in ev.baseline()):
            return []
        if not ev.valid("baseline"):
            ev.state["stop_reason"] = "人工基线没有有效结果，campaign 无法比较"
            self._phase(ev, "done", ev.state["stop_reason"])
            return []
        self._phase(ev, "explore", "基线完成")
        return []

    def _explore(self, ev, findings) -> list[Proposal]:
        exhausted, why = search_budget_status(self.spec, ev.trials, state=ev.state)
        if exhausted:
            if self._open(ev, "explore"):
                return []
            self._phase(ev, self._after_explore_phase(), why)
            return []

        seed = screen_seed(self.spec)
        tried = [t["params"] for t in ev.trials if t.get("phase") in ("baseline", "explore")]
        base = baseline_params(self.spec, seed)
        controlled = is_controlled(self.spec)
        exp = self.spec.get("experiment") or {}
        search_limit = self._search_limit()

        initial = None
        if not controlled:
            prior = next((f for f in findings if f.kind == "transfer_prior" and f.data.get("candidate")), None)
            if prior:
                delta = dict(prior.data["candidate"])
                for key in ("lr", "batch"):
                    choices = self.spec["space"][key]
                    delta[key] = min(choices, key=lambda v: abs(v - base[key]))
                candidate = {**self.base_params(ev, seed), **delta}
                if (not any(all(p.get(k, self.spec["fixed"].get(k, TRANSFER_DEFAULTS.get(k))) == v
                                for k, v in delta.items()) for p in [base, *tried])
                        and proposal_key("explore", candidate) not in ev.state.get("proposed", [])):
                    initial = Proposal(delta=delta, params=candidate, strategy="transfer_prior", agent="transfer",
                                       phase="explore", base_trial=prior.trial_id, finding_ids=[prior.id],
                                       rationale=prior.message, expected=f"配对验证 {ev.metric}")

        strategy_name = self.spec["strategy"]["name"]

        # Sequential TPE
        if strategy_name == "tpe" and self.tpe is not None:
            if self._open(ev, "explore"):
                return []
            done = [t for t in ev.trials if t.get("phase") == "explore" and t.get("status") in ("done", "skipped", "cancelled")]
            refused = sum(
                1 for item in rejected_proposals(ev.state)
                if item.get("phase", "explore") == "explore" and item.get("strategy", "tpe") == "tpe"
            )
            if len(done) + refused >= search_limit:
                self._phase(ev, self._after_explore_phase(),
                            "TPE 候选用完" + (f"（其中 {refused} 个被预检拒绝）" if refused else ""))
                return []
            if initial and not done:
                return [initial]
            proposal = self.tpe.ask(ev)
            if proposal is None:
                self._phase(ev, self._after_explore_phase(), "TPE 没有新的候选")
                return []
            proposal.params = {**self.base_params(ev, seed), **proposal.delta}
            return [proposal]

        # Sequential Random Search baseline
        if strategy_name == "random_search" and self.random_search is not None:
            if self._open(ev, "explore"):
                return []
            done = [t for t in ev.trials if t.get("phase") == "explore" and t.get("status") in ("done", "skipped", "cancelled")]
            refused = sum(
                1 for item in rejected_proposals(ev.state)
                if item.get("phase", "explore") == "explore"
            )
            if len(done) + refused >= search_limit:
                self._phase(ev, self._after_explore_phase(),
                            "随机搜索候选用完" + (f"（其中 {refused} 个被预检拒绝）" if refused else ""))
                return []
            proposal = self.random_search.ask(ev)
            if proposal is None:
                self._phase(ev, self._after_explore_phase(), "随机搜索没有新的候选")
                return []
            proposal.params = {**self.base_params(ev, seed), **proposal.delta}
            return [proposal]

        # Experiment A: fixed candidate pool (frozen order control vs Finding/rule-guided reordering treatment)
        pool = exp.get("candidate_pool")
        if pool:
            if self._open(ev, "explore"):
                return []
            done = [t for t in ev.trials if t.get("phase") == "explore" and t.get("status") in ("done", "skipped", "cancelled")]
            refused = sum(
                1 for item in rejected_proposals(ev.state)
                if item.get("phase", "explore") == "explore"
            )
            if len(done) + refused >= search_limit:
                self._phase(ev, self._after_explore_phase(),
                            "候选池搜索名额用完" + (f"（其中 {refused} 个被预检拒绝）" if refused else ""))
                return []
            feedback_on = bool(exp.get("feedback_reordering"))
            proposal, audit = select_next_from_pool(ev, findings, pool=pool, feedback_reordering=feedback_on)
            if proposal is None:
                self._phase(ev, self._after_explore_phase(), "候选池已全部运行")
                return []
            proposal.params = {**self.base_params(ev, seed), **proposal.delta}
            if feedback_on and audit is not None:
                reorders = ev.state.setdefault("feedback_reorders", [])
                if not reorders or reorders[-1].get("step_index") != audit["step_index"]:
                    reorders.append(audit)
            return [proposal]

        # Legacy candidate_list (stratified batch enqueue)
        if not ev.state.get("explore_proposed"):
            ev.state["explore_proposed"] = True
            exclude = [base] + tried
            if initial:
                exclude.append(initial.params)
            proposals = self.candidates.proposals(self.spec, exclude=exclude, reserved=int(initial is not None))
            for p in proposals:
                p.params = {**self.base_params(ev, seed), **p.delta}
            if initial:
                proposals.insert(0, initial)
            if proposals:
                return proposals
        if self._open(ev, "explore"):
            return []
        self._phase(ev, self._after_explore_phase(), "候选已全部运行")
        return []

    def _exploit(self, ev, findings) -> list[Proposal]:
        if is_controlled(self.spec):
            self._phase(ev, "confirm", "对照模式关闭利用阶段规则修改，直接进入确认")
            return []
        self.refine.evaluate(ev)
        proposals = []
        for specialist in self.specialists:
            ok, _why = specialist.available(ev)
            if ok:
                proposals += specialist.propose([f for f in findings if f.agent == specialist.name], ev)
        proposals = [self.refine.materialize(p, ev) for p in proposals]
        proposals = [p for p in proposals if p is not None]
        fresh = [p for p in proposals if proposal_key(p.phase, p.params) not in ev.state.get("proposed", [])]
        if fresh:
            return fresh
        if self._open(ev, "exploit") or self._open(ev, "explore"):
            return []
        self._phase(ev, "confirm", "没有新的、有证据支撑的建议")
        return []

    def _confirm(self, ev, findings) -> list[Proposal]:
        if not is_controlled(self.spec):
            self.refine.evaluate(ev)
        plan = ev.state.get("confirm_plan")
        if plan is None:
            plan = self._confirm_plan(ev)
            ev.state["confirm_plan"] = plan
            proposals = []
            for item in plan["candidates"]:
                for seed in plan["seeds"]:
                    params = {**item["params"], "seed": seed}
                    proposals.append(Proposal(delta={"seed": seed}, params=params, phase="confirm",
                                              strategy="confirm", agent="planner", base_trial=item["trial_id"],
                                              rationale=f"确认 {item['trial_id']}（排名 {item['rank']}）：换新 seed {seed} 独立重跑",
                                              expected="与基线同 seed 配对比较"))
            # Run missing manual baseline trials on confirm_seeds whenever either:
            # (a) we have non-baseline candidates to compare against baseline, OR
            # (b) controlled mode recommended the manual baseline itself (reusing already measured confirm seeds).
            need_baseline_confirm = bool(plan["candidates"]) or bool(plan.get("recommended_is_baseline"))
            if need_baseline_confirm:
                for seed in plan["seeds"]:
                    if not any(t["params"].get("seed") == seed and ev.is_baseline(t) and
                               (t.get("verdict") or {}).get("status") == "valid" for t in ev.trials):
                        proposals.append(Proposal(delta={"seed": seed}, params=baseline_params(self.spec, seed),
                                                  phase="confirm", strategy="confirm", agent="planner",
                                                  rationale=f"人工基线补跑 seed {seed}，与确认运行配对",
                                                  expected="配对差值"))
            if proposals:
                return proposals
        if self._open(ev, "confirm"):
            return []
        done_note = "确认完成" if (plan["candidates"] or plan.get("recommended_is_baseline")) else plan.get("note")
        repeats = (self.spec.get("experiment") or {}).get("reproduction_repeats", 0)
        self._phase(ev, "reproduction" if repeats else "done", done_note)
        return []

    def _reproduction(self, ev, findings) -> list[Proposal]:
        if self._open(ev, "reproduction"):
            return []
        from .reporter import confirmation, confirmation_trials

        confirmed = confirmation(ev)
        recommendation = confirmed["recommended"]
        references = list(confirmation_trials(ev, recommendation, confirmed["seeds"]).values())
        if recommendation["is_baseline"]:
            references.extend(t for t in ev.valid("baseline") if ev.is_baseline(t))
        else:
            references.extend(t for t in ev.valid() if t["trial_id"] == recommendation["trial_id"])
        source = next((t for t in references if not t.get("rollbacks")), references[0] if references else None)
        rejected = ev.state.get("reproduction_rejections") or {}
        if source:
            repeats = self.spec["experiment"]["reproduction_repeats"]
            for p in self.reproduction_proposals(ev, [source], repeats=repeats):
                if reproduction_key(source["trial_id"], p.repeat_index) not in rejected:
                    return [p]
        self._phase(ev, "done", "复测阶段结束" if source else "推荐配置没有有效训练记录")
        return []

    def _done(self, ev, findings) -> list[Proposal]:
        return []

    # ---- confirmation plan -------------------------------------------------------------
    def _confirm_plan(self, ev) -> dict:
        seeds = confirm_seeds(self.spec)
        controlled = is_controlled(self.spec)
        top_k = int(self.spec["confirm"]["top_k"])
        baseline_values = [ev.objective(t) for t in ev.valid("baseline") if ev.is_baseline(t)]
        reference = (sum(baseline_values) / len(baseline_values)) if baseline_values else None
        candidates, seen = [], set()
        for rank, trial in enumerate(ev.ranked(), start=1):
            if trial.get("phase") == "confirm" or ev.is_baseline(trial):
                continue
            key = ev.accuracy_key(trial)
            if key in seen:
                continue
            seen.add(key)
            value = ev.objective(trial)
            better = reference is None or (value < reference if ev.minimize else value > reference)
            if not better:
                continue
            params = {k: v for k, v in effective_params(trial).items() if k != "seed"}
            if not controlled:
                params.update(ev.state.get("adopted") or {})
            candidates.append({"trial_id": trial["trial_id"], "rank": rank, "value": value, "params": params})
        # Fit the confirmation into the remaining trial budget: top-2 only when both fit.
        started = sum(1 for t in ev.trials if t.get("attempts"))
        remaining = self.spec["budget"]["max_trials"] - started
        have_baseline = {t["params"].get("seed") for t in ev.trials if ev.is_baseline(t)
                         and (t.get("verdict") or {}).get("status") == "valid"}
        extra_baseline = sum(1 for s in seeds if s not in have_baseline)
        chosen = []
        for item in candidates[:top_k]:
            need = len(seeds) * (len(chosen) + 1) + extra_baseline
            if need <= remaining or not chosen:
                chosen.append(item)

        recommended_is_baseline = False
        recommended_params = None
        note = None
        if not candidates:
            if controlled:
                recommended_is_baseline = True
                recommended_params = {k: v for k, v in baseline_params(self.spec, seeds[0]).items() if k != "seed"}
                if extra_baseline > remaining:
                    note = (f"没有候选在筛选中优于人工基线均值，推荐人工基线；但剩余 trial 预算 {remaining} "
                            f"不足以补齐 {extra_baseline} 个确认 seed")
                else:
                    note = "没有候选在筛选中优于人工基线均值：最终推荐人工基线，并采用其在确认 seed 上的实测值"
            else:
                note = "没有候选在筛选中优于人工基线均值：人工基线未被超越，不需要确认"
        elif chosen:
            recommended_params = dict(chosen[0]["params"])
            if len(seeds) + extra_baseline > remaining:
                note = f"剩余 trial 预算 {remaining} 不足以完整确认（需要 {len(seeds) + extra_baseline}），报告中标注为未确认"

        return {
            "seeds": seeds,
            "candidates": chosen,
            "note": note,
            "reference": reference,
            "recommended_is_baseline": recommended_is_baseline,
            "recommended_params": recommended_params,
        }

    # ---- optional same-config same-seed reproduction proposals -------------------------
    def reproduction_proposals(self, ev, source_trials: list[dict], *, repeats: int = 1) -> list[Proposal]:
        """Build reproduction proposals carrying ``source_trial_id`` and ``repeat_index``."""
        out: list[Proposal] = []
        existing = {
            (
                t.get("source_trial_id") or (t.get("origin") or {}).get("source_trial_id"),
                t.get("repeat_index") or (t.get("origin") or {}).get("repeat_index"),
            )
            for t in ev.trials
        }
        for trial in source_trials:
            tid = trial["trial_id"]
            params = dict(trial["params"])
            for repeat_index in range(1, int(repeats) + 1):
                if (tid, repeat_index) in existing:
                    continue
                out.append(Proposal(
                    delta={},
                    params=params,
                    phase="reproduction",
                    strategy="reproduction",
                    agent="verifier",
                    base_trial=tid,
                    kind="reproduction",
                    repeat_index=repeat_index,
                    rationale=f"同配置同 seed 复现核验 {tid}（第 {repeat_index} 次，{reproduction_key(tid, repeat_index)}）",
                    expected="与原 trial 指标在预定容差内一致",
                ))
        return out
