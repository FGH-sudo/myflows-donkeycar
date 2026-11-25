"""CandidateList: stratified grid sampling and Experiment A fixed-pool feedback reordering."""

from __future__ import annotations

import itertools
import math
import random
import statistics
import time

from ..agents.base import Proposal
from ..evidence import effective_params
from ..spec import ACCURACY_KEYS, TRANSFER_DEFAULTS, TRANSFER_KEYS, baseline_params, grid
from .tpe import _accuracy_view, rejected_proposals

# Maximum log10(lr) distance for the accuracy-neighborhood feedback rule (≈1.78× in LR).
FEEDBACK_LR_NEIGHBORHOOD_LOG10 = 0.25


def stratified(space: dict, count: int, seed: int, exclude: list[dict] | None = None) -> list[dict]:
    """Pick ``count`` grid points so that every value of every key is covered as evenly as possible.

    Greedy: each pick takes the remaining point whose values have been used least; ties follow a shuffle
    seeded by ``seed``, so the sample is reproducible.
    """
    keys = [k for k in (*ACCURACY_KEYS, *TRANSFER_KEYS) if k in space]
    excluded = [{k: e.get(k, TRANSFER_DEFAULTS.get(k)) for k in keys} for e in exclude or []]
    remaining = [p for p in grid(space, keys) if p not in excluded]
    rng = random.Random(seed)
    rng.shuffle(remaining)
    count = min(count, len(remaining))
    if count <= 0:
        return []
    if math.comb(len(remaining), count) <= 20000:
        # Small grids: the most balanced subset (spread of per-value counts, summed over keys); ties keep the
        # seeded shuffle order.
        def imbalance(subset):
            total = 0
            for k in keys:
                available = [v for v in space[k] if any(p[k] == v for p in remaining)]
                counts = [sum(1 for p in subset if p[k] == v) for v in available]
                total += max(counts) - min(counts)
            return total

        best = min(itertools.combinations(range(len(remaining)), count),
                   key=lambda idx: imbalance([remaining[i] for i in idx]))
        return [remaining[i] for i in best]
    used = {k: {} for k in keys}
    picked = []
    while remaining and len(picked) < count:
        point = min(remaining, key=lambda p: sum(used[k].get(p[k], 0) for k in keys))
        remaining.remove(point)
        picked.append(point)
        for k in keys:
            used[k][point[k]] = used[k].get(point[k], 0) + 1
    return picked


def _finding_attr(finding, key: str, default=None):
    if isinstance(finding, dict):
        return finding.get(key, default)
    return getattr(finding, key, default)


def _format_point(point: dict) -> str:
    return "、".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in sorted(point.items()))


def _trial_evidence_ref(trial: dict, metric: str, value=None) -> dict:
    attempts = trial.get("attempts") or []
    run_dir = attempts[-1].get("run_dir", "") if attempts else ""
    ref = {"trial_id": trial["trial_id"], "file": f"{run_dir}/result.json" if run_dir else "result.json",
           "metric": metric}
    if value is not None:
        ref["value"] = value
    return ref


def select_next_from_pool(
    ev,
    findings: list,
    *,
    pool: list[dict],
    feedback_reordering: bool = False,
) -> tuple[Proposal | None, dict | None]:
    """Select the next unrun candidate from a frozen pool (Experiment A: feedback ablation).

    - ``feedback_reordering=False`` (Control): strictly returns the next unrun item in the frozen initial order.
    - ``feedback_reordering=True`` (Treatment): evaluates accumulated ``Finding``s and completed-trial verdicts
      against deterministic rules to prioritize an unrun config from the same pool, falling back to the next
      item in the frozen order when no rule matches. Every decision returns a structured audit record detailing
      whether the order actually changed and its exact evidence basis.
    """
    spec = ev.spec
    screen_seed = (spec.get("experiment") or {}).get("screen_seed")
    if screen_seed is None:
        screen_seed = spec["baseline"]["seeds"][0]

    rejected = rejected_proposals(ev.state)
    tried = {_accuracy_view(t.get("params") or {}) for t in ev.trials}
    tried.update(_accuracy_view(effective_params(t)) for t in ev.trials)
    tried.add(_accuracy_view(baseline_params(spec, int(screen_seed))))
    tried.update(_accuracy_view(item.get("params") or {}) for item in rejected)

    remaining: list[tuple[int, dict]] = []
    for idx, item in enumerate(pool):
        point = dict(item)
        if _accuracy_view(point) not in tried:
            remaining.append((idx, point))
    if not remaining:
        return None, None

    orig_idx, orig_point = remaining[0]
    explore_done_or_queued = sum(1 for t in ev.trials if t.get("phase") == "explore")
    step_index = explore_done_or_queued + len(rejected) + 1

    chosen_idx, chosen_point = orig_idx, orig_point
    rule = "frozen_order"
    finding_ids: list[str] = []
    evidence_refs: list[dict] = []
    reason = f"对照组：按冻结初始顺序选取池内第 {orig_idx + 1}/{len(pool)} 项（{_format_point(orig_point)}）"

    if feedback_reordering:
        all_findings = list(findings or [])
        # Also include stored state findings if not passed explicitly.
        seen_fids = {_finding_attr(f, "id") for f in all_findings}
        for fid, fdict in (ev.state.get("findings") or {}).items():
            if fid not in seen_fids and not fdict.get("retracted"):
                all_findings.append(fdict)
                seen_fids.add(fid)

        # Gather safety/failure signals from findings and finished trials.
        bad_batches: set[int] = set()
        mem_findings = [
            f for f in all_findings
            if _finding_attr(f, "kind") in ("memory_pressure", "memory_paging")
            and not _finding_attr(f, "retracted")
        ]
        oom_trials = [
            t for t in ev.trials
            if (t.get("verdict") or {}).get("status") == "failed"
            and (t.get("verdict") or {}).get("kind") == "oom"
        ]
        for f in mem_findings:
            b = (_finding_attr(f, "data") or {}).get("batch")
            if b is None and _finding_attr(f, "trial_id"):
                t = next((x for x in ev.trials if x["trial_id"] == _finding_attr(f, "trial_id")), None)
                if t is not None:
                    b = effective_params(t).get("batch")
            if b is not None:
                bad_batches.add(int(b))
        for t in oom_trials:
            if effective_params(t).get("batch") is not None:
                bad_batches.add(int(effective_params(t)["batch"]))

        instab_trials = [
            t for t in ev.trials
            if (t.get("verdict") or {}).get("status") == "failed"
            and (t.get("verdict") or {}).get("kind") in ("nan", "diverged")
            and effective_params(t).get("lr") is not None
        ]
        min_failed_lr = min((float(effective_params(t)["lr"]) for t in instab_trials), default=None)
        min_bad_batch = min(bad_batches) if bad_batches else None

        def _is_safe(pt: dict) -> bool:
            if min_bad_batch is not None and int(pt.get("batch", 1)) >= min_bad_batch:
                return False
            if min_failed_lr is not None and float(pt.get("lr", 0.0)) >= min_failed_lr:
                return False
            return True

        best_valid = ev.best()
        best_explore_trials = [t for t in ev.ranked() if t.get("phase") == "explore" and not ev.is_baseline(t)]
        best_explore = best_explore_trials[0] if best_explore_trials else None

        matched = False

        # Rule 1: Memory pressure / paging / OOM -> prioritize smaller batch within pool.
        if (mem_findings or oom_trials) and min_bad_batch is not None:
            smaller = [(i, pt) for i, pt in remaining if int(pt.get("batch", 1)) < min_bad_batch]
            if min_failed_lr is not None:
                safe_smaller = [(i, pt) for i, pt in smaller if float(pt.get("lr", 0.0)) < min_failed_lr]
                if safe_smaller:
                    smaller = safe_smaller
            if smaller:
                ref_lr = float(effective_params(best_valid)["lr"]) if best_valid else float(spec["baseline"]["lr"])
                target_batch = max(1, min_bad_batch // 2)
                chosen_idx, chosen_point = min(
                    smaller,
                    key=lambda pair: (
                        abs(int(pair[1]["batch"]) - target_batch),
                        abs(math.log10(float(pair[1]["lr"])) - math.log10(ref_lr)),
                        pair[0],
                    ),
                )
                rule = "memory_pressure_smaller_batch"
                finding_ids = [str(_finding_attr(f, "id")) for f in mem_findings if _finding_attr(f, "id")]
                evidence_refs = [e for f in mem_findings for e in (_finding_attr(f, "evidence") or [])]
                for t in oom_trials:
                    evidence_refs.append(_trial_evidence_ref(t, "oom", (t.get("verdict") or {}).get("kind")))
                reason = (
                    f"反馈改序（显存压力/OOM）：batch≥{min_bad_batch} 存在显存风险，"
                    f"优先选择池内更小 batch 候选（{_format_point(chosen_point)}）"
                )
                matched = True

        # Rule 2: Numerical instability (NaN / diverged) -> prioritize lower LR near 0.5× failed LR.
        if not matched and instab_trials and min_failed_lr is not None:
            safer_lr = [(i, pt) for i, pt in remaining if _is_safe(pt) and float(pt["lr"]) < min_failed_lr]
            if safer_lr:
                last_fail = instab_trials[-1]
                target_lr = min_failed_lr * 0.5
                fail_batch = int(effective_params(last_fail).get("batch", spec["baseline"]["batch"]))
                chosen_idx, chosen_point = min(
                    safer_lr,
                    key=lambda pair: (
                        abs(math.log10(float(pair[1]["lr"])) - math.log10(target_lr)),
                        0 if int(pair[1]["batch"]) == fail_batch else 1,
                        pair[0],
                    ),
                )
                rule = "numerical_instability_lower_lr"
                finding_ids = []
                evidence_refs = [
                    _trial_evidence_ref(t, "failure_kind", (t.get("verdict") or {}).get("kind"))
                    for t in instab_trials
                ]
                reason = (
                    f"反馈改序（数值异常）：lr≥{min_failed_lr:g} 出现发散/NaN，"
                    f"优先选择较低 lr 候选（{_format_point(chosen_point)}）"
                )
                matched = True

        # Rule 3: GPU underutilized on current best -> prioritize larger batch & linear-scaled LR.
        if not matched and best_valid is not None:
            under_findings = [
                f for f in all_findings
                if _finding_attr(f, "kind") == "gpu_underutilized"
                and _finding_attr(f, "trial_id") == best_valid["trial_id"]
                and not _finding_attr(f, "retracted")
            ]
            if under_findings:
                bp = effective_params(best_valid)
                b0, lr0 = int(bp.get("batch", 1)), float(bp.get("lr", 1e-3))
                larger = [(i, pt) for i, pt in remaining if _is_safe(pt) and int(pt["batch"]) > b0]
                if larger:
                    chosen_idx, chosen_point = min(
                        larger,
                        key=lambda pair: (
                            abs(int(pair[1]["batch"]) - b0 * 2),
                            abs(math.log10(float(pair[1]["lr"])) - math.log10(lr0 * 2.0)),
                            pair[0],
                        ),
                    )
                    rule = "gpu_underutilized_scale_batch"
                    finding_ids = [str(_finding_attr(f, "id")) for f in under_findings if _finding_attr(f, "id")]
                    evidence_refs = [e for f in under_findings for e in (_finding_attr(f, "evidence") or [])]
                    reason = (
                        f"反馈改序（GPU 利用率偏低）：{best_valid['trial_id']} 触发 gpu_underutilized，"
                        f"优先选择更大 batch 候选（{_format_point(chosen_point)}）"
                    )
                    matched = True

        # Rule 4: Transfer learning freeze-stage guidance (if freeze_stages is in the pool).
        if not matched:
            transfer_findings = [
                f for f in all_findings
                if _finding_attr(f, "kind") in ("transfer_prior", "freeze_comparison")
                and not _finding_attr(f, "retracted")
            ]
            for tf in transfer_findings:
                data = _finding_attr(tf, "data") or {}
                targets = []
                if data.get("candidate") and "freeze_stages" in data["candidate"]:
                    targets.append(int(data["candidate"]["freeze_stages"]))
                if data.get("neighbours"):
                    targets.extend(int(v) for v in data["neighbours"])
                for tgt in targets:
                    cands = [(i, pt) for i, pt in remaining if _is_safe(pt) and pt.get("freeze_stages") == tgt]
                    if cands:
                        chosen_idx, chosen_point = cands[0]
                        rule = f"transfer_{_finding_attr(tf, 'kind')}"
                        finding_ids = [str(_finding_attr(tf, "id"))] if _finding_attr(tf, "id") else []
                        evidence_refs = list(_finding_attr(tf, "evidence") or [])
                        reason = (
                            f"反馈改序（迁移学习建议）：按 {_finding_attr(tf, 'kind')} 优先选择 "
                            f"freeze_stages={tgt}（{_format_point(chosen_point)}）"
                        )
                        matched = True
                        break
                if matched:
                    break

        # Rule 5: Accuracy neighborhood feedback from completed explore trials + baseline noise reference.
        if not matched and best_explore is not None:
            baseline_vals = [ev.objective(t) for t in ev.valid("baseline") if ev.is_baseline(t)]
            baseline_mean = statistics.fmean(baseline_vals) if baseline_vals else None
            best_val = ev.objective(best_explore)
            explore_vals = [ev.objective(t) for t in best_explore_trials]
            beats_baseline = (
                baseline_mean is not None
                and best_val is not None
                and (best_val < baseline_mean if ev.minimize else best_val > baseline_mean)
            )
            beats_median = (
                len(explore_vals) >= 2
                and best_val is not None
                and (best_val < statistics.median(explore_vals) if ev.minimize else best_val > statistics.median(explore_vals))
            )
            if beats_baseline or beats_median:
                bp = effective_params(best_explore)
                lr_star = float(bp["lr"])
                batch_star = int(bp["batch"])
                neighbors = [
                    (i, pt, abs(math.log10(float(pt["lr"])) - math.log10(lr_star)))
                    for i, pt in remaining
                    if _is_safe(pt) and abs(math.log10(float(pt["lr"])) - math.log10(lr_star)) <= FEEDBACK_LR_NEIGHBORHOOD_LOG10
                ]
                if neighbors:
                    chosen_idx, chosen_point, _dist = min(
                        neighbors,
                        key=lambda item: (
                            round(item[2], 6),
                            0 if int(item[1]["batch"]) == batch_star else 1,
                            item[0],
                        ),
                    )
                    rule = "accuracy_neighborhood_feedback"
                    noise_finding = next(
                        (f for f in all_findings if _finding_attr(f, "kind") == "noise_level"), None
                    )
                    finding_ids = [str(_finding_attr(noise_finding, "id"))] if noise_finding else []
                    evidence_refs = [_trial_evidence_ref(best_explore, ev.metric, best_val)]
                    if noise_finding:
                        evidence_refs.extend(_finding_attr(noise_finding, "evidence") or [])
                    basis = (
                        f"优于基线均值 {baseline_mean:.5g}"
                        if beats_baseline and baseline_mean is not None
                        else f"优于已测候选中位数 {statistics.median(explore_vals):.5g}"
                    )
                    reason = (
                        f"反馈改序（最优邻域细化）：{best_explore['trial_id']}（lr={lr_star:g}、batch={batch_star}，"
                        f"{ev.metric}={best_val:.5g}，{basis}），优先探索池内对数学习率邻近配置"
                        f"（{_format_point(chosen_point)}）"
                    )
                    matched = True

        # Fallback: no rule matched -> exact frozen order.
        if not matched:
            chosen_idx, chosen_point = orig_idx, orig_point
            rule = "fallback_frozen_order"
            finding_ids = []
            evidence_refs = []
            reason = f"无匹配反馈规则，回退至冻结初始顺序下一项（第 {orig_idx + 1}/{len(pool)} 项：{_format_point(orig_point)}）"

    reordered = _accuracy_view(chosen_point) != _accuracy_view(orig_point)
    audit = {
        "step_index": step_index,
        "original_next": dict(orig_point),
        "chosen": dict(chosen_point),
        "reordered": reordered,
        "rule": rule,
        "finding_ids": finding_ids,
        "evidence_refs": evidence_refs,
        "reason": reason,
        "original_pool_index": orig_idx,
        "chosen_pool_index": chosen_idx,
        "unix_s": time.time(),
    }
    strategy_tag = "feedback_reorder" if (feedback_reordering and reordered) else "candidate_list"
    proposal = Proposal(
        delta=dict(chosen_point),
        kind="accuracy",
        agent="planner",
        strategy=strategy_tag,
        phase="explore",
        finding_ids=finding_ids,
        rationale=reason,
        expected=f"与基线比较 {spec['objective']['metric']}",
    )
    return proposal, audit


class CandidateList:
    name = "candidate_list"

    def proposals(self, spec: dict, *, exclude: list[dict], reserved: int = 0) -> list[Proposal]:
        strategy = spec["strategy"]
        points = stratified(spec["space"], int(strategy["max_candidates"]) - reserved, int(strategy["seed"]), exclude)
        return [Proposal(delta=dict(point), kind="accuracy", agent="planner", strategy=self.name, phase="explore",
                         rationale=f"分层抽样候选 {i + 1}/{len(points)}：" +
                                   "、".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
                                            for k, v in point.items()),
                         expected=f"与基线比较 {spec['objective']['metric']}")
                for i, point in enumerate(points)]
