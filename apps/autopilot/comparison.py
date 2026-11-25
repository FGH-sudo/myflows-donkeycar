"""Cross-campaign paired comparison aggregator, best-so-far vs GPU seconds curve, and manifest builder (P1·4/P1·5)."""

from __future__ import annotations

import math
import statistics
import time
from pathlib import Path

from apps.train.common.outcome import FAILURE_CATEGORIES, categorized_failure

from .evidence import Evidence, effective_params
from .files import read_json, read_jsonl, write_json
from .planner import confirm_seeds
from .provenance import file_hash
from .reporter import confirmation as compute_confirmation
from .scheduler import budget_state

COMPARISON_SCHEMA_VERSION = 1


def _fmt(value, digits: int = 5) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        if abs(value) >= 1000 or (value != 0 and abs(value) < 1e-3):
            return f"{value:.3g}"
        return f"{value:.{digits}g}"
    return str(value)


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    clean = [float(v) for v in values if v is not None and isinstance(v, (int, float)) and math.isfinite(v)]
    if not clean:
        return None, None
    return statistics.fmean(clean), (statistics.stdev(clean) if len(clean) > 1 else None)


def _load_campaign_bundle(runs_root: Path, cid: str) -> dict:
    cdir = Path(runs_root) / cid
    doc = read_json(cdir / "campaign.json")
    if doc is None:
        raise FileNotFoundError(f"campaign.json not found for {cid} under {runs_root}")
    trials_dir = cdir / "trials"
    trials = []
    if trials_dir.is_dir():
        for p in sorted(trials_dir.iterdir()):
            if p.is_dir():
                t = read_json(p / "trial.json")
                if t:
                    trials.append(t)
    trials.sort(key=lambda t: t["trial_id"])
    events = read_jsonl(cdir / "events.jsonl")
    conf = read_json(cdir / "report" / "confirmation.json")
    attempt_verdicts: dict[str, list[dict]] = {}
    for t in trials:
        tid = t["trial_id"]
        verdicts = []
        for a in t.get("attempts") or []:
            run_dir = Path(a["run_dir"]) if a.get("run_dir") else (cdir / "trials" / tid / f"attempt-{a.get('attempt')}")
            av = read_json(run_dir / "attempt_verdict.json")
            if av:
                verdicts.append(av)
        if verdicts:
            attempt_verdicts[tid] = verdicts
    return {
        "campaign_id": cid,
        "dir": cdir,
        "doc": doc,
        "trials": trials,
        "events": events,
        "confirmation": conf,
        "attempt_verdicts": attempt_verdicts,
    }


def _last_epoch_mae(trial: dict) -> float | None:
    metrics = (trial.get("result") or {}).get("metrics") or {}
    val = metrics.get("val_angle_mae_final")
    if isinstance(val, (int, float)) and math.isfinite(val):
        return float(val)
    epochs = (trial.get("result") or {}).get("epochs") or []
    for row in reversed(epochs):
        v = row.get("val_angle_mae")
        if isinstance(v, (int, float)) and math.isfinite(v):
            return float(v)
    return None


def _best_vs_gpu_curve(ev: Evidence, trials: list[dict]) -> list[dict]:
    """Chronological best-so-far objective vs cumulative training GPU seconds across baseline + search phases."""
    # Sort trials by their last attempt's finish time (or creation time) to reflect actual wall order.
    search_trials = [t for t in trials if t.get("phase") in ("baseline", "explore", "exploit")]

    def _finish_order(trial: dict):
        attempts = trial.get("attempts") or []
        finished = [a.get("finished_unix_s") for a in attempts if a.get("finished_unix_s") is not None]
        ts = max(finished) if finished else (trial.get("finished_unix_s") or trial.get("created_unix_s") or 0.0)
        return (float(ts), trial["trial_id"])

    ordered = sorted(search_trials, key=_finish_order)
    cum_gpu = 0.0
    best_so_far: float | None = None
    points: list[dict] = []
    for t in ordered:
        trial_gpu = sum(float(a.get("run_s") or 0.0) for a in t.get("attempts") or [])
        cum_gpu += trial_gpu
        verdict = t.get("verdict") or {}
        is_valid = (
            bool(verdict["ranking_eligible"])
            if "ranking_eligible" in verdict
            else verdict.get("status") == "valid"
        )
        obj = ev.objective(t) if is_valid else None
        if obj is not None:
            if best_so_far is None:
                best_so_far = obj
            elif (obj < best_so_far) if ev.minimize else (obj > best_so_far):
                best_so_far = obj
        points.append({
            "trial_id": t["trial_id"],
            "phase": t.get("phase"),
            "status": verdict.get("status") or t.get("status"),
            "valid": is_valid,
            "trial_gpu_s": round(trial_gpu, 4),
            "cumulative_gpu_s": round(cum_gpu, 4),
            "objective": obj,
            "best_so_far": best_so_far,
        })
    return points


def _extract_recommended_confirm(ev: Evidence, conf: dict) -> dict:
    """Resolve the arm's final recommended configuration and its confirm-seed scores.

    If the arm recommended the manual baseline (no candidate beat baseline mean in screening, or
    confirmation favored baseline), reuses the manual baseline's measured values on ``confirm_seeds``.
    """
    seeds = [int(s) for s in (conf.get("seeds") or confirm_seeds(ev.spec))]
    rec = conf.get("recommended") if isinstance(conf.get("recommended"), dict) else None

    # Build lookup of confirm-seed final (last-epoch) MAE for verification.
    baseline_final: dict[int, float] = {}
    for t in ev.valid():
        s = t.get("params", {}).get("seed")
        if s in seeds and ev.is_baseline(t):
            fm = _last_epoch_mae(t)
            if fm is not None:
                baseline_final.setdefault(int(s), fm)

    if rec is not None:
        raw_vals = rec.get("values") or {}
        vals = {int(k): float(v) for k, v in raw_vals.items() if v is not None}
        raw_finals = rec.get("final_values") or {}
        finals = {int(k): float(v) for k, v in raw_finals.items() if v is not None}
        mean, std = _mean_std(list(vals.values()))
        fmean, _ = _mean_std(list(finals.values()))
        return {
            "recommended_is_baseline": bool(rec.get("is_baseline")),
            "recommended_trial_id": rec.get("trial_id"),
            "recommended_params": rec.get("params") or {},
            "confirm_seeds_expected": seeds,
            "confirm_values": vals,
            "confirm_final_values": finals,
            "confirm_mean": mean,
            "confirm_std": std,
            "confirm_final_mean": fmean,
            "n_confirm_actual": len(vals),
            "n_confirm_expected": len(seeds),
            "confirm_complete": len(vals) == len(seeds) and len(seeds) > 0,
        }

    # Fallback when reading older confirmation.json without ``recommended`` field.
    candidates = conf.get("candidates") or []
    if candidates:
        best_cand = min(
            candidates,
            key=lambda c: (
                c.get("mean") if (c.get("mean") is not None and ev.minimize)
                else (-c.get("mean") if c.get("mean") is not None else float("inf"))
            ),
        )
        raw_vals = best_cand.get("values") or {}
        vals = {int(k): float(v) for k, v in raw_vals.items() if v is not None}
        finals: dict[int, float] = {}
        for t in ev.trials:
            if t.get("phase") == "confirm" and (t.get("origin") or {}).get("base_trial") == best_cand.get("trial_id"):
                if (t.get("verdict") or {}).get("status") == "valid":
                    fm = _last_epoch_mae(t)
                    if fm is not None:
                        finals[int(t["params"]["seed"])] = fm
        mean, std = _mean_std(list(vals.values()))
        fmean, _ = _mean_std(list(finals.values()))
        return {
            "recommended_is_baseline": False,
            "recommended_trial_id": best_cand.get("trial_id"),
            "recommended_params": best_cand.get("params") or {},
            "confirm_seeds_expected": seeds,
            "confirm_values": vals,
            "confirm_final_values": finals,
            "confirm_mean": mean,
            "confirm_std": std,
            "confirm_final_mean": fmean,
            "n_confirm_actual": len(vals),
            "n_confirm_expected": len(seeds),
            "confirm_complete": len(vals) == len(seeds) and len(seeds) > 0,
        }

    # No candidate beat baseline -> manual baseline is recommended.
    base_vals_raw = (conf.get("baseline") or {}).get("values") or {}
    base_vals = {int(k): float(v) for k, v in base_vals_raw.items() if v is not None}
    mean, std = _mean_std(list(base_vals.values()))
    fmean, _ = _mean_std(list(baseline_final.values()))
    base_spec = ev.spec["baseline"]
    return {
        "recommended_is_baseline": True,
        "recommended_trial_id": "baseline",
        "recommended_params": {"lr": base_spec["lr"], "batch": base_spec["batch"], "num_workers": base_spec["num_workers"]},
        "confirm_seeds_expected": seeds,
        "confirm_values": base_vals,
        "confirm_final_values": baseline_final,
        "confirm_mean": mean,
        "confirm_std": std,
        "confirm_final_mean": fmean,
        "n_confirm_actual": len(base_vals),
        "n_confirm_expected": len(seeds),
        "confirm_complete": len(base_vals) == len(seeds) and len(seeds) > 0,
    }


def _summarize_arm(bundle: dict, arm_label: str) -> tuple[dict, list[dict]]:
    doc = bundle["doc"]
    spec, state = doc["spec"], doc["state"]
    trials = bundle["trials"]
    events = bundle["events"]
    summaries = {t["trial_id"]: (t.get("result") or {}).get("summary") or {} for t in trials}
    ev = Evidence(spec=spec, state=state, trials=trials, summaries=summaries)
    conf = bundle["confirmation"] or compute_confirmation(ev)
    rec = _extract_recommended_confirm(ev, conf)
    bs = budget_state(trials, state=state, spec=spec)
    curve = _best_vs_gpu_curve(ev, trials)

    valid_trials = sum(
        1 for t in trials
        if (bool(t["verdict"]["ranking_eligible"]) if isinstance(t.get("verdict"), dict) and "ranking_eligible" in t["verdict"]
            else (t.get("verdict") or {}).get("status") == "valid")
    )
    failed_trials = sum(1 for t in trials if (t.get("verdict") or {}).get("status") == "failed")
    invalid_trials = sum(1 for t in trials if (t.get("verdict") or {}).get("status") == "invalid")
    early_stop_trials = sum(1 for t in trials if (t.get("verdict") or {}).get("status") == "early_stop")
    cancelled_trials = sum(1 for t in trials if t.get("status") == "cancelled" or (t.get("verdict") or {}).get("status") == "cancelled")
    skipped_trials = sum(1 for t in trials if t.get("status") == "skipped")

    rollbacks = sum(len(t.get("rollbacks") or []) for t in trials)
    infra_retries = sum(1 for t in trials for a in t.get("attempts") or [] if a.get("cause") == "retry")
    # Human interventions: confirmed/rejected pending items + manual trial stops / user-submitted trials.
    pending_resolved = sum(
        1 for p in (state.get("pending") or []) if p.get("status") in ("confirmed", "rejected")
    )
    manual_stops = sum(
        1 for e in events
        if (e.get("kind") == "trial_stop" and e.get("source") in ("console", "user"))
        or (e.get("kind") == "campaign" and e.get("status") == "stopping" and e.get("source") in ("console", "user"))
    )
    user_submitted = sum(1 for t in trials if (t.get("origin") or {}).get("strategy") == "user")
    human_interventions = pending_resolved + manual_stops + user_submitted

    failure_categories = {k: 0 for k in FAILURE_CATEGORIES}
    for t in trials:
        for a in t.get("attempts") or []:
            f = categorized_failure(a.get("failure"))
            if f and f.get("category") in failure_categories:
                failure_categories[f["category"]] += 1

    reorders = list(state.get("feedback_reorders") or [])
    actual_reorders = [r for r in reorders if r.get("reordered")]
    rules_used: dict[str, int] = {}
    for r in actual_reorders:
        rule = str(r.get("rule") or "unknown")
        rules_used[rule] = rules_used.get(rule, 0) + 1

    prov = state.get("provenance") or {}
    split = prov.get("split") or {}
    code = prov.get("code") or {}
    exp_snap = prov.get("experience_snapshot") or {}
    img_digest = (
        split.get("image_content_digest")
        or (prov.get("image_content_digest") if isinstance(prov.get("image_content_digest"), (str, dict)) else None)
    )
    if isinstance(img_digest, dict):
        img_digest_val = img_digest.get("digest")
    else:
        img_digest_val = img_digest

    base_conf_vals_raw = (conf.get("baseline") or {}).get("values") or {}
    base_conf_vals = {int(k): float(v) for k, v in base_conf_vals_raw.items() if v is not None}
    base_conf_mean, _ = _mean_std(list(base_conf_vals.values()))
    noise_std = conf.get("noise_std")
    if noise_std is None and isinstance(state.get("noise"), dict):
        noise_std = state["noise"].get("std")

    test_eval = state.get("test_evaluation") or {}
    test_group_key = "baseline" if rec["recommended_is_baseline"] else "best"
    test_group = (test_eval.get("groups") or {}).get(test_group_key) or {}

    summary = {
        "campaign_id": bundle["campaign_id"],
        "arm": arm_label,
        "strategy": spec["strategy"]["name"],
        "status": state.get("status"),
        "phase": state.get("phase"),
        "stop_reason": state.get("stop_reason"),
        **rec,
        "baseline_confirm_values": base_conf_vals,
        "baseline_confirm_mean": base_conf_mean,
        "baseline_noise_std": noise_std,
        "test_eval_mean": test_group.get("mean"),
        "test_eval_values": test_group.get("angle_mae") or {},
        "gpu_run_s": round(bs["gpu_run_s"], 4),
        "queue_wait_s": round(bs["queue_wait_s"], 4),
        "eval_gpu_s": round(bs["eval_gpu_s"], 4),
        "total_gpu_s": round(bs["total_gpu_s"], 4),
        "precheck_rejected": bs["precheck_rejected_count"],
        "precheck_rejected_gpu_s": 0.0,
        "by_phase": bs["by_phase"],
        "trials_total": len(trials),
        "trials_started": bs["trials_started"],
        "attempts_total": bs["attempts"],
        "valid_trials": valid_trials,
        "failed_trials": failed_trials,
        "invalid_trials": invalid_trials,
        "early_stop_trials": early_stop_trials,
        "cancelled_trials": cancelled_trials,
        "skipped_trials": skipped_trials,
        "rollbacks": rollbacks,
        "infra_retries": infra_retries,
        "human_interventions": human_interventions,
        "feedback_reorder_count": len(actual_reorders),
        "feedback_decision_count": len(reorders),
        "feedback_rules_used": rules_used,
        "attempt_verdict_count": sum(len(v) for v in bundle["attempt_verdicts"].values()),
        "failure_categories": failure_categories,
        "provenance": {
            "split_file": split.get("split_file"),
            "split_hash": split.get("split_hash"),
            "val_hash": split.get("val_hash"),
            "data_hash": split.get("data_hash"),
            "image_content_digest": img_digest_val,
            "code_hash": code.get("code_hash"),
            "experience_snapshot_sha256": (
                (exp_snap.get("initial_sha256") or exp_snap.get("sha256"))
                if isinstance(exp_snap, dict)
                else None
            ),
        },
    }
    return summary, curve


def _aggregate_arm_gpu(arm_summaries: list[dict]) -> dict | None:
    if not arm_summaries:
        return None
    return {
        "campaigns": len(arm_summaries),
        "gpu_run_s": round(sum(a["gpu_run_s"] for a in arm_summaries), 4),
        "queue_wait_s": round(sum(a["queue_wait_s"] for a in arm_summaries), 4),
        "eval_gpu_s": round(sum(a["eval_gpu_s"] for a in arm_summaries), 4),
        "total_gpu_s": round(sum(a["total_gpu_s"] for a in arm_summaries), 4),
        "precheck_rejected": sum(a["precheck_rejected"] for a in arm_summaries),
        "valid_trials": sum(a["valid_trials"] for a in arm_summaries),
        "failed_trials": sum(a["failed_trials"] for a in arm_summaries),
        "invalid_trials": sum(a["invalid_trials"] for a in arm_summaries),
        "early_stop_trials": sum(a["early_stop_trials"] for a in arm_summaries),
        "rollbacks": sum(a["rollbacks"] for a in arm_summaries),
        "infra_retries": sum(a["infra_retries"] for a in arm_summaries),
        "human_interventions": sum(a["human_interventions"] for a in arm_summaries),
    }


def _collect_file_hashes(runs_root: Path, cids: list[str], split_files: set[str], repo_root: Path | None = None) -> dict[str, str | None]:
    hashes: dict[str, str | None] = {}
    for cid in sorted(set(cids)):
        cdir = Path(runs_root) / cid
        for rel in ("campaign.json", "events.jsonl", "report/confirmation.json", "report/report.md",
                    "report/test-eval/evaluation.json"):
            p = cdir / rel
            if p.is_file():
                hashes[f"{cid}/{rel}"] = file_hash(p)
    for sf in sorted(split_files):
        p = Path(sf)
        if not p.is_absolute() and repo_root is not None:
            p = Path(repo_root) / p
        if p.is_file():
            hashes[f"split:{sf}"] = file_hash(p)
    return hashes


def compare_campaigns(runs_root: Path, manifest: dict, *, repo_root: Path | None = None) -> dict:
    """Aggregate paired cross-campaign results (Experiment A or Experiment B) from archived campaign files."""
    runs_root = Path(runs_root)
    pairs_in = manifest.get("pairs") or []
    if not pairs_in:
        raise ValueError("manifest.pairs must be a non-empty list")

    group_id = manifest.get("group_id") or "comparison"
    kind = manifest.get("kind") or "ablation"
    title = manifest.get("title") or f"AutoPilot 配对对照：{group_id}"
    varying_factor = manifest.get("varying_factor") or ""

    pair_results: list[dict] = []
    curves_by_campaign: dict[str, list[dict]] = {}
    curves_by_arm: dict[str, list[dict]] = {"control": [], "treatment": []}
    all_arm_summaries: list[dict] = []
    control_arms: list[dict] = []
    treatment_arms: list[dict] = []
    reference_arms: list[dict] = []
    all_cids: list[str] = []
    split_files: set[str] = set()

    metric = "val_angle_mae"
    direction = "minimize"

    for pair in pairs_in:
        sseed = int(pair["search_seed"])
        arm_order = list(pair.get("arm_order") or ["control", "treatment"])
        ctrl_bundle = _load_campaign_bundle(runs_root, pair["control"])
        treat_bundle = _load_campaign_bundle(runs_root, pair["treatment"])

        obj_cfg = ctrl_bundle["doc"]["spec"].get("objective") or {}
        metric = obj_cfg.get("metric", metric)
        direction = obj_cfg.get("direction", direction)
        minimize = direction == "minimize"

        ctrl_summary, ctrl_curve = _summarize_arm(ctrl_bundle, "control")
        treat_summary, treat_curve = _summarize_arm(treat_bundle, "treatment")

        curves_by_campaign[ctrl_summary["campaign_id"]] = ctrl_curve
        curves_by_campaign[treat_summary["campaign_id"]] = treat_curve
        curves_by_arm["control"].append({"search_seed": sseed, "campaign_id": ctrl_summary["campaign_id"], "points": ctrl_curve})
        curves_by_arm["treatment"].append({"search_seed": sseed, "campaign_id": treat_summary["campaign_id"], "points": treat_curve})

        control_arms.append(ctrl_summary)
        treatment_arms.append(treat_summary)
        all_arm_summaries.extend([ctrl_summary, treat_summary])
        all_cids.extend([ctrl_summary["campaign_id"], treat_summary["campaign_id"]])

        ref_summary = None
        if pair.get("reference"):
            ref_bundle = _load_campaign_bundle(runs_root, pair["reference"])
            ref_summary, ref_curve = _summarize_arm(ref_bundle, "reference")
            curves_by_campaign[ref_summary["campaign_id"]] = ref_curve
            curves_by_arm.setdefault("reference", []).append({
                "search_seed": sseed, "campaign_id": ref_summary["campaign_id"], "points": ref_curve
            })
            reference_arms.append(ref_summary)
            all_arm_summaries.append(ref_summary)
            all_cids.append(ref_summary["campaign_id"])

        for arm_s in (ctrl_summary, treat_summary, ref_summary):
            if arm_s and arm_s["provenance"].get("split_file"):
                split_files.add(arm_s["provenance"]["split_file"])

        # Treatment minus control paired difference on confirm_mean.
        c_mean = ctrl_summary["confirm_mean"]
        t_mean = treat_summary["confirm_mean"]
        paired_diff = (t_mean - c_mean) if (t_mean is not None and c_mean is not None) else None
        improvement = None if paired_diff is None else (-paired_diff if minimize else paired_diff)
        complete_pair = bool(ctrl_summary["confirm_complete"] and treat_summary["confirm_complete"] and paired_diff is not None)

        notes = []
        if not ctrl_summary["confirm_complete"]:
            notes.append(f"对照组确认不完整（{ctrl_summary['n_confirm_actual']}/{ctrl_summary['n_confirm_expected']}）")
        if not treat_summary["confirm_complete"]:
            notes.append(f"实验组确认不完整（{treat_summary['n_confirm_actual']}/{treat_summary['n_confirm_expected']}）")
        if kind == "feedback_ablation" and treat_summary["feedback_reorder_count"] == 0:
            notes.append("本 seed 实验组反馈未触发任何改序")

        pair_results.append({
            "search_seed": sseed,
            "arm_order": arm_order,
            "control": ctrl_summary,
            "treatment": treat_summary,
            "reference": ref_summary,
            "paired_diff": paired_diff,
            "treatment_minus_control": paired_diff,
            "improvement": improvement,
            "complete_pair": complete_pair,
            "notes": notes,
        })

    complete_pairs = [p for p in pair_results if p["complete_pair"]]
    usable_diffs = [p["paired_diff"] for p in complete_pairs if p["paired_diff"] is not None]
    if not usable_diffs:
        # Still compute partial diffs if available, while flagging incompleteness clearly.
        usable_diffs = [p["paired_diff"] for p in pair_results if p["paired_diff"] is not None]

    diff_mean, diff_std = _mean_std(usable_diffs)
    ctrl_mean, ctrl_std = _mean_std([p["control"]["confirm_mean"] for p in pair_results if p["control"]["confirm_mean"] is not None])
    treat_mean, treat_std = _mean_std([p["treatment"]["confirm_mean"] for p in pair_results if p["treatment"]["confirm_mean"] is not None])
    ref_mean, ref_std = _mean_std([r["confirm_mean"] for r in reference_arms if r["confirm_mean"] is not None])

    noise_stds = [a["baseline_noise_std"] for a in all_arm_summaries if a.get("baseline_noise_std") is not None]
    baseline_noise_std = statistics.median(noise_stds) if noise_stds else None
    within_noise = (
        abs(diff_mean) <= baseline_noise_std
        if (diff_mean is not None and baseline_noise_std is not None)
        else None
    )

    feedback_total_reorders = sum(a["feedback_reorder_count"] for a in treatment_arms)
    feedback_changed_order = feedback_total_reorders > 0
    any_incomplete = len(complete_pairs) < len(pair_results)

    # Provenance consistency checks across all campaigns in the group.
    prov_keys = ("split_hash", "val_hash", "data_hash", "image_content_digest", "code_hash", "experience_snapshot_sha256")
    prov_checks: dict = {}
    all_consistent = True
    for pkey in prov_keys:
        vals = sorted({a["provenance"].get(pkey) for a in all_arm_summaries if a["provenance"].get(pkey) is not None})
        present_count = sum(1 for a in all_arm_summaries if a["provenance"].get(pkey) is not None)
        consistent = len(vals) <= 1 and (present_count == 0 or present_count == len(all_arm_summaries))
        if pkey in ("split_hash", "val_hash", "data_hash", "code_hash") and not consistent:
            all_consistent = False
        if pkey == "image_content_digest" and present_count > 0 and not consistent:
            all_consistent = False
        prov_checks[pkey] = {
            "values": vals,
            "present": present_count,
            "total": len(all_arm_summaries),
            "consistent": consistent,
        }
    prov_checks["all_consistent"] = all_consistent

    caveats: list[str] = []
    if kind == "feedback_ablation" and not feedback_changed_order:
        caveats.append("实验组反馈在所有搜索 seed 中均未改变候选顺序（实际改序次数为 0），实验组与对照组运行路径相同。")
    if any_incomplete:
        caveats.append(
            f"部分确认运行不完整：计划 {len(pair_results)} 组配对，完整确认 {len(complete_pairs)} 组，已在逐 seed 表中标出实际确认数量。"
        )
    if within_noise is True:
        caveats.append(
            f"配对差值均值（{_fmt(diff_mean)}）绝对值未超过预先登记的基线 seed 间标准差（{_fmt(baseline_noise_std)}），差值落在基线噪声范围内，不宣称显著提升。"
        )
    if diff_mean is not None and diff_std is not None and diff_std > 0 and abs(diff_mean) < diff_std:
        caveats.append(
            f"跨搜索 seed 配对差值样本标准差（{_fmt(diff_std)}）大于差值均值绝对值（{_fmt(abs(diff_mean))}），各 seed 波动较大，不宣称跨 seed 稳定显著收益。"
        )
    if not all_consistent:
        mismatched = [k for k in prov_keys if not prov_checks[k]["consistent"]]
        caveats.append(f"跨组一致性核验发现不一致项：{', '.join(mismatched)}，请复核数据与代码版本。")
    if prov_checks["image_content_digest"]["present"] == 0:
        caveats.append("部分或全部 campaign 未记录图像内容摘要（image_content_digest），仅核验了 data_hash。")

    # Honest data-driven conclusion sentence.
    if diff_mean is None:
        conclusion_text = f"缺少可用的配对确认均值（完整配对 {len(complete_pairs)}/{len(pair_results)}），暂无法计算实验组减对照组差值。"
    else:
        std_str = _fmt(diff_std) if diff_std is not None else "—"
        direction_note = (
            "实验组优于对照组"
            if ((diff_mean < 0) if direction == "minimize" else (diff_mean > 0))
            else ("实验组差于对照组" if diff_mean != 0 else "两组持平")
        )
        noise_note = (
            f"（落在基线噪声 ±{_fmt(baseline_noise_std)} 内）"
            if within_noise is True
            else (f"（超过基线噪声 {_fmt(baseline_noise_std)}）" if within_noise is False else "")
        )
        conclusion_text = (
            f"在 {len(complete_pairs)}/{len(pair_results)} 个完整配对搜索 seed 上，实验组减对照组的确认 {metric} 为 "
            f"{diff_mean:+.5f} ± {std_str}（{direction_note}{noise_note}）。"
        )
        if kind == "feedback_ablation":
            conclusion_text += f" 实验组共记录 {feedback_total_reorders} 次实际改序。"

    file_hashes = _collect_file_hashes(runs_root, all_cids, split_files, repo_root=repo_root)

    return {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "generated_unix_s": time.time(),
        "group_id": group_id,
        "kind": kind,
        "title": title,
        "metric": metric,
        "direction": direction,
        "varying_factor": varying_factor,
        "pairs": pair_results,
        "summary": {
            "n_search_seeds_planned": len(pair_results),
            "n_complete_pairs": len(complete_pairs),
            "n_incomplete_pairs": len(pair_results) - len(complete_pairs),
            "paired_diffs": usable_diffs,
            "diff_mean": diff_mean,
            "diff_std": diff_std,
            "control_mean": ctrl_mean,
            "control_std": ctrl_std,
            "treatment_mean": treat_mean,
            "treatment_std": treat_std,
            "reference_mean": ref_mean,
            "reference_std": ref_std,
            "baseline_noise_std": baseline_noise_std,
            "within_baseline_noise": within_noise,
            "feedback_total_reorders": feedback_total_reorders,
            "feedback_changed_order": feedback_changed_order,
            "any_incomplete_confirmation": any_incomplete,
            "gpu_cost_summary": {
                "control": _aggregate_arm_gpu(control_arms),
                "treatment": _aggregate_arm_gpu(treatment_arms),
                "reference": _aggregate_arm_gpu(reference_arms),
            },
            "caveats": caveats,
            "conclusion": conclusion_text,
        },
        "curves": {
            "by_campaign": curves_by_campaign,
            "by_arm": curves_by_arm,
        },
        "manifest": {
            "group_id": group_id,
            "kind": kind,
            "shared_budget": manifest.get("shared_budget") or {},
            "seeds": manifest.get("seeds") or {},
            "campaign_ids": all_cids,
            "pairs": manifest.get("pairs") or [],
            "provenance_checks": prov_checks,
            "file_hashes": file_hashes,
        },
    }


def _plot_best_vs_gpu(result: dict, out_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    by_arm = (result.get("curves") or {}).get("by_arm") or {}
    colors = {"control": "#64748b", "treatment": "#2563eb", "reference": "#d97706"}
    labels = {"control": "Control", "treatment": "Treatment", "reference": "Reference"}
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    plotted = False
    for arm, runs in by_arm.items():
        color = colors.get(arm, "#333333")
        for idx, run in enumerate(runs):
            pts = [p for p in run.get("points") or [] if p.get("best_so_far") is not None]
            if not pts:
                continue
            xs = [p["cumulative_gpu_s"] for p in pts]
            ys = [p["best_so_far"] for p in pts]
            ax.step(
                xs,
                ys,
                where="post",
                color=color,
                alpha=0.8,
                marker="o",
                markersize=3,
                label=f"{labels.get(arm, arm)} (seed {run['search_seed']})" if len(runs) <= 4 else (labels.get(arm, arm) if idx == 0 else None),
            )
            plotted = True
    if not plotted:
        plt.close(fig)
        return False
    ax.set_xlabel("Cumulative Training GPU Seconds (s)")
    ax.set_ylabel(f"Best-so-far {result.get('metric', 'val_angle_mae')}")
    ax.set_title(f"{result.get('group_id')}: Best-so-far vs Cumulative GPU Seconds")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return True


def render_comparison_markdown(
    result: dict,
    *,
    figure_rel: str | None = None,
    calibration_manifest: dict | None = None,
    calibration_manifest_path: str | None = None,
) -> str:
    """Render a reproducible, independently verifiable Markdown comparison report."""
    summary = result["summary"]
    manifest = result["manifest"]
    metric = result["metric"]
    lines = [
        f"# {result['title']}",
        "",
        f"- 实验组 ID：`{result['group_id']}` · 类型：`{result['kind']}` · 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 主指标：`{metric}`（{'越低越好' if result['direction'] == 'minimize' else '越高越好'}）",
    ]
    if result.get("varying_factor"):
        lines.append(f"- 唯一变化因素：{result['varying_factor']}")
    lines += [
        "",
        "## 结论",
        "",
        summary["conclusion"],
        "",
    ]
    if summary.get("caveats"):
        lines += ["### 限制与核验说明", ""]
        for c in summary["caveats"]:
            lines.append(f"- {c}")
        lines.append("")

    lines += [
        "## 1. 逐搜索 Seed 配对确认结果",
        "",
        f"| 搜索 seed | 执行顺序 | 对照组均值 ({metric}) | 实验组均值 ({metric}) | 实验组减对照组 | 对照组末轮 MAE | 实验组末轮 MAE | 确认完整度 | 实际改序 |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for p in result["pairs"]:
        c, t = p["control"], p["treatment"]
        diff_str = f"{p['paired_diff']:+.5f}" if p["paired_diff"] is not None else "—"
        comp = f"C:{c['n_confirm_actual']}/{c['n_confirm_expected']} · T:{t['n_confirm_actual']}/{t['n_confirm_expected']}"
        lines.append(
            f"| {p['search_seed']} | {' → '.join(p['arm_order'])} | {_fmt(c['confirm_mean'])} | "
            f"{_fmt(t['confirm_mean'])} | {diff_str} | {_fmt(c['confirm_final_mean'])} | "
            f"{_fmt(t['confirm_final_mean'])} | {comp} | {t['feedback_reorder_count']} |"
        )
    lines += [
        "",
        f"- 配对差值（实验组减对照组）：均值 **{_fmt(summary['diff_mean'])}** ± 样本标准差 **{_fmt(summary['diff_std'])}**"
        f"（完整配对 {summary['n_complete_pairs']}/{summary['n_search_seeds_planned']}）",
        f"- 对照组跨 seed 均值 ± 标准差：{_fmt(summary['control_mean'])} ± {_fmt(summary['control_std'])}",
        f"- 实验组跨 seed 均值 ± 标准差：{_fmt(summary['treatment_mean'])} ± {_fmt(summary['treatment_std'])}",
    ]
    if summary.get("reference_mean") is not None:
        lines.append(f"- 附加参照组均值 ± 标准差：{_fmt(summary['reference_mean'])} ± {_fmt(summary['reference_std'])}")
    if summary.get("baseline_noise_std") is not None:
        lines.append(f"- 预先登记基线 seed 间标准差（噪声中位数）：{_fmt(summary['baseline_noise_std'])}")
    lines.append("")

    # Independent test set summary (evaluated only after each arm locks its recommended config)
    has_test = any(
        (p.get(k) or {}).get("test_eval_mean") is not None
        for p in result["pairs"]
        for k in ("control", "treatment", "reference")
    )
    if has_test:
        lines += [
            "### 锁定推荐配置后的独立测试集汇总（仅作最终复核，不参与选模）",
            "",
            "| 搜索 seed | 对照组测试 MAE 均值 | 实验组测试 MAE 均值 | 实验组减对照组（测试集） |",
            "| ---: | ---: | ---: | ---: |",
        ]
        for p in result["pairs"]:
            cm = p["control"].get("test_eval_mean")
            tm = p["treatment"].get("test_eval_mean")
            tdiff = f"{(tm - cm):+.5f}" if (cm is not None and tm is not None) else "—"
            lines.append(f"| {p['search_seed']} | {_fmt(cm)} | {_fmt(tm)} | {tdiff} |")
        lines.append("")

    # Per-arm detailed breakdown
    lines += [
        "## 2. 实际 GPU 成本、有效/失败统计与人工介入",
        "",
        "| 搜索 seed | 组别 | Campaign ID | 推荐配置 | 训练 GPU (s) | 排队等锁 (s) | 评测 GPU (s) | 总 GPU (s) | 有效/失败/无效 | 预检拒绝 (0s) | 回滚/重试 | 人工介入 |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |",
    ]
    for p in result["pairs"]:
        for key in ("control", "treatment", "reference"):
            a = p.get(key)
            if not a:
                continue
            rec_str = (
                "人工基线（复用实测）"
                if a["recommended_is_baseline"]
                else ", ".join(f"{k}={_fmt(v)}" for k, v in sorted((a["recommended_params"] or {}).items()))
            )
            lines.append(
                f"| {p['search_seed']} | {key} | `{a['campaign_id']}` | {rec_str} | "
                f"{a['gpu_run_s']:.1f} | {a['queue_wait_s']:.1f} | {a['eval_gpu_s']:.1f} | {a['total_gpu_s']:.1f} | "
                f"{a['valid_trials']}/{a['failed_trials']}/{a['invalid_trials']} | {a['precheck_rejected']} | "
                f"{a['rollbacks']}/{a['infra_retries']} | {a['human_interventions']} |"
            )
    gpu_agg = summary.get("gpu_cost_summary") or {}
    lines.append("")
    for key, label in (("control", "对照组汇总"), ("treatment", "实验组汇总"), ("reference", "参照组汇总")):
        agg = gpu_agg.get(key)
        if agg:
            lines.append(
                f"- {label}（{agg['campaigns']} 个 campaign）：训练 GPU **{agg['gpu_run_s']:.1f} s**，"
                f"排队等锁 {agg['queue_wait_s']:.1f} s，独立评测 {agg['eval_gpu_s']:.1f} s，"
                f"累计总 GPU **{agg['total_gpu_s']:.1f} s**；有效/失败/无效 "
                f"{agg['valid_trials']}/{agg['failed_trials']}/{agg['invalid_trials']}，"
                f"预检拒绝 {agg['precheck_rejected']}（0 s），回滚/重试 {agg['rollbacks']}/{agg['infra_retries']}，"
                f"人工介入 {agg['human_interventions']}"
            )
    lines.append("")

    if figure_rel:
        lines += ["## 3. 预算内最佳验证值曲线（横轴：累计训练 GPU 秒）", "", f"![best_vs_gpu_seconds]({figure_rel})", ""]

    if calibration_manifest:
        m1k = calibration_manifest.get("measured_1k") or {}
        full49 = calibration_manifest.get("full_dataset_49_trial_manifest") or {}
        lines += [
            "## 4. 小样校准清单与全量 49-Trial 预算推算参考",
            "",
            f"- 校准 campaign：`{calibration_manifest.get('campaign_id')}`"
            + (f"（清单文件：`{calibration_manifest_path}`）" if calibration_manifest_path else ""),
            f"- 1,000 帧小样实测（`base_width=16, epochs=2`）：单 trial 平均 GPU **{m1k.get('trial_gpu_s_mean')} s**，"
            f"中位数 {m1k.get('trial_gpu_s_median')} s，最大 {m1k.get('trial_gpu_s_max')} s，"
            f"CuPy 显存池峰值 {m1k.get('vram_peak_mb_max')} MB；"
            f"本组采用共用预算：搜索名额 {manifest.get('shared_budget', {}).get('search_trial_budget')} / "
            f"{manifest.get('shared_budget', {}).get('search_seconds_budget')} s，确认预留 "
            f"{manifest.get('shared_budget', {}).get('confirm_trial_budget')} trial / "
            f"{manifest.get('shared_budget', {}).get('confirm_seconds_budget')} s，"
            f"单次超时 {manifest.get('shared_budget', {}).get('trial_timeout_s')} s。",
        ]
        if full49:
            lines += [
                f"- **全量 10,000 帧正式 49-Trial 预算外推**（基准：`{full49.get('source_reference')}`）：",
                f"  - 结构：`{full49.get('baseline_trials')} 基线 + {full49.get('search_trial_budget')} 搜索 + "
                f"{full49.get('confirm_trial_budget')} 确认（3 候选确认 + 3 基线确认）= {full49.get('total_max_trials')} trials/组`",
                f"  - 单 trial 均耗 {full49.get('estimated_per_trial_s')} s → 每策略 49 trial 约需 "
                f"**{full49.get('estimated_per_arm_s')} s（≈ {full49.get('estimated_per_arm_hours')} 小时）**（另计独立评测）",
                f"  - 推荐显式阶段上限：`search_seconds_budget={full49.get('recommended_search_seconds_budget')} s`，"
                f"`confirm_seconds_budget={full49.get('recommended_confirm_seconds_budget')} s`，"
                f"`trial_timeout_s={full49.get('recommended_trial_timeout_s')} s`",
            ]
        lines.append("")

    # Provenance & manifest
    sec_no = 5 if calibration_manifest else 4
    lines += [f"## {sec_no}. 跨组一致性核验与可复算清单", ""]
    prov = manifest["provenance_checks"]
    for key in ("split_hash", "val_hash", "data_hash", "image_content_digest", "code_hash", "experience_snapshot_sha256"):
        info = prov[key]
        vals = ", ".join(f"`{v[:16]}`" for v in info["values"]) or "—"
        badge = "一致" if info["consistent"] else "不一致"
        lines.append(f"- `{key}`：{badge}（{info['present']}/{info['total']} 有记录；{vals}）")
    lines += ["", "### 文件 SHA-256 清单", ""]
    for rel, digest in sorted((manifest.get("file_hashes") or {}).items()):
        lines.append(f"- `{rel}`: `{digest}`")
    lines.append("")
    return "\n".join(lines)


def write_comparison(
    result: dict,
    out_dir: Path,
    *,
    generate_figures: bool = True,
    calibration_manifest: dict | None = None,
    calibration_manifest_path: str | None = None,
) -> dict:
    """Persist ``comparison.json``, ``manifest.json``, ``report.md`` and optional curve figure."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_rel = None
    if generate_figures:
        fig_path = out_dir / "figures" / "best_vs_gpu_seconds.png"
        if _plot_best_vs_gpu(result, fig_path):
            fig_rel = "figures/best_vs_gpu_seconds.png"
    md = render_comparison_markdown(
        result,
        figure_rel=fig_rel,
        calibration_manifest=calibration_manifest,
        calibration_manifest_path=calibration_manifest_path,
    )
    comp_path = out_dir / "comparison.json"
    manifest_path = out_dir / "manifest.json"
    report_path = out_dir / "report.md"
    if calibration_manifest is not None:
        result = {**result, "calibration_reference": calibration_manifest}
    write_json(comp_path, result)
    write_json(manifest_path, result["manifest"])
    report_path.write_text(md, encoding="utf-8")
    return {
        "comparison_path": str(comp_path),
        "manifest_path": str(manifest_path),
        "report_path": str(report_path),
        "figure_path": str(out_dir / fig_rel) if fig_rel else None,
        "markdown": md,
    }


def load_comparison(comparison_dir: Path) -> dict | None:
    """Load an existing persisted comparison JSON from ``comparison_dir``."""
    return read_json(Path(comparison_dir) / "comparison.json")
