#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reproducible CLI runner for AutoPilot small-sample calibration and Experiment A / B paired runs (P1·4/P1·5).

Usage examples (Windows PowerShell):
  # Dry-run preview of Experiment A or B
  .\.venv\Scripts\python.exe -X utf8 scripts/run_autopilot_ablation.py exp-a --dry-run
  .\.venv\Scripts\python.exe -X utf8 scripts/run_autopilot_ablation.py exp-b --dry-run

  # Small-sample calibration (1,000-frame fixed subset, 2 baseline seeds, up to 6 search candidates)
  .\.venv\Scripts\python.exe -X utf8 scripts/run_autopilot_ablation.py calibration --group-id pilot-1k

  # Paired Experiment A (feedback ablation) or B (TPE vs Random Search) across 3 search seeds
  .\.venv\Scripts\python.exe -X utf8 scripts/run_autopilot_ablation.py exp-a --group-id exp-a-1k --search-trials 8 --search-seeds 0 1 2
  .\.venv\Scripts\python.exe -X utf8 scripts/run_autopilot_ablation.py exp-b --group-id exp-b-1k --search-trials 8 --search-seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apps.autopilot.comparison import compare_campaigns, write_comparison
from apps.autopilot.data import describe_split, ensure_split
from apps.autopilot.files import write_json
from apps.autopilot.memory import KnowledgeBase
from apps.autopilot.provenance import code_state, file_hash
from apps.autopilot.scheduler import budget_state
from apps.autopilot.service import AutoPilotService
from apps.autopilot.spec import (
    build_paired_experiment,
    default_ablation_lr_grid,
    validate_spec,
)
from apps.console.jobs import JobManager
from apps.console.presets import TRAIN_MODULE

FINISHED = ("completed", "stopped", "failed")


def _compute_image_digest(repo_root: Path, *, max_samples: int, data: str | None = None) -> dict | None:
    try:
        from apps.autopilot.provenance import image_content_digest
        from apps.common.datasets import CATALOG, dataset_dir

        return image_content_digest(dataset_dir(repo_root, data), catalog=CATALOG, max_samples=max_samples or None)
    except Exception:
        return None


def _create_initial_snapshot(autopilot_root: Path, snapshot_path: Path) -> dict:
    if snapshot_path.is_file():
        return {"snapshot_path": str(snapshot_path), "initial_sha256": file_hash(snapshot_path),
                "fact_count": len(KnowledgeBase(snapshot_path).facts())}
    src_kb = KnowledgeBase(autopilot_root / "knowledge.jsonl")
    src_kb.ensure_seeded()
    meta = src_kb.create_snapshot(snapshot_path)
    return {**meta, "initial_sha256": meta["sha256"]}

def _attach_provenance_extras(service: AutoPilotService, cid: str, *, img_digest: dict | None, snap_meta: dict | None) -> None:
    store = service.store(cid)

    def patch(state: dict) -> None:
        prov = state.setdefault("provenance", {})
        if img_digest is not None:
            prov.setdefault("split", {})["image_content_digest"] = img_digest
            prov["image_content_digest"] = img_digest
        if snap_meta is not None and "experience_snapshot" not in prov:
            prov["experience_snapshot"] = snap_meta

    store.update_state(patch)


def _wait_campaign(service: AutoPilotService, cid: str, *, poll_s: float = 2.0, timeout_s: float = 14400.0) -> dict:
    deadline = time.time() + timeout_s
    last_log = 0.0
    while time.time() < deadline:
        c = service.get_campaign(cid)
        if c["status"] in FINISHED:
            return c
        now = time.time()
        if now - last_log >= 15.0:
            used = c.get("used") or {}
            print(
                f"  [{cid}] status={c['status']} phase={c['phase']} "
                f"trials={used.get('trials_started', 0)}/{c['budget']['max_trials']} "
                f"gpu={used.get('gpu_run_s', used.get('run_s', 0.0)):.1f}s",
                flush=True,
            )
            last_log = now
        time.sleep(poll_s)
    raise TimeoutError(f"Campaign {cid} did not finish within {timeout_s:.0f}s")


def _check_existing_campaign(service, requested: dict, image_digest: dict | None, snapshot: dict | None) -> None:
    cid = requested["campaign_id"]
    store = service.store(cid)
    if not store.exists():
        return
    doc = store.load()
    if doc["state"]["status"] in ("stopped", "failed", "stopping"):
        raise ValueError(f"{cid} 已停止或失败，请为新实验选择新的 campaign ID")
    spec = validate_spec(requested, service.repo_root)
    old = validate_spec(doc["spec"], service.repo_root)

    def protocol(value):
        return {
            **{k: v for k, v in value.items() if k not in ("title", "created_by", "fixed", "experiment", "retention")},
            "fixed": {k: v for k, v in value["fixed"].items() if k != "split_file"},
            "experiment": {k: v for k, v in value["experiment"].items() if k != "experience_snapshot"},
            "retention": {k: v for k, v in value["retention"].items() if k != "confirmed_unix_s"},
        }

    if protocol(old) != protocol(spec):
        raise ValueError(f"{cid} 的已存实验协议与本次请求不同")
    fixed = spec["fixed"]
    if fixed.get("split_file"):
        split = describe_split(service.repo_root, fixed["split_file"], max_samples=fixed["max_samples"],
                               data=fixed.get("data"))
    else:
        split = ensure_split(service.repo_root, service.root / "splits", max_samples=fixed["max_samples"],
                             val_size=fixed["val_size"], split_seed=fixed["split_seed"], kind=fixed["split_kind"],
                             test_size=fixed["test_size"], block_size=fixed["block_size"], data=fixed.get("data"))
    prov = doc["state"].get("provenance") or {}
    saved_split = prov.get("split") or {}
    if any(not split.get(k) or saved_split.get(k) != split[k] for k in ("split_hash", "data_hash", "val_hash")):
        raise ValueError(f"{cid} 的数据或划分指纹与本次请求不同")
    saved_digest = saved_split.get("image_content_digest") or prov.get("image_content_digest")
    if isinstance(saved_digest, dict):
        saved_digest = saved_digest.get("digest")
    if image_digest is None and saved_digest:
        image_digest = _compute_image_digest(service.repo_root, max_samples=fixed["max_samples"], data=fixed.get("data"))
    if (image_digest or saved_digest) and (not saved_digest or saved_digest != (image_digest or {}).get("digest")):
        raise ValueError(f"{cid} 的图像内容与本次请求不同")
    source = spec["experiment"].get("experience_snapshot")
    if source or snapshot:
        expected = file_hash(service.repo_root / source) if source else (snapshot or {}).get("initial_sha256")
        if not expected or expected != (prov.get("experience_snapshot") or {}).get("initial_sha256"):
            raise ValueError(f"{cid} 的初始经验快照与本次请求不同")


def _run_service_campaigns(
    specs: list[dict],
    *,
    repo_root: Path,
    autopilot_root: Path,
    console_root: Path,
    module: str,
    poll_s: float,
    img_digest: dict | None,
    snap_meta: dict | None,
    per_campaign_timeout_s: float,
) -> list[dict]:
    jobs = JobManager(console_root, repo_root, python=sys.executable, poll_interval_s=min(0.5, poll_s))
    service = None
    results = []
    try:
        service = AutoPilotService(
            autopilot_root, jobs=jobs, repo_root=repo_root, python=sys.executable,
            module=module, poll_s=poll_s, record_environment=True,
        )
        # Validate the whole batch before starting recovery or submitting its first arm.
        for spec in specs:
            _check_existing_campaign(service, spec, img_digest, snap_meta)
        jobs.start()
        service.start()
        for spec in specs:
            cid = spec["campaign_id"]
            if service.store(cid).exists():
                existing = service.get_campaign(cid)
                if existing["status"] == "completed":
                    print(f"[skip] {cid} already {existing['status']}", flush=True)
                    results.append(existing)
                    continue
                print(f"[resume] {cid} (status={existing['status']})", flush=True)
            else:
                print(f"[create] {cid} strategy={spec['strategy']['name']} arm={spec['experiment'].get('arm')}", flush=True)
                service.create_campaign(spec)
                _attach_provenance_extras(service, cid, img_digest=img_digest, snap_meta=snap_meta)
            service.start_campaign(cid)
            done = _wait_campaign(service, cid, poll_s=max(0.2, poll_s), timeout_s=per_campaign_timeout_s)
            print(
                f"[done] {cid} status={done['status']} reason={done.get('stop_reason')} "
                f"gpu={done['used'].get('gpu_run_s', done['used'].get('run_s', 0.0)):.1f}s",
                flush=True,
            )
            if done["status"] != "completed":
                raise RuntimeError(f"{cid} 结束状态为 {done['status']}")
            results.append(done)
    finally:
        try:
            if service is not None:
                service.shutdown()
        finally:
            jobs.shutdown()
    return results


def _shared_fixed(args, repo_root: Path, autopilot_root: Path) -> tuple[dict, dict]:
    split = ensure_split(
        repo_root,
        autopilot_root / "splits",
        max_samples=args.max_samples,
        val_size=args.val_size,
        split_seed=args.split_seed,
        kind=args.split_kind,
        test_size=args.test_size,
        block_size=args.block_size,
    )
    fixed = {
        "max_samples": args.max_samples,
        "epochs": args.epochs,
        "val_size": args.val_size,
        "test_size": args.test_size,
        "split_kind": args.split_kind,
        "block_size": args.block_size,
        "split_seed": args.split_seed,
        "split_file": split["split_file"],
        "dtype": "float32",
        "device": args.device,
        "conv_backend": "numpy" if args.device == "cpu" else "cuda_native_register",
        "base_width": args.base_width,
        "stem": "cifar",
        "best_metric": "val_angle_mae",
    }
    return fixed, split


def run_calibration(args) -> dict:
    repo_root = Path(args.repo_root).resolve()
    autopilot_root = Path(args.autopilot_root).resolve()
    console_root = Path(args.console_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    fixed, split = _shared_fixed(args, repo_root, autopilot_root)
    img_digest = _compute_image_digest(repo_root, max_samples=args.max_samples)
    snap_path = out_dir / "initial_knowledge_snapshot.jsonl"
    snap_meta = _create_initial_snapshot(autopilot_root, snap_path) if not args.dry_run else {"snapshot_path": str(snap_path)}

    cid = args.group_id or f"pilot-1k-{time.strftime('%Y%m%d-%H%M%S')}"
    baseline_seeds = list(args.baseline_seeds or [1, 2])
    confirm_seeds_list = list(args.confirm_seeds or [101, 102])
    search_trials = int(args.search_trials)
    extra_base = sum(1 for s in confirm_seeds_list if s not in baseline_seeds)
    confirm_trials = len(confirm_seeds_list) + extra_base
    max_trials = len(baseline_seeds) + search_trials + confirm_trials

    spec = validate_spec(
        {
            "campaign_id": cid,
            "title": f"小规模联调校准（{args.max_samples} 帧，{len(baseline_seeds)} 基线 + {search_trials} 搜索）",
            "mode": "dev",
            "baseline": {"lr": 0.001, "batch": 2, "num_workers": 0, "seeds": baseline_seeds},
            "fixed": fixed,
            "space": {"lr": default_ablation_lr_grid(1e-4, 1e-3, 21), "batch": [1, 2, 4]},
            "strategy": {"name": "candidate_list", "max_candidates": search_trials, "seed": 0},
            "budget": {
                "max_trials": max_trials,
                "trial_timeout_s": args.trial_timeout_s,
                "wall_time_s": args.wall_time_s,
                "max_retries": 1,
                "max_gpu_memory_mb": args.max_gpu_memory_mb,
                "search_trial_budget": search_trials,
                "search_seconds_budget": args.search_seconds_budget or args.wall_time_s * 0.7,
                "confirm_trial_budget": confirm_trials,
                "confirm_seconds_budget": args.confirm_seconds_budget or args.wall_time_s * 0.3,
            },
            "confirm": {"top_k": 1, "seeds": confirm_seeds_list},
            "specialists": ["gpu_monitor", "benchmark"],
            "llm": {"enabled": False},
            "rollback": {"enabled": False, "oom_half_batch": False},
            "experiment": {
                "controlled": True,
                "kind": "calibration",
                "group_id": cid,
                "arm": "control",
                "search_seed": 0,
                "screen_seed": baseline_seeds[0],
                "feedback_reordering": False,
                "experience_snapshot": str(snap_path),
            },
        },
        repo_root,
    )
    if args.dry_run:
        print(json.dumps({"mode": "calibration", "spec": spec, "split": split, "image_content_digest": img_digest}, ensure_ascii=False, indent=2))
        return {"dry_run": True, "spec": spec}

    _run_service_campaigns(
        [spec],
        repo_root=repo_root,
        autopilot_root=autopilot_root,
        console_root=console_root,
        module=args.module,
        poll_s=args.poll_s,
        img_digest=img_digest,
        snap_meta=snap_meta,
        per_campaign_timeout_s=args.wall_time_s + 600.0,
    )

    from apps.autopilot.memory import CampaignStore

    store = CampaignStore(autopilot_root, cid)
    doc = store.load()
    trials = store.trials()
    bs = budget_state(trials, state=doc["state"], spec=doc["spec"])
    run_times = [float(a["run_s"]) for t in trials for a in t.get("attempts") or [] if a.get("run_s")]
    mem_peaks = [
        float((t.get("result") or {}).get("summary", {}).get("mem_peak_mb"))
        for t in trials
        if (t.get("result") or {}).get("summary", {}).get("mem_peak_mb") is not None
    ]
    mean_s = statistics.fmean(run_times) if run_times else 0.0
    max_s = max(run_times) if run_times else 0.0
    rec_timeout = max(60.0, round(max_s * 3.0, 1)) if max_s else args.trial_timeout_s
    # Extrapolation for full 10,000-frame formal 49-trial budget (based on formal-full-002's 11,659s / 13 trials = 896.8s/trial)
    full_dataset_trial_s = 11659.0 / 13.0
    manifest = {
        "schema_version": 1,
        "campaign_id": cid,
        "generated_unix_s": time.time(),
        "split": split,
        "image_content_digest": img_digest,
        "code": code_state(repo_root),
        "experience_snapshot": snap_meta,
        "measured_1k": {
            "trials_started": bs["trials_started"],
            "attempts": bs["attempts"],
            "gpu_run_s": bs["gpu_run_s"],
            "queue_wait_s": bs["queue_wait_s"],
            "eval_gpu_s": bs["eval_gpu_s"],
            "total_gpu_s": bs["total_gpu_s"],
            "trial_gpu_s_mean": round(mean_s, 3),
            "trial_gpu_s_median": round(statistics.median(run_times), 3) if run_times else None,
            "trial_gpu_s_max": round(max_s, 3),
            "vram_peak_mb_max": round(max(mem_peaks), 1) if mem_peaks else None,
        },
        "recommended_shared_budget_1k": {
            "trial_timeout_s": rec_timeout,
            "max_gpu_memory_mb": args.max_gpu_memory_mb or 7600,
            "online": spec["online"],
            "baseline_seeds": [1, 2],
            "confirm_seeds": [101, 102, 103],
            "search_trial_budget": 8,
            "confirm_trial_budget": 6,
            "search_seconds_budget": round(max(rec_timeout, 8 * mean_s * 1.5), 1),
            "confirm_seconds_budget": round(max(rec_timeout, 6 * mean_s * 1.6), 1),
        },
        "full_dataset_49_trial_manifest": {
            "source_reference": "runs/autopilot/formal-full-002/campaign.json (13 trials, 11,659 s GPU)",
            "baseline_trials": 3,
            "search_trial_budget": 40,
            "confirm_trial_budget": 6,
            "total_max_trials": 49,
            "estimated_per_trial_s": round(full_dataset_trial_s, 1),
            "estimated_per_arm_s": round(49 * full_dataset_trial_s, 1),
            "estimated_per_arm_hours": round(49 * full_dataset_trial_s / 3600.0, 2),
            "recommended_search_seconds_budget": round(40 * full_dataset_trial_s * 1.25, 0),
            "recommended_confirm_seconds_budget": round(6 * full_dataset_trial_s * 1.4, 0),
            "recommended_trial_timeout_s": 2400.0,
        },
    }
    write_json(out_dir / "calibration_manifest.json", manifest)
    print(f"[calibration] manifest written to {out_dir / 'calibration_manifest.json'}", flush=True)
    return manifest


def run_paired(args, kind: str) -> dict:
    repo_root = Path(args.repo_root).resolve()
    autopilot_root = Path(args.autopilot_root).resolve()
    console_root = Path(args.console_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    fixed, split = _shared_fixed(args, repo_root, autopilot_root)
    img_digest = _compute_image_digest(repo_root, max_samples=args.max_samples)
    if args.experience_snapshot:
        snap_path = Path(args.experience_snapshot).resolve()
        digest = file_hash(snap_path)
        if not digest:
            raise ValueError(f"找不到初始经验快照：{snap_path}")
        snap_meta = {
            "source_path": str(snap_path),
            "snapshot_path": str(snap_path),
            "sha256": digest,
            "initial_sha256": digest,
        }
    else:
        snap_path = out_dir / "initial_knowledge_snapshot.jsonl"
        snap_meta = _create_initial_snapshot(autopilot_root, snap_path) if not args.dry_run else {"snapshot_path": str(snap_path)}

    cfg = {
        "kind": kind,
        "group_id": args.group_id,
        "title": args.title,
        "mode": args.mode,
        "search_seeds": list(args.search_seeds),
        "baseline_seeds": list(args.baseline_seeds) if args.baseline_seeds else None,
        "screen_seed": args.screen_seed,
        "confirm_seeds": list(args.confirm_seeds) if args.confirm_seeds else None,
        "search_trial_budget": args.search_trials,
        "search_seconds_budget": args.search_seconds_budget,
        "confirm_seconds_budget": args.confirm_seconds_budget,
        "trial_timeout_s": args.trial_timeout_s,
        "wall_time_s": args.wall_time_s,
        "max_gpu_memory_mb": args.max_gpu_memory_mb,
        "warm_start_count": args.warm_start,
        "include_reference": bool(args.include_reference),
        "experience_snapshot": str(snap_path),
        "fixed": fixed,
    }
    plan = build_paired_experiment(cfg, repo_root)
    if args.dry_run:
        preview = {k: v for k, v in plan.items() if k != "campaigns"}
        preview["campaign_ids"] = [c["campaign_id"] for c in plan["campaigns"]]
        print(json.dumps(preview, ensure_ascii=False, indent=2))
        return preview

    plan_path = out_dir / "experiment_plan.json"
    saved_plan = {k: v for k, v in plan.items() if k != "campaigns"}
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != saved_plan:
        raise ValueError(f"输出目录已有不同的实验计划：{plan_path}")
    ordered_specs = [c["spec"] for c in plan["campaigns"]]
    _run_service_campaigns(
        ordered_specs,
        repo_root=repo_root,
        autopilot_root=autopilot_root,
        console_root=console_root,
        module=args.module,
        poll_s=args.poll_s,
        img_digest=img_digest,
        snap_meta=snap_meta,
        per_campaign_timeout_s=float(plan["phase_budget"]["total_wall_time_s"]) + 600.0,
    )
    write_json(plan_path, saved_plan)
    comp = compare_campaigns(autopilot_root, plan["manifest"], repo_root=repo_root)
    written = write_comparison(comp, out_dir, generate_figures=True)
    # Also persist under runs/autopilot/comparisons/<group_id>/ so the console UI can inspect it directly.
    console_comp_dir = autopilot_root / "comparisons" / plan["group_id"]
    write_comparison(comp, console_comp_dir, generate_figures=True)
    print(f"[comparison] report written to {written['report_path']} (and {console_comp_dir})", flush=True)
    return {"comparison": comp, "written": written}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="AutoPilot small-sample calibration & Experiment A/B paired runner")
    ap.add_argument("command", choices=("calibration", "exp-a", "exp-b"), help="Workflow to run")
    ap.add_argument("--group-id", type=str, default=None, help="Shared experiment group ID")
    ap.add_argument("--title", type=str, default=None, help="Human-readable experiment title")
    ap.add_argument("--mode", choices=("dev", "formal"), default="dev")
    ap.add_argument("--dry-run", action="store_true", help="Preview search space, seeds, budgets, and varying factor only")
    ap.add_argument("--repo-root", type=str, default=str(ROOT))
    ap.add_argument("--autopilot-root", type=str, default=str(ROOT / "runs" / "autopilot"))
    ap.add_argument("--console-root", type=str, default=str(ROOT / "runs" / "console"))
    ap.add_argument("--out-dir", type=str, default=None, help="Output directory for comparison report & manifest")
    ap.add_argument("--module", type=str, default=TRAIN_MODULE, help="Training module (override with fake_train for CPU tests)")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--max-samples", type=int, default=1000)
    ap.add_argument("--val-size", type=int, default=100)
    ap.add_argument("--test-size", type=int, default=100)
    ap.add_argument("--split-kind", choices=("random", "time_block"), default="time_block")
    ap.add_argument("--block-size", type=int, default=20)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--base-width", type=int, default=64)
    ap.add_argument("--search-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--baseline-seeds", type=int, nargs="+", default=None)
    ap.add_argument("--screen-seed", type=int, default=None)
    ap.add_argument("--confirm-seeds", type=int, nargs="+", default=None)
    ap.add_argument("--search-trials", type=int, default=6)
    ap.add_argument("--warm-start", type=int, default=3)
    ap.add_argument("--include-reference", action="store_true")
    ap.add_argument("--trial-timeout-s", type=float, default=600.0)
    ap.add_argument("--wall-time-s", type=float, default=3600.0)
    ap.add_argument("--search-seconds-budget", type=float, default=None)
    ap.add_argument("--confirm-seconds-budget", type=float, default=None)
    ap.add_argument("--max-gpu-memory-mb", type=float, default=None)
    ap.add_argument("--experience-snapshot", type=str, default=None, help="Reuse an existing initial knowledge.jsonl snapshot")
    ap.add_argument("--poll-s", type=float, default=1.0)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    if args.out_dir is None:
        slug = args.group_id or f"{args.command}-{time.strftime('%Y%m%d-%H%M%S')}"
        args.out_dir = str(ROOT / "docs" / "experiments" / "semester_2026_fall" / "autopilot" / slug)
    if args.command == "calibration":
        run_calibration(args)
    elif args.command == "exp-a":
        run_paired(args, "feedback_ablation")
    elif args.command == "exp-b":
        run_paired(args, "search_ablation")


if __name__ == "__main__":
    main()
