"""Evidence: per-attempt summaries, versioned judgment/evidence contract, and the campaign view
the specialists, Verifier, Planner, and Console read. Every number keeps the file/step/line it came from,
so any Finding, Verdict, or UI display can trace back to raw records."""

from __future__ import annotations

import json
import math
import re
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from apps.common.gpu_lock import acquired_unix_s
from apps.train.common.outcome import FAILURE_CATEGORIES, categorized_failure

from .files import clean, read_json, read_jsonl, write_json
from .provenance import file_hash

WARMUP_STEPS = 3
THERMAL_LIMIT_C = 83.0
# A sample is at the power cap when it draws this share of the limit enforced at that moment; the enforced
# limit moves with the platform's power management (60-80 W on the RTX 4060 laptop), so never a fixed value.
POWER_LIMIT_SHARE = 0.97

ATTEMPT_VERDICT_SCHEMA_VERSION = 1
ATTEMPT_VERDICT_FILENAME = "attempt_verdict.json"
DECISION_VERDICTS = ("pass", "early_stop", "fail")
VERIFICATION_STATUSES = ("valid", "invalid", "failed", "early_stop", "cancelled")
PROVENANCE_VALUES = ("recorded", "backfilled", "historical_record", "replayed_by_current_rules", "mixed")
RUN_ID_PATTERN = re.compile(r"^autopilot/([^/]+)/([^/]+)/attempt-([0-9]+)$")

METRIC_UNITS: dict[str, str] = {
    "val_angle_mae": "rad",
    "val_angle_mae_final": "rad",
    "best_val_angle_mae": "rad",
    "val_loss": "mse/2",
    "best_loss": "mse/2",
    "last_train_loss": "mse/2",
    "first_train_loss": "mse/2",
    "peak_train_loss": "mse/2",
    "best_epoch": "epoch",
    "throughput_sps": "samples/s",
    "step_ms_median": "ms",
    "data_share": "ratio",
    "gpu_util_median": "pct",
    "gpu_mem_peak_mb": "MiB",
    "gpu_mem_total_mb": "MiB",
    "gpu_temp_max_c": "C",
    "gpu_power_max_w": "W",
    "run_s": "s",
    "lock_wait_s": "s",
}

REQUIRED_ATTEMPT_VERDICT_KEYS = (
    "schema_version",
    "provenance",
    "run_id",
    "judgment_round",
    "config",
    "metrics",
    "observation",
    "inference",
    "unknowns",
    "decision",
    "verification",
    "budget",
    "stop",
    "rollback_target",
)


def _median(values):
    values = [v for v in values if v is not None and not isinstance(v, bool) and isinstance(v, (int, float))
              and math.isfinite(v)]
    return statistics.median(values) if values else None


def _finite_number(value: Any) -> int | float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return None


def make_run_id(campaign_id: str, trial_id: str, attempt: int) -> str:
    return f"autopilot/{campaign_id}/{trial_id}/attempt-{int(attempt)}"


def parse_run_id(run_id: str | None) -> dict | None:
    if not isinstance(run_id, str):
        return None
    match = RUN_ID_PATTERN.fullmatch(run_id.strip())
    if not match:
        return None
    return {"campaign_id": match.group(1), "trial_id": match.group(2), "attempt": int(match.group(3))}


def _relative_posix(path: str | Path, campaign_dir: Path | None) -> tuple[str, str | None]:
    raw = Path(path)
    abs_str: str | None = None
    if raw.is_absolute():
        abs_str = str(raw)
        if campaign_dir is not None:
            try:
                rel = raw.resolve().relative_to(Path(campaign_dir).resolve()).as_posix()
                return rel, abs_str
            except ValueError:
                pass
        return raw.as_posix(), abs_str
    rel_posix = raw.as_posix()
    if campaign_dir is not None:
        abs_str = str(Path(campaign_dir) / raw)
    return rel_posix, abs_str


def make_evidence_ref(
    file: str | Path,
    *,
    step: int | None = None,
    line: int | None = None,
    field: str | None = None,
    value: Any = None,
    note: str | None = None,
    abs_path: str | Path | None = None,
    campaign_dir: Path | None = None,
) -> dict:
    """Canonical pointer to a raw evidence file, optionally pinpointing step, 1-based line, and field."""
    rel, inferred_abs = _relative_posix(file, campaign_dir)
    resolved_abs = str(abs_path) if abs_path is not None else inferred_abs
    return {
        "file": rel,
        "abs_path": resolved_abs,
        "step": int(step) if isinstance(step, int) and not isinstance(step, bool) else None,
        "line": int(line) if isinstance(line, int) and not isinstance(line, bool) else None,
        "field": field,
        "value": clean(value),
        "note": note,
    }


def make_metric(
    value: Any,
    *,
    unit: str,
    source: str | None = None,
    evidence_ref: dict | None = None,
) -> dict:
    """Finite numeric metric entry with unit, source string, and optional raw evidence_ref."""
    return {
        "value": _finite_number(value),
        "unit": str(unit),
        "source": source,
        "evidence_ref": evidence_ref,
    }


def make_unknown(field: str, reason: str, *, source: str | None = None) -> dict:
    """Explicit record for a missing or unmeasured field; value is always kept null."""
    return {"field": str(field), "reason": str(reason), "value": None, "source": source}


def read_jsonl_indexed(path: str | Path) -> list[tuple[int, dict]]:
    """Read complete JSONL rows paired with their 1-indexed file line numbers."""
    rows: list[tuple[int, dict]] = []
    try:
        with Path(path).open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.endswith("\n"):
                    break
                try:
                    parsed = json.loads(line)
                except ValueError:
                    continue
                if isinstance(parsed, dict):
                    rows.append((line_no, parsed))
    except OSError:
        pass
    return rows


def summarize_ranks(run_dir: Path) -> dict | None:
    """Data-parallel runs (``apps.train --distributed``): per-rank step times from ``rank-*/steps.jsonl``.

    Ranks run concurrently, so the aggregate throughput is the sum of the per-rank rates. Synchronous
    training makes every rank's wall time equal (the fast ones wait), so stragglers show in the compute time
    (step wall time minus gradient synchronisation and update confirmation).
    """
    files = sorted(Path(run_dir).glob("rank-*/steps.jsonl"))
    if not files:
        return None
    ranks, rate = [], 0.0
    wall_total = sync_total = data_total = 0.0
    for path in files:
        rows = read_jsonl(path)
        steady = rows[WARMUP_STEPS:] if len(rows) > 2 * WARMUP_STEPS else rows
        if not steady:
            continue
        wall = [float(r.get("step_wall_s") or 0.0) for r in steady]
        sync = [float(r.get("gradient_sync_s") or 0.0) + float(r.get("update_confirm_s") or 0.0) for r in steady]
        data = [float(r.get("data_s") or 0.0) for r in steady]
        samples = sum(int(r.get("n_samples") or 0) for r in steady)
        if sum(wall) > 0:
            rate += samples / sum(wall)
        ranks.append({"rank": steady[0].get("rank"), "steps": len(steady),
                      "step_ms_median": _median(wall) * 1000.0,
                      "sync_ms_median": _median(sync) * 1000.0,
                      "compute_ms_median": _median([w - s for w, s in zip(wall, sync)]) * 1000.0})
        wall_total, sync_total, data_total = wall_total + sum(wall), sync_total + sum(sync), data_total + sum(data)
    if not ranks or wall_total <= 0:
        return None
    compute = [r["compute_ms_median"] for r in ranks]
    mean = statistics.fmean(compute)
    return {"workers": len(ranks), "ranks": ranks, "throughput_sps": rate,
            "sync_share": sync_total / wall_total, "data_share": data_total / wall_total,
            "rank_step_cv": statistics.pstdev(compute) / mean if len(compute) > 1 and mean > 0 else 0.0}


def _summarize_attempt_from_rows(
    run_dir: Path,
    result: dict,
    metric_rows: list[dict],
    resource_rows: list[dict],
) -> dict:
    steps = [r for r in metric_rows if r.get("kind") == "step"]
    steady = steps[WARMUP_STEPS:] if len(steps) > 2 * WARMUP_STEPS else steps
    out: dict = {"run_dir": str(run_dir), "steps": len(steps), "sources": {
        "metrics": "metrics.jsonl", "resources": "resources.jsonl", "result": "result.json"}}
    if steady:
        data_ms = sum(float(r.get("data_load_ms") or 0.0) for r in steady)
        step_ms = sum(float(r.get("step_time_ms") or 0.0) for r in steady)
        samples = sum(int(r.get("batch_size") or 0) for r in steady)
        out["data_share"] = data_ms / (data_ms + step_ms) if data_ms + step_ms > 0 else None
        out["throughput_sps"] = samples / ((data_ms + step_ms) / 1000.0) if data_ms + step_ms > 0 else None
        out["compute_sps"] = samples / (step_ms / 1000.0) if step_ms > 0 else None
        out["step_ms_median"] = _median([r.get("step_time_ms") for r in steady])
        out["data_ms_median"] = _median([r.get("data_load_ms") for r in steady])
        timed = [r for r in steady if "forward_ms" in r]
        if timed:
            out["phase_ms"] = {phase: _median([r.get(f"{phase}_ms") for r in timed])
                               for phase in ("forward", "backward", "optimizer")}
            overhead = []
            for r in timed:
                gpu_ms = sum(float(r.get(f"{p}_ms") or 0.0) for p in ("forward", "backward", "optimizer"))
                if r.get("step_time_ms"):
                    overhead.append(max(0.0, 1.0 - gpu_ms / float(r["step_time_ms"])))
            out["host_overhead_share"] = _median(overhead)
        start, end = steady[0].get("unix_s"), steady[-1].get("unix_s")
    else:
        start = end = None

    window = [r for r in resource_rows if start is None or (start - 1.0 <= (r.get("unix_s") or 0) <= end + 1.0)]
    out["gpu_util_median"] = _median([r.get("gpu_utilization_pct") for r in window])
    out["gpu_util_samples"] = sum(1 for r in window if r.get("gpu_utilization_pct") is not None)
    temps = [r.get("gpu_temperature_c") for r in window if r.get("gpu_temperature_c") is not None]
    powers = [r.get("gpu_power_w") for r in window if r.get("gpu_power_w") is not None]
    pairs = [(gpu.get("power_w"), gpu.get("power_limit_w")) for r in window for gpu in (r.get("gpus") or [])[:1]]
    pairs = [(p, lim) for p, lim in pairs if p is not None and lim]
    out["temp_max_c"] = max(temps) if temps else None
    out["power_max_w"] = max(powers) if powers else None
    out["power_limit_w"] = max(lim for _, lim in pairs) if pairs else None
    out["power_limit_min_w"] = min(lim for _, lim in pairs) if pairs else None
    hot = sum(1 for t in temps if t >= THERMAL_LIMIT_C)
    capped = sum(1 for p, lim in pairs if p >= POWER_LIMIT_SHARE * lim)
    out["power_capped_share"] = capped / len(pairs) if pairs else None
    out["thermal_limited"] = bool(temps and hot / len(temps) > 0.2)
    out["power_limited"] = bool(pairs and capped / len(pairs) > 0.2)
    out["throttled"] = out["thermal_limited"] or out["power_limited"]

    memory = result.get("memory") or {}
    peak, total = memory.get("peak_pool_mb"), memory.get("device_total_mb")
    used = [r.get("gpu_memory_mib") for r in window if r.get("gpu_memory_mib") is not None]
    # Device-wide use (other processes included): what is left for more processes on the same GPU.
    out["device_mem_max_mb"] = max(used) if used else None
    if peak is None:
        peak = max(used) if used else None
        for r in window:
            for gpu in r.get("gpus") or []:
                total = gpu.get("memory_total_mib") or total
        out["mem_source"] = "nvml_device" if peak is not None else None
    else:
        out["mem_source"] = memory.get("source")
    out["mem_peak_mb"], out["mem_total_mb"] = peak, total
    out["mem_share"] = peak / total if peak is not None and total else None
    device = out["device_mem_max_mb"]
    out["device_mem_share"] = device / total if device is not None and total else None
    ranks = summarize_ranks(run_dir)
    if ranks is not None:
        # The lead rank's metrics.jsonl counts only its own shard; the rank files describe the whole run.
        out["distributed"] = ranks
        out["throughput_sps"], out["data_share"] = ranks["throughput_sps"], ranks["data_share"]
        out["sources"]["ranks"] = "rank-*/steps.jsonl"
    out["lock_acquired_unix_s"] = acquired_unix_s(run_dir)
    out["samples_per_s_reported"] = (result.get("throughput") or {}).get("samples_per_s")
    transfer = result.get("transfer")
    if transfer:
        report, freeze = transfer.get("load_report") or {}, transfer.get("freeze") or {}
        out["transfer"] = {
            "arch": transfer.get("arch"), "freeze_stages": transfer.get("freeze_stages"),
            "frozen": freeze.get("frozen"), "trainable_values": freeze.get("trainable_values"),
            "frozen_values": freeze.get("frozen_values"), "frozen_unchanged": transfer.get("frozen_unchanged"),
            "frozen_sha256": (transfer.get("frozen_after") or {}).get("sha256"),
            "loaded": report.get("loaded"), "expected": report.get("expected"),
            "success_rate": report.get("success_rate"), "missing": len(report.get("missing") or []),
            "replaced_head": [r.get("source") for r in report.get("replaced_head") or []],
            "source_sha256": (report.get("source") or {}).get("source_sha256"), "npz_sha256": report.get("npz_sha256"),
            "input_norm": transfer.get("input_norm"), "probe": transfer.get("probe")}
        out["sources"]["transfer"] = "result.json#transfer"
    return out


def summarize_attempt(run_dir: Path) -> dict:
    """Throughput, data-loading share, GPU utilisation, memory and phase timings of one attempt."""
    run_dir = Path(run_dir)
    result = read_json(run_dir / "result.json") or {}
    metric_rows = read_jsonl(run_dir / "metrics.jsonl")
    resource_rows = read_jsonl(run_dir / "resources.jsonl")
    return _summarize_attempt_from_rows(run_dir, result, metric_rows, resource_rows)


def inspect_attempt_states(run_dir: Path, attempt_no: int | None = None) -> list[dict]:
    """Read-only inspection of any TrainingState snapshots still present under ``<run_dir>/states``."""
    states_root = Path(run_dir) / "states"
    if not states_root.is_dir():
        return []
    out: list[dict] = []
    try:
        from MyFlows.utils.checkpoint import TrainingStateError, verify_training_state
    except Exception:  # pragma: no cover - defensive import fallback
        verify_training_state = None
        TrainingStateError = Exception

    for child in sorted(states_root.iterdir()):
        if not child.is_dir() or not child.name.startswith("step-"):
            continue
        manifest_path = child / "manifest.json"
        manifest = read_json(manifest_path) or {}
        step = manifest.get("global_step")
        if step is None:
            suffix = child.name.removeprefix("step-")
            step = int(suffix) if suffix.isdigit() else None
        verified: bool | None = None
        verify_reason: str | None = None
        if verify_training_state is not None:
            try:
                verify_training_state(child)
                verified = True
                verify_reason = "manifest_and_checksums_verified"
            except (TrainingStateError, OSError, ValueError) as exc:
                verified = False
                verify_reason = str(exc)
        out.append({
            "step": step,
            "attempt": attempt_no,
            "path": str(child),
            "verified": verified,
            "cleaned": False,
            "manifest_sha256": file_hash(manifest_path),
            "reason": verify_reason,
            "source": "states_dir",
        })
    return sorted(out, key=lambda item: (item["step"] if item["step"] is not None else -1))


def _scan_train_log(log_path: Path, campaign_dir: Path | None) -> list[dict]:
    if not log_path.is_file():
        return []
    markers = ("检测到暂停文件", "OutOfMemoryError", "显存不足", "NonFiniteLossError", "非有限 loss",
               "Traceback", "Early stopping", "早停")
    citations: list[dict] = []
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line_no, raw in enumerate(handle, start=1):
                text = raw.strip()
                if not text:
                    continue
                if any(marker.lower() in text.lower() for marker in markers):
                    citations.append(make_evidence_ref(
                        log_path, line=line_no, field="log_line", value=text[:240],
                        note="训练日志关键行", campaign_dir=campaign_dir,
                    ))
                    if len(citations) >= 5:
                        break
    except OSError:
        pass
    return citations


def extract_attempt_observations(
    run_dir: str | Path,
    *,
    attempt: dict | None = None,
    campaign_dir: Path | None = None,
    log_path: Path | None = None,
    _indexed_metrics: list[tuple[int, dict]] | None = None,
    _indexed_resources: list[tuple[int, dict]] | None = None,
) -> dict:
    """Single-pass extraction of metrics (with units & sources), facts, raw citations, and unknowns."""
    run_dir = Path(run_dir)
    attempt = attempt or {}
    result_path = run_dir / "result.json"
    metrics_path = run_dir / "metrics.jsonl"
    resources_path = run_dir / "resources.jsonl"
    command_path = run_dir / "command.json"
    resolved_log = Path(log_path) if log_path is not None else (run_dir / "train.log")

    result = read_json(result_path)
    result_dict = result if isinstance(result, dict) else {}
    command = read_json(command_path)
    indexed_metrics = _indexed_metrics if _indexed_metrics is not None else read_jsonl_indexed(metrics_path)
    indexed_resources = _indexed_resources if _indexed_resources is not None else read_jsonl_indexed(resources_path)

    metric_rows = [row for _, row in indexed_metrics]
    resource_rows = [row for _, row in indexed_resources]
    summary = _summarize_attempt_from_rows(run_dir, result_dict, metric_rows, resource_rows)

    step_entries = [(line_no, row) for line_no, row in indexed_metrics if row.get("kind") == "step"]
    step_line_by_step: dict[int, tuple[int, dict]] = {}
    for line_no, row in step_entries:
        step = row.get("step")
        if isinstance(step, int) and not isinstance(step, bool) and step not in step_line_by_step:
            step_line_by_step[step] = (line_no, row)

    citations: list[dict] = []
    first_step = last_step = peak_loss_step = nonfinite_step = None
    first_loss = last_loss = peak_loss = None
    first_loss_ref = last_loss_ref = peak_loss_ref = None

    if step_entries:
        first_line, first_row = step_entries[0]
        last_line, last_row = step_entries[-1]
        first_step = first_row.get("step") if isinstance(first_row.get("step"), int) else None
        last_step = last_row.get("step") if isinstance(last_row.get("step"), int) else None
        first_loss = _finite_number(first_row.get("loss"))
        last_loss = _finite_number(last_row.get("loss"))
        first_loss_ref = make_evidence_ref(
            metrics_path, step=first_step, line=first_line, field="loss", value=first_loss,
            note="首步训练 loss", campaign_dir=campaign_dir,
        )
        citations.append(first_loss_ref)
        if last_line != first_line:
            last_loss_ref = make_evidence_ref(
                metrics_path, step=last_step, line=last_line, field="loss", value=last_loss,
                note="末步训练 loss", campaign_dir=campaign_dir,
            )
            citations.append(last_loss_ref)
        else:
            last_loss_ref = first_loss_ref

        best_peak: tuple[float, int, int | None] | None = None
        for line_no, row in step_entries:
            raw_loss = row.get("loss")
            step = row.get("step") if isinstance(row.get("step"), int) else None
            if raw_loss is None or not isinstance(raw_loss, (int, float)) or not math.isfinite(raw_loss):
                if nonfinite_step is None:
                    nonfinite_step = step
                    citations.append(make_evidence_ref(
                        metrics_path, step=step, line=line_no, field="loss", value=str(raw_loss),
                        note="首次非有限 loss", campaign_dir=campaign_dir,
                    ))
                continue
            val = float(raw_loss)
            if best_peak is None or val > best_peak[0]:
                best_peak = (val, line_no, step)
        if best_peak is not None:
            peak_loss, peak_line, peak_loss_step = best_peak
            peak_loss_ref = make_evidence_ref(
                metrics_path, step=peak_loss_step, line=peak_line, field="loss", value=peak_loss,
                note="最高训练 loss", campaign_dir=campaign_dir,
            )
            if peak_line not in (first_line, last_line):
                citations.append(peak_loss_ref)

    # Cite online stop / failure step and anomaly start step if present in metrics.jsonl
    failure = attempt.get("failure") or result_dict.get("failure") or {}
    online_stop = attempt.get("online_stop") or {}
    for key, label in (("step", "触发停止步"), ("since_step", "异常起始步")):
        target_step = failure.get(key) if isinstance(failure.get(key), int) else online_stop.get(key)
        if isinstance(target_step, int) and target_step in step_line_by_step:
            line_no, row = step_line_by_step[target_step]
            if not any(c["file"].endswith("metrics.jsonl") and c["line"] == line_no for c in citations):
                citations.append(make_evidence_ref(
                    metrics_path, step=target_step, line=line_no, field="loss",
                    value=_finite_number(row.get("loss")), note=label, campaign_dir=campaign_dir,
                ))

    # Peak GPU memory sample from resources.jsonl
    res_peak_ref = None
    if indexed_resources:
        best_mem: tuple[float, int] | None = None
        for line_no, row in indexed_resources:
            mem = _finite_number(row.get("gpu_memory_mib"))
            if mem is not None and (best_mem is None or float(mem) > best_mem[0]):
                best_mem = (float(mem), line_no)
        if best_mem is not None:
            res_peak_ref = make_evidence_ref(
                resources_path, line=best_mem[1], field="gpu_memory_mib", value=best_mem[0],
                note="整卡显存峰值采样", campaign_dir=campaign_dir,
            )
            citations.append(res_peak_ref)

    exit_code = result_dict.get("exit_code")
    if exit_code is None:
        exit_code = attempt.get("returncode")
    exit_code = int(exit_code) if isinstance(exit_code, int) and not isinstance(exit_code, bool) else None

    result_metrics = result_dict.get("metrics") or {}
    val_angle_mae = _finite_number(result_metrics.get("val_angle_mae"))
    if result is not None:
        citations.append(make_evidence_ref(
            result_path, step=result_dict.get("global_step") or last_step, field="status",
            value=result_dict.get("status"), note=f"result.json (exit_code={exit_code})",
            campaign_dir=campaign_dir,
        ))
        if val_angle_mae is not None:
            citations.append(make_evidence_ref(
                result_path, step=result_dict.get("global_step") or last_step, field="metrics.val_angle_mae",
                value=val_angle_mae, note="验证集转向 MAE", campaign_dir=campaign_dir,
            ))

    citations.extend(_scan_train_log(resolved_log, campaign_dir))

    timing = result_dict.get("timing") or {}
    run_s = _finite_number(attempt.get("run_s"))
    if run_s is None:
        run_s = _finite_number(timing.get("run_s"))
    lock_wait_s = _finite_number(attempt.get("lock_wait_s"))
    if lock_wait_s is None:
        lock_wait_s = _finite_number(timing.get("lock_wait_s"))

    result_val_ref = (
        make_evidence_ref(result_path, field="metrics.val_angle_mae", value=val_angle_mae, campaign_dir=campaign_dir)
        if result is not None else None
    )
    mem_peak = _finite_number(summary.get("mem_peak_mb"))
    mem_source = "result.json#memory.peak_pool_mb" if (result_dict.get("memory") or {}).get("peak_pool_mb") is not None else (
        "resources.jsonl#gpu_memory_mib" if mem_peak is not None else None
    )
    mem_ref = (
        make_evidence_ref(result_path, field="memory.peak_pool_mb", value=mem_peak, campaign_dir=campaign_dir)
        if mem_source == "result.json#memory.peak_pool_mb" else res_peak_ref
    )

    metrics: dict[str, dict] = {
        "val_angle_mae": make_metric(
            val_angle_mae, unit=METRIC_UNITS["val_angle_mae"],
            source="result.json#metrics.val_angle_mae" if val_angle_mae is not None else None,
            evidence_ref=result_val_ref if val_angle_mae is not None else None,
        ),
        "val_angle_mae_final": make_metric(
            result_metrics.get("val_angle_mae_final"), unit=METRIC_UNITS["val_angle_mae_final"],
            source="result.json#metrics.val_angle_mae_final" if _finite_number(result_metrics.get("val_angle_mae_final")) is not None else None,
        ),
        "best_val_angle_mae": make_metric(
            result_metrics.get("best_val_angle_mae"), unit=METRIC_UNITS["best_val_angle_mae"],
            source="result.json#metrics.best_val_angle_mae" if _finite_number(result_metrics.get("best_val_angle_mae")) is not None else None,
        ),
        "val_loss": make_metric(
            result_metrics.get("val_loss"), unit=METRIC_UNITS["val_loss"],
            source="result.json#metrics.val_loss" if _finite_number(result_metrics.get("val_loss")) is not None else None,
        ),
        "best_loss": make_metric(
            result_metrics.get("best_loss"), unit=METRIC_UNITS["best_loss"],
            source="result.json#metrics.best_loss" if _finite_number(result_metrics.get("best_loss")) is not None else None,
        ),
        "last_train_loss": make_metric(
            result_metrics.get("last_train_loss") if _finite_number(result_metrics.get("last_train_loss")) is not None else last_loss,
            unit=METRIC_UNITS["last_train_loss"],
            source=("result.json#metrics.last_train_loss" if _finite_number(result_metrics.get("last_train_loss")) is not None
                    else ("metrics.jsonl#loss" if last_loss is not None else None)),
            evidence_ref=last_loss_ref if _finite_number(result_metrics.get("last_train_loss")) is None else None,
        ),
        "first_train_loss": make_metric(
            first_loss, unit=METRIC_UNITS["first_train_loss"],
            source="metrics.jsonl#loss" if first_loss is not None else None,
            evidence_ref=first_loss_ref,
        ),
        "peak_train_loss": make_metric(
            peak_loss, unit=METRIC_UNITS["peak_train_loss"],
            source="metrics.jsonl#loss" if peak_loss is not None else None,
            evidence_ref=peak_loss_ref,
        ),
        "best_epoch": make_metric(
            result_metrics.get("best_epoch"), unit=METRIC_UNITS["best_epoch"],
            source="result.json#metrics.best_epoch" if _finite_number(result_metrics.get("best_epoch")) is not None else None,
        ),
        "throughput_sps": make_metric(
            summary.get("throughput_sps"), unit=METRIC_UNITS["throughput_sps"],
            source="metrics.jsonl" if _finite_number(summary.get("throughput_sps")) is not None else None,
        ),
        "step_ms_median": make_metric(
            summary.get("step_ms_median"), unit=METRIC_UNITS["step_ms_median"],
            source="metrics.jsonl#step_time_ms" if _finite_number(summary.get("step_ms_median")) is not None else None,
        ),
        "data_share": make_metric(
            summary.get("data_share"), unit=METRIC_UNITS["data_share"],
            source="metrics.jsonl" if _finite_number(summary.get("data_share")) is not None else None,
        ),
        "gpu_util_median": make_metric(
            summary.get("gpu_util_median"), unit=METRIC_UNITS["gpu_util_median"],
            source="resources.jsonl#gpu_utilization_pct" if _finite_number(summary.get("gpu_util_median")) is not None else None,
        ),
        "gpu_mem_peak_mb": make_metric(
            mem_peak, unit=METRIC_UNITS["gpu_mem_peak_mb"],
            source=mem_source,
            evidence_ref=mem_ref,
        ),
        "gpu_mem_total_mb": make_metric(
            summary.get("mem_total_mb"), unit=METRIC_UNITS["gpu_mem_total_mb"],
            source=mem_source if _finite_number(summary.get("mem_total_mb")) is not None else None,
        ),
        "gpu_temp_max_c": make_metric(
            summary.get("temp_max_c"), unit=METRIC_UNITS["gpu_temp_max_c"],
            source="resources.jsonl#gpu_temperature_c" if _finite_number(summary.get("temp_max_c")) is not None else None,
        ),
        "gpu_power_max_w": make_metric(
            summary.get("power_max_w"), unit=METRIC_UNITS["gpu_power_max_w"],
            source="resources.jsonl#gpu_power_w" if _finite_number(summary.get("power_max_w")) is not None else None,
        ),
        "run_s": make_metric(
            run_s, unit=METRIC_UNITS["run_s"],
            source="result.json#timing.run_s" if _finite_number(timing.get("run_s")) is not None else (
                "trial.json#attempts.run_s" if run_s is not None else None),
        ),
        "lock_wait_s": make_metric(
            lock_wait_s, unit=METRIC_UNITS["lock_wait_s"],
            source="result.json#timing.lock_wait_s" if _finite_number(timing.get("lock_wait_s")) is not None else (
                "trial.json#attempts.lock_wait_s" if lock_wait_s is not None else None),
        ),
    }

    samples = result_dict.get("samples") or {}
    backend = result_dict.get("backend") or {}
    steps_completed = result_dict.get("steps")
    if not isinstance(steps_completed, int):
        steps_completed = len(step_entries)
    epochs_completed = result_dict.get("epochs_completed")
    if not isinstance(epochs_completed, int):
        epochs_list = result_dict.get("epochs") or []
        epochs_completed = len(epochs_list) if result is not None else None

    facts = {
        "status": attempt.get("status") or result_dict.get("status") or "unknown",
        "cause": attempt.get("cause") or (command or {}).get("cause") or "first",
        "exit_code": exit_code,
        "steps_completed": steps_completed,
        "first_step": first_step,
        "last_step": last_step,
        "first_loss": first_loss,
        "last_loss": last_loss,
        "peak_loss": peak_loss,
        "peak_loss_step": peak_loss_step,
        "nonfinite_step": nonfinite_step,
        "epochs_completed": epochs_completed,
        "stopped_early": result_dict.get("stopped_early") if result is not None else None,
        "stopped_by_file": result_dict.get("stopped_by_file") if result is not None else None,
        "samples_train": samples.get("train"),
        "samples_val": samples.get("val"),
        "samples_trained": samples.get("trained"),
        "samples_expected": samples.get("expected_trained"),
        "gpu_mem_peak_mb": mem_peak,
        "gpu_mem_source": summary.get("mem_source"),
        "gpu_util_median_pct": _finite_number(summary.get("gpu_util_median")),
        "throttled": summary.get("throttled"),
        "backend_requested": backend.get("requested"),
        "backend_actual": backend.get("actual"),
        "run_s": run_s,
        "lock_wait_s": lock_wait_s,
        "resumed_from": result_dict.get("resume"),
        "result_present": result is not None,
        "metrics_present": metrics_path.is_file() and bool(step_entries),
        "resources_present": resources_path.is_file() and bool(indexed_resources),
        "log_present": resolved_log.is_file(),
    }

    unknowns: list[dict] = []
    if result is None:
        unknowns.append(make_unknown(
            "result.json", "尝试目录缺少 result.json（训练进程异常结束或尚未完成写回）", source="result.json"
        ))
    if metrics["val_angle_mae"]["value"] is None:
        if result is not None and (epochs_completed == 0 or result_dict.get("stopped_by_file")):
            reason = f"训练在第 {last_step or steps_completed} 步提前停止（未完成第 1 个 epoch），尚无验证集 val_angle_mae"
        elif result is None:
            reason = "缺少 result.json，无法获取验证集 val_angle_mae"
        else:
            reason = "result.json 中 val_angle_mae 为空或非有限值"
        unknowns.append(make_unknown("metrics.val_angle_mae", reason, source="result.json#metrics.val_angle_mae"))
    if not step_entries:
        unknowns.append(make_unknown("observation.steps", "metrics.jsonl 缺失或无 step 记录", source="metrics.jsonl"))
    if metrics["gpu_util_median"]["value"] is None:
        unknowns.append(make_unknown("metrics.gpu_util_median", "resources.jsonl 缺失或无有效 GPU 利用率采样",
                                     source="resources.jsonl"))
    if metrics["gpu_mem_peak_mb"]["value"] is None:
        unknowns.append(make_unknown("metrics.gpu_mem_peak_mb", "显存采样不可用（result.json 与 resources.jsonl 均无峰值）",
                                     source="resources.jsonl"))
    if exit_code is None:
        unknowns.append(make_unknown("observation.facts.exit_code", "未捕获进程退出码", source="trial.json"))
    if lock_wait_s is None:
        unknowns.append(make_unknown("metrics.lock_wait_s", "未记录 GPU 锁等待时长", source="result.json#timing"))

    return {
        "metrics": metrics,
        "observation": {"facts": facts, "citations": citations},
        "unknowns": unknowns,
        "summary": summary,
        "result": result,
        "command": command,
        "step_lines": step_line_by_step,
        "indexed_metrics": indexed_metrics,
        "indexed_resources": indexed_resources,
    }


def _dedupe_unknowns(entries: list[dict]) -> list[dict]:
    seen: dict[str, dict] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("field"):
            continue
        field_name = str(entry["field"])
        if field_name not in seen:
            seen[field_name] = {
                "field": field_name,
                "reason": str(entry.get("reason") or "未记录"),
                "value": None,
                "source": entry.get("source"),
            }
    return list(seen.values())


def _default_checks(
    *,
    result_present: bool,
    metrics_present: bool,
    verification_status: str,
    reasons: list[str],
    failure: dict | None,
) -> dict:
    completeness_ok = result_present and metrics_present
    anomaly_ok = failure is None and verification_status != "failed"
    consistency_ok = (verification_status in ("valid", "early_stop")) if result_present else False
    archiving_ok = result_present or metrics_present
    return {
        "completeness": {
            "passed": completeness_ok,
            "details": "必需的 result.json 与 metrics.jsonl 完整" if completeness_ok else "缺少 result.json 或 metrics.jsonl",
        },
        "consistency": {
            "passed": consistency_ok,
            "details": "划分、样本数与后端核验一致" if consistency_ok else ("；".join(reasons) or "未通过一致性核验"),
        },
        "anomaly": {
            "passed": anomaly_ok,
            "details": "未触发数值或运行时异常" if anomaly_ok else str((failure or {}).get("message") or "检测到异常"),
        },
        "reproduction": {
            "passed": None,
            "details": "not_scheduled",
        },
        "archiving": {
            "passed": archiving_ok,
            "details": "原始运行目录与指标文件已落盘" if archiving_ok else "缺少可归档的运行证据",
        },
    }


def build_attempt_verdict(
    *,
    campaign_id: str,
    trial: dict,
    attempt: dict,
    spec: dict,
    split: dict | None = None,
    verdict: dict | None = None,
    decision: dict | None = None,
    inference: dict | None = None,
    budget: dict | None = None,
    stop: dict | None = None,
    rollback_target: dict | None = None,
    verification: dict | None = None,
    unknowns: list[dict] | None = None,
    judgment_round: int = 1,
    counters: dict | None = None,
    evaluator: dict | None = None,
    provenance: str = "recorded",
    field_provenance: dict | None = None,
    campaign_dir: Path | None = None,
    checkpoint_states: list[dict] | None = None,
    run_dir: str | Path | None = None,
    _observations: dict | None = None,
) -> dict:
    """Build a schema-v1 per-attempt judgment/evidence record containing all Work-1 shared fields."""
    trial_id = str(trial["trial_id"])
    attempt_no = int(attempt["attempt"])
    run_id = make_run_id(campaign_id, trial_id, attempt_no)
    resolved_run_dir = Path(run_dir) if run_dir is not None else Path(attempt.get("run_dir") or ".")
    obs_bundle = _observations or extract_attempt_observations(
        resolved_run_dir, attempt=attempt, campaign_dir=campaign_dir,
    )
    metrics = obs_bundle["metrics"]
    observation = obs_bundle["observation"]
    facts = observation["facts"]
    result = obs_bundle.get("result") or {}
    command = obs_bundle.get("command") or {}
    step_lines = obs_bundle.get("step_lines") or {}

    if checkpoint_states is None:
        checkpoint_states = inspect_attempt_states(resolved_run_dir, attempt_no=attempt_no)
    facts["checkpoint_states"] = checkpoint_states

    # Config section (requested vs effective params, train seed, split, evaluator fingerprint)
    requested_params = dict(trial.get("params") or {})
    overrides = dict(attempt.get("overrides") or command.get("overrides") or {})
    effective_p = dict(requested_params)
    for k, v in overrides.items():
        if k != "resume_state":
            effective_p[k] = v
    resolved_args = dict(command.get("args") or trial.get("resolved_args") or {})
    for k, v in overrides.items():
        resolved_args[k] = v
    train_seed = effective_p.get("seed")
    if train_seed is None:
        train_seed = resolved_args.get("seed")
    if train_seed is None:
        train_seed = (result.get("config") or {}).get("seed")

    split_info = dict(split or {})
    res_data = result.get("data") or {}
    split_summary = {
        "split_file": split_info.get("split_file") or res_data.get("split_file") or resolved_args.get("split_file"),
        "split_hash": split_info.get("split_hash"),
        "val_hash": split_info.get("val_hash") or res_data.get("val_hash"),
        "test_hash": split_info.get("test_hash"),
        "kind": split_info.get("kind"),
        "train_count": split_info.get("train_count") or (result.get("samples") or {}).get("train"),
        "val_count": split_info.get("val_count") or (result.get("samples") or {}).get("val"),
        "test_count": split_info.get("test_count"),
        "data_hash": split_info.get("data_hash") or res_data.get("data_hash"),
        "image_content_digest": split_info.get("image_content_digest"),
    }
    config = {
        "requested_params": requested_params,
        "effective_params": effective_p,
        "resolved_args": resolved_args,
        "overrides": overrides,
        "train_seed": int(train_seed) if isinstance(train_seed, int) and not isinstance(train_seed, bool) else None,
        "split": split_summary,
        "code_hash": attempt.get("code_hash") or trial.get("code_hash"),
        "evaluator_fingerprint": evaluator,
        "fingerprint": trial.get("fingerprint"),
    }

    all_unknowns = list(obs_bundle["unknowns"])
    if evaluator is None:
        all_unknowns.append(make_unknown(
            "config.evaluator_fingerprint", "未记录评测器指纹（历史档案或训练阶段尚未调用评测器）", source="provenance",
        ))
    if split_summary.get("image_content_digest") is None:
        all_unknowns.append(make_unknown(
            "config.split.image_content_digest", "未记录图像内容摘要（历史档案仅保存清单 data_hash）", source="provenance",
        ))
    if unknowns:
        all_unknowns.extend(unknowns)

    # Stop section
    failure = categorized_failure(attempt.get("failure") or result.get("failure"))
    online_stop = attempt.get("online_stop")
    if stop is None:
        stopped_early = bool(result.get("stopped_early"))
        stopped_by_file = bool(result.get("stopped_by_file"))
        if online_stop or (failure and failure.get("source") == "online"):
            stop_step = (online_stop or failure or {}).get("step")
            since_step = (online_stop or failure or {}).get("since_step")
            step_ref = None
            if isinstance(stop_step, int) and stop_step in step_lines:
                line_no, row = step_lines[stop_step]
                step_ref = make_evidence_ref(
                    resolved_run_dir / "metrics.jsonl", step=stop_step, line=line_no,
                    field="loss", value=_finite_number(row.get("loss")),
                    note="在线监控触发停止", campaign_dir=campaign_dir,
                )
            stop = {
                "stopped": True,
                "source": "online_monitor",
                "kind": (online_stop or failure or {}).get("kind"),
                "step": stop_step,
                "since_step": since_step,
                "exit_code": facts["exit_code"],
                "message": (online_stop or failure or {}).get("message"),
                "evidence_ref": step_ref,
            }
        elif stopped_early:
            stop = {
                "stopped": True,
                "source": "policy_early_stop",
                "kind": "early_stop",
                "step": facts["last_step"] or facts["steps_completed"],
                "since_step": None,
                "exit_code": facts["exit_code"],
                "message": "按训练策略早停（stopped_early=true）",
                "evidence_ref": make_evidence_ref(
                    resolved_run_dir / "result.json", step=facts["last_step"],
                    field="stopped_early", value=True, campaign_dir=campaign_dir,
                ),
            }
        elif attempt.get("status") == "cancelled":
            stop = {
                "stopped": True,
                "source": "user_cancel",
                "kind": "user_cancelled",
                "step": facts["last_step"],
                "since_step": None,
                "exit_code": facts["exit_code"],
                "message": attempt.get("note") or "用户或 campaign 停止",
                "evidence_ref": None,
            }
        elif failure:
            stop_step = failure.get("step") if isinstance(failure.get("step"), int) else facts["last_step"]
            step_ref = None
            if isinstance(stop_step, int) and stop_step in step_lines:
                line_no, row = step_lines[stop_step]
                step_ref = make_evidence_ref(
                    resolved_run_dir / "metrics.jsonl", step=stop_step, line=line_no,
                    field="loss", value=_finite_number(row.get("loss")), campaign_dir=campaign_dir,
                )
            stop = {
                "stopped": True,
                "source": "trainer_failure" if failure.get("source") == "result" else "crash",
                "kind": failure.get("kind"),
                "step": stop_step,
                "since_step": failure.get("since_step"),
                "exit_code": facts["exit_code"],
                "message": failure.get("message"),
                "evidence_ref": step_ref,
            }
        elif stopped_by_file:
            stop = {
                "stopped": True,
                "source": "stop_file",
                "kind": "stopped_by_file",
                "step": facts["last_step"] or facts["steps_completed"],
                "since_step": None,
                "exit_code": facts["exit_code"],
                "message": "检测到 STOP_TRAINING 文件提前停止",
                "evidence_ref": make_evidence_ref(
                    resolved_run_dir / "result.json", step=facts["last_step"],
                    field="stopped_by_file", value=True, campaign_dir=campaign_dir,
                ),
            }
        else:
            stop = {
                "stopped": False,
                "source": "none",
                "kind": None,
                "step": None,
                "since_step": None,
                "exit_code": facts["exit_code"],
                "message": None,
                "evidence_ref": None,
            }

    # Verification section
    if verification is None:
        raw_v = verdict or {}
        v_status = raw_v.get("status")
        v_reasons = list(raw_v.get("reasons") or [])
        missing_evidence: list[str] = []
        if not facts["result_present"]:
            missing_evidence.append("result.json")
        if not facts["metrics_present"]:
            missing_evidence.append("metrics.jsonl")
        if v_status is None:
            if attempt.get("status") == "cancelled":
                v_status = "cancelled"
            elif failure:
                v_status = "failed"
                if failure.get("message"):
                    v_reasons.append(failure["message"])
            elif result.get("stopped_early"):
                v_status = "early_stop"
            elif missing_evidence or metrics["val_angle_mae"]["value"] is None:
                v_status = "invalid"
                if missing_evidence:
                    v_reasons.append(f"缺少必需证据：{', '.join(missing_evidence)}")
            else:
                v_status = "valid"
        if missing_evidence and v_status == "valid":
            v_status = "invalid"
            v_reasons.append(f"缺少必需证据：{', '.join(missing_evidence)}")
        ranking_eligible = raw_v.get("ranking_eligible")
        if ranking_eligible is None:
            ranking_eligible = v_status == "valid" and not missing_evidence
        f_kind = raw_v.get("kind") or (failure.get("kind") if failure else None)
        f_cat = raw_v.get("category") or (failure.get("category") if failure else None)
        if f_cat not in FAILURE_CATEGORIES:
            f_cat = categorized_failure({"kind": f_kind, "message": "；".join(v_reasons)})["category"] if f_kind else None
        checks = raw_v.get("checks") or _default_checks(
            result_present=facts["result_present"],
            metrics_present=facts["metrics_present"],
            verification_status=v_status,
            reasons=v_reasons,
            failure=failure,
        )
        verification = {
            "status": v_status,
            "ranking_eligible": bool(ranking_eligible),
            "failure_kind": f_kind,
            "failure_category": f_cat,
            "reasons": v_reasons,
            "missing_evidence": missing_evidence,
            "checks": checks,
        }
    else:
        verification = dict(verification)
        missing_ev = list(verification.get("missing_evidence") or [])
        if missing_ev and verification.get("status") == "valid":
            verification["status"] = "invalid"
            verification["ranking_eligible"] = False
        if verification.get("ranking_eligible") is None:
            verification["ranking_eligible"] = bool(verification.get("status") == "valid" and not missing_ev)
        else:
            verification["ranking_eligible"] = bool(verification["ranking_eligible"])
        verification.setdefault("missing_evidence", missing_ev)
        verification.setdefault("reasons", [])
        verification.setdefault("failure_kind", failure.get("kind") if failure else None)
        cat = verification.get("failure_category")
        if cat is not None and cat not in FAILURE_CATEGORIES:
            cat = categorized_failure({"kind": verification.get("failure_kind"), "message": ""})["category"]
        verification["failure_category"] = cat
        verification.setdefault("checks", _default_checks(
            result_present=facts["result_present"],
            metrics_present=facts["metrics_present"],
            verification_status=str(verification.get("status") or "invalid"),
            reasons=list(verification.get("reasons") or []),
            failure=failure,
        ))

    # Inference section
    if inference is None:
        triggered_rules = []
        if stop.get("source") == "online_monitor":
            triggered_rules.append({
                "rule": f"online_{stop.get('kind') or 'stop'}",
                "category": verification.get("failure_category") or "training",
                "threshold": dict(spec.get("online") or {}),
                "observed": {
                    "step": stop.get("step"),
                    "since_step": stop.get("since_step"),
                    "first_loss": facts.get("first_loss"),
                    "peak_loss": facts.get("peak_loss"),
                    "exit_code": facts.get("exit_code"),
                },
                "message": stop.get("message"),
                "evidence_refs": [stop["evidence_ref"]] if stop.get("evidence_ref") else [],
            })
        elif stop.get("source") == "policy_early_stop":
            triggered_rules.append({
                "rule": "policy_early_stop",
                "category": None,
                "threshold": {},
                "observed": {"epochs_completed": facts.get("epochs_completed"), "samples_trained": facts.get("samples_trained")},
                "message": stop.get("message"),
                "evidence_refs": [stop["evidence_ref"]] if stop.get("evidence_ref") else [],
            })
        elif failure:
            triggered_rules.append({
                "rule": f"failure_{failure.get('kind') or 'unknown'}",
                "category": verification.get("failure_category"),
                "threshold": {},
                "observed": {"exit_code": facts.get("exit_code"), "step": stop.get("step")},
                "message": failure.get("message"),
                "evidence_refs": [stop["evidence_ref"]] if stop.get("evidence_ref") else [],
            })
        reasoning = (
            stop.get("message")
            or ("；".join(verification.get("reasons") or []))
            or ("正常完成并通过结束校验" if verification["status"] == "valid" else f"尝试状态：{facts['status']}")
        )
        inference = {
            "triggered_rules": triggered_rules,
            "thresholds": {
                "online": dict(spec.get("online") or {}),
                "max_gpu_memory_mb": (spec.get("budget") or {}).get("max_gpu_memory_mb"),
                "trial_timeout_s": (spec.get("budget") or {}).get("trial_timeout_s"),
            },
            "reasoning": reasoning,
            "anomaly_start_step": stop.get("since_step"),
            "detection_step": stop.get("step") if stop.get("stopped") else None,
            "findings": [],
        }

    # Decision section
    if decision is None:
        v_status = verification["status"]
        trial_status = trial.get("status")
        if v_status == "cancelled" or attempt.get("status") == "cancelled":
            dec_verdict = None
            sched_status = "user_cancelled"
            action = "terminate"
            reason = stop.get("message") or "用户取消或 campaign 停止"
        elif trial_status == "skipped":
            dec_verdict = None
            sched_status = "budget_skipped"
            action = "terminate"
            reason = trial.get("skip_reason") or "预算不足跳过"
        elif not (trial.get("precheck") or {}).get("passed", True):
            dec_verdict = None
            sched_status = "precheck_rejected"
            action = "terminate"
            reason = "；".join((trial.get("precheck") or {}).get("reasons") or []) or "预检拒绝"
        elif v_status == "early_stop":
            dec_verdict = "early_stop"
            sched_status = "done"
            action = "accept" if verification["ranking_eligible"] else "terminate"
            reason = stop.get("message") or "策略早停"
        elif v_status == "valid":
            dec_verdict = "pass"
            sched_status = "done"
            action = "accept"
            reason = "通过结束校验并进入候选评估"
        else:
            dec_verdict = "fail"
            if rollback_target is not None:
                mode = rollback_target.get("mode")
                sched_status = "rollback_scheduled"
                action = "fallback_config" if mode == "verified_config_fallback" else (
                    "derive_oom" if mode == "oom_derived_trial" else "rollback"
                )
                reason = rollback_target.get("reason") or inference.get("reasoning") or "触发回滚恢复"
            else:
                sched_status = "done"
                action = "terminate"
                reason = inference.get("reasoning") or "尝试失败或证据无效"
        decision = {
            "verdict": dec_verdict,
            "scheduler_status": sched_status,
            "action": action,
            "reason": reason,
        }

    # Budget section
    if budget is None:
        spec_budget = spec.get("budget") or {}
        budget = {
            "phase": trial.get("phase") or "unknown",
            "remaining_trials": None,
            "remaining_seconds": None,
            "used_trials": None,
            "used_seconds": None,
            "max_trials": spec_budget.get("max_trials"),
            "wall_time_s": spec_budget.get("wall_time_s"),
            "attempt_run_s": metrics["run_s"]["value"],
            "attempt_lock_wait_s": metrics["lock_wait_s"]["value"],
            "phase_budget": None,
        }

    # Counters
    attempts_list = trial.get("attempts") or []
    prior = [a for a in attempts_list if int(a.get("attempt", 0)) <= attempt_no]
    resolved_counters = {
        "judgment_round": int(judgment_round),
        "infra_retries": sum(1 for a in prior if a.get("cause") == "retry"),
        "recovery_attempts": sum(1 for a in prior if a.get("cause") == "rollback"),
        **(counters or {}),
    }

    default_fp = {
        key: provenance
        for key in ("config", "metrics", "observation", "inference", "decision",
                    "verification", "budget", "stop", "rollback_target")
    }
    if field_provenance:
        default_fp.update(field_provenance)

    record = {
        "schema_version": ATTEMPT_VERDICT_SCHEMA_VERSION,
        "provenance": provenance,
        "field_provenance": default_fp,
        "recorded_unix_s": time.time(),
        "run_id": run_id,
        "campaign_id": campaign_id,
        "trial_id": trial_id,
        "attempt": attempt_no,
        "job_id": attempt.get("job_id") or command.get("job_id"),
        "dispatch_id": attempt.get("dispatch_id") or command.get("dispatch_id"),
        "judgment_round": int(judgment_round),
        "counters": resolved_counters,
        "config": config,
        "metrics": metrics,
        "observation": observation,
        "inference": inference,
        "unknowns": _dedupe_unknowns(all_unknowns),
        "decision": decision,
        "verification": verification,
        "budget": budget,
        "stop": stop,
        "rollback_target": rollback_target,
    }
    return clean(record)


def validate_attempt_verdict(record: dict) -> list[str]:
    """Validate a per-attempt judgment/evidence record; returns an empty list when compliant."""
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["record must be a JSON object"]
    for key in REQUIRED_ATTEMPT_VERDICT_KEYS:
        if key not in record:
            errors.append(f"missing required key: {key}")
    if record.get("schema_version") != ATTEMPT_VERDICT_SCHEMA_VERSION:
        errors.append(f"unexpected schema_version: {record.get('schema_version')!r}")
    if record.get("provenance") not in PROVENANCE_VALUES:
        errors.append(f"invalid provenance: {record.get('provenance')!r}")
    if parse_run_id(record.get("run_id")) is None:
        errors.append(f"invalid run_id: {record.get('run_id')!r}")
    jround = record.get("judgment_round")
    if not isinstance(jround, int) or isinstance(jround, bool) or jround < 1:
        errors.append(f"judgment_round must be a positive int: {jround!r}")

    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        errors.append("metrics must be a dict")
    else:
        for name, entry in metrics.items():
            if not isinstance(entry, dict) or "unit" not in entry or "value" not in entry:
                errors.append(f"metric {name} missing unit or value")
                continue
            val = entry["value"]
            if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val)):
                errors.append(f"metric {name} has non-finite value: {val!r}")

    unknowns = record.get("unknowns")
    if not isinstance(unknowns, list):
        errors.append("unknowns must be a list")
    else:
        for idx, item in enumerate(unknowns):
            if not isinstance(item, dict) or not item.get("field") or not item.get("reason"):
                errors.append(f"unknowns[{idx}] must have field and reason")
            elif item.get("value") is not None:
                errors.append(f"unknowns[{idx}] value must be null, got {item.get('value')!r}")

    decision = record.get("decision")
    if not isinstance(decision, dict):
        errors.append("decision must be a dict")
    else:
        verdict = decision.get("verdict")
        if verdict is not None and verdict not in DECISION_VERDICTS:
            errors.append(f"invalid decision.verdict: {verdict!r}")
        if not decision.get("scheduler_status"):
            errors.append("decision.scheduler_status is required")

    verification = record.get("verification")
    if not isinstance(verification, dict):
        errors.append("verification must be a dict")
    else:
        if verification.get("status") not in VERIFICATION_STATUSES:
            errors.append(f"invalid verification.status: {verification.get('status')!r}")
        if not isinstance(verification.get("ranking_eligible"), bool):
            errors.append("verification.ranking_eligible must be bool")
        cat = verification.get("failure_category")
        if cat is not None and cat not in FAILURE_CATEGORIES:
            errors.append(f"invalid verification.failure_category: {cat!r}")
        if verification.get("missing_evidence") and verification.get("status") == "valid":
            errors.append("verification.status cannot be 'valid' when missing_evidence is non-empty")
    return errors


def load_attempt_verdict(run_dir: str | Path) -> dict | None:
    return read_json(Path(run_dir) / ATTEMPT_VERDICT_FILENAME)


def write_attempt_verdict(run_dir: str | Path, record: dict) -> Path:
    return write_json(Path(run_dir) / ATTEMPT_VERDICT_FILENAME, record)


def effective_lr(trial: dict) -> float | None:
    """The lr the trial finished (or last ran) with when a rollback reduced it, else None."""
    for attempt in reversed(trial.get("attempts") or []):
        lr = (attempt.get("overrides") or {}).get("lr")
        if lr is not None:
            return float(lr)
    rollbacks = trial.get("rollbacks") or []
    return float(rollbacks[-1]["lr"]) if rollbacks else None


def effective_params(trial: dict) -> dict:
    """Trial parameters with any rollback lr override applied (without mutating trial['params'])."""
    params = dict(trial.get("params") or {})
    lr = effective_lr(trial)
    if lr is not None:
        params["lr"] = lr
    return params


@dataclass
class Evidence:
    """What the specialists and the Planner see: the spec, working memory and every trial with its summary."""

    spec: dict
    state: dict
    trials: list[dict]
    summaries: dict[str, dict] = field(default_factory=dict)

    @property
    def metric(self) -> str:
        return self.spec["objective"]["metric"]

    @property
    def minimize(self) -> bool:
        return self.spec["objective"]["direction"] == "minimize"

    def objective(self, trial: dict) -> float | None:
        value = ((trial.get("result") or {}).get("metrics") or {}).get(self.metric)
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None

    @staticmethod
    def _is_ranking_eligible(trial: dict) -> bool:
        verdict = trial.get("verdict") or {}
        if "ranking_eligible" in verdict and verdict["ranking_eligible"] is not None:
            return bool(verdict["ranking_eligible"])
        return verdict.get("status") == "valid"

    def valid(self, phase: str | None = None) -> list[dict]:
        return [t for t in self.trials if self._is_ranking_eligible(t)
                and (t.get("phase") != "reproduction" if phase is None else t.get("phase") == phase)
                and self.objective(t) is not None]

    def finished(self) -> list[dict]:
        return [t for t in self.trials if t.get("status") == "done"]

    def baseline(self) -> list[dict]:
        return [t for t in self.trials if t.get("phase") == "baseline"]

    def is_baseline(self, trial: dict) -> bool:
        from .spec import ACCURACY_KEYS, THROUGHPUT_KEYS

        params = effective_params(trial)
        return (all(params.get(k) == self.spec["baseline"][k] for k in ACCURACY_KEYS)
                and set(params) <= {*ACCURACY_KEYS, *THROUGHPUT_KEYS, "seed"})

    def ranked(self) -> list[dict]:
        """Valid trials, best first; throughput breaks ties."""
        sign = 1.0 if self.minimize else -1.0
        return sorted(self.valid(), key=lambda t: (sign * self.objective(t),
                                                   -((self.summaries.get(t["trial_id"]) or {}).get("throughput_sps")
                                                     or 0.0)))

    def best(self) -> dict | None:
        ranked = self.ranked()
        return ranked[0] if ranked else None

    def summary(self, trial: dict) -> dict:
        return self.summaries.get(trial["trial_id"]) or {}

    def accuracy_key(self, trial: dict) -> tuple:
        """Trials with the same accuracy-relevant parameters (everything except throughput knobs and seed)."""
        from .spec import THROUGHPUT_KEYS

        params = effective_params(trial)
        return tuple(sorted((k, v) for k, v in params.items() if k not in THROUGHPUT_KEYS and k != "seed"))
