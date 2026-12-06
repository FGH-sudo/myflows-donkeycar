"""Evaluate paired scenarios in a simulator using the driving stack's checkpoint/ONNX predictors.

The protocol file names the environment (``apps.eval.environments``): DonkeySim at a fixed throttle with the
simulator's own cross-track error, or the Udacity simulator at a target speed with picture-based estimates. A
model is a checkpoint, an ONNX file or, with ``"endpoint"``, a running inference service.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

import numpy as np

from . import environments
from .simulator import FIXED_THROTTLE, ROOT, guarded_worker, write_json


def finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class EpisodeMetrics:
    def __init__(self, rules):
        self.threshold = float(rules["cte_threshold"])
        self.rearm = float(rules["rearm_threshold"])
        self.required = int(rules["consecutive_frames"])
        self.rearm_frames = int(rules["rearm_frames"])
        if not (0 <= self.rearm < self.threshold and min(self.required, self.rearm_frames) >= 1):
            raise ValueError("invalid excursion thresholds or debounce frame counts")
        self.above = self.inside = self.events = self.frames = self.cte_eligible_frames = 0
        self.latched = False
        self.ctes, self.latencies = [], []
        self.distance = 0.
        self.position_intervals = 0
        self.previous_position = None
        self.odometer = None  # distance integrated from the speed, for simulators that report no position
        self.laps = None

    def position(self, coordinates):
        point = None
        if isinstance(coordinates, (list, tuple)) and len(coordinates) == 3:
            values = tuple(finite(v) for v in coordinates)
            if all(v is not None for v in values):
                point = values
        if point is not None and self.previous_position is not None:
            self.distance += math.dist(point, self.previous_position)
            self.position_intervals += 1
        self.previous_position = point

    def add(self, row):
        self.frames += 1
        self.cte_eligible_frames += row.get("cte_eligible", True) is not False
        self.position(row.get("pos"))
        odometer = finite(row.get("odometer"))
        if odometer is not None:
            self.odometer = odometer
        latency = finite(row.get("inference_ms"))
        if latency is not None:
            self.latencies.append(latency)
        lap = finite(row.get("lap_count"))
        if lap is not None:
            self.laps = max(self.laps or 0, int(lap))
        cte = finite(row.get("cte"))
        if cte is None:
            self.above = self.inside = 0
            return
        magnitude = abs(cte)
        self.ctes.append(magnitude)
        self.above = self.above + 1 if magnitude > self.threshold else 0
        self.inside = self.inside + 1 if magnitude <= self.rearm else 0
        if not self.latched and self.above >= self.required:
            self.events += 1
            self.latched = True
        elif self.latched and self.inside >= self.rearm_frames:
            self.latched = False

    def summary(self, elapsed, reason):
        return {"frames": self.frames, "cte_frames": len(self.ctes),
                "cte_eligible_frames": self.cte_eligible_frames,
                "cte_coverage": len(self.ctes) / self.cte_eligible_frames if self.cte_eligible_frames else None,
                "mean_abs_cte": statistics.fmean(self.ctes) if self.ctes else None,
                "max_abs_cte": max(self.ctes, default=None), "excursions": self.events if self.ctes else None,
                "survival_s": elapsed,
                "distance_units": self.distance if self.position_intervals else self.odometer,
                "position_intervals": self.position_intervals, "lap_count": self.laps, "termination": reason,
                "inference_p50_ms": float(np.percentile(self.latencies, 50)) if self.latencies else None,
                "inference_p95_ms": float(np.percentile(self.latencies, 95)) if self.latencies else None}


def episode(stream, predict, scenario, rules, log, *, model_id, clock=time.perf_counter, monitor=None, on_frame=None):
    """One model in one scenario. ``monitor`` (``apps.eval.environments``) chooses the throttle and adds what the
    simulator does not report; without it the throttle is fixed and the telemetry is taken as it comes."""
    if scenario.get("start") != "simulator_default":
        raise ValueError("this simulator interface supports its default reset position only")
    model_speed = scenario.get("speed_control") == "model"
    uses_speed_input = not callable(predict)
    if model_speed and (monitor is None or not uses_speed_input):
        raise ValueError("model speed control requires Udacity and a speed-conditioned predictor")
    metrics = EpisodeMetrics(rules)
    observation, initial = stream.reset(seed=int(scenario["seed"]))
    metrics.position(initial.get("pos"))
    start = clock()
    if monitor is not None:
        monitor.reset(scenario, start)
    info = initial
    reason = "time_limit"
    try:
        while clock() - start < scenario["duration_s"]:
            begin = time.perf_counter()
            target = None
            if uses_speed_input:
                measured = finite(info.get("speed"))
                if measured is None:
                    raise ValueError("the model requires measured speed in mph")
                angle, requested = predict.predict(observation, measured)
                steering = finite(angle)
                if model_speed:
                    if finite(requested) is None:
                        raise ValueError("model returned nonfinite target speed")
                    target = float(np.clip(requested, *predict.speed_range_mph))
                    monitor.hold.set_target(target, measured)
            else:
                steering = finite(predict(observation))
            latency_ms = (time.perf_counter() - begin) * 1000
            if steering is None:
                raise ValueError("model returned nonfinite steering")
            steering = float(np.clip(steering, -1., 1.))
            throttle = FIXED_THROTTLE if monitor is None else float(monitor.throttle(info, clock()))
            observation, frame = stream.step((steering, throttle))
            if monitor is not None:
                frame = {**frame, **monitor.inspect(observation, frame, clock())}
            info = frame
            row = {key: frame.get(key) for key in ("unix_s", "monotonic_s", "frame_id", "pos", "cte", "speed",
                                                    "hit", "lap_count", "last_lap_time", "line_events", "active_node",
                                                    "total_nodes", "simulation_time", "observed_steering", "observed_throttle")}
            row.update(schema_version=1, model=model_id, scenario=scenario["id"], seed=scenario["seed"],
                       elapsed_s=clock() - start, steering=steering, throttle=throttle, inference_ms=latency_ms)
            if model_speed:
                row.update(input_speed_mph=measured, predicted_target_mph=float(requested),
                           bounded_target_mph=target, target_speed_mph=monitor.hold.target)
            if monitor is not None:
                row["odometer"] = frame.get("odometer")
                row["cte_eligible"] = frame.get("cte_eligible", True)
            row["missing"] = {key: "telemetry field absent" for key in ("pos", "cte", "speed", "hit") if row[key] is None}
            if on_frame is not None:
                on_frame(observation, row)
            log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            metrics.add(row)
            if row["hit"] is not None and str(row["hit"]).strip().lower() not in ("", "none"):
                reason = "collision"
                break
            if frame.get("stop"):
                reason = str(frame["stop"])
                break
            if rules.get("route_signal") == "lap" and metrics.laps is not None and metrics.laps > int(initial.get("lap_count") or 0):
                reason = "lap_completed"
                break
        elapsed = clock() - start
    finally:
        stream.brake()
    speed_summary = {"target_speed_mph": monitor.hold.target} if monitor is not None else {}
    if model_speed:
        speed_summary.update(target_speed_mph=None, speed_control="model", speed_range_mph=predict.speed_range_mph)
        if hasattr(monitor.hold, "controller"):
            speed_summary["speed_controller"] = monitor.hold.controller
    return {"schema_version": 1, "model": model_id, "scenario": scenario["id"], "seed": scenario["seed"], **speed_summary,
            "start": initial.get("pos"), **metrics.summary(elapsed, reason)}


def model_predictor(item, device):
    if item.get("endpoint"):
        from apps.serve.remote import remote_predictor

        mode = item.get("speed_control")
        return remote_predictor(item["endpoint"], model_speed=mode == "model", send_speed=mode == "fixed")
    path = (ROOT / item["path"]).resolve()
    config = item.get("config")
    config = json.loads((ROOT / config).read_text(encoding="utf-8")) if config else None
    width, height = (config["input_w"], config["input_h"]) if config else (160, 120)
    if path.suffix.lower() == ".onnx":
        from apps.serve.onnx_predictor import OnnxPredictor

        predictor = OnnxPredictor(path, width, height, device=device)
        if predictor.speed_range_mph:
            return predictor
        return lambda frame: float(predictor.predict(frame)[0])
    from mycar.myflows_pilot import MyFlowsResNet18Pilot

    pilot = MyFlowsResNet18Pilot(path, image_w=width, image_h=height, device=device, fixed_throttle=FIXED_THROTTLE,
                                 max_throttle=FIXED_THROTTLE, training_config=config, prefer_onnx=False)
    if pilot.speed_range_mph:
        return pilot
    return lambda frame: pilot.run(frame)[0]


# Worst direction is specified per metric: e.g. high CTE and short survival are adverse.
WORST = {"mean_abs_cte": max, "max_abs_cte": max, "excursions": max, "survival_s": min,
         "distance_units": min, "lap_count": min, "inference_p50_ms": max, "inference_p95_ms": max}


def aggregate(episodes, baseline):
    grouped = {}
    for row in episodes:
        by_scenario = grouped.setdefault(row["model"], {})
        if row["scenario"] in by_scenario:
            raise ValueError("duplicate model/scenario episode")
        by_scenario[row["scenario"]] = row
    out = {}
    for model, group in grouped.items():
        metrics, pairs = {}, {}
        for key, worst in WORST.items():
            vals = [r[key] for r in group.values() if r[key] is not None]
            metrics[key] = {"mean": statistics.fmean(vals) if vals else None, "worst": worst(vals) if vals else None, "n": len(vals)}
            deltas = [row[key] - grouped[baseline][s][key] for s, row in group.items()
                      if s in grouped.get(baseline, {}) and row[key] is not None and grouped[baseline][s][key] is not None]
            pairs[key] = {"mean": statistics.fmean(deltas) if deltas else None,
                          "std": statistics.stdev(deltas) if len(deltas) > 1 else None, "n": len(deltas)}
        out[model] = {"episodes": len(group), "collisions": sum(r["termination"] == "collision" for r in group.values()),
                      "failures": sum(r["termination"] in environments.FAILURES for r in group.values()),
                      "time_limits": sum(r["termination"] == "time_limit" for r in group.values()),
                      "metrics": metrics, "paired_difference_from_baseline": pairs}
    return out


def _fingerprints(item):
    if not item.get("path"):
        return {}  # a remote service: the weights are behind the endpoint
    path = ROOT / item["path"]
    files = [path] if path.suffix.lower() == ".onnx" else [path.with_suffix(".json"), path.with_suffix(".npz")]
    if item.get("config"):
        files.append(ROOT / item["config"])
    digests = {}
    for file in files:
        with file.open("rb") as handle:
            digests[file.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return digests


def model_manifest(item):
    files = _fingerprints(item)
    row = {**item, "sha256": files}
    if not item.get("path"):
        return row
    path = Path(item["path"])
    weights = path.name if path.suffix.lower() == ".onnx" else path.with_suffix(".npz").name
    if item.get("offline_weights_sha256") and files[weights] != item["offline_weights_sha256"]:
        row.update(offline_angle_mae=None, offline_missing_reason="offline score belongs to different weights")
    return row


def frame_statistics(path):
    groups = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            ctes, delays = groups.setdefault(row["model"], ([], []))
            if (cte := finite(row.get("cte"))) is not None:
                ctes.append(abs(cte))
            delays.append(row["inference_ms"])
    return {name: {"frames": len(delays), "cte_frames": len(ctes),
                   "mean_abs_cte": statistics.fmean(ctes) if ctes else None, "max_abs_cte": max(ctes, default=None),
                   "inference_p50_ms": float(np.percentile(delays, 50)), "inference_p95_ms": float(np.percentile(delays, 95))}
            for name, (ctes, delays) in groups.items()}


def _report(out, models, result, environment):
    lines = [f"# {environment.title}", "", environment.intro(), "",
             f"| 模型 | 次数 | {environment.failure_label} | 平均 / 最差存活秒 | 平均 / 最差距离 | 平均 / 最差绝对 CTE | "
             "平均 / 最差最大绝对 CTE | 平均 / 最差出界数 | 全部帧 P50 / P95 推理 ms |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    def display(value, digits=3):
        return "缺测" if value is None else f"{value:.{digits}f}"
    for model in models:
        name = model["id"]
        row = result["models"][name]
        m = row["metrics"]
        cells = [f"{display(m[k]['mean'])} / {display(m[k]['worst'])}" for k in
                 ("survival_s", "distance_units", "mean_abs_cte", "max_abs_cte", "excursions")]
        lines.append(f"| {name} | {row['episodes']} | {row['failures']} | " + " | ".join(cells)
                     + f" | {display(row['frame_statistics']['inference_p50_ms'])} / {display(row['frame_statistics']['inference_p95_ms'])} |")
    lines += ["", f"配对差值采用模型值减去 {result['baseline']} 在同一场景的值。", "",
              "| 模型 | 离线角度 MAE | 平均差 Δ存活秒 | Δ距离 | Δ平均绝对 CTE | Δ出界数 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for model in models:
        name = model["id"]
        pairs = result["models"][name]["paired_difference_from_baseline"]
        lines.append(f"| {name} | {display(model.get('offline_angle_mae'), 5)} | " +
                     " | ".join(display(pairs[k]["mean"]) for k in ("survival_s", "distance_units", "mean_abs_cte", "excursions")) + " |")
    lines += ["", "manifest.json 记录规则、场景、模型来源和 SHA-256。frames.jsonl 保存逐帧遥测，episodes.jsonl 保存各次 reset 起点与结局，"
              "result.json 保存平均、最差和配对差异。" + environment.footnote()]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    parser.add_argument("--baseline", help="model ID used to calculate paired differences, defaults to the first model")
    parser.add_argument("--sim", help="simulator executable or remote")
    parser.add_argument("--port", type=int)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    models = json.loads((ROOT / args.models).read_text(encoding="utf-8"))
    protocol = json.loads((ROOT / args.scenarios).read_text(encoding="utf-8"))
    scenarios, rules = protocol["scenarios"], protocol["rules"]
    if protocol.get("speed_control") == "model":
        for scenario in scenarios:
            scenario.setdefault("speed_control", "model")
    try:
        environment = environments.for_protocol(protocol)
    except ValueError as exc:
        parser.error(str(exc))
    names = [m["id"] for m in models]
    if not names or len(set(names)) != len(names) or not scenarios or len({s["id"] for s in scenarios}) != len(scenarios):
        parser.error("models and scenarios must have unique, nonempty IDs")
    baseline = args.baseline or names[0]
    if baseline not in names:
        parser.error("--baseline must name a model in the manifest")
    if any(not 0 < s["duration_s"] <= 600 for s in scenarios):
        parser.error("scenario duration must be in (0, 600] seconds")
    if isinstance(environment, environments.UdacityEnvironment) and args.sim == "remote":
        parser.error("Udacity paired evaluation requires scene restarts; omit --sim remote, "
                     "or use apps.sim.udacity_drive for a single drive")
    EpisodeMetrics(rules)
    out = (ROOT / args.out).resolve()
    if not args.worker:
        out.mkdir(parents=True, exist_ok=False)
        timeout = 150 + len(models) * sum(environment.episode_overhead_s + s["duration_s"] for s in scenarios)
        guarded_worker("apps.eval.closed_loop", argv, timeout, out)
        return
    from apps.common.gpu_lock import GpuLock
    from apps.autopilot.provenance import code_state

    models = [model_manifest(m) for m in models]
    manifest = {"schema_version": 1, "protocol": protocol, "models": models,
                "device": args.device, "code": code_state(ROOT)}
    write_json(out / "manifest.json", manifest)
    rows = []
    with GpuLock(label="closed-loop evaluation", run_dir=out), \
            environment.session(out, executable=args.sim, port=args.port) as (stream, metadata):
        manifest["session"] = metadata
        write_json(out / "manifest.json", manifest)
        predictors = []
        for item in models:
            if item.get("endpoint") and isinstance(environment, environments.UdacityEnvironment):
                mode = "fixed" if environment.speed_control == "fixed" else "model"
                item = {**item, "speed_control": mode}
            predictors.append(model_predictor(item, args.device))
        with (out / "frames.jsonl").open("w", encoding="utf-8", buffering=1) as frames, (out / "episodes.jsonl").open("w", encoding="utf-8", buffering=1) as log:
            for index, scenario in enumerate(scenarios):
                for offset in range(len(models)):
                    model_index = (index + offset) % len(models)
                    name = names[model_index]
                    row = episode(stream, predictors[model_index], scenario, rules, frames, model_id=name,
                                  clock=environment.clock, monitor=environment.monitor())
                    log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    rows.append(row)
                    print(f"{name} {scenario['id']} {row['termination']} {row['survival_s']:.2f}s", flush=True)
    result = {"schema_version": 1, "status": "succeeded", "baseline": baseline, "models": aggregate(rows, baseline),
              "route_signal": rules.get("route_signal"), "environment": environment.name, **environment.describe()}
    for name, frame_summary in frame_statistics(out / "frames.jsonl").items():
        result["models"][name]["frame_statistics"] = frame_summary
    write_json(out / "result.json", result)
    _report(out, models, result, environment)


if __name__ == "__main__":
    main()
