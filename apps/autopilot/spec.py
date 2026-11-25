"""CampaignSpec: defaults, validation, controlled ablation protocols, and resolution into apps.train arguments (spec §10)."""

from __future__ import annotations

import copy
import itertools
import math
import random
import time
from pathlib import Path

from apps.common.datasets import DEFAULT_DATA, DatasetError
from apps.common.datasets import normalize as normalize_dataset
from apps.console.presets import MAX_FREEZE_STAGES, SINGLE_ARGS, ValidationError, pretrained_path, validate_single

from .memory import valid_campaign_id

SCHEMA_VERSION = 3
TASKS = {
    "donkey_resnet18_single": {
        "label": "DonkeyCar ResNet18 转向回归",
        "metrics": {"val_angle_mae": "minimize", "val_loss": "minimize"},
    },
}
# Accuracy search: CandidateList/TPE/RandomSearch sample these; everything else is fixed or decided by throughput.
ACCURACY_KEYS = ("lr", "batch")
# Decided by specialists from throughput, never by the accuracy ranking (spec §6.1).
THROUGHPUT_KEYS = ("num_workers", "conv_backend", "distributed", "workers", "transport")
# Regularisation joins the search at the TPE / continuous random search stage (E3).
TPE_KEYS = ("weight_decay", "dropout", "augment")
# Transfer learning (E2): searchable only after the capability check (``unavailable_keys``) — the campaign fixes
# ``pretrained`` and the converted ImageNet weights exist. 0 (nothing frozen) is apps.train's default.
TRANSFER_KEYS = ("freeze_stages", "backbone_lr_mult")
TRANSFER_DEFAULTS = {"freeze_stages": 0, "backbone_lr_mult": 1.}
NO_PRETRAINED = "campaign 未设置 fixed.pretrained（冻结阶段只对 ImageNet 预训练权重有意义）"
# Static fallback for callers without a spec; ``unavailable_keys(spec, repo_root)`` is the real check.
UNAVAILABLE_KEYS = {key: NO_PRETRAINED for key in TRANSFER_KEYS}
SPECIALISTS = {
    "gpu_monitor": "GPU Monitor",
    "benchmark": "Benchmark",
    "operator_opt": "Operator Optimization",
    "ps_training": "PS Training",
    "transfer": "Transfer Learning",
}
STRATEGIES = ("candidate_list", "tpe", "random_search")
MODES = {"dev": "联调", "formal": "正式"}
EXPERIMENT_KINDS = ("feedback_ablation", "search_ablation", "calibration")
EXPERIMENT_ARMS = ("control", "treatment", "reference")
RETENTION_PRESETS = {
    "keep_baseline_and_top_k": {
        "preset": "keep_baseline_and_top_k",
        "keep_baseline": True,
        "keep_top_k": 2,
        "cleanup_temp_states": True,
        "prune_unranked_checkpoints": True,
        "confirmed_by_operator": True,
        "require_confirmation_for_delete": False,
    },
    "keep_all": {
        "preset": "keep_all",
        "keep_baseline": True,
        "keep_top_k": 999,
        "cleanup_temp_states": False,
        "prune_unranked_checkpoints": False,
        "confirmed_by_operator": True,
        "require_confirmation_for_delete": True,
    },
    "keep_states_prune_models": {
        "preset": "keep_states_prune_models",
        "keep_baseline": True,
        "keep_top_k": 2,
        "cleanup_temp_states": False,
        "prune_unranked_checkpoints": True,
        "confirmed_by_operator": True,
        "require_confirmation_for_delete": False,
    },
    "require_confirmation": {
        "preset": "require_confirmation",
        "keep_baseline": True,
        "keep_top_k": 2,
        "cleanup_temp_states": False,
        "prune_unranked_checkpoints": False,
        "confirmed_by_operator": False,
        "require_confirmation_for_delete": True,
    },
}
MAX_LLM_CALLS = 30
# Token cap per campaign, set from the first real acceptance (spec §13 layer 3, layer3-advisor-001 on 2026-10-26):
# largest background call 9,185 tokens × 30 calls × 1.5 headroom. An explicit null means no cap.
DEFAULT_MAX_TOTAL_TOKENS = 414_000
# Training defaults of every trial: no TensorBoard and checkpoints only at epoch ends (the best model is kept).
TRIAL_DEFAULTS = {"checkpoint_every": 0, "no_tensorboard": True}
# Campaign-level split settings: they shape the split file, they are not apps.train arguments.
SPLIT_KEYS = ("val_size", "split_seed", "test_size", "split_kind", "block_size")


class SpecError(ValueError):
    pass


def _normalize_retention(raw_retention, *, mode: str = "dev") -> dict:
    """Delegate to ``state.normalize_retention_policy`` when available, else apply identical canonical defaults."""
    try:
        from . import state as state_mod

        normalizer = getattr(state_mod, "normalize_retention_policy", None)
        if callable(normalizer):
            result = normalizer(raw_retention, mode=mode)
            if isinstance(result, dict):
                return result
    except Exception:
        pass
    base = copy.deepcopy(RETENTION_PRESETS["keep_baseline_and_top_k"])
    if raw_retention is None:
        return base
    if isinstance(raw_retention, str):
        if raw_retention not in RETENTION_PRESETS:
            raise SpecError(f"retention 预设只能是 {', '.join(RETENTION_PRESETS)}")
        return copy.deepcopy(RETENTION_PRESETS[raw_retention])
    if not isinstance(raw_retention, dict):
        raise SpecError("retention 必须是 JSON 对象或预设名称")
    preset = raw_retention.get("preset")
    if preset is not None:
        if not isinstance(preset, str) or preset not in RETENTION_PRESETS:
            raise SpecError(f"retention.preset 只能是 {', '.join(RETENTION_PRESETS)}")
        base = copy.deepcopy(RETENTION_PRESETS[preset])
    merged = {**base, **raw_retention}
    for bkey in ("keep_baseline", "cleanup_temp_states", "prune_unranked_checkpoints",
                 "confirmed_by_operator", "require_confirmation_for_delete"):
        if bkey in merged and type(merged[bkey]) is not bool:
            raise SpecError(f"retention.{bkey} 必须是布尔值")
    merged["keep_top_k"] = _number(merged.get("keep_top_k", 2), "retention.keep_top_k", kind=int, minimum=0, maximum=999)
    return merged


def default_spec(mode: str = "dev") -> dict:
    seeds = [1, 2] if mode != "formal" else [1, 2, 3]
    return {
        "schema_version": SCHEMA_VERSION,
        "campaign_id": None,
        "title": "",
        "mode": mode,
        "task": "donkey_resnet18_single",
        "objective": {"metric": "val_angle_mae", "direction": "minimize"},
        "baseline": {"lr": 0.001, "batch": 2, "num_workers": 0, "seeds": seeds},
        # Formal campaigns: the whole data set, a time-block split and an independent test set (spec §13 GPU 5).
        "fixed": {"max_samples": 1000 if mode != "formal" else 0, "epochs": 3, "val_size": 100 if mode != "formal" else 1000,
                  "test_size": 0 if mode != "formal" else 1000, "split_kind": "random" if mode != "formal" else "time_block",
                  "block_size": 50, "split_seed": 42, "split_file": None,
                  "dtype": "float32", "device": "cuda", "conv_backend": "cuda_native_register",
                  "base_width": 64, "stem": "cifar"},
        "space": {"lr": [0.0001, 0.0003, 0.001], "batch": [1, 2, 4]},
        "strategy": {"name": "candidate_list", "max_candidates": 6, "seed": 0},
        "budget": {
            "max_trials": 12, "trial_timeout_s": 1800, "wall_time_s": 14400, "max_retries": 1,
            "max_gpu_memory_mb": None,
            "search_trial_budget": None, "search_seconds_budget": None,
            "confirm_trial_budget": None, "confirm_seconds_budget": None,
            "eval_seconds_budget": None,
        },
        "online": {"divergence_windows": 3, "divergence_factor": 3.0, "window_steps": 10, "hang_timeout_s": 120,
                   "gpu_idle_pct": 35.0, "explosion_factor": 100.0},
        "confirm": {"top_k": 2, "seeds": None},
        "specialists": ["gpu_monitor", "benchmark"],
        "llm": {"enabled": True, "max_calls": MAX_LLM_CALLS, "max_total_tokens": DEFAULT_MAX_TOTAL_TOKENS},
        # E3: exact rollback from TrainingStates (saved every state_every steps) on NaN/divergence; OOM → batch/2
        "rollback": {"enabled": mode == "formal", "max_rollbacks": 2, "lr_factor": 0.5, "state_every": 100,
                     "oom_half_batch": True},
        "closed_loop": {"enabled": False, "sim": "fake", "track": "lake", "speed_mph": 12.0, "seconds": 60.0,
                        "device": "auto", "max_models": 2, "timeout_s": 600.0},
        "experiment": {
            "controlled": False,
            "kind": None,
            "group_id": None,
            "arm": None,
            "search_seed": None,
            "screen_seed": None,
            "feedback_reordering": False,
            "candidate_pool": None,
            "shared_warm_start": None,
            "experience_snapshot": None,
            "allow_early_stop_ranking": False,
            "reproduction_repeats": 0,
            "reproduction_tolerance": 1e-4,
            "max_judgment_rounds": 3,
        },
        "retention": copy.deepcopy(RETENTION_PRESETS["keep_baseline_and_top_k"]),
        "lineage": {
            "parent_campaign_id": None,
            "derived_from_pending_id": None,
            "change_category": None,
            "change_reason": None,
        },
        "created_by": "user",
    }


def is_controlled(spec: dict | None) -> bool:
    """Whether this campaign runs under controlled ablation invariants."""
    return bool(((spec or {}).get("experiment") or {}).get("controlled"))


def _merge(base: dict, patch: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (patch or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _number(value, name: str, *, kind=float, minimum=None, maximum=None, allow_none=False):
    if value is None and allow_none:
        return None
    if isinstance(value, bool):
        raise SpecError(f"{name} 必须是数值")
    try:
        out = kind(value)
    except (TypeError, ValueError, OverflowError):
        raise SpecError(f"{name} 必须是{'整数' if kind is int else '数值'}：{value!r}") from None
    if not math.isfinite(out):
        raise SpecError(f"{name} 必须是有限数值：{value!r}")
    if kind is int and float(value) != out:
        raise SpecError(f"{name} 必须是整数：{value!r}")
    if minimum is not None and out < minimum:
        raise SpecError(f"{name} 不能小于 {minimum}")
    if maximum is not None and out > maximum:
        raise SpecError(f"{name} 不能大于 {maximum}")
    return out


def _cast_space_value(key: str, value):
    caster = SINGLE_ARGS[key]
    if caster is bool:
        if not isinstance(value, bool):
            raise SpecError(f"搜索空间 {key} 的取值必须是 true/false")
        return value
    return _number(value, f"搜索空间 {key}", kind=caster)


def transfer_status(fixed: dict | None, repo_root: Path) -> tuple[bool, str | None]:
    """Is transfer learning usable with these fixed settings: ``pretrained`` set and its weights converted."""
    fixed = fixed or {}
    if not fixed.get("pretrained"):
        return False, NO_PRETRAINED
    path = pretrained_path(fixed.get("arch", "resnet18"), fixed["pretrained"], repo_root)
    if not path.is_file():
        return False, f"预训练权重不存在：{path}（先运行 tools/convert_torchvision_weights.py）"
    return True, None


def unavailable_keys(spec: dict, repo_root: Path) -> dict:
    """Search keys this campaign cannot use, with the reason (spec §6.1: capability check)."""
    ok, why = transfer_status(spec.get("fixed"), repo_root)
    return {} if ok else {key: why for key in TRANSFER_KEYS}


def new_campaign_id(task: str) -> str:
    short = {"donkey_resnet18_single": "donkey-r18"}.get(task, task.replace("_", "-"))
    return f"{short}-{time.strftime('%Y%m%d-%H%M%S')}"


def default_ablation_lr_grid(lr_min: float = 1e-4, lr_max: float = 1e-3, count: int = 21) -> list[float]:
    """Generate ``count`` log-spaced learning rates in ``[lr_min, lr_max]`` rounded to 3 significant digits."""
    lo, hi = float(lr_min), float(lr_max)
    count = int(count)
    if lo <= 0 or hi <= 0 or hi < lo or count < 1:
        raise SpecError("lr_min/lr_max/count 无效")
    if count == 1 or hi == lo:
        return [float(f"{lo:.3g}")]
    log_lo, log_hi = math.log10(lo), math.log10(hi)
    values = [float(f"{10.0 ** (log_lo + (log_hi - log_lo) * i / (count - 1)):.3g}") for i in range(count)]
    # Clamp endpoints to exact bounds and keep unique sorted values.
    values[0] = lo
    values[-1] = hi
    return sorted(set(values))


def build_candidate_pool(space: dict, *, baseline: dict | None = None, seed: int = 0) -> list[dict]:
    """Build the full discrete grid over ``space``, exclude ``baseline``, and freeze a seeded order."""
    keys = [k for k in (*ACCURACY_KEYS, *TRANSFER_KEYS) if k in space]
    points = grid(space, keys)
    if baseline:
        base_key = {k: baseline.get(k, TRANSFER_DEFAULTS.get(k)) for k in keys}
        points = [p for p in points if p != base_key]
    rng = random.Random(int(seed))
    rng.shuffle(points)
    return points


def build_shared_warm_start(
    space: dict,
    *,
    count: int = 3,
    seed: int = 0,
    baseline: dict | None = None,
) -> list[dict]:
    """Generate ``count`` reproducible initial configs from log-uniform LR × discrete batch for Experiment B."""
    from .strategies.random_search import sample_config_from_space
    from .strategies.tpe import _accuracy_view

    count = int(count)
    if count <= 0:
        return []
    rng = random.Random(int(seed) + 104_729)
    seen = set()
    if baseline:
        seen.add(_accuracy_view(baseline))
    out: list[dict] = []
    for _ in range(max(64, count * 32)):
        if len(out) >= count:
            break
        cand = sample_config_from_space(space, rng)
        view = _accuracy_view(cand)
        if view in seen:
            continue
        seen.add(view)
        out.append(cand)
    return out


def _validate_candidate_list(items, field_name: str, spec: dict, allowed_keys: set[str]) -> list[dict]:
    if not isinstance(items, list) or not items:
        raise SpecError(f"{field_name} 必须是非空列表或 null")
    out: list[dict] = []
    for i, item in enumerate(items):
        if not isinstance(item, dict) or not item:
            raise SpecError(f"{field_name}[{i}] 必须是 JSON 对象")
        cleaned: dict = {}
        for k, v in item.items():
            if k not in allowed_keys:
                raise SpecError(f"{field_name}[{i}] 包含不支持的键：{k}")
            casted = _cast_space_value(k, v)
            if k in spec["space"] and not in_space(spec, k, casted):
                raise SpecError(f"{field_name}[{i}] 的 {k}={casted} 超出搜索空间")
            cleaned[k] = casted
        for req in ACCURACY_KEYS:
            if req not in cleaned:
                raise SpecError(f"{field_name}[{i}] 缺少 {req}")
        out.append(cleaned)
    return out


def validate_spec(raw: dict, repo_root: Path) -> dict:
    """Merge ``raw`` onto the defaults of its mode and check every field; returns the full spec."""
    if not isinstance(raw, dict):
        raise SpecError("campaign 配置必须是 JSON 对象")
    mode = raw.get("mode", "dev")
    if not isinstance(mode, str) or mode not in MODES:
        raise SpecError("mode 只能是 dev 或 formal")
    defaults = default_spec(mode)
    for key, value in raw.items():
        if key == "retention" and isinstance(value, (str, dict)):
            continue
        if key == "lineage" and value is None:
            continue
        if isinstance(defaults.get(key), dict) and not isinstance(value, dict):
            raise SpecError(f"{key} 必须是 JSON 对象")
    unknown = set(raw) - set(default_spec())
    if unknown:
        raise SpecError(f"不支持的字段：{', '.join(sorted(unknown))}")
    raw_for_merge = dict(raw)
    raw_retention = raw_for_merge.pop("retention", None)
    raw_lineage = raw_for_merge.pop("lineage", None)
    spec = _merge(default_spec(mode), raw_for_merge)
    spec["schema_version"] = SCHEMA_VERSION
    spec["retention"] = _normalize_retention(raw_retention, mode=mode)
    if isinstance(raw_lineage, dict):
        unknown_lin = set(raw_lineage) - set(defaults["lineage"])
        if unknown_lin:
            raise SpecError(f"lineage 包含不支持的字段：{', '.join(sorted(unknown_lin))}")
        spec["lineage"] = {**defaults["lineage"], **raw_lineage}

    if not isinstance(spec["task"], str) or spec["task"] not in TASKS:
        raise SpecError(f"未知任务：{spec['task']}")
    if spec["campaign_id"] is None:
        spec["campaign_id"] = new_campaign_id(spec["task"])
    if not valid_campaign_id(spec["campaign_id"]):
        raise SpecError("campaign_id 只能由小写字母、数字、- 和 _ 组成，长度 3～64")
    metric, direction = spec["objective"].get("metric"), spec["objective"].get("direction")
    if not isinstance(metric, str) or metric not in TASKS[spec["task"]]["metrics"]:
        raise SpecError(f"任务 {spec['task']} 不支持目标指标 {metric}")
    if direction not in ("minimize", "maximize"):
        raise SpecError("objective.direction 只能是 minimize 或 maximize")

    base = spec["baseline"]
    base["lr"] = _number(base.get("lr"), "baseline.lr", minimum=1e-12)
    base["batch"] = _number(base.get("batch"), "baseline.batch", kind=int, minimum=1)
    base["num_workers"] = _number(base.get("num_workers", 0), "baseline.num_workers", kind=int, minimum=0)
    seeds = base.get("seeds")
    if not isinstance(seeds, list) or not seeds:
        raise SpecError("baseline.seeds 必须是非空列表")
    base["seeds"] = [_number(s, "baseline.seeds", kind=int, minimum=0) for s in seeds]
    if len(set(base["seeds"])) != len(base["seeds"]):
        raise SpecError("baseline.seeds 不能重复")

    # Validate experiment block early so controlled-mode invariants govern rollback/llm/space/fixed.
    exp = spec["experiment"]
    unknown_exp = set(exp) - set(defaults["experiment"])
    if unknown_exp:
        raise SpecError(f"experiment 包含不支持的字段：{', '.join(sorted(unknown_exp))}")
    for bkey in ("controlled", "feedback_reordering", "allow_early_stop_ranking"):
        if type(exp.get(bkey)) is not bool:
            raise SpecError(f"experiment.{bkey} 必须是布尔值")
    if exp.get("kind") is not None and exp["kind"] not in EXPERIMENT_KINDS:
        raise SpecError(f"experiment.kind 只能是 {', '.join(EXPERIMENT_KINDS)} 或 null")
    if exp.get("arm") is not None and exp["arm"] not in EXPERIMENT_ARMS:
        raise SpecError(f"experiment.arm 只能是 {', '.join(EXPERIMENT_ARMS)} 或 null")
    if exp.get("group_id") is not None and not valid_campaign_id(exp["group_id"]):
        raise SpecError("experiment.group_id 只能由小写字母、数字、- 和 _ 组成，长度 3～64")
    exp["search_seed"] = _number(exp.get("search_seed"), "experiment.search_seed", kind=int, minimum=0, allow_none=True)
    exp["screen_seed"] = _number(exp.get("screen_seed"), "experiment.screen_seed", kind=int, minimum=0, allow_none=True)
    exp["reproduction_repeats"] = _number(exp.get("reproduction_repeats", 0), "experiment.reproduction_repeats",
                                          kind=int, minimum=0, maximum=10)
    exp["reproduction_tolerance"] = _number(exp.get("reproduction_tolerance", 1e-4), "experiment.reproduction_tolerance",
                                            minimum=0.0)
    exp["max_judgment_rounds"] = _number(exp.get("max_judgment_rounds", 3), "experiment.max_judgment_rounds",
                                         kind=int, minimum=1, maximum=10)
    if exp.get("experience_snapshot") is not None and not isinstance(exp["experience_snapshot"], str):
        raise SpecError("experiment.experience_snapshot 必须是字符串路径或 null")

    controlled = bool(exp["controlled"])

    fixed = spec["fixed"]
    for key in list(fixed):
        if key in ("split_file",) + SPLIT_KEYS:
            continue
        if key not in SINGLE_ARGS:
            raise SpecError(f"fixed 中不支持的训练参数：{key}")
        if key in ACCURACY_KEYS or key == "seed" or key in base:
            raise SpecError(f"fixed 不能包含 {key}（由基线、搜索空间或 seed 决定）")
    try:
        data = normalize_dataset(fixed.get("data"))
    except DatasetError as exc:
        raise SpecError(f"fixed.data：{exc}") from exc
    # The default set stays implicit: campaigns written before data sets could be chosen keep their meaning.
    fixed.pop("data", None)
    if data != DEFAULT_DATA:
        fixed["data"] = data
    fixed["max_samples"] = _number(fixed.get("max_samples", 0), "fixed.max_samples", kind=int, minimum=0)
    fixed["epochs"] = _number(fixed.get("epochs", 1), "fixed.epochs", kind=int, minimum=1)
    fixed["val_size"] = _number(fixed.get("val_size", 0), "fixed.val_size", kind=int, minimum=1)
    fixed["split_seed"] = _number(fixed.get("split_seed", 42), "fixed.split_seed", kind=int, minimum=0)
    fixed["test_size"] = _number(fixed.get("test_size", 0), "fixed.test_size", kind=int, minimum=0)
    fixed["block_size"] = _number(fixed.get("block_size", 50), "fixed.block_size", kind=int, minimum=1)
    if fixed.get("split_kind", "random") not in ("random", "time_block"):
        raise SpecError("fixed.split_kind 只能是 random 或 time_block")
    fixed["split_kind"] = fixed.get("split_kind", "random")
    if controlled:
        if metric != "val_angle_mae" or direction != "minimize":
            raise SpecError("对照模式必须固定 objective 为 val_angle_mae（minimize）")
        if fixed.get("best_metric") is None:
            fixed["best_metric"] = "val_angle_mae"
        elif fixed.get("best_metric") != "val_angle_mae":
            raise SpecError("对照模式必须固定 fixed.best_metric=val_angle_mae")
    if mode == "formal":
        # Spec §13, GPU acceptance 5: a formal campaign has 3 seeds, a time-block split and a held-out test set.
        if fixed["split_kind"] != "time_block" or fixed["test_size"] < 1:
            raise SpecError("正式 campaign 必须按时间段划分（split_kind=time_block）并留出测试集（test_size ≥ 1）")
        if len(base["seeds"]) < 3:
            raise SpecError("正式 campaign 至少需要 3 个基线 seed")

    space = spec["space"]
    if not isinstance(space, dict) or not space:
        raise SpecError("space 必须是非空对象")
    strategy = spec["strategy"]
    if strategy.get("name") not in STRATEGIES:
        raise SpecError(f"strategy.name 只能是 {', '.join(STRATEGIES)}")
    allowed = (
        set(ACCURACY_KEYS)
        | (set(TPE_KEYS) if strategy["name"] in ("tpe", "random_search") else set())
        | set(TRANSFER_KEYS)
    )
    unavailable = unavailable_keys(spec, repo_root)
    for key, values in space.items():
        if key in unavailable:
            raise SpecError(f"搜索空间不能包含 {key}：{unavailable[key]}")
        if key in fixed:
            raise SpecError(f"{key} 不能同时出现在 fixed 与搜索空间中")
        if key not in allowed:
            extra = "（正则项只在 TPE 策略中搜索）" if key in TPE_KEYS else ""
            raise SpecError(f"搜索空间不支持 {key}{extra}；num_workers 等由吞吐量决定")
        if not isinstance(values, list) or not values:
            raise SpecError(f"搜索空间 {key} 必须是非空列表")
        space[key] = sorted({_cast_space_value(key, v) for v in values})
    for key in ACCURACY_KEYS:
        if key not in space:
            raise SpecError(f"搜索空间必须包含 {key}")
    if any(v <= 0 for v in space["lr"]) or any(v < 1 for v in space["batch"]):
        raise SpecError("搜索空间中的 lr 必须为正数，batch 必须为正整数")
    if any(not 0 <= v <= MAX_FREEZE_STAGES for v in space.get("freeze_stages", [])):
        raise SpecError(f"搜索空间中的 freeze_stages 必须在 0 到 {MAX_FREEZE_STAGES} 之间")
    if any(v <= 0 for v in space.get("backbone_lr_mult", [])):
        raise SpecError("搜索空间中的 backbone_lr_mult 必须为正数")

    if controlled and exp["kind"] == "search_ablation":
        if exp["feedback_reordering"]:
            raise SpecError("实验 B（搜索算法对照）必须关闭反馈改序（feedback_reordering=false）")
        if set(space.keys()) != set(ACCURACY_KEYS):
            raise SpecError("实验 B 第一版只搜索 lr 与 batch")

    if exp["candidate_pool"] is not None:
        exp["candidate_pool"] = _validate_candidate_list(exp["candidate_pool"], "experiment.candidate_pool", spec, allowed)
    elif controlled and exp["kind"] == "feedback_ablation":
        pool_seed = exp["search_seed"] if exp["search_seed"] is not None else int(strategy.get("seed", 0))
        exp["candidate_pool"] = build_candidate_pool(space, baseline=base, seed=pool_seed)
    if exp["shared_warm_start"] is not None:
        exp["shared_warm_start"] = _validate_candidate_list(
            exp["shared_warm_start"], "experiment.shared_warm_start", spec, allowed
        )

    grid_size = 1
    for key in (*ACCURACY_KEYS, *TRANSFER_KEYS):
        grid_size *= len(space.get(key, [None]))
    continuous = False
    if strategy["name"] in ("tpe", "random_search"):
        continuous = len(space["lr"]) > 1 or any(
            len([v for v in space[k] if v > 0]) > 1 for k in ("weight_decay", "dropout") if k in space
        )
        if continuous:
            max_grid = 500
        else:
            max_grid = grid_size
            if "augment" in space:
                max_grid *= len(space["augment"])
            regs = [k for k in ("weight_decay", "dropout") if k in space]
            if regs:
                max_grid *= 1 + sum(len([v for v in space[k] if v > 0]) for k in regs)
            max_grid = max(1, min(500, max_grid))
    else:
        max_grid = max(1, grid_size)
    if exp["candidate_pool"] is not None:
        max_grid = max(max_grid, len(exp["candidate_pool"]))

    budget = spec["budget"]
    budget["max_trials"] = _number(budget.get("max_trials"), "budget.max_trials", kind=int, minimum=1, maximum=500)
    budget["trial_timeout_s"] = _number(budget.get("trial_timeout_s"), "budget.trial_timeout_s", minimum=1)
    budget["wall_time_s"] = _number(budget.get("wall_time_s"), "budget.wall_time_s", minimum=1)
    budget["max_retries"] = _number(budget.get("max_retries", 1), "budget.max_retries", kind=int, minimum=0,
                                    maximum=3)
    budget["max_gpu_memory_mb"] = _number(budget.get("max_gpu_memory_mb"), "budget.max_gpu_memory_mb",
                                          minimum=1, allow_none=True)
    budget["search_trial_budget"] = _number(budget.get("search_trial_budget"), "budget.search_trial_budget",
                                            kind=int, minimum=1, maximum=500, allow_none=True)
    budget["search_seconds_budget"] = _number(budget.get("search_seconds_budget"), "budget.search_seconds_budget",
                                              minimum=1, allow_none=True)
    budget["confirm_trial_budget"] = _number(budget.get("confirm_trial_budget"), "budget.confirm_trial_budget",
                                             kind=int, minimum=0, maximum=200, allow_none=True)
    budget["confirm_seconds_budget"] = _number(budget.get("confirm_seconds_budget"), "budget.confirm_seconds_budget",
                                               minimum=0, allow_none=True)
    budget["eval_seconds_budget"] = _number(budget.get("eval_seconds_budget"), "budget.eval_seconds_budget",
                                            minimum=0, allow_none=True)

    if "max_candidates" not in (raw.get("strategy") or {}):
        if budget["search_trial_budget"] is not None:
            strategy["max_candidates"] = min(int(budget["search_trial_budget"]), max_grid)
        elif not (strategy["name"] in ("tpe", "random_search") and continuous):
            # the default shrinks to a small discrete grid
            strategy["max_candidates"] = min(int(strategy["max_candidates"]), max_grid)
    strategy["max_candidates"] = _number(strategy.get("max_candidates", 6), "strategy.max_candidates", kind=int,
                                         minimum=1, maximum=max_grid)
    strategy["seed"] = _number(strategy.get("seed", 0), "strategy.seed", kind=int, minimum=0)

    online = spec["online"]
    online["divergence_windows"] = _number(online.get("divergence_windows"), "online.divergence_windows", kind=int,
                                           minimum=1)
    online["divergence_factor"] = _number(online.get("divergence_factor"), "online.divergence_factor", minimum=1.0)
    online["window_steps"] = _number(online.get("window_steps", 10), "online.window_steps", kind=int, minimum=1)
    online["hang_timeout_s"] = _number(online.get("hang_timeout_s"), "online.hang_timeout_s", minimum=1)
    online["gpu_idle_pct"] = _number(online.get("gpu_idle_pct", 35.0), "online.gpu_idle_pct", minimum=0,
                                     maximum=100)
    # Loss explosion (a divergence without a rising trend): EMA above this multiple of the first loss for
    # divergence_windows windows; 0 turns the check off.
    online["explosion_factor"] = _number(online.get("explosion_factor", 100.0), "online.explosion_factor", minimum=0)
    if 0 < online["explosion_factor"] < 2:
        raise SpecError("online.explosion_factor 必须为 0（关闭）或不小于 2")

    confirm = spec["confirm"]
    confirm["top_k"] = _number(confirm.get("top_k", 2), "confirm.top_k", kind=int, minimum=0, maximum=2)
    if confirm.get("seeds") is not None:
        if not isinstance(confirm["seeds"], list) or not confirm["seeds"]:
            raise SpecError("confirm.seeds 必须是非空列表或 null")
        confirm["seeds"] = [_number(s, "confirm.seeds", kind=int, minimum=0) for s in confirm["seeds"]]

    specialists = spec["specialists"]
    if (not isinstance(specialists, list) or any(not isinstance(s, str) for s in specialists)
            or set(specialists) - set(SPECIALISTS)):
        raise SpecError(f"specialists 只能取 {', '.join(SPECIALISTS)}")
    spec["specialists"] = list(dict.fromkeys(specialists))

    llm = spec["llm"]
    raw_llm = raw.get("llm") or {}
    if controlled:
        if raw_llm.get("enabled") is True:
            raise SpecError("对照模式必须设置 llm.enabled=false")
        llm["enabled"] = False
    if type(llm.get("enabled")) is not bool:
        raise SpecError("llm.enabled 必须是布尔值")
    llm["max_calls"] = _number(llm.get("max_calls", MAX_LLM_CALLS), "llm.max_calls", kind=int, minimum=0,
                               maximum=MAX_LLM_CALLS)
    llm["max_total_tokens"] = _number(llm.get("max_total_tokens"), "llm.max_total_tokens", kind=int, minimum=1,
                                      allow_none=True)

    rollback = spec["rollback"]
    raw_rollback = raw.get("rollback") or {}
    if controlled:
        if raw_rollback.get("enabled") is True or raw_rollback.get("oom_half_batch") is True:
            raise SpecError("对照模式（experiment.controlled=true）禁用参数变更型回滚与自动 OOM 派生")
        rollback["enabled"] = False
        rollback["oom_half_batch"] = False
    if type(rollback.get("enabled")) is not bool or type(rollback.get("oom_half_batch")) is not bool:
        raise SpecError("rollback.enabled 和 rollback.oom_half_batch 必须是布尔值")
    rollback["max_rollbacks"] = _number(rollback.get("max_rollbacks", 2), "rollback.max_rollbacks", kind=int,
                                        minimum=0, maximum=5)
    rollback["lr_factor"] = _number(rollback.get("lr_factor", 0.5), "rollback.lr_factor", minimum=0.01, maximum=0.99)
    rollback["state_every"] = _number(rollback.get("state_every", 100), "rollback.state_every", kind=int, minimum=1)

    closed_loop = spec["closed_loop"]
    if type(closed_loop.get("enabled")) is not bool:
        raise SpecError("closed_loop.enabled 必须是布尔值")
    sim_val = closed_loop.get("sim")
    if sim_val is not None:
        if not isinstance(sim_val, str) or not sim_val.strip():
            raise SpecError("closed_loop.sim 必须是非空字符串或 null")
        closed_loop["sim"] = sim_val.strip()
    if closed_loop.get("track", "lake") not in ("lake", "jungle"):
        raise SpecError("closed_loop.track 只能是 lake 或 jungle")
    closed_loop["track"] = closed_loop.get("track", "lake")
    closed_loop["speed_mph"] = _number(closed_loop.get("speed_mph", 12.0), "closed_loop.speed_mph", minimum=0.1)
    closed_loop["seconds"] = _number(closed_loop.get("seconds", 60.0), "closed_loop.seconds", minimum=0.5)
    if closed_loop.get("device", "auto") not in ("auto", "cuda", "cpu"):
        raise SpecError("closed_loop.device 只能是 auto、cuda 或 cpu")
    closed_loop["device"] = closed_loop.get("device", "auto")
    closed_loop["max_models"] = _number(
        closed_loop.get("max_models", 2), "closed_loop.max_models", kind=int, minimum=1, maximum=10
    )
    closed_loop["timeout_s"] = _number(closed_loop.get("timeout_s", 600.0), "closed_loop.timeout_s", minimum=5.0)
    if spec["created_by"] not in ("user", "llm"):
        raise SpecError("created_by 只能是 user 或 llm")
    if not isinstance(spec.get("title") or "", str):
        raise SpecError("title 必须是字符串")

    # The baseline itself must be a valid training: device/backend/dtype combinations are checked here once.
    try:
        validate_single(resolve_args(spec, baseline_params(spec, base["seeds"][0]), check_split=False), repo_root)
    except ValidationError as exc:
        raise SpecError(f"基线配置无效：{exc}") from exc
    return spec


def build_paired_experiment(config: dict, repo_root: Path) -> dict:
    """Build and validate a paired controlled experiment (Experiment A or Experiment B) with dry-run preview.

    Returns search space summary, paired seeds, explicit phase budgets (baseline / search / confirm),
    rotated execution order per search seed, validated arm ``CampaignSpec`` dicts, the single varying factor,
    and a ready-to-use cross-campaign comparison ``manifest``.
    """
    if not isinstance(config, dict):
        raise SpecError("配对实验配置必须是 JSON 对象")
    kind = config.get("kind")
    if kind not in ("feedback_ablation", "search_ablation"):
        raise SpecError("kind 只能是 feedback_ablation（实验 A）或 search_ablation（实验 B）")
    mode = config.get("mode", "dev")
    if mode not in MODES:
        raise SpecError("mode 只能是 dev 或 formal")

    prefix = "exp-a" if kind == "feedback_ablation" else "exp-b"
    group_id = config.get("group_id") or f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}"
    if not valid_campaign_id(group_id):
        raise SpecError("group_id 只能由小写字母、数字、- 和 _ 组成，长度 3～64")

    search_seeds = config.get("search_seeds")
    if search_seeds is None:
        search_seeds = [0, 1, 2]
    if not isinstance(search_seeds, list) or not search_seeds:
        raise SpecError("search_seeds 必须是非空整数列表")
    search_seeds = [_number(s, "search_seeds", kind=int, minimum=0) for s in search_seeds]
    if len(set(search_seeds)) != len(search_seeds):
        raise SpecError("search_seeds 不能重复")

    default_baseline_seeds = [1, 2, 3] if mode == "formal" else [1, 2]
    baseline_seeds = config.get("baseline_seeds")
    if baseline_seeds is None:
        baseline_seeds = list(default_baseline_seeds)
    baseline_seeds = [_number(s, "baseline_seeds", kind=int, minimum=0) for s in baseline_seeds]
    if not baseline_seeds or len(set(baseline_seeds)) != len(baseline_seeds):
        raise SpecError("baseline_seeds 必须是非空不重复列表")

    screen_seed = config.get("screen_seed")
    screen_seed = int(baseline_seeds[0]) if screen_seed is None else _number(screen_seed, "screen_seed", kind=int, minimum=0)

    confirm_seeds_cfg = config.get("confirm_seeds")
    if confirm_seeds_cfg is None:
        confirm_seeds_cfg = [101, 102, 103] if len(baseline_seeds) >= 3 else [101, 102]
    confirm_seeds_cfg = [_number(s, "confirm_seeds", kind=int, minimum=0) for s in confirm_seeds_cfg]
    if not confirm_seeds_cfg or len(set(confirm_seeds_cfg)) != len(confirm_seeds_cfg):
        raise SpecError("confirm_seeds 必须是非空不重复列表")

    lr_min = _number(config.get("lr_min", 1e-4), "lr_min", minimum=1e-12)
    lr_max = _number(config.get("lr_max", 1e-3), "lr_max", minimum=lr_min)
    lr_grid_count = _number(config.get("lr_grid_count", 21), "lr_grid_count", kind=int, minimum=2, maximum=100)
    batches = config.get("batches", [1, 2, 4])
    if not isinstance(batches, list) or not batches:
        raise SpecError("batches 必须是非空正整数列表")
    batches = sorted({_number(b, "batches", kind=int, minimum=1) for b in batches})

    base_cfg = {"lr": 0.001, "batch": 2, "num_workers": 0, **(config.get("baseline") or {}), "seeds": baseline_seeds}
    confirm_top_k = _number(config.get("confirm_top_k", 1), "confirm_top_k", kind=int, minimum=1, maximum=2)
    search_trial_budget = _number(
        config.get("search_trial_budget", 40 if mode == "formal" else 6),
        "search_trial_budget",
        kind=int,
        minimum=1,
        maximum=500,
    )
    baseline_trials = len(baseline_seeds)
    extra_baseline_confirm = sum(1 for s in confirm_seeds_cfg if s not in baseline_seeds)
    confirm_trial_budget = confirm_top_k * len(confirm_seeds_cfg) + extra_baseline_confirm
    total_max_trials = baseline_trials + search_trial_budget + confirm_trial_budget

    trial_timeout_s = _number(config.get("trial_timeout_s", 1800.0), "trial_timeout_s", minimum=1.0)
    search_seconds_budget = _number(config.get("search_seconds_budget"), "search_seconds_budget", minimum=1.0, allow_none=True)
    confirm_seconds_budget = _number(config.get("confirm_seconds_budget"), "confirm_seconds_budget", minimum=0.0, allow_none=True)
    eval_seconds_budget = _number(config.get("eval_seconds_budget"), "eval_seconds_budget", minimum=0.0, allow_none=True)
    wall_time_s = _number(config.get("wall_time_s"), "wall_time_s", minimum=1.0, allow_none=True)
    if wall_time_s is None:
        if search_seconds_budget is not None or confirm_seconds_budget is not None:
            baseline_est_s = baseline_trials * trial_timeout_s
            wall_time_s = baseline_est_s + (search_seconds_budget or search_trial_budget * trial_timeout_s) + (
                confirm_seconds_budget or confirm_trial_budget * trial_timeout_s
            )
        else:
            wall_time_s = max(14400.0, total_max_trials * trial_timeout_s)
    if search_seconds_budget is None:
        reserve = confirm_seconds_budget or (confirm_trial_budget * trial_timeout_s * 0.5)
        search_seconds_budget = max(trial_timeout_s, wall_time_s - reserve)
    if confirm_seconds_budget is None:
        confirm_seconds_budget = max(trial_timeout_s, confirm_trial_budget * min(trial_timeout_s, wall_time_s / max(1, total_max_trials)))

    warm_start_count = (
        _number(config.get("warm_start_count", min(3, search_trial_budget)), "warm_start_count",
                kind=int, minimum=0, maximum=search_trial_budget)
        if kind == "search_ablation"
        else 0
    )
    include_reference = bool(config.get("include_reference", False)) if kind == "search_ablation" else False
    fixed_overrides = dict(config.get("fixed") or {})
    fixed_overrides.setdefault("best_metric", "val_angle_mae")
    online_overrides = dict(config.get("online") or {})
    specialists = list(config.get("specialists") or ["gpu_monitor", "benchmark"])
    retention = config.get("retention")
    experience_snapshot = config.get("experience_snapshot")
    allow_early_stop_ranking = bool(config.get("allow_early_stop_ranking", False))
    reproduction_repeats = _number(config.get("reproduction_repeats", 0), "reproduction_repeats", kind=int, minimum=0, maximum=10)
    reproduction_tolerance = _number(config.get("reproduction_tolerance", 1e-4), "reproduction_tolerance", minimum=0.0)
    max_judgment_rounds = _number(config.get("max_judgment_rounds", 3), "max_judgment_rounds", kind=int, minimum=1, maximum=10)
    title_prefix = config.get("title") or ("实验 A：逐轮反馈消融" if kind == "feedback_ablation" else "实验 B：TPE vs 随机搜索")

    budget_block = {
        "max_trials": total_max_trials,
        "trial_timeout_s": trial_timeout_s,
        "wall_time_s": wall_time_s,
        "max_retries": _number(config.get("max_retries", 1), "max_retries", kind=int, minimum=0, maximum=3),
        "max_gpu_memory_mb": _number(config.get("max_gpu_memory_mb"), "max_gpu_memory_mb", minimum=1, allow_none=True),
        "search_trial_budget": search_trial_budget,
        "search_seconds_budget": search_seconds_budget,
        "confirm_trial_budget": confirm_trial_budget,
        "confirm_seconds_budget": confirm_seconds_budget,
        "eval_seconds_budget": eval_seconds_budget,
    }

    if kind == "feedback_ablation":
        lr_values = default_ablation_lr_grid(lr_min, lr_max, lr_grid_count)
        shared_space = {"lr": lr_values, "batch": batches}
        sample_pool = build_candidate_pool(shared_space, baseline=base_cfg, seed=search_seeds[0])
        pool_size = len(sample_pool)
        varying_factor = "逐轮反馈是否可改序候补池（对照组按冻结初始顺序依次运行；实验组从同一池与初序出发，按 Finding 与规则优先选中池内未运行配置）"
    else:
        shared_space = {"lr": [lr_min, lr_max], "batch": batches}
        pool_size = None
        varying_factor = "搜索算法（对照组为同分布随机搜索 random_search；实验组为 Optuna TPE，共享相同预热样本且关闭专业规则改序）"

    campaigns: list[dict] = []
    execution_order: list[dict] = []
    manifest_pairs: list[dict] = []

    for seed_idx, sseed in enumerate(search_seeds):
        arms = ["control", "treatment"] if seed_idx % 2 == 0 else ["treatment", "control"]
        if include_reference:
            arms.append("reference")
        pair_entry: dict = {"search_seed": sseed, "arm_order": list(arms)}
        cids_in_order: list[str] = []

        pool = build_candidate_pool(shared_space, baseline=base_cfg, seed=sseed) if kind == "feedback_ablation" else None
        warm = (
            build_shared_warm_start(shared_space, count=warm_start_count, seed=sseed, baseline=base_cfg)
            if kind == "search_ablation"
            else None
        )

        for order_pos, arm in enumerate(arms):
            arm_slug = {"control": "ctrl", "treatment": "treat", "reference": "ref"}[arm]
            cid = f"{group_id}-s{sseed}-{arm_slug}"
            if len(cid) > 64:
                cid = f"{group_id[:48]}-s{sseed}-{arm_slug}"

            if kind == "feedback_ablation":
                strategy_cfg = {"name": "candidate_list", "max_candidates": search_trial_budget, "seed": sseed}
                space_cfg = copy.deepcopy(shared_space)
                feedback_flag = arm == "treatment"
                arm_pool = copy.deepcopy(pool)
                arm_warm = None
                arm_label = "实验组（开反馈改序）" if feedback_flag else "对照组（冻结顺序）"
            else:
                if arm == "control":
                    strategy_cfg = {"name": "random_search", "max_candidates": search_trial_budget, "seed": sseed}
                    space_cfg = copy.deepcopy(shared_space)
                    arm_warm = copy.deepcopy(warm)
                    arm_pool = None
                    arm_label = "对照组（随机搜索）"
                elif arm == "treatment":
                    strategy_cfg = {"name": "tpe", "max_candidates": search_trial_budget, "seed": sseed}
                    space_cfg = copy.deepcopy(shared_space)
                    arm_warm = copy.deepcopy(warm)
                    arm_pool = None
                    arm_label = "实验组（TPE）"
                else:
                    strategy_cfg = {"name": "candidate_list", "max_candidates": search_trial_budget, "seed": sseed}
                    space_cfg = {"lr": default_ablation_lr_grid(lr_min, lr_max, lr_grid_count), "batch": batches}
                    arm_warm = None
                    arm_pool = build_candidate_pool(space_cfg, baseline=base_cfg, seed=sseed)
                    arm_label = "附加参照（分层 candidate_list）"
                feedback_flag = False

            raw_spec: dict = {
                "campaign_id": cid,
                "title": f"{title_prefix} · seed={sseed} · {arm_label}",
                "mode": mode,
                "task": "donkey_resnet18_single",
                "objective": {"metric": "val_angle_mae", "direction": "minimize"},
                "baseline": copy.deepcopy(base_cfg),
                "fixed": copy.deepcopy(fixed_overrides),
                "space": space_cfg,
                "strategy": strategy_cfg,
                "budget": copy.deepcopy(budget_block),
                "online": copy.deepcopy(online_overrides),
                "confirm": {"top_k": confirm_top_k, "seeds": list(confirm_seeds_cfg)},
                "specialists": list(specialists),
                "llm": {"enabled": False},
                "rollback": {"enabled": False, "oom_half_batch": False},
                "experiment": {
                    "controlled": True,
                    "kind": kind,
                    "group_id": group_id,
                    "arm": arm,
                    "search_seed": sseed,
                    "screen_seed": screen_seed,
                    "feedback_reordering": feedback_flag,
                    "candidate_pool": arm_pool,
                    "shared_warm_start": arm_warm,
                    "experience_snapshot": experience_snapshot,
                    "allow_early_stop_ranking": allow_early_stop_ranking,
                    "reproduction_repeats": reproduction_repeats,
                    "reproduction_tolerance": reproduction_tolerance,
                    "max_judgment_rounds": max_judgment_rounds,
                },
            }
            if retention is not None:
                raw_spec["retention"] = copy.deepcopy(retention)
            if config.get("closed_loop") is not None:
                raw_spec["closed_loop"] = copy.deepcopy(config["closed_loop"])

            validated = validate_spec(raw_spec, repo_root)
            campaigns.append({
                "arm": arm,
                "search_seed": sseed,
                "order_index": order_pos,
                "campaign_id": validated["campaign_id"],
                "spec": validated,
            })
            pair_entry[arm] = validated["campaign_id"]
            cids_in_order.append(validated["campaign_id"])

        execution_order.append({
            "search_seed": sseed,
            "arm_order": arms,
            "campaign_ids": cids_in_order,
        })
        manifest_pairs.append(pair_entry)

    sample_spec = campaigns[0]["spec"]
    phase_budget = {
        "baseline_trials": baseline_trials,
        "search_trial_budget": search_trial_budget,
        "confirm_trial_budget": confirm_trial_budget,
        "confirm_candidate_trials": confirm_top_k * len(confirm_seeds_cfg),
        "confirm_baseline_extra_trials": extra_baseline_confirm,
        "total_max_trials": total_max_trials,
        "search_seconds_budget": search_seconds_budget,
        "confirm_seconds_budget": confirm_seconds_budget,
        "eval_seconds_budget": eval_seconds_budget,
        "total_wall_time_s": wall_time_s,
        "trial_timeout_s": trial_timeout_s,
    }
    manifest = {
        "group_id": group_id,
        "kind": kind,
        "title": title_prefix,
        "varying_factor": varying_factor,
        "shared_budget": phase_budget,
        "seeds": {
            "search_seeds": search_seeds,
            "baseline_seeds": baseline_seeds,
            "screen_seed": screen_seed,
            "confirm_seeds": confirm_seeds_cfg,
        },
        "pairs": manifest_pairs,
    }
    return {
        "group_id": group_id,
        "kind": kind,
        "title": title_prefix,
        "varying_factor": varying_factor,
        "fixed_invariants": {
            "objective": sample_spec["objective"],
            "best_metric": sample_spec["fixed"].get("best_metric"),
            "baseline": sample_spec["baseline"],
            "fixed": sample_spec["fixed"],
            "online": sample_spec["online"],
            "rollback": sample_spec["rollback"],
            "llm": sample_spec["llm"],
            "retention": sample_spec["retention"],
            "experience_snapshot": experience_snapshot,
        },
        "search_space": {
            "keys": sorted(shared_space.keys()),
            "lr_bounds": [lr_min, lr_max],
            "lr_values": shared_space["lr"],
            "batch": batches,
            "pool_size": pool_size,
            "warm_start_count": warm_start_count if kind == "search_ablation" else 0,
            "include_reference": include_reference,
        },
        "seeds": manifest["seeds"],
        "phase_budget": phase_budget,
        "execution_order": execution_order,
        "campaigns": campaigns,
        "manifest": manifest,
    }


preview_paired_experiment = build_paired_experiment


def baseline_params(spec: dict, seed: int) -> dict:
    base = spec["baseline"]
    return {"lr": base["lr"], "batch": base["batch"], "num_workers": base["num_workers"], "seed": int(seed)}


def resolve_args(spec: dict, params: dict, *, check_split: bool = True) -> dict:
    """apps.train arguments of one trial: fixed settings, trial parameters, then the trial defaults."""
    fixed = {k: v for k, v in spec["fixed"].items() if k not in SPLIT_KEYS and k != "split_file"}
    args = {**TRIAL_DEFAULTS, **fixed, **params}
    if (fixed.get("pretrained") and "transfer" in spec.get("specialists", ())
            and params == baseline_params(spec, spec["baseline"]["seeds"][0])):
        args["transfer_probe"] = True
    for key, default in TRANSFER_DEFAULTS.items():
        if args.get(key) == default:  # same run as leaving it out: keep fingerprints equal to the baseline's
            args.pop(key)
    if (spec.get("rollback") or {}).get("enabled") and args.get("distributed", "none") == "none":
        # After a divergence the healthy state lies a detection span (plus a trough window) back, and the run
        # goes on for a few steps until it is stopped: keep twice the span (the step-0 state is always kept).
        every = int(spec["rollback"]["state_every"])
        online = spec.get("online") or {}
        span = int(online.get("window_steps", 10)) * int(online.get("divergence_windows", 3))
        args.update(state_every=every, keep_states=max(2, -(-2 * span // every) + 2))
    split = spec["fixed"].get("split_file")
    if split:
        args["split_file"] = split
    elif check_split:
        raise SpecError("campaign 尚未生成固定的数据划分文件")
    else:
        args["val_size"] = spec["fixed"]["val_size"]
        args["split_seed"] = spec["fixed"]["split_seed"]
    return args


def grid(space: dict, keys=ACCURACY_KEYS) -> list[dict]:
    keys = [k for k in keys if k in space]
    return [dict(zip(keys, values)) for values in itertools.product(*(space[k] for k in keys))]


def in_space(spec: dict, key: str, value) -> bool:
    """Rule and LLM proposals may move inside the range of a searched key, not beyond it."""
    values = spec["space"].get(key)
    if values is None:
        return True
    if isinstance(values[0], bool):
        return value in values
    return min(values) <= value <= max(values)
