"""Job presets and submission validation for the console."""

from __future__ import annotations

import copy
import math
from pathlib import Path

from MyFlows.distributed.constants import KNOWN_TASKS, LEGAL_MODES
from MyFlows.distributed.sync import max_socket_resnet_width
from MyFlows.layers.resnet import BASIC_RESNETS
from MyFlows.transfer.registry import ARCHS as TRANSFER_ARCHS

from apps.common.datasets import DEFAULT_DATA, DatasetError, dataset_dir, dataset_key
from apps.common.datasets import normalize as normalize_dataset
from apps.common.image_preprocess import format_roi_crop, parse_roi_crop
from apps.train.common.regression_model import spatial_head_layout

MODE_LABELS = {
    ("single", "none"): "单进程基线",
    ("ps", "socket_json"): "PS · Socket JSON",
    ("ps", "grpc_proto"): "PS · gRPC",
    ("ring", "grpc_proto"): "Ring AllReduce · gRPC",
}
TASK_LABELS = {
    "synthetic": "合成数据 MLP（冒烟）",
    "mnist_mlp": "MNIST MLP",
    "donkey_cnn": "DonkeyCar 小 CNN",
    "donkey_resnet18": "DonkeyCar ResNet18",
}
DISTRIBUTED_KEYS = {
    "task", "mode", "transport", "train_workers", "shard_sizes", "device", "optimizer", "learning_rate", "seed",
    "global_batch", "epochs", "steps", "timeout", "evaluate", "eval_batch", "final_test", "profile", "monitor",
    "prepared_dir", "init_checkpoint", "save_epoch_checkpoints", "base_width", "resnet_stem", "bn_mode",
    "bn_statistics", "heartbeat_interval_s", "heartbeat_timeout_s", "poll_interval_s", "collect_history",
    "numerical_snapshots", "conv_backend", "image_h", "image_w", "hidden", "data_dir", "record_local_gradients",
}
# Arguments of apps.train.train_myflows_donkey, the formal training entry; distributed / workers / transport run
# the same loop as PS or Ring AllReduce data parallelism.
SINGLE_ARGS = {
    "max_samples": int, "epochs": int, "batch": int, "lr": float, "device": str, "dtype": str, "stem": str,
    "augment": bool, "graph_opt": bool, "checkpoint_every": int, "tb_log_interval": int, "weight_decay": float,
    "dropout": float, "early_stopping": bool, "patience": int, "val_size": int, "test_size": int,
    "sample_seed": int, "split_seed": int, "num_workers": int, "no_tensorboard": bool, "conv_backend": str,
    "distributed": str, "workers": int, "transport": str, "sync_timeout": float, "base_width": int, "seed": int,
    "state_every": int, "keep_states": int, "resume_state": str,
    "export_onnx": bool, "split_file": str, "phase_timing_every": int,
    "arch": str, "pretrained": str, "freeze_stages": int, "image_size": str, "input_norm": str,
    "backbone_lr_mult": float, "stage_lr_mults": str, "compat": str,
    "unfreeze_schedule": str, "freeze_mode": str, "bn_unfreeze": str,
    "feature_cache": bool, "transfer_probe": bool, "lora_rank": int, "lora_alpha": float,
    # A known data set (apps.common.datasets): the default DonkeyCar set when absent.
    "data": str,
    "regression_head": str, "learn_speed": bool, "speed_jitter_mph": float,
    "no_compress_checkpoints": bool,
    "roi_crop": str, "lr_schedule": str, "warmup_epochs": float, "min_lr": float,
    "loss": str, "huber_delta": float, "angle_weight": float, "throttle_weight": float, "turn_weight": float,
    "best_metric": str, "augment_preset": str,
}
MAX_FREEZE_STAGES = 5
# Parallel modes of the formal training entry: distributed value -> transports, as in apps.train.
TRAINING_PARALLEL = {"none": ("none",), "ps": ("grpc_proto", "socket_json"), "ring": ("grpc_proto",)}
MAX_WORKERS = 8
# Conv/pool backends of the donkey_* tasks and apps.train: backend -> (device, label, description). The
# two native CUDA backends differ only in the GEMM engine; register-tiled is the default on CUDA.
CONV_BACKENDS = {
    "cuda_native_register": ("cuda", "原生 · 寄存器分块", "原生 CUDA 算子，GEMM 用第 19 讲的寄存器分块 kernel"),
    "cuda_native_cublas": ("cuda", "原生 · cuBLAS", "原生 CUDA 算子，GEMM 调用 cuBLAS"),
    "cupy": ("cuda", "CuPy", "CuPy 数组实现的 im2col 卷积"),
    "numpy": ("cpu", "NumPy", "CPU 上的 NumPy 实现"),
}
DEFAULT_CONV_BACKEND = {"cuda": "cuda_native_register", "cpu": "numpy"}


class ValidationError(ValueError):
    pass


def conv_backends() -> list[dict]:
    return [{"value": value, "device": device, "label": label, "description": description,
             "default": DEFAULT_CONV_BACKEND[device] == value}
            for value, (device, label, description) in CONV_BACKENDS.items()]


def native_library() -> dict:
    """State of the native CUDA library. Jobs with a native backend build a missing or stale library
    themselves before training, so the form only reports it (and warns when CMake is missing)."""
    from MyFlows.ops.cuda_native.native import library_status

    return library_status()


def _check_conv_backend(backend, device: str | None, dtype: str | None) -> None:
    if backend not in CONV_BACKENDS:
        raise ValidationError(f"conv_backend 只能是 {', '.join(CONV_BACKENDS)}")
    if device in ("cpu", "cuda") and CONV_BACKENDS[backend][0] != device:
        raise ValidationError(f"conv_backend={backend} 不能用于 device={device}")
    if dtype == "float64" and backend.startswith("cuda_native"):
        raise ValidationError("原生 CUDA 后端只支持 float32")


def modes() -> list[dict]:
    return [{"mode": m, "transport": t, "label": MODE_LABELS.get((m, t), f"{m}/{t}")}
            for m, t in sorted(LEGAL_MODES, key=lambda mt: list(MODE_LABELS).index(mt) if mt in MODE_LABELS else 99)]


def _task_config(archive_root: Path | None, task: str) -> dict:
    from benchmark.config_paths import resolve_config_paths
    from benchmark.distributed_suite import base_config, task_config

    config = task_config(archive_root, task) if archive_root else resolve_config_paths(base_config(task))
    if task == "synthetic":
        config.pop("prepared_dir", None)
    return config


def distributed_presets(repo_root: Path, archive_root: Path | None) -> list[dict]:
    presets = []

    def add(pid, task, label, description, overrides=None):
        config = _task_config(archive_root, task)
        config.update(overrides or {})
        prepared = config.get("prepared_dir")
        ready = prepared is None or Path(prepared).exists()
        bn = config.get("bn_statistics")
        if bn and not Path(bn).exists():
            ready = False
        presets.append({
            "id": pid, "type": "distributed", "task": task, "label": label, "description": description,
            "config": config, "data_ready": ready,
            "data_hint": None if ready else
            f"数据未准备：先运行 python -m benchmark.prepare_distributed_data --out .codex/distributed-data-v1 --tasks {task}",
        })

    add("synthetic-smoke", "synthetic", "合成数据冒烟（CPU）", "固定合成数据的小 MLP，几秒完成，用于检查进程与通信。",
        {"device": "cpu", "optimizer": "mbgd", "learning_rate": 0.01, "global_batch": 32, "steps": 200, "epochs": 1,
         "evaluate": False, "final_test": False, "profile": False, "timeout": 60.0})
    add("mnist-quick", "mnist_mlp", "MNIST MLP 快速（2 epoch）", "与正式实验同配置，只训练 2 个 epoch。", {"epochs": 2})
    add("mnist-formal", "mnist_mlp", "MNIST MLP 正式配置", "第四周正式实验的冻结配置。")
    add("resnet18-quick", "donkey_resnet18", "ResNet18 道路快速（1 epoch × 20 step）",
        "冻结配置下只跑 1 个 epoch、每 epoch 20 个 batch，用于检查 GPU 与原生算子。",
        {"epochs": 1, "steps": 20, "final_test": False, "save_epoch_checkpoints": False})
    add("resnet18-formal", "donkey_resnet18", "ResNet18 道路正式配置", "第四周正式实验的冻结配置（5 epoch）。")
    return presets


def single_presets(repo_root: Path) -> list[dict]:
    data_ready = (Path(repo_root) / "mycar" / "data" / "images").exists()
    hint = None if data_ready else "未找到 mycar/data/images"
    base = {"lr": 0.001, "device": "auto", "dtype": "float32", "conv_backend": "auto", "distributed": "none"}

    def preset(pid, label, description, args):
        return {"id": pid, "type": "single", "task": "donkey_resnet18_single", "label": label,
                "description": description, "args": {**base, **args}, "data_ready": data_ready, "data_hint": hint}

    return [
        preset("single-resnet18-smoke", "ResNet18 小样本（200 张）", "单进程，200 个样本、1 个 epoch。",
               {"max_samples": 200, "epochs": 1, "batch": 2, "checkpoint_every": 0, "tb_log_interval": 5}),
        preset("single-resnet18-1k", "ResNet18（1000 张 × 2 epoch）", "单进程，带验证集的短训练。",
               {"max_samples": 1000, "epochs": 2, "batch": 4, "val_size": 100, "checkpoint_every": 0,
                "tb_log_interval": 10}),
        preset("train-resnet18-ring", "ResNet18 数据并行（Ring · 2 Worker）",
               "同一个训练入口拆成 2 个 Worker，梯度经 Ring AllReduce 平均；断点与 ONNX 和单进程格式相同。",
               {"max_samples": 1000, "epochs": 2, "batch": 8, "val_size": 100, "checkpoint_every": 0,
                "tb_log_interval": 10, "distributed": "ring", "workers": 2, "transport": "grpc_proto",
                "export_onnx": True}),
    ]


def validate_distributed(config: dict) -> dict:
    from benchmark.config_paths import resolve_config_paths
    from MyFlows.distributed.launcher import normalize_config

    if not isinstance(config, dict):
        raise ValidationError("分布式配置必须是 JSON 对象")
    unknown = set(config) - DISTRIBUTED_KEYS
    if unknown:
        raise ValidationError(f"不支持的配置项：{', '.join(sorted(unknown))}")
    for key in ("task", "mode", "transport", "device", "optimizer", "conv_backend"):
        if key in config and config[key] is not None and not isinstance(config[key], str):
            raise ValidationError(f"{key} 必须是字符串")
    # Data and BN paths may be relative to the repository or recorded by another checkout.
    config = resolve_config_paths(copy.deepcopy(config))
    task = config.get("task")
    if task not in KNOWN_TASKS:
        raise ValidationError(f"未知任务 {task}")
    mode, transport = config.get("mode"), config.get("transport")
    if (mode, transport) not in LEGAL_MODES:
        raise ValidationError(f"非法的模式/传输组合 {mode}/{transport}")
    try:
        workers = int(config.get("train_workers", 1))
    except (TypeError, ValueError, OverflowError):
        raise ValidationError("train_workers 必须是整数")
    if mode == "single" and workers != 1:
        raise ValidationError("单进程模式只能有 1 个 worker")
    if not 1 <= workers <= MAX_WORKERS:
        raise ValidationError(f"worker 数必须在 1 到 {MAX_WORKERS} 之间")
    config["train_workers"] = workers
    if config.get("device") not in ("cpu", "cuda"):
        raise ValidationError("device 只能是 cpu 或 cuda")
    if config.get("conv_backend") not in (None, ""):
        _check_conv_backend(config["conv_backend"], config["device"], None)
    if config.get("optimizer", "mbgd") not in ("mbgd", "adam"):
        raise ValidationError("optimizer 只能是 mbgd 或 adam")
    try:
        lr = float(config.get("learning_rate", 0.01))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError("learning_rate 必须为有限正数") from exc
    if not math.isfinite(lr) or lr <= 0:
        raise ValidationError("learning_rate 必须为有限正数")
    config["learning_rate"] = lr
    shards = config.get("shard_sizes")
    if shards is not None:
        if not isinstance(shards, list) or len(shards) != workers or any(type(s) is not int or s <= 0 for s in shards):
            raise ValidationError("shard_sizes 必须是长度等于 worker 数的正整数列表")
        if sum(shards) != config.get("global_batch", 32):
            raise ValidationError("shard_sizes 之和必须等于 global_batch")
    if task != "synthetic":
        prepared = config.get("prepared_dir")
        if not prepared or not Path(prepared).exists():
            raise ValidationError(f"预处理数据目录不存在：{prepared}")
    if config.get("bn_statistics") and not Path(config["bn_statistics"]).exists():
        raise ValidationError(f"BN 统计量文件不存在：{config['bn_statistics']}")
    try:
        normalize_config(**config)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValidationError(str(exc)) from exc
    return config


def validate_single(args: dict, repo_root: Path) -> dict:
    if not isinstance(args, dict):
        raise ValidationError("训练参数必须是 JSON 对象")
    out = {}
    for key, value in (args or {}).items():
        caster = SINGLE_ARGS.get(key)
        if caster is None:
            raise ValidationError(f"不支持的训练参数：{key}")
        if value is None:
            continue
        if caster is bool and type(value) is not bool:
            raise ValidationError(f"参数 {key} 必须是布尔值")
        try:
            out[key] = bool(value) if caster is bool else caster(value)
        except (TypeError, ValueError, OverflowError):
            raise ValidationError(f"参数 {key} 的值无效：{value}")
        if caster is int and (isinstance(value, bool) or isinstance(value, float) and value != out[key]):
            raise ValidationError(f"参数 {key} 必须是整数")
        if caster is float and not math.isfinite(out[key]):
            raise ValidationError(f"参数 {key} 必须是有限数值：{value}")
    if out.get("device", "auto") not in ("auto", "cpu", "cuda"):
        raise ValidationError("device 只能是 auto、cpu 或 cuda")
    if out.get("dtype", "float32") not in ("float32", "float64"):
        raise ValidationError("dtype 只能是 float32 或 float64")
    if out.get("conv_backend", "auto") != "auto":
        _check_conv_backend(out["conv_backend"], out.get("device"), out.get("dtype"))
    if out.get("epochs", 1) < 1 or out.get("batch", 1) < 1:
        raise ValidationError("epochs 与 batch 必须为正整数")
    if out.get("compat", "myflows") not in ("myflows", "torchvision"):
        raise ValidationError("compat 只能是 myflows 或 torchvision")
    if out.get("learn_speed") and (out.get("arch", "resnet18") not in BASIC_RESNETS
                                   or out.get("compat", "myflows") != "myflows" or out.get("pretrained")):
        raise ValidationError("变速模型使用带实测车速输入通道的 MyFlows ResNet18/34")
    if out.get("regression_head", "global") not in ("global", "spatial"):
        raise ValidationError("regression_head 必须为 global 或 spatial")
    if out.get("regression_head") == "spatial" and (out.get("arch", "resnet18") not in BASIC_RESNETS
                                                   or out.get("compat", "myflows") != "myflows" or out.get("pretrained")):
        raise ValidationError("spatial 回归头需要 MyFlows 结构的 ResNet")
    if out.get("regression_head") == "global":
        out.pop("regression_head")
    if "roi_crop" in out:
        try:
            parsed_crop = parse_roi_crop(out["roi_crop"])
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        formatted_crop = format_roi_crop(parsed_crop)
        if formatted_crop is None:
            out.pop("roi_crop", None)
        else:
            out["roi_crop"] = formatted_crop
    if out.get("lr_schedule", "constant") not in ("constant", "cosine"):
        raise ValidationError("lr_schedule 只能是 constant 或 cosine")
    if out.get("lr_schedule") == "constant":
        out.pop("lr_schedule", None)
    if out.get("warmup_epochs", 0.0) < 0:
        raise ValidationError("warmup_epochs 不能为负数")
    if out.get("warmup_epochs") == 0.0:
        out.pop("warmup_epochs", None)
    if out.get("min_lr", 0.0) < 0:
        raise ValidationError("min_lr 不能为负数")
    if out.get("lr_schedule") == "cosine" and out.get("min_lr", 0.0) > out.get("lr", 1e-3):
        raise ValidationError("min_lr 不能大于 lr")
    if out.get("min_lr") == 0.0:
        out.pop("min_lr", None)
    if out.get("loss", "mse") not in ("mse", "huber"):
        raise ValidationError("loss 只能是 mse 或 huber")
    if out.get("loss") == "mse":
        out.pop("loss", None)
    if out.get("huber_delta", 0.2) <= 0:
        raise ValidationError("huber_delta 必须大于 0")
    if out.get("huber_delta") == 0.2:
        out.pop("huber_delta", None)
    for w_key in ("angle_weight", "throttle_weight", "turn_weight"):
        if out.get(w_key, 0.0) < 0:
            raise ValidationError(f"{w_key} 不能为负数")
    if out.get("angle_weight", 1.0) + out.get("throttle_weight", 1.0) <= 0:
        raise ValidationError("angle_weight 与 throttle_weight 不能同时为 0")
    for w_key, w_def in (("angle_weight", 1.0), ("throttle_weight", 1.0), ("turn_weight", 0.0)):
        if out.get(w_key) == w_def:
            out.pop(w_key, None)
    if out.get("best_metric", "val_loss") not in ("val_loss", "val_angle_mae", "val_target_speed_mae_mph"):
        raise ValidationError("best_metric 只能是 val_loss、val_angle_mae 或 val_target_speed_mae_mph")
    if out.get("speed_jitter_mph", 0.) < 0:
        raise ValidationError("speed_jitter_mph 必须非负")
    if (out.get("speed_jitter_mph") or out.get("best_metric") == "val_target_speed_mae_mph") and not out.get("learn_speed"):
        raise ValidationError("速度输入增强和目标速度选模需要 learn_speed")
    if out.get("best_metric") == "val_loss":
        out.pop("best_metric", None)
    if out.get("augment_preset", "default") not in ("default", "driving"):
        raise ValidationError("augment_preset 只能是 default 或 driving")
    if out.get("augment_preset") == "default":
        out.pop("augment_preset", None)
    if out.get("backbone_lr_mult", 1.) < 0:
        raise ValidationError("backbone_lr_mult 必须非负")
    if out.get("freeze_mode", "both") not in ("both", "params", "bn") or out.get("bn_unfreeze", "follow") not in ("follow", "keep-frozen"):
        raise ValidationError("invalid freeze mode or BN unfreeze policy")
    if out.get("unfreeze_schedule"):
        from MyFlows.transfer.freeze import parse_schedule

        try:
            schedule = parse_schedule(out["unfreeze_schedule"])
            if any(v > MAX_FREEZE_STAGES for v in schedule.values()):
                raise ValueError("freeze stage count exceeds the backbone")
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        if out.get("distributed", "none") != "none":
            raise ValidationError("progressive unfreezing requires single-process training")
    if out.get("stage_lr_mults"):
        from MyFlows.transfer.manager import parse_lr_multipliers
        from MyFlows.transfer.registry import PretrainedModelRegistry

        try:
            multipliers = parse_lr_multipliers(out["stage_lr_mults"])
            if multipliers.keys() - set(PretrainedModelRegistry.STAGES[out.get("arch", "resnet18")]):
                raise ValueError("unknown stage")
            if any(not math.isfinite(v) or v < 0 for v in multipliers.values()):
                raise ValueError("invalid multiplier")
        except (KeyError, ValueError) as exc:
            raise ValidationError(f"stage_lr_mults 无效：{exc}") from exc
    distributed = out.setdefault("distributed", "none")
    if distributed not in TRAINING_PARALLEL:
        raise ValidationError("distributed 只能是 none、ps 或 ring")
    if distributed == "none":
        for key in ("workers", "transport", "sync_timeout"):
            out.pop(key, None)
    else:
        if out.get("transport") in (None, "none"):
            out["transport"] = "grpc_proto"
        if out["transport"] not in TRAINING_PARALLEL[distributed]:
            raise ValidationError(f"{distributed} 只支持 {'、'.join(TRAINING_PARALLEL[distributed])} 通信")
        workers = out.setdefault("workers", 2)
        if not 1 <= workers <= MAX_WORKERS:
            raise ValidationError(f"Worker 数必须在 1 到 {MAX_WORKERS} 之间")
        if out.get("batch", 1) < workers:
            raise ValidationError(f"全局 batch（{out.get('batch', 1)}）必须不小于 Worker 数（{workers}）")
        if out.get("dtype", "float32") != "float32":
            raise ValidationError("分布式训练按 FP32 交换梯度，只支持 float32")
    if out.get("base_width", 64) < 1:
        raise ValidationError("base_width 必须为正整数")
    _check_transfer(out, Path(repo_root))
    if out.get("transport") == "socket_json":
        arch = out.get("arch", "resnet18")
        stem = out.get("stem", "cifar")
        cells = 1
        if out.get("regression_head") == "spatial" and out.get("image_size"):
            h, w = map(int, out["image_size"].lower().split("x"))
            _, grid = spatial_head_layout(stem, h, w)
            cells = math.prod(grid)
        limit = max_socket_resnet_width(arch, stem=stem, head_cells=cells)
        if out.get("base_width", 64) > limit:
            raise ValidationError(f"Socket JSON 单条消息有 64 MB 上限，{arch} 宽度不超过 {limit}；请改用 gRPC")
    if out.get("num_workers", 0) < 0:
        raise ValidationError("num_workers 不能为负数")
    if out.get("lr", 1e-3) <= 0:
        raise ValidationError("lr 必须为正数")
    if out.get("seed") is not None and out["seed"] < 0:
        raise ValidationError("seed 不能为负数")
    if out.get("state_every", 0) < 0 or out.get("keep_states", 1) < 1:
        raise ValidationError("state_every 不能为负数，keep_states 至少为 1")
    if (out.get("state_every") or out.get("resume_state")) and out.get("distributed", "none") != "none":
        raise ValidationError("TrainingState（state_every / resume_state）只用于单进程训练")
    if out.get("resume_state"):
        state = Path(out["resume_state"])
        state = state if state.is_absolute() else Path(repo_root) / state
        if not (state / "manifest.json").is_file():
            raise ValidationError(f"TrainingState 不存在或不完整：{out['resume_state']}")
    if "split_file" in out:
        split = Path(out["split_file"])
        split = split if split.is_absolute() else Path(repo_root) / split
        if not split.is_file():
            raise ValidationError(f"划分文件不存在：{out['split_file']}")
    try:
        data = normalize_dataset(out.get("data"))
        dataset_dir(repo_root, data)
    except DatasetError as exc:
        raise ValidationError(str(exc)) from exc
    # The default set stays implicit, so earlier configurations keep their fingerprints.
    out.pop("data", None)
    if data != DEFAULT_DATA:
        out["data"] = data
    return out


def pretrained_path(arch: str, pretrained: str, repo_root: Path) -> Path:
    """--pretrained 的文件：imagenet = runs/pretrained/converted/<arch>.npz，否则是（相对仓库根的）路径。"""
    if pretrained == "imagenet":
        return Path(repo_root) / "runs" / "pretrained" / "converted" / f"{arch}.npz"
    path = Path(pretrained)
    return path if path.is_absolute() else Path(repo_root) / path


def _check_transfer(out: dict, repo_root: Path) -> None:
    """迁移训练参数（E2）：结构、预训练权重是否已转换、冻结阶段数与输入尺寸。"""
    arch = out.get("arch", "resnet18")
    if arch not in TRANSFER_ARCHS:
        raise ValidationError(f"arch 只能是 {'、'.join(TRANSFER_ARCHS)}")
    pretrained = out.get("pretrained")
    rank = out.get("lora_rank", 0)
    if rank < 0 or rank and (not pretrained or arch != "resnet18"):
        raise ValidationError("LoRA 需要预训练 ResNet18 和正整数秩")
    if "lora_alpha" in out and not rank:
        raise ValidationError("lora_alpha 需要 lora_rank")
    if out.get("transfer_probe") and not pretrained:
        raise ValidationError("transfer_probe 需要预训练骨干")
    if pretrained:
        path = pretrained_path(arch, pretrained, repo_root)
        if not path.is_file():
            raise ValidationError(f"预训练权重不存在：{path}（先运行 tools/convert_torchvision_weights.py）")
    freeze = out.get("freeze_stages", 0)
    if not 0 <= freeze <= MAX_FREEZE_STAGES:
        raise ValidationError(f"freeze_stages 必须在 0 到 {MAX_FREEZE_STAGES} 之间")
    if freeze and not pretrained:
        raise ValidationError("freeze_stages 需要 pretrained")
    if out.get("input_norm", "auto") not in ("auto", "none", "imagenet"):
        raise ValidationError("input_norm 只能是 auto、none 或 imagenet")
    if (arch not in BASIC_RESNETS or pretrained or out.get("compat") == "torchvision") and out.get("distributed", "none") != "none":
        raise ValidationError("迁移训练（arch / pretrained）目前只支持单进程")
    size = out.get("image_size")
    if size:
        try:
            h, w = (int(v) for v in str(size).lower().split("x"))
        except ValueError:
            raise ValidationError(f"image_size 应为 HxW，例如 224x224：{size}") from None
        if h < 32 or w < 32:
            raise ValidationError("image_size 的高和宽至少为 32")


def single_cli_args(args: dict) -> list[str]:
    cli = []
    for key, value in args.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                cli.append(flag)
        else:
            cli += [flag, str(value)]
    return cli


def single_label(args: dict) -> str:
    parallel = ("单进程" if args.get("distributed", "none") == "none" else
                f"{MODE_LABELS.get((args['distributed'], args['transport']), args['distributed'])}"
                f" · {args['workers']}w")
    data = f" · {dataset_key(args['data'])}" if args.get("data") else ""
    arch = args.get("arch", "resnet18")
    label = BASIC_RESNETS[arch].__name__ if arch in BASIC_RESNETS else arch
    return f"{label} · {parallel} · {args.get('max_samples') or '全部'} 样本{data}"


TRAIN_MODULE = "apps.train.train_myflows_donkey"


def single_job(args: dict, python: str, *, label: str | None = None, extra: dict | None = None,
               module: str = TRAIN_MODULE) -> dict:
    """Keyword arguments of ``JobManager.submit`` for a validated apps.train job.

    The console's "正式训练" form and AutoPilot trials both go through here, so they share the argument
    whitelist (``validate_single``), the output layout inside the run directory (log, TensorBoard, checkpoints,
    stop file, config.json / metrics.jsonl / result.json) and per-job resource sampling. ``module`` is replaced
    only by tests (a fake training entry with the same command line).
    """
    command = [python, "-m", module, *single_cli_args(args),
               "--run-dir", "{run_dir}", "--log-dir", "{run_dir}", "--log-file", "{run_dir}/train.log",
               "--logdir", "{run_dir}/tensorboard", "--out", "{run_dir}/checkpoints/checkpoint",
               "--best-out", "{run_dir}/checkpoints/best", "--stop-file", "{run_dir}/STOP_TRAINING"]
    return {"job_type": "single", "label": label or single_label(args), "task": "donkey_resnet18_single",
            "command": command, "config": {"kind": "single", "task": "donkey_resnet18_single", "args": args},
            "extra": {"record_resources": True, "stop_file": "{run_dir}/STOP_TRAINING", **(extra or {})}}
