#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于 ONNX Runtime 的离线评估（快速版）：
- angle/throttle MSE
- angle 符号正确率（判断“方向反了”）
- mean_abs_angle(pred/true)（判断“拐弯幅度太小”）

示例（项目根目录）:
  # 快速抽查（推荐）；GPU 需 pip install onnxruntime-gpu
  python -m apps.eval.eval_myflows_donkey_onnx --checkpoint mycar/models/myflow_resnet18_best.onnx \\
      --max-samples 2000 --device auto

  # 全量评估（10177 条 catalog，较慢）
  python -m apps.eval.eval_myflows_donkey_onnx --checkpoint mycar/models/myflow_resnet18_best.onnx \\
      --max-samples 0 --device auto

  注: 导出的 ONNX 输入 batch 常为 1，--batch 8 可能被忽略；--max-samples 0 表示评全部样本。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from apps.common.donkey_data import load_donkey_index, load_speed_index
from apps.common.image_preprocess import (SPEED_SCALE_KEY, SPEED_SCALE_MPH, crop_rgb, format_roi_crop,
                                          imread_nchw, parse_roi_crop, read_rgb, with_speed_channel)
from apps.common.splits import select_saved_split
from tools.device_runtime import create_ort_inference_session, print_ort_device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="mycar/data")
    ap.add_argument(
        "--catalog",
        type=str,
        default="catalog_generated.catalog",
        help="评估用的 catalog 文件名（默认仅生成路网 catalog_generated.catalog）",
    )
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--report-json", type=Path, help="保存指标与模型、划分文件的 SHA-256")
    ap.add_argument("--fixed-throttle", type=float, default=0.5)
    ap.add_argument("--force-fixed-throttle", action="store_true", help="忽略 catalog 中的 user/throttle，强制使用 --fixed-throttle")
    ap.add_argument("--max-samples", type=int, default=1000, help="评估条数上限(0=catalog 全部)")
    ap.add_argument("--split-file", type=str, default=None)
    ap.add_argument("--sample-seed", type=int, help="恢复旧版随机子集划分时使用的训练抽样种子")
    ap.add_argument("--split", type=str, default="all", choices=("train", "val", "test", "all"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="ONNX Runtime 设备：auto/cuda 优先 GPU（CUDA 或 DirectML）",
    )
    ap.add_argument("--angle-sign-eps", type=float, default=1e-3)
    ap.add_argument("--zero-pred-eps", type=float, default=0.05)
    ap.add_argument(
        "--int8-model",
        type=str,
        default=None,
        help="可选 INT8 ONNX；与 FP32 对比 MSE 与推理耗时",
    )
    ap.add_argument("--roi-crop", type=str, default=None, help="ROI 裁剪 TOP,BOTTOM[,LEFT,RIGHT]（默认自动读取 ONNX 元数据）")
    args = ap.parse_args()
    if args.batch < 1:
        ap.error("--batch must be positive")
    has_cli_roi_crop = args.roi_crop is not None
    try:
        cli_roi_crop = parse_roi_crop(args.roi_crop) if has_cli_roi_crop else None
    except ValueError as exc:
        ap.error(str(exc))

    data_dir = (ROOT / args.data).resolve()
    checkpoint_path = (ROOT / args.checkpoint).resolve()
    int8_path = (ROOT / args.int8_model).resolve() if args.int8_model else None

    if not data_dir.is_dir():
        raise SystemExit(f"数据目录不存在: {data_dir}")
    if not checkpoint_path.is_file():
        raise SystemExit(f"ONNX 不存在: {checkpoint_path}")

    def evaluation_rows(learn_speed):
        if learn_speed:
            rows = load_speed_index(data_dir, args.catalog)
        else:
            rows = load_donkey_index(data_dir, args.fixed_throttle, 1., args.catalog,
                                     force_fixed_throttle=bool(args.force_fixed_throttle))
        if args.split_file:
            rows = select_saved_split(rows, (ROOT / args.split_file).resolve(), args.split, sample_seed=args.sample_seed)
            print(f"[split] file={(ROOT / args.split_file).resolve()} split={args.split} samples={len(rows)}")
        if not rows:
            raise SystemExit(f"没有可评估的样本：{args.split}")
        return rows[:args.max_samples] if args.max_samples > 0 else rows

    def _run_eval(model_path: Path, label: str) -> dict:
        sess, providers = create_ort_inference_session(model_path, args.device)
        if label == "FP32":
            print_ort_device(providers, args.device)
        meta = sess.get_modelmeta().custom_metadata_map or {}
        speed_scale = float(meta[SPEED_SCALE_KEY]) if SPEED_SCALE_KEY in meta else None
        index = evaluation_rows(speed_scale is not None)
        first_rgb = read_rgb(data_dir / index[0][0])
        h, w = first_rgb.shape[:2]
        roi_crop = cli_roi_crop if has_cli_roi_crop else parse_roi_crop(meta.get("myflows.roi_crop"))
        input_name = sess.get_inputs()[0].name
        input_type = sess.get_inputs()[0].type
        input_shape = sess.get_inputs()[0].shape
        dtype = np.float32 if "float" in input_type and "double" not in input_type else np.float64

        B = int(args.batch)
        image_w, image_h = w, h
        if roi_crop is not None:
            image_h, image_w = crop_rgb(first_rgb, roi_crop).shape[:2]
        if isinstance(input_shape, (list, tuple)) and len(input_shape) == 4:
            b0 = input_shape[0]
            if isinstance(b0, int) and b0 > 0:
                B = b0
            # Collected cameras may be larger than the input used for training (Udacity: 160x320 -> 80x160).
            # Each model, including an INT8 comparison, declares its own fixed dimensions.
            if isinstance(input_shape[2], int) and input_shape[2] > 0:
                image_h = input_shape[2]
            if isinstance(input_shape[3], int) and input_shape[3] > 0:
                image_w = input_shape[3]
        n = len(index)
        steps = (n + B - 1) // B

        angle_se = 0.0
        angle_ae = 0.0
        throttle_se = 0.0
        speed_ae = hold_current_ae = 0.0
        sign_correct = 0
        sign_total = 0
        near_zero_true_total = 0
        near_zero_true_correct = 0
        pred_abs_sum = 0.0
        true_abs_sum = 0.0

        t0 = time.time()
        for s in range(steps):
            sl = s * B
            bi = index[sl : sl + B]
            if not bi:
                break
            real_count = len(bi)
            if len(bi) < B:
                bi = bi + [bi[-1]] * (B - len(bi))

            x_batch = np.zeros((B, 4 if speed_scale is not None else 3, image_h, image_w), dtype=dtype)
            y = np.zeros((B, 2), dtype=np.float64)

            for r, (rel, a_true, t_true, *measured) in enumerate(bi):
                p = data_dir / rel
                x = imread_nchw(p, (image_w, image_h), dtype=dtype, roi_crop=roi_crop)[0]
                if speed_scale is not None:
                    x = with_speed_channel(x, measured[0], speed_scale)
                    t_true *= SPEED_SCALE_MPH
                    if r < real_count:
                        hold_current_ae += abs(measured[0] - t_true)
                x_batch[r] = x
                y[r, 0] = a_true
                y[r, 1] = t_true

            out = sess.run(None, {input_name: x_batch})[0]
            out = np.asarray(out).reshape(-1, 2)[:real_count]
            a_pred = out[:, 0]
            t_pred = out[:, 1]
            a_true = y[:real_count, 0]
            t_true = y[:real_count, 1]
            if speed_scale is not None:
                t_pred = t_pred.astype(np.float64) * speed_scale
                speed_ae += float(np.sum(np.abs(t_pred - t_true)))

            angle_se += float(np.sum((a_pred - a_true) ** 2))
            angle_ae += float(np.sum(np.abs(a_pred - a_true), dtype=np.float64))
            throttle_se += float(np.sum((t_pred - t_true) ** 2))

            for ai_pred, ai_true in zip(a_pred, a_true):
                sign_total += 1
                if abs(float(ai_true)) < float(args.angle_sign_eps):
                    near_zero_true_total += 1
                    if abs(float(ai_pred)) < float(args.zero_pred_eps):
                        near_zero_true_correct += 1
                        sign_correct += 1
                    continue
                sign_true = 1.0 if ai_true > 0 else -1.0
                sign_pred = 1.0 if ai_pred > 0 else -1.0
                if sign_true == sign_pred:
                    sign_correct += 1

            pred_abs_sum += float(np.sum(np.abs(a_pred)))
            true_abs_sum += float(np.sum(np.abs(a_true)))

        runtime = time.time() - t0
        n_eval = max(1, n)
        return {
            "label": label,
            "path": str(model_path),
            "angle_mse": angle_se / n_eval,
            "angle_mae": angle_ae / n_eval,
            **({"target_speed_mae_mph": speed_ae / n_eval, "target_speed_mse_mph2": throttle_se / n_eval,
                "keep_current_speed_mae_mph": hold_current_ae / n_eval}
               if speed_scale is not None else {"throttle_mse": throttle_se / n_eval}),
            "angle_sign_accuracy": sign_correct / max(1, sign_total),
            "near_zero_accuracy": near_zero_true_correct / max(1, near_zero_true_total),
            "mean_abs_angle_pred": pred_abs_sum / n_eval,
            "mean_abs_angle_true": true_abs_sum / n_eval,
            "runtime_s": runtime,
            "samples": n,
            "batch": B,
            "input_w": image_w,
            "input_h": image_h,
            "roi_crop": format_roi_crop(roi_crop),
        }

    results = [_run_eval(checkpoint_path, "FP32")]
    if int8_path and int8_path.is_file():
        results.append(_run_eval(int8_path, "INT8"))
    elif int8_path:
        print(f"警告: INT8 模型不存在，跳过: {int8_path}")

    if args.report_json:
        def digest(path):
            with Path(path).open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest()

        for row in results:
            row["sha256"] = digest(row["path"])
        destination = ROOT / args.report_json
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps({"schema_version": 1, "split": args.split, "results": results,
                                           "split_sha256": digest(ROOT/args.split_file) if args.split_file else None},
                                          ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("\n=== ONNX Eval Summary ===")
    for r in results:
        print(f"\n--- {r['label']} ({r['path']}) ---")
        crop_note = f" roi_crop={r['roi_crop']}" if r.get("roi_crop") else ""
        print(f"input={r['input_w']}x{r['input_h']}{crop_note}")
        longitudinal = (f"target_speed_mae_mph={r['target_speed_mae_mph']:.4f}" if "target_speed_mae_mph" in r
                        else f"throttle_mse={r['throttle_mse']:.6f}")
        print(f"angle_mae={r['angle_mae']:.6f} angle_mse={r['angle_mse']:.6f} {longitudinal}")
        print(
            f"angle_sign_accuracy={r['angle_sign_accuracy']:.4f} "
            f"(near-zero={r['near_zero_accuracy']:.4f})"
        )
        print(
            f"mean_abs_angle: true={r['mean_abs_angle_true']:.4f} "
            f"pred={r['mean_abs_angle_pred']:.4f}"
        )
        print(f"runtime={r['runtime_s']:.2f}s samples={r['samples']} batch={r['batch']}")


if __name__ == "__main__":
    main()

