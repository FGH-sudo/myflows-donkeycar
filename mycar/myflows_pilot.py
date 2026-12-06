# -*- coding: utf-8 -*-
"""Fixed-speed MyFlows ResNet-18 pilot for DonkeyCar."""

from pathlib import Path
import os
import sys
import time

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import MyFlows as ms  # noqa: E402
from MyFlows.core.device import asnumpy
from apps.common.image_preprocess import SPEED_SCALE_MPH, crop_rgb, parse_roi_crop, with_speed_channel
from tools.device_runtime import resolve_myflows_device


class MyFlowsResNet18Pilot:
    def __init__(
        self,
        checkpoint_path,
        image_w=160,
        image_h=120,
        fixed_throttle=0.5,
        max_throttle=0.5,
        steering_scale=1.0,
        debug=False,
        device="auto",
        training_config=None,
        prefer_onnx=True,
        roi_crop=None,
    ):
        checkpoint = Path(checkpoint_path).resolve()
        self.device = str(device)
        self.checkpoint_path = str(checkpoint)
        self.ckpt_stem = checkpoint.with_suffix("") if checkpoint.suffix in (".onnx", ".json", ".npz") else checkpoint
        self.image_w = int(image_w)
        self.image_h = int(image_h)
        self.max_throttle = abs(float(max_throttle))
        self.fixed_throttle = float(np.clip(float(fixed_throttle), 0.0, self.max_throttle))
        self.steering_scale = float(steering_scale)
        self.debug = bool(debug)
        self._last_print = 0.0
        self.session = None
        self._onnx_predictor = None
        self.input_name = None
        self.input_dtype = np.float32
        self.speed_range_mph = None
        if training_config and training_config.get("args", {}).get("learn_speed"):
            lo, hi = training_config["speed_range_mph"]
            if not (np.isfinite(hi) and 0 < lo < hi):
                raise ValueError("invalid speed range in training config")
            self.speed_range_mph = (lo, hi)
        fallback_crop = training_config.get("args", {}).get("roi_crop") if isinstance(training_config, dict) else None
        self.roi_crop = parse_roi_crop(roi_crop if roi_crop is not None else fallback_crop)

        onnx_path = checkpoint if checkpoint.suffix == ".onnx" else checkpoint.with_suffix(".onnx")
        if prefer_onnx and onnx_path.exists():
            try:
                import onnxruntime as ort

                from apps.serve.onnx_predictor import OnnxPredictor

                sess_options = ort.SessionOptions()
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess_options.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 1)
                sess_options.inter_op_num_threads = 1
                predictor = OnnxPredictor(
                    onnx_path, self.image_w, self.image_h, device=self.device,
                    sess_options=sess_options, roi_crop=roi_crop,
                )
                self._onnx_predictor = predictor
                self.speed_range_mph = getattr(predictor, "speed_range_mph", None)
                self.session = predictor.session
                self.input_name = predictor.input_name
                self.input_dtype = predictor.input_dtype
                self.image_w, self.image_h = predictor.image_w, predictor.image_h
                self.roi_crop = predictor.roi_crop
                print(f"[MyFlowsPilot] loaded ONNX {onnx_path}")
                return
            except Exception as exc:
                print(f"[MyFlowsPilot] ONNX load failed, fallback to MyFlows: {exc}")

        actual_device = resolve_myflows_device(self.device)
        if training_config is None:
            self.x = ms.Variable(np.zeros((1, 3, self.image_h, self.image_w), dtype=np.float32), name="X",
                                 requires_grad=False)
            self.model = ms.ResNet18(in_channels=3, output_dim=2, stem="cifar", base_width=64,
                                     name="resnet18_donkey")
            self.out = self.model(self.x)
        else:
            from apps.train import train_myflows_donkey as train

            args = train.build_parser().parse_args([])
            saved = training_config["args"]
            for name in vars(args).keys() & saved.keys():
                setattr(args, name, saved[name])
            args.distributed = "none"
            self.input_dtype = np.dtype(args.dtype).type
            ms.set_default_dtype(self.input_dtype)
            requested = args.conv_backend
            if actual_device == "cpu" and requested != "winograd":
                requested = "numpy"
            elif actual_device == "cuda" and requested == "numpy":
                requested = "auto"
            backend = train._resolve_conv_backend(requested, actual_device, self.input_dtype)
            self.x, _, self.model, self.out, _, _ = train._build_model(
                args, 1, self.image_h, self.image_w, self.input_dtype, backend, load_pretrained=False)
        self.graph = ms.Graph(self.out)
        ms.load_checkpoint([self.model], None, str(self.ckpt_stem))
        if training_config is not None:
            for parameter in self.model.params:
                parameter.trainable = False
        self.model.eval()
        self.graph.forward()
        print(f"[MyFlowsPilot] loaded JSON+NPZ {self.ckpt_stem}")

    def _preprocess(self, img_arr):
        if img_arr is None:
            return None
        arr = np.asarray(img_arr)
        if arr.ndim != 3:
            return None
        if self.roi_crop is not None:
            arr = crop_rgb(arr, self.roi_crop)
        if arr.shape[0] != self.image_h or arr.shape[1] != self.image_w:
            arr = cv2.resize(arr, (self.image_w, self.image_h), interpolation=cv2.INTER_LINEAR)
        x = arr.astype(self.input_dtype) / 255.0
        return np.transpose(x, (2, 0, 1))[np.newaxis, ...]

    def predict(self, img_arr, speed_mph=None):
        if self._onnx_predictor is not None:
            if self.speed_range_mph:
                return self._onnx_predictor.predict(np.asarray(img_arr), speed_mph)
            return self._onnx_predictor.predict(np.asarray(img_arr))
        x = self._preprocess(img_arr)
        if self.speed_range_mph:
            x = with_speed_channel(x, speed_mph)
        self.x.value = x.astype(self.input_dtype, copy=False)
        self.model.eval()
        self.graph.forward()
        pred = asnumpy(self.out.value).reshape(-1)
        if self.speed_range_mph:
            pred = pred.copy()
            pred[1] *= SPEED_SCALE_MPH
        return pred

    def run(self, img_arr):
        start = time.time()
        if img_arr is None or np.ndim(img_arr) != 3:
            return 0.0, 0.0
        pred = self.predict(img_arr)
        elapsed = time.time() - start

        angle = float(np.clip(float(pred[0]) * self.steering_scale, -1.0, 1.0))
        throttle = self.fixed_throttle

        now = time.time()
        if self.debug and now - self._last_print > 1.0:
            print(
                f"[MyFlowsPilot] angle={angle: .3f} throttle={throttle: .3f} "
                f"infer={elapsed:.3f}s raw_angle={float(pred[0]): .3f} "
                f"steering_scale={self.steering_scale:.2f}"
            )
            self._last_print = now
        return angle, throttle
