#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FastAPI HTTP 推理服务（PPT 要求的 flask/FastAPI 部署，与 gRPC 并存）。

启动（默认只监听本机 127.0.0.1）:
  python -m apps.serve.serve_fastapi --model mycar/models/myflow_resnet18_best.onnx --port 8000 --device auto

服务没有鉴权；需要让其他机器访问时显式指定监听地址:
  python -m apps.serve.serve_fastapi --host 0.0.0.0 --port 8000 \\
      --model mycar/models/myflow_resnet18_best.onnx
"""
from __future__ import annotations

import argparse
import base64
import io
import math
import sys
import time
import uuid
import warnings
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from apps.serve.config import (
    DEFAULT_BIND_HOST,
    DEFAULT_DEVICE,
    DEFAULT_FASTAPI_LOG_FILE,
    DEFAULT_FASTAPI_PORT,
    DEFAULT_IMAGE_H,
    DEFAULT_IMAGE_W,
    DEFAULT_MAX_UPLOAD_MB,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MODEL_TYPE,
    exposure_warning,
    resolve_repo_path,
)
from apps.serve.logger import JsonlLogger
from apps.serve.metrics import ServeMetrics
from apps.serve.onnx_predictor import OnnxPredictor

class PredictJsonBody(BaseModel):
  image_b64: str = Field(..., description="JPEG/PNG 的 base64")
  speed_mph: float | None = None
  width: int | None = None
  height: int | None = None


class _RequestBodyLimit:
  """Bound requests before JSON parsing or multipart spooling, including chunked bodies."""

  def __init__(self, app, limits):
    self.app, self.limits = app, limits

  async def __call__(self, scope, receive, send):
    limit = self.limits.get(scope.get("path")) if scope["type"] == "http" else None
    if limit is None:
      return await self.app(scope, receive, send)
    headers = dict(scope.get("headers", ()))
    try:
      length = int(headers.get(b"content-length", b"0"))
      if length < 0:
        raise ValueError
    except ValueError:
      return await JSONResponse({"detail": "Content-Length 非法"}, status_code=400)(scope, receive, send)
    if length > limit:
      return await JSONResponse({"detail": "请求体超过大小限制"}, status_code=413)(scope, receive, send)
    received = 0

    async def limited_receive():
      nonlocal received
      message = await receive()
      if message["type"] == "http.request":
        received += len(message.get("body", b""))
        if received > limit:
          raise HTTPException(413, "请求体超过大小限制")
      return message

    await self.app(scope, limited_receive, send)


def create_app(
    model_path: Path,
    image_w: int = DEFAULT_IMAGE_W,
    image_h: int = DEFAULT_IMAGE_H,
    device: str = DEFAULT_DEVICE,
    model_type: str = DEFAULT_MODEL_TYPE,
    log_file: Path | None = None,
    max_upload_mb: float = DEFAULT_MAX_UPLOAD_MB,
):
  if not math.isfinite(max_upload_mb) or max_upload_mb <= 0:
    raise ValueError("max_upload_mb must be finite and positive")
  max_upload_bytes = int(max_upload_mb * 1024 * 1024)
  if max_upload_bytes < 1:
    raise ValueError("max_upload_mb must allow at least one byte")
  predictor = OnnxPredictor(model_path, image_w, image_h, device=device, model_type=model_type)
  metrics = ServeMetrics()

  app = FastAPI(title="MyFlows ONNX Inference", version="1.0")
  app.add_middleware(_RequestBodyLimit, limits={
      "/predict": max_upload_bytes + 64 * 1024,
      "/predict_json": 4 * ((max_upload_bytes + 2) // 3) + 64 * 1024,
  })
  logger = JsonlLogger(log_file or resolve_repo_path(DEFAULT_FASTAPI_LOG_FILE))

  @app.middleware("http")
  async def request_logger(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    start = time.perf_counter()
    status_code = 500
    error = None
    try:
      response = await call_next(request)
      status_code = int(response.status_code)
      response.headers["X-Request-ID"] = request_id
      return response
    except Exception as exc:
      error = f"{type(exc).__name__}: {exc}"
      raise
    finally:
      latency_ms = (time.perf_counter() - start) * 1000.0
      metrics.record(latency_ms, status_code=status_code)
      logger.write({
          "request_id": request_id,
          "method": request.method,
          "path": request.url.path,
          "client": request.client.host if request.client else None,
          "status_code": status_code,
          "latency_ms": round(latency_ms, 3),
          "error": error,
      })

  @app.get("/healthz")
  def healthz():
    return {"status": "ok"}

  @app.get("/model_info")
  def model_info():
    return predictor.info()

  @app.get("/metrics")
  def metrics_info():
    return metrics.snapshot(predictor.info())

  def _decode_image(data: bytes) -> np.ndarray:
    if not data:
      raise HTTPException(400, "空图像")
    if len(data) > max_upload_bytes:
      raise HTTPException(413, f"图像过大，限制 {max_upload_mb} MB")
    # Read only the header before OpenCV can allocate the decoded bitmap.
    try:
      with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as image:
          if image.width * image.height > DEFAULT_MAX_PIXELS:
            raise HTTPException(413, "图像像素数超过限制")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
      raise HTTPException(413, "图像像素数超过限制") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
      raise HTTPException(400, "无法解码图像") from exc
    try:
      rgb = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
      raise HTTPException(400, "无法解码图像") from exc
    if rgb is None:
      raise HTTPException(400, "无法解码图像")
    if rgb.shape[0] * rgb.shape[1] > DEFAULT_MAX_PIXELS:
      raise HTTPException(413, "图像像素数超过限制")
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

  def _predict_rgb(rgb: np.ndarray, request_id: str | None = None, speed_mph: float | None = None) -> dict:
    t0 = time.perf_counter()
    if getattr(predictor, "model_type", model_type) == "steering_speed":
      if speed_mph is None or not np.isfinite(speed_mph):
        raise HTTPException(422, "变速模型需要图像对应的实测 speed_mph")
      out = predictor.predict(rgb, speed_mph)
    else:
      out = predictor.predict(rgb)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    result = predictor.format_prediction(out)
    result.update({
        "request_id": request_id,
        "status": "ok",
        "latency_ms": round(latency_ms, 3),
        "input_shape": list(rgb.shape),
        "device": predictor.device,
    })
    return result

  @app.post("/predict")
  def predict_file(request: Request, file: UploadFile = File(...), speed_mph: float | None = None):
    if file.content_type not in ("image/jpeg", "image/png", "application/octet-stream"):
      raise HTTPException(400, f"unsupported content_type: {file.content_type}")
    rgb = _decode_image(file.file.read(max_upload_bytes + 1))
    return _predict_rgb(rgb, request.state.request_id, speed_mph)

  @app.post("/predict_json")
  def predict_json(request: Request, body: PredictJsonBody):
    if not body.image_b64:
      raise HTTPException(400, "image_b64 为空")
    if (body.width is None) != (body.height is None):
      raise HTTPException(400, "width 与 height 需同时指定或同时省略")
    if body.width is not None and (body.width <= 0 or body.height <= 0 or body.width * body.height > DEFAULT_MAX_PIXELS):
      raise HTTPException(400, "width/height 非法")
    if len(body.image_b64) > 4 * ((max_upload_bytes + 2) // 3):
      raise HTTPException(413, f"图像过大，限制 {max_upload_mb} MB")
    try:
      raw = base64.b64decode(body.image_b64, validate=True)
    except Exception as exc:
      raise HTTPException(400, f"base64 解码失败: {exc}") from exc
    rgb = _decode_image(raw)
    if body.width is not None and (rgb.shape[0] != body.height or rgb.shape[1] != body.width):
      rgb = cv2.resize(rgb, (body.width, body.height))
    return _predict_rgb(rgb, request.state.request_id, body.speed_mph)

  return app


# 默认 app：需通过环境变量或 uvicorn 工厂模式；CLI 启动时设置
app = None


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", type=str, required=True)
  ap.add_argument("--image-w", type=int, default=DEFAULT_IMAGE_W, help="ONNX 输入宽度为动态尺寸时使用")
  ap.add_argument("--image-h", type=int, default=DEFAULT_IMAGE_H, help="ONNX 输入高度为动态尺寸时使用")
  ap.add_argument("--port", type=int, default=DEFAULT_FASTAPI_PORT)
  ap.add_argument("--host", type=str, default=DEFAULT_BIND_HOST)
  ap.add_argument("--device", type=str, default=DEFAULT_DEVICE, choices=("auto", "cpu", "cuda"))
  ap.add_argument("--model-type", type=str, default=DEFAULT_MODEL_TYPE)
  ap.add_argument("--log-file", type=str, default=DEFAULT_FASTAPI_LOG_FILE)
  ap.add_argument("--max-upload-mb", type=float, default=DEFAULT_MAX_UPLOAD_MB)
  args = ap.parse_args()

  model_path = resolve_repo_path(args.model)
  global app
  app = create_app(
      model_path,
      image_w=args.image_w,
      image_h=args.image_h,
      device=args.device,
      model_type=args.model_type,
      log_file=resolve_repo_path(args.log_file),
      max_upload_mb=args.max_upload_mb,
  )

  import uvicorn

  warning = exposure_warning(args.host)
  if warning:
    print(warning, file=sys.stderr)
  uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
  main()
