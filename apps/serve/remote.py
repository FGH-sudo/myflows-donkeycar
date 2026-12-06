"""A deployed inference service as a steering function, with the call shape of a local predictor.

    predict = remote_predictor("http://127.0.0.1:8000")    # apps.serve.serve_fastapi
    predict = remote_predictor("grpc://127.0.0.1:50051")   # apps.serve.serve_grpc
    steering = predict(rgb_frame)

A closed-loop run through one of these drives the simulator with the model as it is deployed: the frame leaves
the driving process, the service resizes and normalises it, and the answer comes back over the network stack.
"""

from __future__ import annotations

from urllib.parse import urlsplit

import numpy as np


class RemoteSpeedPredictor:
    """Send measured mph even when the scenario controls the longitudinal command."""

    def __init__(self, request, *, require_target=True):
        self.request = request
        self.require_target = require_target
        self.speed_range_mph = None

    def predict(self, rgb, speed_mph):
        result = self.request(rgb, speed_mph=speed_mph)
        if not self.require_target:
            if result.angle is None:
                raise RuntimeError("the inference service returned no steering angle")
            return result.angle, None
        bounds = result.speed_range_mph
        if (result.model_type != "steering_speed" or result.angle is None or result.target_speed_mph is None
                or not bounds or len(bounds) != 2 or not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[1]):
            raise ValueError("service did not return steering, target speed and its trained range")
        self.speed_range_mph = tuple(bounds)
        return result.angle, result.target_speed_mph


def remote_predictor(endpoint: str, *, timeout: float = 5., model_speed: bool = False, send_speed: bool = False):
    parts = urlsplit(str(endpoint))
    if parts.scheme in ("http", "https") and parts.hostname:
        import cv2

        from .fastapi_client import FastApiInferenceClient

        client = FastApiInferenceClient(str(endpoint), timeout=timeout)

        def request(rgb, **telemetry):
            # PNG keeps the frame bit for bit; a second JPEG pass would hand the service a different picture.
            ok, encoded = cv2.imencode(".png", cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR))
            if not ok:
                raise RuntimeError("PNG encoding failed")
            return client.predict_bytes(encoded.tobytes(), filename="frame.png", content_type="image/png", **telemetry)
    elif parts.scheme == "grpc" and parts.hostname and parts.port:
        from .grpc_client import GrpcInferenceClient

        client = GrpcInferenceClient(parts.hostname, parts.port, timeout=timeout)

        def request(rgb, **telemetry):
            return client.predict_array(np.ascontiguousarray(rgb), **telemetry)
    else:
        raise ValueError(f"推理服务地址应为 http://host:port 或 grpc://host:port：{endpoint}")

    if model_speed or send_speed:
        return RemoteSpeedPredictor(request, require_target=model_speed)

    def predict(rgb) -> float:
        result = request(rgb)
        if result.angle is None:
            raise RuntimeError("the inference service returned no steering angle")
        return float(result.angle)

    return predict
