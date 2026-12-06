"""Export the steering of an RGB pilot and the target speed of a speed-conditioned pilot in one ONNX."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import compose, helper, numpy_helper

from apps.common.image_preprocess import SPEED_SCALE_KEY, parse_roi_crop


def _read_branch(path: Path, prefix: str):
    # Hash the bytes used for the graph even if another export replaces the source path.
    payload = path.read_bytes()
    model = onnx.load_model_from_string(payload)
    onnx.external_data_helper.load_external_data_for_model(model, str(path.resolve().parent))
    return compose.add_prefix(model, prefix), hashlib.sha256(payload).hexdigest()


def compose_controls(steering: Path, speed: Path, output: Path) -> None:
    if output.resolve() in (steering.resolve(), speed.resolve()):
        raise ValueError("the composed model needs its own output path")
    lateral, steering_hash = _read_branch(steering, "steering/")
    joint, speed_hash = _read_branch(speed, "speed/")
    meta = {p.key: p.value for p in joint.metadata_props}
    lateral_meta = {p.key: p.value for p in lateral.metadata_props}
    if SPEED_SCALE_KEY not in meta or SPEED_SCALE_KEY in lateral_meta:
        raise ValueError("expected an RGB steering model and a speed-conditioned target-speed model")
    if parse_roi_crop(meta.get("myflows.roi_crop")) != parse_roi_crop(lateral_meta.get("myflows.roi_crop")):
        raise ValueError("the two models require different camera crops")
    if list(lateral.opset_import) != list(joint.opset_import):
        raise ValueError("the two models need matching ONNX operator sets")
    inputs = []
    outputs = []
    for model, channels in ((lateral, 3), (joint, 4)):
        input_info, = model.graph.input
        output_info, = model.graph.output
        tensor = input_info.type.tensor_type
        shape = [(d.dim_param or d.dim_value) for d in tensor.shape.dim]
        if len(shape) != 4 or shape[1] != channels:
            raise ValueError("unexpected number of image or telemetry channels")
        output_shape = output_info.type.tensor_type.shape.dim
        if len(output_shape) != 2 or output_shape[1].dim_value != 2:
            raise ValueError("expected two regression outputs per sample")
        inputs.append((input_info.name, tensor.elem_type, shape[0], *shape[2:]))
        outputs.append(output_info.name)
    if inputs[0][1:] != inputs[1][1:]:
        raise ValueError("the two models require identical image dimensions, batch and dtype")
    rgb, state = inputs[0][0], inputs[1][0]
    graph = joint.graph
    graph.initializer.extend(lateral.graph.initializer)
    for name, indices in (("rgb_channels", [0, 1, 2]), ("angle_column", [0]), ("speed_column", [1])):
        graph.initializer.append(numpy_helper.from_array(np.asarray(indices, dtype=np.int64), name))
    graph.node.append(helper.make_node("Gather", [state, "rgb_channels"], [rgb], axis=1))
    graph.node.extend(lateral.graph.node)
    graph.node.extend([
        helper.make_node("Gather", [outputs[0], "angle_column"], ["angle"], axis=1),
        helper.make_node("Gather", [outputs[1], "speed_column"], ["target"], axis=1),
        helper.make_node("Concat", ["angle", "target"], ["control"], axis=1),
    ])
    graph.ClearField("output")
    graph.output.append(helper.make_tensor_value_info("control", inputs[1][1], [inputs[1][2], 2]))
    meta["myflows.steering_sha256"] = steering_hash
    meta["myflows.speed_sha256"] = speed_hash
    helper.set_model_props(joint, meta)
    onnx.checker.check_model(joint)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "control.onnx"
        onnx.save(joint, staged)
        staged.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steering", type=Path, required=True)
    parser.add_argument("--speed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    compose_controls(args.steering, args.speed, args.out)
