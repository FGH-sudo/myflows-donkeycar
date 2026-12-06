"""Speed telemetry and expert targets must keep their meaning from collection to driving."""
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from apps.collect.policy import CornerSpeed, DrivingSpeedHold, SpeedHold
from apps.collect.recorder import EXTRA_FIELDS
from apps.collect.vision import RoadView
from apps.common.datasets import CATALOG, DatasetError, TubWriter
from apps.common.donkey_data import load_speed_index
from apps.common.image_preprocess import SPEED_SCALE_MPH
from apps.eval.closed_loop import episode
from apps.serve.schema import PredictionResult
from apps.train.train_myflows_donkey import _load_training_sample, jitter_speed_channel, pack_samples


class UdacitySpeedControlTest(unittest.TestCase):
    def test_telemetry_augmentation_is_scalar_bounded_and_reproducible_for_a_resumed_step(self):
        source = np.random.default_rng(31).random((12, 4, 3, 5)).astype(np.float32)
        source[:, 3] = np.arange(12)[:, None, None] / SPEED_SCALE_MPH
        a, b = source.copy(), source.copy()
        for x in (a, b):
            jitter_speed_channel(x, 4., seed=19, step=55)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[:, :3], source[:, :3])
        np.testing.assert_allclose(a[:, 3], np.broadcast_to(a[:, 3, :1, :1], a[:, 3].shape))
        change = np.abs((a[:, 3] - source[:, 3]) * SPEED_SCALE_MPH)
        self.assertGreater(float(change.max()), 1.)
        self.assertLessEqual(float(change.max()), 4.00001)
        self.assertGreaterEqual(float(a[:, 3].min()), 0.)

    def test_readable_new_edge_recovers_and_a_short_miss_does_not_mean_a_sharp_turn(self):
        planner = CornerSpeed(12., 25.)
        # A road parallel to a wall has almost zero bend, but near and far line offsets can differ.
        bridge = RoadView(True, near=-.15, far=.01, preview=.025, lateral=.1, curvature=.2)
        def tick(i, view, edge, calibrated=True):
            return planner.update(view, width=320, calibrated=calibrated, edge=edge, now=i / 20)
        self.assertEqual(tick(0, bridge, 0, False), 12.)
        for i in range(1, 61):
            goal = tick(i, bridge, 0)
        self.assertGreater(goal, 24.)
        self.assertGreater(tick(61, RoadView(False), 0), 23.)
        self.assertLess(tick(62, bridge, 1), 22.)
        for i in range(63, 83):
            goal = tick(i, bridge, 1)
        self.assertGreater(goal, 24.)
        # A bend enters the far look-ahead while the line right in front is still straight.
        curve = RoadView(True, near=0., far=.05, preview=.43, lateral=.02, curvature=10.)
        for i in range(83, 98):
            goal = tick(i, curve, 1)
        self.assertLess(goal, 15.)
        for i in range(98, 112):
            goal = tick(i, RoadView(False), 1)
        self.assertEqual(goal, 12.)
        planner.reset()
        self.assertEqual(tick(0, bridge, 0, False), 12.)

    def test_setpoint_and_pedal_follow_elapsed_time_and_release_the_brake(self):
        control = DrivingSpeedHold(12.)
        control.set_target(25., 22.)
        self.assertEqual(control(22., 0.), 0.)
        self.assertEqual(control.target, 22.)
        now, previous = 0., 0.
        for _ in range(60):
            now += .05
            old_target = control.target
            command = control(22., now)
            self.assertLessEqual(control.target - old_target, control.accel_mph_s * .05 + 1e-8)
            self.assertLessEqual(command - previous, control.pedal_rise_s * .05 + 1e-8)
            previous = command
        control.set_target(12., 22.)
        for _ in range(100):
            now += .05
            old_target = control.target
            command = control(22., now)
            self.assertLessEqual(old_target - control.target, control.brake_mph_s * .05 + 1e-8)
            self.assertLessEqual(previous - command, control.pedal_fall_s * .05 + 1e-8)
            previous = command
        self.assertLess(command, 0.)
        for _ in range(40):
            now += .05
            command = control(10., now)
        self.assertGreater(command, 0.)
        self.assertEqual(control(10., now), command)
        with self.assertRaises(ValueError):
            control(10., now - .5)
        control.reset()
        self.assertEqual(control(0., 0.), 0.)

    def test_lookahead_slows_the_expert_in_both_directions_and_on_uncertain_views(self):
        planner = CornerSpeed(12., 25.)
        straight = RoadView(True, near=0., far=0., lateral=0., curvature=0.)
        self.assertEqual(planner.target(straight, width=320, steady=True), 25.)
        self.assertEqual(planner.target(straight, width=320, steady=False), 12.)
        self.assertEqual(planner.target(RoadView(False), width=320, steady=True), 12.)
        turns = [RoadView(True, near=0., far=.2 * side, lateral=.01 * side, curvature=9. * side) for side in (-1, 1)]
        targets = [planner.target(v, width=320, steady=True) for v in turns]
        self.assertEqual(targets[0], targets[1])
        self.assertTrue(12. < targets[0] < 25.)
        with self.assertRaises(ValueError):
            CornerSpeed(25., 12.)

    def test_sample_uses_current_speed_as_input_and_expert_target_as_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            frame = np.zeros((32, 64, 3), dtype=np.uint8)
            with TubWriter(directory, meta={}, extra_fields=EXTRA_FIELDS) as writer:
                writer.add(frame, .2, -.7, **{"sim/speed": 23., "collect/target_speed_mph": 14.})
                writer.add(frame[:, ::-1], -.2, -.7, **{"sim/speed": 23., "collect/target_speed_mph": 14.})
                with self.assertRaisesRegex(DatasetError, "正在采集"):
                    load_speed_index(directory, CATALOG)
                writer.close()
            rows = load_speed_index(directory, CATALOG)
            for sample, sign in zip(pack_samples(rows, directory, 64, 32, "float32", None), (1., -1.), strict=True):
                x, y = _load_training_sample(sample)
                self.assertEqual(x.shape, (4, 32, 64))
                np.testing.assert_allclose(x[3], 23. / SPEED_SCALE_MPH)
                np.testing.assert_allclose(y, [sign * .2, 14. / SPEED_SCALE_MPH])
            records = [json.loads(line) for line in (directory / CATALOG).read_text().splitlines()]
            records[0].pop("collect/target_speed_mph")
            (directory / CATALOG).write_text("\n".join(map(json.dumps, records)) + "\n", encoding="utf8")
            with self.assertRaisesRegex(DatasetError, "目标速度"):
                load_speed_index(directory, CATALOG)

    def test_driving_uses_pre_action_speed_and_brakes_for_a_lower_learned_target(self):
        initial_image = np.zeros((2, 3, 3), np.uint8)

        class Stream:
            at = 0.
            speeds = [10., 22., 16.]
            commands = []

            def reset(self, *, seed):
                return initial_image, {"speed": self.speeds[0]}

            def step(self, command):
                self.commands.append(command)
                self.at += .1
                return initial_image, {"speed": self.speeds[len(self.commands)]}

            def brake(self):
                pass

        class Predictor:
            speed_range_mph = (12., 25.)

            def predict(self, _image, speed):
                return .1, 35. if speed < 15. else 5.

        hold = SpeedHold(12.)
        monitor = SimpleNamespace(reset=lambda *_: hold.reset(), hold=hold,
                                  throttle=lambda info, now: hold(info["speed"], now),
                                  inspect=lambda *_: {"cte": 0., "odometer": 0.})
        stream, log = Stream(), io.StringIO()
        scenario = {"start": "simulator_default", "seed": 1, "duration_s": .2, "id": "test", "speed_control": "model"}
        rules = {"cte_threshold": .8, "rearm_threshold": .5, "consecutive_frames": 3, "rearm_frames": 3}
        row = episode(stream, Predictor(), scenario, rules, log, model_id="joint", clock=lambda: stream.at, monitor=monitor)
        frames = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual([r["input_speed_mph"] for r in frames], [10., 22.])
        self.assertEqual([r["target_speed_mph"] for r in frames], [25., 12.])
        self.assertGreater(stream.commands[0][1], 0.)
        self.assertLess(stream.commands[1][1], 0.)
        self.assertIsNone(row["target_speed_mph"])
        self.assertEqual(row["speed_control"], "model")

    def test_service_distinguishes_physical_target_speed_from_throttle(self):
        out = PredictionResult.from_outputs([.15, 23.5], model_type="steering_speed", speed_range_mph=[12., 25.])
        self.assertEqual(out.target_speed_mph, 23.5)
        self.assertNotIn("throttle", out.to_dict())
        self.assertEqual(PredictionResult.from_response(out.to_dict()).speed_range_mph, [12., 25.])

    def test_fixed_speed_remote_drive_sends_each_observation_speed(self):
        from apps.sim import udacity_drive

        for scheme, client_path, method in (
                ("http", "apps.serve.fastapi_client.FastApiInferenceClient", "predict_bytes"),
                ("grpc", "apps.serve.grpc_client.GrpcInferenceClient", "predict_array")):
            with self.subTest(scheme=scheme), tempfile.TemporaryDirectory() as tmp, mock.patch(client_path) as client:
                service = getattr(client.return_value, method)
                service.return_value = PredictionResult.from_outputs([0., 24.], model_type="steering_speed",
                                                                     speed_range_mph=[12., 25.])
                out = Path(tmp) / "drive"
                with mock.patch.dict("os.environ", {"MYFLOWS_GPU_LOCK": "off"}), redirect_stdout(io.StringIO()):
                    code = udacity_drive.main(["--endpoint", f"{scheme}://localhost:8888", "--sim", "fake",
                                               "--speed", "10", "--seconds", "3", "--out", str(out)])
                self.assertEqual(code, 0)
                report = json.loads((out / "summary.json").read_text(encoding="utf8"))
                frames = [json.loads(line) for line in (out / "frames.jsonl").read_text().splitlines()]
                self.assertEqual(report["target_speed_mph"], 10.)
                self.assertEqual([call.kwargs["speed_mph"] for call in service.call_args_list[1:]],
                                 [row["speed"] for row in frames[:-1]])

    def test_json_client_keeps_original_camera_geometry_for_model_preprocessing(self):
        from apps.serve.fastapi_client import FastApiInferenceClient

        client = FastApiInferenceClient("http://localhost")
        with mock.patch.object(client, "_open_json", return_value={"outputs": [0., 24.]}) as send:
            client.predict_json("frame", speed_mph=14.)
            self.assertEqual(json.loads(send.call_args.args[0].data), {"image_b64": "frame", "speed_mph": 14.})
            client.predict_json("frame", width=320, height=160)
            self.assertEqual(json.loads(send.call_args.args[0].data), {"image_b64": "frame", "width": 320, "height": 160})

    def test_collection_quality_ignores_mirrors_and_rejects_a_constant_target(self):
        from apps.collect.udacity_auto import summarize_speeds

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            records = [{"sim/speed": 13., "collect/target_speed_mph": 12., "collect/mirrored": False},
                       {"sim/speed": 24., "collect/target_speed_mph": 25., "collect/mirrored": True}]
            for varied in (False, True):
                records[1]["collect/mirrored"] = not varied
                (directory / CATALOG).write_text("\n".join(map(json.dumps, records)), encoding="utf8")
                summary = {"accepted": True, "checks": []}
                summarize_speeds(directory, summary)
                self.assertEqual(summary["accepted"], varied)
                self.assertEqual(summary["speed_mph"]["originals"], 2 if varied else 1)

    def test_composed_onnx_takes_the_two_columns_from_the_intended_models(self):
        try:
            import onnx
            import onnxruntime
        except ImportError:
            self.skipTest("ONNX and ONNX Runtime required")
        from apps.common.image_preprocess import SPEED_SCALE_KEY
        from tools.compose_udacity_controls import compose_controls

        def write_model(path, channels, columns, metadata):
            from onnx import TensorProto, helper, numpy_helper

            nodes = [helper.make_node("ReduceMean", ["image"], ["mean"], axes=[2, 3], keepdims=0),
                     helper.make_node("Gather", ["mean", "cols"], ["control"], axis=1)]
            graph = helper.make_graph(nodes, "pilot",
                                      [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, channels, 2, 2])],
                                      [helper.make_tensor_value_info("control", TensorProto.FLOAT, [1, 2])],
                                      [numpy_helper.from_array(np.asarray(columns, dtype=np.int64), "cols")])
            model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)])
            helper.set_model_props(model, metadata)
            onnx.save(model, path)

        with tempfile.TemporaryDirectory() as tmp:
            a, b, c = (Path(tmp) / f"{name}.onnx" for name in ("steering", "speed", "combined"))
            write_model(a, 3, [0, 2], {})
            write_model(b, 4, [1, 3], {SPEED_SCALE_KEY: "30", "myflows.min_target_mph": "12", "myflows.max_target_mph": "25"})
            steering_hash = hashlib.sha256(a.read_bytes()).hexdigest()
            add_prefix = onnx.compose.add_prefix

            def replace_source_after_load(model, prefix):
                if prefix == "steering/":
                    write_model(a, 3, [2, 0], {})
                return add_prefix(model, prefix)

            with mock.patch.object(onnx.compose, "add_prefix", side_effect=replace_source_after_load):
                compose_controls(a, b, c)
            sess = onnxruntime.InferenceSession(str(c), providers=["CPUExecutionProvider"])
            self.assertEqual(sess.get_modelmeta().custom_metadata_map["myflows.steering_sha256"], steering_hash)
            x = np.broadcast_to(np.array([.2, .4, .6, .8], np.float32)[None, :, None, None], (1, 4, 2, 2)).copy()
            np.testing.assert_allclose(sess.run(None, {sess.get_inputs()[0].name: x})[0], [[.2, .8]])

    def test_rgb_initialization_preserves_steering_and_initializes_a_new_speed_head(self):
        import MyFlows as ms
        from MyFlows.core.device import asnumpy, xp
        from apps.train.common.checkpoints import load_rgb_steering_weights
        from apps.train.common.regression_model import build_regression_resnet

        def model(channels):
            return build_regression_resnet("resnet18", "spatial", 32, 64, in_channels=channels, stem="cifar", base_width=2)

        rgb, joint = model(3), model(4)
        with tempfile.TemporaryDirectory() as tmp:
            source = str(Path(tmp) / "rgb")
            ms.save_checkpoint([rgb], None, filepath=source)
            load_rgb_steering_weights(joint, source, .65)
        np.testing.assert_array_equal(asnumpy(joint.stem_conv.kernel.value[:, :3]), asnumpy(rgb.stem_conv.kernel.value))
        self.assertFalse(asnumpy(joint.stem_conv.kernel.value[:, 3]).any())
        self.assertFalse(asnumpy(joint.fc_W.value[:, 1]).any())
        np.testing.assert_allclose(asnumpy(joint.fc_b.value[1]), .65)
        np.testing.assert_array_equal(asnumpy(joint.fc_W.value[:, 0]), asnumpy(rgb.fc_W.value[:, 0]))
        # Running a turn verifies that both the saved buffers and the restored kernel are live in the graph.
        x = np.random.default_rng(31).random((1, 3, 32, 64)).astype(rgb.fc_W.value.dtype)
        outputs = []
        for net, array in ((rgb, x), (joint, np.concatenate((x, np.ones_like(x[:, :1])), axis=1))):
            net.eval()
            result = net(ms.Variable(xp.asarray(array), requires_grad=False))
            ms.Graph(result).forward()
            outputs.append(asnumpy(result.value))
        np.testing.assert_allclose(outputs[0][:, 0], outputs[1][:, 0], rtol=2e-5, atol=1e-5)
        np.testing.assert_allclose(outputs[1][:, 1], .65)
