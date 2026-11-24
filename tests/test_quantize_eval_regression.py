import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

import scripts.run_quantize_eval as quant_eval


def _write_image(path: Path) -> None:
    cv2.imwrite(str(path), np.zeros((8, 8, 3), dtype=np.uint8))


class QuantizeEvalRegressionTest(unittest.TestCase):
    def test_load_rows_reuses_split_and_forces_fixed_throttle(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            images_dir = data_dir / "images"
            images_dir.mkdir()
            records = []
            for idx, angle in enumerate([0.1, -0.2, 0.0, 0.3]):
                name = f"{idx}_{angle:.4f}.jpg"
                _write_image(images_dir / name)
                records.append(
                    {
                        "cam/image_array": name,
                        "user/angle": angle,
                        "user/throttle": 0.5,
                    }
                )
            (data_dir / "catalog_generated.catalog").write_text(
                "\n".join(json.dumps(row) for row in records) + "\n",
                encoding="utf-8",
            )
            split_file = data_dir / "split.json"
            split_file.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "source_count": 4,
                        "seed": 42,
                        "splits": {"train": [0], "val": [2], "test": [1, 3]},
                    }
                ),
                encoding="utf-8",
            )

            rows = quant_eval._load_rows(
                data_dir,
                max_samples=0,
                catalog="catalog_generated.catalog",
                split_file=split_file,
                split="test",
                fixed_throttle=0.2,
                angle_scale=1.0,
                force_fixed_throttle=True,
            )

        self.assertEqual([p.name for p, _, _ in rows], ["1_-0.2000.jpg", "3_0.3000.jpg"])
        self.assertEqual([throttle for _, _, throttle in rows], [0.2, 0.2])

    def test_eval_regression_reports_angle_throttle_and_overall_mse(self):
        class FakeSession:
            def __init__(self):
                self.outputs = [
                    np.asarray([[0.2, 0.25]], dtype=np.float32),
                    np.asarray([[-0.1, 0.1]], dtype=np.float32),
                ]

            def run(self, _outputs, _feed):
                return [self.outputs.pop(0)]

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            p0 = data_dir / "a.jpg"
            p1 = data_dir / "b.jpg"
            _write_image(p0)
            _write_image(p1)
            rows = [(p0, 0.1, 0.2), (p1, -0.3, 0.2)]

            predictor = SimpleNamespace(session=FakeSession(), input_name="input", prepare_input=lambda rgb: rgb)
            metrics = quant_eval._eval_regression(predictor, rows)

        self.assertAlmostEqual(metrics["angle_mse"], 0.025)
        self.assertAlmostEqual(metrics["throttle_mse"], 0.00625)
        self.assertAlmostEqual(metrics["overall_mse"], 0.015625)
        self.assertEqual(metrics["n"], 2)
        self.assertNotIn("mse", metrics)

    def test_quantization_calibrates_and_scores_cropped_deployment_frames(self):
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            frame = np.zeros((160, 320, 3), dtype=np.uint8)
            frame[60:144] = 255
            self.assertTrue(cv2.imwrite(str(images / "0_1.0.jpg"), frame))
            source = root / "controls.onnx"
            nodes = [
                helper.make_node("GlobalAveragePool", ["rgb"], ["mean"]),
                helper.make_node("Flatten", ["mean"], ["features"]),
                helper.make_node("MatMul", ["features", "weights"], ["controls"]),
            ]
            graph = helper.make_graph(nodes, "road", [
                helper.make_tensor_value_info("rgb", TensorProto.FLOAT, [1, 3, 8, 8])
            ], [helper.make_tensor_value_info("controls", TensorProto.FLOAT, [1, 2])], [
                numpy_helper.from_array(np.eye(3, 2, dtype=np.float32), "weights")
            ])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
            helper.set_model_props(model, {"myflows.roi_crop": "60,16"})
            onnx.save(model, source)
            observed = []
            quantize_static = quant_eval.quantize_onnx_static

            def record_calibration(src, dst, reader):
                observed.append(reader.get_next()["rgb"])
                reader.rewind()
                return quantize_static(src, dst, reader)

            argv = ["quantize", "--fp32", str(source), "--data", str(root), "--device", "cpu",
                    "--fixed-throttle", "1", "--out-json", str(root / "metrics.json"),
                    "--out-md", str(root / "report.md"), "--out-png", ""]
            # The ONNX Runtime quantizer adds its private transformers directory to sys.path.
            with (mock.patch.object(sys, "argv", argv), mock.patch.object(sys, "path", sys.path.copy()),
                  mock.patch.object(quant_eval, "quantize_onnx_static", record_calibration)):
                quant_eval.main()
            np.testing.assert_allclose(observed[0], np.ones((1, 3, 8, 8)), atol=1 / 255)
            rows = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual([r["variant"] for r in rows], ["fp32", "int8_dynamic", "int8_static"])
            for row in rows:
                self.assertLess(row["overall_mse"], 1e-4, row)


if __name__ == "__main__":
    unittest.main()
