from __future__ import annotations

import hashlib
import os
from pathlib import Path
import unittest
import tempfile

import numpy as np
import torch

from ros_experiment.upath_inference.fixtures import fixed_examples
from ros_experiment.upath_inference.runtime import (
    CHECKPOINTS,
    EQUIVALENCE_ATOL,
    UPathInference,
    UPathInputError,
    _load_model_class,
)


UPATH_ROOT = Path(os.environ.get("UPATH_ROOT", str(Path(__file__).resolve().parents[2] / "UPath")))
TEST_DEVICE = os.environ.get("UPATH_TEST_DEVICE", "cpu")


def original_prediction(size: int, grid: np.ndarray, goal: tuple[int, int], device: str) -> np.ndarray:
    spec = CHECKPOINTS[size]
    model_class = _load_model_class(UPATH_ROOT)
    model = model_class(skip=True, downsample_steps=spec.downsample_steps, resolution=(size, size))
    state = torch.load(UPATH_ROOT / "weights" / spec.filename, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    goal_grid = np.zeros((size, size), dtype=np.float32)
    goal_grid[goal] = 1.0
    model_input = np.stack((grid.astype(np.float32), goal_grid))[None, ...]
    with torch.inference_mode():
        result = (model(torch.from_numpy(model_input).to(device)) + 1.0) / 2.0
    return result[0, 0].cpu().numpy()


class UPathInferenceTests(unittest.TestCase):
    def test_frozen_cpu_graph_matches_eager_for_changing_inputs(self):
        for size in CHECKPOINTS:
            with self.subTest(size=size):
                eager = UPathInference(size, device='cpu', upath_root=UPATH_ROOT)
                frozen = UPathInference(size, device='cpu', upath_root=UPATH_ROOT,
                                        cpu_execution_mode='torchscript')
                self.assertEqual(frozen.metadata()['execution_mode'], 'torchscript_frozen')
                self.assertEqual(frozen.checkpoint_sha256, eager.checkpoint_sha256)
                for name, grid, goal in fixed_examples(size):
                    with self.subTest(example=name):
                        expected = eager.predict(grid, goal)
                        actual, stages = frozen.predict_timed(grid, goal)
                        np.testing.assert_array_equal(actual, expected)
                        np.testing.assert_array_equal(frozen.predict(grid, goal), expected)
                        self.assertGreater(stages['model_forward_time_ms'], 0)
                with self.assertRaises(UPathInputError):
                    frozen.predict(np.ones((size, size), dtype=np.uint8), (1, 1))

    def test_invalid_cpu_execution_mode_is_rejected(self):
        with self.assertRaisesRegex(UPathInputError, 'cpu_execution_mode'):
            UPathInference(64, cpu_execution_mode='invalid')

    def test_explicit_checkpoint_path_still_enforces_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model"
            checkpoint.write_bytes(b"invalid state dict")
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                UPathInference(64, checkpoint_path=checkpoint)

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

    def test_checkpoint_hashes_match_stage_zero(self) -> None:
        for spec in CHECKPOINTS.values():
            path = UPATH_ROOT / "weights" / spec.filename
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), spec.sha256)

    def test_equivalence_and_repeatability(self) -> None:
        for size in CHECKPOINTS:
            with self.subTest(size=size, device=TEST_DEVICE):
                runtime = UPathInference(size, device=TEST_DEVICE, upath_root=UPATH_ROOT)
                for name, grid, goal in fixed_examples(size):
                    with self.subTest(example=name):
                        actual = runtime.predict(grid, goal)
                        expected = original_prediction(size, grid, goal, TEST_DEVICE)
                        deviation = float(np.max(np.abs(actual - expected)))
                        self.assertLessEqual(deviation, EQUIVALENCE_ATOL)
                        repeated = runtime.predict(grid, goal)
                        repeat_deviation = float(np.max(np.abs(actual - repeated)))
                        self.assertLessEqual(repeat_deviation, EQUIVALENCE_ATOL)
                        self.assertEqual(actual.shape, (size, size))
                        self.assertEqual(actual.dtype, np.float32)
                        self.assertTrue(np.isfinite(actual).all())

    def test_timed_prediction_is_identical(self) -> None:
        runtime = UPathInference(64, device=TEST_DEVICE, upath_root=UPATH_ROOT)
        _, grid, goal = fixed_examples(64)[0]
        plain = runtime.predict(grid, goal)
        timed, stages = runtime.predict_timed(grid, goal)
        np.testing.assert_array_equal(timed, plain)
        self.assertAlmostEqual(
            stages['model_inference_total_time_ms'],
            stages['model_input_prep_time_ms'] + stages['model_forward_time_ms'] +
            stages['model_output_prep_time_ms'],
            places=9,
        )
        self.assertAlmostEqual(
            stages['model_output_prep_time_ms'],
            sum(stages[key] for key in (
                'model_output_torch_finite_time_ms', 'model_output_cpu_numpy_time_ms',
                'model_output_numpy_checks_time_ms', 'model_output_other_time_ms',
            )),
            places=9,
        )
        self.assertTrue(all(value >= 0 for value in stages.values()))

    def test_output_validation_modes_preserve_values_and_errors(self) -> None:
        runtime = UPathInference(64, device=TEST_DEVICE, upath_root=UPATH_ROOT)
        valid = torch.linspace(0, 1, 64 * 64, device=runtime.device).reshape(1, 1, 64, 64)
        results = []
        for mode in ('torch', 'numpy'):
            runtime.output_validation = mode
            results.append(runtime._validated_output(valid))
            for value in (float('nan'), float('inf'), -float('inf')):
                with self.subTest(mode=mode, value=value):
                    output = valid.clone()
                    output[0, 0, 1, 1] = value
                    with self.assertRaisesRegex(RuntimeError, '^model output contains NaN or Inf$'):
                        runtime._validated_output(output)
            for value in (-0.1, 1.1):
                with self.assertRaisesRegex(RuntimeError, 'is outside'):
                    runtime._validated_output(torch.full_like(valid, value))
            with self.assertRaisesRegex(RuntimeError, 'model output shape'):
                runtime._validated_output(valid[:, :, :32, :32])
            # A finite float64 value can become Inf during float32 conversion.
            with np.errstate(over='ignore'), self.assertRaisesRegex(
                RuntimeError, '^correction-factor map contains NaN or Inf after transfer$'
            ):
                runtime._validated_output(valid.to(torch.float64).fill_(1e40))
            converted = runtime._validated_output(valid.to(torch.float64))
            np.testing.assert_array_equal(converted, results[-1])
            self.assertEqual(converted.dtype, np.float32)
            self.assertTrue(converted.flags.c_contiguous)
        np.testing.assert_array_equal(*results)

    def test_invalid_output_validation_mode_is_rejected(self) -> None:
        with self.assertRaisesRegex(UPathInputError, 'output_validation'):
            UPathInference(64, output_validation='invalid')

    @unittest.skipUnless(TEST_DEVICE.startswith('cuda:'), 'CUDA graph needs a CUDA test device')
    def test_cuda_graph_matches_eager_for_changing_inputs(self) -> None:
        for size in CHECKPOINTS:
            with self.subTest(size=size):
                eager = UPathInference(size, device=TEST_DEVICE, upath_root=UPATH_ROOT)
                graphed = UPathInference(
                    size, device=TEST_DEVICE, upath_root=UPATH_ROOT,
                    use_cuda_graph=True,
                )
                self.assertTrue(graphed.use_cuda_graph)
                for _, grid, goal in fixed_examples(size):
                    expected = eager.predict(grid, goal)
                    variants = []
                    for mode in ('torch', 'numpy'):
                        graphed.output_validation = mode
                        actual, stages = graphed.predict_timed(grid, goal)
                        np.testing.assert_allclose(actual, expected, atol=EQUIVALENCE_ATOL, rtol=0)
                        self.assertGreater(stages['model_forward_time_ms'], 0)
                        np.testing.assert_array_equal(graphed.predict(grid, goal), actual)
                        variants.append(actual.copy())
                    np.testing.assert_array_equal(*variants)

    def test_cuda_graph_request_on_cpu_keeps_eager(self) -> None:
        runtime = UPathInference(64, device='cpu', upath_root=UPATH_ROOT, use_cuda_graph=True)
        self.assertEqual(runtime.metadata()['execution_mode'], 'eager')

    def test_invalid_inputs_are_rejected(self) -> None:
        runtime = UPathInference(64, device=TEST_DEVICE, upath_root=UPATH_ROOT)
        valid = np.zeros((64, 64), dtype=np.float32)
        invalid_cases = [
            (np.zeros((32, 32)), (1, 1)),
            (np.zeros((64, 63)), (1, 1)),
            (np.zeros((1, 64, 64)), (1, 1)),
            (np.full((64, 64), np.nan), (1, 1)),
            (np.full((64, 64), np.inf), (1, 1)),
            (np.full((64, 64), 0.5), (1, 1)),
            (valid, (-1, 0)),
            (valid, (64, 0)),
            (valid, (1.5, 2)),
            (valid, 3),
        ]
        for grid, goal in invalid_cases:
            with self.subTest(shape=grid.shape, goal=goal):
                with self.assertRaises(UPathInputError):
                    runtime.predict(grid, goal)
        blocked_goal = valid.copy()
        blocked_goal[2, 3] = 1
        with self.assertRaises(UPathInputError):
            runtime.predict(blocked_goal, (2, 3))

    def test_device_does_not_silently_fall_back(self) -> None:
        with self.assertRaises(UPathInputError):
            UPathInference(64, device="auto", upath_root=UPATH_ROOT)

    def test_invalid_model_outputs_are_rejected(self) -> None:
        class BadModel(torch.nn.Module):
            def __init__(self, value: float, shape: tuple[int, ...]) -> None:
                super().__init__()
                self.value = value
                self.shape = shape

            def forward(self, inputs: torch.Tensor) -> torch.Tensor:
                return torch.full(self.shape, self.value, device=inputs.device)

        runtime = UPathInference(64, device=TEST_DEVICE, upath_root=UPATH_ROOT)
        grid = np.zeros((64, 64), dtype=np.uint8)
        for value in (float("nan"), float("inf")):
            runtime.model = BadModel(value, (1, 1, 64, 64)).to(runtime.device)
            with self.assertRaises(RuntimeError):
                runtime.predict(grid, (1, 1))
        runtime.model = BadModel(0.0, (1, 1, 32, 32)).to(runtime.device)
        with self.assertRaises(RuntimeError):
            runtime.predict(grid, (1, 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
