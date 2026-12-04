"""Exercise the direct model protocol when model loading fails."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / 'ros_ws/src/upath_nav2_planner/model_worker.py'


class ModelWorkerProtocolTests(unittest.TestCase):
    def test_frozen_worker_returns_eager_factors_and_reuses_cache(self):
        import numpy as np
        import torch
        from ros_experiment.upath_inference.runtime import UPathInference
        torch.set_num_threads(1)
        reference = UPathInference(64, device='cpu', upath_root=ROOT.parent/'UPath')
        client, child = socket.socketpair()
        client.settimeout(60)
        process = subprocess.Popen([sys.executable, str(WORKER), str(child.fileno())],
                                   pass_fds=(child.fileno(),))
        child.close()
        try:
            stream = client.makefile('rwb')
            config = {'input_size':64, 'device':'cpu', 'upath_root':str(ROOT.parent/'UPath'),
                      'model_path':'', 'module_root':str(ROOT), 'enable_fallback':False,
                      'cpu_execution_mode':'torchscript', 'factor_cache_size':4,
                      'cpu_warmup_steps':2, 'stage_timing':True}
            stream.write((json.dumps(config)+'\n').encode()); stream.flush()
            ready = json.loads(stream.readline())
            self.assertEqual(ready['metadata']['execution_mode'], 'torchscript_frozen')
            grid = np.zeros((64,64), dtype=np.uint8)
            expected = reference.predict(grid, (1,2))
            for hit in (False, True):
                request = {'inference_only':True, 'model_grid_encoding':'raw-u8',
                           'model_grid_bytes':4096, 'model_size':64,
                           'model_goal':[1,2], 'transform':{}}
                stream.write((json.dumps(request)+'\n').encode()+grid.tobytes());stream.flush()
                response = json.loads(stream.readline())
                self.assertEqual(response['metrics']['factor_cache_hit'], hit)
                self.assertEqual(response['metrics']['model_execution_mode'], 'torchscript_frozen')
                actual = np.frombuffer(stream.read(response['factor_bytes']), dtype='<f4').reshape(64,64)
                np.testing.assert_array_equal(actual, expected)
            stream.close()
        finally:
            client.close()
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=10)

    def test_factor_cache_changes_on_obstacles_and_goal_and_returns_identical_cf(self):
        client, child = socket.socketpair()
        client.settimeout(30)
        process = subprocess.Popen([sys.executable, str(WORKER), str(child.fileno())],
                                   pass_fds=(child.fileno(),))
        child.close()
        try:
            stream = client.makefile('rwb')
            config = {'input_size': 64, 'device': 'cpu',
                      'upath_root': str(ROOT.parent/'UPath'), 'model_path': '',
                      'module_root': str(ROOT), 'enable_fallback': False,
                      'stage_timing': True, 'factor_cache_size': 4, 'cpu_warmup_steps': 2}
            stream.write((json.dumps(config)+'\n').encode()); stream.flush()
            self.assertTrue(json.loads(stream.readline())['ready'])
            original = bytes(4096)
            changed = bytearray(original); changed[1000] = 1
            requests = [(original, [1, 2]), (original, [1, 2]),
                        (bytes(changed), [1, 2]), (bytes(changed), [2, 2]),
                        (original, [1, 2])]
            results = []
            for payload, goal in requests:
                request = {'inference_only': True, 'model_grid_encoding': 'raw-u8',
                           'model_grid_bytes': 4096, 'model_size': 64,
                           'model_goal': goal, 'transform': {}}
                stream.write((json.dumps(request)+'\n').encode()+payload); stream.flush()
                response = json.loads(stream.readline())
                results.append((response['metrics'], stream.read(response['factor_bytes'])))
            self.assertEqual([m['factor_cache_hit'] for m, _ in results],
                             [False, True, False, False, True])
            self.assertEqual(results[0][1], results[1][1])
            self.assertEqual(results[0][1], results[4][1])
            self.assertNotEqual(results[0][0]['model_input_obstacle_sha256'],
                                results[2][0]['model_input_obstacle_sha256'])
            stream.close()
        finally:
            client.close()
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=10)

    def test_request_validation_modes_share_model_and_factor_bytes(self):
        client, child = socket.socketpair()
        client.settimeout(30)
        process = subprocess.Popen([sys.executable, str(WORKER), str(child.fileno())],
                                   pass_fds=(child.fileno(),))
        child.close()
        try:
            stream = client.makefile('rwb')
            config = {
                'input_size': 64, 'device': 'cpu',
                'upath_root': os.environ.get('UPATH_ROOT', str(ROOT.parent / 'UPath')),
                'model_path': '', 'module_root': str(ROOT),
                'enable_fallback': False, 'stage_timing': True,
            }
            stream.write((json.dumps(config) + '\n').encode()); stream.flush()
            ready = json.loads(stream.readline())
            self.assertTrue(ready['ready'])
            self.assertEqual(ready['model_pid'], process.pid)
            request = {'inference_only': True, 'model_grid_encoding': 'raw-u8',
                       'model_grid_bytes': 4096, 'model_size': 64, 'model_goal': [1, 2],
                       'transform': {}}
            payloads = []
            for mode in ('torch', 'numpy', 'invalid', 'torch', 'numpy'):
                stream.write((json.dumps({**request, 'output_validation': mode}) + '\n').encode())
                stream.write(bytes(4096)); stream.flush()
                response = json.loads(stream.readline())
                if mode == 'invalid':
                    self.assertIn('output_validation', response['error'])
                    continue
                self.assertEqual(response['metrics']['model_output_validation'], mode)
                self.assertEqual(response['factor_bytes'], 4096 * 4)
                payloads.append(stream.read(response['factor_bytes']))
            self.assertTrue(all(payload == payloads[0] for payload in payloads))
            self.assertEqual(process.poll(), None)
            stream.close()
        finally:
            client.close()
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=10)

    def test_missing_checkpoint_uses_octile_fallback(self):
        client, child = socket.socketpair()
        client.settimeout(20)
        process = subprocess.Popen(
            [sys.executable, str(WORKER), str(child.fileno())],
            pass_fds=(child.fileno(),),
        )
        child.close()
        try:
            stream = client.makefile('rwb')
            config = {
                'input_size': 64, 'device': 'cpu',
                'upath_root': os.environ.get('UPATH_ROOT', str(ROOT.parent / 'UPath')),
                'model_path': '/missing/checkpoint',
                'module_root': str(ROOT), 'enable_fallback': True,
                'stage_timing': True,
            }
            stream.write((json.dumps(config) + '\n').encode())
            stream.flush()
            ready = json.loads(stream.readline())
            self.assertTrue(ready['ready'])
            self.assertEqual(ready['model_pid'], process.pid)

            transform = {
                'source_width': 64, 'source_height': 64, 'model_size': 64,
                'content_width': 64, 'content_height': 64,
                'offset_x': 0, 'offset_y': 0,
            }
            request = {
                'inference_only': True, 'model_grid_encoding': 'raw-u8',
                'model_grid_bytes': 64 * 64, 'model_size': 64,
                'model_goal': [1, 2], 'transform': transform,
            }
            stream.write((json.dumps(request) + '\n').encode())
            stream.write(bytes(64 * 64))
            stream.flush()
            response = json.loads(stream.readline())
            self.assertTrue(response['inference_only'])
            self.assertEqual(response['factor_bytes'], 0)
            self.assertEqual(response['metrics']['heuristic_mode'], 'octile_fallback')
            self.assertEqual(response['transform'], transform)
            self.assertIn('FileNotFoundError', response['metrics']['inference_error'])
            stream.close()
        finally:
            client.close()
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=10)


if __name__ == '__main__':
    unittest.main()
