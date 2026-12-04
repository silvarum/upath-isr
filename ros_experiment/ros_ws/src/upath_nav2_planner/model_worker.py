"""Direct binary model protocol for the C++ UPath search backend."""

import json
import hashlib
from collections import OrderedDict
import os
import socket
import sys
import time


def main():
    sock = socket.socket(fileno=int(sys.argv[1]))
    stream = sock.makefile('rwb')

    def send(header, payload=b''):
        stream.write((json.dumps(header, allow_nan=False) + '\n').encode())
        if payload:
            stream.write(payload)
        stream.flush()

    try:
        config = json.loads(stream.readline())
        if config.get('device', '').startswith('cuda'):
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        sys.path.insert(0, config['module_root'])
        import numpy as np
        import torch
        from upath_inference.runtime import UPathInference

        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        stage_timing = config.get('stage_timing', True)
        cache_size = int(config.get('factor_cache_size', 0))
        warmup_steps = int(config.get('cpu_warmup_steps', 0))
        if not 0 <= cache_size <= 256 or not 0 <= warmup_steps <= 100:
            raise ValueError('invalid factor cache size or CPU warmup steps')
        cache = OrderedDict()
        model = None
        model_error = None
        metadata = {}
        try:
            model = UPathInference(
                config['input_size'], device=config['device'],
                upath_root=config['upath_root'],
                checkpoint_path=config['model_path'] or None,
                use_cuda_graph=config.get('use_cuda_graph', False),
                cpu_execution_mode=config.get('cpu_execution_mode', 'eager'),
                output_validation=config.get('output_validation') or None)
            metadata = model.metadata()
            if model.device.type == 'cpu':
                warmup_grid = np.zeros((config['input_size'], config['input_size']), dtype=np.uint8)
                for _ in range(warmup_steps):
                    model.predict(warmup_grid, (config['input_size']//2, config['input_size']//2))
        except Exception as exc:
            model_error = f'{type(exc).__name__}: {exc}'
            if not config['enable_fallback']:
                send({'error': model_error})
                return

        send({
            'ready': True, 'worker_pid': os.getpid(), 'model_pid': os.getpid(),
            'model_error': model_error, 'metadata': metadata,
            'heuristic_mode': 'upath',
        })
        for line in stream:
            processing_begin = time.perf_counter_ns()
            try:
                request = json.loads(line)
                parsed = time.perf_counter_ns()
                size = config['input_size']
                byte_count = request['model_grid_bytes']
                if (request.get('model_grid_encoding') != 'raw-u8' or
                        request.get('inference_only') is not True or
                        request.get('model_size') != size or
                        byte_count != size * size):
                    raise ValueError('invalid direct-model request')
                payload = stream.read(byte_count)
                if len(payload) != byte_count:
                    raise EOFError('truncated model-grid payload')
                read_done = time.perf_counter_ns()
                grid = np.frombuffer(payload, dtype=np.uint8).reshape(size, size)
                goal = request['model_goal']
                if (not isinstance(goal, list) or len(goal) != 2 or
                        any(isinstance(v, bool) or not isinstance(v, int) for v in goal) or
                        not all(0 <= v < size for v in goal)):
                    raise ValueError('invalid model goal')
                prepared = time.perf_counter_ns()

                factors = None
                error = model_error
                inference_begin = prepared
                model_timings = {}
                cache_hit = False
                if model is not None:
                    try:
                        validation = request.get('output_validation')
                        if validation:
                            if validation not in ('torch', 'numpy'):
                                raise ValueError('output_validation must be torch or numpy')
                            model.output_validation = validation
                        key = (payload, tuple(goal), model.output_validation)
                        cache_hit = cache_size > 0 and key in cache
                        if cache_hit:
                            factors = cache[key]
                            cache.move_to_end(key)
                        elif stage_timing:
                            factors, model_timings = model.predict_timed(grid, goal)
                        else:
                            factors = model.predict(grid, goal)
                        if not cache_hit and cache_size > 0:
                            cache[key] = factors.copy()
                            while len(cache) > cache_size:
                                cache.popitem(last=False)
                    except Exception as exc:
                        error = f'{type(exc).__name__}: {exc}'
                        if not config['enable_fallback']:
                            raise
                inference_end = time.perf_counter_ns()
                if factors is not None:
                    factors = np.asarray(factors)
                    if factors.shape != grid.shape or not np.issubdtype(factors.dtype, np.number):
                        raise ValueError('invalid correction-factor map shape or dtype')
                    finite_count = int(np.isfinite(factors).sum())
                    if finite_count == 0:
                        raise ValueError('correction-factor map has no finite values')
                    mode = 'upath' if finite_count == factors.size else 'upath_partial_fallback'
                    factor_bytes = np.ascontiguousarray(factors, dtype='<f4').tobytes()
                else:
                    mode = 'octile_fallback'
                    factor_bytes = b''
                postprocessed = time.perf_counter_ns()
                metrics = {
                    'inference_time_ms': (inference_end - inference_begin) / 1_000_000.0,
                    'inference_error': error,
                    'model_execution_mode': metadata.get('execution_mode', 'unavailable'),
                    'model_output_validation': model.output_validation if model is not None else None,
                    'heuristic_mode': mode,
                    'heuristic_fallbacks': 0,
                    'heuristic_clamps': 0,
                    'factor_cache_hit': cache_hit,
                    'factor_cache_entries': len(cache),
                    'model_input_obstacle_sha256': hashlib.sha256(payload).hexdigest(),
                    'model_input_goal': goal,
                }
                if stage_timing:
                    metrics.update(model_timings)
                    metrics.update({
                        'worker_json_parse_time_ms': (parsed - processing_begin) / 1_000_000.0,
                        'worker_binary_read_time_ms': (read_done - parsed) / 1_000_000.0,
                        'worker_data_prep_time_ms': (prepared - read_done) / 1_000_000.0,
                        'worker_inference_prep_time_ms':
                            (inference_end - inference_begin) / 1_000_000.0,
                        'worker_core_search_time_ms': 0.0,
                        'worker_postprocess_time_ms':
                            (postprocessed - inference_end) / 1_000_000.0,
                        'worker_processing_time_ms':
                            (postprocessed - processing_begin) / 1_000_000.0,
                    })
                send({
                    'inference_only': True, 'metrics': metrics,
                    'factor_encoding': 'raw-f32le',
                    'factor_bytes': len(factor_bytes),
                    'transform': request['transform'],
                }, factor_bytes)
            except Exception as exc:
                send({'error': f'{type(exc).__name__}: {exc}'})
    finally:
        stream.close()
        sock.close()


if __name__ == '__main__':
    main()
