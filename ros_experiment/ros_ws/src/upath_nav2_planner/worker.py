"""Private socket protocol; all inference and search live in the existing modules."""
import base64
import dataclasses
import json
import multiprocessing as mp
import os
import socket
import sys
import time


def model_main(pipe, config):
    try:
        if config.get('device', '').startswith('cuda'):
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        from upath_inference.runtime import UPathInference
        model = UPathInference(config['input_size'], device=config['device'],
                               upath_root=config['upath_root'],
                               checkpoint_path=config['model_path'] or None,
                               cpu_execution_mode=config.get('cpu_execution_mode', 'eager'),
                               output_validation=config.get('output_validation') or None)
        pipe.send({'ready': True, 'metadata': model.metadata()})
        while True:
            grid, goal = pipe.recv()
            try:
                pipe.send((True, model.predict(grid, goal)))
            except Exception as exc:
                pipe.send((False, str(exc)))
    except Exception as exc:
        pipe.send({'ready': False, 'error': f'{type(exc).__name__}: {exc}'})
    finally:
        pipe.close()


def main():
    sock = socket.socket(fileno=int(sys.argv[1]))
    stream = sock.makefile('rwb')

    def send(value):
        stream.write((json.dumps(value, allow_nan=False) + '\n').encode())
        stream.flush()

    config = json.loads(stream.readline())
    sys.path.insert(0, config['module_root'])
    import numpy as np
    from navigation import Costmap2D, CostmapPolicy, UPathAStar, validate_path
    policy = CostmapPolicy(allow_unknown=config['allow_unknown'],
                           collision_threshold=config['collision_threshold'],
                           inflation_cost_penalty=config['inflation_cost_penalty'],
                           unknown_cost_penalty=config['unknown_cost_penalty'])
    core = UPathAStar(policy=policy, max_heuristic_multiplier=config['max_heuristic_multiplier'],
                     enable_fallback=config['enable_fallback'])
    heuristic_mode = config.get('heuristic_mode', 'upath')
    stage_timing = config.get('stage_timing', True)
    if heuristic_mode not in ('upath', 'octile'):
        raise ValueError(f'unsupported heuristic_mode: {heuristic_mode}')
    parent = None
    process = None
    error = None
    metadata = {}

    def stop_model():
        if process is None:
            return
        if process.is_alive():
            process.kill()
        process.join()

    try:
        if heuristic_mode == 'upath':
            context = mp.get_context('spawn')
            parent, child = context.Pipe()
            process = context.Process(target=model_main, args=(child, config))
            process.start()
            child.close()
            if not parent.poll(config['model_load_timeout']):
                error = 'model load timeout'
            else:
                ready = parent.recv()
                error = ready.get('error')
                metadata = ready.get('metadata', {})
            if error:
                stop_model()
                if not config['enable_fallback']:
                    raise RuntimeError(error)
        send({'ready': True, 'worker_pid': os.getpid(),
              'model_pid': process.pid if process is not None else -1,
              'model_error': error, 'metadata': metadata,
              'heuristic_mode': heuristic_mode})

        def predict(grid, goal):
            nonlocal error
            if heuristic_mode != 'upath' or parent is None:
                raise RuntimeError('model inference is disabled in octile mode')
            if error:
                raise RuntimeError(error)
            try:
                parent.send((grid, goal))
                if not parent.poll(config['inference_timeout']):
                    error = 'inference timeout; model stopped until reconfigure'
                    stop_model()
                    raise TimeoutError(error)
                ok, output = parent.recv()
                if not ok:
                    raise RuntimeError(output)
                return output
            except (EOFError, BrokenPipeError) as exc:
                error = 'model process exited'
                raise RuntimeError(error) from exc

        for line in stream:
            try:
                processing_begin = time.perf_counter_ns() if stage_timing else 0
                parse_begin = processing_begin
                request = json.loads(line)
                parse_end = time.perf_counter_ns() if stage_timing else 0
                binary_begin = parse_end
                payload_size = int(request.get('model_grid_bytes', 0))
                if payload_size < 0 or payload_size > 128 * 128:
                    raise ValueError('invalid model_grid_bytes')
                payload = stream.read(payload_size) if payload_size else b''
                if len(payload) != payload_size:
                    raise EOFError('truncated model-grid payload')
                binary_end = time.perf_counter_ns() if stage_timing else 0
                prepare_begin = binary_end
                compact_input = payload_size != 0
                if compact_input:
                    model_size = int(request['model_size'])
                    if (request.get('model_grid_encoding') != 'raw-u8' or
                            model_size != config['input_size'] or
                            not request.get('inference_only', False) or
                            payload_size != model_size * model_size):
                        raise ValueError('invalid compact model-grid request')
                    grid = np.frombuffer(payload, dtype=np.uint8).reshape(model_size, model_size)
                    model_goal = request['model_goal']
                    if (not isinstance(model_goal, list) or len(model_goal) != 2 or
                            any(isinstance(value, bool) or not isinstance(value, int)
                                for value in model_goal)):
                        raise ValueError('invalid compact model goal')
                    goal = (model_goal[0], model_goal[1])
                    if not (0 <= goal[0] < model_size and 0 <= goal[1] < model_size):
                        raise ValueError('compact model goal outside grid')
                    costmap = None
                    start = None
                else:
                    grid = np.asarray(request['data'], dtype=np.uint8).reshape(request['height'], request['width'])
                    costmap = Costmap2D(grid, request['resolution'], request['origin_x'], request['origin_y'])
                    start = costmap.world_to_map(*request['start'])
                    goal = costmap.world_to_map(*request['goal'])
                prepare_end = time.perf_counter_ns() if stage_timing else 0
                worker_timings = ({
                    'worker_json_parse_time_ms': (parse_end - parse_begin) / 1_000_000.0,
                    'worker_binary_read_time_ms': (binary_end - binary_begin) / 1_000_000.0,
                    'worker_data_prep_time_ms': (prepare_end - prepare_begin) / 1_000_000.0,
                } if stage_timing else {})
                if not compact_input and (start is None or goal is None):
                    if stage_timing:
                        worker_timings['worker_core_search_time_ms'] = 0.0
                        worker_timings['worker_postprocess_time_ms'] = 0.0
                        worker_timings['worker_processing_time_ms'] = (time.perf_counter_ns() - processing_begin) / 1_000_000.0
                    send({'found': False, 'reason': 'start_outside' if start is None else 'goal_outside', 'metrics': worker_timings})
                    continue
                if request.get('inference_only', False):
                    from navigation import AStarMetrics
                    if compact_input:
                        inference_metrics = AStarMetrics()
                        inference_begin = time.perf_counter_ns() if stage_timing else 0
                        try:
                            output = np.asarray(predict(grid, goal))
                            if output.shape != grid.shape or not np.issubdtype(output.dtype, np.number):
                                raise ValueError('invalid correction-factor map shape or dtype')
                            factors = np.ascontiguousarray(output, dtype=np.float64)
                            finite_count = int(np.isfinite(factors).sum())
                            if finite_count == 0:
                                raise ValueError('correction-factor map has no finite values')
                            inference_metrics.heuristic_mode = (
                                'upath' if finite_count == factors.size else 'upath_partial_fallback')
                        except Exception as exc:
                            if not config['enable_fallback']:
                                raise
                            factors = None
                            inference_metrics.heuristic_mode = 'octile_fallback'
                            inference_metrics.inference_error = f'{type(exc).__name__}: {exc}'
                        finally:
                            inference_metrics.inference_time_ms = (
                                time.perf_counter_ns() - inference_begin) / 1_000_000.0
                        inference_end = time.perf_counter_ns() if stage_timing else 0
                        postprocess_begin = inference_end
                        response = {
                            'inference_only': True,
                            'metrics': dataclasses.asdict(inference_metrics),
                            'factors_b64': None,
                            'factor_encoding': 'base64-f64le',
                            'transform': request['transform'],
                        }
                        if factors is not None:
                            raw_factors = np.ascontiguousarray(factors, dtype='<f8')
                            response['factors_b64'] = base64.b64encode(
                                raw_factors.tobytes()).decode('ascii')
                        postprocess_end = time.perf_counter_ns() if stage_timing else 0
                        if stage_timing:
                            worker_timings.update({
                                'worker_inference_prep_time_ms':
                                    (inference_end - inference_begin) / 1_000_000.0,
                                'worker_core_search_time_ms': 0.0,
                                'worker_postprocess_time_ms':
                                    (postprocess_end - postprocess_begin) / 1_000_000.0,
                                'worker_processing_time_ms':
                                    (postprocess_end - processing_begin) / 1_000_000.0,
                            })
                            response['metrics'].update(worker_timings)
                        send(response)
                        continue
                    # Reuse the same preparation and fallback policy as Python A*.
                    collision = costmap.collision_mask(policy)
                    if collision[start[1], start[0]] or collision[goal[1], goal[0]]:
                        reason = 'start_in_collision' if collision[start[1], start[0]] else 'goal_in_collision'
                        send({'found': False, 'reason': reason, 'metrics': worker_timings})
                        continue
                    inference_metrics = AStarMetrics()
                    inference_begin = time.perf_counter_ns() if stage_timing else 0
                    prepared = core._prepare_heuristic(
                        costmap, start, goal, predict, config['input_size'], inference_metrics)
                    inference_end = time.perf_counter_ns() if stage_timing else 0
                    factors = prepared.correction_factors
                    task = prepared.task
                    postprocess_begin = inference_end
                    response = {'inference_only': True, 'metrics': dataclasses.asdict(inference_metrics),
                                'factors_b64': None, 'factor_encoding': 'base64-f64le',
                                'transform': None}
                    if factors is not None:
                        raw_factors = np.ascontiguousarray(factors, dtype='<f8')
                        response['factors_b64'] = base64.b64encode(raw_factors.tobytes()).decode('ascii')
                        response['transform'] = dataclasses.asdict(task.transform)
                    postprocess_end = time.perf_counter_ns() if stage_timing else 0
                    if stage_timing:
                        worker_timings.update({
                            'worker_inference_prep_time_ms': (inference_end - inference_begin) / 1_000_000.0,
                            'worker_core_search_time_ms': 0.0,
                            'worker_postprocess_time_ms': (postprocess_end - postprocess_begin) / 1_000_000.0,
                            'worker_processing_time_ms': (postprocess_end - processing_begin) / 1_000_000.0,
                        })
                        response['metrics'].update(worker_timings)
                    send(response)
                    continue
                provider = predict if heuristic_mode == 'upath' else None
                search_begin = time.perf_counter_ns() if stage_timing else 0
                result = core.search(costmap, start, goal, correction_factor_provider=provider,
                                     model_size=config['input_size'])
                search_end = time.perf_counter_ns() if stage_timing else 0
                postprocess_begin = search_end
                if result.found and not validate_path(costmap, result.path, policy):
                    raise RuntimeError('planner core returned an invalid path')
                response = {'found': result.found, 'reason': result.reason,
                            'path': result.path_world(costmap), 'metrics': dataclasses.asdict(result.metrics)}
                postprocess_end = time.perf_counter_ns() if stage_timing else 0
                if stage_timing:
                    worker_timings.update({
                        'worker_core_search_time_ms': (search_end - search_begin) / 1_000_000.0,
                        'worker_postprocess_time_ms': (postprocess_end - postprocess_begin) / 1_000_000.0,
                        'worker_processing_time_ms': (postprocess_end - processing_begin) / 1_000_000.0,
                    })
                    response['metrics'].update(worker_timings)
                send(response)
            except Exception as exc:
                send({'error': f'{type(exc).__name__}: {exc}'})
    except Exception as exc:
        send({'error': f'{type(exc).__name__}: {exc}'})
    finally:
        stop_model()
        if parent is not None:
            parent.close()
        stream.close()
        sock.close()


if __name__ == '__main__':
    main()
