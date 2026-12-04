# UPath

Code for **Learning to Search Less: Efficient Global Path Planning for Mobile Robots**, by Aleksandr Ananikian, Daniil Drozdov, and Konstantin Yakovlev.

UPath learns correction factors for the octile-distance heuristic from an occupancy grid and a goal. In the Universal Pathfinding (UPF) benchmark, A* uses the corrected heuristic with a multiplier of `1 + fraction of free cells`. In the ROS 2 experiment, a Nav2 plugin combines CPU inference on a 64 × 64 grid with C++ search on the full-resolution costmap.

| Directory | Contents |
| --- | --- |
| [`UPath/`](UPath/) | Grid benchmark, dataset generation, training, and pretrained checkpoints |
| [`ros_experiment/`](ros_experiment/) | Nav2 plugins, Gazebo scenarios, recording, and latency analysis |

## Evaluate on the released UPF test sets

Use Python 3.11. The requirements support a CPU run. For CUDA 12.8 on Linux, first install PyTorch with `python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128`, then install the remaining requirements.

```bash
cd UPath
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash dataset_functions/downloads/download_upf.sh 64
python evaluate.py --size 64 --limit 64
```

The smoke run uses the first 64 tasks. The archives contain 20,000 tasks per resolution. Each task has a binary occupancy grid and one-hot start and goal masks. For the main A*, Weighted A*, and UPath comparisons, run from `UPath/`:

```bash
python evaluate.py --size 64 --weights 2 5 100 --batch-size 40 --output results/upf-64.npz
bash dataset_functions/downloads/download_upf.sh 128
python evaluate.py --size 128 --weights 2 3 5 100 --batch-size 40 --output results/upf-128.npz
```

Add `--device cuda:0` for GPU inference. Change `--batch-size` to compare inference throughput. Searches still run serially on the CPU. The output shows optimal-path frequency and per-task cost and expansion ratios against A*. The NPZ stores cost, expansion count, and search seconds for each task and method, plus total UPath inference time including device transfers. The published timings were measured on an AMD EPYC 7742 and NVIDIA A100, with separately archived GPU inference runs.

The default checkpoints use Beta-Figures at their native resolutions. To run the multiplier ablation on the same weights, repeat an evaluation with `--multiplier 1` or `--multiplier 1.4`. For the earlier Beta-only models, use `--checkpoint weights/UPath_woFig_64x64` or the corresponding 128 × 128 checkpoint. The other learned baselines from the paper are maintained upstream. [Neural A*](https://github.com/omron-sinicx/neural-astar), [iA*](https://github.com/sair-lab/iAstar), [TransPath](https://airi-institute.github.io/TransPath/).

## Train a model

Run from `UPath/`. The configurations use GPU 0 and log locally to `runs/`. The command below regenerates training data and a separate validation split with explicit seeds. Fresh samples and training runs can differ from the original checkpoints.

```bash
python dataset_functions/generate_dataset.py --dataset beta_figures --size 64 --split train --count 512000 --seed 42
python dataset_functions/generate_dataset.py --dataset beta_figures --size 64 --split val --count 4096 --seed 43
python train.py configs/beta_fig_64.yaml
```

For 128 × 128, pass `--size 128` and use `configs/beta_fig_128.yaml`. The 512,000-task training split occupies approximately 14 GiB at 64 × 64 or 55 GiB at 128 × 128. For a small run, use lower split counts and reduce the configuration's batch size and epoch count. For CPU training, set `accelerator: cpu` and `devices: 1` in a copy of the configuration. Newly trained weights are saved under `weights/beta_fig_*`.

To generate new UPF-style samples, first run `bash dataset_functions/downloads/download_utils.sh` to retrieve the source map assets, then use `--dataset upf --split test` with a count divisible by ten. Use the released test archives for comparisons with the paper.

## Run the City and Indoor navigation experiments

![City scenario showing UPath navigation in Gazebo and the LiDAR map in RViz](media/city-preview.gif)

[City · full-resolution MP4](media/city.mp4)

![Indoor scenario showing UPath navigation in Gazebo and the LiDAR map in RViz](media/indoor-preview.gif)

[Indoor · full-resolution MP4](media/indoor.mp4)

Use Linux with Docker and an X11 session. Gazebo Harmonic and RViz run inside the ROS 2 Jazzy container with software rendering. The two selected UPF tasks are bundled, so this part can run independently of the full UPF archive.

From the repository root:

```bash
ros_experiment/scripts/build_visualization.sh
ros_experiment/scripts/start_visualization.sh upf split upath cpu
```

The launcher prints the output directory. It saves the generated world, configuration, ROS logs, planning timings, navigation outcome, and paired Gazebo/RViz video for each map. To close the demo, run `ros_experiment/scripts/stop_visualization.sh`.

For the five independent repetitions used in the paper, activate the Python environment from the grid benchmark and run from the repository root:

```bash
python ros_experiment/scripts/repeat_visualization.py --device cpu --repeats 5
```

The output under `ros_experiment/artifacts/benchmark/` includes the run manifest, raw timings, and summaries. The report computes latency quantiles with equal weight per run. It preserves all calls in `calls.csv` and reports the journal table after excluding only calls identified as synchronous model-worker restarts. Nav2 goal completion is reported from the action result. The original paper's raw navigation logs were absent from the source branches.

City and Indoor use zero-based UPF task indices **10615** and **12735**, respectively. Each cell represents 0.25 m in Gazebo. Both worlds span 16 × 16 m and use a 320 × 320 lidar-built grid at 0.05 m resolution. The controller runs at 20 Hz and the tree requests a new global plan at 5 Hz in simulation time. The CPU model uses frozen TorchScript, FP32, one PyTorch thread, five warm-up passes, and a 16-entry correction-factor cache. The [selection manifest](ros_experiment/visualization/tasks/selection.json) records both seeds and map checksums. To repeat task selection from the full 64 × 64 dataset, run `python ros_experiment/visualization/select_upf_tasks.py`.

## Verify the code without Gazebo

With the Python environment active, run from the repository root:

```bash
python -m unittest discover -s ros_experiment/tests
python -m unittest discover -s ros_experiment/visualization
```

The CPU tests cover checkpoint integrity, eager and TorchScript inference, the model-worker protocol, costmap handling, UPF world geometry, and the navigation reporting code. GPU tests require CUDA.

## Source and attribution

The grid implementation and checkpoints come from [UPath at `e82066d`](https://github.com/DrozdovDan/UPath/tree/e82066d38a13db97ba0993769794becacfe7237d). The navigation code comes from the ROS experiment's `perf/numpy-output-validation-asus` branch at `917de1c30ce88bf4fa84f5af5cac76fe79ff9a17`. The UPF map generators use source maps from [Moving AI](https://movingai.com/benchmarks/grids.html), [HouseExpo](https://github.com/TeaganLi/HouseExpo), and the [Neural A* datasets](https://github.com/omron-sinicx/neural-astar).
