#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
scenario="${1:-all}"
mode="${2:-split}"
planner="${3:-upath}"
device="${4:-cpu}"
case "$planner" in
  upath) planner_id=UPath;;
  navfn) planner_id=GridBased;;
  *) echo 'Planner: upath|navfn' >&2; exit 2;;
esac
case "$device" in cpu|cuda:0) ;; *) echo 'Inference device: cpu|cuda:0' >&2; exit 2;; esac
gpu_args=()
visible_devices=-1
if [[ "$planner" == upath && "$device" == cuda:0 ]]; then
  gpu_args=(--gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
  visible_devices=0
elif [[ "$planner" == navfn ]]; then
  device=cpu
fi
case "$mode" in split|gazebo) ;; *) echo 'View mode: split|gazebo' >&2; exit 2;; esac
case "$scenario" in
  all) scenarios='open narrow topology baseline';;
  upf) scenarios='upf_city upf_indoor';;
  open|narrow|topology|baseline|upf_city|upf_indoor) scenarios="$scenario";;
  *) echo 'Usage: start_visualization.sh [all|upf|open|narrow|topology|baseline|upf_city|upf_indoor] [split|gazebo] [upath|navfn] [cuda:0|cpu]' >&2; exit 2;;
esac
name=upath-gazebo-visualization
if docker container inspect "$name" >/dev/null 2>&1; then
  echo 'Visualization already exists; use scripts/stop_visualization.sh first.' >&2
  exit 2
fi
if [[ -z "${DISPLAY:-}" ]]; then
  echo 'DISPLAY is required for the Gazebo window.' >&2; exit 2
fi
image="${UPATH_ROS_IMAGE:-upath-nav2:jazzy}"
if ! docker image inspect "$image" >/dev/null 2>&1 || [[ ! -f "$root/ros_ws/install/setup.bash" ]]; then
  echo 'Run ros_experiment/scripts/build_visualization.sh first.' >&2
  exit 2
fi
run="$(date -u +%Y%m%dT%H%M%SZ)-$$-$planner"
out="$root/artifacts/visualization/runs/$run"
mkdir -p "$out"
ln -sfn "runs/$run" "$root/artifacts/visualization/latest"
ln -sfn "runs/$run" "$root/artifacts/visualization/latest-$planner"
xauth_args=()
xauth_file="${XAUTHORITY:-$HOME/.Xauthority}"
if [[ -f "$xauth_file" ]]; then
  xauth_args=(-e XAUTHORITY=/tmp/visualization.xauth --mount "type=bind,src=$xauth_file,dst=/tmp/visualization.xauth,readonly")
fi
docker run --detach --init --name "$name" --network host \
  "${gpu_args[@]}" \
  --user "$(id -u):$(id -g)" --memory 6g --shm-size 1g \
  -e DISPLAY -e QT_QPA_PLATFORM=xcb -e QT_X11_NO_MITSHM=1 \
  -e HOME=/tmp/visualization-home -e XDG_RUNTIME_DIR=/tmp/visualization-runtime \
  -e ROS_DOMAIN_ID=78 -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -e GZ_IP=127.0.0.1 \
  -e LIBGL_ALWAYS_SOFTWARE=1 -e GALLIUM_DRIVER=llvmpipe -e EGL_PLATFORM=surfaceless \
  -e LP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 \
  -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  -e CUDA_VISIBLE_DEVICES="$visible_devices" \
  -e EXPERIMENT_DIR="$root" -e UPATH_ROOT="$root/../UPath" \
  -e VISUALIZATION_DIR="$out" -e VISUALIZATION_SCENARIOS="$scenarios" \
  -e VISUALIZATION_MODE="$mode" \
  -e VISUALIZATION_PLANNER="$planner_id" \
  -e VISUALIZATION_DEVICE="$device" \
  -e VISUALIZATION_STAY_LIVE="${VISUALIZATION_STAY_LIVE:-true}" \
  -e VISUALIZATION_KEEP_INTERMEDIATES="${VISUALIZATION_KEEP_INTERMEDIATES:-false}" \
  -e VISUALIZATION_SPEED="${VISUALIZATION_SPEED:-2}" \
  -e VISUALIZATION_CAPTURE_FPS="${VISUALIZATION_CAPTURE_FPS:-12}" \
  -e VISUALIZATION_GIF_FPS="${VISUALIZATION_GIF_FPS:-20}" \
  -e NAV2_COMPOSITION=False -e BASELINE_AUTOSTART=False -e ENABLE_FOXGLOVE=False -e PYTHONDONTWRITEBYTECODE=1 \
  -e BASELINE_LIDAR_MAPPING=True \
  --mount "type=bind,src=$root/..,dst=$(dirname "$root")" \
  --mount type=bind,src=/tmp/.X11-unix,dst=/tmp/.X11-unix,readonly \
  "${xauth_args[@]}" --entrypoint /bin/bash "$image" -c '
    set -e
    mkdir -p "$HOME" "$XDG_RUNTIME_DIR"
    chmod 700 "$XDG_RUNTIME_DIR"
    source /opt/ros/jazzy/setup.bash
    source "$EXPERIMENT_DIR/ros_ws/install/setup.bash"
    exec python3 "$EXPERIMENT_DIR/visualization/supervisor.py"'
echo "Artifacts: $out"
echo "Gazebo maps: $scenarios; live view: ${VISUALIZATION_STAY_LIVE:-true}."
echo "Recording mode: $mode. Paired GIF: <map>/gazebo_ros.gif"
echo "Planner: $planner_id ($planner)"
echo "Inference device: $device"
