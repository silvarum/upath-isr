#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
image="${UPATH_ROS_IMAGE:-upath-nav2:jazzy}"
docker build --build-arg "TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cpu}" \
  -t "$image" -f "$root/visualization/Dockerfile" "$root/.."
docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$root/..,dst=$(dirname "$root")" \
  -e HOME=/tmp -e EXPERIMENT_DIR="$root" --workdir "$root/ros_ws" "$image" \
  bash -c 'set -eo pipefail
    source /opt/ros/jazzy/setup.bash
    python3 -c "from gz.msgs10.marker_pb2 import Marker; from gz.transport13 import Node"
    colcon build --packages-select upath_nav2_planner navfn_timing --cmake-args -DCMAKE_BUILD_TYPE=Release'
