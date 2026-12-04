FROM ros:jazzy-ros-base

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ffmpeg fonts-dejavu-core libegl-mesa0 libgl1-mesa-dri \
    libx11-6 libxcb-cursor0 nlohmann-json3-dev python3-colcon-common-extensions \
    python3-numpy python3-pil python3-protobuf python3-venv python3-yaml \
    ros-jazzy-ament-cmake-gtest ros-jazzy-nav2-bringup ros-jazzy-navigation2 \
    ros-jazzy-nav2-minimal-tb3-sim ros-jazzy-ros-gz ros-jazzy-rviz2 \
    ros-jazzy-gz-msgs-vendor ros-jazzy-gz-transport-vendor \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/upath-model \
    && /opt/upath-model/bin/pip install --no-cache-dir --index-url "$TORCH_INDEX" 'torch==2.9.1' \
    && /opt/upath-model/bin/pip install --no-cache-dir 'numpy==2.2.6' 'einops==0.8.1'

ENV UPATH_PYTHON=/opt/upath-model/bin/python
