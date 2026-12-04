#!/usr/bin/env bash
set -euo pipefail
name=upath-gazebo-visualization
if docker container inspect "$name" >/dev/null 2>&1; then
  docker stop --timeout 30 "$name" >/dev/null
  docker rm "$name" >/dev/null
fi
