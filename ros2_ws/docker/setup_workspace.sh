#!/usr/bin/env bash
# Build every package in the workspace inside the integration container.
set -euo pipefail

source /opt/ros/humble/setup.bash
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"

cd /genz_ws
if [ -f src/genz_semantic_map/config/sem_map_genz_lio.yaml ] && [ -d src/sem_map/config/robots ]; then
  cp src/genz_semantic_map/config/sem_map_genz_lio.yaml src/sem_map/config/robots/genz_lio.yaml
fi
colcon build \
  --merge-install \
  --symlink-install \
  --cmake-args -DCMAKE_BUILD_TYPE=Release \
  --event-handlers desktop_notification-

# shellcheck disable=SC1091
source install/setup.bash
echo "Workspace built. Run: source install/setup.bash"
