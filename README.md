# GenZ-Loc

ROS 2 (C++17) LiDAR-Inertial Odometry and Global Relocalization system built on **GenZ-LIO**, **InLiER**, and **small_gicp**.

[![ROS 2](https://img.shields.io/badge/ROS%202-Humble-blue)](https://docs.ros.org/en/humble/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-orange)](ros2_ws/src/genz_relocalization)
[![License](https://img.shields.io/badge/License-Apache%202.0%20%2F%20GPL%202.0-green)](LICENSE)

> **Branches**
> - `main` *(this branch)*: LiDAR-Inertial mapping & C++17 global relocalization (`genz-lio` + `genz_relocalization`).
> - [`semantic-map`](https://github.com/Guoc0529/genz-loc/tree/semantic-map): Adds 3D semantic traversability point-cloud mapping (`genz_semantic_map` + `sem_map` + Docker setup).

---

## Demo

Cross-session real-vehicle global relocalization and automatic lost-localization recovery (18 days between mapping and testing, 227 prior keyframes, 4-LiDAR fusion, 180° reverse return, with two live fault injections & automatic multi-frame recoveries):

<p align="center">
  <a href="https://github.com/Guoc0529/genz-loc/raw/main/assets/localization_recovery_demo.mp4" title="Download full HD MP4 demo">
    <img src="assets/localization_recovery_demo.webp" width="960" alt="GenZ-Loc real-vehicle relocalization and lost-localization recovery demo" />
  </a>
  <br />
  <sub>Inline animated preview (46.6s) · <a href="https://github.com/Guoc0529/genz-loc/raw/main/assets/localization_recovery_demo.mp4">Download full HD MP4 (720p, 20 fps)</a></sub>
</p>

---

## Features

- **Unified Mapping & Global Relocalization (`mode: "slam"` / `"localization"`)**:
  - Builds portable keyframe databases (`manifest.json` + `keyframes/*.npz`) directly from GenZ-LIO odometry and body-frame scans with gravity-aligned world TF support.
  - Performs fast global place recognition and 6-DoF relocalization from cold start using native C++17 **InLiER** (MINT retrieval → BEAM ranking → geometric verification) followed by **small_gicp** metric refinement (`GICP` / `VGICP` / `ICP` / `PLANE_ICP`).
- **Multi-Stage Accuracy & Runtime Speed**:
  - Optional 2-stage fine GICP refinement (`fine_gicp_downsample_m`) and LRU target cache (`gicp_cache_size`) with configurable OpenMP thread cap (`query_threads`).
  - Optional spatial NMS (`candidate_nms_radius_m`) across candidate keyframes before GICP.
- **Robust Cold-Start & Recovery**:
  - Motion-compensated multi-frame initial pose confirmation (`confirm_initial_pose`) with rival ambiguity rejection and conflict cooldown for repetitive/symmetric environments.
  - Online localization health monitoring (`recovery_enable`) with automatic lost-pose detection and confirmed recovery.
  - Periodic global re-anchoring (`reanchor_enable`) and continuous local nearest-keyframe tracking (`local_reanchor_enable`).
  - Manual/dispatcher interfaces via `/relocalization/reset` (`std_srvs/srv/Trigger`) and RViz 2D Pose Estimate (`/initialpose`) with GICP refinement.

---

## Repository Structure

```text
genz-loc/
├── LICENSE
├── README.md
├── assets/
│   ├── localization_recovery_demo.webp  # Animated README preview
│   └── localization_recovery_demo.mp4   # Full 720p demo video
└── ros2_ws/
    └── src/
        ├── genz-lio/              # LiDAR-Inertial Odometry (upstream GPL-2.0)
        └── genz_relocalization/   # C++17 global relocalization & keyframe DB (Apache-2.0)
```

For detailed node parameters, tuning, and local benchmarks, see [`ros2_ws/src/genz_relocalization/README.md`](ros2_ws/src/genz_relocalization/README.md).

---

## Build & Test (ROS 2 Humble)

### 1. Install system dependencies

```bash
source /opt/ros/humble/setup.bash
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake libeigen3-dev libboost-all-dev libyaml-cpp-dev \
  libzip-dev nlohmann-json3-dev \
  ros-humble-pcl-ros ros-humble-pcl-conversions ros-humble-rviz2
```

### 2. Build the workspace

```bash
cd ros2_ws
colcon build --packages-up-to genz_relocalization --symlink-install \
  --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

> **Dependencies fetched by CMake**: On first configure, `genz_relocalization` automatically fetches and verifies pinned versions of `InLiER`, `nanoflann`, `small_gicp`, and `libnpy` (see [`cmake/dependencies.cmake`](ros2_ws/src/genz_relocalization/cmake/dependencies.cmake)). For offline builds, pass `-DFETCHCONTENT_SOURCE_DIR_<NAME>=/path/to/src` via `--cmake-args`.

### 3. Run unit tests

```bash
cd ros2_ws
colcon test --packages-select genz_relocalization
colcon test-result --verbose
```

---

## Quick Start

Edit `database_path` and `mode` in [`ros2_ws/src/genz_relocalization/config/system.yaml`](ros2_ws/src/genz_relocalization/config/system.yaml):

1. **Mapping (build keyframe database)** — set `mode: "slam"` (ensure GenZ-LIO has `scan_bodyframe_pub_en: true` and `world_tf_en: true`):
   ```bash
   ros2 launch genz_relocalization genz_relocalization.launch.py \
     system_config:="$PWD/src/genz_relocalization/config/system.yaml" \
     genz_config:=default/velodyne.yaml
   ```
2. **Global Relocalization** — set `mode: "localization"` pointing to the built database and launch the same command (pass `relocalization_rviz:=false` for headless mode):
   ```bash
   ros2 launch genz_relocalization genz_relocalization.launch.py \
     system_config:="$PWD/src/genz_relocalization/config/system.yaml" \
     genz_config:=default/velodyne.yaml
   ```
3. **Standalone relocalization node** (when `/Odometry` and `/cloud_registered_body` are already provided):
   ```bash
   ros2 run genz_relocalization relocalization_node --ros-args \
     --params-file "$PWD/src/genz_relocalization/config/system.yaml"
   ```

---

## ROS 2 Interfaces

| Direction | Topic / Service / TF | Type | Description |
| :--- | :--- | :--- | :--- |
| Input | `/Odometry` | `nav_msgs/msg/Odometry` | LiDAR-inertial odometry (`camera_init -> body`) |
| Input | `/cloud_registered_body` | `sensor_msgs/msg/PointCloud2` | Deskewed body-frame LiDAR scan |
| Input | `/initialpose` | `geometry_msgs/msg/PoseWithCovarianceStamped` | Optional manual pose hint refined with GICP |
| Output | `map -> camera_init` | TF2 | Global localization transform |
| Output | `/relocalization/global_pose` | `geometry_msgs/msg/PoseStamped` | Global pose in `map` frame |
| Output | `/relocalization/global_path` | `nav_msgs/msg/Path` | Global trajectory in `map` frame |
| Output | `/relocalization/localized` | `std_msgs/msg/Bool` | Current localization state |
| Output | `/relocalization/status` | `std_msgs/msg/String` | Detailed status / diagnostics |
| Service | `/relocalization/reset` | `std_srvs/srv/Trigger` | Clear localization state and trigger re-localization |

---

## Local Benchmark

Synthetic benchmark (12 scenes, 60 keyframes, 40,400 pts/frame, 144 queries, 5 GICP candidates) on Intel i7-14700KF (GCC 12, Release, `OMP_NUM_THREADS=4`):

| Metric | Latency (ms) |
| :--- | ---: |
| Map load & index build (median) | 34.70 |
| First query per scene (median) | 63.05 |
| Subsequent queries in scene (median) | 34.70 |
| All queries (median / P95) | 34.85 / 64.49 |

Run it yourself after building:
```bash
cmake --build build/genz_relocalization --target benchmark_localization
OMP_NUM_THREADS=4 build/genz_relocalization/benchmark_localization 4 8
```

---

## Licenses & Acknowledgements

- **`genz_relocalization`**: Licensed under [Apache-2.0](LICENSE).
- **`genz-lio`**: Upstream [cocel-postech/genz-lio](https://github.com/cocel-postech/genz-lio), licensed under [GPL-2.0](ros2_ws/src/genz-lio/LICENSE).
- Built with [InLiER](https://github.com/LTU-RAI/InLiER), [small_gicp](https://github.com/koide3/small_gicp), [nanoflann](https://github.com/jlblancoc/nanoflann), and [libnpy](https://github.com/llohse/libnpy).
