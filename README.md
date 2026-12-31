# GenZ-Loc (`semantic-map` branch)

ROS 2 LiDAR-Inertial Odometry, C++17 Global Relocalization (**GenZ-LIO + InLiER + small_gicp**), and **3D Semantic Traversability Point-Cloud Mapping** (**GenZ-LIO + SemMap**).

[![ROS 2](https://img.shields.io/badge/ROS%202-Humble-blue)](https://docs.ros.org/en/humble/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-orange)](ros2_ws/src/genz_relocalization)
[![License](https://img.shields.io/badge/License-Apache%202.0%20%2F%20GPL%202.0%20%2F%20RAI-green)](LICENSE)

> **Branches**
> - [`main`](https://github.com/Guoc0529/genz-loc/tree/main): Pure LiDAR-Inertial mapping & C++17 global relocalization (`genz-lio` + `genz_relocalization`).
> - `semantic-map` *(this branch)*: Extends `main` with RGB-to-LiDAR 3D semantic traversability fusion (`genz_semantic_map`, `sem_map` submodule, Docker integration, and offline evaluation tools).

---

## Repository Structure

```text
genz-loc/
├── LICENSE
├── README.md
├── .gitmodules
└── ros2_ws/
    ├── README.md                    # One-container Docker quick start & topic contract
    ├── INTEGRATION_FEASIBILITY.md   # Architecture & coordinate-frame integration notes
    ├── docker/                      # Single-container GPU setup (GenZ-LIO + SemMap)
    ├── semantic_maps/               # Output directory & sample visualizations
    ├── tools/                       # Offline bag conversion & semantic mapping scripts
    └── src/
        ├── genz-lio/                # LiDAR-Inertial Odometry (GPL-2.0)
        ├── genz_relocalization/     # C++17 global relocalization & keyframe DB (Apache-2.0)
        ├── genz_semantic_map/       # 3D semantic point-cloud fusion bridge (Apache-2.0)
        └── sem_map/                 # Git submodule: rai-opensource/sem_map (RAI research license)
```

---

## Getting Started (3D Semantic Mapping)

### 1. Clone with submodules

```bash
git clone -b semantic-map --recursive https://github.com/Guoc0529/genz-loc.git
cd genz-loc/ros2_ws
```

If already cloned without `--recursive`:

```bash
git submodule update --init --recursive
```

### 2. Build & run in Docker (recommended for SemMap + CUDA/TensorRT)

1. Copy the GenZ-LIO robot profile into `sem_map` (also automated by `docker/setup_workspace.sh`):
   ```bash
   cp src/genz_semantic_map/config/sem_map_genz_lio.yaml src/sem_map/config/robots/genz_lio.yaml
   ```
2. Build the base SemMap image and integration container, download SemMap ONNX models (`src/sem_map/scripts/artifacts/download.sh`), and launch `semantic_mapping.launch.py`.

See [`ros2_ws/README.md`](ros2_ws/README.md) and [`ros2_ws/src/genz_semantic_map/README.md`](ros2_ws/src/genz_semantic_map/README.md) for the complete step-by-step workflow and topic/TF contract.

### 3. Global Relocalization (same as `main`)

See [`ros2_ws/src/genz_relocalization/README.md`](ros2_ws/src/genz_relocalization/README.md) for standalone C++17 mapping, global relocalization, unit tests, and local benchmarks.

---

## Licenses & Acknowledgements

- **`genz_relocalization` & `genz_semantic_map`**: [Apache-2.0](LICENSE).
- **`genz-lio`**: Upstream [cocel-postech/genz-lio](https://github.com/cocel-postech/genz-lio), [GPL-2.0](ros2_ws/src/genz-lio/LICENSE).
- **`sem_map` (submodule)**: Upstream [rai-opensource/sem_map](https://github.com/rai-opensource/sem_map), under the RAI non-commercial research license; DINOv3 weights are subject to their separate upstream license terms. All cross-package communication uses ROS 2 topics/TF only.
