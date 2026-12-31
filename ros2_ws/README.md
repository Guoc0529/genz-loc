# genz-loc ROS 2 workspace (GenZ-LIO + SemMap)

```
ros2_ws/
├── src/
│   ├── genz-lio/              # LiDAR-inertial odometry (GPL-2.0)
│   ├── genz_relocalization/   # InLiER relocalization manager (SLAM/localization)
│   ├── sem_map/               # DINOv3 per-pixel traversability + 2.5D GridMap
│   └── genz_semantic_map/     # NEW: 3D semantic point-cloud fusion bridge
├── docker/                    # one-container integration
└── INTEGRATION_FEASIBILITY.md
```

## C++ relocalization

See the [Humble build and launch instructions](src/genz_relocalization/README.md)
for standalone localization or keyframe mapping with GenZ-LIO. The C++ node
reads and writes the original JSON and NPZ databases.

## Chosen direction

- Semantic target: **terrain traversability** (SemMap native model).
- Output: **3D semantic point cloud** (`PCD`/`PLY`), built by `genz_semantic_map`.
- Camera: RGB + CameraInfo + LiDAR–camera extrinsics available.
- Runtime: **all nodes in one container** based on the SemMap image.

## One-container quick start

```bash
# 1) Build the SemMap base image once (30-60 min, downloads CUDA/TensorRT)
cd src/sem_map
docker compose --profile desktop build

# 2) Build the integration image and start the container
cd ../..
xhost +local:docker
docker compose -f docker/docker-compose.yaml build
docker compose -f docker/docker-compose.yaml up -d
docker compose -f docker/docker-compose.yaml exec genz_sem_map bash

# 3) Inside the container
./docker/setup_workspace.sh
source install/setup.bash

# 4) Download SemMap models once (inside src/sem_map)
cd src/sem_map && scripts/artifacts/download.sh && cd ../..

# 5) Run (start your camera driver too)
ros2 launch genz_semantic_map semantic_mapping.launch.py \
    genz_config:=default/velodyne.yaml \
    lidar_topic:=/points_raw imu_topic:=/imu/data \
    image_topic:=/camera/color/image_raw \
    camera_info_topic:=/camera/color/camera_info \
    image_width:=1280 image_height:=720 \
    output_dir:=/data/semantic_maps
```

Save the map:

```bash
ros2 service call /genz_semantic_map/save_map std_srvs/srv/Trigger
# -> /data/semantic_maps/semantic_map.pcd / .ply
```

## Frames / topics contract

| Signal | Frame / topic |
|---|---|
| GenZ odom | `/Odometry`, frame `camera_init`, child `body` |
| GenZ world cloud | `/cloud_registered` (camera_init) |
| GenZ body cloud | `/cloud_registered_body` |
| Gravity TF | static `world <- camera_init` (`world_tf_en: true`) |
| SemMap pose | `/Odometry` (`pose_is_odometry: true`), `world_frame:=camera_init` |
| SemMap semantics | `/sem_map/traversability` (mono16, /65535) |
| Bridge output | `/semantic_map/cloud` in `world` (intensity + rgb) |

> SemMap assumes the pose is already in `world_frame`, so its `world_frame` is
> `camera_init` to match `/Odometry`. The bridge re-expresses points into the
> gravity frame `world` via TF before accumulating.

## Notes / caveats

- SemMap's default `seg_layer` is trained for trails/snow. For indoor or other
  terrain, retrain the decoder and put a matching `config/seg_layers/*.yaml`.
- The bridge needs a valid TF chain `camera_optical <- camera_init` at the cloud
  stamp. Add a static `body -> camera` extrinsics transform before running.
- The 2.5D `/sem_map/grid_map` is still available for RViz checks; the 3D cloud
  is the map product this workspace adds.
- Licences: GenZ-LIO GPL-2.0, SemMap RAI research licence (non-commercial),
  DINOv3 weights have their own terms. Cross-process topic use only.
