# genz_semantic_map

Projects SemMap per-pixel **traversability** onto GenZ-LIO's world-frame point
cloud and accumulates a voxelised **3D semantic point cloud** (PCD/PLY).

```
image ─▶ SemMap ─▶ /sem_map/traversability (mono16)
                          │
/cloud_registered ────────┼──▶ project to camera ─▶ sample trav ─▶ voxel map
/cloud_registered_body    │                                       │
/odometry + TF ───────────┘                                       ▼
                                        /semantic_map/cloud  +  PCD/PLY
```

## Topics

| Direction | Topic | Type |
|---|---|---|
| in | `/cloud_registered` | `sensor_msgs/PointCloud2` (world/odom frame) |
| in | `/sem_map/traversability` | `sensor_msgs/Image` mono16 |
| in | `/camera/color/camera_info` | `sensor_msgs/CameraInfo` |
| in | TF (`camera_optical <- cloud frame`) | |
| out | `/semantic_map/cloud` | `PointCloud2` (x,y,z,intensity,rgb) |
| srv | `~/save_map`, `~/reset_map` | `std_srvs/Trigger` |

`intensity` = traversability in `[0, 1]`; `rgb` = red→green colour ramp.

## Save

```bash
ros2 service call /genz_semantic_map/save_map std_srvs/srv/Trigger
```

Writes `semantic_map.pcd` and `semantic_map.ply` to `output_dir`
(default `/data/semantic_maps`). Also saved on shutdown if `save_on_shutdown`.

## Run

```bash
ros2 launch genz_semantic_map semantic_mapping.launch.py \
    genz_config:=default/velodyne.yaml \
    lidar_topic:=/points_raw imu_topic:=/imu/data \
    image_topic:=/camera/color/image_raw \
    camera_info_topic:=/camera/color/camera_info \
    image_width:=1280 image_height:=720 \
    output_dir:=/data/semantic_maps
```

Start the camera driver separately. GenZ-LIO must publish the static TF
`world <- camera_init` (`world_tf_en: true` in its config) and `camera_init -> body`.

## Real-data validation (Snail / GeoRIO)

`test/real_snail_check.py` validates the bridge on the real `data1_ros2` bag —
no synthetic inputs:

1. parses sensor extrinsics from `1213/data1 (1).zip` → `tf_static.launch`;
2. reads the ZED2i left image, CameraInfo and Hesai Pandar XT-32 cloud from the bag;
3. runs the real DINOv3 backbone + `trail_v4` decoder ONNX on the real image to get
   traversability;
4. drives the actual `_maybe_process()` path (cloud parse, time sync, TF transform,
   `_fuse`) and writes `semantic_map.pcd/.ply`.

```bash
export PYTHONPATH=/path/to/sem_pydeps
source /opt/ros/humble/setup.bash && source install/setup.bash
python3 src/genz_semantic_map/test/real_snail_check.py
# override paths with SNAIL_BAG, SNAIL_ZIP, SEM_MAP_ARTIFACTS
```

Observed on the first frame of `data1_ros2`:

```
camera 640x360 fx=266.52 fy=266.80 cx=329.51 cy=182.49
cloud PandarXT-32 98593 pts, image/cloud dt=29 ms
54.7% of front points project in-bounds
8007 voxels, trav mean=0.060, 5.4% > 0.5
perturbed extrinsic (camera rotated 10 deg): 7879 voxels, trav mean=0.003
```

The ONNX run uses CUDA when available and falls back to CPU; on this host the
CUDA provider needs `libcublasLt.so.12` (provided by the SemMap container).
