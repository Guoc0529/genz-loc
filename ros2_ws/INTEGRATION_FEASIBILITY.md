# GenZ-LIO SLAM + SemMap 融合可行性分析

工作空间：`ros2_ws`
已放入 `src/`：`genz-lio`、`genz_relocalization`、`sem_map`（重定位节点使用 C++17，构建时链接 InLiER 和 small_gicp，详见 [重定位说明](src/genz_relocalization/README.md)）。

## 结论

**可以融合，但不是在代码层把两者编译成一个节点，而是通过 ROS 2 话题/坐标系做进程级集成。**
两者本身就是互补的：

| | GenZ-LIO `mode:=slam` | SemMap |
|---|---|---|
| 输入 | LiDAR + IMU | RGB 图像 + CameraInfo + 位姿 + 点云 + TF |
| 输出 | 里程计 `/Odometry`、世界系点云 `/cloud_registered`、InLiER 关键帧库 | 逐像素分割/可通行度/置信度 + **2.5D 语义高程 GridMap** |
| 帧 | `camera_init`（odom）、`world`（重力对齐，静态 TF）、`body` | `world`（重力对齐）、`base_frame`、`pose_frame` |
| 本质 | 3D 几何建图 + 定位 | 逐像素语义 + 2.5D 栅格 |

**关键点：SemMap 原生并不输出“带语义的 3D 点云地图”**，它输出的是
1) 逐像素语义图（`/sem_map/segmentation`，rgb8 彩色 LUT 编码）；
2) `/sem_map/grid_map`（`grid_map_msgs/GridMap`，2.5D，`sem`/`traversability` 层）。
所以“把语义加进点云地图”需要一个**投影融合桥接节点**，这是当前缺失的一环。

## 融合架构

```
                    ┌───────────────────────────────┐
  LiDAR + IMU ─────▶│ GenZ-LIO (ros2 node)          │
                    │  /Odometry  /cloud_registered │
                    │  TF world<-camera_init        │
                    └───────────────┬───────────────┘
                                    │  odom / world cloud / TF
  RGB + CameraInfo ──┐              │
                     ▼              ▼
                    ┌───────────────────────────────┐
                    │ SemMap (Docker, GPU)          │
                    │  /sem_map/segmentation        │
                    │  /sem_map/traversability      │
                    │  /sem_map/grid_map (2.5D)     │
                    └───────────────┬───────────────┘
                                    │ per-pixel 语义 + 相机内参 + TF
                                    ▼
                    ┌───────────────────────────────┐
                    │ 语义点云融合桥 (新增节点)      │
                    │  world 点云→相机投影→取标签    │
                    │  体素累积 → 彩色/带类别点云     │
                    └───────────────┬───────────────┘
                                    ▼
                    /semantic_map/cloud (PointCloud2) + PCD/PLY
```

桥接节点做的事：
1. 取 GenZ-LIO 的 `/cloud_registered`（`camera_init` 系）经静态 TF `world<-camera_init` 与 `camera_optical<-body` 变到相机光学系；
2. 用 `CameraInfo` 内参把每个 3D 点投到像素；
3. 在 `/sem_map/segmentation`（或 raw class id）上采样类别/可通行度；
4. 按体素（如 0.1~0.2 m）累积，多数表决/置信度加权，输出带 `rgb` 或 `class_id` 字段的 `PointCloud2`，并可导出 PCD/PLY。

## 坐标与话题映射（建议）

| SemMap 参数 | 取值 | 说明 |
|---|---|---|
| `world_frame` | `camera_init` | SemMap 假设 pose 已在 world_frame；必须等于 `/Odometry` 的 header.frame_id |
| `base_frame` | `body` | GenZ-LIO body |
| `pose_frame` | `camera_init` | `/Odometry` 的 header.frame_id |
| `pose_topic` | `/Odometry` | `pose_is_odometry: true` |
| `pointcloud_topic` | `/cloud_registered_body` 或 `/cloud_registered` | 需与 `base_frame` 约定一致 |

> 注意：GenZ-LIO 的 `/Odometry` 在 `camera_init` 系，而重力对齐的 `world` 由静态 TF
> `world<-camera_init` 提供。SemMap 不会把 pose 从 `camera_init` 转到 `world`，所以给
> SemMap 用 `world_frame:=camera_init`；3D 语义点云由桥接节点经 TF 统一变换到 `world` 输出。
| `image_topic` / `camera_info_topic` | 相机驱动实际话题 | 需要相机与 LiDAR 外参 TF |
| `seg_layer` | 按场景选/重训 | 默认 `dinov3s_sem_seg_trail_v4` 是越野可通行度模型 |

## 主要风险与限制

1. **语义种类不匹配**：SemMap 是“可通行度/地形语义”（trail/snow 等），不是通用物体语义（车/人/建筑）。室内或结构化场景需要按其流程重训 decoder（约 20 张标注图）并配置 `config/seg_layers/*.yaml`。
2. **需要相机 + 标定**：必须提供 RGB、`CameraInfo`、以及相机↔LiDAR/body 的外参 TF。GenZ-LIO 目前只吃 LiDAR+IMU，相机由其驱动单独提供。
3. **分割话题是彩色图**：`/sem_map/segmentation` 发布为 `rgb8`（LUT 上色），不是类别 ID。桥接要按 `seg_layers` 的颜色表反查，或给 SemMap 打个小补丁额外发布 `mono8`/`mono16` 类别图。
4. **运行环境重**：SemMap 官方在 Docker 内跑（ROS 2 Humble + CUDA 12.8 + TensorRT 10.8 + DINOv3 模型 + grid_map/sophus）。宿主机缺 `grid_map_msgs`、`sophus`，不建议在宿主直接 colcon build。
5. **DDS/网络**：SemMap 容器用 `network_mode: host` + CycloneDDS。宿主侧 GenZ-LIO 需同 `ROS_DOMAIN_ID` 且 RMW 一致（建议都切 CycloneDDS）。
6. **时间同步**：LiDAR（~10Hz）与相机（~30Hz）需按时间戳对齐，TF 要能按 stamp 查询；SemMap 内部会把位姿插值到相机时间戳。
7. **许可证**：GenZ-LIO 为 GPLv2；SemMap 为 RAI 研究许可（仅非商业），DINOv3 权重另有条款。作为独立进程通过话题通信不构成链接，但商用/分发需评估。

## 落地方案（两档）

- **A. 快速验证（不改代码）**：GenZ-LIO 建图 + SemMap 输出 2.5D 语义 GridMap，直接在 RViz 叠加。能验证语义链路和坐标对齐，但不是 3D 点云语义图。
- **B. 目标形态（推荐）**：新增 `genz_semantic_map` 桥接节点（Python 或 C++），把 SemMap 逐像素语义投影到 GenZ-LIO 的世界系点云并累积成 3D 语义点云地图（PCD/PLY/PointCloud2）。这是真正“建点云地图时把语义加进去”。

## 已确认方案（本次落地）

- 语义目标：**地形可通行度**（SemMap 原生模型）。
- 地图产物：**3D 语义点云**，导出 `PCD`/`PLY`。
- 相机：已有 RGB + `CameraInfo` + 相机-LiDAR 外参。
- 运行：**全部放进同一个容器**（基于 `sem_map:desktop` 扩展）。

## 已实现

1. 工作空间与三个上游包已放入 `ros2_ws/src/`。
2. 新增桥接包 `src/genz_semantic_map/`：
   - `semantic_cloud_node.py`：把 `/sem_map/traversability` 投到 GenZ-LIO `/cloud_registered` 点云，体素累积成 3D 语义点云，发布 `/semantic_map/cloud`，服务 `~/save_map`、`~/reset_map`，导出 PCD/PLY（`intensity=traversability`，`rgb` 红→绿）。
   - `launch/semantic_mapping.launch.py`：一键拉起 GenZ-LIO + SemMap + 桥接。
3. `src/sem_map/config/robots/genz_lio.yaml`：给 SemMap 的 GenZ-LIO 参数模板（`/Odometry`、`world`、`body`、`camera_init`）。
4. `docker/`：`Dockerfile`（在 `sem_map:desktop` 上补 PCL/Boost/Eigen/yaml-cpp 等）、`docker-compose.yaml`（host 网络、GPU、单容器）、`setup_workspace.sh`（容器内 colcon 构建）。

## 仍需在现场确认/补的

- `seg_layer` 是否匹配你的场景（默认越野可通行度模型，室内需重训）。
- 相机 `body -> camera_optical` 静态外参 TF 是否已发布，且与 `/cloud_registered` 时间戳能查到。
- SemMap 模型需在容器内 `scripts/artifacts/download.sh` 下载；本会话未执行（体积大、需联网）。
- 容器镜像需按 `src/sem_map/docker-compose.yaml` 先构建，再构建本工作空间镜像；本会话未实际构建（30-60 分钟，需拉取 CUDA/TensorRT 基础镜像）。
