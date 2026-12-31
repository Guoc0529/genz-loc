# GenZ-LIO 重定位（ROS 2 Humble，C++17）

`relocalization_node` 使用 rclcpp、InLiER C++ 核心和 small_gicp，负责关键帧建库、MINT 检索、BEAM 排序、几何验证和精配准。原来的 Python launch 文件只负责启动进程。旧配置里的 `inlier_root` 仍可传入，运行时不再使用。

## 编译与测试

在 `ros2_ws` 下执行。下面使用独立的构建和安装目录，避免混用旧的 Python 安装产物。联动启动需要工作区的 `genz_lio` 及其依赖。

```bash
source /opt/ros/humble/setup.bash
sudo apt install build-essential cmake libeigen3-dev libzip-dev nlohmann-json3-dev
colcon build --packages-up-to genz_relocalization --symlink-install \
  --build-base build_cpp --install-base install_cpp --cmake-args -DCMAKE_BUILD_TYPE=Release
source install_cpp/setup.bash
colcon test --packages-select genz_relocalization --build-base build_cpp --install-base install_cpp
colcon test-result --test-result-base build_cpp/genz_relocalization --verbose
```

首次配置会下载并校验 InLiER、nanoflann、small_gicp 和 libnpy，版本及校验值见 [cmake/dependencies.cmake](cmake/dependencies.cmake)。离线构建时可把已解压的源码根目录分别传给 CMake 的 `FETCHCONTENT_SOURCE_DIR_INLIER`、`FETCHCONTENT_SOURCE_DIR_NANOFLANN`、`FETCHCONTENT_SOURCE_DIR_SMALL_GICP` 和 `FETCHCONTENT_SOURCE_DIR_LIBNPY`。例如在 `--cmake-args` 后加 `-DFETCHCONTENT_SOURCE_DIR_INLIER=/path/to/InLiER`。

## 运行

先编辑 [config/system.yaml](config/system.yaml) 中的 `database_path`，指向自己的关键帧库目录。

- **建库**时设 `mode: "slam"`。新地图使用新目录。已有地图将沿用库内的 InLiER 配置并追加关键帧。默认等待 GenZ-LIO 的 `world ← camera_init` 重力 TF，需启用 `world_tf_en`。
- **定位**时设 `mode: "localization"`。数据库沿用原版的 `manifest.json` 和 `keyframes/*.npz` 格式。首帧匹配失败时，`retry_until_localized` 控制是否逐帧重试。开启 `reanchor_enable` 后，每次周期重定位结束后都等待 `reanchor_period_s` 秒再尝试，包括匹配失败或位姿跳变被拒绝的情况。
- 两种模式都需要 `/Odometry` 和 `/cloud_registered_body`。确保 GenZ-LIO 已开启 `scan_bodyframe_pub_en`。

联动启动 GenZ-LIO 和 RViz，加上 `relocalization_rviz:=false` 可关闭 RViz。

```bash
ros2 launch genz_relocalization genz_relocalization.launch.py \
  system_config:="$PWD/src/genz_relocalization/config/system.yaml" \
  genz_config:=default/velodyne.yaml
```

已有里程计和机体系点云时，可单独运行定位节点。

```bash
ros2 run genz_relocalization relocalization_node --ros-args \
  --params-file "$PWD/src/genz_relocalization/config/system.yaml"
```

定位成功后，节点广播 `map → camera_init`，并在 `/relocalization/global_pose`、`/relocalization/global_path` 输出全局位姿和轨迹。可通过 `/relocalization/status`、`/relocalization/localized` 观察匹配结果。

## 查询性能

| 参数 | 默认值 | 用法 |
| --- | --- | --- |
| `query_threads` | `4` | 限制并行读库、点云编码和匹配的线程数。实际值还受 OpenMP 和可用 CPU 数限制。与里程计共用 CPU 时可先试 `2`。 |
| `gicp_cache_size` | `8` | 按最近使用顺序缓存精配准所需的目标点云和索引，单位为关键帧。设为 `0` 可关闭。增大容量会占用更多内存，主要对重复访问相邻区域有效。 |
| `log_query_timing` | `false` | 输出编码、MINT、BEAM、几何验证、预处理和精配准耗时，以及缓存命中数和精配准次数。 |

定位运行中可执行 `ros2 param set /genz_relocalization log_query_timing true` 查看后续查询。日志中的 `total` 计时从进入匹配函数开始，不含 ROS 消息传输、点云解析和可视化发布。修改配准方法或降采样分辨率后，旧设置的缓存不会用于新设置。没有点云订阅者时，节点跳过仅供显示的点云转换。先验地图在有订阅者后按显示点数上限采样。

### 本地基准

在完成上面的 Release 编译后，从 `ros2_ws` 运行以下命令。基准程序只使用临时目录，无需运行 ROS 节点，也不会读写配置里的地图。两个参数依次为线程数上限和缓存容量。

```bash
cmake --build build_cpp/genz_relocalization --target benchmark_localization
OMP_NUM_THREADS=4 build_cpp/genz_relocalization/benchmark_localization 4 8
OMP_NUM_THREADS=4 build_cpp/genz_relocalization/benchmark_localization 4 0
```

基准生成 12 个合成场景，共 60 个关键帧，每帧 40,400 个点。每轮重新加载地图，每个场景查询 4 次，共 3 轮、144 次查询。默认使用 GICP 和 5 个候选帧。程序分别报告加载、全部查询、场景首次查询和同场景后续查询的耗时中位数与 P95，同时检查匹配场景和位置误差。第二条和第三条命令可用于单独评估缓存收益。

在 i7-14700KF 上使用 GCC 12、Release 和 4 个固定 CPU 线程，优化前后的 C++ 版本在同一批数据上的耗时如下，单位为毫秒。

| 测量项 | 优化前 | 优化后 |
| --- | ---: | ---: |
| 加载并建立索引，中位数 | 128.61 | 34.70 |
| 场景首次查询，中位数 | 80.28 | 63.05 |
| 同场景后续查询，中位数 | 80.53 | 34.70 |
| 全部查询，中位数 | 80.47 | 34.85 |
| 全部查询，P95 | 85.14 | 64.49 |

这次对照中，144 次查询的 BEAM 候选顺序和最终匹配帧均一致，最大平移误差为 1.40 毫米。优化后 720 次精配准中有 540 次命中缓存。真实耗时和误差取决于传感器、地图、候选重叠率与机器负载。评估只在启动时定位一次的场景时，优先参考加载和场景首次查询两项。
