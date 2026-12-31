"""Fuse SemMap per-pixel traversability into GenZ-LIO world point clouds.

GenZ-LIO publishes a registered cloud plus odometry/TF. SemMap publishes a
per-pixel traversability image (mono16, value/65535 in [0, 1]) for the camera
stream. This node projects each 3D point into the camera, samples the
traversability at that pixel, and accumulates a voxelised 3D point cloud whose
``intensity`` (and colourized ``rgb``) carries the semantic score. The result is
published as a PointCloud2 and can be written to PCD/PLY.

Coordinate assumptions:
  * ``cloud_topic`` frame is GenZ-LIO's odom frame (``camera_init``) by default.
  * ``world_frame`` is GenZ-LIO's gravity-aligned frame (``world``).
  * The camera optical frame is taken from CameraInfo unless ``camera_frame`` is
    set; the TF chain camera<-cloud must exist at the cloud stamp.

The node does not run the segmentation model. Run SemMap alongside it.
"""
from __future__ import annotations

import math
import os
from typing import Dict, Optional, Tuple

import numpy as np

import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from std_srvs.srv import Trigger

import tf2_ros
from tf2_ros import TransformException

# Fields of the output cloud. ``intensity`` is traversability in [0, 1].
_FIELDS = [
    PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
    PointField(name='rgb', offset=16, datatype=PointField.FLOAT32, count=1),
]


def _quat_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array([
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ], dtype=np.float64)


def _traversability_to_rgb(t: np.ndarray) -> np.ndarray:
    """Map [0, 1] to a red->yellow->green ramp, packed as uint32 0x00RRGGBB."""
    t = np.clip(t, 0.0, 1.0)
    r = np.clip(2.0 * (1.0 - t), 0.0, 1.0)
    g = np.clip(2.0 * t, 0.0, 1.0)
    b = np.zeros_like(t)
    r8 = (r * 255.0).astype(np.uint32)
    g8 = (g * 255.0).astype(np.uint32)
    b8 = (b * 255.0).astype(np.uint32)
    return (r8 << 16) | (g8 << 8) | b8


def _pack_rgb_float(packed: np.ndarray) -> np.ndarray:
    return packed.astype(np.uint32).view(np.float32)


class SemanticCloudNode(Node):
    def __init__(self) -> None:
        super().__init__('genz_semantic_map')

        self.declare_parameter('cloud_topic', '/cloud_registered')
        self.declare_parameter('traversability_topic', '/sem_map/traversability')
        self.declare_parameter('camera_info_topic', '/camera/color/camera_info')
        self.declare_parameter('camera_frame', '')
        self.declare_parameter('output_topic', '/semantic_map/cloud')

        self.declare_parameter('world_frame', 'world')
        self.declare_parameter('voxel_size_m', 0.15)
        self.declare_parameter('min_range_m', 0.5)
        self.declare_parameter('max_range_m', 40.0)
        self.declare_parameter('min_traversability', 0.0)
        self.declare_parameter('image_width', 0)
        self.declare_parameter('image_height', 0)
        self.declare_parameter('sync_slop_s', 0.12)
        self.declare_parameter('tf_timeout_s', 0.2)

        self.declare_parameter('publish_rate_hz', 1.0)
        self.declare_parameter('max_publish_points', 300000)
        self.declare_parameter('output_dir', '/data/semantic_maps')
        self.declare_parameter('save_on_shutdown', True)

        self.cloud_topic = str(self.get_parameter('cloud_topic').value)
        self.trav_topic = str(self.get_parameter('traversability_topic').value)
        self.camera_info_topic = str(self.get_parameter('camera_info_topic').value)
        self.camera_frame_override = str(self.get_parameter('camera_frame').value)
        self.output_topic = str(self.get_parameter('output_topic').value)
        self.world_frame = str(self.get_parameter('world_frame').value)

        self.voxel_size = max(0.01, float(self.get_parameter('voxel_size_m').value))
        self.min_range = float(self.get_parameter('min_range_m').value)
        self.max_range = float(self.get_parameter('max_range_m').value)
        self.min_trav = float(self.get_parameter('min_traversability').value)
        self.image_width_override = int(self.get_parameter('image_width').value)
        self.image_height_override = int(self.get_parameter('image_height').value)
        self.sync_slop = float(self.get_parameter('sync_slop_s').value)
        self.tf_timeout = float(self.get_parameter('tf_timeout_s').value)
        self.max_publish_points = int(self.get_parameter('max_publish_points').value)
        self.output_dir = os.path.expanduser(str(self.get_parameter('output_dir').value))
        self.save_on_shutdown = bool(self.get_parameter('save_on_shutdown').value)

        os.makedirs(self.output_dir, exist_ok=True)

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.latest_trav: Optional[np.ndarray] = None
        self.latest_trav_stamp: Optional[Time] = None
        self.latest_trav_shape: Optional[Tuple[int, int]] = None
        self.latest_camera_info: Optional[CameraInfo] = None
        self.pending_cloud: Optional[PointCloud2] = None
        self.pending_cloud_time: Optional[Time] = None
        self.last_processed_cloud_stamp: Optional[Time] = None

        # voxel -> [sum_x, sum_y, sum_z, sum_trav, count]
        self.voxels: Dict[Tuple[int, int, int], np.ndarray] = {}
        self.frames_fused = 0
        self.points_fused = 0
        self._warned_tf = False
        self._warned_proj = False

        self.create_subscription(PointCloud2, self.cloud_topic, self._on_cloud, sensor_qos)
        self.create_subscription(Image, self.trav_topic, self._on_traversability, sensor_qos)
        self.create_subscription(CameraInfo, self.camera_info_topic, self._on_camera_info, 10)

        self.cloud_pub = self.create_publisher(PointCloud2, self.output_topic, 1)
        self.create_service(Trigger, '~/save_map', self._on_save_map)
        self.create_service(Trigger, '~/reset_map', self._on_reset_map)
        self.create_timer(1.0 / max(0.1, float(self.get_parameter('publish_rate_hz').value)),
                          self._publish_map)

        self.get_logger().info(
            f'genz_semantic_map: cloud={self.cloud_topic}, trav={self.trav_topic}, '
            f'camera_info={self.camera_info_topic}, world={self.world_frame}, '
            f'voxel={self.voxel_size:.2f}m, out={self.output_topic}'
        )

    # ---------------------------------------------------------------- callbacks
    def _on_camera_info(self, msg: CameraInfo) -> None:
        self.latest_camera_info = msg

    def _on_traversability(self, msg: Image) -> None:
        if msg.encoding.lower() not in ('mono16', '16uc1'):
            return
        try:
            arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)
        except ValueError:
            return
        self.latest_trav = arr.astype(np.float32) / 65535.0
        self.latest_trav_shape = (msg.height, msg.width)
        self.latest_trav_stamp = Time.from_msg(msg.header.stamp)
        self._maybe_process()

    def _on_cloud(self, msg: PointCloud2) -> None:
        # Keep only the freshest cloud and try to pair it with a semantic image.
        self.pending_cloud = msg
        self.pending_cloud_time = Time.from_msg(msg.header.stamp)
        self._maybe_process()

    def _maybe_process(self) -> None:
        if self.pending_cloud is None or self.pending_cloud_time is None:
            return
        if self.latest_trav is None or self.latest_trav_stamp is None:
            return
        if self.latest_camera_info is None:
            return

        cloud_stamp = self.pending_cloud_time
        if self.last_processed_cloud_stamp is not None and cloud_stamp == self.last_processed_cloud_stamp:
            self.pending_cloud = None
            return
        gap = abs((cloud_stamp - self.latest_trav_stamp).nanoseconds) * 1e-9
        if gap > self.sync_slop:
            return

        camera_frame = self.camera_frame_override or self.latest_camera_info.header.frame_id
        if not camera_frame:
            self.get_logger().warn('CameraInfo has no frame_id and camera_frame is empty; skip.')
            self.pending_cloud = None
            return

        msg = self.pending_cloud
        points = point_cloud2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True)
        if points.size == 0:
            self.pending_cloud = None
            return
        xyz = np.column_stack((points['x'], points['y'], points['z'])).astype(np.float64)

        # 1) Move the cloud into the output (world) frame for accumulation.
        T_out = self._lookup_matrix(self.world_frame, msg.header.frame_id, cloud_stamp)
        if T_out is None:
            return
        xyz = xyz @ T_out[:3, :3].T + T_out[:3, 3]

        # 2) Project with the camera pose at the image time: the 3D points are
        # static in the world frame, but the per-pixel labels come from the
        # image, so the camera extrinsics must match the image stamp.
        T = self._lookup_matrix(camera_frame, self.world_frame, self.latest_trav_stamp)
        if T is None:
            return

        self._fuse(xyz, T, msg.header.stamp)
        self.last_processed_cloud_stamp = cloud_stamp
        self.pending_cloud = None

    # ------------------------------------------------------------------- helper
    def _lookup_matrix(self, target: str, source: str, stamp: Time) -> Optional[np.ndarray]:
        if target == source:
            return np.eye(4, dtype=np.float64)
        try:
            tf_msg = self.tf_buffer.lookup_transform(
                target, source, stamp, timeout=Duration(seconds=self.tf_timeout))
        except TransformException as exc:
            if not self._warned_tf:
                self._warned_tf = True
                self.get_logger().warn(f'TF {target}<-{source} failed: {exc}')
            return None
        self._warned_tf = False
        tr = tf_msg.transform.translation
        q = tf_msg.transform.rotation
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = _quat_to_matrix(q.x, q.y, q.z, q.w)
        T[:3, 3] = (tr.x, tr.y, tr.z)
        return T

    def _camera_matrix(self, trav_w: int, trav_h: int) -> Optional[np.ndarray]:
        info = self.latest_camera_info
        if info is None:
            return None
        cam_w = info.width or self.image_width_override
        cam_h = info.height or self.image_height_override
        if not trav_w or not trav_h or not cam_w or not cam_h:
            return None
        k = info.k
        fx, cx, fy, cy = k[0], k[2], k[4], k[5]
        if fx <= 0.0 or fy <= 0.0:
            return None
        sx = trav_w / float(cam_w)
        sy = trav_h / float(cam_h)
        return np.array([[fx * sx, 0.0, cx * sx],
                         [0.0, fy * sy, cy * sy],
                         [0.0, 0.0, 1.0]], dtype=np.float64)

    def _fuse(self, xyz: np.ndarray, T: np.ndarray, stamp_msg) -> None:
        if self.latest_trav is None or self.latest_trav_shape is None:
            return
        trav_h, trav_w = self.latest_trav_shape
        K = self._camera_matrix(trav_w, trav_h)
        if K is None:
            return

        # Range gate in the sensor frame before projection.
        rng = np.linalg.norm(xyz, axis=1)
        mask = (rng >= self.min_range) & (rng <= self.max_range)
        if not np.any(mask):
            return
        pts = xyz[mask]

        cam = pts @ T[:3, :3].T + T[:3, 3]
        z = cam[:, 2]
        valid = z > 0.05
        if not np.any(valid):
            return
        cam = cam[valid]
        pts = pts[valid]

        u = (K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2])
        v = (K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2])
        ui = np.floor(u + 0.5).astype(np.int64)
        vi = np.floor(v + 0.5).astype(np.int64)
        inside = (ui >= 0) & (ui < trav_w) & (vi >= 0) & (vi < trav_h)
        if not np.any(inside):
            return
        pts = pts[inside]
        trav = self.latest_trav[vi[inside], ui[inside]]
        keep = trav >= self.min_trav
        if not np.any(keep):
            return
        pts = pts[keep]
        trav = trav[keep]

        # Voxelise the current cloud, average per voxel, then merge into the map.
        keys = np.floor(pts / self.voxel_size).astype(np.int64)
        uniq_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
        sums = np.zeros((len(uniq_keys), 5), dtype=np.float64)
        np.add.at(sums, inverse, np.column_stack((
            pts[:, 0], pts[:, 1], pts[:, 2], trav, np.ones(len(trav))
        )))

        for key_row, row in zip(uniq_keys, sums):
            key = (int(key_row[0]), int(key_row[1]), int(key_row[2]))
            acc = self.voxels.get(key)
            if acc is None:
                self.voxels[key] = row
            else:
                acc += row

        self.frames_fused += 1
        self.points_fused += int(len(pts))

    def _map_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.voxels:
            return np.empty((0, 3), np.float64), np.empty((0,), np.float64)
        acc = np.array(list(self.voxels.values()), dtype=np.float64)
        count = np.maximum(acc[:, 4], 1.0)
        xyz = acc[:, :3] / count[:, None]
        trav = acc[:, 3] / count
        return xyz, trav

    def _publish_map(self) -> None:
        xyz, trav = self._map_arrays()
        if xyz.shape[0] == 0:
            return
        if xyz.shape[0] > self.max_publish_points:
            step = int(math.ceil(xyz.shape[0] / self.max_publish_points))
            xyz = xyz[::step]
            trav = trav[::step]

        rgb = _pack_rgb_float(_traversability_to_rgb(trav))
        records = np.column_stack((xyz.astype(np.float32),
                                   trav.astype(np.float32),
                                   rgb)).tolist()

        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.world_frame
        cloud = point_cloud2.create_cloud(header, _FIELDS, records)
        self.cloud_pub.publish(cloud)

    # ------------------------------------------------------------------ services
    def _on_save_map(self, request, response):
        try:
            n = self._save()
            response.success = True
            response.message = f'Saved {n} points to {self.output_dir}'
        except Exception as exc:  # noqa: BLE001 - report to caller
            response.success = False
            response.message = str(exc)
        return response

    def _on_reset_map(self, request, response):
        self.voxels.clear()
        self.frames_fused = 0
        self.points_fused = 0
        response.success = True
        response.message = 'Semantic map cleared'
        return response

    def _save(self) -> int:
        xyz, trav = self._map_arrays()
        if xyz.shape[0] == 0:
            raise RuntimeError('semantic map is empty')
        rgb = _traversability_to_rgb(trav)

        os.makedirs(self.output_dir, exist_ok=True)
        pcd_path = os.path.join(self.output_dir, 'semantic_map.pcd')
        ply_path = os.path.join(self.output_dir, 'semantic_map.ply')

        with open(pcd_path, 'w', encoding='utf-8') as f:
            f.write('# .PCD v0.7 - Point Cloud Data file format\n')
            f.write('VERSION 0.7\nFIELDS x y z intensity rgb\nSIZE 4 4 4 4 4\n')
            f.write('TYPE F F F F U\nCOUNT 1 1 1 1 1\n')
            f.write(f'WIDTH {xyz.shape[0]}\nHEIGHT 1\n')
            f.write(f'POINTS {xyz.shape[0]}\nDATA ascii\n')
            for (x, y, z), t, c in zip(xyz, trav, rgb):
                f.write(f'{x:.4f} {y:.4f} {z:.4f} {t:.4f} {int(c)}\n')

        with open(ply_path, 'w', encoding='utf-8') as f:
            f.write('ply\nformat ascii 1.0\n')
            f.write(f'element vertex {xyz.shape[0]}\n')
            f.write('property float x\nproperty float y\nproperty float z\n')
            f.write('property float intensity\n')
            f.write('property uchar red\nproperty uchar green\nproperty uchar blue\n')
            f.write('end_header\n')
            for (x, y, z), t, c in zip(xyz, trav, rgb):
                c = int(c)
                f.write(f'{x:.4f} {y:.4f} {z:.4f} {t:.4f} '
                        f'{(c >> 16) & 0xFF} {(c >> 8) & 0xFF} {c & 0xFF}\n')

        self.get_logger().info(f'Saved semantic map: {pcd_path}, {ply_path}')
        return int(xyz.shape[0])

    def destroy_node(self) -> bool:
        if self.save_on_shutdown and self.voxels:
            try:
                self._save()
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warn(f'Save on shutdown failed: {exc}')
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SemanticCloudNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
