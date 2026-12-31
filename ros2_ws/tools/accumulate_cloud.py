"""Accumulate GenZ-LIO /cloud_registered into a voxel-downsampled map.

Used instead of the raw PCD writer for long sequences: it keeps memory bounded
and saves a small .npy for offline semantic labelling.

    python3 tools/accumulate_cloud.py --topic /cloud_registered \
        --voxel 0.2 --out /tmp/deveco/ntu_loop2_map.npy
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2


class Accumulator(Node):
    def __init__(self, topic: str):
        super().__init__('cloud_accumulator')
        self.chunks: list[np.ndarray] = []
        self.total = 0
        self.create_subscription(PointCloud2, topic, self._cb, 20)

    def _cb(self, msg: PointCloud2) -> None:
        pts = point_cloud2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True)
        if pts.size == 0:
            return
        a = np.column_stack((pts['x'], pts['y'], pts['z'])).astype(np.float32)
        self.chunks.append(a)
        self.total += a.shape[0]
        if len(self.chunks) % 200 == 0:
            self.get_logger().info(f'{len(self.chunks)} clouds, {self.total} pts')

    def save(self, voxel: float, out: str) -> None:
        if not self.chunks:
            self.get_logger().warn('no clouds accumulated')
            return
        pts = np.vstack(self.chunks)
        keys = np.floor(pts / voxel).astype(np.int64)
        _, idx = np.unique(keys, axis=0, return_index=True)
        pts = pts[idx]
        np.save(out, pts)
        self.get_logger().info(f'saved {pts.shape[0]} pts ({self.total} raw) -> {out}')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--topic', default='/cloud_registered')
    ap.add_argument('--voxel', type=float, default=0.2)
    ap.add_argument('--out', default='/tmp/deveco/ntu_loop2_map.npy')
    a = ap.parse_args()

    rclpy.init()
    node = Accumulator(a.topic)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.save(a.voxel, a.out)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
