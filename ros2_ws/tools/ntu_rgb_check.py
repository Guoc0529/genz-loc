"""Single-frame real-RGB semantic check on the converted NTU bag.

Reads a real Livox cloud + RGB image + CameraInfo from the converted ROS2 bag,
applies the NTU ``calib_livox_to_rgb`` extrinsic, runs the SemMap ONNX model on
the real colour image, and projects the resulting traversability onto the cloud.

    source /opt/ros/humble/setup.bash && source install/setup.bash
    PYTHONPATH=<onnxruntime+cv2> python3 tools/ntu_rgb_check.py
"""
from __future__ import annotations

import io
import os
import sys
import zipfile

import numpy as np

BAG = os.environ.get('NTU_BAG', '/tmp/ntu_small_conv')
CALIB = os.environ.get('NTU_CALIB', '/path/to/ntu/calib.zip')
ART = os.environ.get(
    'SEM_MAP_ARTIFACTS',
    os.path.abspath(os.path.join(os.path.dirname(__file__), '../src/sem_map/artifacts/onnx')),
)
OUT = os.environ.get('OUT_DIR', '/tmp/ntu_rgb_check')
LATENT_H, LATENT_W, PATCH = 20, 32, 16
TRAV_H, TRAV_W = 320, 512


def parse_livox_to_rgb(zip_path: str) -> np.ndarray:
    with zipfile.ZipFile(zip_path) as zf:
        text = zf.read('calib/calib_livox_to_rgb.txt').decode('utf-8')
    R = T = None
    for line in text.splitlines():
        if line.startswith('R:'):
            R = np.array([float(x) for x in line[2:].split()]).reshape(3, 3)
        elif line.startswith('T:'):
            T = np.array([float(x) for x in line[2:].split()])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = T
    return M


def read_sample():
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo, CompressedImage, PointCloud2
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=BAG, storage_id='sqlite3'),
           rosbag2_py.ConverterOptions('cdr', 'cdr'))
    r.set_filter(rosbag2_py.StorageFilter(
        topics=['/livox/points', '/rgb_cam/image_raw/compressed', '/camera/color/camera_info']))
    cloud = ci = img = None
    for _ in range(500):
        if not r.has_next():
            break
        topic, data, _t = r.read_next()
        if topic == '/livox/points' and cloud is None:
            cloud = deserialize_message(data, PointCloud2)
        elif topic == '/camera/color/camera_info' and ci is None:
            ci = deserialize_message(data, CameraInfo)
        elif topic == '/rgb_cam/image_raw/compressed' and img is None:
            img = deserialize_message(data, CompressedImage)
        if cloud is not None and ci is not None and img is not None:
            break
    return cloud, img, ci


def infer_trav_color(bgr: np.ndarray) -> np.ndarray:
    import cv2
    import onnxruntime as ort
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = cv2.resize(rgb, (LATENT_W * PATCH, LATENT_H * PATCH),
                   interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    inp = np.transpose((x - mean) / std, (2, 0, 1))[None].astype(np.float16)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    prov = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    bb = ort.InferenceSession(os.path.join(ART, 'dinov3s_backbone.onnx'), so, providers=prov)
    seg = ort.InferenceSession(os.path.join(ART, 'dinov3s_sem_seg_trail_v4.onnx'), so, providers=prov)
    toks = bb.run(None, {'pixel_values': inp})[0]
    feat = toks[:, 5:, :].transpose(0, 2, 1).reshape(1, 384, LATENT_H, LATENT_W).astype(np.float16)
    logits = seg.run(None, {'features': feat})[0].astype(np.float32)[0]
    e = np.exp(logits - logits.max(axis=0, keepdims=True))
    probs = e / e.sum(axis=0, keepdims=True)
    return cv2.resize(probs[1], (TRAV_W, TRAV_H), interpolation=cv2.INTER_LINEAR)


def main() -> int:
    import cv2
    os.makedirs(OUT, exist_ok=True)
    T_cam_lidar = parse_livox_to_rgb(CALIB)
    cloud, img, ci = read_sample()
    print('cloud frame', cloud.header.frame_id, 'pts', cloud.width)
    print('image frame', img.header.frame_id, 'format', img.format)
    print('camera', ci.width, ci.height, 'fx', ci.k[0], 'fy', ci.k[4])

    bgr = cv2.imdecode(np.frombuffer(bytes(img.data), np.uint8), cv2.IMREAD_COLOR)
    trav = infer_trav_color(bgr)
    print('trav mean/std/max', float(trav.mean()), float(trav.std()), float(trav.max()))

    from sensor_msgs_py import point_cloud2
    pts = point_cloud2.read_points(cloud, field_names=('x', 'y', 'z'), skip_nans=True)
    xyz = np.column_stack((pts['x'], pts['y'], pts['z'])).astype(np.float64)

    import rclpy
    from genz_semantic_map.semantic_cloud_node import SemanticCloudNode
    rclpy.init(args=['--ros-args', '-p', f'output_dir:={OUT}'])
    node = SemanticCloudNode()
    try:
        node.latest_trav = trav.astype(np.float32)
        node.latest_trav_shape = (TRAV_H, TRAV_W)
        node.latest_camera_info = ci
        node.min_range = 0.5
        node.max_range = 80.0
        node._fuse(xyz, T_cam_lidar, None)
        mx, mt = node._map_arrays()
        print(f'voxels {mx.shape[0]}, trav mean {mt.mean():.3f}, '
              f'>0.5 {100*float((mt>0.5).mean()):.1f}%')
        node._save()
    finally:
        node.voxels.clear()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    # Overlay projected points on the real RGB image.
    cam = xyz @ T_cam_lidar[:3, :3].T + T_cam_lidar[:3, 3]
    valid = cam[:, 2] > 0.5
    cam = cam[valid]
    sx, sy = TRAV_W / ci.width, TRAV_H / ci.height
    u = ci.k[0] * sx * cam[:, 0] / cam[:, 2] + ci.k[2] * sx
    v = ci.k[4] * sy * cam[:, 1] / cam[:, 2] + ci.k[5] * sy
    inb = (u >= 0) & (u < TRAV_W) & (v >= 0) & (v < TRAV_H)
    ui = u[inb].astype(int); vi = v[inb].astype(int)
    vals = trav[vi, ui]
    over = bgr.copy()
    over = cv2.resize(over, (TRAV_W, TRAV_H))
    order = np.argsort(vals)
    colors = np.zeros((len(order), 3), np.uint8)
    colors[:, 2] = np.clip(2 * (1 - vals[order]) * 255, 0, 255)  # red
    colors[:, 1] = np.clip(2 * vals[order] * 255, 0, 255)        # green
    over[vi[order], ui[order]] = colors
    cv2.imwrite(os.path.join(OUT, 'rgb_semantic_overlay.png'), over)
    print('saved', os.path.join(OUT, 'rgb_semantic_overlay.png'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
