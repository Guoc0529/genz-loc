"""Real-data check of the fusion bridge on the Snail/GeoRIO sequence.

Uses real data only:
  * ZED2i left image + CameraInfo from data1_ros2 rosbag2,
  * Hesai Pandar XT-32 point cloud from the same bag,
  * sensor extrinsics parsed from the sequence zip's tf_static.launch,
  * SemMap DINOv3 + trail decoder ONNX run on the real image.

It then feeds those into the actual SemanticCloudNode._fuse() and writes the
3D semantic cloud, printing geometry/semantic diagnostics.

    source /opt/ros/humble/setup.bash
    source install/setup.bash
    PYTHONPATH=<dir with onnxruntime+cv2> python3 \
        src/genz_semantic_map/test/real_snail_check.py

Paths default to the Snail disk layout; override with env vars:
    SNAIL_BAG, SNAIL_ZIP, SEM_MAP_ARTIFACTS
"""
from __future__ import annotations

import math
import os
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

BAG = os.environ.get('SNAIL_BAG', '/path/to/snail/data1_ros2')
ZIP = os.environ.get('SNAIL_ZIP', '/path/to/snail/data1.zip')
ART = os.environ.get(
    'SEM_MAP_ARTIFACTS',
    os.path.abspath(os.path.join(os.path.dirname(__file__), '../../sem_map/artifacts/onnx')),
)

IMG_TOPIC = '/zed2i/zed_node/left_raw/image_raw_gray/compressed'
CI_TOPIC = '/zed2i/zed_node/left_raw/camera_info'
PC_TOPIC = '/hesai/pandar'

LATENT_H, LATENT_W, PATCH = 20, 32, 16
TRAV_H, TRAV_W = 320, 512

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = '') -> None:
    print(f'[{"PASS" if cond else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    if not cond:
        FAILS.append(name)


# --------------------------------------------------------------------- geometry
def quat_to_T(t, q) -> np.ndarray:
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    s = 2.0 / n
    M = np.eye(4)
    M[:3, :3] = np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])
    M[:3, 3] = t
    return M


def load_static(zip_path: str) -> dict[str, tuple[str, str, np.ndarray]]:
    with zipfile.ZipFile(zip_path) as zf:
        xml = zf.read('tf_static.launch').decode('utf-8')
    root = ET.fromstring(xml)
    out = {}
    for node in root.iter('node'):
        args = node.get('args', '').split()
        if len(args) < 9:
            continue
        tx, ty, tz, qx, qy, qz, qw = (float(v) for v in args[:7])
        # tf_static.launch uses leading slashes; ROS message frames do not.
        out[node.get('name')] = (args[7].lstrip('/'), args[8].lstrip('/'),
                                 quat_to_T((tx, ty, tz), (qx, qy, qz, qw)))
    return out


def build_cam_from_cloud(static, cloud_frame: str, cam_frame: str) -> np.ndarray:
    cloud_frame = cloud_frame.lstrip('/')
    cam_frame = cam_frame.lstrip('/')
    body_cloud = next(T for _, child, T in static.values() if child == cloud_frame)
    body_zedimu = static['Body_T_Zed2Imu'][2]
    zedimu_cam = static['Zed2Imu_T_Zed2LeftCam'][2]
    body_cam = body_zedimu @ zedimu_cam
    # Sanity: the chain must end on the CameraInfo frame.
    assert static['Zed2Imu_T_Zed2LeftCam'][1] == cam_frame, \
        f'camera chain ends on {static["Zed2Imu_T_Zed2LeftCam"][1]}, msg says {cam_frame}'
    return np.linalg.inv(body_cam) @ body_cloud


# ------------------------------------------------------------------- bag reader
def read_real_sample():
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo, CompressedImage, PointCloud2

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=BAG, storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[IMG_TOPIC, CI_TOPIC, PC_TOPIC]))

    img = ci = None
    clouds: list[tuple[int, PointCloud2]] = []
    for _ in range(6000):
        if not reader.has_next():
            break
        topic, data, _ts = reader.read_next()
        if topic == IMG_TOPIC and img is None:
            img = deserialize_message(data, CompressedImage)
        elif topic == CI_TOPIC and ci is None:
            ci = deserialize_message(data, CameraInfo)
        elif topic == PC_TOPIC:
            clouds.append((int(_ts), deserialize_message(data, PointCloud2)))
        if img is not None and ci is not None and clouds:
            break

    if img is None or ci is None or not clouds:
        raise RuntimeError('could not find image/camera_info/cloud in the bag')

    img_ns = img.header.stamp.sec * 10**9 + img.header.stamp.nanosec
    cloud_ts, cloud = min(clouds, key=lambda kv: abs(kv[0] - img_ns))
    dt = abs(cloud_ts - img_ns) / 1e9
    return img, ci, cloud, dt


# -------------------------------------------------------------- semantic model
def run_sem_map(img_msg) -> np.ndarray:
    import cv2
    import onnxruntime as ort
    from rclpy.serialization import deserialize_message  # noqa: F401

    gray = cv2.imdecode(np.frombuffer(img_msg.data, np.uint8), cv2.IMREAD_GRAYSCALE)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    x = cv2.resize(rgb, (LATENT_W * PATCH, LATENT_H * PATCH),
                   interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    inp = np.transpose((x - mean) / std, (2, 0, 1))[None].astype(np.float16)

    so = ort.SessionOptions()
    so.log_severity_level = 3
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    backbone = ort.InferenceSession(os.path.join(ART, 'dinov3s_backbone.onnx'),
                                    so, providers=providers)
    tokens = backbone.run(None, {'pixel_values': inp})[0]
    feat = tokens[:, 5:, :].transpose(0, 2, 1).reshape(1, 384, LATENT_H, LATENT_W).astype(np.float16)

    seg = ort.InferenceSession(os.path.join(ART, 'dinov3s_sem_seg_trail_v4.onnx'),
                               so, providers=providers)
    logits = seg.run(None, {'features': feat})[0].astype(np.float32)[0]
    e = np.exp(logits - logits.max(axis=0, keepdims=True))
    probs = e / e.sum(axis=0, keepdims=True)
    # trail_2.yaml: class 0 -> 0.0, class 1 (trail) -> 1.0.
    return cv2.resize(probs[1], (TRAV_W, TRAV_H), interpolation=cv2.INTER_LINEAR)


# ----------------------------------------------------------------------- main
def main() -> int:
    print(f'bag      : {BAG}')
    print(f'zip      : {ZIP}')
    print(f'artifacts: {ART}')

    static = load_static(ZIP)
    img, ci, cloud_msg, dt = read_real_sample()
    print(f'image    : {img.header.frame_id} stamp={img.header.stamp.sec}.{img.header.stamp.nanosec:09d}')
    print(f'camera   : {ci.width}x{ci.height} fx={ci.k[0]:.2f} fy={ci.k[4]:.2f} '
          f'cx={ci.k[2]:.2f} cy={ci.k[5]:.2f}')
    print(f'cloud    : {cloud_msg.header.frame_id} {cloud_msg.width} pts, image/cloud dt={dt*1000:.0f} ms')

    check('cloud/camera extrinsics found',
          'Body_T_Zed2Imu' in static and 'Zed2Imu_T_Zed2LeftCam' in static)

    T_cam_cloud = build_cam_from_cloud(static, cloud_msg.header.frame_id, ci.header.frame_id)
    print('T_camera<-lidar translation =', np.round(T_cam_cloud[:3, 3], 4))

    trav = run_sem_map(img)
    check('semantic image size', trav.shape == (TRAV_H, TRAV_W), f'{trav.shape}')
    check('semantic image non-degenerate',
          float(trav.std()) > 1e-3, f'mean={trav.mean():.3f} std={trav.std():.3f}')

    from sensor_msgs_py import point_cloud2
    pts = point_cloud2.read_points(cloud_msg, field_names=('x', 'y', 'z'), skip_nans=True)
    xyz = np.column_stack((pts['x'], pts['y'], pts['z'])).astype(np.float64)
    print(f'cloud points: {xyz.shape[0]}')

    # Independent projection sanity before handing to the node.
    cam = xyz @ T_cam_cloud[:3, :3].T + T_cam_cloud[:3, 3]
    valid = cam[:, 2] > 0
    sx, sy = TRAV_W / ci.width, TRAV_H / ci.height
    u = ci.k[0] * sx * cam[valid, 0] / cam[valid, 2] + ci.k[2] * sx
    v = ci.k[4] * sy * cam[valid, 1] / cam[valid, 2] + ci.k[5] * sy
    inb = (u >= 0) & (u < TRAV_W) & (v >= 0) & (v < TRAV_H)
    frac = float(inb.mean()) if inb.size else 0.0
    check('real points project into camera', frac > 0.25,
          f'{frac*100:.1f}% in-bounds of {int(valid.sum())} front points')

    import rclpy
    from genz_semantic_map.semantic_cloud_node import SemanticCloudNode

    out_dir = '/tmp/deveco/snail_semantic'
    os.makedirs(out_dir, exist_ok=True)
    from rclpy.time import Time

    rclpy.init(args=['--ros-args', '-p', f'output_dir:={out_dir}'])
    node = SemanticCloudNode()
    try:
        # Drive the real callback path: pending cloud + semantic image + TF.
        node.world_frame = cloud_msg.header.frame_id
        node.min_range = 1.0
        node.max_range = 80.0
        node.latest_trav = trav.astype(np.float32)
        node.latest_trav_shape = (TRAV_H, TRAV_W)
        node.latest_trav_stamp = Time.from_msg(img.header.stamp)
        node.latest_camera_info = ci
        node.pending_cloud = cloud_msg
        node.pending_cloud_time = Time.from_msg(cloud_msg.header.stamp)

        def fake_lookup(target: str, source: str, stamp) -> np.ndarray:
            t, s = target.lstrip('/'), source.lstrip('/')
            if t == s:
                return np.eye(4)
            if t == ci.header.frame_id.lstrip('/') and \
                    s == cloud_msg.header.frame_id.lstrip('/'):
                return T_cam_cloud
            raise AssertionError(f'unexpected TF {t} <- {s}')

        node._lookup_matrix = fake_lookup
        node._maybe_process()

        check('cloud consumed by _maybe_process', node.pending_cloud is None)
        check('one cloud fused through callbacks', node.frames_fused == 1,
              f'frames={node.frames_fused}')

        mx, mt = node._map_arrays()
        check('bridge produced a semantic map', mx.shape[0] > 1000, f'voxels={mx.shape[0]}')
        if mx.shape[0]:
            print(f'voxels    : {mx.shape[0]}, trav mean={mt.mean():.3f} '
                  f'std={mt.std():.3f}, >0.5={float((mt>0.5).mean())*100:.1f}%')
            print('bbox xyz  :', np.round(mx.min(0), 2), '->', np.round(mx.max(0), 2))

        node.output_dir = out_dir
        n = node._save()
        check('PCD/PLY written', n == mx.shape[0],
              f'{n} points -> {out_dir}/semantic_map.pcd')

        # Perturb the real extrinsic (rotate camera 10 deg) and confirm the
        # fusion result changes: proves the real extrinsics are actually used.
        node.voxels.clear()
        node.frames_fused = 0
        ang = math.radians(10.0)
        c, s = math.cos(ang), math.sin(ang)
        R = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        T_bad = T_cam_cloud.copy()
        T_bad[:3, :3] = R @ T_bad[:3, :3]
        node._fuse(xyz, T_bad, None)
        mx2, mt2 = node._map_arrays()
        changed = (mx2.shape[0] != mx.shape[0]
                   or abs(float(mt2.mean()) - float(mt.mean())) > 0.005)
        check('perturbed extrinsic changes the map', changed,
              f'base voxels={mx.shape[0]} trav={mt.mean():.3f} | '
              f'rotated voxels={mx2.shape[0]} trav={mt2.mean():.3f}')
    finally:
        node.voxels.clear()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    print()
    if FAILS:
        print('FAILED:', ', '.join(FAILS))
        return 1
    print('REAL SNAIL DATA CHECK PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
