"""Multi-view semantic labelling of a GenZ-LIO SLAM map with real data.

Inputs (all real):
  * GenZ-LIO map saved as PCD (or the voxel-downsampled .npy we cached),
  * /Odometry recorded in a rosbag2 during the SLAM run,
  * the original rosbag2 with ZED left images + CameraInfo,
  * sensor extrinsics parsed from the sequence zip's tf_static.launch,
  * SemMap DINOv3 + trail decoder ONNX run on every selected image.

For each selected camera frame, the map points are projected into the camera
using that frame's interpolated SLAM pose; the traversability sampled at the
pixel is accumulated per point. The output is a semantic PCD (intensity = mean
traversability, rgb = colour ramp) plus a rendered PNG.

    source /opt/ros/humble/setup.bash && source install/setup.bash
    PYTHONPATH=<onnxruntime+cv2> python3 tools/offline_semantic_slam.py
"""
from __future__ import annotations

import math
import os
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

MAP_NPY = os.environ.get('MAP_NPY', '/tmp/snail_slam_down.npy')
ODOM_BAG = os.environ.get('ODOM_BAG', '/tmp/snail_odom')
IMG_BAG = os.environ.get('IMG_BAG', '/path/to/snail/data1_ros2')
ZIP = os.environ.get('SNAIL_ZIP', '/path/to/snail/data1.zip')
ART = os.environ.get(
    'SEM_MAP_ARTIFACTS',
    os.path.abspath(os.path.join(os.path.dirname(__file__), '../../sem_map/artifacts/onnx')),
)
OUT_DIR = os.environ.get('OUT_DIR', '/tmp/snail_semantic_slam')

IMG_TOPIC = '/zed2i/zed_node/left_raw/image_raw_gray/compressed'
CI_TOPIC = '/zed2i/zed_node/left_raw/camera_info'
LATENT_H, LATENT_W, PATCH = 20, 32, 16
TRAV_H, TRAV_W = 320, 512
IMG_STRIDE = int(os.environ.get('IMG_STRIDE', '10'))
MAP_VOX = float(os.environ.get('MAP_VOX', '0.5'))
MAX_RANGE = float(os.environ.get('MAX_RANGE', '60.0'))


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
        root = ET.fromstring(zf.read('tf_static.launch').decode('utf-8'))
    out = {}
    for node in root.iter('node'):
        a = node.get('args', '').split()
        if len(a) < 9:
            continue
        out[node.get('name')] = (a[7].lstrip('/'), a[8].lstrip('/'),
                                 quat_to_T(tuple(float(v) for v in a[:3]),
                                           tuple(float(v) for v in a[3:7])))
    return out


def T_imu_cam(static) -> np.ndarray:
    body_imu = static['Body_T_Mti3dk'][2]
    body_zedimu = static['Body_T_Zed2Imu'][2]
    zedimu_cam = static['Zed2Imu_T_Zed2LeftCam'][2]
    return np.linalg.inv(body_imu) @ body_zedimu @ zedimu_cam


def voxel_downsample(p: np.ndarray, vox: float) -> np.ndarray:
    xyz = p[:, :3]
    ok = np.isfinite(xyz).all(1)
    xyz = xyz[ok]
    keys = np.floor(xyz / vox).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return p[ok][idx]


def read_odom(path: str):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from nav_msgs.msg import Odometry
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id='sqlite3'),
           rosbag2_py.ConverterOptions('cdr', 'cdr'))
    ts, pos, quat = [], [], []
    while r.has_next():
        _, data, _ = r.read_next()
        o = deserialize_message(data, Odometry)
        st = o.header.stamp
        ts.append(st.sec + st.nanosec * 1e-9)
        p = o.pose.pose.position
        q = o.pose.pose.orientation
        pos.append((p.x, p.y, p.z))
        quat.append((q.x, q.y, q.z, q.w))
    return np.array(ts), np.array(pos), np.array(quat)


def interp_pose(ts, pos, quat, t) -> np.ndarray:
    i = int(np.searchsorted(ts, t))
    if i <= 0:
        i = 1
    if i >= len(ts):
        i = len(ts) - 1
    t0, t1 = ts[i - 1], ts[i]
    a = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
    a = float(np.clip(a, 0.0, 1.0))
    p = (1 - a) * pos[i - 1] + a * pos[i]
    q0, q1 = quat[i - 1], quat[i]
    if np.dot(q0, q1) < 0:
        q1 = -q1
    q = (1 - a) * q0 + a * q1
    q /= np.linalg.norm(q)
    return quat_to_T(p, q)


def load_images(bag: str):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo, CompressedImage
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='sqlite3'),
           rosbag2_py.ConverterOptions('cdr', 'cdr'))
    r.set_filter(rosbag2_py.StorageFilter(topics=[IMG_TOPIC, CI_TOPIC]))
    ci = None
    imgs = []
    count = 0
    while r.has_next():
        topic, data, _ = r.read_next()
        if topic == CI_TOPIC and ci is None:
            ci = deserialize_message(data, CameraInfo)
        elif topic == IMG_TOPIC:
            count += 1
            if count % IMG_STRIDE == 1:
                m = deserialize_message(data, CompressedImage)
                st = m.header.stamp
                imgs.append((st.sec + st.nanosec * 1e-9, bytes(m.data)))
        if ci is not None and len(imgs) >= 4000:
            break
    return ci, imgs


def infer_trav(data: bytes) -> np.ndarray:
    import cv2
    import onnxruntime as ort
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    x = cv2.resize(rgb, (LATENT_W * PATCH, LATENT_H * PATCH),
                   interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    inp = np.transpose((x - mean) / std, (2, 0, 1))[None].astype(np.float16)
    if not hasattr(infer_trav, '_sess'):
        so = ort.SessionOptions()
        so.log_severity_level = 3
        prov = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        infer_trav._sess = (
            ort.InferenceSession(os.path.join(ART, 'dinov3s_backbone.onnx'), so, providers=prov),
            ort.InferenceSession(os.path.join(ART, 'dinov3s_sem_seg_trail_v4.onnx'), so, providers=prov),
        )
    bb, seg = infer_trav._sess
    toks = bb.run(None, {'pixel_values': inp})[0]
    feat = toks[:, 5:, :].transpose(0, 2, 1).reshape(1, 384, LATENT_H, LATENT_W).astype(np.float16)
    logits = seg.run(None, {'features': feat})[0].astype(np.float32)[0]
    e = np.exp(logits - logits.max(axis=0, keepdims=True))
    probs = e / e.sum(axis=0, keepdims=True)
    return cv2.resize(probs[1], (TRAV_W, TRAV_H), interpolation=cv2.INTER_LINEAR)


def write_pcd(path: str, xyz: np.ndarray, trav: np.ndarray, rgb: np.ndarray) -> None:
    n = xyz.shape[0]
    header = (
        '# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n'
        'FIELDS x y z intensity rgb\nSIZE 4 4 4 4 4\nTYPE F F F F U\n'
        'COUNT 1 1 1 1 1\n'
        f'WIDTH {n}\nHEIGHT 1\nPOINTS {n}\nDATA binary\n'
    )
    with open(path, 'wb') as f:
        f.write(header.encode('ascii'))
        arr = np.empty((n, 5), dtype=np.float32)
        arr[:, :3] = xyz.astype(np.float32)
        arr[:, 3] = trav.astype(np.float32)
        arr[:, 4] = rgb.astype(np.uint32).view(np.float32)
        f.write(arr.tobytes())


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    static = load_static(ZIP)
    Timu_cam = T_imu_cam(static)
    print('T_imu<-cam translation', np.round(Timu_cam[:3, 3], 4))

    raw = np.load(MAP_NPY)
    pts = voxel_downsample(raw, MAP_VOX)
    xyz = pts[:, :3].astype(np.float64)
    print(f'map: {raw.shape[0]} -> {xyz.shape[0]} pts at {MAP_VOX} m')

    ts, pos, quat = read_odom(ODOM_BAG)
    print(f'odometry: {len(ts)} poses, {ts[-1]-ts[0]:.1f}s')

    ci, imgs = load_images(IMG_BAG)
    print(f'camera: {len(imgs)} selected frames (stride {IMG_STRIDE}), '
          f'{ci.width}x{ci.height}')
    sx, sy = TRAV_W / ci.width, TRAV_H / ci.height

    n = xyz.shape[0]
    sum_t = np.zeros(n, dtype=np.float32)
    cnt = np.zeros(n, dtype=np.uint16)

    pos_map = pos
    for k, (t, data) in enumerate(imgs):
        if t < ts[0] or t > ts[-1]:
            continue
        T_map_imu = interp_pose(ts, pos, quat, t)
        T_map_cam = T_map_imu @ Timu_cam
        Rcw = T_map_cam[:3, :3].T
        tcw = -Rcw @ T_map_cam[:3, 3]

        # Only points near the camera are worth projecting.
        d2 = np.sum((xyz - T_map_cam[:3, 3]) ** 2, axis=1)
        near = d2 < MAX_RANGE * MAX_RANGE
        cam = xyz[near] @ Rcw.T + tcw
        z = cam[:, 2]
        front = z > 0.5
        if not np.any(front):
            continue
        cam = cam[front]
        idx_near = np.flatnonzero(near)[front]

        u = ci.k[0] * sx * cam[:, 0] / cam[:, 2] + ci.k[2] * sx
        v = ci.k[4] * sy * cam[:, 1] / cam[:, 2] + ci.k[5] * sy
        ui = np.floor(u + 0.5).astype(np.int64)
        vi = np.floor(v + 0.5).astype(np.int64)
        inb = (ui >= 0) & (ui < TRAV_W) & (vi >= 0) & (vi < TRAV_H)
        if not np.any(inb):
            continue

        trav = infer_trav(data)
        vals = trav[vi[inb], ui[inb]]
        sel = idx_near[inb]
        np.add.at(sum_t, sel, vals.astype(np.float32))
        np.add.at(cnt, sel, 1)

        if (k + 1) % 25 == 0:
            print(f'  {k+1}/{len(imgs)} frames, labelled {int((cnt>0).sum())} pts')

    seen = cnt > 0
    mean_t = np.zeros(n, dtype=np.float32)
    mean_t[seen] = sum_t[seen] / cnt[seen]
    print(f'labelled {int(seen.sum())} / {n} points '
          f'({100.0*seen.mean():.1f}%), mean trav={float(mean_t[seen].mean()):.3f}')

    r = np.clip(2 * (1 - mean_t), 0, 1)
    g = np.clip(2 * mean_t, 0, 1)
    rgb = ((r * 255).astype(np.uint32) << 16) | ((g * 255).astype(np.uint32) << 8)

    keep = seen
    pcd = os.path.join(OUT_DIR, 'semantic_slam_map.pcd')
    write_pcd(pcd, xyz[keep], mean_t[keep], rgb[keep])
    print('saved', pcd)

    # Render.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    z = xyz[:, 2]
    fig = plt.figure(figsize=(16, 7), dpi=130)
    ax1 = fig.add_subplot(121)
    sc = ax1.scatter(xyz[keep, 0], xyz[keep, 1], c=mean_t[keep], s=1.0,
                     cmap='RdYlGn', vmin=0, vmax=1, alpha=0.8)
    ax1.plot(pos_map[:, 0], pos_map[:, 1], '-', color='blue', lw=1.4, label='trajectory')
    ax1.set_title('Semantic SLAM map (BEV), colour = mean traversability')
    ax1.set_xlabel('x [m]'); ax1.set_ylabel('y [m]'); ax1.set_aspect('equal'); ax1.grid(alpha=.3)
    ax1.legend(fontsize=8)
    plt.colorbar(sc, ax=ax1, fraction=0.046, pad=0.04)
    ax2 = fig.add_subplot(122)
    sc2 = ax2.scatter(xyz[keep, 0], xyz[keep, 1], c=z[keep], s=1.0,
                      cmap='viridis', vmin=-5, vmax=25, alpha=0.7)
    ax2.set_title('Same map, colour = height')
    ax2.set_xlabel('x [m]'); ax2.set_ylabel('y [m]'); ax2.set_aspect('equal'); ax2.grid(alpha=.3)
    plt.colorbar(sc2, ax=ax2, fraction=0.046, pad=0.04)
    png = os.path.join(OUT_DIR, 'semantic_slam_map_view.png')
    fig.tight_layout()
    fig.savefig(png)
    print('saved', png)
    return 0


if __name__ == '__main__':
    sys.exit(main())
