"""Multi-view RGB semantic labelling of the NTU loop2 SLAM map.

Uses only real data:
  * GenZ-LIO SLAM map (/livox points registered by real odometry),
  * /Odometry recorded during the SLAM run,
  * real RGB frames from the converted NTU bag,
  * NTU calib_livox_to_rgb (LiDAR and IMU share livox_frame, so this is also
    the IMU->RGB extrinsic),
  * SemMap DINOv3 + trail_v4 ONNX.
"""
from __future__ import annotations

import os
import sys
import zipfile

import numpy as np

MAP_NPY = os.environ.get('MAP_NPY', '/tmp/ntu_loop2_map.npy')
ODOM_BAG = os.environ.get('ODOM_BAG', '/tmp/ntu_loop2_odom')
IMG_BAG = os.environ.get('IMG_BAG', '/tmp/ntu_loop2_conv')
CALIB = os.environ.get('NTU_CALIB', '/path/to/ntu/calib.zip')
ART = os.environ.get(
    'SEM_MAP_ARTIFACTS',
    os.path.abspath(os.path.join(os.path.dirname(__file__), '../src/sem_map/artifacts/onnx')),
)
OUT = os.environ.get('OUT_DIR', '/tmp/ntu_semantic_slam')
IMG_TOPIC = '/rgb_cam/image_raw/compressed'
CI_TOPIC = '/camera/color/camera_info'
LATENT_H, LATENT_W, PATCH = 20, 32, 16
TRAV_H, TRAV_W = 320, 512
STRIDE = int(os.environ.get('IMG_STRIDE', '30'))
MAX_RANGE = float(os.environ.get('MAX_RANGE', '60.0'))
MAP_VOX = float(os.environ.get('MAP_VOX', '0.4'))


def quat_to_T(t, q):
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


def T_imu_rgb(calib_zip):
    with zipfile.ZipFile(calib_zip) as zf:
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


def read_odom(path):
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
        p, q = o.pose.pose.position, o.pose.pose.orientation
        pos.append((p.x, p.y, p.z))
        quat.append((q.x, q.y, q.z, q.w))
    return np.array(ts), np.array(pos), np.array(quat)


def interp_pose(ts, pos, quat, t):
    i = int(np.searchsorted(ts, t))
    if i <= 0:
        i = 1
    if i >= len(ts):
        i = len(ts) - 1
    a = 0.0 if ts[i] == ts[i - 1] else (t - ts[i - 1]) / (ts[i] - ts[i - 1])
    a = float(np.clip(a, 0.0, 1.0))
    p = (1 - a) * pos[i - 1] + a * pos[i]
    q0, q1 = quat[i - 1], quat[i]
    if np.dot(q0, q1) < 0:
        q1 = -q1
    q = (1 - a) * q0 + a * q1
    q /= np.linalg.norm(q)
    return quat_to_T(p, q)


def load_images(bag):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo, CompressedImage
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='sqlite3'),
           rosbag2_py.ConverterOptions('cdr', 'cdr'))
    r.set_filter(rosbag2_py.StorageFilter(topics=[IMG_TOPIC, CI_TOPIC]))
    ci = None
    imgs = []
    n = 0
    while r.has_next():
        topic, data, _ = r.read_next()
        if topic == CI_TOPIC and ci is None:
            ci = deserialize_message(data, CameraInfo)
        elif topic == IMG_TOPIC:
            n += 1
            if n % STRIDE == 1:
                m = deserialize_message(data, CompressedImage)
                st = m.header.stamp
                imgs.append((st.sec + st.nanosec * 1e-9, bytes(m.data)))
    return ci, imgs


def infer_trav(data: bytes) -> np.ndarray:
    import cv2
    import onnxruntime as ort
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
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


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    T = T_imu_rgb(CALIB)
    pts = np.load(MAP_NPY).astype(np.float64)
    keys = np.floor(pts / MAP_VOX).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    xyz = pts[idx]
    print(f'map {pts.shape[0]} -> {xyz.shape[0]} pts at {MAP_VOX} m')

    ts, pos, quat = read_odom(ODOM_BAG)
    print(f'odometry {len(ts)} poses, {ts[-1]-ts[0]:.1f}s')
    ci, imgs = load_images(IMG_BAG)
    print(f'rgb frames {len(imgs)}, camera {ci.width}x{ci.height}')
    sx, sy = TRAV_W / ci.width, TRAV_H / ci.height

    n = xyz.shape[0]
    sum_t = np.zeros(n, np.float32)
    cnt = np.zeros(n, np.uint16)
    for k, (t, data) in enumerate(imgs):
        if t < ts[0] or t > ts[-1]:
            continue
        T_map_imu = interp_pose(ts, pos, quat, t)
        T_map_cam = T_map_imu @ T
        Rcw = T_map_cam[:3, :3].T
        tcw = -Rcw @ T_map_cam[:3, 3]
        d2 = np.sum((xyz - T_map_cam[:3, 3]) ** 2, axis=1)
        near = d2 < MAX_RANGE * MAX_RANGE
        cam = xyz[near] @ Rcw.T + tcw
        front = cam[:, 2] > 0.5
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
    mean_t = np.zeros(n, np.float32)
    mean_t[seen] = sum_t[seen] / cnt[seen]
    print(f'labelled {int(seen.sum())}/{n} ({100*seen.mean():.1f}%), '
          f'mean trav={float(mean_t[seen].mean()):.3f}, >0.5={100*float((mean_t[seen]>0.5).mean()):.1f}%')

    r = np.clip(2 * (1 - mean_t), 0, 1)
    g = np.clip(2 * mean_t, 0, 1)
    rgb = ((r * 255).astype(np.uint32) << 16) | ((g * 255).astype(np.uint32) << 8)
    header = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n'
              'FIELDS x y z intensity rgb\nSIZE 4 4 4 4 4\nTYPE F F F F U\n'
              'COUNT 1 1 1 1 1\n' f'WIDTH {int(seen.sum())}\nHEIGHT 1\nPOINTS {int(seen.sum())}\nDATA binary\n')
    arr = np.empty((int(seen.sum()), 5), np.float32)
    arr[:, :3] = xyz[seen]
    arr[:, 3] = mean_t[seen]
    arr[:, 4] = rgb[seen].astype(np.uint32).view(np.float32)
    with open(os.path.join(OUT, 'semantic_slam_map.pcd'), 'wb') as f:
        f.write(header.encode('ascii')); f.write(arr.tobytes())
    np.save(os.path.join(OUT, 'labelled_points.npy'),
            np.column_stack((xyz[seen], mean_t[seen])))
    print('saved', os.path.join(OUT, 'semantic_slam_map.pcd'))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keep = seen
    step = max(1, int(keep.sum() / 800000))
    ids = np.flatnonzero(keep)[::step]
    fig = plt.figure(figsize=(18, 7), dpi=130)
    ax1 = fig.add_subplot(121)
    sc = ax1.scatter(xyz[ids, 0], xyz[ids, 1], c=mean_t[ids], s=0.7,
                     cmap='RdYlGn', vmin=0, vmax=1, alpha=0.8)
    ax1.plot(pos[:, 0], pos[:, 1], '-', color='blue', lw=1.2, label='trajectory')
    ax1.set_title('NTU loop2 semantic SLAM (BEV), colour = traversability')
    ax1.set_xlabel('x [m]'); ax1.set_ylabel('y [m]'); ax1.set_aspect('equal'); ax1.grid(alpha=.3); ax1.legend(fontsize=8)
    plt.colorbar(sc, ax=ax1, fraction=0.046, pad=0.04)
    ax2 = fig.add_subplot(122)
    sc2 = ax2.scatter(xyz[ids, 0], xyz[ids, 1], c=xyz[ids, 2], s=0.7,
                      cmap='viridis', vmin=-2, vmax=30, alpha=0.7)
    ax2.set_title('Same map, colour = height')
    ax2.set_xlabel('x [m]'); ax2.set_ylabel('y [m]'); ax2.set_aspect('equal'); ax2.grid(alpha=.3)
    plt.colorbar(sc2, ax=ax2, fraction=0.046, pad=0.04)
    fig.tight_layout()
    png = os.path.join(OUT, 'semantic_slam_view.png')
    fig.savefig(png)
    print('saved', png)
    return 0


if __name__ == '__main__':
    sys.exit(main())
