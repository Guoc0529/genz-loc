"""Convert an NTU ROS1 bag to ROS2, turning Livox CustomMsg into PointCloud2.

The NTU bags are ROS1 and publish Livox ``livox_ros_driver/msg/CustomMsg``,
which this GenZ-LIO build does not link against. This converter writes a ROS2
bag with:

  /livox/points                      sensor_msgs/PointCloud2 (x,y,z,intensity,offset_time,ring)
  /livox/imu                         sensor_msgs/Imu
  /rgb_cam/image_raw/compressed      sensor_msgs/CompressedImage
  /camera/color/camera_info          sensor_msgs/CameraInfo (from calib_cam_rgb.txt)

Usage:
    python3 tools/ntu_ros1_to_ros2.py SRC.bag DST_DIR \
        [--calib /path/to/ntu/calib.zip]

No ROS installation is required; it uses the ``rosbags`` library.
"""
from __future__ import annotations

import argparse
import io
import os
import zipfile

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore, get_types_from_msg


def build_typestores(bag: str):
    ts_in = get_typestore(Stores.ROS1_NOETIC)
    with Reader(bag) as r:
        for c in r.connections:
            try:
                ts_in.register(get_types_from_msg(c.msgdef, c.msgtype))
            except Exception:
                pass
    return ts_in, get_typestore(Stores.ROS2_HUMBLE)


def read_rgb_calib(zip_path: str):
    with zipfile.ZipFile(zip_path) as zf:
        text = zf.read('calib/calib_cam_rgb.txt').decode('utf-8')
    vals = {}
    for line in text.splitlines():
        if ':' not in line:
            continue
        key, rest = line.split(':', 1)
        vals[key.strip()] = [float(x) for x in rest.split()]
    w, h = vals['S_00']
    k = vals['K_00']
    d = vals.get('D_00', [0.0] * 5)
    return int(w), int(h), k, d


def make_header(ts_out, stamp, frame_id):
    Time = ts_out.types['builtin_interfaces/msg/Time']
    Header = ts_out.types['std_msgs/msg/Header']
    return Header(stamp=Time(sec=int(stamp.sec), nanosec=int(stamp.nanosec)), frame_id=frame_id)


def make_camera_info(ts_out, frame_id, w, h, k, d):
    CameraInfo = ts_out.types['sensor_msgs/msg/CameraInfo']
    RegionOfInterest = ts_out.types['sensor_msgs/msg/RegionOfInterest']
    Time = ts_out.types['builtin_interfaces/msg/Time']
    Header = ts_out.types['std_msgs/msg/Header']
    header = Header(stamp=Time(sec=0, nanosec=0), frame_id=frame_id)
    return CameraInfo(
        header=header, height=h, width=w, distortion_model='plumb_bob',
        d=np.array(d, dtype=np.float64),
        k=np.array(k, dtype=np.float64),
        r=np.array([1, 0, 0, 0, 1, 0, 0, 0, 1], dtype=np.float64),
        p=np.array([k[0], 0, k[2], 0, 0, k[4], k[5], 0, 0, 0, 1, 0], dtype=np.float64),
        binning_x=0, binning_y=0,
        roi=RegionOfInterest(x_offset=0, y_offset=0, height=0, width=0, do_rectify=False),
    )


def custom_to_cloud(ts_out, msg) -> object:
    pts = msg.points
    n = len(pts)
    dt = np.dtype([
        ('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'),
        ('offset_time', '<u4'), ('ring', '<u2'), ('_pad', '<u2'),
    ])
    arr = np.empty(n, dtype=dt)
    arr['x'] = np.fromiter((p.x for p in pts), '<f4', n)
    arr['y'] = np.fromiter((p.y for p in pts), '<f4', n)
    arr['z'] = np.fromiter((p.z for p in pts), '<f4', n)
    arr['intensity'] = np.fromiter((p.reflectivity for p in pts), '<f4', n)
    arr['offset_time'] = np.fromiter((p.offset_time for p in pts), '<u4', n)
    arr['ring'] = np.fromiter((p.line for p in pts), '<u2', n)
    arr['_pad'] = 0

    PointCloud2 = ts_out.types['sensor_msgs/msg/PointCloud2']
    PointField = ts_out.types['sensor_msgs/msg/PointField']
    fields = [
        PointField(name='x', offset=0, datatype=7, count=1),
        PointField(name='y', offset=4, datatype=7, count=1),
        PointField(name='z', offset=8, datatype=7, count=1),
        PointField(name='intensity', offset=12, datatype=7, count=1),
        PointField(name='offset_time', offset=16, datatype=6, count=1),
        PointField(name='ring', offset=20, datatype=4, count=1),
    ]
    return PointCloud2(
        header=make_header(ts_out, msg.header.stamp, msg.header.frame_id or 'livox_frame'),
        height=1, width=n, fields=fields, is_bigendian=False,
        point_step=24, row_step=24 * n, data=arr.view(np.uint8).reshape(-1),
        is_dense=False,
    )


def convert(src: str, dst: str, calib_zip: str) -> None:
    ts_in, ts_out = build_typestores(src)
    Imu = ts_out.types['sensor_msgs/msg/Imu']
    CompressedImage = ts_out.types['sensor_msgs/msg/CompressedImage']
    Quaternion = ts_out.types['geometry_msgs/msg/Quaternion']
    Vector3 = ts_out.types['geometry_msgs/msg/Vector3']

    w, h, k, d = read_rgb_calib(calib_zip)

    with Reader(src) as r, Writer(dst) as wr:
        conns = {}
        for c in r.connections:
            if c.topic == '/livox/lidar':
                conns[c.topic] = wr.add_connection('/livox/points', 'sensor_msgs/msg/PointCloud2', typestore=ts_out)
            elif c.topic == '/livox/imu':
                conns[c.topic] = wr.add_connection('/livox/imu', 'sensor_msgs/msg/Imu', typestore=ts_out)
            elif c.topic == '/rgb_cam/image_raw/compressed':
                conns[c.topic] = wr.add_connection(c.topic, 'sensor_msgs/msg/CompressedImage', typestore=ts_out)
        cam_conn = wr.add_connection('/camera/color/camera_info', 'sensor_msgs/msg/CameraInfo', typestore=ts_out)
        cam_info = make_camera_info(ts_out, 'rgb_cam', w, h, k, d)
        first_ns = None

        for c in r.connections:
            if c.topic not in conns:
                continue
            for conn, t_ns, raw in r.messages(connections=[c]):
                m = ts_in.deserialize_ros1(raw, conn.msgtype)
                stamp_ns = int(m.header.stamp.sec) * 10**9 + int(m.header.stamp.nanosec)
                if first_ns is None:
                    first_ns = stamp_ns
                if c.topic == '/livox/lidar':
                    msg = custom_to_cloud(ts_out, m)
                    wr.write(conns[c.topic], stamp_ns,
                             ts_out.serialize_cdr(msg, 'sensor_msgs/msg/PointCloud2'))
                elif c.topic == '/livox/imu':
                    msg = Imu(
                        header=make_header(ts_out, m.header.stamp, m.header.frame_id),
                        orientation=Quaternion(x=m.orientation.x, y=m.orientation.y,
                                               z=m.orientation.z, w=m.orientation.w),
                        orientation_covariance=np.array(m.orientation_covariance, dtype=np.float64),
                        angular_velocity=Vector3(x=m.angular_velocity.x, y=m.angular_velocity.y,
                                                 z=m.angular_velocity.z),
                        angular_velocity_covariance=np.array(m.angular_velocity_covariance, dtype=np.float64),
                        linear_acceleration=Vector3(x=m.linear_acceleration.x, y=m.linear_acceleration.y,
                                                    z=m.linear_acceleration.z),
                        linear_acceleration_covariance=np.array(m.linear_acceleration_covariance, dtype=np.float64),
                    )
                    wr.write(conns[c.topic], stamp_ns, ts_out.serialize_cdr(msg, 'sensor_msgs/msg/Imu'))
                elif c.topic == '/rgb_cam/image_raw/compressed':
                    msg = CompressedImage(
                        header=make_header(ts_out, m.header.stamp, m.header.frame_id),
                        format=str(m.format), data=np.frombuffer(bytes(m.data), np.uint8),
                    )
                    wr.write(conns[c.topic], stamp_ns,
                             ts_out.serialize_cdr(msg, 'sensor_msgs/msg/CompressedImage'))
        # One CameraInfo is enough; timestamp it at the first message.
        wr.write(cam_conn, first_ns or 0,
                 ts_out.serialize_cdr(cam_info, 'sensor_msgs/msg/CameraInfo'))

    print(f'converted {src} -> {dst}')
    print(f'  rgb calib {w}x{h} fx={k[0]:.2f} fy={k[4]:.2f} cx={k[2]:.2f} cy={k[5]:.2f}')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--calib', default='/path/to/ntu/calib.zip')
    a = ap.parse_args()
    convert(a.src, a.dst, a.calib)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
