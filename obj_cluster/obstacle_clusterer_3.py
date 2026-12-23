#!/usr/bin/env python3
"""Obstacle clusterer v3: one instance per camera.

Pipeline per frame: depth image -> 3D points -> range gate + voxel -> (optional)
floor removal -> Euclidean clustering -> size filter -> persistence tracking.

Outputs (ns = front / left / back / right):
  /obstacles/<ns>/boxes            Float32MultiArray: confirmed obstacles as
                                   [x_lo y_lo z_lo x_hi y_hi z_hi] * N in the DRONE BODY
                                   frame (x forward, y left, z up, metres, relative to
                                   the drone). This is what the follower plans with.
  /obstacles/<ns>/markers          RViz boxes (camera frame): green = confirmed
  /obstacles/<ns>/nearest_distance nearest confirmed point (m), inf if none

Run one per camera (ROS sourced, venv active). Mount position and facing direction
come from the camera name and match the model.sdf poses (front 0.12,0,0.2 yaw 0 ...):
    python3 obstacle_clusterer_v3.py --ros-args -p ns:=front -r __node:=cluster_front
    python3 obstacle_clusterer_v3.py --ros-args -p ns:=left  -r __node:=cluster_left
    (same for back and right)
Add -p cam_pitch_deg:=<tilt> if your cameras are tilted down.

Real RealSense: -p cloud_topic:=/camera/camera/depth/image_rect_raw
  -p info_topic:=/camera/camera/depth/camera_info -p forward_axis:=2 -p pixel_stride:=4
"""
import math
import time
from collections import deque

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Float32, Float32MultiArray
from visualization_msgs.msg import Marker, MarkerArray

# camera facing direction (deg, left positive) and mount position (x fwd, y left, z up) on the drone
MOUNTS = {
    "front": (0.0, (0.12, 0.0, 0.2)),
    "left": (90.0, (0.0, 0.12, 0.2)),
    "back": (180.0, (-0.12, 0.0, 0.2)),
    "right": (-90.0, (0.0, -0.12, 0.2)),
}


# --------------------------------------------------------------------------
# Core processing (pure numpy/scipy, no ROS)
# --------------------------------------------------------------------------
def preprocess(xyz, min_range, max_range, max_points, voxel, fwd=2):
    """Range-gate, cap the point count, and voxel-downsample an (N,3) array."""
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    z = xyz[:, fwd]
    xyz = xyz[(z > min_range) & (z < max_range)]
    if len(xyz) == 0:
        return xyz
    if len(xyz) > max_points:
        xyz = xyz[:: int(np.ceil(len(xyz) / max_points))]
    keys = np.floor(xyz / voxel).astype(np.int64)
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    flat = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]
    _, idx = np.unique(flat, return_index=True)
    return xyz[idx]


def cluster_points(pts, eps, min_points, min_extent):
    """Connected components of the eps-neighbour graph; small clusters are noise."""
    n = len(pts)
    if n < min_points:
        return []
    pairs = cKDTree(pts).query_pairs(eps, output_type="ndarray")
    if len(pairs) == 0:
        return []
    adj = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    n_comp, labels = connected_components(adj, directed=False)
    counts = np.bincount(labels, minlength=n_comp)
    clusters = []
    for lab in np.nonzero(counts >= min_points)[0]:
        c = pts[labels == lab]
        lo, hi = c.min(axis=0), c.max(axis=0)
        if (hi - lo).max() < min_extent:
            continue
        clusters.append({"n": int(len(c)), "centroid": c.mean(axis=0), "lo": lo, "hi": hi,
                         "min_dist": float(np.linalg.norm(c, axis=1).min())})
    return clusters


def remove_ground(pts, up, thickness=0.15, tol_deg=25.0, iters=60, min_inliers=40):
    """Remove the dominant roughly-horizontal plane (the floor). `up` = world-up in camera axes."""
    n = len(pts)
    if n < 3 * min_inliers:
        return pts
    rng = np.random.default_rng(0)
    pool = np.argsort(pts @ up)[: max(3, n // 2)]
    cos_tol = math.cos(math.radians(tol_deg))
    best, best_count = None, 0
    for _ in range(iters):
        a, b, c = pts[rng.choice(pool, 3, replace=False)]
        nrm = np.cross(b - a, c - a)
        norm = np.linalg.norm(nrm)
        if norm < 1e-6:
            continue
        nrm /= norm
        if abs(nrm @ up) < cos_tol:
            continue
        inl = np.abs((pts - a) @ nrm) < thickness
        cnt = int(inl.sum())
        if cnt > best_count:
            best, best_count = inl, cnt
    if best is None or best_count < min_inliers:
        return pts
    return pts[~best]


def box_to_body(lo, hi, forward_axis, pitch_deg, yaw_deg, mount):
    """Camera-frame box -> axis-aligned box in the drone body frame (x fwd, y left, z up).

    Steps: optical -> forward/left/up axes (RealSense only), undo the downward tilt,
    rotate by the camera's facing direction, add the mount position.
    Returns [x_lo, y_lo, z_lo, x_hi, y_hi, z_hi].
    """
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    if forward_axis != 0:  # optical frame: x right, y down, z forward
        corners = np.column_stack([corners[:, 2], -corners[:, 0], -corners[:, 1]])
    th, ps = math.radians(pitch_deg), math.radians(yaw_deg)
    ex = np.array([math.cos(th), 0.0, -math.sin(th)])  # camera forward, in body axes
    ey = np.array([0.0, 1.0, 0.0])
    ez = np.array([math.sin(th), 0.0, math.cos(th)])   # camera up, in body axes
    body = corners[:, :1] * ex + corners[:, 1:2] * ey + corners[:, 2:3] * ez
    c, s = math.cos(ps), math.sin(ps)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    body = body @ rot.T + np.asarray(mount, float)
    return np.concatenate([body.min(axis=0), body.max(axis=0)])


class Track:
    _next_id = 1

    def __init__(self, cluster, window):
        self.id = Track._next_id
        Track._next_id += 1
        self.cluster = cluster
        self.history = deque([True], maxlen=window)

    @property
    def seen_now(self):
        return self.history[-1]

    def confirmed(self, confirm):
        return sum(self.history) >= confirm


class Tracker:
    """Greedy nearest-centroid tracking so one-frame flickers never confirm."""

    def __init__(self, gate=0.3, window=5):
        self.gate = gate
        self.window = window
        self.tracks = []

    def update(self, clusters):
        cand = []
        for ti, t in enumerate(self.tracks):
            for ci, c in enumerate(clusters):
                d = float(np.linalg.norm(t.cluster["centroid"] - c["centroid"]))
                if d < self.gate:
                    cand.append((d, ti, ci))
        cand.sort()
        used_t, used_c = set(), set()
        for _, ti, ci in cand:
            if ti in used_t or ci in used_c:
                continue
            used_t.add(ti)
            used_c.add(ci)
            self.tracks[ti].cluster = clusters[ci]
            self.tracks[ti].history.append(True)
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.history.append(False)
        for ci, c in enumerate(clusters):
            if ci not in used_c:
                self.tracks.append(Track(c, self.window))
        self.tracks = [t for t in self.tracks if any(t.history)]
        return self.tracks


# --------------------------------------------------------------------------
# ROS 2 node
# --------------------------------------------------------------------------
DEFAULTS = {
    "ns": "front",               # front / left / back / right
    "cloud_topic": "",           # default: /cam_<ns>/depth_image
    "info_topic": "",            # default: /cam_<ns>/camera_info
    "use_depth": True,
    "pixel_stride": 2,           # use every Nth depth pixel
    "forward_axis": 0,           # 0 = Gazebo camera axes, 2 = RealSense optical axes
    "cam_pitch_deg": 0.0,        # tilt DOWN, degrees
    "cam_yaw_deg": -999.0,       # -999 = take facing direction and mount from the camera name
    "mount_x": 0.0, "mount_y": 0.0, "mount_z": 0.0,  # only used when cam_yaw_deg is set
    "min_range": 0.3,
    "max_range": 8.0,
    "max_points": 50000,
    "voxel": 0.08,
    "eps": 0.2,
    "min_points": 15,
    "min_extent": 0.3,
    "track_gate": 0.8,
    "window": 5,
    "confirm": 3,
    "process_hz": 10.0,
    "ground_filter": True,
    "ground_thickness": 0.15,
    "ground_tol_deg": 25.0,
    "show_tentative": False,
    "debug": False,              # True: print cluster sizes every 2 s
}


class ClusterNode(Node):
    def __init__(self):
        super().__init__("obstacle_clusterer")
        for name, default in DEFAULTS.items():
            self.declare_parameter(name, default)
        self.cfg = {name: self.get_parameter(name).value for name in DEFAULTS}
        c = self.cfg
        ns = c["ns"]

        if c["cam_yaw_deg"] > -900:
            self.yaw, self.mount = float(c["cam_yaw_deg"]), (c["mount_x"], c["mount_y"], c["mount_z"])
        elif ns in MOUNTS:
            self.yaw, self.mount = MOUNTS[ns]
        else:
            raise ValueError(f"unknown camera '{ns}': use front/left/back/right or set cam_yaw_deg and mount_x/y/z")
        self.pitch = float(c["cam_pitch_deg"])
        self.fa = int(c["forward_axis"])
        th = math.radians(self.pitch)
        if self.fa == 0:
            self.up = np.array([-math.sin(th), 0.0, math.cos(th)])
        else:
            self.up = np.array([0.0, -math.cos(th), -math.sin(th)])

        self.tracker = Tracker(c["track_gate"], int(c["window"]))
        self.last_t = 0.0
        self.stats = {"read": 0.0, "prep": 0.0, "cluster": 0.0, "frames": 0}
        self.last_log = time.monotonic()

        self.marker_pub = self.create_publisher(MarkerArray, f"/obstacles/{ns}/markers", 5)
        self.nearest_pub = self.create_publisher(Float32, f"/obstacles/{ns}/nearest_distance", 5)
        self.boxes_pub = self.create_publisher(Float32MultiArray, f"/obstacles/{ns}/boxes", 5)

        topic = c["cloud_topic"] or f"/cam_{ns}/depth_image"
        info = c["info_topic"] or f"/cam_{ns}/camera_info"
        self.K = None
        if c["use_depth"]:
            self.create_subscription(CameraInfo, info, self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image if c["use_depth"] else PointCloud2, topic, self.on_cloud, qos_profile_sensor_data)
        self.get_logger().info(f"[{ns}] listening on {topic}; facing {self.yaw:+.0f} deg, mount {tuple(self.mount)}")

    def on_info(self, msg):
        k = msg.k
        self.K = (float(k[0]), float(k[4]), float(k[2]), float(k[5]))

    def get_points(self, msg):
        if not self.cfg["use_depth"]:
            return point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"))
        if self.K is None:
            return None
        if msg.encoding == "32FC1":
            depth = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.step // 4)[:, : msg.width]
        elif msg.encoding == "16UC1":
            depth = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.step // 2)[:, : msg.width] * 0.001
        else:
            raise ValueError(f"unsupported depth encoding {msg.encoding}")
        s = int(self.cfg["pixel_stride"])
        fx, fy, cx, cy = self.K
        d = depth[::s, ::s].astype(np.float32)
        v, u = np.mgrid[0 : depth.shape[0] : s, 0 : depth.shape[1] : s]
        ok = np.isfinite(d) & (d > 0)
        z = d[ok]
        x = (u[ok] - cx) * z / fx
        y = (v[ok] - cy) * z / fy
        if self.fa == 0:  # Gazebo camera frame: x forward, y left, z up
            return np.column_stack([z, -x, -y]).astype(np.float32)
        return np.column_stack([x, y, z]).astype(np.float32)  # optical: z forward

    def on_cloud(self, msg):
        now = time.monotonic()
        if now - self.last_t < 1.0 / self.cfg["process_hz"]:
            return
        self.last_t = now
        c = self.cfg
        try:
            t0 = time.perf_counter()
            xyz = self.get_points(msg)
            if xyz is None:
                return
            t1 = time.perf_counter()
            pts = preprocess(xyz, c["min_range"], c["max_range"], c["max_points"], c["voxel"], self.fa)
            if c["ground_filter"]:
                pts = remove_ground(pts, self.up, c["ground_thickness"], c["ground_tol_deg"])
            t2 = time.perf_counter()
            clusters = cluster_points(pts, c["eps"], c["min_points"], c["min_extent"])
            t3 = time.perf_counter()
            tracks = self.tracker.update(clusters)
            self.publish(tracks, msg.header)
            if c["debug"]:
                self.get_logger().info(str([(cl["n"], np.round(cl["hi"] - cl["lo"], 2).tolist()) for cl in clusters]),
                                       throttle_duration_sec=2.0)
        except Exception as e:
            self.get_logger().error(f"Processing failed: {e}")
            return
        s = self.stats
        s["read"] += (t1 - t0) * 1000
        s["prep"] += (t2 - t1) * 1000
        s["cluster"] += (t3 - t2) * 1000
        s["frames"] += 1
        if time.monotonic() - self.last_log > 5.0 and s["frames"]:
            n = s["frames"]
            confirmed = sum(1 for t in tracks if t.seen_now and t.confirmed(c["confirm"]))
            self.get_logger().info(
                f"[{c['ns']}] avg ms: read {s['read']/n:.1f} | prep {s['prep']/n:.1f} | cluster {s['cluster']/n:.1f}"
                f" | points {len(pts)} | clusters {len(clusters)} | confirmed {confirmed}")
            self.stats = {"read": 0.0, "prep": 0.0, "cluster": 0.0, "frames": 0}
            self.last_log = time.monotonic()

    def publish(self, tracks, header):
        confirm = self.cfg["confirm"]
        life = Duration(sec=1, nanosec=0)
        arr = MarkerArray()
        clear = Marker()
        clear.header = header
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        nearest = float("inf")
        flat = []
        for t in tracks:
            if not t.seen_now:
                continue
            ok = t.confirmed(confirm)
            if not ok and not self.cfg["show_tentative"]:
                continue
            cl = t.cluster
            if ok:
                nearest = min(nearest, cl["min_dist"])
                flat.extend(float(v) for v in box_to_body(cl["lo"], cl["hi"], self.fa, self.pitch, self.yaw, self.mount))
            center = (cl["lo"] + cl["hi"]) / 2
            size = np.maximum(cl["hi"] - cl["lo"], 0.05)
            box = Marker()
            box.header = header
            box.ns = "confirmed" if ok else "tentative"
            box.id = t.id
            box.type = Marker.CUBE
            box.action = Marker.ADD
            box.lifetime = life
            box.pose.position.x, box.pose.position.y, box.pose.position.z = map(float, center)
            box.pose.orientation.w = 1.0
            box.scale.x, box.scale.y, box.scale.z = map(float, size)
            box.color.r, box.color.g, box.color.b = (0.1, 0.9, 0.2) if ok else (1.0, 0.85, 0.1)
            box.color.a = 0.55 if ok else 0.3
            arr.markers.append(box)
            if ok:
                label = Marker()
                label.header = header
                label.ns = "label"
                label.id = t.id
                label.type = Marker.TEXT_VIEW_FACING
                label.action = Marker.ADD
                label.lifetime = life
                label.pose.position.x, label.pose.position.y, label.pose.position.z = map(float, center)
                if self.fa == 0:
                    label.pose.position.z = float(cl["hi"][2] + 0.1)
                else:
                    label.pose.position.y = float(cl["lo"][1] - 0.1)
                label.pose.orientation.w = 1.0
                label.scale.z = 0.12
                label.color.r = label.color.g = label.color.b = label.color.a = 1.0
                label.text = f"#{t.id} {cl['min_dist']:.2f} m"
                arr.markers.append(label)
        self.marker_pub.publish(arr)
        self.nearest_pub.publish(Float32(data=float(nearest)))
        self.boxes_pub.publish(Float32MultiArray(data=flat))  # published every frame, even empty: "this camera is alive"


def main(args=None):
    rclpy.init(args=args)
    node = ClusterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
