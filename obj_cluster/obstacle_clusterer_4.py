#!/usr/bin/env python3
"""Obstacle clusterer v4: one instance per camera. Standalone (ROS 2 only).

Pipeline per frame: depth image -> range gate -> (optional) ground removal ->
connect neighbouring pixels with similar depth -> size filter -> merge nearby boxes ->
persistence tracking. Works directly on the depth image (no voxel grid, no KD-tree).

Outputs (ns = front / left / back / right), same as v3:
  /obstacles/<ns>/boxes            Float32MultiArray: confirmed boxes [x_lo y_lo z_lo x_hi y_hi z_hi] * N
                                   in the DRONE BODY frame (x forward, y left, z up, metres)
  /obstacles/<ns>/markers          RViz boxes (camera frame): green = confirmed
  /obstacles/<ns>/nearest_distance nearest confirmed box (m), inf if none
  /obstacles/<ns>/stats            Float32MultiArray, every processed frame, for live plots:
                                   [read_ms, prep_ms, cluster_ms, total_ms, points, clusters, confirmed]
  /obstacles/<ns>/points           (only while subscribed) the points being clustered, camera frame

Run, e.g.:
    python3 obstacle_clusterer_4.py --ros-args -p ns:=front -r __node:=cluster_front
Real RealSense: -p cloud_topic:=/camera/camera/depth/image_rect_raw
    -p info_topic:=/camera/camera/depth/camera_info -p forward_axis:=2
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
# Core processing (pure numpy/scipy, no ROS). Points are in OPTICAL axes here:
# x right, y down, z forward.
# --------------------------------------------------------------------------
def remove_ground(P, valid, up, thickness, tol_deg, rng, iters=60):
    """Mask out the dominant roughly-level plane below the camera. `up` = world-up in optical axes."""
    h = P @ up                                        # height relative to the camera
    low = P[valid & (h < -0.2)]
    if len(low) < 200:
        return valid
    sample = low[rng.choice(len(low), min(len(low), 800), replace=False)]
    tri = sample[rng.integers(0, len(sample), (iters, 3))]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(n, axis=1)
    ok = length > 1e-6
    n, a = n[ok] / length[ok, None], tri[ok, 0]
    level = np.abs(n @ up) > math.cos(math.radians(tol_deg))
    n, a = n[level], a[level]
    if len(n) == 0:
        return valid
    score = (np.abs(sample @ n.T - np.sum(a * n, axis=1)) < thickness).sum(axis=0)
    best = int(score.argmax())
    if score[best] < 0.25 * len(sample):
        return valid
    return valid & (np.abs((P - a[best]) @ n[best]) > thickness)


def merge_boxes(boxes, gap):
    """Repeatedly join boxes [lo, hi, pixels] whose 3D separation is below `gap`."""
    while len(boxes) > 1:
        lo = np.array([b[0] for b in boxes])
        hi = np.array([b[1] for b in boxes])
        sep = np.maximum(0, np.maximum(lo[:, None] - hi[None], lo[None] - hi[:, None]))
        i, j = np.nonzero(np.linalg.norm(sep, axis=2) < gap)
        count, label = connected_components(
            coo_matrix((np.ones(len(i)), (i, j)), shape=(len(boxes),) * 2), directed=False)
        if count == len(boxes):
            break
        boxes = [[lo[label == k].min(axis=0), hi[label == k].max(axis=0),
                  sum(boxes[m][2] for m in np.nonzero(label == k)[0])] for k in range(count)]
    return boxes


def detect(depth, K, c, up, rng, info):
    """depth: HxW metres. K=(fx, fy, cx, cy). Returns [lo, hi, pixels] boxes in optical axes."""
    fx, fy, cx, cy = K
    s = c["pixel_stride"]
    z = depth[::s, ::s].astype(np.float32)
    h, w = z.shape
    u = np.arange(w, dtype=np.float32) * s
    v = np.arange(h, dtype=np.float32)[:, None] * s
    P = np.dstack([(u - cx) * z / fx, (v - cy) * z / fy, z])
    valid = np.isfinite(z) & (z > c["min_range"]) & (z < c["max_range"])
    if c["ground_filter"]:
        valid = remove_ground(P, valid, up, c["ground_thickness"], c["ground_tol_deg"], rng)
    info.update(points=int(valid.sum()), xyz=P[valid], prep_done=time.perf_counter(),
                components=0, rejected=0)

    # join each pixel to its right and lower neighbour when their depths are similar
    idx = np.arange(h * w).reshape(h, w)
    limit = np.maximum(c["join_abs"], c["join_rel"] * np.nan_to_num(z))
    right = valid[:, :-1] & valid[:, 1:] & (np.abs(z[:, 1:] - z[:, :-1]) < limit[:, :-1])
    down = valid[:-1] & valid[1:] & (np.abs(z[1:] - z[:-1]) < limit[:-1])
    a = np.concatenate([idx[:, :-1][right], idx[:-1][down]])
    b = np.concatenate([idx[:, 1:][right], idx[1:][down]])
    _, labels = connected_components(
        coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(h * w,) * 2), directed=False)

    flat = np.nonzero(valid.ravel())[0]
    if len(flat) == 0:
        return []
    _, lab = np.unique(labels[flat], return_inverse=True)
    pts = P.reshape(-1, 3)[flat]
    count = np.bincount(lab)
    mean_z = np.bincount(lab, weights=pts[:, 2]) / count
    area = count * (mean_z * s) ** 2 / (fx * fy)       # visible area, m^2
    keep = (count >= c["min_pixels"]) & (area >= c["min_area"])
    info.update(components=len(count), rejected=int((~keep).sum()))

    order = np.argsort(lab, kind="stable")
    starts = np.r_[0, np.cumsum(count)[:-1]]
    lo = np.minimum.reduceat(pts[order], starts)
    hi = np.maximum.reduceat(pts[order], starts)
    boxes = [[lo[k], hi[k], int(count[k])] for k in np.nonzero(keep)[0]]
    return merge_boxes(boxes, c["merge_gap"])


def box_to_body(lo, hi, forward_axis, pitch_deg, yaw_deg, mount):
    """Camera-frame box -> axis-aligned box in the drone body frame (x fwd, y left, z up).
    Returns [x_lo, y_lo, z_lo, x_hi, y_hi, z_hi]."""
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    if forward_axis != 0:  # optical frame: x right, y down, z forward
        corners = np.column_stack([corners[:, 2], -corners[:, 0], -corners[:, 1]])
    th, ps = math.radians(pitch_deg), math.radians(yaw_deg)
    ex = np.array([math.cos(th), 0.0, -math.sin(th)])
    ey = np.array([0.0, 1.0, 0.0])
    ez = np.array([math.sin(th), 0.0, math.cos(th)])
    body = corners[:, :1] * ex + corners[:, 1:2] * ey + corners[:, 2:3] * ez
    cs, sn = math.cos(ps), math.sin(ps)
    rot = np.array([[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]])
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

    def __init__(self, gate=0.8, window=5):
        self.gate, self.window, self.tracks = gate, window, []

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
    "cloud_topic": "",           # depth image topic. default: /cam_<ns>/depth_image
    "info_topic": "",            # default: /cam_<ns>/camera_info
    "pixel_stride": 1,           # use every Nth depth pixel
    "forward_axis": 0,           # 0 = Gazebo camera frame, 2 = RealSense optical frame
    "cam_pitch_deg": 0.0,        # tilt DOWN, degrees
    "cam_yaw_deg": -999.0,       # -999 = take facing direction and mount from the camera name
    "mount_x": 0.0, "mount_y": 0.0, "mount_z": 0.0,  # only used when cam_yaw_deg is set
    "min_range": 0.3,
    "max_range": 60,
    "join_abs": 0.2,             # neighbouring pixels join if depth differs by less than this (m)...
    "join_rel": 0.05,            # ...or this fraction of the distance, whichever is larger
    "min_pixels": 8,             # a cluster needs at least this many pixels...
    "min_area": 0.005,           # ...and at least this visible area (m^2)
    "merge_gap": 0.6,            # boxes closer than this (m) become one obstacle
    "track_gate": 1.2,
    "window": 5,
    "confirm": 2,
    "process_hz": 10.0,
    "ground_filter": True,
    "ground_thickness": 0.12,
    "ground_tol_deg": 25.0,
    "show_tentative": False,
    "publish_points": True,      # publish /obstacles/<ns>/points, but only while something subscribes
    "stats_period": 0,           # seconds between averaged log lines (currently set to 0 = print every frame)
    "debug": False,              # True: print cluster sizes and rejection counts every 2 s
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
        self.up = np.array([0.0, -math.cos(th), -math.sin(th)])   # world-up in optical axes
        self.rng = np.random.default_rng(0)

        self.tracker = Tracker(c["track_gate"], int(c["window"]))
        self.last_t = 0.0
        self.stats = {"read": 0.0, "prep": 0.0, "cluster": 0.0, "frames": 0}
        self.last_log = time.monotonic()

        self.marker_pub = self.create_publisher(MarkerArray, f"/obstacles/{ns}/markers", 5)
        self.nearest_pub = self.create_publisher(Float32, f"/obstacles/{ns}/nearest_distance", 5)
        self.boxes_pub = self.create_publisher(Float32MultiArray, f"/obstacles/{ns}/boxes", 5)
        self.stats_pub = self.create_publisher(Float32MultiArray, f"/obstacles/{ns}/stats", 10)
        self.points_pub = self.create_publisher(PointCloud2, f"/obstacles/{ns}/points", qos_profile_sensor_data)

        topic = c["cloud_topic"] or f"/cam_{ns}/depth_image"
        info = c["info_topic"] or f"/cam_{ns}/camera_info"
        self.K = None
        self.create_subscription(CameraInfo, info, self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, topic, self.on_depth, qos_profile_sensor_data)
        self.get_logger().info(f"[{ns}] listening on {topic}; facing {self.yaw:+.0f} deg, mount {tuple(self.mount)}")

    def on_info(self, msg):
        k = msg.k
        self.K = (float(k[0]), float(k[4]), float(k[2]), float(k[5]))

    def read_depth(self, msg):
        if msg.encoding == "32FC1":
            return np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, :msg.width]
        if msg.encoding == "16UC1":
            d = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
            return d.astype(np.float32) * 0.001
        raise ValueError(f"unsupported depth encoding {msg.encoding}")

    def to_cluster(self, lo, hi, pixels):
        """Optical-axes box -> the node's frame (x forward for Gazebo, optical for RealSense)."""
        if self.fa == 0:
            lo, hi = np.array([lo[2], -hi[0], -hi[1]]), np.array([hi[2], -lo[0], -lo[1]])
        nearest = float(np.linalg.norm(np.clip(0, lo, hi)))   # distance to the box, not to a point
        return {"n": pixels, "lo": lo, "hi": hi, "centroid": (lo + hi) / 2, "min_dist": nearest}

    def on_depth(self, msg):
        now = time.monotonic()
        if self.K is None or now - self.last_t < 1.0 / self.cfg["process_hz"]:
            return
        self.last_t = now
        c = self.cfg
        try:
            info = {}
            t0 = time.perf_counter()
            depth = self.read_depth(msg)
            t1 = time.perf_counter()
            boxes = detect(depth, self.K, c, self.up, self.rng, info)
            clusters = [self.to_cluster(*b) for b in boxes]
            t3 = time.perf_counter()
            tracks = self.tracker.update(clusters)
            self.publish(tracks, msg.header)
            if c["publish_points"] and self.points_pub.get_subscription_count():
                xyz = info["xyz"]
                if self.fa == 0:
                    xyz = np.column_stack([xyz[:, 2], -xyz[:, 0], -xyz[:, 1]])
                self.points_pub.publish(point_cloud2.create_cloud_xyz32(msg.header, xyz))
            if c["debug"]:
                self.get_logger().info(
                    f"components {info['components']} (rejected {info['rejected']}) | "
                    + str([(cl["n"], np.round(cl["hi"] - cl["lo"], 2).tolist()) for cl in clusters]),
                    throttle_duration_sec=2.0)
        except Exception as e:
            self.get_logger().error(f"Processing failed: {e}")
            return
        confirmed = sum(1 for t in tracks if t.seen_now and t.confirmed(c["confirm"]))
        ms = ((t1 - t0) * 1000, (info["prep_done"] - t1) * 1000, (t3 - info["prep_done"]) * 1000)
        self.stats_pub.publish(Float32MultiArray(data=[*ms, sum(ms), float(info["points"]),
                                                        float(len(clusters)), float(confirmed)]))
        s = self.stats
        s["read"] += (t1 - t0) * 1000
        s["prep"] += (info["prep_done"] - t1) * 1000
        s["cluster"] += (t3 - info["prep_done"]) * 1000
        s["frames"] += 1
        if time.monotonic() - self.last_log >= c["stats_period"] and s["frames"]:
            n = s["frames"]
            self.get_logger().info(
                f"[{c['ns']}] avg ms: read {s['read']/n:.1f} | prep {s['prep']/n:.1f} | cluster {s['cluster']/n:.1f}"
                f" | points {info['points']} | clusters {len(clusters)} | confirmed {confirmed}")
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
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
