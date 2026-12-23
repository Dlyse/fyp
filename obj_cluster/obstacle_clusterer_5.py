#!/usr/bin/env python3
"""Obstacle clusterer v5: one instance per camera. Standalone (ROS 2 only).

Pipeline per frame: depth image -> range gate -> (optional) ground removal ->
connect neighbouring pixels with similar depth -> size filter -> group nearby components ->
trace each group's shape as a handful of small boxes (voxelise + merge) -> persistence tracking.
v5: each obstacle is a cloud of tight sub-boxes that follows its silhouette instead of one
best-fit box (set trace_shape:=false for the old v4 behaviour). Works directly on the depth image (no voxel grid, no KD-tree).

Outputs (ns = front / left / back / right), same topics as v3/v4:
  /obstacles/<ns>/boxes            Float32MultiArray: confirmed boxes [x_lo y_lo z_lo x_hi y_hi z_hi] * N
                                   (v5: N is now the number of sub-boxes, several per obstacle)
                                   in the DRONE BODY frame (x forward, y left, z up, metres)
  /obstacles/<ns>/markers          RViz boxes (camera frame): green = confirmed
  /obstacles/<ns>/nearest_distance nearest confirmed box (m), inf if none
  /obstacles/<ns>/stats            Float32MultiArray, every processed frame, for live plots:
                                   [read_ms, prep_ms, cluster_ms, total_ms, points, clusters, confirmed]
  /obstacles/<ns>/points           (only while subscribed) the points being clustered, camera frame

Run, e.g.:
    python3 obstacle_clusterer_5.py --ros-args -p ns:=front -r __node:=cluster_front
Real RealSense: -p cloud_topic:=/camera/camera/depth/image_rect_raw
    -p info_topic:=/camera/camera/depth/camera_info -p forward_axis:=2

Frame stabilisation (v5): give it the drone's attitude and it removes roll/pitch from the depth points
before anything else, so the ground filter, the clustering and the published boxes all see a LEVEL world:
    -p attitude_topic:=/odom -p attitude_type:=odom        (nav_msgs/Odometry)
    -p attitude_topic:=/imu  -p attitude_type:=imu         (sensor_msgs/Imu)
    -p attitude_topic:=/fmu/out/vehicle_attitude -p attitude_type:=px4_attitude   (px4_msgs, PX4 uXRCE-DDS)
    -p attitude_topic:=/fmu/out/vehicle_odometry -p attitude_type:=px4_odom       (px4_msgs)
  The px4_* types need your px4_msgs workspace sourced (same version as the PX4 firmware); they are always read
  as PX4 FRD/NED, whatever attitude_convention says.
With attitude_topic unset (default) nothing changes. Boxes are then in the gravity-aligned body frame
(same as the body frame when the drone is level; yaw is kept). RViz markers / points are drawn in the
stabilised frame, so they can look slightly rotated against the camera's TF when the drone is tilted.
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
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Float32, Float32MultiArray
from visualization_msgs.msg import Marker, MarkerArray

try:                                    # PX4 messages: only needed for attitude_type px4_attitude / px4_odom
    from px4_msgs.msg import VehicleAttitude, VehicleOdometry
except ImportError:
    VehicleAttitude = VehicleOdometry = None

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
def remove_ground(P, valid, up, thickness, tol_deg, rng, min_drop=0.05, iters=60):
    """Mask out the dominant roughly-level plane below the camera. `up` = world-up in optical axes."""
    up32 = np.asarray(up, np.float32)                 # keep everything float32: float64 would copy the whole image
    h = P @ up32                                      # height relative to the camera
    cand = np.flatnonzero((valid & (h < -min_drop)).ravel())   # plane candidates: at least min_drop below the camera
    if len(cand) < 200:
        return valid
    sample = P.reshape(-1, 3)[cand[rng.choice(len(cand), min(len(cand), 800), replace=False)]].astype(np.float64)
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
    nb = n[best].astype(np.float32)
    return valid & (np.abs(P @ nb - np.float32(a[best] @ n[best])) > thickness)   # one pass, no (P - a) temporary


def merge_boxes(boxes, gap):
    """Repeatedly join boxes [lo, hi, pixels, members] whose 3D separation is below `gap`.
    `members` = ids of the connected components inside; they are concatenated on merge."""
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
                  sum(boxes[m][2] for m in np.nonzero(label == k)[0]),
                  [x for m in np.nonzero(label == k)[0] for x in boxes[m][3]]] for k in range(count)]
    return boxes


def merge_runs(boxes, ax):
    """boxes: rows [ilo(3), ihi(3), flo(3), fhi(3)]. Join boxes that touch along grid axis `ax`
    and have identical extents on the other two axes. Boxes sharing those extents never overlap along `ax`
    (they come from disjoint voxels), so after sorting, a box continues a run iff it starts right after the previous one."""
    o1, o2 = [i for i in range(3) if i != ax]
    b = boxes[np.lexsort((boxes[:, ax], boxes[:, 3 + o2], boxes[:, o2], boxes[:, 3 + o1], boxes[:, o1]))]
    cols = [o1, o2, 3 + o1, 3 + o2]
    same = (b[1:, cols] == b[:-1, cols]).all(axis=1) & (b[1:, ax] <= b[:-1, 3 + ax] + 1)
    starts = np.r_[0, np.flatnonzero(~same) + 1]
    out = b[starts].copy()
    out[:, 3 + ax] = b[np.r_[starts[1:], len(b)] - 1, 3 + ax]
    out[:, 6:9] = np.minimum.reduceat(b[:, 6:9], starts)
    out[:, 9:12] = np.maximum.reduceat(b[:, 9:12], starts)
    return out


def trace_shape(pts, voxel, min_pts, max_parts, max_points=20000, bounds=None):
    """Rough silhouette of a point cloud as a few tight boxes [(lo, hi), ...].
    Snap points to a voxel grid, drop voxels with < min_pts points (edge noise), then greedily join
    touching voxels into bigger boxes. Each box is shrunk to the real extent of its points, so it
    does not inflate to the grid cell. If there are too many boxes the grid is coarsened (regrouping the
    voxel table, not the points). bounds = (lo, hi) of the whole cloud if the caller already has it."""
    full = pts

    def whole():
        return [(full.min(axis=0), full.max(axis=0))] if bounds is None else [(bounds[0], bounds[1])]

    if len(pts) < 2:
        return whole()
    if len(pts) > max_points:                 # big close-up objects: thin the cloud, it is plenty for a silhouette
        step = -(-len(pts) // max_points)
        pts = pts[::step]
        min_pts = max(1, min_pts // step)

    q = np.floor(pts / voxel).astype(np.int64)                 # voxel coordinates of every point
    if bounds is None:
        qmin, qmax = q.min(axis=0), q.max(axis=0)
    else:                                                      # same grid maths on the known bounds: no pass over the points
        qmin = np.floor(bounds[0] / voxel).astype(np.int64)
        qmax = np.floor(bounds[1] / voxel).astype(np.int64)
    dims = qmax - qmin + 1
    key = ((q[:, 0] - qmin[0]) * dims[1] + (q[:, 1] - qmin[1])) * dims[2] + (q[:, 2] - qmin[2])   # one int per voxel
    order = np.argsort(key, kind="stable")
    sk = key[order]
    st = np.r_[0, np.flatnonzero(sk[1:] != sk[:-1]) + 1]
    cnt = np.diff(np.r_[st, len(sk)])
    sp = pts[order]
    uq = q[order[st]]                                          # the voxel table: coordinates, point count, tight extents
    vlo = np.minimum.reduceat(sp, st)
    vhi = np.maximum.reduceat(sp, st)

    for _ in range(4):
        keep = cnt >= min_pts
        if not keep.any():
            return whole()
        g = uq[keep]
        g = g - g.min(axis=0)
        boxes = np.hstack([g, g, vlo[keep], vhi[keep]]).astype(np.float64)
        for ax in (1, 0, 2):                  # y (vertical) first: columns, then widen, then thicken
            boxes = merge_runs(boxes, ax)
        if len(boxes) <= max_parts:
            return [(b[6:9], b[9:12]) for b in boxes]
        uq = uq // 2                          # coarser grid: merge neighbouring voxels of the table
        k2 = ((uq[:, 0] - uq[:, 0].min()) * (np.ptp(uq[:, 1]) + 1) + (uq[:, 1] - uq[:, 1].min())) * (np.ptp(uq[:, 2]) + 1) \
            + (uq[:, 2] - uq[:, 2].min())
        o2 = np.argsort(k2, kind="stable")
        sk2 = k2[o2]
        st2 = np.r_[0, np.flatnonzero(sk2[1:] != sk2[:-1]) + 1]
        cnt = np.add.reduceat(cnt[o2], st2)
        vlo = np.minimum.reduceat(vlo[o2], st2)
        vhi = np.maximum.reduceat(vhi[o2], st2)
        uq = uq[o2[st2]]
    return whole()


_grid_cache = {}


def _grid(h, w, s, K):
    """Per-pixel (u - cx) and (v - cy), cached: they only depend on the image size and intrinsics."""
    key = (h, w, s, K)
    g = _grid_cache.get(key)
    if g is None:
        fx, fy, cx, cy = K
        g = ((np.arange(w, dtype=np.float32) * s - cx), (np.arange(h, dtype=np.float32)[:, None] * s - cy))
        _grid_cache.clear()
        _grid_cache[key] = g
    return g


def detect(depth, K, c, up, rng, info, rot=None):
    """depth: HxW metres. K=(fx, fy, cx, cy). Returns [lo, hi, pixels, parts] in optical axes:
    lo/hi = overall bounding box, parts = [(lo, hi), ...] sub-boxes tracing the object's shape.
    info["want_xyz"] = False skips copying the valid points (only the /points debug topic needs them)."""
    fx, fy, cx, cy = K
    s = c["pixel_stride"]
    z = depth[::s, ::s].astype(np.float32, copy=False)
    h, w = z.shape
    ucx, vcy = _grid(h, w, s, tuple(K))
    P = np.empty((h, w, 3), np.float32)
    np.multiply(ucx, z, out=P[..., 0])
    P[..., 0] /= fx
    np.multiply(vcy, z, out=P[..., 1])
    P[..., 1] /= fy
    P[..., 2] = z
    valid = (z > c["min_range"]) & (z < c["max_range"])        # NaN / inf / <=0 all fail these comparisons
    if rot is not None:                       # frame stabilisation: points as seen by a level drone
        P = P @ rot.T.astype(np.float32)
    if c["ground_filter"]:
        valid = remove_ground(P, valid, up, c["ground_thickness"], c["ground_tol_deg"], rng, c["ground_min_drop"])
    info.update(points=int(valid.sum()), prep_done=time.perf_counter(), components=0, rejected=0)
    if info.get("want_xyz", True):
        info["xyz"] = P[valid]

    # number the valid pixels 0..n-1 and join each to its right and lower neighbour when their depths are similar.
    # (the graph only contains valid pixels: ground / sky / holes cost nothing)
    vflat = valid.ravel()
    flat = np.flatnonzero(vflat)
    n = len(flat)
    if n == 0:
        return []
    nid = np.cumsum(vflat, dtype=np.int32).reshape(h, w) - 1
    with np.errstate(all="ignore"):
        limit = np.maximum(c["join_abs"], c["join_rel"] * z)
        right = valid[:, :-1] & valid[:, 1:] & (np.abs(z[:, 1:] - z[:, :-1]) < limit[:, :-1])
        down = valid[:-1] & valid[1:] & (np.abs(z[1:] - z[:-1]) < limit[:-1])
    a = np.concatenate([nid[:, :-1][right], nid[:-1][down]])
    b = np.concatenate([nid[:, 1:][right], nid[1:][down]])
    ncomp, lab = connected_components(
        coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)

    pts = P.reshape(-1, 3)[flat]
    count = np.bincount(lab, minlength=ncomp)
    mean_z = np.bincount(lab, weights=pts[:, 2]) / count
    area = count * (mean_z * s) ** 2 / (fx * fy)       # visible area, m^2
    keep = (count >= c["min_pixels"]) & (area >= c["min_area"])
    info.update(components=ncomp, rejected=int((~keep).sum()))
    if not keep.any():
        return []

    # only the points of components that survive the size filter get sorted / boxed
    newid = np.cumsum(keep) - 1
    sel = np.flatnonzero(keep[lab])
    order = np.argsort(newid[lab[sel]], kind="stable")
    sp = pts[sel[order]]
    count = count[keep]
    starts = np.r_[0, np.cumsum(count)[:-1]]
    lo = np.minimum.reduceat(sp, starts)
    hi = np.maximum.reduceat(sp, starts)
    boxes = [[lo[k], hi[k], int(count[k]), [k]] for k in range(len(count))]
    out = []
    for blo, bhi, npx, members in merge_boxes(boxes, c["merge_gap"]):
        if c["trace_shape"]:
            cloud = np.concatenate([sp[starts[k]:starts[k] + count[k]] for k in members])
            parts = trace_shape(cloud, c["voxel_size"], c["voxel_min_points"], c["max_parts"],
                                c["trace_max_points"], (blo, bhi))
        else:
            parts = [(blo, bhi)]
        out.append([blo, bhi, npx, parts])
    return out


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


_F = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # optical axes -> camera FLU (x fwd, y left, z up)


def optical_to_body_rot(pitch_deg, yaw_deg):
    """3x3 rotation taking a vector in optical axes to the drone body frame (same maths as box_to_body,
    without the mount offset)."""
    th, ps = math.radians(pitch_deg), math.radians(yaw_deg)
    rp = np.column_stack([[math.cos(th), 0.0, -math.sin(th)], [0.0, 1.0, 0.0], [math.sin(th), 0.0, math.cos(th)]])
    cs, sn = math.cos(ps), math.sin(ps)
    rz = np.array([[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]])
    return rz @ rp @ _F


def up_in_body(q, convention):
    """Quaternion (x, y, z, w) of the body in the world -> world-up as a unit vector in body axes (x fwd, y left, z up).
    convention 'enu_flu' = ROS standard; 'ned_frd' = raw PX4/aerospace (z down, body x fwd, y right, z down)."""
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if not n >= 0.5:                              # all-zero or NaN quaternion = "no orientation"
        return None
    x, y, z, w = x / n, y / n, z / n, w / n
    r3 = np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])   # third row of R = R^T @ e_z
    return np.array([-r3[0], r3[1], r3[2]]) if convention == "ned_frd" else r3


def level_rotation(up_b):
    """Smallest rotation that turns the measured world-up (body axes) into straight up. Yaw is untouched.
    Returns None if the drone is tilted past ~78 deg (that is a bad reading, not a flight attitude)."""
    c = float(up_b[2])
    if c < 0.2:
        return None
    v = np.cross(up_b, [0.0, 0.0, 1.0])
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + k + k @ k / (1.0 + c)


def boxes_to_body(lo, hi, forward_axis, pitch_deg, yaw_deg, mount):
    """box_to_body for N boxes at once: lo, hi are (N, 3). Returns (N, 6) [x_lo y_lo z_lo x_hi y_hi z_hi]."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    pick = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], bool)        # (8, 3)
    corners = np.where(pick[None], hi[:, None, :], lo[:, None, :])                          # (N, 8, 3)
    if forward_axis != 0:  # optical frame: x right, y down, z forward
        corners = np.stack([corners[..., 2], -corners[..., 0], -corners[..., 1]], axis=-1)
    th, ps = math.radians(pitch_deg), math.radians(yaw_deg)
    e = np.array([[math.cos(th), 0.0, -math.sin(th)], [0.0, 1.0, 0.0], [math.sin(th), 0.0, math.cos(th)]])
    cs, sn = math.cos(ps), math.sin(ps)
    rot = np.array([[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]])
    body = (corners @ e) @ rot.T + np.asarray(mount, float)
    return np.concatenate([body.min(axis=1), body.max(axis=1)], axis=1)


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
    "pixel_stride": 2,           # use every Nth depth pixel
    "forward_axis": 0,           # 0 = Gazebo camera frame, 2 = RealSense optical frame
    "cam_pitch_deg": 0.0,        # tilt DOWN, degrees
    "cam_yaw_deg": -999.0,       # -999 = take facing direction and mount from the camera name
    "mount_x": 0.0, "mount_y": 0.0, "mount_z": 0.0,  # only used when cam_yaw_deg is set
    "min_range": 0.3,
    "max_range": 10,
    "join_abs": 0.2,             # neighbouring pixels join if depth differs by less than this (m)...
    "join_rel": 0.05,            # ...or this fraction of the distance, whichever is larger
    "min_pixels": 6,             # a cluster needs at least this many pixels...
    "min_area": 0.005,           # ...and at least this visible area (m^2)
    "merge_gap": 0.6,            # components closer than this (m) are tracked as one obstacle
    "trace_shape": True,         # v5: follow the silhouette with small boxes. False = one box per obstacle (v4)
    "voxel_size": 0.2,           # silhouette resolution (m). smaller = tighter but more boxes
    "voxel_min_points": 2,       # ignore voxels with fewer depth points than this (edge noise)
    "trace_max_points": 20000,   # voxelise at most this many points per obstacle (speed)
    "max_parts": 40,             # max boxes per obstacle; grid is coarsened automatically above this
    "box_pad": 0.05,             # safety margin added to every sub-box on all sides (m)
    "track_gate": 1.2,
    "window": 5,
    "confirm": 3,
    "process_hz": 30.0,
    "ground_filter": True,
    "ground_thickness": 0.12,
    "ground_tol_deg": 25.0,
    "ground_min_drop": 0.05,     # ground must be at least this far (m) below the camera to be fitted. was hardcoded 0.2, which
                                 # broke the filter when the camera sits <0.2 m above ground (e.g. drone on the ground)
    "attitude_topic": "/fmu/out/vehicle_attitude",        # drone attitude for frame stabilisation. empty = off
    "attitude_type": "px4_attitude",     # odom (nav_msgs/Odometry) | imu (sensor_msgs/Imu) | px4_attitude | px4_odom (px4_msgs)
    "attitude_convention": "enu_flu",  # enu_flu = ROS standard | ned_frd = raw PX4. odom/imu only: px4_* is always ned_frd
    "attitude_timeout": 0.5,     # s. if the attitude is older than this, run unstabilised (and warn)
    "attitude_lowpass": 0.2,     # imu only, used when the imu has no orientation (gravity from accelerometer): 0..1, smaller = smoother
    "stabilize_min_deg": 0.3,    # tilts smaller than this are ignored (saves a little compute)
    "stab_max_deg": 45.0,        # tilt above this is treated as a bad reading and ignored
    "show_tentative": False,
    "publish_points": True,      # publish /obstacles/<ns>/points, but only while something subscribes
    "stats_period": 0,           # seconds between averaged log lines (currently set to 0 = print every frame)
    "debug": True,              # True: print cluster sizes and rejection counts every 2 s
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
        self.M = optical_to_body_rot(self.pitch, self.yaw)       # optical axes -> body axes (rotation part)
        self.up_body, self.att_t, self.att_warned, self.tilt = None, 0.0, False, 0.0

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
        if c["attitude_topic"]:
            kind = c["attitude_type"]
            table = {"odom": (Odometry, self.on_odom), "imu": (Imu, self.on_imu),
                     "px4_attitude": (VehicleAttitude, self.on_px4), "px4_odom": (VehicleOdometry, self.on_px4)}
            msg_type, cb = table.get(kind, (None, None))
            if kind not in table:
                self.get_logger().error(f"[{ns}] unknown attitude_type '{kind}' (use {', '.join(table)}): running UNSTABILISED")
            elif msg_type is None:
                self.get_logger().error(f"[{ns}] attitude_type '{kind}' needs px4_msgs: source the workspace that contains it "
                                        f"(same version as your PX4 firmware). Running UNSTABILISED")
            else:
                self.create_subscription(msg_type, c["attitude_topic"], cb, qos_profile_sensor_data)   # PX4 publishes best-effort
                conv = "ned_frd" if kind.startswith("px4") else c["attitude_convention"]
                self.get_logger().info(f"[{ns}] stabilising with {kind} on {c['attitude_topic']} ({conv})")
        self.get_logger().info(f"[{ns}] listening on {topic}; facing {self.yaw:+.0f} deg, mount {tuple(self.mount)}")

    def set_up(self, up):
        if up is not None:
            self.up_body, self.att_t = up, time.monotonic()

    def on_odom(self, msg):
        q = msg.pose.pose.orientation
        self.set_up(up_in_body((q.x, q.y, q.z, q.w), self.cfg["attitude_convention"]))

    def on_px4(self, msg):
        """px4_msgs VehicleAttitude / VehicleOdometry: q = [w, x, y, z], FRD body -> NED world."""
        w, x, y, z = (float(v) for v in msg.q)
        self.set_up(up_in_body((x, y, z, w), "ned_frd"))

    def on_imu(self, msg):
        c = self.cfg
        up = None
        if msg.orientation_covariance[0] >= 0.0:          # -1 = the imu does not provide an orientation
            q = msg.orientation
            up = up_in_body((q.x, q.y, q.z, q.w), c["attitude_convention"])
        if up is None:                                    # fall back to gravity from the accelerometer
            a = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
            n = float(np.linalg.norm(a))
            if n < 3.0:                                   # free fall / no data
                return
            up = a / n
            if c["attitude_convention"] == "ned_frd":
                up = np.array([up[0], -up[1], -up[2]])
            if self.up_body is not None:
                al = float(c["attitude_lowpass"])
                up = (1.0 - al) * self.up_body + al * up
                up /= np.linalg.norm(up)
        self.set_up(up)

    def stab_rot(self):
        """Rotation (optical axes) that levels the points, or None if stabilisation is off / not needed / unusable."""
        c = self.cfg
        if not c["attitude_topic"]:
            return None
        if self.up_body is None or time.monotonic() - self.att_t > c["attitude_timeout"]:
            if not self.att_warned:
                self.get_logger().warn(f"[{c['ns']}] no recent attitude on {c['attitude_topic']}: running UNSTABILISED")
                self.att_warned = True
            return None
        self.att_warned = False
        self.tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(self.up_body[2])))))
        if self.tilt < c["stabilize_min_deg"] or self.tilt > c["stab_max_deg"]:
            return None
        r = level_rotation(self.up_body)
        return None if r is None else self.M.T @ r @ self.M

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

    def to_cluster(self, lo, hi, pixels, parts):
        """Optical-axes boxes -> the node's frame (x forward for Gazebo, optical for RealSense)."""
        pad = self.cfg["box_pad"]

        def conv(l, h):
            l, h = np.asarray(l, float), np.asarray(h, float)
            if self.fa == 0:
                l, h = np.array([l[2], -h[0], -h[1]]), np.array([h[2], -l[0], -l[1]])
            return l, h

        lo, hi = conv(lo, hi)
        parts = [conv(np.asarray(l) - pad, np.asarray(h) + pad) for l, h in parts]
        # distance to the nearest sub-box (the traced shape), not to the loose overall box
        nearest = min(float(np.linalg.norm(np.clip(0, l, h))) for l, h in parts)
        return {"n": pixels, "lo": lo, "hi": hi, "parts": parts,
                "centroid": (lo + hi) / 2, "min_dist": nearest}

    def on_depth(self, msg):
        now = time.monotonic()
        if self.K is None or now - self.last_t < 1.0 / self.cfg["process_hz"]:
            return
        self.last_t = now
        c = self.cfg
        try:
            info = {"want_xyz": bool(c["publish_points"] and self.points_pub.get_subscription_count())}
            t0 = time.perf_counter()
            depth = self.read_depth(msg)
            t1 = time.perf_counter()
            boxes = detect(depth, self.K, c, self.up, self.rng, info, self.stab_rot())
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
                    f"tilt {self.tilt:.1f} deg | components {info['components']} (rejected {info['rejected']}) | "
                    + str([(cl["n"], len(cl["parts"]), np.round(cl["hi"] - cl["lo"], 2).tolist()) for cl in clusters]),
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
        want_markers = self.marker_pub.get_subscription_count() > 0     # building ROS marker objects is slow in python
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
                flat.extend(boxes_to_body([p[0] for p in cl["parts"]], [p[1] for p in cl["parts"]],
                                          self.fa, self.pitch, self.yaw, self.mount).ravel().tolist())
            if not want_markers:
                continue
            center = (cl["lo"] + cl["hi"]) / 2
            for k, (plo, phi) in enumerate(cl["parts"]):
                box = Marker()
                box.header = header
                box.ns = "confirmed" if ok else "tentative"
                box.id = t.id * 1000 + k
                box.type = Marker.CUBE
                box.action = Marker.ADD
                box.lifetime = life
                box.pose.position.x, box.pose.position.y, box.pose.position.z = map(float, (plo + phi) / 2)
                box.pose.orientation.w = 1.0
                box.scale.x, box.scale.y, box.scale.z = map(float, np.maximum(phi - plo, 0.05))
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
        if want_markers:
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
