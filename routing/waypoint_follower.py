#!/usr/bin/env python3

"""
Waypoint follower with obstacle avoidance for PX4 (ROS2), version with dashboard integration.

What this script does:
    Arms, switches to offboard mode and flies a route of waypoints. Boxes from four
    cameras are used to slow down, stop, or sidestep into a parallel "lane".
    Moving obstacles are tracked and their motion predicted. If blocked for too long,
    it returns to base; if blocked again on the way back, it lands in place.

Dashboard integration:
    Status is published as JSON (String) on /dashboard/mission. The mission ends as
    "arrived", "returned" (destination unapproachable) or "aborted" (landed in place).
    The flown path is then published as a "mission_complete" message and saved to a
    JSON file (param flown_route_dir). drone_client.py forwards both to the dashboard.

Table of Contents, so to say:
    1. PX4 constants, route and settings (parameters for fine tuning)
    2. Geometry and lane-choice helpers
    3. Moving-obstacle tracking and prediction
    4. The actual WaypointFollower ROS 2 node
    5. main()

Frames used
    World : PX4 local NED (north, east, down). Obstacle tracks use (north, east, up).
    Body  : x forward, y LEFT, z up, relative to the drone itself.
    Route : like body, but x points along the current leg.
    Sideways "offsets/lanes" are measured from the route line with right being positive and left being negative.
"""

import csv
import json
import math
import os
from collections import deque
from datetime import datetime

import numpy as np
import rclpy
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleStatus,
)
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float32, Float32MultiArray, String

# =========================================================================================================================
# ============================================= CONSTANTS, ROUTE AND SETTINGS =============================================
# =========================================================================================================================

# PX4 numbers for 'armed', 'offboard mode' and the commands we send to it.
# getattr = use the name from px4_msgs if it exists, otherwise use plain number.
ARMED = getattr(VehicleStatus, "ARMING_STATE_ARMED", 2)
NAV_OFFBOARD = getattr(VehicleStatus, "NAVIGATION_STATE_OFFBOARD", 14)
CMD_ARM = getattr(VehicleCommand, "VEHICLE_CMD_COMPONENT_ARM_DISARM", 400)
CMD_MODE = getattr(VehicleCommand, "VEHICLE_CMD_DO_SET_MODE", 176)
CMD_LAND = getattr(VehicleCommand, "VEHICLE_CMD_NAV_LAND", 21)

# The four cameras, and the direction each one faces.
CAMS = ("front", "left", "back", "right")
FACING = {"front": 0.0, "left": math.pi / 2, "back": math.pi, "right": -math.pi / 2}

# lat, lon, up
ROUTE = [
    (1.332504, 103.777035, 5.0),   # start (map centre & spawn point), vertically straight up to the fixed altitude of 5m
    (1.332504, 103.777394, 5.0),   # end, about 40 m east
]

# The route as one flat list of numbers: lat_1, lon_1, up, lat_2, lon_2, up, lat_n, lon_n, up, etc.
DEFAULT_WAYPOINTS = [v for point in ROUTE for v in point]

# All Tunable settings, organised a little better now:
PARAMS = {
    # ========== route ==========
    "waypoints": DEFAULT_WAYPOINTS,
    "use_gps": True,                # True: waypoints are lat/lon/up. False: local north/east/up (m)
    "land_at_end": True,            # False: hover at the last waypoint instead

    # ========== flying ==========
    "rate_hz": 30,                  # Hz, main loop rate
    "speed": 1,                     # m/s, cruise speed along the line
    "accel": 0.6,                   # m/s^2
    "decel": 1.6,                   # m/s^2, normal braking
    "jerk": 2.5,                    # m/s^3, comfort limit on how fast acceleration changes
    "decel_emergency": 2.5,         # m/s^2, emergency braking (late detection, dodging)
    "jerk_emergency": 8,            # m/s^3, same situations, and backing away
    "speed_tau": 0.5,               # s, roughly how quickly the speed reaches its target (before limits)
    "accept_radius": 1,             # m, this close to a waypoint counts as reached

    # The "carrot" is the moving target point that PX4 is told to fly to
    "max_lead": 1,                  # m, the carrot waits if the drone is further behind than this
    "brake_lead": 0.5,              # m, where the carrot stops relative to the drone when blocked
    "carrot_slew": 1.5,             # m/s, how fast the carrot is pulled back to the drone when blocked

    # ========== PX4 topics, logging, dashboard ==========
    "pos_topic": "/fmu/out/vehicle_local_position_v1",
    "status_topic": "/fmu/out/vehicle_status_v4",
    "csv_path": "",                 # flight log CSV ("" = off)
    "mission_topic": "/dashboard/mission",
    "flown_route_dir": "~",         # folder for flown_route_<date>.json (blank = do not save)

    # ========== camera stuff ==========
    "front_topic": "/obstacles/front/boxes",
    "left_topic": "/obstacles/left/boxes",
    "back_topic": "/obstacles/back/boxes",
    "right_topic": "/obstacles/right/boxes",
    "box_hold": 0.8,                # s, keep detections this long so one flickering frame cannot erase them
    "obstacle_timeout": 1.5,        # s, a camera silent for this long counts as "not running"
    "require_front": True,          # hold still if the front camera is not publishing
    "allow_blind_dodge": False,     # True: sidestep even if that side's camera is not running
    "cam_fov_half_deg": 38,         # deg, half field of view (a little under the real 43)
    "view_range": 8,                # m, how far a camera reliably sees

    # ========== slowing and stopping ==========
    "slow_dist": 10,                # m, start slowing for an obstacle ahead
    "stop_dist": 3,                 # m, stop here
    "body_half_width": 1.5,         # m, corridor half-width (drone radius + margin)
    "height_band": 1.5,             # m, obstacles further above or below than this are ignored
    "clear_time": 2,                # s, must stay clear this long before moving on
    "pause_time": 2,                # s, wait this long before going round
    "give_up_time": 60,             # s, blocked this long: recentre, then return to home (RTH)

    # ========== for going around stuff ==========
    "plan_dist": 15,                # m, a lane must be clear this far ahead
    "lane_step": 1,                 # m between lanes
    "max_offset": 15,               # m, furthest lane from the line (route corridor is ~5 m)
    "lat_speed": 0.8,               # m/s, sideways speed
    "pass_margin": 1,               # m, an obstacle must be this far behind before cutting back in
    "min_pass": 10,                 # m along the route after a dodge starts before returning to the line
    "left_bias": 0.2,               # m, tiny discount for going left, to break ties (0 = off)

    # ========== memory of obstacles that left camera view ==========
    "memory_time": 10,              # s, how long to remember them (0 = off)
    "contradict_time": 2,           # s, then forget if a camera can see the spot and it is empty

    # ========== standoff: hold still when something is too close ==========
    "standoff": 2,                  # m, hold if something ahead is closer than this
    "standoff_release": 1,          # m, do not release until the gap is standoff + this
    "standoff_dwell": 0.4,          # s, gap must stay too small this long before holding
    "standoff_exit": 0.3,           # s, gap must stay big enough this long before moving on
    "standoff_retreat_speed": 0.6,  # m/s, backing off to make room to sidestep (see NOTE in _avoid)
    "retreat_max": 6,               # m, never back away more than this in one go
    "mv_standoff": 2,               # m, NOT CURRENTLY USED by the code

    # ========== moving obstacles: detecting and tracking ==========
    "mv_enabled": True,             # False: treat everything as standing still
    "mv_fuse_gap": 0.5,             # m, boxes closer than this are one thing seen by several cameras
    "mv_gate": 1.8,                 # m, a new box this close to a known thing is the same thing
    "mv_search_speed": 2.5,         # m/s, widens that match distance for a thing not seen for a moment
    "mv_window": 1,                 # s of recent positions used to work out speed
    "mv_speed_on": 0.6,             # m/s, faster than this = moving
    "mv_speed_off": 0.3,            # m/s, slower than this for a while = standing still
    "mv_min_updates": 3,            # sightings needed before a thing can count as moving
    "mv_memory_time": 1.5,          # s, keep predicting a mover this long after losing sight of it

    # ========== moving obstacles: not yet confirmed as still or moving ==========
    "mv_probe_time": 4,             # s, a new thing gets this long to show it moves before we detour
    "mv_probe_hold": 5,             # s, a thing seen under 3 times keeps blocking this long after last seen
    "mv_unconf_pad": 1.5,           # m, extra length (along the route) of its "hold box"
    "mv_probe_lat": 4,              # m, extra SIDEWAYS size of the hold box (it may be about to cross)
    "mv_retreat_lat": 3,            # m, it only counts for standoff if this close (straight line)

    # ========== moving obstacles: prediction and dodging ==========
    "mv_horizon": 4,                # s, how far ahead to predict
    "mv_body_half": 1,              # m, drone half-size for predictions (less cautious than body_half_width)
    "mv_margin": 0.6,               # m, extra room around a mover
    "mv_growth": 0.7,               # m per second, extra room grows the further ahead we predict
    "mv_hidden_back": 0.5,          # m, extra size on every mover (cameras only see the near side)
    "mv_brake_room": 1,             # m, extra room in front of the drone so it can stop in time
    "mv_trail_time": 2,             # s, a mover's recent positions are not treated as standing obstacles
    "evade_lat_speed": 1.5,         # m/s, sideways speed when dodging a mover
    "mv_replan_gap": 1,             # s, minimum time between changes of sideways move
    "mv_retreat_speed": 1,          # m/s, backing away from a head-on mover (0 = off; see NOTE in _avoid)

    # ========== swaying / crossing obstacles (treated as a fixed "no-go" stripe) ==========
    "mv_settle_time": 12,           # s after first sighting that a moving thing is kept for longer
    "mv_sway_window": 20,           # s, everywhere it has been this recently is no-go
    "mv_sway_memory": 30,           # s, keep the stripe this long after losing sight of it
    "mv_sway_calm": 10,             # s it must be slow before it counts as standing still
    "mv_end_slack": 1,              # m, extra room at a stripe end where we saw it turn round
    "mv_unknown_ext": 5,            # m, assumed extension at an end we have not seen it turn (raise for caution; very large values make sweeps unpassable)

    # ========== obstacles that move up and down (treated as a full-height "pillar") ==========
    "vert_dz": 1,                   # m of height change that marks something as moving vertically
    "vert_memory": 30,              # s, remember a pillar this long after last seeing it
    "vert_pad": 0.4,                # m, extra size around a pillar
}

# ============================================================================================================================
# ============================================= GEOMETRY AND LANE-CHOICE HELPERS =============================================
# ============================================================================================================================


# converts raw GPS coordinates into the NED frame
def gps_to_ned(lat, lon, up, ref_lat, ref_lon):

    # Metres per degree of latitude / longitude at this spot on Earth (earth isn't a perfect ball, so it isn't just 111 km everywhere).
    phi = math.radians(ref_lat)
    m_lat = 111132.92 - 559.82 * math.cos(2 * phi) + 1.175 * math.cos(4 * phi)
    m_lon = 111412.84 * math.cos(phi) - 93.5 * math.cos(3 * phi)

    # north = latitude difference, east = longitude difference, down = minus the height
    return ((lat - ref_lat) * m_lat, (lon - ref_lon) * m_lon, -up)


# opposite of above
def ned_to_gps(n, e, d, ref_lat, ref_lon):
    phi = math.radians(ref_lat)
    m_lat = 111132.92 - 559.82 * math.cos(2 * phi) + 1.175 * math.cos(4 * phi)
    m_lon = 111412.84 * math.cos(phi) - 93.5 * math.cos(3 * phi)

    return ref_lat + n / m_lat, ref_lon + e / m_lon, -d


# Shortest distance from point p to the line segment a --> b.
# Used to calculate cross-track error
def point_segment_distance(p, a, b):
    ab = b - a
    denom = float(ab @ ab)

    # if a and b are the same spot, just measure to that spot
    if denom < 1e-9:
        return float(np.linalg.norm(p - a))
    
    # how far along a --> b the closest point is (0 = a, 1 = b), kept within the piece
    t = float(np.clip(((p - a) @ ab) / denom, 0.0, 1.0))

    return float(np.linalg.norm(p - (a + t * ab)))


# Smallest forward distance at which any box overlaps the region x in [x0, x1],
# y (left) in [y0, y1], |z| < zh. inf if none. Boxes: (xlo,ylo,zlo,xhi,yhi,zhi).
def first_hit_x(boxes, x0, x1, y0, y1, zh):
    best = math.inf

    # go through every box and find the closest one that overlaps the region
    for lo_x, lo_y, lo_z, hi_x, hi_y, hi_z in boxes:

        # skip boxes that are completely outside the region
        if hi_x < x0 or lo_x > x1 or hi_y < y0 or lo_y > y1 or hi_z < -zh or lo_z > zh:
            continue

        # this box overlaps: keep the smallest forward distance (never less than the region's start)
        best = min(best, max(lo_x, x0))

    return best


# Convert body-frame boxes to being in the route's frame when the drone's heading
# differs from the route direction by dpsi (radians, heading minus route direction).
def rotate_boxes(boxes, dpsi):

    # wrap the angle into the range -180..+180 degrees
    dpsi = (dpsi + math.pi) % (2 * math.pi) - math.pi

    # turned by less than about 1 degree (or no boxes): leave them as they are
    if abs(dpsi) < 0.02 or not boxes:
        return boxes
    c, s = math.cos(dpsi), math.sin(dpsi)
    out = []

    # turn each box: rotate its 4 corners, then draw a straight box around them
    # (a turned box is crooked, but the planner only wants straight boxes)
    for lo_x, lo_y, lo_z, hi_x, hi_y, hi_z in boxes:
        xs, ys = [], []
        for bx in (lo_x, hi_x):
            for by in (lo_y, hi_y):
                xs.append(bx * c + by * s)
                ys.append(-bx * s + by * c)
        out.append((min(xs), min(ys), lo_z, max(xs), max(ys), hi_z))

    return out


# Pick the cheapest acceptable lane. cur = the drone's sideways offset from the line.
# Returns a lane offset, or None if there is no acceptable lane.
def choose_lane(boxes, cur, lanes, hw, zh, plan_dist, pass_margin, side_ok, left_bias=0.0, extra_ok=None):
    
    # try every lane and keep the cheapest one that is allowed
    best, best_cost = None, math.inf
    for lane in lanes:
        d = lane - cur           # sideways move needed (right positive)
        y_c = -d                 # same move in the body frame (left positive this time)

        # if we have to move sideways to reach this lane, check that move first
        if abs(d) > 1e-6:

            # if the camera on that side isn't running properly
            if not side_ok(d):
                continue

            # if something is in the way of the sideways move
            if first_hit_x(boxes, -pass_margin, hw, min(0.0, y_c) - hw, max(0.0, y_c) + hw, zh) < math.inf:
                continue

        # if the lane is known to be blocked, plan_dist metres ahead
        if first_hit_x(boxes, 0.0, plan_dist, y_c - hw, y_c + hw, zh) < math.inf:
            continue

        # moving obstacles: the lane must also stay clear of where they are predicted to go
        if extra_ok is not None and not extra_ok(lane):
            continue

        # cheaper = smaller sideways move, and closer to the original line (the line counts 0.3x)
        cost = abs(d) + 0.3 * abs(lane)

        # Tiny discount for lanes on the LEFT of the line. This only picks between lanes that already passed
        # every safety check above, and it is too small to beat a real difference in cost. So it only decides in
        # a true 50/50 (left and right equally good), and it also covers the drone sitting a few cm off the line.
        if lane < -1e-6:
            cost -= left_bias

        if cost < best_cost - 1e-9:
            best, best_cost = lane, cost

    return best


# returns True if 2 checked boxes overlap, or are within 0.5 metres of touching
def box_overlap(a, b, pad=0.5):
    
    return not (a[3] + pad < b[0] or b[3] + pad < a[0] or a[4] + pad < b[1] or b[4] + pad < a[1]
                or a[5] + pad < b[2] or b[5] + pad < a[2])


# The smallest box containing all given boxes.
def box_union(boxes):
    arr = np.array(boxes, float)

    return tuple(np.concatenate([arr[:, :3].min(axis=0), arr[:, 3:].max(axis=0)]))


# returns True if the whole box (relative to the drone) lies inside any ONE camera's view 'wedge'.
def in_view(box, facings, half, rng):

    # the 4 floor corners of the box (only x and y matter here, not height)
    pts = [(box[i], box[j]) for i in (0, 3) for j in (1, 4)]

    # check each camera: all 4 corners must be close enough AND inside its view angle
    for phi in facings:
        
        if all(math.hypot(x, y) < rng and abs((math.atan2(y, x) - phi + math.pi) % (2 * math.pi) - math.pi) < half
               for x, y in pts):
            
            return True
        
    return False


# ================================================================================================================
# ============================================= FOR MOVING OBSTACLES =============================================
# ================================================================================================================

class MTrack:
    # Tracks one thing the cameras keep seeing. Each new box gets matched to a track.

    # The track uses its recent positions to estimate speed. If it keeps moving fast enough, it is treated as
    # a MOVING obstacle. Positions are stored in the world frame (north, east, up),
    # so the drone moving around does not make the obstacle look like it is moving.

    # If it turns around (for example, sways, circles or paces), it is marked BOUNDED. We cannot predict that
    # with a straight line, so the area it has recently covered becomes a no-go zone.
    _next_id = 1

    def __init__(self, det, now):
        self.id = MTrack._next_id
        MTrack._next_id += 1
        # det = (north_lo, east_lo, up_lo, north_hi, east_hi, up_hi)
        self.c = np.array([(det[0] + det[3]) / 2, (det[1] + det[4]) / 2])      # centre (north, east)
        self.half = np.array([(det[3] - det[0]) / 2, (det[4] - det[1]) / 2])   # half size (north, east)
        self.z0, self.z1 = det[2], det[5]                                        # height range (up)
        self.v = np.zeros(2)               # speed (north, east), m/s
        self.seen = now                    # last time a camera saw it
        self.born = now                    # first time a camera saw it
        self.samples = deque(maxlen=200)   # recent (time, north, east)
        self.samples.append((now, float(self.c[0]), float(self.c[1])))
        self.vref = deque(maxlen=80)       # recent (time, north speed, east speed) while it was moving fast
        self.n = 1                         # how many times it has been seen
        self.fast = 0                      # in a row: speed >= speed_on
        self.slow_t0 = None                # since when the speed has been below speed_off (None = it is not)
        self.moving = False
        self.bounded = False               # True once it has turned round
        self.cross = False                 # True once it was seen moving ACROSS the route (set by the follower)
        self.dormant_since = None          # set when a bounded/cross track goes calm; keeps its stripe alive
        self.dormant_env = None            # (ctr, u, s_lo, s_hi, lo_k, hi_k) frozen at dormancy


# Estimate velocity (north, east) by fitting a straight line through recent positions.
def fit_velocity(samples, now, win, min_span=0.4, min_n=3):
    
    # One noisy detection should not throw off the estimate. Returns None if there is not enough data yet.
    pts = [p for p in samples if now - p[0] <= win]

    # with only two boxes (a sparse detector), join them with a straight line, but only if they are far
    if len(pts) == 2:
        dt2 = pts[1][0] - pts[0][0]
        d2 = math.hypot(pts[1][1] - pts[0][1], pts[1][2] - pts[0][2])

        if dt2 >= 0.25 and d2 >= 0.6:
            return np.array([(pts[1][1] - pts[0][1]) / dt2, (pts[1][2] - pts[0][2]) / dt2])
        
        return None
    
    if len(pts) < min_n or pts[-1][0] - pts[0][0] < min_span:
        return None
    
    t = np.array([p[0] for p in pts])
    t = t - t.mean()
    den = float((t * t).sum())

    if den < 1e-9:
        return None
    
    return np.array([float((t * np.array([p[1] for p in pts])).sum() / den),
                     float((t * np.array([p[2] for p in pts])).sum() / den)])


# Check whether the object is now moving mostly opposite to the direction it was moving 1 to 8 seconds ago.
def _turned_round(t, now):
    sp = math.hypot(t.v[0], t.v[1])

    if sp < 0.4:
        return False
    
    for tt, a, b in t.vref:
        old = math.hypot(a, b)

        if 1.0 <= now - tt <= 8.0 and old >= 0.4 and a * t.v[0] + b * t.v[1] < -0.5 * old * sp:
            return True
        
    return False


# Update a track with a new box and check whether it should count as moving.
def _refresh_track(t, det, now, cfg):
    c = np.array([(det[0] + det[3]) / 2, (det[1] + det[4]) / 2])
    half = np.array([(det[3] - det[0]) / 2, (det[4] - det[1]) / 2])
    t.c = c
    t.half = 0.5 * t.half + 0.5 * half     # smooth the size so one odd frame does not jerk it around
    t.z0, t.z1 = det[2], det[5]
    t.seen = now
    t.n += 1

    # two cameras seeing it at the same moment count as one position
    if now - t.samples[-1][0] < 0.04:
        return
    
    t.samples.append((now, float(c[0]), float(c[1])))
    v = fit_velocity(t.samples, now, cfg["win"])

    if v is None:
        return
    
    t.v = 0.5 * t.v + 0.5 * v
    sp = float(np.hypot(t.v[0], t.v[1]))
    t.fast = t.fast + 1 if sp >= cfg["speed_on"] else 0

    if sp < cfg["speed_off"]:
        if t.slow_t0 is None:
            t.slow_t0 = now
    
    else:
        t.slow_t0 = None
    
    if not t.moving and t.n >= cfg["min_updates"] and t.fast >= 2:
        t.moving = True                    # fast for two checks in a row
        t.dormant_since = None             # no longer dormant
        t.dormant_env = None               # a fresh envelope will be built if it goes dormant again
    
    elif t.moving:
        calm = cfg["sway_calm"] if (t.bounded or t.cross) else cfg["calm"]
        if t.slow_t0 is not None and now - t.slow_t0 >= calm:
            # go dormant, but DO NOT forget it was bounded/crossing: the stripe it swept stays no-go
            t.moving = False
            t.fast = 0
            t.dormant_since = now
            # FREEZE the swept envelope. Without this, track_extent() on a dormant track collapses to a
            # point as the [now - mv_sway_window, now] window slides past the last sample, and the stripe
            # stops being a no-go zone after mv_sway_window seconds instead of mv_sway_memory.
            if t.bounded or t.cross:
                t.dormant_env = track_extent(t, now, cfg.get("sway_window", 20.0))
            else:
                t.dormant_env = None
        else:
            if sp >= 0.4:
                if not t.bounded and _turned_round(t, now):
                    t.bounded = True
                t.vref.append((now, float(t.v[0]), float(t.v[1])))


# Get a box (north_lo, east_lo, north_hi, east_hi) around the track centres from the last `win` seconds.
def track_envelope(t, now, win):
    pts = [(n, e) for tt, n, e in t.samples if now - tt <= win] or [(float(t.c[0]), float(t.c[1]))]
    ns_, es_ = [p[0] for p in pts], [p[1] for p in pts]

    return min(ns_), min(es_), max(ns_), max(es_)


# Check whether the high end (top=True) or low end of s is a real turning point.
def _end_known(s, top, prom=0.4):

    # A real turning point is a bump near the furthest position, with the track clearly reaching less far on both sides.
    v = s if top else -s
    vmax = float(v.max())

    for k in range(1, len(v) - 1):
        if v[k] >= vmax - 0.4 and float(v[:k].min()) <= v[k] - prom and float(v[k + 1:].min()) <= v[k] - prom:
            return True
        
    return False


# Work out where the moving thing has been lately, along its direction of travel.
# Returns (centre, axis, s_lo, s_hi, lo_known, hi_known): the middle of its positions, its direction, how far
# it reaches along that direction, and whether each end is a real turning point or just where we lost sight of it.
def track_extent(t, now, win):
    pts = [(n, e) for tt, n, e in t.samples if now - tt <= win]

    if len(pts) < 2:
        pts = [(float(t.c[0]), float(t.c[1]))] * 2

    P = np.array(pts)
    ctr = P.mean(axis=0)
    X = P - ctr

    if float(np.abs(X).max()) > 0.6 and len(P) >= 3:
        u = np.linalg.eigh(X.T @ X)[1][:, 1]           # the direction its positions spread out along the most
    
    else:
        sp = math.hypot(t.v[0], t.v[1])
        u = t.v / sp if sp > 1e-6 else np.array([0.0, 1.0])

    s = X @ u
    return ctr, u, float(s.min()), float(s.max()), _end_known(s, False), _end_known(s, True)


# Join boxes that touch or nearly touch, since they're prolly just the same thing seen by different cameras.
def fuse_dets(dets, gap=0.5):

    # dets = (north_lo, east_lo, up_lo, north_hi, east_hi, up_hi).
    n = len(dets)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = dets[i], dets[j]
            if max(a[0], b[0]) - min(a[3], b[3]) <= gap and max(a[1], b[1]) - min(a[4], b[4]) <= gap:
                parent[find(i)] = find(j)
    groups = {}

    for i in range(n):
        groups.setdefault(find(i), []).append(dets[i])
        
    return [(min(d[0] for d in g), min(d[1] for d in g), min(d[2] for d in g),
             max(d[3] for d in g), max(d[4] for d in g), max(d[5] for d in g)) for g in groups.values()]

# Match each new box to the closest existing track (or start a new one), then remove old tracks.
def update_mtracks(tracks, dets, now, cfg):

    # cfg contains: gate (m), win (s), speed_on, speed_off (m/s), min_updates, calm, sway_calm, settle,
    # keep_moving, keep_bounded, keep_static, keep_unconf (s), and search_speed (m/s).
    cands = []

    for ti, t in enumerate(tracks):
        age = now - t.seen
        guess = t.c + (t.v * age if t.moving and not t.bounded else 0.0)   # a thing on a straight run is expected to have moved on
        for di, d in enumerate(dets):
            dist = math.hypot((d[0] + d[3]) / 2 - guess[0], (d[1] + d[4]) / 2 - guess[1])
            # a moving thing that was out of sight for a moment may have moved on by about its speed times
            # that time
            reach = cfg["gate"] + ((math.hypot(t.v[0], t.v[1]) + 0.5) if t.moving else cfg.get("search_speed", 0.0)) * min(age, 2.0)
            if dist < reach:
                cands.append((dist, ti, di))

    cands.sort()
    used_t, used_d = set(), set()

    for _, ti, di in cands:
        if ti in used_t or di in used_d:
            continue
        used_t.add(ti)
        used_d.add(di)
        _refresh_track(tracks[ti], dets[di], now, cfg)

    # a box that appears inside the area a crossing / swaying thing has been sweeping is that thing again
    for di, d in enumerate(dets):
        if di in used_d:
            continue
        cx_, cy_ = (d[0] + d[3]) / 2, (d[1] + d[4]) / 2
        best_t, best_d = None, 1.5
        for ti, t in enumerate(tracks):
            if ti in used_t or not (t.cross or t.bounded) or now - t.seen > cfg["keep_bounded"]:
                continue
            n0, e0, n1, e1 = track_envelope(t, now, cfg.get("sway_window", 20.0))
            dist = math.hypot(max(n0 - cx_, 0.0, cx_ - n1), max(e0 - cy_, 0.0, cy_ - e1))
            if dist < best_d:
                best_t, best_d = ti, dist
        if best_t is not None:
            used_t.add(best_t)
            used_d.add(di)
            _refresh_track(tracks[best_t], d, now, cfg)

    for di, d in enumerate(dets):
        if di not in used_d:
            tracks.append(MTrack(d, now))

    # a moving thing that turns round, crosses the route, or was first seen lately, is kept longer: it may
    # come back
    tracks[:] = [t for t in tracks if now - t.seen <= (
        cfg["keep_bounded"] if t.moving and (t.bounded or t.cross or now - t.born < cfg["settle"]) else
        cfg["keep_moving"] if t.moving else cfg["keep_unconf"] if t.n < 3 else cfg["keep_static"])]
    
    return tracks


# Find when the drone would first hit a predicted moving obstacle. Returns the time in seconds, or None if there is no predicted collision.
def first_conflict(preds, y_goal, v_fwd, lat_v, hw, zh, horizon=4.0, dt=0.2, ahead=0.0, v_after=None, slack=0.0, soft_slide=False):

    # Route frame relative to the drone: x forward, y left, with the drone starting at (0, 0).
    # preds = (cx, cy, half_x, half_y, z_lo, z_hi, vx, vy, extra_room, growth) for each obstacle.

    # The drone moves forward at v_fwd while sliding sideways towards y_goal at lat_v.
    # A collision happens when the drone (half-width hw) overlaps an obstacle box plus its extra room.
    # That extra room grows by `growth` metres per second.

    # This also checks whether the new lane is clear to continue along.
    # Look `horizon` seconds beyond the slide, but only check fixed no-go zones that far ahead, since moving obstacles cannot be predicted that far.
    
    t_slide = abs(y_goal) / lat_v if lat_v > 0 else 0.0
    steps = int((t_slide + horizon) / dt) + 1 if v_after is not None else int(horizon / dt) + 1

    for k in range(steps):
        t = k * dt
        y = math.copysign(min(abs(y_goal), lat_v * t), y_goal) if y_goal else 0.0
        if v_after is None:
            x, going = v_fwd * t, v_fwd > 0
        else:
            x, going = v_fwd * min(t, t_slide) + v_after * max(0.0, t - t_slide), v_after > 0 and t > t_slide
        for cx, cy, hx, hy, z0, z1, vx, vy, pad0, growth in preds:
            if z1 < -zh or z0 > zh:
                continue                                    # not at our height
            fixed = not (vx or vy or growth)                # a no-go zone: stays where it is
            if t > horizon and not fixed:
                continue                                    # a moving obstacle cannot be predicted this far ahead
            pad = pad0 + growth * t + slack
            if soft_slide and fixed and t <= t_slide:
                pad = 0.0
            if fixed and going and cx + hx < 0.0:
                pad = 0.0           # the zone is behind us and we are moving away from it: only real contact counts
            if abs(x - (cx + vx * t)) < hx + pad + hw + (ahead if going and cx + vx * t > x else 0.0) and abs(y - (cy + vy * t)) < hy + pad + hw:
                return t
            
    return None


# Find the smallest gap (m, without extra padding) to any mover over the prediction window. A negative value means the boxes overlap.
# Used to choose the 'least bad' lane when none are completely clear.
def min_gap(preds, y_goal, v_fwd, lat_v, hw, zh, horizon=4.0, dt=0.2):
    best = math.inf

    for k in range(int(horizon / dt) + 1):
        t = k * dt
        y = math.copysign(min(abs(y_goal), lat_v * t), y_goal) if y_goal else 0.0
        x = v_fwd * t
        for cx, cy, hx, hy, z0, z1, vx, vy, pad0, growth in preds:
            if z1 < -zh or z0 > zh:
                continue
            best = min(best, max(abs(x - (cx + vx * t)) - hx - hw, abs(y - (cy + vy * t)) - hy - hw))

    return best

# Find the fastest forward speed (100/75/50/25/0%) that avoids a predicted collision while sliding to y_goal.
# Returns (scale, urgent). urgent means even stopping would result in a hit, so the drone needs to dodge now.
def plan_vs_movers(preds, y_goal, v_nom, lat_v, hw, zh, horizon=4.0, ahead=0.0):

    # `ahead` adds extra room in front of the drone while it moves.
    for sc in (1.0, 0.75, 0.5, 0.25, 0.0):
        if first_conflict(preds, y_goal, v_nom * sc, lat_v, hw, zh, horizon, ahead=ahead) is None:
            return sc, False
        
    return 0.0, True


# ===============================================================================================================
# ============================================= THE MAIN ROS 2 NODE =============================================
# ===============================================================================================================

# Main drone controller. on_timer() runs rate_hz times per second.
class WaypointFollower(Node):
    # Normal state order: WAIT -> STREAM -> ENGAGE -> FLY -> LAND (or HOLD) -> DONE
    # If stuck: FLY -> RECENTER -> RTH (return home) -> LAND
    
    # ================== setup ==================
    def __init__(self):
        super().__init__("waypoint_follower")

        # declare every setting from PARAMS, then read the values into cfg
        free = ParameterDescriptor(dynamic_typing=True)
        for name, default in PARAMS.items():
            self.declare_parameter(name, default, free)
        cfg = {name: self.get_parameter(name).value for name in PARAMS}
        self.cfg = cfg

        # the waypoints arrive as one flat list: turn it into rows of three numbers
        raw = np.array(cfg["waypoints"], dtype=float).ravel()
        if raw.size == 0 or raw.size % 3:
            raise ValueError("waypoints must be a flat list of triples")
        wp = raw.reshape(-1, 3)

        # With GPS: waypoints are converted later, once PX4 tells us where (0, 0) is on the map.
        # Without GPS: they are already in local metres (north, east, up), so just flip 'up' into 'down'.
        self.use_gps = bool(cfg["use_gps"])
        self.wp_raw = wp
        self.wps = None if self.use_gps else np.column_stack([wp[:, 0], wp[:, 1], -wp[:, 2]])
        self.ref = None

        # copy each setting into its own variable (float() makes sure it is a number)
        f = lambda k: float(cfg[k])
        self.speed, self.accel, self.decel = f("speed"), f("accel"), f("decel")
        self.accept_radius, self.max_lead = f("accept_radius"), f("max_lead")
        self.land_at_end = bool(cfg["land_at_end"])
        self.rate_hz = f("rate_hz")
        self.obstacle_timeout = f("obstacle_timeout")
        self.box_hold = f("box_hold")
        self.require_front = bool(cfg["require_front"])
        self.allow_blind = bool(cfg["allow_blind_dodge"])
        self.slow_dist, self.stop_dist = f("slow_dist"), f("stop_dist")
        self.hw, self.zh = f("body_half_width"), f("height_band")
        self.clear_time, self.pause_time, self.give_up_time = f("clear_time"), f("pause_time"), f("give_up_time")
        self.lane_step, self.max_offset = f("lane_step"), f("max_offset")
        self.lat_speed, self.pass_margin = f("lat_speed"), f("pass_margin")
        self.plan_dist, self.brake_lead = f("plan_dist"), f("brake_lead")
        self.min_pass, self.left_bias = f("min_pass"), f("left_bias")
        self.memory_time, self.contradict_time = f("memory_time"), f("contradict_time")
        self.fov_half, self.view_range = math.radians(f("cam_fov_half_deg")), f("view_range")
        self.mem = []           # remembered obstacles: (box in route coordinates, last time seen)

        # moving obstacles
        self.mv_on = bool(cfg["mv_enabled"])
        self.mv_horizon, self.mv_margin = f("mv_horizon"), f("mv_margin")
        self.mv_hw = f("mv_body_half")
        self.mv_growth, self.mv_memory_time = f("mv_growth"), f("mv_memory_time")
        self.mv_trail_time, self.evade_lat_speed = f("mv_trail_time"), f("evade_lat_speed")
        self.mv_sway_window, self.mv_sway_memory = f("mv_sway_window"), f("mv_sway_memory")
        self.mv_hidden = f("mv_hidden_back")
        self.mv_brake = f("mv_brake_room")
        self.mv_retreat, self.mv_replan_gap = f("mv_retreat_speed"), f("mv_replan_gap")
        self.mv_fuse_gap, self.mv_probe = f("mv_fuse_gap"), f("mv_probe_time")
        self.standoff, self.mv_standoff = f("standoff"), f("mv_standoff")
        self.lead_now = f("brake_lead")
        self.mv_end_slack = f("mv_end_slack")
        self.mv_probe_hold, self.mv_unconf_pad = f("mv_probe_hold"), f("mv_unconf_pad")
        self.mv_probe_lat, self.mv_retreat_lat = f("mv_probe_lat"), f("mv_retreat_lat")
        self.vert_dz, self.vert_memory, self.vert_pad = f("vert_dz"), f("vert_memory"), f("vert_pad")
        self.fprints = []
        self.room_s0 = None
        self.jerk, self.jerk_emergency, self.speed_tau = f("jerk"), f("jerk_emergency"), f("speed_tau")
        self.carrot_slew, self.standoff_retreat_speed = f("carrot_slew"), f("standoff_retreat_speed")
        self.standoff_release, self.retreat_max = f("standoff_release"), f("retreat_max")

        # standoff debounce times
        self.standoff_dwell = f("standoff_dwell")
        self.standoff_exit = f("standoff_exit")
        self.decel_emergency = f("decel_emergency")
        self.acc_cmd, self.jerk_now = 0.0, self.jerk
        self.retreat_latched, self.retreat_s0 = False, None

        # Standoff is a debounced HOLD (not a reverse), so it cannot chatter.
        self.standoff_t_enter = None    # when the gap first dropped below 'enter'
        self.standoff_t_leave = None    # when the gap first rose above 'leave' (while latched)

        # Committed lane for the current dodge, measured from the route LINE (not the drone).
        self.commit_lane = 0.0          # signed offset (right +) we are committed to reach or go beyond
        self.commit_side = 0.0          # its sign, 0 = not committed. Cleared once back on the line
        self.commit_t = -1e9            # when the dodge was committed (recorded, but not read anywhere)
        self.accel_now = self.accel
        self.det_log_t = 0.0
        self.det_buf = []                 # boxes from the cameras (world frame) waiting to be merged and tracked
        self.det_count = {c: 0 for c in CAMS}   # how many box messages each camera gave, for the log
        self.mv_replan_t = -1e9     # last time a sideways move was changed because of a moving obstacle
        self.mv_settle, self.mv_unknown_ext = f("mv_settle_time"), f("mv_unknown_ext")
        self.mv_cfg = dict(gate=f("mv_gate"), win=f("mv_window"), speed_on=f("mv_speed_on"),
                           speed_off=f("mv_speed_off"), min_updates=int(f("mv_min_updates")),
                           calm=0.6, sway_calm=f("mv_sway_calm"), settle=f("mv_settle_time"),
                           keep_moving=self.mv_memory_time + 0.5, keep_bounded=self.mv_sway_memory + 0.5, keep_static=3.0, keep_unconf=f("mv_probe_hold"), probe=f("mv_probe_time"),
                           search_speed=f("mv_search_speed"), sway_window=f("mv_sway_window"))
        self.mtracks = []       # everything the cameras have seen lately, see MTrack
        self.evading_ids = set()   # track ids currently forcing an evade
        self.evading = False       # convenience: bool(evading_ids), kept in sync each tick
        self.mv_seen = set()    # ids of moving obstacles already announced in the log
        self.mv_swaying = set() # ids of obstacles already announced as 'keeps turning round'

        # the allowed lanes (sideways offsets from the line): 0, then 1 step right, 1 step left,
        # 2 steps right, 2 steps left, ... up to max_offset
        n = int(self.max_offset // self.lane_step)
        self.lanes = [0.0] + [s * k * self.lane_step for k in range(1, n + 1) for s in (1.0, -1.0)]

        # initial state
        self.state = "WAIT"

        # latest info from PX4: position (north, east, down), which way it faces, and if it can be trusted
        self.pos = None
        self.heading = 0.0
        self.pos_valid = False

        # PX4 status: armed? in offboard mode? has any status message arrived yet?
        self.armed = False
        self.offboard = False
        self.have_status = False

        # start-up bookkeeping (setpoints sent so far, time of the last command, log timers, ...)
        self.stream_count = 0
        self.last_cmd_t = 0.0
        self._log_t = {}
        self.t_last = None
        self.engage_t0 = None
        self.warned_offboard = False

        # hold_pos / hold_yaw = where to stay and which way to face when holding still.
        # home_pos = where RTH flies back to (saved when the first waypoint is reached).
        self.hold_pos = None
        self.hold_yaw = 0.0
        self.home_pos = None
        self.home_yaw = 0.0

        # The 'carrot' is the point we tell PX4 to fly to. It slides along the route line and the drone chases it.
            # seg = which leg of the route we are on,
            # seg_start = where that leg began,
            # carrot_s = how far along the leg the carrot is,
            # v = the carrot's speed
        self.seg = 0
        self.seg_start = None
        self.carrot_s = 0.0
        self.v = 0.0
        self.acc_cmd = 0.0
        self.fly_t0 = None
        self.off_cmd = 0.0      # sideways offset being commanded (right +)
        self.off_goal = 0.0
        self.dodge_side = 0.0   # +1 right / -1 left while going round something
        self.dodge_s = 0.0      # along-route position where this dodge started
        self.leg_done = False   # carrot has reached the end of the current leg

        # block_t0 = when we first got blocked (None = not blocked)
        # last_blocked_t = the last time something was in the way
        self.block_t0 = None
        self.last_blocked_t = -1e9

        # cross-track error (how far we are from the route line): running totals for the summary at the end
        self.xte_sum = self.xte_sq = self.xte_max = 0.0
        self.xte_n = 0
        self.hist = {c: [] for c in CAMS}   # (time, boxes, drone position) of recent messages per camera

        # when each camera last sent anything (used to tell whether it is running)
        self.box_t = {c: -1e9 for c in CAMS}

        # distance to the nearest obstacle ahead (inf = nothing ahead)
        self.fx = math.inf

        # for the dashboard
        self.outcome = None            # how the mission ended: "arrived", "returned" or "aborted" (None = still going)
        self.giveup_reason = ""        # why it decided to go home
        self.returning = False         # True once it has decided to go home
        self.path = []                 # flown path: (north, east, down, leg), leg 0 = outbound, 1 = on the way home
        self.mission_t = -1e9          # last time the status was published
        self.complete_msg = None       # the finished route as JSON text, published every 5 s once it exists
        self.complete_t = -1e9
        self.land_t0 = None

        # optional: log the flight to a CSV file if csv_path is set
        self.csv_file = self.csv = None
        if cfg["csv_path"]:
            self.csv_file = open(cfg["csv_path"], "w", newline="")
            self.csv = csv.writer(self.csv_file)
            self.csv.writerow(["t", "x_n", "y_e", "z_d", "carrot_n", "carrot_e", "carrot_d",
                               "cross_track", "offset_cmd", "front_clear_m", "target_index"])

        # message delivery settings that PX4 expects (best effort = fast, may drop a message now and then)
        pub_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        sub_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        
        # publishers: the offboard heartbeat, the position target, commands (arm / land), and the cross-track error
        self.mode_pub = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", pub_qos)
        self.sp_pub = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", pub_qos)
        self.cmd_pub = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", pub_qos)
        self.xte_pub = self.create_publisher(Float32, "/route/cross_track_error", 10)
        self.mission_pub = self.create_publisher(String, cfg["mission_topic"], 10)

        # subscribers: PX4 position, PX4 status, and the four obstacle-box topics
        self.create_subscription(VehicleLocalPosition, cfg["pos_topic"], self.on_pos, sub_qos)
        self.create_subscription(VehicleStatus, cfg["status_topic"], self.on_status, sub_qos)

        # one listener per camera (each one stores into self.hist and self.box_t)
        self.cb = {}
        for cam in CAMS:
            self.cb[cam] = self._make_box_cb(cam)
            self.create_subscription(Float32MultiArray, cfg[f"{cam}_topic"], self.cb[cam], 10)

        # run on_timer() rate_hz times a second: this is the main loop
        self._tick_durs = []
        self._tick_t0 = None
        self.create_timer(1.0 / self.rate_hz, self.on_timer)

        self.get_logger().info(
            f"{len(wp)} waypoints, speed {self.speed} m/s. Obstacle boxes from {[cfg[c + '_topic'] for c in CAMS]}")

    # ===== inputs from PX4 and cameras =====
    def on_pos(self, msg):
        # PX4 sends position (north, east, down) and heading. 'valid' = PX4 trusts its own position.
        self.pos = np.array([msg.x, msg.y, msg.z], dtype=float)
        self.heading = float(msg.heading)
        self.pos_valid = bool(getattr(msg, "xy_valid", True)) and bool(getattr(msg, "z_valid", True))
        # PX4 also tells us which lat/lon is (0, 0); we need that to convert GPS waypoints
        if self.use_gps and getattr(msg, "xy_global", False):
            self.ref = (float(msg.ref_lat), float(msg.ref_lon))

    def on_status(self, msg):
        # remember if the drone is armed and if PX4 is in offboard mode (our commands only work in offboard)
        self.armed = msg.arming_state == ARMED
        self.offboard = msg.nav_state == NAV_OFFBOARD
        self.have_status = True

    # Makes the listener for ONE camera's boxes (one listener per camera, so each knows its own name).
    def _make_box_cb(self, cam):
        def cb(msg):
            # the message is a flat list with 6 numbers per box: split it into boxes
            d = np.asarray(msg.data, dtype=float)
            boxes = [tuple(d[i:i + 6]) for i in range(0, len(d) - 5, 6)]
            # note the time, and where the drone was, so the boxes can be shifted later as the drone moves
            now = self._now()
            self.box_t[cam] = now
            p0 = None if self.pos is None else self.pos.copy()   # where the drone was when these boxes were measured
            # keep only the last box_hold seconds of messages, plus this new one
            self.hist[cam] = [h for h in self.hist[cam] if now - h[0] < self.box_hold] + [(now, boxes, p0)]
            # moving obstacles: match every box to something seen before, and work out its speed
            if self.mv_on and p0 is not None and boxes:
                self.det_count[cam] += 1
                self._track_boxes(now, boxes, p0, self.heading)

        return cb

    # ===== outputs to PX4 =====

    # current time in seconds
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # current time in microseconds (what PX4 messages want)
    def _stamp_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    # PX4 only accepts our control if we keep saying 'I'm controlling the position' many times a second.
    # This 'heartbeat' must never stop while flying.
    def publish_heartbeat(self):
        m = OffboardControlMode()
        m.timestamp = self._stamp_us()
        m.position = True
        self.mode_pub.publish(m)

    # Tell PX4 where to fly (north, east, down) and which way to face.
    def publish_setpoint(self, pos_ned, yaw):
        m = TrajectorySetpoint()
        m.timestamp = self._stamp_us()
        m.position = [float(pos_ned[0]), float(pos_ned[1]), float(pos_ned[2])]
        m.yaw = float(yaw)
        # set everything except position and yaw to NaN = 'ignore this', so only position + yaw are used
        for field in ("velocity", "acceleration", "jerk"):
            if hasattr(m, field):
                setattr(m, field, [math.nan] * 3)
        if hasattr(m, "yawspeed"):
            m.yawspeed = math.nan
        self.sp_pub.publish(m)

    # Send a command to PX4 (arm, change mode, land). Target 1 / 1 = the flight controller.
    def send_command(self, command, p1=0.0, p2=0.0):
        m = VehicleCommand()
        m.timestamp = self._stamp_us()
        m.command = int(command)
        m.param1 = float(p1)
        m.param2 = float(p2)
        m.target_system = 1
        m.target_component = 1
        m.source_system = 1
        m.source_component = 1
        m.from_external = True
        self.cmd_pub.publish(m)

    # ===== small helpers =====
    # Change state and print it in the log.
    def _set_state(self, new):
        self.get_logger().info(f"State: {self.state} -> {new}")
        if new == "LAND" and self.outcome is None:
            self.outcome = "aborted"      # landing without having finished the route or got home
        self.state = new

    # Print a message at most once every `seconds`, so the screen does not fill up.
    def _log_every(self, now, seconds, text):
        key = text[:24]   # each kind of message has its own timer
        if now - self._log_t.get(key, -1e9) >= seconds:
            self._log_t[key] = now
            self.get_logger().info(text)

    # A camera is 'alive' if it sent something recently.
    def _alive(self, cam, now):
        return now - self.box_t[cam] < self.obstacle_timeout

    # Returns a function: side_ok(d) = may we move that way? (d > 0 = right).
    # It needs that side's camera running, unless allow_blind_dodge is on.
    def _side_ok(self, now):
        left = self._alive("left", now) or self.allow_blind
        right = self._alive("right", now) or self.allow_blind

        return lambda d: right if d > 0 else left

    # Builds a message that explains why no lane was found (for the log).
    def _why_no_lane(self, now):
        missing = [c for c in ("left", "right") if not self._alive(c, now)]
        if missing and not self.allow_blind:
            return (f"Side camera(s) not publishing: {', '.join(missing)}. Start their clusterers "
                    f"(-p ns:=left / -p ns:=right), or use -p allow_blind_dodge:=true (test only).")
        if self.dodge_side:
            return (f"No lane on dodge side ({'right' if self.dodge_side > 0 else 'left'}). "
                    f"Widen max_offset, reduce pass_margin, or increase plan_dist.")
        
        return ("Every lane within max_offset is blocked ahead or beside it. Try a larger -p max_offset "
                "(your route corridor is about 5 m) or a lower -p pass_margin.")

    # Get the lanes on `side` that are at least as far out as the lane already committed to.
    # The offsets are measured from the route line, not the drone's current position.
    def _same_side_lanes(self, side):
        if side == 0.0:
            return list(self.lanes)
        commit = abs(self.commit_lane) if self.commit_side == side else 0.0
        return [l for l in self.lanes
                if l == 0.0
                or (l * side > 0 and abs(l) >= commit - 1e-6)
                or (l * side < 0 and abs(l) > commit + self.lane_step)]

    # Check whether the sideways strip from off_from to off_to is clear. The check starts from the drone's actual line offset, so it still works if the drone is behind the carrot.
    # Offsets are signed from the route line (right is positive).
    # Returns the first hit x, or inf if the strip is clear.
    def _slide_path_clear(self, boxes, cross, off_from, off_to, hw, zh, look_back=None):
        lo, hi = sorted((off_from, off_to))

        # the drone must traverse from cross to off_to, plus optionally peek behind the drone
        back = self.pass_margin if look_back is None else look_back

        # in body frame: right = -y, so a line offset L sits at y = -L
        y0 = -hi - hw
        y1 = -lo + hw

        # include the drone's own position so we never command a slide through something we are inside
        y0 = min(y0, -cross - hw)
        y1 = max(y1, -cross + hw)

        return first_hit_x(boxes, -back, hw, y0, y1, zh)

    # ===== standing obstacles: memory and current scene =====

    # Combine the camera detections with the obstacle memory.
    # Everything is stored in ROUTE coordinates (s along the route, l to the left, and absolute height), so an obstacle does not look like free space just because it left the camera view.
    # Returns the live and remembered boxes relative to the drone.
    def _remember(self, now, live, s_drone, cross, excl=()):

        # memory is turned off: just use what the cameras see right now
        if self.memory_time <= 0:
            return live
        
        # where the drone is in route coordinates: l_d = sideways (left +), alt = height above the start
        l_d, alt = -cross, -float(self.pos[2])

        # 1)
        # Add what the cameras see now: convert each box to route coordinates, merge it with any remembered box it overlaps, and stamp it with the current time.
        # Clip each box to the drone's altitude band BEFORE the union.
        # Without this, a thing that moves vertically (e.g: a sphere bobbing up and down) is seen at many different heights,and box_union grows its remembered box to span the whole sweep.
        # That remembered box then intersects our altitude band forever (memory_time), so we dodge a standing obstacle that isn't actually in the way.
        # Only the part of the box that was in our band when it was seen is worth remembering.
        alt_lo = alt - self.zh
        alt_hi = alt + self.zh
        for b in live:
            rb = (b[0] + s_drone, b[1] + l_d, b[2] + alt, b[3] + s_drone, b[4] + l_d, b[5] + alt)
            rb = (rb[0], rb[1], max(rb[2], alt_lo), rb[3], rb[4], min(rb[5], alt_hi))
            if rb[5] <= rb[2]:
                continue                    # the box never entered our altitude band: nothing to remember
            hits = [m for m in self.mem if box_overlap(m[0], rb)]
            self.mem = [m for m in self.mem if m not in hits]
            self.mem.append((box_union([rb] + [m[0] for m in hits]), now))

        # 2)
        # Throw away memories that are too old, too far behind, or contradicted by a camera.
        # (facings = the directions of the cameras that are running)
        facings = [FACING[c] for c in CAMS if self._alive(c, now)]
        keep = []
        for box, t in self.mem:
            # this remembered box, relative to the drone as it is now
            rel = (box[0] - s_drone, box[1] - l_d, box[2] - alt, box[3] - s_drone, box[4] - l_d, box[5] - alt)
            if excl and self._inside_any(rel, excl):
                continue                                    # a moving thing was here: it is not a standing obstacle

            if now - t > self.memory_time or rel[3] < -30.0:
                continue                                    # too old, or far behind us
            # drop remembered boxes that no longer overlap our altitude band. The stored box
            # was already clipped to the band when it was written, so any box reaching here still
            # overlapping the band is still relevant; one that has fallen outside (only possible if
            # the band itself moved) is not.
            if rel[5] <= -self.zh or rel[2] >= self.zh:
                continue
            if now - t > self.contradict_time:              # a camera can see the nearest part of it, and nothing is there
                nx, ny = min(max(0.0, rel[0]), rel[3]), min(max(0.0, rel[1]), rel[4])
                if in_view((nx, ny, 0.0, nx, ny, 0.0), facings, self.fov_half, self.view_range):
                    continue

            keep.append((box, t))

        self.mem = keep

        if self.mem:
            self._log_every(now, 5.0,
                f"Memory: {len(self.mem)} box(es); nearest z-span "
                f"[{min(m[0][2] for m in self.mem):.1f}, {max(m[0][5] for m in self.mem):.1f}] m "
                f"(our band ±{self.zh:.1f} m around {alt:.1f})")

        # give back the live boxes + the remembered ones, all relative to the drone again
        return live + [(b[0] - s_drone, b[1] - l_d, b[2] - alt, b[3] - s_drone, b[4] - l_d, b[5] - alt)
                       for b, t in self.mem]

    # Collect all the boxes the running cameras reported in the last box_hold seconds,
    # shifted for how far the drone has moved since, and turned to match the route direction.
    def _scene(self, now):
        c, s = math.cos(self.hold_yaw), math.sin(self.hold_yaw)
        boxes = []
        for cam in CAMS:
            # ignore cameras that have gone quiet
            if not self._alive(cam, now):
                continue
            for t, bl, p0 in self.hist[cam]:
                # ignore messages that are too old
                if now - t >= self.box_hold:
                    continue
                dx = dy = 0.0
                if p0 is not None and self.pos is not None:   # how far the drone has moved since the measurement
                    d = self.pos - p0
                    dx, dy = d[0] * c + d[1] * s, d[0] * s - d[1] * c
                # boxes were measured from where the drone was then: subtract its movement since,
                # so they are relative to where it is now
                boxes.extend((b[0] - dx, b[1] - dy, b[2], b[3] - dx, b[4] - dy, b[5]) for b in bl)

        # if the drone has turned away from the route direction, turn the boxes too
        return rotate_boxes(boxes, self.heading - self.hold_yaw)

    # ===== moving obstacles: tracking =====
    # Turn boxes from a camera (drone body frame) into world-frame boxes (north, east, up)
    # also keep them until the next tick, when boxes from all cameras are merged and matched to tracks (see the next function, _track_update).
    def _track_boxes(self, now, boxes, p0, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        alt = -float(p0[2])

        for b in boxes:
            # the 4 floor corners of the box, body frame (x forward, y left) -> north / east
            corners = [(b[0], b[1]), (b[0], b[4]), (b[3], b[1]), (b[3], b[4])]
            ns = [p0[0] + x * c + y * s for x, y in corners]
            es = [p0[1] + x * s - y * c for x, y in corners]
            self.det_buf.append((min(ns), min(es), alt + b[2], max(ns), max(es), alt + b[5]))

    # Merge the boxes that arrived since the last tick (all cameras), match them to tracks and work out speeds.
    def _track_update(self, now):
        dets, self.det_buf = fuse_dets(self.det_buf, self.mv_fuse_gap), []

        for d in dets:
            self._fp_update(d, now)
        
        before = {t.id for t in self.mtracks if t.moving}

        if dets:
            update_mtracks(self.mtracks, dets, now, self.mv_cfg)

        for t in self.mtracks:
            if t.moving and t.id not in before and t.id not in self.mv_seen:
                self.mv_seen.add(t.id)
                rng_m = float(np.hypot(t.c[0] - self.pos[0], t.c[1] - self.pos[1])) if self.pos is not None else float("nan")
                self.get_logger().info(f"Moving obstacle #{t.id}: {float(np.hypot(*t.v)):.1f} m/s "
                                       f"(north {t.v[0]:+.1f}, east {t.v[1]:+.1f}), {rng_m:.1f} m away, "
                                       f"first seen {now - t.born:.1f} s ago.")
                
            if t.bounded and t.id not in self.mv_swaying:
                self.mv_swaying.add(t.id)
                n0, e0, n1, e1 = track_envelope(t, now, self.mv_sway_window)
                self.get_logger().info(f"Obstacle #{t.id} keeps turning round: treating its whole sway area as no-go "
                                       f"({n1 - n0:.1f} m north-south, {e1 - e0:.1f} m east-west so far).")
                
        # how often did each camera give us boxes? (dropouts here are why a thing gets lost)
        if now - self.det_log_t >= 5.0:
            self.det_log_t = now
            self.get_logger().info("Detections in the last 5 s (box messages with something in them): "
                                   + ", ".join(f"{c} {n}" for c, n in self.det_count.items())
                                   + f"; tracks now: {len(self.mtracks)} ({sum(t.moving for t in self.mtracks)} moving).")
            self.det_count = {c: 0 for c in CAMS}

    # ===== unconfirmed and vertically-moving things =====
    # "Unconfirmed" = seen, but not yet confirmed to stand still: fewer than 3 sightings, or younger than mv_probe_time.
    # It may be a 'sweeping' obstacle only seen once per sweep, so no detour is planned around it,
    # and it keeps blocking the way (as an enlarged hold box) after it was last seen (mv_probe_hold seconds, or 3s once it has 3 sightings).

    # "fingerprints" record the height of things over time; one that moves up and down becomes a "pillar".
    def _fp_update(self, d, now):
        zc = (d[2] + d[5]) / 2
        best, bd = None, 1e9

        for r in self.fprints:
            b = r["box"]
            gap = math.hypot(max(b[0] - d[3], 0.0, d[0] - b[2]), max(b[1] - d[4], 0.0, d[1] - b[3]))
            if gap < 0.5 and gap < bd:
                best, bd = r, gap

        if best is None:
            best = dict(box=[d[0], d[1], d[3], d[4]], zs=deque(maxlen=60), last=now, vert=False)
            self.fprints.append(best)

        else:
            b = best["box"]
            nb = [min(b[0], d[0]), min(b[1], d[1]), max(b[2], d[3]), max(b[3], d[4])]
            if max(nb[2] - nb[0], nb[3] - nb[1]) <= 3.0:
                best["box"] = nb

        best["zs"].append((now, zc))
        best["last"] = now
        z = [x[1] for x in best["zs"] if now - x[0] <= 25.0]

        if len(z) >= 3 and max(z) - min(z) >= self.vert_dz:
            best["vert"] = True

        self.fprints = [r for r in self.fprints if now - r["last"] <= self.vert_memory + 5.0]

    # Is point c (north, east) inside a pillar?
    def _in_pillar(self, c, now):
        for r in self.fprints:
            if r["vert"] and now - r["last"] <= self.vert_memory:
                b = r["box"]
                if b[0] - 0.5 <= c[0] <= b[2] + 0.5 and b[1] - 0.5 <= c[1] <= b[3] + 0.5:
                    return True
                
        return False

    # Pillars as boxes in the route frame, tall enough to always be in our height band.
    def _pillar_boxes(self, now):

        if self.pos is None:
            return []
        
        c, s = math.cos(self.hold_yaw), math.sin(self.hold_yaw)
        out = []

        for r in self.fprints:
            if not r["vert"] or now - r["last"] > self.vert_memory:
                continue
            b = r["box"]
            hn, he = (b[2] - b[0]) / 2 + self.vert_pad, (b[3] - b[1]) / 2 + self.vert_pad
            dn, de = (b[0] + b[2]) / 2 - self.pos[0], (b[1] + b[3]) / 2 - self.pos[1]
            x, y = dn * c + de * s, dn * s - de * c
            hx = abs(c) * hn + abs(s) * he
            hy = abs(s) * hn + abs(c) * he
            if x + hx < -30.0:
                continue
            out.append((x - hx, y - hy, -2 * self.zh, x + hx, y + hy, 2 * self.zh))

        return out

    # Is this track still unconfirmed (and not already handled as a static pillar)?
    def _unconfirmed(self, t, now):
        if self._in_pillar(t.c, now):
            return False
        return (not t.moving) and (t.n < 3 or now - t.born < self.mv_probe) and \
               now - t.seen < (self.mv_probe_hold if t.n < 3 else 3.0)

    # Check whether an unconfirmed track is actually in our way:
    # it must be within plan_dist along the corridor and close enough sideways.
    # A new object 20m off to the side should not stop the planner.
    def _probing(self, now):
        if self.pos is None:
            return False
        
        c, s = math.cos(self.hold_yaw), math.sin(self.hold_yaw)
        alt = -float(self.pos[2])
        for t in self.mtracks:
            if not self._unconfirmed(t, now):
                continue
            if t.z1 - alt < -self.zh or t.z0 - alt > self.zh:
                continue
            dn, de = t.c[0] - self.pos[0], t.c[1] - self.pos[1]
            x, y = dn * c + de * s, dn * s - de * c
            hx = abs(c) * t.half[0] + abs(s) * t.half[1]
            hy = abs(s) * t.half[0] + abs(c) * t.half[1]
            if x - hx <= self.plan_dist and x + hx >= -1.0 and abs(y) - hy <= self.hw + self.mv_margin + 0.5:
                return True
            
        return False

    # Distance to the REAL near face (no padding along the route) of the nearest not-yet-confirmed thing that is within sideways reach of our line.
    # Used for the standoff, so a thing seen late and close counts, but a padded box does not.
    def _hold_gap(self, now):
        if self.pos is None:
            return math.inf
        
        c, s = math.cos(self.hold_yaw), math.sin(self.hold_yaw)
        alt = -float(self.pos[2])
        g = math.inf

        for t in self.mtracks:
            if not self._unconfirmed(t, now) or t.z1 - alt < -self.zh or t.z0 - alt > self.zh:
                continue
            dn, de = t.c[0] - self.pos[0], t.c[1] - self.pos[1]
            x, y = dn * c + de * s, dn * s - de * c
            hx = abs(c) * t.half[0] + abs(s) * t.half[1]
            hy = abs(s) * t.half[0] + abs(c) * t.half[1]
            # a threat for the standoff only if it is really CLOSE (straight-line distance to its real box),
            # so we never back
            # away from something far off to the side that we then cannot see again to confirm
            if x + hx > 0.3 and math.hypot(max(0.0, x - hx), max(0.0, abs(y) - hy - 0.4)) < self.mv_retreat_lat:
                g = min(g, max(0.0, x - hx))

        return g

    # Hold boxes (route frame, relative to the drone) for the things that are not yet confirmed to stand still.
    def _hold_boxes(self, now):
        if self.pos is None:
            return []
        c, s = math.cos(self.hold_yaw), math.sin(self.hold_yaw)
        alt = -float(self.pos[2])
        out = []
        for t in self.mtracks:
            if not self._unconfirmed(t, now):
                continue
            dn, de = t.c[0] - self.pos[0], t.c[1] - self.pos[1]
            x, y = dn * c + de * s, dn * s - de * c
            hx = abs(c) * t.half[0] + abs(s) * t.half[1] + self.mv_unconf_pad
            hy = abs(s) * t.half[0] + abs(c) * t.half[1] + self.mv_probe_lat
            out.append((x - hx, y - hy, t.z0 - alt, x + hx, y + hy, t.z1 - alt))
        return out

    # ===== moving obstacles: prediction =====

    # Build the prediction tuple for one track, using the same rules as _movers.
    # Returns None if the track is outside the prediction area.
    def _single_pred(self, t, now, c, s, alt):
        age = now - t.seen
        if not t.moving:
            return None
        
        hn, he = t.half[0] + self.mv_hidden, t.half[1] + self.mv_hidden
        rel = lambda n, e: ((n - self.pos[0]) * c + (e - self.pos[1]) * s,
                            (n - self.pos[0]) * s - (e - self.pos[1]) * c)
        
        if t.bounded or t.cross:
            if age > self.mv_sway_memory:
                return None
            ctr, u, s_lo, s_hi, lo_k, hi_k = track_extent(t, now, self.mv_sway_window)
            w = max(hn, he)
            perp = np.array([-u[1], u[0]])
            def box(a, b):
                pts = [rel(*(ctr + u * sa + perp * sw)) for sa in (a, b) for sw in (-w, w)]
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                return min(xs), min(ys), max(xs), max(ys)
            sl = self.mv_end_slack
            x0, y0, x1, y1 = box(s_lo - sl if lo_k else s_lo - self.mv_unknown_ext,
                                 s_hi + sl if hi_k else s_hi + self.mv_unknown_ext)
            return ((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2,
                    t.z0 - alt, t.z1 - alt, 0.0, 0.0, self.mv_margin, 0.0)
        
        if age > self.mv_memory_time:
            return None
        
        hx = abs(c) * hn + abs(s) * he
        hy = abs(s) * hn + abs(c) * he
        x, y = rel(t.c[0] + t.v[0] * age, t.c[1] + t.v[1] * age)
        vx, vy = t.v[0] * c + t.v[1] * s, t.v[0] * s - t.v[1] * c

        return (x, y, hx, hy, t.z0 - alt, t.z1 - alt, vx, vy, self.mv_margin + self.mv_growth * age, self.mv_growth)

    # Moving obstacles as predictions in the route frame, relative to the drone (x forward, y left).
    # preds = (cx, cy, half_x, half_y, z_lo, z_hi, vx, vy, extra_room, growth), one per moving obstacle.
    #   - a thing on a straight run (or heading towards us): its box is carried forward at its speed
    #   - a sideways mover that is new, or that keeps turning round: a fixed no-go STRIPE along the line it moves on.

    # An end we have not seen it turn round at is assumed to go on for mv_unknown_ext metres.
    # excl  = boxes (x_lo, y_lo, x_hi, y_hi) where a moving thing is or has been lately (only the part we really saw).
    # Standing-obstacle boxes centred inside these are ignored, so a moving thing does not leave fake obstacles behind it.
    def _movers(self, now):
        if self.pos is None:
            return [], []
        
        c, s = math.cos(self.hold_yaw), math.sin(self.hold_yaw)
        alt = -float(self.pos[2])

        def _keep(t):
            if t.moving:
                if t.bounded or t.cross or now - t.born < self.mv_settle:
                    return now - t.seen <= self.mv_sway_memory + 0.5
                return now - t.seen <= self.mv_memory_time + 0.5
            if (t.bounded or t.cross) and t.dormant_since is not None:
                return now - t.dormant_since <= self.mv_sway_memory
            if t.n < 3:
                return now - t.seen <= self.mv_probe_hold
            return now - t.seen <= 3.0
        
        self.mtracks = [t for t in self.mtracks if _keep(t)]
        rel = lambda n, e: ((n - self.pos[0]) * c + (e - self.pos[1]) * s, (n - self.pos[0]) * s - (e - self.pos[1]) * c)
        preds, excl = [], []

        for t in self.mtracks:
            age = now - t.seen

            if (not t.moving) and (t.bounded or t.cross) and t.dormant_since is not None:
                # dormant stripe: emit the frozen no-go box exactly like a bounded track, growth=0
                age = now - t.dormant_since
                if age > self.mv_sway_memory:
                    continue
                if t.dormant_env is not None:
                    ctr, u, s_lo, s_hi, lo_k, hi_k = t.dormant_env
                else:
                    ctr, u, s_lo, s_hi, lo_k, hi_k = track_extent(t, now, self.mv_sway_window)
                hn, he = t.half[0] + self.mv_hidden, t.half[1] + self.mv_hidden
                w = max(hn, he)
                perp = np.array([-u[1], u[0]])
                def _box(a, b):
                    pts = [rel(*(ctr + u * sa + perp * sw)) for sa in (a, b) for sw in (-w, w)]
                    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                    return min(xs), min(ys), max(xs), max(ys)
                sl = self.mv_end_slack
                x0, y0, x1, y1 = _box(s_lo - sl if lo_k else s_lo - self.mv_unknown_ext,
                                      s_hi + sl if hi_k else s_hi + self.mv_unknown_ext)
                preds.append(((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2,
                              t.z0 - alt, t.z1 - alt, 0.0, 0.0, self.mv_margin, 0.0))
                ox0, oy0, ox1, oy1 = _box(s_lo, s_hi)
                excl.append((ox0 - 0.5, oy0 - 0.5, ox1 + 0.5, oy1 + 0.5))
                continue

            if not t.moving:
                continue

            # half size, plus a little extra: the cameras only see the near side, so the far side may stick out
            hn, he = t.half[0] + self.mv_hidden, t.half[1] + self.mv_hidden
            vx, vy = t.v[0] * c + t.v[1] * s, t.v[0] * s - t.v[1] * c
            sideways = abs(vy) >= 0.5 * math.hypot(vx, vy)

            if sideways:
                t.cross = True          # remembered as a stripe from now on

            if t.bounded or t.cross:
                if age > self.mv_sway_memory:
                    continue
                ctr, u, s_lo, s_hi, lo_k, hi_k = track_extent(t, now, self.mv_sway_window)
                w = max(hn, he)
                perp = np.array([-u[1], u[0]])

                def box(a, b):
                    # the stripe from a to b along the axis, w wide each side, as a straight box in the route frame
                    pts = [rel(*(ctr + u * sa + perp * sw)) for sa in (a, b) for sw in (-w, w)]
                    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                    return min(xs), min(ys), max(xs), max(ys)

                sl = self.mv_end_slack
                x0, y0, x1, y1 = box(s_lo - sl if lo_k else s_lo - self.mv_unknown_ext,
                                     s_hi + sl if hi_k else s_hi + self.mv_unknown_ext)
                preds.append(((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2,
                              t.z0 - alt, t.z1 - alt, 0.0, 0.0, self.mv_margin, 0.0))
                ox0, oy0, ox1, oy1 = box(s_lo, s_hi)            # only what we really saw
                excl.append((ox0 - 0.5, oy0 - 0.5, ox1 + 0.5, oy1 + 0.5))
                continue

            if age > self.mv_memory_time:
                continue

            # half size in the route frame (a turned box is crooked: use the straight box around it)
            hx = abs(c) * hn + abs(s) * he
            hy = abs(s) * hn + abs(c) * he
            # where it should be NOW: last seen position + speed * time since (dead reckoning)
            x, y = rel(t.c[0] + t.v[0] * age, t.c[1] + t.v[1] * age)
            # the longer ago it was seen, the less sure we are, so keep more room
            preds.append((x, y, hx, hy, t.z0 - alt, t.z1 - alt, vx, vy, self.mv_margin + self.mv_growth * age, self.mv_growth))
            excl.append((x - hx - 0.5, y - hy - 0.5, x + hx + 0.5, y + hy + 0.5))

            for tt, n, e in list(t.samples):
                if now - tt <= self.mv_trail_time:
                    px, py = rel(n, e)
                    excl.append((px - hx - 0.5, py - hy - 0.5, px + hx + 0.5, py + hy + 0.5))

        return preds, excl

    # Is the centre of box b (x_lo, y_lo, z_lo, x_hi, y_hi, z_hi) inside any of the boxes in excl?
    @staticmethod
    def _inside_any(b, excl):
        cx, cy = (b[0] + b[3]) / 2, (b[1] + b[4]) / 2
        return any(e[0] <= cx <= e[2] and e[1] <= cy <= e[3] for e in excl)

    # ===== speed control and avoidance decisions =====
    def _step_speed(self, target, dt):
        # Move the forward speed self.v towards the target while limiting acceleration and jerk.
        dv = target - self.v
        dec = self.decel_emergency if self.jerk_now >= self.jerk_emergency else self.decel
        a_des = max(-dec, min(self.accel_now, dv / max(self.speed_tau, 1e-3)))
        da = self.jerk_now * dt
        self.acc_cmd += max(-da, min(da, a_des - self.acc_cmd))
        v_new = self.v + self.acc_cmd * dt
        if (self.v - target) * (v_new - target) < 0.0 and abs(v_new - target) < 0.15:   # arrived: do not ring around the target
            v_new, self.acc_cmd = target, 0.0
        self.v = v_new

    # _avoid runs once per tick while flying. In order, it:
        # 1. checks the front camera
        # 2. builds the obstacle scene
        # 3. checks moving obstacles
        # 4. decides blocked / clear
        # 5. picks or changes lanes
        # 6. moves the sideways offset
        # 7. sets the forward speed scale
        # 8. applies standoff

    def _avoid(self, now, dt, cross, s_drone):

        # Decide the forward speed scale (0..1) and update the sideways offset. Returns (scale, land).
        self.fx = math.inf

        # no front camera data: either stand still (safe) or fly on blind, depending on require_front
        if not self._alive("front", now):
            # drain det_buf: the other cameras keep feeding it, but nothing will match these boxes while we
            # are not planning. If we let it grow, a burst of stale boxes floods _track_update when the front
            # camera recovers, producing a giant fused blob and a bogus track.
            if self.mv_on:
                self.det_buf = []
            if self.require_front:
                self._log_every(now, 5.0, "No front obstacle data: holding. (Start the front clusterer, "
                                          "or run with -p require_front:=false)")
                return 0.0, False
            return 1.0, False

        # what the cameras see right now
        live = self._scene(now)

        # Moving obstacles:
            # preds = where they are predicted to be,
            # excl = where they have been lately.
        # They are handled by the prediction code below, so keep them out of the normal scene and the memory
        # (otherwise they leave a trail of fake standing obstacles behind them).
        if self.mv_on:
            self._track_update(now)
        preds, excl = self._movers(now) if self.mv_on else ([], [])
        if excl:
            live = [b for b in live if not self._inside_any(b, excl)]
        # on the way home the drone faces the other way, so the old memory is no use: live boxes only
        if self.state == "RTH":
            boxes = live
        else:
            boxes = self._remember(now, live, s_drone, cross, excl)
        if self.mv_on:
            boxes = boxes + self._pillar_boxes(now)
        core_boxes = boxes          # real things only (standing boxes + memory); the hold boxes below only stop us

        if self.mv_on:
            boxes = boxes + self._hold_boxes(now)

        if self.mv_on and self.evading_ids:
            alive = {t.id: t for t in self.mtracks if t.moving}
            self.evading_ids = {
                tid for tid in self.evading_ids
                if tid in alive and (now - alive[tid].seen <= self.mv_memory_time)
            }
            self.evading = bool(self.evading_ids)

        hw, zh = self.hw, self.zh
        # fx = distance to the nearest obstacle in the corridor ahead (half-width hw, only things near our height)
        fx = first_hit_x(boxes, 0.3, self.slow_dist, -hw, hw, zh)
        self.fx = fx

        # MOVING OBSTACLES. mv_scale = the fastest forward speed (0-1) with no predicted crash,
        # urgent = even standing still would get hit, so dodge right now.
        lat_v = self.evade_lat_speed if self.evading else self.lat_speed
        mv_scale, urgent, lane_free, near_preds, v_after = 1.0, False, None, [], None

        if preds:
            # rank preds by time-to-conflict against the CURRENT commanded lane (so the near threat wins)
            def t_conf(p):
                return first_conflict([p], cross - self.off_goal, self.speed, lat_v,
                                      self.mv_hw, zh, self.mv_horizon)
            keyed = [(t_conf(p), p) for p in preds]           # one call per pred
            keyed = [(t if t is not None else math.inf, p) for t, p in keyed]
            keyed.sort(key=lambda x: x[0])
            t_near = keyed[0][0] if keyed and keyed[0][0] < math.inf else None
            near_preds = [keyed[0][1]] if t_near is not None else []

            # far-horizon window for validating lanes: only up to when the near threat would have hit anyway
            far_horizon = self.mv_horizon if t_near is None else min(self.mv_horizon, t_near + 1.0)
            mv_scale, urgent = plan_vs_movers(preds, cross - self.off_goal, self.speed, lat_v,
                                              self.mv_hw, zh, self.mv_horizon, self.mv_brake)
            if urgent:
                # record WHICH tracks are urgent, so we do not clear the evade flag while a different mover is
                # still on us
                for t in self.mtracks:
                    if not t.moving:
                        continue
                    p = self._single_pred(t, now, math.cos(self.hold_yaw), math.sin(self.hold_yaw),
                                          -float(self.pos[2]))
                    if p is None:
                        continue
                    if first_conflict([p], cross - self.off_goal, 0.0, lat_v, self.mv_hw, zh,
                                      self.mv_horizon) is None:
                        continue
                    self.evading_ids.add(t.id)
                self.evading = bool(self.evading_ids)
                lat_v = self.evade_lat_speed
                self._log_every(now, 2.0, "Moving obstacle will hit us even if we stop: dodging now.")
            elif mv_scale < 1.0:
                self._log_every(now, 2.0, f"Moving obstacle: slowing down to {mv_scale:.0%}.")
            v_after = None if urgent else self.speed

            def lane_free(L):
                # (1) must be clear of the NEAR threat over the full horizon (this is the one that decides).
                # near_preds can be empty even when preds is not: a mover present but not on a collision
                # course with the CURRENT lane produces t_near = None. In that case skip to (2).
                if near_preds and first_conflict(near_preds, cross - L, 0.0, lat_v, self.mv_hw, zh,
                                                 self.mv_horizon, v_after=v_after,
                                                 slack=0.3, soft_slide=True) is not None:
                    return False
                # (2) must be clear of everything else over the (shorter) far window.
                # If there is no near threat, "everything else" is the whole pred list.
                rest = [p for p in preds if (not near_preds) or p is not near_preds[0]]
                if rest and first_conflict(rest, cross - L, 0.0, lat_v, self.mv_hw, zh,
                                           far_horizon, v_after=v_after,
                                           slack=0.3, soft_slide=True) is not None:
                    return False
                return True

            # standing still for a moving obstacle counts as blocked (so the give-up timer and lane search
            # apply)
            if mv_scale == 0.0 or urgent:
                self.last_blocked_t = now
                if self.block_t0 is None:
                    self.block_t0 = now
                    self.get_logger().info("Moving obstacle ahead: stopping.")

        # BLOCKED / CLEAR: blocked = an obstacle at or inside stop_dist + 0.5 m. Once blocked, we only count as
        # clear again after clear_time seconds with nothing in the way (so flickering cannot make us creep forward).
        if fx <= self.stop_dist + 0.5:   # declared blocked just before the speed fades to zero (no endless creeping)
            self.last_blocked_t = now
            if self.block_t0 is None:
                self.block_t0 = now
                self.get_logger().info(f"Obstacle {fx:.1f} m ahead: stopping.")
        elif self.block_t0 is not None and now - self.last_blocked_t > self.clear_time:
            self.block_t0 = None
            self.get_logger().info("Path ahead is clear.")

        # blocked = the block timer is running, moving = a sideways move is under way,
        # side_ok = may we use the left / right camera
        blocked = self.block_t0 is not None
        moving = abs(self.off_goal - self.off_cmd) > 1e-3
        side_ok = self._side_ok(now)

        if blocked or self.off_goal != 0.0 or self.evading_ids:
            live_n = len(live)
            mem_n = len(self.mem)
            hold_n = len(boxes) - len(core_boxes)
            sx = first_hit_x(core_boxes, 0.3, self.slow_dist, -hw, hw, zh)
            sx_l = first_hit_x(core_boxes, 0.3, self.plan_dist, -1.5 - hw, -1.5 + hw, zh)   # left lane
            sx_r = first_hit_x(core_boxes, 0.3, self.plan_dist, +1.5 - hw, +1.5 + hw, zh)   # right lane
            self._log_every(now, 1.0,
                f"AVOID st={self.state} blk={blocked} off={self.off_cmd:+.1f}->{self.off_goal:+.1f} "
                f"fx={fx:.1f} sx={sx:.1f} L={sx_l:.1f} R={sx_r:.1f} "
                f"live={live_n} mem={mem_n} hold={hold_n} preds={len(preds)} "
                f"ev={sorted(self.evading_ids)} urg={urgent} gap={math.isfinite(first_hit_x(core_boxes, -3.0, -0.2, -hw, hw, zh))}")

        # Stuck for too long (give_up_time): give up. The first time -> recenter, then go home.
        # (The RECENTER check inside only applies if state is RECENTER, but this function is only called in FLY and RTH.)
        if blocked and now - self.block_t0 > self.give_up_time:
            if self.state == "RECENTER":
                self.get_logger().warn("Recovery also blocked: landing. " + self._why_no_lane(now))
                return 0.0, True
            self.get_logger().warn("Blocked too long with no way round: recentering before RTH. " + self._why_no_lane(now))
            return 0.0, "RECENTER"

        # Not sliding sideways right now, so we may decide on a new sideways move.
        no_lane = False
        need_room = False
        if not moving:
            # CASE 1: blocked for pause_time --> look for a lane to go round the obstacle
            # (a thing that is still new gets mv_probe_time seconds to show whether it moves, before we detour around it)
            if blocked and (urgent or (now - self.block_t0 > self.pause_time and not (self.mv_on and self._probing(now)))):
                lanes = self.lanes

                # A committed dodge side must still be escapable. At max offset and still urgent,
                # "only further out on this side" would leave just lane 0 and no way out. So try
                # same-side lanes first (when not urgent), then fall back to ALL lanes.
                sides = []
                if self.dodge_side and not urgent:
                    sides.append(self._same_side_lanes(self.dodge_side))
                sides.append(self.lanes) # unconditional fallback

                # dedupe identical lists (cheap; avoids re-running choose_lane twice on the same set)
                uniq, seen = [], set()
                for L in sides:
                    key = tuple(L)
                    if key not in seen:
                        seen.add(key)
                        uniq.append(L)
                sides = uniq

                lane = None
                for lanes_try in sides:
                    lane = choose_lane(boxes, cross, lanes_try, hw, zh, self.plan_dist,
                                       self.pass_margin, side_ok, self.left_bias, lane_free)
                    if lane is not None:
                        break

                # about to be hit and no lane is completely clear: take the least bad one, but on ALL lanes
                if lane is None and urgent and preds:
                    all_lanes = self.lanes
                    gaps = {L: min_gap(preds, cross - L, 0.0, lat_v, self.mv_hw, zh, self.mv_horizon)
                            for L in all_lanes}
                    g_best = max(gaps.values())
                    if g_best > 0.1:
                        lane = choose_lane(boxes, cross, all_lanes, hw, zh, self.plan_dist,
                                           self.pass_margin, side_ok, self.left_bias,
                                           lambda L: gaps[L] >= g_best - 0.3)

                if lane is not None and abs(lane - self.off_cmd) > 1e-3:
                    if lane != 0.0:
                        new_side = 1.0 if lane > 0 else -1.0
                        if new_side != self.dodge_side:
                            # changing sides: NEW dodge. Re-anchor the along-route counter AND the committed
                            # lane.
                            self.dodge_s = s_drone
                            self.commit_t = now
                        self.dodge_side = new_side
                        # Latch / extend the commit to this lane (line-anchored).
                        self.commit_side = new_side
                        self.commit_lane = lane
                    else:
                        # returning to the line: drop the commit so the next dodge is a fresh one
                        self.commit_side = 0.0
                        self.commit_lane = 0.0
                    self.off_goal = lane
                    self.get_logger().info(
                        f"Going around: moving to {lane:+.1f} m "
                        f"({'right' if lane > self.off_cmd else 'left'}) of the line.")

            # CASE 2: not blocked and we are off the line: go back to the line once we are far enough past
            # the obstacle (min_pass), or the carrot has already reached the end of the leg
            elif not blocked and abs(self.off_cmd) > 1e-3 and (s_drone - self.dodge_s >= self.min_pass or self.leg_done):
                # only go back if the move back AND the line ahead are both clear
                lane = choose_lane(boxes, cross, [0.0], hw, zh, self.plan_dist, self.pass_margin, side_ok, 0.0, lane_free)
                if lane is not None:
                    self.off_goal = 0.0
                    self.commit_lane = 0.0
                    self.get_logger().info("Clear of the obstacle: returning to the line.")

        # a moving obstacle is now predicted to hit us in the lane we are sliding to: pick another lane and keep
        # sliding (stopping half way would leave us in its path). If there is no other lane, carry on to the same one.
        gap = 0.2 if urgent else self.mv_replan_gap
        _check = near_preds or preds
        if _check and abs(self.off_goal - self.off_cmd) > 1e-3 and now - self.mv_replan_t >= gap and \
                first_conflict(_check, cross - self.off_goal, 0.0, lat_v, self.mv_hw, zh, self.mv_horizon,
                               v_after=v_after, soft_slide=True) is not None:
            
            # try lanes further out on the SAME side first (no wobbling across the obstacle's path),
            # and only if none of those is safe, try every lane
            out = [l for l in self.lanes if l * self.off_goal > 0 and abs(l) > abs(self.off_goal) + 1e-6]
            alt = choose_lane(boxes, cross, out, hw, zh, self.plan_dist, self.pass_margin, side_ok, self.left_bias, lane_free) if out else None
            if alt is None:
                alt = choose_lane(boxes, cross, self.lanes, hw, zh, self.plan_dist, self.pass_margin, side_ok, self.left_bias, lane_free)
            if alt is not None and abs(alt - self.off_goal) > 1e-3:
                self.off_goal = alt
                self.commit_side = 1.0 if alt > 0 else (-1.0 if alt < 0 else 0.0)
                self.commit_lane = alt
                self.mv_replan_t = now
                self.get_logger().info(f"Moving obstacle: changing the sideways move to {alt:+.1f} m.")
        if abs(self.off_goal - self.off_cmd) > 1e-3:
            d = self.off_goal - self.off_cmd
            sgn = 1.0 if d > 0 else -1.0
            hit = self._slide_path_clear(boxes, cross, self.off_cmd, self.off_goal, hw, zh)
            if not side_ok(sgn) or hit < math.inf:
                self.off_goal = self.off_cmd
                self.get_logger().warn("Sideways move blocked: stopping and re-planning.")
            else:
                self.off_cmd += sgn * min(abs(d), lat_v * dt)

        # the sideways move is finished and nothing is about to hit us: back to the calm sideways speed
        if abs(self.off_goal - self.off_cmd) <= 1e-3 and not self.evading_ids:
            self.evading = False

        # back on the line and not blocked: forget which side we were dodging
        if abs(self.off_cmd) < 1e-3 and abs(self.off_goal) < 1e-3 and not blocked:
            self.dodge_side = 0.0
            self.commit_side = 0.0
            self.commit_lane = 0.0

        # scale = forward speed from 0 (stop) to 1 (full). It fades from full at slow_dist down to 0 at
        # stop_dist, and is 0 whenever we are blocked.
        scale = 1.0
        if fx < self.slow_dist:
            scale = max(0.0, min(1.0, (fx - self.stop_dist) / (self.slow_dist - self.stop_dist)))
        if blocked:
            scale = 0.0

        # a moving obstacle may ask for a lower speed than the standing obstacles do
        scale = min(scale, mv_scale)

        # about to be hit, hovering would not help and there is no lane to dodge into: back away along the route
        self.accel_now = self.accel
        self.jerk_now = self.jerk
        fleeing = False

        # NOTE: no_lane is set to False above and never changed, so this block currently never runs.
        if no_lane and urgent and self.mv_retreat > 0 and abs(self.off_goal - self.off_cmd) <= 1e-3:
            head_on = any((vx < -0.3 or vx > 0.3) and abs(vx) > 0.7 * math.hypot(vx, vy)
                          and not (z1 < -zh or z0 > zh)
                          for cx, cy, hx, hy, z0, z1, vx, vy, pad0, growth in preds)
            
            # retreat is only allowed if BACKING UP is itself clear of every other mover
            retreat_safe = first_conflict(preds, cross - self.off_goal, -self.mv_retreat, lat_v,
                                          self.mv_hw, zh, self.mv_horizon,
                                          v_after=None, slack=0.0, soft_slide=True) is None
            if head_on and retreat_safe:
                scale = -min(1.0, self.mv_retreat / self.speed)
                self.jerk_now = self.jerk_emergency
                self._log_every(now, 2.0, "Head-on mover with no lane: backing away.")
            elif head_on and not retreat_safe:

                # retreat would fly us into the OTHER mover: pick the least-bad lane instead, even if its gap is tiny
                self._log_every(now, 2.0, "Head-on mover but retreat is unsafe: choosing least-bad lane.")

                # least-bad lane search (mirrors the earlier gaps block)
                gaps = {L: min_gap(preds, cross - L, 0.0, lat_v, self.mv_hw, zh, self.mv_horizon)
                        for L in self.lanes}
                g_best = max(gaps.values())
                if g_best > -0.5:  # a lane that at least barely avoids contact
                    best_lane = max(gaps, key=gaps.get)
                    self.off_goal = best_lane
                    self.commit_side = 1.0 if best_lane > 0 else (-1.0 if best_lane < 0 else 0.0)
                    self.commit_lane = best_lane
                    self.dodge_side = self.commit_side
                    scale = 0.0
                    self.jerk_now = self.jerk
                else:
                    # truly boxed in: hold still (standoff logic below may act)
                    scale = 0.0
                    self.jerk_now = self.jerk
            else:
                scale = 0.0
                self.jerk_now = self.jerk
                self._log_every(now, 2.0, "Sideways mover with no lane: holding.")

        # ==== STANDOFF: a debounced HOLD, not a reverse ====
        # g = clearance to the nearest REAL thing ahead:
        # standing boxes and the predicted bodies of movers / sway stripes (NOT the padded hold boxes, which only stop us).
        # Hysteresis plus a  dwell time stop it flickering on and off from tick to tick.
        g = min(first_hit_x(core_boxes, 0.3, self.slow_dist, -hw, hw, zh),
                self._hold_gap(now) if self.mv_on else math.inf)
        for cx, cy, hx, hy, z0, z1, vx, vy, pad0, growth in preds:
            if z1 < -zh or z0 > zh or cx < -0.2 or abs(cy) >= hy + pad0 + self.mv_hw:
                continue
            g = min(g, max(0.0, cx - hx - 0.3)) # predicted body only (no padding)

        enter, leave = self.standoff, self.standoff + self.standoff_release

        dodging = abs(self.off_goal - self.off_cmd) > 1e-3
        # "stalled" = we were dodging but the slide has not progressed for >0.2 s, so standoff should own the response
        stalled = dodging and abs(self.off_cmd - getattr(self, "_last_off_cmd", self.off_cmd)) < 1e-3
        self._stalled_since = getattr(self, "_stalled_since", None) or (now if stalled else None)
        if not stalled:
            self._stalled_since = None
        slide_stalled = stalled and (now - (self._stalled_since or now)) > 0.2
        self._last_off_cmd = self.off_cmd

        standoff_may_act = ((not dodging) or slide_stalled) and (not urgent) and (not fleeing) and (not self.evading)

        if standoff_may_act:
            # debounce the transitions
            if g < enter:
                self.standoff_t_leave = None
                if self.standoff_t_enter is None:
                    self.standoff_t_enter = now
            elif g >= leave:
                self.standoff_t_enter = None
                if self.standoff_t_leave is None:
                    self.standoff_t_leave = now
            else:
                # inside the hysteresis band: hold whichever state we were in, reset the other timer
                self.standoff_t_leave = None if self.retreat_latched else self.standoff_t_leave

            # latch only after the gap stayed below 'enter' for standoff_dwell seconds
            if (self.standoff_t_enter is not None
                    and now - self.standoff_t_enter >= self.standoff_dwell):
                if not self.retreat_latched:
                    self.retreat_s0 = s_drone
                self.retreat_latched = True
                self.jerk_now = self.jerk_emergency
            # release only after the gap stayed above 'leave' for standoff_exit seconds
            if (self.retreat_latched and self.standoff_t_leave is not None
                    and now - self.standoff_t_leave >= self.standoff_exit):
                self.retreat_latched = False
                self.standoff_t_leave = None
                self.retreat_s0 = None
        else:
            # something else is handling it: clear our timers so we start fresh next time we own it
            self.standoff_t_enter = None
            self.standoff_t_leave = None

        if self.fx < self.stop_dist and self.v > 0.3:    # already inside the planned stopping distance and still moving: brake hard
            self.jerk_now = self.jerk_emergency
        self.lead_now = 0.0 if (g < leave or self.fx < self.stop_dist or preds) else self.brake_lead
        if scale > 0.0 and g < leave + 1.0 and not fleeing:       # forward speed fades to zero as the room runs out
            scale = min(scale, max(0.0, (g - leave) / 1.0))

        # STANDOFF HOLDS STILL, IT DOES NOT REVERSE.
        if self.retreat_latched and standoff_may_act:
            scale = 0.0
            self._log_every(now, 2.0, f"Too close to an obstacle ({g:.1f} m): holding still.")
            if self.retreat_s0 is not None:
                backed = self.retreat_s0 - s_drone
                if backed >= self.retreat_max:
                    self.retreat_latched = False
                    self.retreat_s0 = None

        # NOTE: need_room is set to False above and never changed, so backing off to make room never runs
        # this was because during testing, the drone frequently got stuck in loops of retreating and moving
        # forward without changing much, hence the decision to turn it off.
        if need_room:
            if self.room_s0 is None:
                self.room_s0 = s_drone
            room_behind = (self._alive("back", now) or self.allow_blind) and \
                first_hit_x(core_boxes, -3.0, -0.2, -hw, hw, zh) == math.inf
            if room_behind and self.room_s0 - s_drone < self.retreat_max:
                scale = -min(1.0, self.standoff_retreat_speed / self.speed)
                self.jerk_now = self.jerk
                self._log_every(now, 2.0, f"Too close to sidestep ({fx:.1f} m): backing off to make room.")
        else:
            self.room_s0 = None

        return scale, False

    def _avoid_rth(self, now, dt, cross, s_drone):
        # Same as _avoid, but if the drone gets blocked again while returning home, land in place instead of starting another RECENTER.
        scale, result = self._avoid(now, dt, cross, s_drone)

        if result == "RECENTER":

            # In RTH, don't RECENTER again, land.
            self.get_logger().warn("RTH: blocked again with no way around — landing in place.")
            return 0.0, True
        
        return scale, result

    # ===== state changes =====
    # Start the route: the first leg begins at the drone's current position.
    def _begin_flight(self, now):
        self.seg = 0
        self.seg_start = self.pos.copy()
        self.carrot_s = 0.0
        self.fly_t0 = now
        self.mem = []
        self.leg_done = False
        self._set_state("FLY")

    # Start RECENTER: slide back onto the route line before heading home.
    # cross = how far off the line we are, r = the sideways direction.
    def _begin_recenter(self, now, cross, r):

        # the decision to give up on the destination and go home
        self.returning = True
        self.giveup_reason = f"blocked for over {self.give_up_time:.0f} s with no way round"

        # already on the line: go straight to RTH
        if abs(cross) < 0.1:
            self.get_logger().info("RECENTER: already on line, backtracking before RTH.")
            self._begin_return_home(now)
            return
        
        # remember how far we still have to slide, in which direction, and the point we slide from
        self.recenter_offset = cross
        self.recenter_r = r.copy()
        self.recenter_carrot = self.pos.copy()
        self.get_logger().info(
            f"RECENTER: sliding from {cross:+.1f} m to 0 m before backtrack.")
        
        # reset the 'blocked' timer
        self.block_t0 = None
        self.last_blocked_t = -1e9
        self._set_state("RECENTER")

    # Start RTH (return to home): reverse the route and fly it back.
    def _begin_return_home(self, now):

        # we never saved a home point, so there is nowhere to go: land here
        if self.home_pos is None:
            self.get_logger().warn("No home position captured: landing in place.")
            self.last_cmd_t = 0.0
            self._set_state("LAND")
            return
        self.get_logger().info(
            f"Returning to spawn at NED {np.round(self.home_pos, 1).tolist()}")
        
        # Build reverse route: from current position → waypoints backwards → home.
        # The current leg is self.wps[self.seg] with start self.seg_start.
        route = []
        for i in range(self.seg - 1, -1, -1):
            route.append(self.wps[i].copy())
        route.append(self.home_pos.copy())
        self.wps = np.array(route)

        # reset the flight bookkeeping for the new (reversed) route
        self.seg = 0
        self.seg_start = self.pos.copy()
        self.carrot_s = 0.0
        self.v = 0.0
        self.acc_cmd = 0.0
        self.off_cmd = self.off_goal = 0.0
        self.dodge_side = 0.0
        self.mem = []
        self.leg_done = False

        # throw away old camera boxes: they were measured while facing the other way
        self.hist = {c: [] for c in CAMS}
        self.block_t0 = None
        self.last_blocked_t = -1e9
        self._set_state("RTH")

    # Last waypoint reached: land, or hold still (depends on land_at_end).
    def _finish_route(self):
        self.get_logger().info("Route complete.")
        self.outcome = "arrived"
        self._print_summary()
        if self.land_at_end:
            self.last_cmd_t = 0.0
            self._set_state("LAND")
        else:
            self.hold_pos = self.wps[-1].copy()
            self._set_state("HOLD")

    # Print the cross-track error stats (how far off the line the drone was): mean, RMSE and max.
    def _print_summary(self):
        if self.xte_n:
            self.get_logger().info(
                f"Cross-track error over {self.xte_n} samples: mean {self.xte_sum / self.xte_n:.2f} m, "
                f"RMSE {math.sqrt(self.xte_sq / self.xte_n):.2f} m, max {self.xte_max:.2f} m")

    # ===== dashboard status =====
    # Is the current leg the straight-up takeoff leg?
    def _leg_is_vertical(self):
        if self.wps is None or self.seg_start is None or self.seg >= len(self.wps):
            return False
        v = self.wps[self.seg] - self.seg_start
        return math.hypot(v[0], v[1]) <= 1.0

    # What is the drone doing, in a form the dashboard can show (a small JSON-friendly dict)?
    def _mission_status(self, now):
        s = self.state
        blocked = self.block_t0 is not None
        sliding = abs(self.off_goal - self.off_cmd) > 1e-3
        off_line = abs(self.off_cmd) > 0.05
        slowing = math.isfinite(self.fx) and self.fx < self.slow_dist
        avoiding = s in ("FLY", "RTH") and (blocked or sliding or off_line or self.evading or slowing)
        why = ""
        if avoiding:
            ahead = f"{self.fx:.1f} m ahead" if math.isfinite(self.fx) else "ahead"
            if self.off_goal != 0.0:
                why = f"going around: {abs(self.off_goal):.1f} m {'right' if self.off_goal > 0 else 'left'} of the line"
            elif sliding or off_line:
                why = "obstacle passed: returning to the line"
            elif blocked:
                why = f"obstacle {ahead}: stopped, looking for a way round"
            elif slowing:
                why = f"obstacle {ahead}: slowing down"
            else:
                why = "dodging a moving obstacle"
        if s in ("WAIT", "STREAM", "ENGAGE"):
            phase, detail = "preparing", "waiting for PX4, then arming"
        elif s == "FLY":
            if self._leg_is_vertical():
                phase, detail = "takeoff", "climbing to the route altitude"
            else:
                phase = "avoiding" if avoiding else "following"
                detail = why if avoiding else "on the planned route"
        elif s == "RECENTER":
            phase, detail = "recentering", "no way round: moving back onto the line before heading home"
        elif s == "RTH":
            phase = "returning"
            if now - getattr(self, "rth_t0", now) < 2.0:
                detail = "turning around"
            else:
                detail = why if avoiding else "flying back to the start"
        else:                                           # HOLD, LAND, DONE: say how the mission ended
            phase = self.outcome or "aborted"
            ended = {"arrived": "final destination reached",
                     "returned": "final destination unapproachable: flew back to the start",
                     "aborted": "blocked with no way round: landing in place"}[phase]
            detail = ended + {"LAND": " (landing)", "DONE": " (landed)", "HOLD": " (holding)"}.get(s, "")
        return {"type": "mission", "phase": phase, "avoiding": bool(avoiding), "detail": detail, "state": s,
                "wp": [min(self.seg + 1, len(self.wps)), len(self.wps)] if self.wps is not None else None,
                "obstacle_m": round(float(self.fx), 1) if math.isfinite(self.fx) else None,
                "offset_m": round(float(self.off_cmd), 1), "reason": self.giveup_reason or None}

    # The flown path (as lat/lon so the dashboard can draw it) with a short summary.
    def _build_complete(self, now):
        if self.pos is None:
            return None
        leg = 1 if self.returning else 0
        pts = list(self.path) + [(float(self.pos[0]), float(self.pos[1]), float(self.pos[2]), leg)]
        dist = sum(math.dist(a[:3], b[:3]) for a, b in zip(pts, pts[1:]))
        msg = {"type": "mission_complete", "outcome": self.outcome or "aborted", "reason": self.giveup_reason or None,
               "distance_m": round(dist, 1), "duration_s": round(now - self.fly_t0, 1) if self.fly_t0 else None,
               "path": None}
        if self.xte_n:
            msg["xte_mean_m"] = round(self.xte_sum / self.xte_n, 2)
            msg["xte_max_m"] = round(self.xte_max, 2)
        if self.ref is not None:                       # lat/lon needs the origin PX4 told us about
            msg["path"] = []
            for n, e, d, lg in pts:
                lat, lon, up = ned_to_gps(n, e, d, *self.ref)
                msg["path"].append([round(lat, 7), round(lon, 7), round(up, 1), lg])
        return msg

    def _save_flown_route(self, msg):
        folder = str(self.cfg["flown_route_dir"])
        if not folder:
            return
        try:
            folder = os.path.expanduser(folder)
            os.makedirs(folder, exist_ok=True)
            name = os.path.join(folder, datetime.now().strftime("flown_route_%Y%m%d_%H%M%S.json"))
            with open(name, "w") as fh:
                json.dump(msg, fh)
            self.get_logger().info(f"Flown route saved to {name}")
        except OSError as e:
            self.get_logger().warn(f"Could not save the flown route: {e}")

    # Runs after every tick of the main loop: remember the path, publish the status, publish the finished route.
    def _mission_tick(self, now):

        # 1) remember where the drone has been (a point every 0.5m)
        if self.pos is not None and self.state in ("FLY", "RECENTER", "RTH", "LAND"):
            if not self.path or math.dist(self.pos, self.path[-1][:3]) >= 0.5:
                self.path.append((float(self.pos[0]), float(self.pos[1]), float(self.pos[2]), 1 if self.returning else 0))
                if len(self.path) > 3000:
                    self.path = self.path[::2]

        # 2) status, twice a second
        if now - self.mission_t >= 0.5:
            self.mission_t = now
            self.mission_pub.publish(String(data=json.dumps(self._mission_status(now))))

        # 3) the mission has ended: build the finished route once, then keep publishing it (the dashboard keeps the latest)
        if self.state == "LAND" and self.land_t0 is None:
            self.land_t0 = now
        ended = self.state in ("HOLD", "DONE") or (self.state == "LAND" and now - self.land_t0 > 20.0)
        if ended and self.complete_msg is None:
            msg = self._build_complete(now)
            if msg:
                self.complete_msg = json.dumps(msg)
                self.get_logger().info(f"Mission ended ({msg['outcome']}): {msg['distance_m']} m flown.")
                self._save_flown_route(msg)
        if self.complete_msg and now - self.complete_t >= 5.0:
            self.complete_t = now
            self.mission_pub.publish(String(data=self.complete_msg))

    # ===== main loop =====
    def on_timer(self):
        import time
        t0 = time.perf_counter()
        try:
            self._on_timer_body()
            try:                      # dashboard status: it can never be allowed to stop the flight code
                self._mission_tick(self._now())
            except Exception as e:
                self._log_every(self._now(), 5.0, f"Dashboard status error: {e!r}")
        finally:
            dur = time.perf_counter() - t0
            self._tick_durs.append(dur)
            if len(self._tick_durs) >= int(self.rate_hz * 5):   # every ~5 s
                a = np.array(self._tick_durs)
                self.get_logger().info(
                    f"TICK {1000*a.mean():.1f} ms mean, {1000*np.percentile(a,95):.1f} ms p95, "
                    f"{1000*a.max():.1f} ms max, n={len(a)}, "
                    f"tracks={len(self.mtracks)}")
                self._tick_durs = []

    # The main loop. Runs rate_hz times a second; does the job of the current state, then returns.
    def _on_timer_body(self):
        now = self._now()

        # dt = seconds since the last tick (kept between 0 and 0.2 so a hiccup cannot cause a big jump)
        dt = 0.0 if self.t_last is None else min(max(now - self.t_last, 0.0), 0.2)
        self.t_last = now

        # WAIT: wait until PX4 has told us everything we need (position, status, GPS origin)
        if self.state == "WAIT":
            self.publish_heartbeat()
            # GPS waypoints: convert them to local metres once we know where (0, 0) is
            if self.use_gps and self.wps is None and self.ref is not None:
                self.wps = np.array([gps_to_ned(la, lo, up, *self.ref) for la, lo, up in self.wp_raw])
                self.get_logger().info(f"GPS origin {self.ref} -> waypoints (NED): {np.round(self.wps, 1).tolist()}")
            # got everything: remember this spot to hold at, and move on to STREAM
            if self.pos is not None and self.pos_valid and self.have_status and self.wps is not None:
                self.hold_pos = self.pos.copy()
                self.hold_yaw = self.heading
                self._set_state("STREAM")
            else:
                self._log_every(now, 5.0, "Waiting for PX4 position, status and GPS origin...")
            return

        # STREAM then ENGAGE: PX4 refuses offboard mode unless it has already been receiving setpoints.
        # So first STREAM about 1 second of 'stay here' setpoints, then ENGAGE = ask for offboard mode and arm.
        if self.state in ("STREAM", "ENGAGE"):
            self.publish_heartbeat()
            self.publish_setpoint(self.hold_pos, self.hold_yaw)
            if self.state == "STREAM":
                self.stream_count += 1
                if self.stream_count >= int(self.rate_hz):
                    self.engage_t0 = now
                    self._set_state("ENGAGE")
                return
            
            # offboard + armed: start the route
            if self.armed and self.offboard:
                self._begin_flight(now)
                return
            
            # not yet: ask again once a second (mode 6 = offboard)
            if now - self.last_cmd_t >= 1.0:
                self.last_cmd_t = now
                self.send_command(CMD_MODE, 1.0, 6.0)
                self.send_command(CMD_ARM, 1.0)
                self.get_logger().info("Requesting offboard mode + arm...")

            # still not working after 10 s: tell the user to look for the reason
            if now - self.engage_t0 > 10.0:
                self._log_every(now, 5.0, "Still not armed/offboard. Check QGroundControl for the reason.")

            return

        # FLY: follow the route and avoid obstacles
        if self.state == "FLY":

            # The current leg goes from seg_start to target. vec / length = the leg, d3 = its direction (length 1).
            target = self.wps[self.seg]
            vec = target - self.seg_start
            length = float(np.linalg.norm(vec))
            d3 = vec / length if length > 1e-6 else np.zeros(3)

            # hvec / hlen = the same leg, but only along the ground (height ignored)
            hvec = np.array([vec[0], vec[1], 0.0])
            hlen = float(np.linalg.norm(hvec))

            # s_drone = how far along the leg the drone itself is
            s_drone = float((self.pos - self.seg_start) @ d3) if length > 1e-6 else 0.0
            if hlen > 1.0:   # a proper horizontal leg: obstacle avoidance is active
                u = hvec / hlen
                r = np.array([-u[1], u[0], 0.0])  # sideways direction, right of travel
                # face along the route

                self.hold_yaw = math.atan2(u[1], u[0])
                # cross = how far the drone is to the right of the line (negative = left)

                cross = float((self.pos - self.seg_start) @ r)
                self.leg_done = length > 1e-6 and self.carrot_s >= length - 1e-6

                # ask the avoidance code: scale = how fast to go (0..1), land = True or 'RECENTER' if we must give up
                scale, land = self._avoid(now, dt, cross, s_drone)

                # stuck: slide back to the line, then go home
                if land == "RECENTER":
                    self._begin_recenter(now, cross, r)
                    return

                # stuck again: land
                if land:
                    self.last_cmd_t = 0.0
                    self._set_state("LAND")
                    return

            # the initial straight-up takeoff leg
            else:
                r = np.zeros(3)
                cross = 0.0
                self.off_cmd = self.off_goal = 0.0
                self.fx = math.inf
                scale = 1.0

            s_drone = float((self.pos - self.seg_start) @ d3) if length > 1e-6 else 0.0

            # SPEED: speed up at 'accel' (gently) or slow down at 'decel' (quickly), aiming for speed * scale
            self._step_speed(self.speed * scale, dt)

            # MOVE THE CARROT forward, but only if it is not already more than max_lead ahead of the drone
            if length > 1e-6 and (self.carrot_s - s_drone) < self.max_lead:
                self.carrot_s = min(self.carrot_s + self.v * dt, length)
                if self.v < 0:      # backing away: the carrot must not run off behind the drone or before the start of the leg
                    self.carrot_s = max(self.carrot_s, 0.0, s_drone - self.max_lead)
            if scale <= 0.0 and length > 1e-6:    # blocked: stop the carrot at the drone
                lim = max(s_drone, 0.0) + self.lead_now
                if self.carrot_s > lim:
                    self.carrot_s = max(lim, self.carrot_s - self.carrot_slew * dt)

            # carrot position: along the line, then shifted sideways by the lane offset
            base = self.seg_start + d3 * self.carrot_s if length > 1e-6 else target.copy()
            carrot = base + r * self.off_cmd

            # send it to PX4
            self.publish_heartbeat()
            self.publish_setpoint(carrot, self.hold_yaw)

            # CROSS-TRACK ERROR = distance from the original route line: publish it and add it to the running
            # stats
            xte = abs(cross) if hlen > 1.0 else point_segment_distance(self.pos, self.seg_start, target)
            self.xte_pub.publish(Float32(data=float(xte)))
            self.xte_sum += xte
            self.xte_sq += xte * xte
            self.xte_max = max(self.xte_max, xte)
            self.xte_n += 1

            # save a row to the CSV log if it is turned on
            if self.csv:
                self.csv.writerow([f"{now - self.fly_t0:.2f}", *[f"{v:.3f}" for v in self.pos],
                                   *[f"{v:.3f}" for v in carrot], f"{cross:.3f}", f"{self.off_cmd:.2f}",
                                   f"{self.fx:.2f}", self.seg])
                
            # warn once if PX4 has left offboard mode
            if not self.offboard and not self.warned_offboard:
                self.warned_offboard = True
                self.get_logger().warn("PX4 left offboard mode (manual takeover or failsafe?).")

            # distance to the target; print progress once a second
            dist = float(np.linalg.norm(self.pos - target))
            self._log_every(now, 1.0, f"FLY target {self.seg + 1}/{len(self.wps)} dist {dist:.1f} m, "
                                      f"offset {cross:+.1f} m, ahead-clear {self.fx:.1f} m, v {self.v:.2f}")
            
            # end of the leg: the carrot has finished AND the drone is within accept_radius of the target
            if self.carrot_s >= length - 1e-6 and dist < self.accept_radius:
                self.get_logger().info(f"Reached waypoint {self.seg + 1}/{len(self.wps)}")

                # the first waypoint reached is saved as 'home' (where RTH will return to)
                if self.home_pos is None:
                    self.home_pos = self.pos.copy()
                    self.home_yaw = self.hold_yaw
                    self.get_logger().info(
                        f"Home position captured at NED {np.round(self.home_pos, 1).tolist()}")

                # start the next leg from here, and reset the per-leg bookkeeping
                self.seg_start = target.copy()
                self.seg += 1
                self.carrot_s = 0.0
                self.off_cmd = self.off_goal = 0.0
                self.dodge_side = 0.0
                self.leg_done = False
                self.mem = [] # the next leg has a different frame

                # that was the last leg
                if self.seg >= len(self.wps):
                    self._finish_route()
            return

        # RECENTER: slide sideways back onto the route line at lat_speed, then start RTH.
        if self.state == "RECENTER":

            # close enough to the line (within 5 cm): start RTH
            if abs(self.recenter_offset) < 0.05:
                self.get_logger().info("RECENTER: done, entering RTH.")
                self.recenter_offset = 0.0
                self._begin_return_home(now)
                return
            
            # move a small step towards the line this tick (never past it)
            step = min(abs(self.recenter_offset), self.lat_speed * dt)
            step_signed = math.copysign(step, self.recenter_offset)
            self.recenter_carrot = self.recenter_carrot - self.recenter_r * step_signed
            self.recenter_offset -= step_signed
            self.publish_heartbeat()
            self.publish_setpoint(self.recenter_carrot, self.hold_yaw)
            self._log_every(now, 1.0, f"RECENTER: off {self.recenter_offset:+.1f} m")
            return

        # RTH: fly the reversed route back home. It works like FLY (same dodging), but does not
        # collect cross-track stats, and landing replaces a second RECENTER.
        if self.state == "RTH":

            # Pre-turn hold: give the cameras 2 s to refill with post-turn boxes.
            if not hasattr(self, "rth_t0"):
                self.rth_t0 = now

            if now - self.rth_t0 < 2.0:
                if self.mv_on:
                    self.det_buf = []
                self.publish_heartbeat()
                self.publish_setpoint(self.pos.copy(), self.hold_yaw)
                self._log_every(now, 1.0, "RTH: turning around...")
                return

            # The rest of this block mirrors FLY above (without the CSV log and cross-track stats).
            target = self.wps[self.seg]
            vec = target - self.seg_start
            length = float(np.linalg.norm(vec))
            d3 = vec / length if length > 1e-6 else np.zeros(3)
            hvec = np.array([vec[0], vec[1], 0.0])
            hlen = float(np.linalg.norm(hvec))
            s_drone = float((self.pos - self.seg_start) @ d3) if length > 1e-6 else 0.0
            if hlen > 1.0:
                u = hvec / hlen
                r = np.array([-u[1], u[0], 0.0])
                self.hold_yaw = math.atan2(u[1], u[0])
                cross = float((self.pos - self.seg_start) @ r)
                self.leg_done = length > 1e-6 and self.carrot_s >= length - 1e-6

                # In RTH state, we still dodge but if we give up a second time, land.
                scale, land = self._avoid_rth(now, dt, cross, s_drone)
                if land:
                    self.last_cmd_t = 0.0
                    self._set_state("LAND")
                    return
            else:
                r = np.zeros(3)
                cross = 0.0
                self.off_cmd = self.off_goal = 0.0
                self.fx = math.inf
                scale = 1.0

            s_drone = float((self.pos - self.seg_start) @ d3) if length > 1e-6 else 0.0
            self._step_speed(self.speed * scale, dt)
            if length > 1e-6 and (self.carrot_s - s_drone) < self.max_lead:
                self.carrot_s = min(self.carrot_s + self.v * dt, length)
                if self.v < 0:      # backing away: the carrot must not run off behind the drone or before the start of the leg
                    self.carrot_s = max(self.carrot_s, 0.0, s_drone - self.max_lead)
            if scale <= 0.0 and length > 1e-6:
                lim = max(s_drone, 0.0) + self.lead_now
                if self.carrot_s > lim:
                    self.carrot_s = max(lim, self.carrot_s - self.carrot_slew * dt)
            base = self.seg_start + d3 * self.carrot_s if length > 1e-6 else target.copy()
            carrot = base + r * self.off_cmd

            self.publish_heartbeat()
            self.publish_setpoint(carrot, self.hold_yaw)

            if not self.offboard and not self.warned_offboard:
                self.warned_offboard = True
                self.get_logger().warn("PX4 left offboard mode.")

            dist = float(np.linalg.norm(self.pos - target))
            self._log_every(now, 1.0, f"RTH dist {dist:.1f} m, offset {cross:+.1f} m, "
                                      f"ahead-clear {self.fx:.1f} m, v {self.v:.2f}")
            
            # end of the leg: start the next one; after the last one, land at home
            if self.carrot_s >= length - 1e-6 and dist < self.accept_radius:
                self.get_logger().info(f"RTH: reached waypoint {self.seg + 1}/{len(self.wps)}")
                self.seg_start = target.copy()
                self.seg += 1
                self.carrot_s = 0.0
                self.off_cmd = self.off_goal = 0.0
                self.dodge_side = 0.0
                self.leg_done = False
                self.mem = []
                if self.seg >= len(self.wps):
                    self.get_logger().info("RTH: reached spawn, landing.")
                    self.outcome = "returned"
                    self.hold_pos = self.home_pos.copy()
                    self.hold_yaw = self.home_yaw
                    self.last_cmd_t = 0.0
                    self._set_state("LAND")
            return

        # HOLD: stay put at hold_pos (the route is finished and land_at_end is off)
        if self.state == "HOLD":
            self.publish_heartbeat()
            self.publish_setpoint(self.hold_pos, self.hold_yaw)
            return

        # LAND: send the land command once a second until the drone has disarmed, then DONE
        if self.state == "LAND":
            if now - self.last_cmd_t >= 1.0:
                self.last_cmd_t = now
                self.send_command(CMD_LAND)
                self.get_logger().info("Landing...")
            if not self.armed:
                self._set_state("DONE")
            return

    # Close the CSV file when shutting down.
    def close(self):
        if self.csv_file:
            self.csv_file.close()


# =======================================================================================================
# ============================================= ENTRY POINT =============================================
# =======================================================================================================

# Start ROS, run the node until Ctrl+C or otherwise killed, then shut down cleanly.
def main(args=None):
    rclpy.init(args=args)
    node = WaypointFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()