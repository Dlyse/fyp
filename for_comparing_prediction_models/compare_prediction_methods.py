#!/usr/bin/env python3

"""

me when i try to code myself instead of clanker-maxxing like a chud??????

"""

import numpy as np
import time
import matplotlib.pyplot as plt


#############################################################
#################### Fake Dynamic Object ####################
#############################################################

"""
To simulate a fake person walking around and a fake bird flying aroudn, both within the camera's FOV.

Done in using just some numpy stuff

Only used for simple testing, will eventually be replaced by proper test data (either derived from rosbags, or the rosbags themselves)
"""

def fake_person():
    # walks 5 s, stops 2 s, turns 90 degrees left, repeat (ends up walking in a square)
    t = np.arange(0, 56, 0.1)
    speed = np.where(t % 7 < 4.999, 1.4, 0.0)
    heading = np.radians(90) * (t // 7)

    vel = np.column_stack([speed * np.cos(heading),
                           speed * np.sin(heading),
                           np.zeros_like(t)])

    # people take about 0.5 s to stop or set off, so smooth the velocity a little
    vel = np.column_stack([np.convolve(vel[:, k], np.ones(5) / 5, mode="same") for k in range(3)])

    true_pos = np.array([-3.5, 8.0, 0.9]) + np.cumsum(vel * 0.1, axis=0)
    turn_times = np.sort(np.concatenate([np.arange(5, 56, 7), np.arange(7, 56, 7)]))    # stops, then set-offs
    return t, true_pos, turn_times


def fake_bird():
    # every 8 s: straight, wide left curve, straight, sharp right swerve, straight
    t = np.arange(0, 56, 0.1)
    c = np.round(t % 8, 1)              # time within the current cycle

    turn = np.zeros_like(t)             # degrees per second
    turn[(c >= 2) & (c < 4)] = 60       # wide curve: 120 degrees over 2 s
    turn[(c >= 6) & (c < 6.5)] = -120   # swerve: 60 degrees in 0.5 s
    heading = np.radians(np.cumsum(turn * 0.1))

    speed = 6 + np.sin(2 * np.pi * t / 10)          # 5 to 7 m/s
    climb = 0.8 * np.sin(2 * np.pi * t / 5)         # gently up and down

    vel = np.column_stack([speed * np.cos(heading), speed * np.sin(heading), climb])
    true_pos = np.array([-6.0, 12.0, 6.0]) + np.cumsum(vel * 0.1, axis=0)
    turn_times = np.sort(np.concatenate([np.arange(s, 56, 8) for s in [2, 4, 6]]))
    return t, true_pos, turn_times


#################################################
#################### Methods ####################
#################################################

"""
From simplest to most complex, here lie the 7 methods we will be testing and comparing against each other, gladiator style >:)
    1. Two-point Velocity
    2. Dead Reckoning
    3. Constant Turn Rate & Velocity (CTRV)
    4. Kalman Filter, constant velocity
    5. Kalman Filter, constant acceleration
    6. Interacting Multiple Model (IMM)
    7. Gaussian Process Regression (GPR)

All methods share 3 core functions:
    1. reset(), which clears the method's memory for a new rosbag or a new object.
    2. update(), which updates the detected objects current positiwhich takes in one new detection and updates the method's estimate of the object's motion.
    3. predict(), which returns where the object could be dt seconds from the latest detection, without changing the stored estimate.
"""

class two_point:
    """
    This method derives velocity from only the last 2 detections (change in position & change in time).
    It then assumes the object carries on in a straight line at that velocity.

    There's no smoothing, so any camera noise goes straight into the velocity.
    """
    def __init__(obj):
        obj.reset()

    def reset(obj):
        obj.t = None
        obj.pos = None

        obj.vel = np.zeros(3)

    def update(obj, t, pos):
        pos = np.asarray(pos, float)

        if obj.t is not None and t > obj.t:
            obj.vel = (pos - obj.pos) / (t - obj.t)

        obj.t, obj.pos = t, pos

    def predict(obj, dt):
        return obj.pos + obj.vel * dt

class dead_reckoning:
    """
    Similarly to the 'two point' method above, Dead Reckoning also predicts a straight line at a steady velocity, but with a smoother velocity than two-point.

    It fits a straight line through the last 1s of detections (the slope = velocity), then averages that with its previous velocity.

    This makes it less jumpy, but a little slower to react when the object turns or stops.
    """
    def __init__(obj):
        obj.reset()

    def reset(obj):

        # reset time and position to be None
        obj.t = None
        obj.pos = None

        # initialise arrays
        obj.vel = np.zeros(3)
        obj.history = []
    
    def update(obj, t, pos):
        obj.t = t

        pos = np.asarray(pos, float)
        obj.pos = pos

        obj.history.append((t, pos))

        # discard times/positions older than 1s
        obj.history = [h for h in obj.history if t - h[0] <= 1.0]

        times = np.array([h[0] for h in obj.history])
        positions = np.array([h[1] for h in obj.history])

        if len(times) >= 3 and times[-1] - times[0] >= 0.4:
            new_vel = np.polyfit(times - times[0], positions, 1)[0]
            obj.vel = 0.5 * obj.vel + 0.5 * new_vel
    
    def predict(obj, dt):

        # null case
        if obj.pos is None:
            return None

        return obj.pos + obj.vel * dt

class CTRV:
    """
    For each prediction it makes, this method assumes that the object keeps its speed and keeps turning at the same rate.

    To find the turn rate, it splits the last 1s of detections into an older and a newer half, then checks how much the direction changed between them.

    Thus, its prediction is an arc that it thinks the object will take. If there are too few detections or the object is too slow, it just predicts a straight line instead.
    """
    def __init__(obj, window=1.0, min_speed=0.5, max_turn=2.0):
        obj.window = window
        obj.min_speed = min_speed
        obj.max_turn = max_turn
        obj.reset()

    def reset(obj):
        obj.pos = None
        obj.vel = np.zeros(3)
        obj.turn = 0
        obj.history = []

    def update(obj, t, pos):

        # store in position history
        pos = np.asarray(pos, float)
        obj.pos = pos
        obj.history.append((t, pos))

        # discard times/positions older than the window above
        obj.history = [h for h in obj.history if t - h[0] <= obj.window]

        times = np.array([h[0] for h in obj.history]) - t
        positions = np.array([h[1] for h in obj.history])

        if len(times) < 3:
            return

        elif len(times) >= 3 and len(times) < 6:
            obj.turn = 0.0
            obj.vel = np.polyfit(times - times[0], positions, 1)[0]
        
        else:
            half = len(times) // 2
            v1 = np.polyfit(times[:half], positions[:half], 1)[0]     # older velocity
            v2 = np.polyfit(times[half:], positions[half:], 1)[0]     # newer velocity
            gap = times[half:].mean() - times[:half].mean()

            obj.vel = v2
            obj.turn = 0.0

            # too slow = direction is mostly noise, so don't trust it
            if min(np.hypot(v1[0], v1[1]), np.hypot(v2[0], v2[1])) > obj.min_speed:
                change = np.arctan2(v2[1], v2[0]) - np.arctan2(v1[1], v1[0])
                change = (change + np.pi) % (2 * np.pi) - np.pi       # keep within ±180°
                obj.turn = np.clip(change / gap, -obj.max_turn, obj.max_turn)

    def predict(obj, dt):

        # null case
        if obj.pos is None:
            return None
                
        w = obj.turn
        vx, vy, vz = obj.vel

        # not turning: just go straight (also avoids dividing by zero)
        if abs(w) < 0.001:
            return obj.pos + obj.vel * dt

        s, c = np.sin(w * dt), np.cos(w * dt)
        
        return obj.pos + np.array([(vx * s - vy * (1 - c)) / w,
                                   (vx * (1 - c) + vy * s) / w,
                                    vz * dt])

class kalman_velo:
    """
    Assumes the object keeps a constant velocity, but also keeps track of how unsure it is about that.

    For each detection, it:
        --> Predicts where the object should be by now.
        --> Compares that with where the camera actually saw it.
        --> Corrects its position and velocity part of the way towards the detection.

    How far it corrects (Kalman gain) depends on which it trusts more: its own prediction or the camera.
    """
    def __init__(obj, process_noise_std=2.0, measurement_noise_std=0.1):
        obj.process_noise_std = process_noise_std
        obj.measurement_noise_std = measurement_noise_std
        obj.reset()

    def reset(obj):
        obj.t = None

        # 6D state vector: [x, y, z, vx, vy, vz]
        obj.x = None        # current best guess
        obj.P = None        # "unsure-ness" --> smaller value = higher confidence, vice versa

        # Measurement matrix (H): observes [x, y, z] directly
        obj.H = np.zeros((3, 6))
        obj.H[:3, :3] = np.eye(3) 

        # Measurement noise covariance (R)
        obj.R = np.eye(3) * (obj.measurement_noise_std**2)      # noisyness of depth camera

    ################################
    ######### Motion Rules #########
    ################################
    def _transition_matrices(obj, dt):

        # Constant velocity transition matrix F (6x6)
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt

        # White-noise acceleration process covariance Q (6x6)
        q = obj.process_noise_std**2
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt

        I3 = np.eye(3)

        Q = np.block([
            [0.25 * dt4 * I3, 0.5 * dt3 * I3],
            [0.5 * dt3 * I3, dt2 * I3],
        ]) * q

        return F, Q

    def update(obj, t, pos):

        z = np.asarray(pos, dtype=float).reshape(3, 1)

        # First measurement initializes position with zero velocity
        if obj.x is None:
            obj.x = np.zeros((6, 1))
            obj.x[:3] = z

            obj.P = np.diag([
                obj.measurement_noise_std**2, 
                obj.measurement_noise_std**2, 
                obj.measurement_noise_std**2, 
                500, 
                500, 
                500,
            ])

            obj.t = float(t)
            
            return

        dt = float(t) - obj.t
        if dt < 0.0:
            raise ValueError(f"Timestamps must be non-decreasing (got dt={dt})")

        # 1. Advance state to timestamp t
        if dt > 0.0:
            F, Q = obj._transition_matrices(dt)
            obj.x = F @ obj.x
            obj.P = F @ obj.P @ F.T + Q

            # 2. Correct with the new 3D position measurement
            y = z - (obj.H @ obj.x)
            S = obj.H @ obj.P @ obj.H.T + obj.R

            # for IMM (Method 4)
            obj.y, obj.S = y, S

            K = np.linalg.solve(S, obj.H @ obj.P).T

            obj.x = obj.x + (K @ y)
            I_KH = np.eye(6) - (K @ obj.H)

            # Joseph (Joestar) form keeps P symmetric and positive semi-definite
            obj.P = I_KH @ obj.P @ I_KH.T + K @ obj.R @ K.T

            obj.t = float(t)

    def predict(obj, dt):

        # null case
        if obj.x is None:
            return None

        # position + velocity * dt
        return (obj.x[:3] + obj.x[3:] * dt).ravel()

class kalman_accel:
    """
    same as above, but with 9D matrix instead of 6D, to account for acceleration across the 3 axes
    """
    def __init__(obj, process_noise_std=0.2, measurement_noise_std=0.1):
        obj.process_noise_std = process_noise_std
        obj.measurement_noise_std = measurement_noise_std
        obj.reset()
    
    def reset(obj):
        obj.t = None
    
        # 9D state vector: [x, y, z, vx, vy, vz, ax, ay, az]
        obj.x = None        # current best guess
        obj.P = None        # "unsure-ness" --> smaller value = higher confidence, vice versa
    
        # Measurement matrix (H): observes [x, y, z] directly
        obj.H = np.zeros((3, 9))
        obj.H[:3, :3] = np.eye(3) 
    
        # Measurement noise covariance (R)
        obj.R = np.eye(3) * (obj.measurement_noise_std**2)      # noisyness of depth camera

    #####################################
    ######### More Motion Rules #########
    #####################################
    def _transition_matrices(obj, dt):

        # Constant acceleration transition matrix F (9x9)
        F = np.eye(9)
        F[:3, 3:6] = np.eye(3) * dt              # velocity changes position
        F[:3, 6:]  = np.eye(3) * 0.5 * dt**2     # acceleration changes position
        F[3:6, 6:] = np.eye(3) * dt              # acceleration changes velocity

        # White-noise acceleration process covariance Q (9x9)
        q = obj.process_noise_std**2
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt

        I3 = np.eye(3)

        Q = np.block([
            [0.25 * dt4 * I3, 0.5 * dt3 * I3, 0.5 * dt2 * I3],
            [0.5 * dt3 * I3,  dt2 * I3,       dt * I3],
            [0.5 * dt2 * I3,  dt * I3,        I3],
        ]) * q

        return F, Q

    def update(obj, t, pos):

        z = np.asarray(pos, dtype=float).reshape(3, 1)

        # First measurement initializes position with zero velocity
        if obj.x is None:
            obj.x = np.zeros((9, 1))
            obj.x[:3] = z

            obj.P = np.diag([
                obj.measurement_noise_std**2, 
                obj.measurement_noise_std**2, 
                obj.measurement_noise_std**2, 
                500, 
                500, 
                500, 
                4, 
                4, 
                4,
            ])

            obj.t = float(t)
            
            return

        dt = float(t) - obj.t
        if dt < 0.0:
            raise ValueError(f"Timestamps must be non-decreasing (got dt={dt})")

        # 1. Advance state to timestamp t
        if dt > 0.0:
            F, Q = obj._transition_matrices(dt)
            obj.x = F @ obj.x
            obj.P = F @ obj.P @ F.T + Q

            # 2. Correct with the new 3D position measurement
            y = z - (obj.H @ obj.x)
            S = obj.H @ obj.P @ obj.H.T + obj.R

            # for IMM (Method 4)
            obj.y, obj.S = y, S

            K = np.linalg.solve(S, obj.H @ obj.P).T

            obj.x = obj.x + (K @ y)
            I_KH = np.eye(9) - (K @ obj.H)

            # Joseph (Joestar) form keeps P symmetric and positive semi-definite
            obj.P = I_KH @ obj.P @ I_KH.T + K @ obj.R @ K.T

            obj.t = float(t)

    def predict(obj, dt):

        # null case
        if obj.x is None:
            return None

        # include acceleration this time
        return (obj.x[:3] + obj.x[3:6] * dt + 0.5 * obj.x[6:] * dt**2).ravel()

class IMM:
    """
    A combination of the 2 previous methods; essentially for each time step it compares
    kalman_velo and kalman_accel and checks which filter fits better, and trusts that one more.
    
    For each detection, it:
        --> Mixes the 2 filters' output.
        --> Update both filters with the detection.
        --> Judges and scores each filter based on which 'did better'.
        --> Turns said score into 'weights' that total to 1 (basically each filter contributes a percentage to the total output based off its weight).
        --> Do a final prediction based off the weighted average of both filters' predictions.
    """
    def __init__(obj, stay=0.95):
        obj.velo = kalman_velo()
        obj.accel = kalman_accel()
        obj.switch = np.array([[stay, 1 - stay], [1 - stay, stay]])
        obj.reset()

    #######################################
    ######### For Mixing Purposes #########
    #######################################
    def _mix(obj):

        # chance of each model being right, before seeing the new detection
        expected = obj.switch.T @ obj.weights
        mix = obj.switch * obj.weights[:, None] / expected

        # pad the constant velocity one from 6 to 9 numbers
        xs = [np.vstack([obj.velo.x, np.zeros((3, 1))]), obj.accel.x]
        Ps = [np.zeros((9, 9)), obj.accel.P]
        Ps[0][:6, :6] = obj.velo.P

        mixed = []
        for j in range(2):
            x = mix[0, j] * xs[0] + mix[1, j] * xs[1]
            P = np.zeros((9, 9))
            for i in range(2):
                d = xs[i] - x
                P += mix[i, j] * (Ps[i] + d @ d.T)
            mixed.append((x, P))

        obj.velo.x, obj.velo.P = mixed[0][0][:6], mixed[0][1][:6, :6]
        obj.accel.x, obj.accel.P = mixed[1]
        return expected

    def reset(obj):
        obj.velo.reset()
        obj.accel.reset()
        obj.weights = np.array([0.5, 0.5])
    
    def update(obj, t, pos):

        # upon first detection
        if obj.velo.x is None:
            obj.velo.update(t, pos)
            obj.accel.update(t, pos)
            return

        # 1. mix
        expected = obj._mix()

        # 2. update both filters
        obj.velo.update(t, pos)
        obj.accel.update(t, pos)

        # 3. judge; a smaller miss gives a higher score
        fits = []
        for f in [obj.velo, obj.accel]:
            distance = (f.y.T @ np.linalg.solve(f.S, f.y)).item()
            fits.append(np.exp(-0.5 * distance) / np.sqrt(np.linalg.det(f.S)))

        # 4. turn the scores into weights that add up to 1
        obj.weights = expected * np.array(fits) + 1e-12
        obj.weights = obj.weights / obj.weights.sum()
    
    def predict(obj, dt):

        # null case
        if obj.velo.x is None:
            return None

        return obj.weights[0] * obj.velo.predict(dt) + obj.weights[1] * obj.accel.predict(dt)

class GPR:
    """
    Instead of assuming a "type" of trajectory (straight line, smooth curve, rapid 180, etc.),
    Gaussian Process Regression (GPR) operates under the assumption that [positions close together in time should be similar (as in physically close together in 3D space)]

    Hence, this method looks at the last 2s of detections, finds a smooth curve that fits, and extends it.

    To make a prediction, it checks to see how 'related' the next moment in the future is to each past position of the object.
    Each of those comparisons are then given a 'weight' and are added up, with more recent detections having slightly higher weights (and hence, mattering more)
    """
    def __init__(obj, length=3.0, size=5.0, measurement_noise_std=0.05, window=2.0):
        obj.length = length
        obj.size = size
        obj.measurement_noise_std = measurement_noise_std
        obj.window = window
        obj.reset()

    ###############################################################################
    ######### To Do The Checking For Previous Positions Like I Said Above #########
    ###############################################################################
    def _similarity(obj, a, b):

        # how related each time in a is to each time in b
        gap = a[:, None] - b[None, :]

        return obj.size**2 * np.exp(-0.5 * (gap / obj.length)**2)

    def reset(obj):
        obj.pos = None

        # list of previous positions
        obj.history = []
    
    def update(obj, t, pos):
        pos = np.asarray(pos, float)
        obj.pos = pos

        obj.history.append((t, pos))

        # discard times/positions older than the window declared above (currently at 2s)
        obj.history = [h for h in obj.history if t - h[0] <= obj.window]

        # at the end of update(), once the history is trimmed
        obj.times = np.array([h[0] for h in obj.history]) - t                 # latest = 0
        moves = np.array([h[1] for h in obj.history]) - obj.pos               # relative to latest position

        K = obj._similarity(obj.times, obj.times)
        K += np.eye(len(obj.times)) * obj.measurement_noise_std**2
        obj.weights = np.linalg.solve(K, moves)
    
    def predict(obj, dt):

        # null case
        if obj.pos is None:
            return None

        ahead = obj._similarity(np.array([dt]), obj.times)
        return obj.pos + (ahead @ obj.weights).ravel()


########################################################
#################### SCORING SYSTEM ####################
########################################################

"""
The following scoring system's purpose is to determine which of the 5 methods is the most accurate and reliable.
This will allow us to find the best and most suitable method for our applications, instead of blindly choosing the first method we came across last time.


The scoring criteria/categories (in order of importance) are as follows:

    --> Outside Safety Margin:
        --> How often does the obstacle end up further from the prediction than a fixed margin allows.
        --> This shows how often the drone could potentially be at risk.
    
    --> 95th Percentile Error:
        --> Near-worst-case accuracy, without letting random weird frames skew results.
        --> This shows the "worst" that the prediction can perform at, so if its still good then that would be nice.

    --> Errors with few detections
        --> Measured error after only 3, 5, and 8 detections total.
        --> This shows how well a method can perform with little information (e.g. a bird lowkey flys rapidly towards ur drone to try and rip yo shit smoove off)
    
    --> Average compute time.
        --> This criteria is the only PASS/FAIL, as the method just needs to be able to keep up with the cameras (currently at 30Hz)    
    
    --> Error after making turns.
        --> Measured error in the second after the obstacle changes motion.
        --> This shows how well a method can adapt to erratic motion.

    --> Average Error:
        --> Average distance between predicted positions and measured positions.
        --> This shows overall accuracy of the method.
"""

turn_times = np.arange(2, 60, 4)     # this path turns around at 2 s, 6 s, 10 s...

def score(method, dt):
    # true position dt seconds after each detection, looked up by time
    last = np.sum(t + dt <= t[-1] + 1e-6)
    truth = np.column_stack([np.interp(t[:last] + dt, t, true_pos[:, k]) for k in range(3)])

    # main run: feed in the whole path, predicting after every detection
    method.reset()
    errors = []
    start = time.perf_counter()
    for i in range(last):
        method.update(t[i], seen_pos[i])
        guess = method.predict(dt)
        errors.append(np.linalg.norm(guess - truth[i]))
    ms = 1000 * (time.perf_counter() - start) / last
    errors = np.array(errors)

    # few detections: start fresh at lots of points, and feed in only n detections
    few = {}
    for n in [3, 5, 8]:
        few_errors = []
        for first in range(0, last - n, 5):
            method.reset()
            for i in range(first, first + n):
                method.update(t[i], seen_pos[i])
            guess = method.predict(dt)
            few_errors.append(np.linalg.norm(guess - truth[i]))
        few[n] = np.mean(few_errors)

    # after turns: only the predictions made within 1s after a turn
    after_turn = np.zeros(last, dtype=bool)
    for turn in turn_times:
        after_turn |= (t[:last] >= turn) & (t[:last] <= turn + 1)

    margin = 0.6 + 0.7 * dt
    return {
        "outside margin (%)": 100 * np.mean(errors > margin),
        "95th percentile (m)": np.percentile(errors, 95),
        "after 3 detections (m)": few[3],
        "after 5 detections (m)": few[5],
        "after 8 detections (m)": few[8],
        "compute time (ms)": ms,
        "after turns (m)": np.mean(errors[after_turn]),
        "average (m)": np.mean(errors),
    }

################################################################################
#################### RUN THE CHECK LETS GO RAHHHHHHHHHHHHHH ####################
################################################################################

methods = [two_point(), dead_reckoning(), CTRV(), kalman_velo(), kalman_accel(), IMM(), GPR()]
time_steps = [0.2, 0.5, 1, 2, 3]
objects = {"person": fake_person, "bird": fake_bird}

for object_name, make_path in objects.items():

    # score() reads these, so they get swapped for each object
    t, true_pos, turn_times = make_path()
    rng = np.random.default_rng(0)
    seen_pos = true_pos + rng.normal(0, 0.05, true_pos.shape)  # camera noise

    print(f"\n=============== {object_name} ===============")
    results = {}
    for dt in time_steps:
        print(f"\n{dt}s ahead     margin%   95th  3 det  5 det  8 det     ms  turns    avg")
        for method in methods:
            name = type(method).__name__
            results[name, dt] = score(method, dt)
            print(f"{name:<15}" + "".join(f"{value:7.2f}" for value in results[name, dt].values()))

    # graph 1: error against how far ahead we predict
    plt.figure()
    for method in methods:
        name = type(method).__name__
        plt.plot(time_steps, [results[name, dt]["95th percentile (m)"] for dt in time_steps], marker="o", label=name)
    plt.plot(time_steps, [0.6 + 0.7 * dt for dt in time_steps], "k--", label="safety margin")
    plt.title(object_name)
    plt.xlabel("Seconds ahead")
    plt.ylabel("95th percentile error (m)")
    plt.legend()
    plt.savefig(f"error_vs_time_{object_name}.png", dpi=200)

    # graph 2: path from above, against what was predicted 1 s earlier
    dt = 1
    plt.figure()
    plt.plot(true_pos[:160, 0], true_pos[:160, 1], "k", linewidth=3, label="true path")
    for method in [dead_reckoning(), CTRV(), IMM(), GPR()]:
        guesses = []
        for i in range(150):
            method.update(t[i], seen_pos[i])
            guesses.append(method.predict(dt))
        guesses = np.array(guesses)
        plt.plot(guesses[10:, 0], guesses[10:, 1], label=type(method).__name__)
    plt.title(f"{object_name}, predicted {dt}s earlier")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.axis("equal")
    plt.legend()
    plt.savefig(f"path_{object_name}.png", dpi=200)

plt.show()