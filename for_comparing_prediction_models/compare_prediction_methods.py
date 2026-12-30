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
To simulate a fake path taken by an object in view at 8s per cycle, 10Hz

Done in using just some numpy stuff

Only used for simple testing, will eventually be replaced by proper test data (either derived from rosbags, or the rosbags themselves)
"""

t = np.arange(0, 60, 0.1)
true_pos = np.column_stack([3 * np.sin(2 * np.pi * t / 8),
                            np.full_like(t, 10.0),
                            np.full_like(t, 5.0)])
rng = np.random.default_rng(0)
seen_pos = true_pos + rng.normal(0, 0.05, true_pos.shape)  # camera noise


#################################################
#################### Methods ####################
#################################################

"""
Here lie the 5 methods we will be testing and comparing against each other, gladiator style >:)
    1. Dead Reckoning (current)
    2. Kalman Filter, constant velocity
    3. Kalman Filter, constant acceleration
    4. Interacting Multiple Model (IMM)
    5. Gaussian Process Regression (GPR)

All 5 methods share 3 core functions:
    1. reset(), which clears the method's memory for a new rosbag or a new object.
    2. update(), which updates the detected objects current positiwhich takes in one new detection and updates the method's estimate of the object's motion.
    3. predict(), which returns where the object could be dt seconds from the latest detection, without changing the stored estimate.
"""

class dead_reckoning:
    """
    [insert explanation here]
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

class kalman_velo:
    """
    [insert explanation here]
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
    A combination of the 2 previous methods; essentially for each time step it compares kalman_velo and kalman_accel and just picks the most accurate one.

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

# for method in [dead_reckoning(), kalman_velo(), kalman_accel(), IMM(), GPR()]:
#     print("\n=============== " + type(method).__name__ + " ===============")
#     for dt in [0.2, 0.5, 1, 2, 3]:
#         print(f"\n{type(method).__name__}, {dt} s ahead")
#         for name, value in score(method, dt).items():
#             print(f"  {name}: {value:.2f}")
# print("\n===========================================")

methods = [dead_reckoning(), kalman_velo(), kalman_accel(), IMM(), GPR()]
times_ahead = [0.2, 0.5, 1, 2, 3]

# graph 1: error against how far ahead we predict
plt.figure()
for method in methods:
    worst = [score(method, dt)["95th percentile (m)"] for dt in times_ahead]
    plt.plot(times_ahead, worst, marker="o", label=type(method).__name__)
plt.plot(times_ahead, [0.6 + 0.7 * dt for dt in times_ahead], "k--", label="safety margin")
plt.xlabel("Seconds ahead")
plt.ylabel("95th percentile error (m)")
plt.legend()
plt.savefig("error_vs_time.png", dpi=200)

# graph 2: true path against what was predicted 1 s earlier
dt = 1
plt.figure()
plt.plot(t, true_pos[:, 0], "k", label="true position")
for method in methods:
    method.reset()
    guesses = []
    for i in range(len(t)):
        method.update(t[i], seen_pos[i])
        guesses.append(method.predict(dt))
    plt.plot(t + dt, np.array(guesses)[:, 0], label=type(method).__name__)
plt.xlim(10, 26)
plt.xlabel("Time (s)")
plt.ylabel("x position (m)")
plt.legend()
plt.savefig("predicted_vs_true.png", dpi=200)
plt.show()