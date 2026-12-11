import os
import numpy as np


from pid_controller import PID


POINTS_PER_METER = 10


LATERAL_PID_KP = 3.118357247806046
LATERAL_PID_KD = 1.3782508892109167
LATERAL_PID_KI = 0.6406067986034124
LATERAL_PID_SPEED_SCALE = 0.9755321901954155
LATERAL_PID_SPEED_OFFSET = 1.9152884533402488
LATERAL_PID_WINDOW_SIZE = 6
LATERAL_PID_MIN_LOOKAHEAD = 2.4 * POINTS_PER_METER
LATERAL_PID_MAX_LOOKAHEAD = 10.5 * POINTS_PER_METER


LONG_LR_MIN_TARGET_SPEED = 0.278   # m/s
LONG_LR_PARAMS = np.array([
    1.1990342347353184, -0.8057602384167799, 1.710818710950062,
    0.921890257450335, 1.556497522998393, -0.7013479734904027,
    1.031266635497984,
])
LONG_LR_MAX_ACC = 1.89
LONG_LR_MAX_DEC = -4.82


EGO_FUT_DT = 0.5


TARGET_SPEED_NEAR_K = int(os.environ.get('TARGET_SPEED_NEAR_K', 2))


CREEP_THROTTLE = float(os.environ.get('CREEP_THROTTLE', 0.0))
CREEP_SPEED_THRESH = float(os.environ.get('CREEP_SPEED_THRESH', 0.5))
CREEP_DESIRED_MIN = float(os.environ.get('CREEP_DESIRED_MIN', 0.3))


class LateralPIDController:


    def __init__(self):
        self.kp = LATERAL_PID_KP
        self.kd = LATERAL_PID_KD
        self.ki = LATERAL_PID_KI
        self.speed_scale = LATERAL_PID_SPEED_SCALE
        self.speed_offset = LATERAL_PID_SPEED_OFFSET
        self.min_lookahead = LATERAL_PID_MIN_LOOKAHEAD
        self.max_lookahead = LATERAL_PID_MAX_LOOKAHEAD
        self.window_size = LATERAL_PID_WINDOW_SIZE
        self.error_history = []

    def step(self, route_points, current_speed, vehicle_position, vehicle_heading):


        current_speed_kph = current_speed * 3.6

        lookahead_distance = self.speed_scale * current_speed_kph + self.speed_offset
        lookahead_distance = np.clip(lookahead_distance, self.min_lookahead, self.max_lookahead)
        lookahead_distance = int(min(lookahead_distance, route_points.shape[0] - 1))

        desired_heading_vec = route_points[lookahead_distance] - vehicle_position
        desired_heading_angle = np.arctan2(desired_heading_vec[1], desired_heading_vec[0])

        heading_error = (desired_heading_angle - vehicle_heading) % (2 * np.pi)
        heading_error = heading_error if heading_error < np.pi else heading_error - 2 * np.pi
        heading_error = heading_error * 180. / np.pi / 90.

        self.error_history.append(heading_error)
        self.error_history = self.error_history[-self.window_size:]

        derivative = 0.0 if len(self.error_history) == 1 else self.error_history[-1] - self.error_history[-2]
        integral = np.mean(self.error_history)

        steering = np.clip(self.kp * heading_error + self.kd * derivative + self.ki * integral, -1., 1.)
        return float(steering)


class LongitudinalLinearRegressionController:


    def __init__(self):
        self.min_target_speed = LONG_LR_MIN_TARGET_SPEED
        self.params = LONG_LR_PARAMS
        self.max_acc = LONG_LR_MAX_ACC

    def get_throttle_and_brake(self, hazard_brake, target_speed, current_speed):

        if target_speed < 1e-5 or hazard_brake:
            return 0., True
        elif target_speed < self.min_target_speed:
            target_speed = self.min_target_speed

        current_speed = current_speed * 3.6
        target_speed = target_speed * 3.6
        params = self.params
        speed_error = target_speed - current_speed

        if speed_error > self.max_acc:
            return 1., False

        if current_speed / target_speed > params[-1]:
            return 0., True

        speed_error_cl = np.clip(speed_error, 0., np.inf) / 100.0
        current_speed /= 100.
        features = np.array([
            current_speed,
            current_speed ** 2,
            100 * speed_error_cl,
            speed_error_cl ** 2,
            current_speed * speed_error_cl,
            current_speed ** 2 * speed_error_cl,
        ])
        throttle = float(np.clip(features @ params[:-1], 0., 1.))
        return throttle, False


def densify_trajectory(waypoints, points_per_meter=POINTS_PER_METER):


    wps = np.asarray(waypoints, dtype=np.float64).reshape(-1, 2)

    pts = np.concatenate([np.zeros((1, 2)), wps], axis=0)


    seg = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    keep = np.concatenate([[True], seg_len > 1e-3])
    pts = pts[keep]
    if pts.shape[0] < 2:

        return np.array([[0., 0.], [0.1, 0.]])

    seg = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.], np.cumsum(seg_len)])
    total = cum[-1]

    step = 1.0 / points_per_meter
    n = max(int(np.floor(total / step)) + 1, 2)
    sample_s = np.linspace(0., total, n)
    route_x = np.interp(sample_s, cum, pts[:, 0])
    route_y = np.interp(sample_s, cum, pts[:, 1])
    return np.stack([route_x, route_y], axis=1)


def target_speed_from_trajectory(waypoints, dt=EGO_FUT_DT, near_k=None):


    if near_k is None:
        near_k = TARGET_SPEED_NEAR_K
    wps = np.asarray(waypoints, dtype=np.float64).reshape(-1, 2)
    pts = np.concatenate([np.zeros((1, 2)), wps], axis=0)
    seg_len = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    if seg_len.size == 0:
        return 0.0
    k = min(max(near_k, 1), seg_len.size)
    return float(np.mean(seg_len[:k]) / dt)


class PDMLiteController:


    def __init__(self, max_throttle=0.75):

        self.turn_controller = PID(K_P=0.75, K_I=0.75, K_D=0.3, n=40)
        self.aim_dist = 4.0
        self.angle_thresh = 0.3
        self.dist_thresh = 10

        self.longitudinal = LongitudinalLinearRegressionController()
        self.max_throttle = max_throttle

    def control_pid(self, waypoints, speed, target):


        speed = float(np.asarray(speed).reshape(-1)[0])
        waypoints = np.asarray(waypoints, dtype=np.float64).reshape(-1, 2)
        target = np.asarray(target, dtype=np.float64).reshape(-1)


        num_pairs = len(waypoints) - 1
        best_norm = 1e5
        aim = waypoints[0]
        for i in range(num_pairs):
            norm = np.linalg.norm((waypoints[i + 1] + waypoints[i]) / 2.0)
            if abs(self.aim_dist - best_norm) > abs(self.aim_dist - norm):
                aim = waypoints[i]
                best_norm = norm
        aim_last = waypoints[-1] - waypoints[-2]
        angle = np.degrees(np.pi / 2 - np.arctan2(aim[1], aim[0])) / 90
        angle_last = np.degrees(np.pi / 2 - np.arctan2(aim_last[1], aim_last[0])) / 90
        angle_target = np.degrees(np.pi / 2 - np.arctan2(target[1], target[0])) / 90
        use_target_to_aim = np.abs(angle_target) < np.abs(angle)
        use_target_to_aim = use_target_to_aim or (
            np.abs(angle_target - angle_last) > self.angle_thresh and target[1] < self.dist_thresh)
        angle_final = angle_target if use_target_to_aim else angle
        steer = float(np.clip(self.turn_controller.step(angle_final), -1.0, 1.0))


        target_speed = target_speed_from_trajectory(waypoints)
        throttle, brake = self.longitudinal.get_throttle_and_brake(
            hazard_brake=False, target_speed=target_speed, current_speed=speed,
        )
        throttle = float(np.clip(throttle, 0.0, self.max_throttle))
        brake = 1.0 if brake else 0.0


        creep_applied = 0
        if (CREEP_THROTTLE > 0.0 and brake < 0.5
                and abs(speed) < CREEP_SPEED_THRESH
                and target_speed > CREEP_DESIRED_MIN
                and throttle < CREEP_THROTTLE):
            throttle = min(CREEP_THROTTLE, self.max_throttle)
            creep_applied = 1

        metadata = {
            'creep_applied': creep_applied,
            'speed': speed,
            'steer': float(steer),
            'throttle': float(throttle),
            'brake': float(brake),
            'desired_speed': float(target_speed),
            'wp_1': tuple(waypoints[0]),
            'aim': tuple(aim),
            'target': tuple(target),
            'angle': float(angle),
            'angle_final': float(angle_final),
        }
        return steer, throttle, brake, metadata
