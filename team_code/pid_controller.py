from collections import deque
import numpy as np

class PID(object):
	def __init__(self, K_P=1.0, K_I=0.0, K_D=0.0, n=20):
		self._K_P = K_P
		self._K_I = K_I
		self._K_D = K_D

		self._window = deque([0 for _ in range(n)], maxlen=n)
		self._max = 0.0
		self._min = 0.0

	def step(self, error):
		self._window.append(error)
		self._max = max(self._max, abs(error))
		self._min = -abs(self._max)

		if len(self._window) >= 2:
			integral = np.mean(self._window)
			derivative = (self._window[-1] - self._window[-2])
		else:
			integral = 0.0
			derivative = 0.0

		return self._K_P * error + self._K_I * integral + self._K_D * derivative


class PIDController(object):

    def __init__(self, turn_KP=0.75, turn_KI=0.35, turn_KD=0.3, turn_n=40, speed_KP=5.0, speed_KI=0.5,speed_KD=1.0, speed_n = 40,max_throttle=0.75, brake_speed=0.4,brake_ratio=1.1, clip_delta=0.25, aim_dist=4.0, angle_thresh=0.3, dist_thresh=10,
                 k_lookahead=2.0, min_lookahead=4.0, max_lookahead=12.0):

        self.turn_controller = PID(K_P=turn_KP, K_I=turn_KI, K_D=turn_KD, n=turn_n)
        self.speed_controller = PID(K_P=speed_KP, K_I=speed_KI, K_D=speed_KD, n=speed_n)
        self.max_throttle = max_throttle
        self.brake_speed = brake_speed
        self.brake_ratio = brake_ratio
        self.clip_delta = clip_delta
        self.aim_dist = aim_dist
        self.angle_thresh = angle_thresh
        self.dist_thresh = dist_thresh


        self.k_lookahead = k_lookahead
        self.min_lookahead = min_lookahead
        self.max_lookahead = max_lookahead

    def control_pid(self, waypoints, speed, target, dt=0.5):
        ''' Predicts vehicle control with a PID controller.
        Args:
            waypoints (tensor): output of self.plan()
            speed (tensor): speedometer input
            target: navigation point [lateral, forward] in ego frame
            dt: waypoint time interval in seconds. Aurora/UniMM use 0.5;
                CoDriving MotionNet uses ~0.1. desired_speed = mean(step)/dt.
        '''

        # iterate over vectors between predicted waypoints (speed)
        num_pairs = len(waypoints) - 1
        inv_dt = 1.0 / float(dt)
        desired_speed = 0
        for i in range(num_pairs):
            desired_speed += np.linalg.norm(
                    waypoints[i+1] - waypoints[i]) * inv_dt / num_pairs


        def _yaw_angle(x_fwd, y_lat):
            return -np.degrees(np.arctan2(y_lat, x_fwd)) / 90.0

        pts = np.vstack([np.array([0.0, 0.0]), np.asarray(waypoints, dtype=np.float64)])
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])

        def _point_at(L):
            L = float(np.clip(L, 0.0, arc[-1] if arc[-1] > 0 else 0.0))
            i = int(np.searchsorted(arc, L))
            i = min(max(i, 1), len(pts) - 1)
            denom = max(arc[i] - arc[i - 1], 1e-6)
            r = (L - arc[i - 1]) / denom
            return pts[i - 1] + r * (pts[i] - pts[i - 1])

        speed_val = float(np.asarray(speed).astype(np.float64))
        lookahead = float(np.clip(
            self.k_lookahead * speed_val, self.min_lookahead, self.max_lookahead))
        aim = _point_at(lookahead)
        aim_far = _point_at(self.max_lookahead)
        aim_last = waypoints[-1] - waypoints[-2]

        angle = _yaw_angle(aim[0], aim[1])
        angle_far = _yaw_angle(aim_far[0], aim_far[1])
        angle_last = _yaw_angle(aim_last[0], aim_last[1])
        angle_target = _yaw_angle(target[1], target[0])


        use_target_to_aim = np.abs(angle_target) < np.abs(angle)
        use_target_to_aim = use_target_to_aim or (
            np.abs(angle_target - angle_last) > self.angle_thresh
            and target[1] < self.dist_thresh)
        angle_final = angle_target if use_target_to_aim else angle

        steer = self.turn_controller.step(angle_final)
        steer = np.clip(steer, -1.0, 1.0)

        brake = desired_speed < self.brake_speed or (speed_val / max(desired_speed, 1e-6)) > self.brake_ratio

        delta = np.clip(desired_speed - speed_val, 0.0, self.clip_delta)
        throttle = self.speed_controller.step(delta)
        throttle = np.clip(throttle, 0.0, self.max_throttle)
        throttle = throttle if not brake else 0.0

        wps = np.asarray(waypoints, dtype=np.float64)
        tgt = np.asarray(target, dtype=np.float64)
        metadata = {
            'speed': speed_val,
            'steer': float(steer),
            'throttle': float(throttle),
            'brake': float(brake),
            'wp_4': tuple(wps[3]),
            'wp_3': tuple(wps[2]),
            'wp_2': tuple(wps[1]),
            'wp_1': tuple(wps[0]),
            'aim': tuple(np.asarray(aim, dtype=np.float64)),
            'target': tuple(tgt),
            'desired_speed': float(desired_speed),
            'angle': float(angle),
            'angle_last': float(angle_last),
            'angle_target': float(angle_target),
            'angle_far': float(angle_far),
            'angle_final': float(angle_final),
            'lookahead': float(lookahead),
            'use_target_to_aim': bool(use_target_to_aim),
            'delta': float(delta),
        }

        return steer, throttle, brake, metadata
