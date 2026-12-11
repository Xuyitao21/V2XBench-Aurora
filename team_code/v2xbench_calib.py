import numpy as np

# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #

LEFT2RIGHT = np.eye(4)
LEFT2RIGHT[1, 1] = -1.0


STAND_TO_UE4_ROTATE = np.array([[0, 0, 1, 0],
                                [1, 0, 0, 0],
                                [0, -1, 0, 0],
                                [0, 0, 0, 1]], dtype=np.float64)


RS_LIDAR2CAM = np.array([[0.0, -1.0, 0.0, 0.0],
                         [0.0, 0.0, -1.0, 0.0],
                         [1.0, 0.0, 0.0, 0.0],
                         [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)

# --------------------------------------------------------------------------- #


#   front, leftfront, rightfront, rear, leftrear, rightrear


# --------------------------------------------------------------------------- #
EGO_CAMERA_WIDTH = 1024
EGO_CAMERA_HEIGHT = 512
EGO_CAMERA_FOV = 110.0


V2XBENCH_EGO_CAMERAS = [
    ("rgb_front",      [0.0, 0.0, 1.8],   [0.0, 0.0, 0.0]),
    ("rgb_leftfront",  [-0.3, -0.5, 1.8], [0.0, 0.0, -60.0]),
    ("rgb_rightfront", [-0.3, 0.5, 1.8],  [0.0, 0.0, 60.0]),
    ("rgb_rear",       [-1.5, 0.0, 1.8],  [0.0, 0.0, 180.0]),
    ("rgb_leftrear",   [-1.2, -0.5, 1.8], [0.0, 0.0, -120.0]),
    ("rgb_rightrear",  [-1.2, 0.5, 1.8],  [0.0, 0.0, 120.0]),
]


RS_CAMERA_WIDTH = 1024
RS_CAMERA_HEIGHT = 512
RS_CAMERA_FOV = 90.0


def compute_camera2vehicle_matrix(pos, rot):


    tx, ty, tz = pos
    roll, pitch, yaw = rot
    roll_rad = np.deg2rad(roll)
    pitch_rad = np.deg2rad(pitch)
    yaw_rad = np.deg2rad(yaw)

    cos_y, sin_y = np.cos(yaw_rad), np.sin(yaw_rad)
    Rz = np.array([[cos_y, -sin_y, 0],
                   [sin_y, cos_y, 0],
                   [0, 0, 1]])
    cos_p, sin_p = np.cos(pitch_rad), np.sin(pitch_rad)
    Ry = np.array([[cos_p, 0, sin_p],
                   [0, 1, 0],
                   [-sin_p, 0, cos_p]])
    cos_r, sin_r = np.cos(roll_rad), np.sin(roll_rad)
    Rx = np.array([[1, 0, 0],
                   [0, cos_r, -sin_r],
                   [0, sin_r, cos_r]])
    R = Rx @ Ry @ Rz

    camera2vehicle = np.eye(4)
    camera2vehicle[:3, :3] = R
    camera2vehicle[:3, 3] = [tx, ty, tz]
    return camera2vehicle


def compute_intrinsic(width, height, fov):

    f = width / (2.0 * np.tan(np.deg2rad(fov) / 2.0))
    return np.array([[f, 0, width / 2.0],
                     [0, f, height / 2.0],
                     [0, 0, 1.0]], dtype=np.float64)


def _pad_intrinsic(K):
    K4 = np.eye(4, dtype=np.float64)
    K4[:3, :3] = K
    return K4


def build_ego_projection():


    out = {}
    K = compute_intrinsic(EGO_CAMERA_WIDTH, EGO_CAMERA_HEIGHT, EGO_CAMERA_FOV)
    K_pad = _pad_intrinsic(K)
    lidar2ego = np.eye(4, dtype=np.float64)
    for cam_id, pos, rot in V2XBENCH_EGO_CAMERAS:
        camera2vehicle = compute_camera2vehicle_matrix(pos, rot)
        cam2ego = LEFT2RIGHT @ camera2vehicle @ STAND_TO_UE4_ROTATE
        lidar2cam = np.linalg.inv(cam2ego) @ lidar2ego
        lidar2img = K_pad @ lidar2cam
        out[cam_id] = dict(
            lidar2img=lidar2img,
            lidar2cam=lidar2cam,
            cam_intrinsic=K_pad.copy(),
        )
    return out


def ego_camera_order():

    return [cam_id for cam_id, _, _ in V2XBENCH_EGO_CAMERAS]


def build_roadside_matrices(cam2world_ue4, ego2world_ue4,
                            width=RS_CAMERA_WIDTH,
                            height=RS_CAMERA_HEIGHT,
                            fov=RS_CAMERA_FOV):


    cam2world_ue4 = np.asarray(cam2world_ue4, dtype=np.float64)
    ego2world_ue4 = np.asarray(ego2world_ue4, dtype=np.float64)

    cam2ego_ue4 = np.linalg.inv(ego2world_ue4) @ cam2world_ue4

    rs_cam2ego = LEFT2RIGHT @ cam2ego_ue4 @ STAND_TO_UE4_ROTATE
    rs_world2cam = np.linalg.inv(STAND_TO_UE4_ROTATE) @ cam2world_ue4 @ LEFT2RIGHT

    K = compute_intrinsic(width, height, fov)
    K_pad = _pad_intrinsic(K)
    rs_lidar2img = K_pad @ RS_LIDAR2CAM

    return dict(
        roadside_cam_intrinsic=K_pad,
        roadside_lidar2img=rs_lidar2img,
        roadside2ego=rs_cam2ego,
        rs_world2cam=rs_world2cam,
    )
