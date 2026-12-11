# Modified from Bench2Drive(https://github.com/Thinklab-SJTU/Bench2Drive)
# Copyright (c) Xiaomi, Inc. All rights reserved.


import os
import json
import pathlib
import time
import cv2
from collections import deque
import math
from collections import OrderedDict
import torch
import carla
import numpy as np
from PIL import Image
from torchvision import transforms as T
from pid_controller import PIDController
from pdm_lite_controller import PDMLiteController
from planner import RoutePlanner
import v2xbench_calib
from roadside_manager import RoadsideManager
from leaderboard.autoagents import autonomous_agent
from mmcv import Config
from mmcv.models import build_model
from mmcv.utils import (get_dist_info, init_dist, load_checkpoint,wrap_fp16_model)
from mmcv.datasets.pipelines import Compose
from mmcv.parallel.collate import collate as  mm_collate_to_batch_form
from mmcv.core.bbox import get_box_type
from pyquaternion import Quaternion
from scipy.optimize import fsolve
SAVE_PATH = os.environ.get('SAVE_PATH', None)
IS_BENCH2DRIVE = os.environ.get('IS_BENCH2DRIVE', None)

USE_ROADSIDE = os.environ.get('USE_ROADSIDE', '1').lower() not in ('0', 'false', 'no')


AGENT_FPS = float(os.environ.get('AGENT_FPS', 10.0))


USE_PDM_LITE_CONTROLLER = os.environ.get('USE_PDM_LITE_CONTROLLER', '0').lower() not in ('0', 'false', 'no')

DET_SCORE_THRESH = float(os.environ.get('DET_SCORE_THRESH', '0.25'))


JPEG_QUALITY = int(os.environ.get('JPEG_QUALITY', '95'))
DET_CLASS_NAMES = [
    'car', 'van', 'truck', 'bicycle', 'traffic_sign',
    'traffic_cone', 'traffic_light', 'pedestrian', 'others',
]


def serialize_det_boxes(bbox_result, score_thresh=DET_SCORE_THRESH, class_names=DET_CLASS_NAMES):

    if not bbox_result or 'boxes_3d' not in bbox_result:
        return []
    boxes = bbox_result['boxes_3d']
    scores = bbox_result['scores_3d']
    labels = bbox_result['labels_3d']
    if boxes.tensor.numel() == 0:
        return []
    mask = scores > score_thresh
    if not mask.any():
        return []
    boxes = boxes[mask]
    scores = scores[mask]
    labels = labels[mask]
    corners_all = boxes.corners.numpy()
    tensor = boxes.tensor.numpy()
    out = []
    for i in range(len(tensor)):
        row = tensor[i]
        cs = corners_all[i]
        zmin = cs[:, 2].min()
        bot = cs[cs[:, 2] <= zmin + 1e-4]
        label_idx = int(labels[i])
        out.append({
            'center': row[:3].tolist(),
            'size': row[3:6].tolist(),
            'yaw': float(row[6]),
            'score': float(scores[i]),
            'label': label_idx,
            'label_name': class_names[label_idx] if label_idx < len(class_names) else 'unknown',
            'footprint_xy': bot[:, :2].tolist(),
        })
    return out


def get_entry_point():
    return 'AuroraAgent'

class AuroraAgent(autonomous_agent.AutonomousAgent):

    def setup_model(self, model, pipeline):
        self.model = model
        self.inference_only_pipeline = pipeline

    def setup(self, path_to_conf_file):
        self.track = autonomous_agent.Track.SENSORS
        self.steer_step = 0
        self.last_moving_status = 0
        self.last_moving_step = -1
        self.last_steers = 0
        self.pidcontroller = PDMLiteController() if USE_PDM_LITE_CONTROLLER else PIDController()
        self.config_path, self.ckpt_path, self.save_name = path_to_conf_file.split('+', 2)
        self.step = -1
        self.wall_start = time.time()
        self.initialized = False
        if not (hasattr(self, 'model') and self.model is not None and
                hasattr(self, 'inference_only_pipeline') and self.inference_only_pipeline is not None):
            cfg = Config.fromfile(self.config_path)
            self.model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
            checkpoint = load_checkpoint(self.model, self.ckpt_path, map_location='cpu')
            self.model.cuda()
            self.model.eval()
            self.inference_only_pipeline = []

            skip_load_types = ['LoadMultiViewImageFromFilesInCeph', 'LoadRoadsideImage']
            for inference_only_pipeline in cfg.inference_only_pipeline:
                if inference_only_pipeline["type"] not in skip_load_types:
                    self.inference_only_pipeline.append(inference_only_pipeline)
            self.inference_only_pipeline = Compose(self.inference_only_pipeline)


        _eval_mode = os.environ.get('EVAL_MODE')
        if _eval_mode:
            self.model.eval_mode = _eval_mode
            print(f"[AuroraAgent] override model.eval_mode = {_eval_mode}")

        self.takeover = False
        self.stop_time = 0
        self.takeover_time = 0
        self.save_path = None
        self._im_transform = T.Compose([T.ToTensor(), T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])
        self.lat_ref, self.lon_ref = 42.0, 2.0
        control = carla.VehicleControl()
        control.steer = 0.0
        control.throttle = 0.0
        control.brake = 0.0
        self.prev_control = control
        if SAVE_PATH is not None:
            # string = pathlib.Path(os.environ['ROUTES']).stem + '_'
            string = self.save_name
            self.save_path = pathlib.Path(os.environ['SAVE_PATH']) / string
            self.save_path.mkdir(parents=True, exist_ok=False)

            for _cam_id in v2xbench_calib.ego_camera_order():
                (self.save_path / _cam_id).mkdir(exist_ok=True)
            (self.save_path / 'meta').mkdir()
            (self.save_path / 'bev').mkdir()
            (self.save_path / 'roadside_rgb').mkdir()


        self._ego_cam_order = v2xbench_calib.ego_camera_order()
        ego_proj = v2xbench_calib.build_ego_projection()
        self.lidar2img = {cid: ego_proj[cid]['lidar2img'] for cid in self._ego_cam_order}
        self.lidar2cam = {cid: ego_proj[cid]['lidar2cam'] for cid in self._ego_cam_order}
        self.cam_intrinsic = {cid: ego_proj[cid]['cam_intrinsic'] for cid in self._ego_cam_order}
        self.lidar2ego = np.eye(4)


        self.use_roadside = USE_ROADSIDE
        self.roadside_manager = None


        self._last_roadside = None
        self._roadside_frame = dict(source='disabled', img_bgr=None,
                                    sensor_id=None, sensor_idx=-1, distance_m=None)
        topdown_extrinsics =  np.array([[0.0, -0.0, -1.0, 50.0], [0.0, 1.0, -0.0, 0.0], [1.0, -0.0, 0.0, -0.0], [0.0, 0.0, 0.0, 1.0]])
        unreal2cam = np.array([[0,1,0,0], [0,0,-1,0], [1,0,0,0], [0,0,0,1]])
        self.coor2topdown = unreal2cam @ topdown_extrinsics
        topdown_intrinsics = np.array([[548.993771650447, 0.0, 256.0, 0], [0.0, 548.993771650447, 256.0, 0], [0.0, 0.0, 1.0, 0], [0, 0, 0, 1.0]])
        self.coor2topdown = topdown_intrinsics @ self.coor2topdown

    def _init(self):
        try:
            locx, locy = self._global_plan_world_coord[0][0].location.x, self._global_plan_world_coord[0][0].location.y
            lon, lat = self._global_plan[0][0]['lon'], self._global_plan[0][0]['lat']
            EARTH_RADIUS_EQUA = 6378137.0
            def equations(vars):
                x, y = vars
                eq1 = lon * math.cos(x * math.pi / 180) - (locx * x * 180) / (math.pi * EARTH_RADIUS_EQUA) - math.cos(x * math.pi / 180) * y
                eq2 = math.log(math.tan((lat + 90) * math.pi / 360)) * EARTH_RADIUS_EQUA * math.cos(x * math.pi / 180) + locy - math.cos(x * math.pi / 180) * EARTH_RADIUS_EQUA * math.log(math.tan((90 + x) * math.pi / 360))
                return [eq1, eq2]
            initial_guess = [0, 0]
            solution = fsolve(equations, initial_guess)
            self.lat_ref, self.lon_ref = solution[0], solution[1]
        except Exception as e:
            print(e, flush=True)
            self.lat_ref, self.lon_ref = 0, 0
        self._route_planner = RoutePlanner(4.0, 50.0, lat_ref=self.lat_ref, lon_ref=self.lon_ref)
        self._route_planner.set_route(self._global_plan, True)
        self.initialized = True
        self.metric_info = {}

    def setup_roadside(self, world, ego_vehicle):


        if not self.use_roadside:
            print("[AuroraAgent] roadside disabled (USE_ROADSIDE=0), ego-only closed loop")
            return
        try:
            global_route_world = getattr(self, '_global_plan_world_coord', None)
            if global_route_world is None:
                print("[AuroraAgent] no global_plan_world_coord, skip roadside setup")
                return
            self.roadside_manager = RoadsideManager(world, ego_vehicle, global_route_world)
            self.roadside_manager.setup()
        except Exception as e:  # noqa
            import traceback
            print(f"[AuroraAgent] roadside setup failed: {e}")
            traceback.print_exc()
            self.roadside_manager = None

    def cleanup_roadside(self):

        manager = getattr(self, 'roadside_manager', None)
        if manager is not None:
            try:
                manager.cleanup()
            except Exception:  # noqa
                pass
            self.roadside_manager = None

    def _assemble_roadside(self, results):


        rs = None
        source = 'zero'
        sensor_id = None
        sensor_idx = -1
        distance_m = None
        if self.roadside_manager is not None:
            try:
                rs = self.roadside_manager.get_active_roadside()
            except Exception as e:  # noqa
                print(f"[AuroraAgent] get_active_roadside failed: {e}")
                rs = None

        cam2world_ue4 = None
        if rs is not None:
            ego2world = np.array(
                self.roadside_manager._vehicle.get_transform().get_matrix(),
                dtype=np.float64)
            cam2world_ue4 = np.asarray(rs['cam2world'], dtype=np.float64)
            mats = v2xbench_calib.build_roadside_matrices(rs['cam2world'], ego2world)
            img = rs['rgb'].astype(np.float32)
            self._last_roadside = (img, mats)
            source = 'live'
            sensor_id = rs.get('sensor_id')
            sensor_idx = int(rs.get('idx', -1))
            distance_m = float(rs.get('distance', 0.0))
            img_bgr = rs['rgb'] if rs['rgb'].dtype == np.uint8 else np.clip(img, 0, 255).astype(np.uint8)
        elif self._last_roadside is not None:
            img, mats = self._last_roadside
            source = 'hold'
            img_bgr = np.clip(img, 0, 255).astype(np.uint8)
        else:

            img = np.zeros((v2xbench_calib.RS_CAMERA_HEIGHT,
                            v2xbench_calib.RS_CAMERA_WIDTH, 3), dtype=np.float32)
            img_bgr = img.astype(np.uint8)
            K_pad = v2xbench_calib._pad_intrinsic(v2xbench_calib.compute_intrinsic(
                v2xbench_calib.RS_CAMERA_WIDTH, v2xbench_calib.RS_CAMERA_HEIGHT,
                v2xbench_calib.RS_CAMERA_FOV))
            mats = dict(
                roadside_cam_intrinsic=K_pad,
                roadside_lidar2img=K_pad @ v2xbench_calib.RS_LIDAR2CAM,
                roadside2ego=np.eye(4),
                rs_world2cam=np.eye(4),
            )

        if not self.use_roadside:
            source = 'disabled'


        rs_gt_boxes = None
        if os.environ.get('SAVE_ROADSIDE_GT', '0').lower() not in ('0', '', 'false', 'no') \
                and source in ('live', 'hold') and self.roadside_manager is not None:
            try:
                rs_gt_boxes = self._collect_roadside_gt(cam2world_ue4)
            except Exception as e:  # noqa
                print(f"[AuroraAgent] collect roadside gt failed: {e}")
                rs_gt_boxes = None

        self._roadside_frame = dict(
            source=source,
            img_bgr=img_bgr,
            sensor_id=sensor_id,
            sensor_idx=sensor_idx,
            distance_m=distance_m,
            roadside_lidar2img=np.asarray(mats['roadside_lidar2img']).tolist(),
            rs_world2cam=np.asarray(mats['rs_world2cam']).tolist(),
            rs_gt_boxes=rs_gt_boxes,
        )

        results['roadside_img'] = [img]
        results['roadside_img_shape'] = [img.shape]
        results['roadside_cam_intrinsic'] = [mats['roadside_cam_intrinsic']]
        results['roadside_lidar2img'] = [mats['roadside_lidar2img']]
        results['roadside2ego'] = [mats['roadside2ego']]
        results['rs_world2cam'] = [mats['rs_world2cam']]


    def _collect_roadside_gt(self, cam2world_ue4):


        world = self.roadside_manager._world
        cam2world_ue4 = np.asarray(cam2world_ue4, dtype=np.float64)
        world2rslidar = (np.linalg.inv(v2xbench_calib.RS_LIDAR2CAM)
                         @ np.linalg.inv(v2xbench_calib.STAND_TO_UE4_ROTATE)
                         @ np.linalg.inv(cam2world_ue4))

        gt = []
        actors = list(world.get_actors().filter('vehicle.*')) + \
                 list(world.get_actors().filter('walker.*'))
        for a in actors:
            tf = a.get_transform()
            loc = tf.location
            p_world = np.array([loc.x, loc.y, loc.z, 1.0], dtype=np.float64)
            p_rslidar = world2rslidar @ p_world
            ext = a.bounding_box.extent
            try:
                yaw = np.deg2rad(tf.rotation.yaw)
            except Exception:  # noqa
                yaw = 0.0
            gt.append(dict(
                center=[float(p_rslidar[0]), float(p_rslidar[1]), float(p_rslidar[2])],
                extent=[float(ext.x) * 2, float(ext.y) * 2, float(ext.z) * 2],
                yaw=float(yaw),
                type_id=str(a.type_id),
            ))
        return gt

    def sensors(self):


        sensors = []
        for cam_id, pos, rot in v2xbench_calib.V2XBENCH_EGO_CAMERAS:
            sensors.append({
                'type': 'sensor.camera.rgb',
                'x': pos[0], 'y': pos[1], 'z': pos[2],
                'roll': rot[0], 'pitch': rot[1], 'yaw': rot[2],
                'width': v2xbench_calib.EGO_CAMERA_WIDTH,
                'height': v2xbench_calib.EGO_CAMERA_HEIGHT,
                'fov': v2xbench_calib.EGO_CAMERA_FOV,
                'id': cam_id,
            })
        sensors += [
            # imu
            {
                'type': 'sensor.other.imu',
                'x': -1.4, 'y': 0.0, 'z': 0.0,
                'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                'sensor_tick': 1.0 / AGENT_FPS,
                'id': 'IMU'
            },
            # gps
            {
                'type': 'sensor.other.gnss',
                'x': -1.4, 'y': 0.0, 'z': 0.0,
                'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                'sensor_tick': 0.01,
                'id': 'GPS'
            },
            # speed
            {
                'type': 'sensor.speedometer',
                'reading_frequency': AGENT_FPS,
                'id': 'SPEED'
            },
        ]
        if IS_BENCH2DRIVE:
            sensors += [
                {
                    'type': 'sensor.camera.rgb',
                    'x': 0.0, 'y': 0.0, 'z': 50.0,
                    'roll': 0.0, 'pitch': -90.0, 'yaw': 0.0,
                    'width': 512, 'height': 512, 'fov': 5 * 10.0,
                    'id': 'bev'
                }]
        return sensors

    def tick(self, input_data):
        self.step += 1


        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
        imgs = {}
        for cam in self._ego_cam_order:
            # img = cv2.cvtColor(input_data[cam][1][:, :, :3], cv2.COLOR_BGR2RGB)
            img = input_data[cam][1][:, :, :3]
            _, img = cv2.imencode('.jpg', img, encode_param)
            img = cv2.imdecode(img, cv2.IMREAD_COLOR)
            imgs[cam] = img

        #NOTE@Jianfeng: we directly use BGR image and let pipeline do the convert

        # cv2.imwrite('./work_dirs/tick_input_img.jpg', img)
        # bev = cv2.cvtColor(input_data['bev'][1][:, :, :3], cv2.COLOR_BGR2RGB)

        bev = input_data['bev'][1][:, :, :3]
        gps = input_data['GPS'][1][:2]
        speed = input_data['SPEED'][1]['speed']
        compass = input_data['IMU'][1][-1]
        acceleration = input_data['IMU'][1][:3]
        angular_velocity = input_data['IMU'][1][3:6]

        pos = self.gps_to_location(gps)
        (_, curr_command), (near_node, near_command) = self._route_planner.run_step(pos)

        if (math.isnan(compass) == True): #It can happen that the compass sends nan for a few frames
            compass = 0.0
            acceleration = np.zeros(3)
            angular_velocity = np.zeros(3)

        result = {
                'imgs': imgs,
                'gps': gps,
                'pos':pos,
                'speed': speed,
                'compass': compass,
                'bev': bev,
                'acceleration':acceleration,
                'angular_velocity':angular_velocity,
                'command_curr':curr_command,
                'command_near':near_command,
                'command_near_xy':near_node
                }

        return result

    @torch.no_grad()
    def run_step(self, input_data, timestamp):
        if not self.initialized:
            self._init()
        tick_data = self.tick(input_data)
        results = {}
        results['lidar2img'] = []
        results['lidar2cam'] = []
        results['cam_intrinsic'] = []
        results['img'] = []
        results['folder'] = ' '
        results['scene_token'] = ' '
        results['frame_idx'] = self.step
        results['timestamp'] = self.step / AGENT_FPS
        results['box_type_3d'], _ = get_box_type('LiDAR')

        for cam in self._ego_cam_order:


            results['lidar2img'].append(self.lidar2img[cam].copy())
            results['lidar2cam'].append(self.lidar2cam[cam].copy())
            results['cam_intrinsic'].append(self.cam_intrinsic[cam].copy())
            results['img'].append(tick_data['imgs'][cam])
        results['lidar2img'] = np.stack(results['lidar2img'],axis=0)
        results['lidar2cam'] = np.stack(results['lidar2cam'],axis=0)
        raw_theta = tick_data['compass']   if not np.isnan(tick_data['compass']) else 0
        ego_theta = -raw_theta + np.pi/2
        rotation = list(Quaternion(axis=[0, 0, 1], radians=ego_theta))
        can_bus = np.zeros(18)
        can_bus[0] = tick_data['pos'][0]
        can_bus[1] = -tick_data['pos'][1]
        can_bus[3:7] = rotation
        can_bus[7] = tick_data['speed']
        can_bus[10:13] = tick_data['acceleration']
        can_bus[11] *= -1
        can_bus[13:16] = -tick_data['angular_velocity']


        yaw_norm = ego_theta + 2 * np.pi if ego_theta < 0 else ego_theta
        can_bus[16] = yaw_norm
        can_bus[17] = yaw_norm / np.pi * 180
        results['can_bus'] = can_bus
        def _road_option_val(cmd):
            return int(cmd.value if hasattr(cmd, 'value') else cmd)

        command_curr_val = _road_option_val(tick_data['command_curr'])
        command_near_val = _road_option_val(tick_data['command_near'])


        results['command'] = command2nohot(command_near_val)
        results['ego_fut_cmd'] = command2hot(command_near_val)

        theta_to_lidar = raw_theta
        command_near_xy = np.array([tick_data['command_near_xy'][0]-can_bus[0],-tick_data['command_near_xy'][1]-can_bus[1]])
        rotation_matrix = np.array([[np.cos(theta_to_lidar),-np.sin(theta_to_lidar)],[np.sin(theta_to_lidar),np.cos(theta_to_lidar)]])
        local_command_xy = rotation_matrix @ command_near_xy


        local_command_xy[0] = -local_command_xy[0]

        ego2world = np.eye(4)
        ego2world[0:3,0:3] = Quaternion(axis=[0, 0, 1], radians=ego_theta).rotation_matrix
        ego2world[0:2,3] = can_bus[0:2]
        ego_pose = ego2world
        ego_pose_inv = invert_matrix_egopose_numpy(ego_pose)
        results['ego_pose'] = ego_pose
        results['ego_pose_inv'] = ego_pose_inv
        lidar2global = ego2world @ self.lidar2ego
        ego_pose = lidar2global
        ego_pose_inv = invert_matrix_egopose_numpy(ego_pose)
        results['ego_pose'] = ego_pose
        results['ego_pose_inv'] = ego_pose_inv
        results['lidar2ego'] = self.lidar2ego
        results['l2g_r_mat'] = lidar2global[0:3,0:3]
        results['l2g_t'] = lidar2global[0:3,3]
        stacked_imgs = np.stack(results['img'],axis=-1)
        results['img_shape'] = stacked_imgs.shape
        results['ori_shape'] = stacked_imgs.shape
        results['pad_shape'] = stacked_imgs.shape


        self._assemble_roadside(results)

        results = self.inference_only_pipeline(results)
        self.device="cuda"
        input_data_batch = mm_collate_to_batch_form([results], samples_per_gpu=1)
        for key, data in input_data_batch.items():
            if key != 'img_metas':
                if torch.is_tensor(data[0]):
                    data[0] = data[0].to(self.device)
            if key == 'input_ids':
                for i in range(len(data[0])):
                    for k in range(len(data[0][i])):

                        data[0][i][k] = data[0][i][k].to(self.device)

        custom_wrap_fp16_model(self.model)
        output_data_batch = self.model(input_data_batch, return_loss=False)
        out_truck = output_data_batch[0]['pts_bbox']['ego_fut_preds'].cpu().numpy()
        steer_traj, throttle_traj, brake_traj, metadata_traj = self.pidcontroller.control_pid(out_truck, tick_data['speed'], local_command_xy)
        if USE_PDM_LITE_CONTROLLER:


            if throttle_traj > 0.0:
                brake_traj = 0.0
        else:
            if brake_traj < 0.05: brake_traj = 0.0
            if throttle_traj > brake_traj: brake_traj = 0.0
            if tick_data['speed']>5:
                throttle_traj = 0
        control = carla.VehicleControl()
        self.pid_metadata = metadata_traj
        self.pid_metadata['agent'] = 'only_traj'
        control.steer = np.clip(float(steer_traj), -1, 1)
        control.throttle = np.clip(float(throttle_traj), 0, 0.75)
        control.brake = np.clip(float(brake_traj), 0, 1)
        self.pid_metadata['steer'] = control.steer
        self.pid_metadata['throttle'] = control.throttle
        self.pid_metadata['brake'] = control.brake
        self.pid_metadata['steer_traj'] = float(steer_traj)
        self.pid_metadata['throttle_traj'] = float(throttle_traj)
        self.pid_metadata['brake_traj'] = float(brake_traj)
        self.pid_metadata['plan'] = out_truck.tolist()
        out0 = output_data_batch[0]
        self.pid_metadata['det_boxes'] = serialize_det_boxes(out0.get('pts_bbox'))
        if 'pts_bbox_ego' in out0:
            self.pid_metadata['det_boxes_ego'] = serialize_det_boxes(out0['pts_bbox_ego'])
        if 'pts_bbox_roadside' in out0:
            self.pid_metadata['det_boxes_roadside'] = serialize_det_boxes(out0['pts_bbox_roadside'])
        self.pid_metadata['command'] = command_near_val
        self.pid_metadata['command_curr'] = command_curr_val
        self.pid_metadata['command_near'] = command_near_val
        self.pid_metadata['command_near_xy'] = command_near_xy.tolist()
        self.pid_metadata['local_command_xy '] = local_command_xy.tolist()
        rs_frame = getattr(self, '_roadside_frame', {})
        self.pid_metadata['roadside_source'] = rs_frame.get('source')
        self.pid_metadata['roadside_sensor_id'] = rs_frame.get('sensor_id')
        self.pid_metadata['roadside_sensor_idx'] = rs_frame.get('sensor_idx')
        self.pid_metadata['roadside_distance_m'] = rs_frame.get('distance_m')

        self.pid_metadata['roadside_lidar2img'] = rs_frame.get('roadside_lidar2img')
        self.pid_metadata['rs_world2cam'] = rs_frame.get('rs_world2cam')
        self.pid_metadata['rs_gt_boxes'] = rs_frame.get('rs_gt_boxes')

        rs_comm = getattr(self.model, '_last_rs_comm', {'active': 0, 'total_elements': 0})
        self.pid_metadata['v2x_comm'] = rs_comm
        self._rs_active_frames = getattr(self, '_rs_active_frames', 0) + int(rs_comm.get('active', 0))
        self.pid_metadata['v2x_comm_active_frames_sofar'] = self._rs_active_frames
        metric_info = self.get_metric_info()
        self.metric_info[self.step] = metric_info
        if SAVE_PATH is not None and self.step % 10 == 0:
            self.save(tick_data)
        self.prev_control = control
        return control

    def save(self, tick_data):
        frame = self.step // 10
        cvt_c = lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # PIL save uses RGB image

        for cam_id in self._ego_cam_order:
            if cam_id in tick_data['imgs']:
                Image.fromarray(cvt_c(tick_data['imgs'][cam_id])).save(
                    self.save_path / cam_id / ('%04d.png' % frame))
        Image.fromarray(cvt_c(tick_data['bev'])).save(self.save_path / 'bev' / ('%04d.png' % frame))
        rs_frame = getattr(self, '_roadside_frame', {})
        rs_img = rs_frame.get('img_bgr')
        if rs_img is not None:
            Image.fromarray(cvt_c(rs_img)).save(
                self.save_path / 'roadside_rgb' / ('%04d.png' % frame))
        outfile = open(self.save_path / 'meta' / ('%04d.json' % frame), 'w')
        json.dump(self.pid_metadata, outfile, indent=4)
        outfile.close()

        # metric info
        outfile = open(self.save_path / 'metric_info.json', 'w')
        json.dump(self.metric_info, outfile, indent=4)
        outfile.close()

    def destroy(self):
        self.cleanup_roadside()
        del self.model
        torch.cuda.empty_cache()

    def gps_to_location(self, gps):
        EARTH_RADIUS_EQUA = 6378137.0
        # gps content: numpy array: [lat, lon, alt]
        lat, lon = gps
        scale = math.cos(self.lat_ref * math.pi / 180.0)
        my = math.log(math.tan((lat+90) * math.pi / 360.0)) * (EARTH_RADIUS_EQUA * scale)
        mx = (lon * (math.pi * EARTH_RADIUS_EQUA * scale)) / 180.0
        y = scale * EARTH_RADIUS_EQUA * math.log(math.tan((90.0 + self.lat_ref) * math.pi / 360.0)) - my
        x = mx - scale * self.lon_ref * math.pi * EARTH_RADIUS_EQUA / 180.0
        return np.array([x, y])


def command2hot(command,max_dim=6):
    if command < 0:
        command = 4
    command -= 1
    cmd_one_hot = np.zeros(max_dim)
    cmd_one_hot[command] = 1
    return cmd_one_hot

def command2nohot(command,max_dim=6):
    if command < 0:
        command = 4
    command -= 1
    return command

def invert_matrix_egopose_numpy(egopose):
    """ Compute the inverse transformation of a 4x4 egopose numpy matrix."""
    inverse_matrix = np.zeros((4, 4), dtype=np.float32)
    rotation = egopose[:3, :3]
    translation = egopose[:3, 3]
    inverse_matrix[:3, :3] = rotation.T
    inverse_matrix[:3, 3] = -np.dot(rotation.T, translation)
    inverse_matrix[3, 3] = 1.0
    return inverse_matrix


custom_fp16 = dict(
                    map_head=False,
                    pts_bbox_head=False)
def custom_wrap_fp16_model(model):
    for m in model.modules():
        if hasattr(m, 'fp16_enabled'):
            m.fp16_enabled = True
    for module_name, v in custom_fp16.items():
        model._modules[module_name].fp16_enabled = v
