import os
import math
from os.path import join
import gzip, json, pickle
import numpy as np
from pyquaternion import Quaternion
from tqdm import tqdm
from vis_utils import calculate_cube_vertices,calculate_occlusion_stats,edges,DIS_CAR_SAVE
import cv2
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
# All data in the Bench2Drive dataset are in the left-handed coordinate system.
# This code converts all coordinate systems (world coordinate system, vehicle coordinate system,
# camera coordinate system, and lidar coordinate system) to the right-handed coordinate system
# consistent with the nuscenes dataset.

REPO = Path(__file__).resolve().parents[2]

MAX_DISTANCE = 75              # Filter bounding boxes that are too far from the vehicle
FILTER_Z_SHRESHOLD = 10        # Filter bounding boxes that are too high/low from the vehicle
TRAFFIC_LIGHT_Z_OFFSET = 5.0
FILTER_INVISINLE = True        # Filter bounding boxes based on visibility
NUM_VISIBLE_SHRESHOLD = 1      # Filter bounding boxes with fewer visible vertices than this value
NUM_OUTPOINT_SHRESHOLD = 7     # Filter bounding boxes where the number of vertices outside the frame is greater than this value in all cameras


# Reject nonphysical velocities caused by simulator spawn transients.
MAX_GT_VELOCITY = 50.0
CAMERAS = ['camera_front', 'camera_leftfront', 'camera_rightfront', 'camera_rear', 'camera_leftrear', 'camera_rightrear']
CAMERA_TO_FOLDER_MAP = {'camera_front':'rgb_front', 'camera_leftfront':'rgb_leftfront', 'camera_rightfront':'rgb_rightfront', 'camera_rear':'rgb_rear', 'camera_leftrear':'rgb_leftrear', 'camera_rightrear':'rgb_rightrear'}

stand_to_ue4_rotate = np.array([[ 0, 0, 1, 0],
                                [ 1, 0, 0, 0],
                                [ 0,-1, 0, 0],
                                [ 0, 0, 0, 1]])

lidar_to_righthand_ego = np.array([[  0, 1, 0, 0],
                                   [ -1, 0, 0, 0],
                                   [  0, 0, 1, 0],
                                   [  0, 0, 0, 1]])

lefthand_ego_to_lidar = np.array([[ 0, 1, 0, 0],
                                  [ 1, 0, 0, 0],
                                  [ 0, 0, 1, 0],
                                  [ 0, 0, 0, 1]])

left2right = np.eye(4)
left2right[1,1] = -1

def _build_lidar_paths(folder_path, ann_stem, rel_sensor_dir):
    scenario_name = os.path.basename(os.path.dirname(folder_path))
    route_name = os.path.basename(folder_path)
    return join('data', scenario_name, route_name, rel_sensor_dir, ann_stem + '.laz')

def _register_lidar(frame_data, folder_path, ann_stem):
    ego_lidar_path = _build_lidar_paths(folder_path, ann_stem, join('ego', 'lidar'))
    rs_lidar_path = _build_lidar_paths(
        folder_path, ann_stem, join('roadside', 'roadside_lidar'))

    frame_data['pts_path'] = ego_lidar_path
    frame_data['pts_raw_path'] = ego_lidar_path
    frame_data['rs_pts_path'] = rs_lidar_path
    frame_data['rs_pts_raw_path'] = rs_lidar_path
    frame_data['sweeps'] = []

def apply_trans(vec, world2ego):
    vec = np.concatenate((vec,np.array([1])))
    t = world2ego @ vec
    return t[0:3]

def get_pose_matrix(dic):
    new_matrix = np.zeros((4,4))
    new_matrix[0:3,0:3] = Quaternion(axis=[0, 0, 1], radians=dic['theta']-np.pi/2).rotation_matrix
    new_matrix[0,3] = dic['x']
    new_matrix[1,3] = dic['y']
    new_matrix[3,3] = 1
    return new_matrix

def get_global_trigger_vertex(center,extent,yaw_in_degree):
    x,y = center[0],-center[1]
    dx,dy = extent[0],extent[1]
    yaw_in_radians = -yaw_in_degree/180*np.pi
    vertex_in_self = np.array([[ dx, dy],
                               [-dx, dy],
                               [-dx,-dy],
                               [ dx,-dy]])
    rotate_matrix = np.array([[np.cos(yaw_in_radians),-np.sin(yaw_in_radians)],
                              [np.sin(yaw_in_radians), np.cos(yaw_in_radians)]])
    rotated_vertex = (rotate_matrix @ vertex_in_self.T).T
    vertex_in_global = np.array([[x,y]]).repeat(4,axis=0) + rotated_vertex
    return vertex_in_global


def get_image_point(loc, K, w2c):
    point = np.array([loc[0], loc[1], loc[2], 1])
    point_camera = np.dot(w2c, point)
    point_camera = point_camera[0:3]
    depth = point_camera[2]
    point_img = np.dot(K, point_camera)
    point_img[0] /= point_img[2]
    point_img[1] /= point_img[2]
    return point_img[0:2], depth

def apply_trans_xy(vec_xy, transform_matrix):
    vec = np.array([vec_xy[0], vec_xy[1], 0, 1])
    t = transform_matrix @ vec
    return t[0:2]

def _normalize_town_name(town_name):
    return 'Town10' if town_name == 'Town10HD' else town_name

def generate_map(map_root, out_dir):
    map_infos = {}
    for file_name in sorted(os.listdir(map_root)):
        if file_name.endswith('_HD_map.npz'):
            source_town = file_name.split('_')[0]
            town_name = _normalize_town_name(source_town)
            if source_town != town_name and os.path.isfile(join(map_root, f'{town_name}_HD_map.npz')):
                continue
            map_info = dict(np.load(join(map_root,file_name), allow_pickle=True)['arr'])
            map_infos[town_name] = {}
            lane_points = []
            lane_types = []
            lane_sample_points = []
            trigger_volumes_points = []
            trigger_volumes_types = []
            trigger_volumes_sample_points = []
            for road_id, road in map_info.items():
                for lane_id, lane in road.items():
                    if lane_id == 'Trigger_Volumes':
                        for single_trigger_volume in lane:
                            points = np.array(single_trigger_volume['Points'])
                            points[:,1] *= -1 #left2right
                            trigger_volumes_points.append(points)
                            trigger_volumes_sample_points.append(points.mean(axis=0))
                            trigger_volumes_types.append(single_trigger_volume['Type'])
                    else:
                        for single_lane in lane:
                            points = np.array([raw_point[0] for raw_point in single_lane['Points']])
                            points[:,1] *= -1
                            lane_points.append(points)
                            lane_types.append(single_lane['Type'])
                            lane_lenth = points.shape[0]
                            if lane_lenth % 50 != 0:
                                devide_points = [50*i for i in range(lane_lenth//50+1)]
                            else:
                                devide_points = [50*i for i in range(lane_lenth//50)]
                            devide_points.append(lane_lenth-1)
                            lane_sample_points_tmp = points[devide_points]
                            lane_sample_points.append(lane_sample_points_tmp)
            map_infos[town_name]['lane_points'] = lane_points
            map_infos[town_name]['lane_sample_points'] = lane_sample_points
            map_infos[town_name]['lane_types'] = lane_types
            map_infos[town_name]['trigger_volumes_points'] = trigger_volumes_points
            map_infos[town_name]['trigger_volumes_sample_points'] = trigger_volumes_sample_points
            map_infos[town_name]['trigger_volumes_types'] = trigger_volumes_types
    if not map_infos:
        raise ValueError(f'No *_HD_map.npz files in {map_root}')
    write_pickle(map_infos, out_dir / 'V2Xbench_map_infos.pkl')

def ego_to_world_with_matrix(ego_position, world2ego_matrix):
    if len(ego_position) == 3:
        ego_homo = np.array([ego_position[0], ego_position[1], ego_position[2], 1.0])
    else:
        ego_homo = np.array(ego_position)

    ego2world_matrix = np.linalg.inv(world2ego_matrix)

    world_homo = ego2world_matrix @ ego_homo

    world_position = world_homo[:3] / world_homo[3]

    return world_position

def preprocess(folder_list, idx, shard, legacy_visibility=False):
    cameras = CAMERAS
    final_data = []
    if idx == 0:
        folders = tqdm(folder_list)
    else:
        folders = folder_list

    for folder_path in folders:
        scenario, route_name = Path(folder_path).parent.name, Path(folder_path).name
        raw_relative = join("data", scenario, route_name)
        last_position_dict = {}
        if not (folder_path / 'roadside/calib').is_dir():
            raise FileNotFoundError(folder_path / 'roadside/calib')
        calib = (folder_path / 'roadside/calib').glob('*.json')
        for ann_name in sorted((p.name for p in calib if p.stem.isdigit()), key=lambda x: int(Path(x).stem)):
            rs_depth_path = join(folder_path, 'roadside', 'roadside_depth', ann_name.split('.')[0]+'.png')
            if not os.path.exists(rs_depth_path):
                continue
            position_dict = {}
            frame_data = {}
            cam_gray_depth = {}
            with gzip.open(join(folder_path,'measurements',ann_name+'.gz'), 'rt', encoding='utf-8') as gz_file:
                measurements = json.load(gz_file)
            with gzip.open(join(folder_path,'boxes',ann_name+'.gz'), 'rt', encoding='utf-8') as gz_file:
                boxes = json.load(gz_file)
            with open(join(folder_path, 'ego', 'calib', ann_name), 'r', encoding='utf-8') as json_file:
                ego_calib = json.load(json_file)
            with open(join(folder_path, 'roadside', 'calib', ann_name), 'r', encoding='utf-8') as json_file:
                rs_calib = json.load(json_file)
            ann_stem = ann_name.split('.')[0]

            frame_data['folder'] = route_name
            frame_data['town_name'] = _normalize_town_name(route_name.split('_')[0])
            frame_data['route'] = scenario + '_' + route_name.split('_')[2] + '_' + route_name.split('_')[3]
            world2ego = left2right @ measurements['ego_matrix'] @ left2right
            ego2world = np.linalg.inv(world2ego)
            frame_data['world2ego'] = world2ego
            frame_data['command_far_xy'] = apply_trans_xy(np.array([measurements['target_point_next'][0], -measurements['target_point_next'][1]]), world2ego)
            frame_data['command_far'] = measurements['next_command']
            frame_data['command_near_xy'] = apply_trans_xy(np.array([measurements['target_point'][0], -measurements['target_point'][1]]), world2ego)
            frame_data['command_near'] = measurements['command']
            frame_data['frame_idx'] = int(ann_name.split('.')[0])

            frame_data['ego_yaw'] = -np.nan_to_num(measurements['theta'],nan=np.pi)+np.pi/2
            frame_data['ego_translation'] = np.array([measurements['pos_global'][0],-measurements['pos_global'][1],0])
            frame_data['ego_vel'] = np.array([measurements['speed'],0,0])
            frame_data['ego_accel'] = np.array([measurements['acceleration'][0],-measurements['acceleration'][1],measurements['acceleration'][2]])
            frame_data['ego_rotation_rate'] = -np.array(measurements['ego_rotation_rate'])
            frame_data['ego_size'] = np.array([boxes[0]['extent'][1],boxes[0]['extent'][0],boxes[0]['extent'][2]])*2
            frame_data['brake'] = measurements['brake']
            frame_data['brake'] = 1 if measurements['brake'] else 0
            frame_data['throttle'] = measurements['throttle']
            frame_data['steer'] = measurements['steer']
            ###get sensor infos###
            sensor_infos = {}
            for cam in CAMERAS:
                sensor_infos[cam] = {}
                sensor_infos[cam]['cam2ego'] = left2right @ np.array(ego_calib['cameras'][cam.split('_')[-1]]['config']['camera_to_vehicle']) @ stand_to_ue4_rotate
                sensor_infos[cam]['intrinsic'] = np.array(ego_calib['cameras'][cam.split('_')[-1]]['config']['intrinsic'])
                sensor_infos[cam]['world2cam'] = np.linalg.inv(stand_to_ue4_rotate) @ np.array(ego_calib['cameras'][cam.split('_')[-1]]['config']['world_to_camera']) @left2right
                sensor_infos[cam]['data_path'] = join(raw_relative, 'ego',CAMERA_TO_FOLDER_MAP[cam],ann_name.split('.')[0]+'.jpg')
                cam_gray_depth[cam] = cv2.imread((join(folder_path, 'ego',CAMERA_TO_FOLDER_MAP[cam].replace('rgb_','depth_'), ann_name.split('.')[0]+'.png')))[:,:,0]
            sensor_infos['LIDAR_TOP'] = {}
            sensor_infos['LIDAR_TOP']['lidar2ego'] = np.eye(4)
            world2lidar = world2ego
            lidar2world = ego2world
            sensor_infos['LIDAR_TOP']['world2lidar'] = world2lidar
            frame_data['sensors'] = sensor_infos
            _register_lidar(frame_data, folder_path, ann_stem)
            sensor_infos['LIDAR_TOP']['data_path'] = frame_data['pts_path']
            sensor_infos['LIDAR_TOP']['raw_data_path'] = frame_data['pts_raw_path']

            frame_data['rs_cam_datapath'] = join(raw_relative, 'roadside', 'roadside_rgb', ann_name.split('.')[0]+'.jpg')
            frame_data['rs_cam_intrinsic'] = np.array(rs_calib['camera']['intrinsic'])
            frame_data['rs_cam2ego'] = left2right @ np.array(rs_calib['camera']['cam2ego']) @ stand_to_ue4_rotate
            frame_data['rs_world2cam'] = np.linalg.inv(stand_to_ue4_rotate) @ np.array(rs_calib['camera']['matrix']) @left2right
            rs_cam_gray_depth = cv2.imread((join(folder_path, 'roadside', 'roadside_depth', ann_name.split('.')[0]+'.png')))[:,:,0]
            ###get bounding_boxes infos###
            gt_boxes = []
            gt_names = []
            gt_ids = []
            num_points_list = []
            npc2world_list = []
            rs_gt_boxes = []
            rs_gt_names = []
            rs_gt_ids = []
            rs_num_points_list = []
            rs_npc2world_list = []
            fused_gt_boxes = []
            fused_gt_names = []
            fused_gt_ids = []
            fused_npc2world_list = []
            for npc in boxes:
                is_ego_car = (npc['class'] == 'ego_car')
                if npc['distance'] > MAX_DISTANCE: continue
                if abs(npc['position'][2] - boxes[0]['position'][2]) > FILTER_Z_SHRESHOLD: continue
                center = np.array(npc['matrix'])[:3, 3]
                center = np.array([center[0], -center[1], center[2]])
                if str(npc.get('type_id','')) == 'traffic.traffic_light' or str(npc.get('class','')) == 'traffic_light':
                    center[2] = center[2] + TRAFFIC_LIGHT_Z_OFFSET
                extent = np.array([npc['extent'][1],npc['extent'][0],npc['extent'][2]])  # lwh -> wlh
                position_dict[npc['id']] = center
                local_center = apply_trans(center, lidar2world)
                size = extent * 2
                if 'matrix' in npc.keys():
                    world2vehicle = left2right @ np.array(npc['matrix']) @ left2right
                    vehicle2lidar = world2lidar @ np.linalg.inv(world2vehicle)
                    yaw_local = np.arctan2(vehicle2lidar[1,0], vehicle2lidar[0,0])

                yaw_local_in_lidar_box = -yaw_local - np.pi / 2
                while yaw_local < -np.pi:
                    yaw_local += 2*np.pi
                while yaw_local > np.pi:
                    yaw_local -= 2*np.pi
                if 'speed' in npc.keys():
                    if 'car' in npc['class']:  # only vehicles have correct speed
                        speed = npc['speed']
                    else:
                        if npc['id'] in last_position_dict.keys():  #calculate speed for other object
                            speed = np.linalg.norm((center-last_position_dict[npc['id']])[0:2]) * 10
                        else:
                            speed = 0
                else:
                    speed = 0


                if (not is_ego_car) and (abs(speed) > MAX_GT_VELOCITY):
                    continue
                if 'num_points' in npc.keys():
                    num_points = npc['num_points']
                else:
                    num_points = -1
                # handle static vehicles
                if not is_ego_car:
                    npc_type = npc['type_id']
                else:
                    npc_type = 'vehicle.lincoln.mkz_2020'
                if npc_type == 'static.prop.mesh':
                    if 'ParkedVehicles' in npc['mesh_path']:
                        npc_type = 'vehicle.' + npc['mesh_path'].split('/')[-2]
                        size = size[[1, 0, 2]]
                        extent = extent[[1, 0, 2]]

                npc2world = np.linalg.inv(world2vehicle)
                speed_x = speed * np.cos(yaw_local)
                speed_y = speed * np.sin(yaw_local)

                ###fliter_bounding_boxes###
                if not is_ego_car:
                    if FILTER_INVISINLE:
                        valid = False
                        box2lidar = np.eye(4)
                        box2lidar[0:3,0:3] = Quaternion(axis=[0, 0, 1], radians=yaw_local).rotation_matrix
                        box2lidar[0:3,3] = local_center
                        lidar2box = np.linalg.inv(box2lidar)
                        raw_verts = calculate_cube_vertices(local_center,extent)
                        verts = []
                        for raw_vert in raw_verts:
                            tmp = np.dot(lidar2box, [raw_vert[0], raw_vert[1], raw_vert[2],1])
                            tmp[0:3] += local_center
                            verts.append(tmp.tolist()[:-1])
                        for cam in cameras:
                            lidar2cam = np.linalg.inv(frame_data['sensors'][cam]['cam2ego']) @ sensor_infos['LIDAR_TOP']['lidar2ego']
                            test_points = []
                            test_depth = []
                            for vert in verts:
                                point, depth = get_image_point(vert, frame_data['sensors'][cam]['intrinsic'], lidar2cam)
                                if depth > 0:
                                    test_points.append(point)
                                    test_depth.append(depth)
                            depth_map = cam_gray_depth[cam]
                            num_visible_vertices, num_invisible_vertices, num_vertices_outside_camera, colored_points = (
                                calculate_occlusion_stats(
                                    np.array(test_points), np.array(test_depth), depth_map,
                                    max_render_depth=MAX_DISTANCE,
                                    **({} if legacy_visibility else {'canvas_shape': depth_map.shape[:2]}))
                            )
                            if num_visible_vertices>NUM_VISIBLE_SHRESHOLD and num_vertices_outside_camera<NUM_OUTPOINT_SHRESHOLD:
                                valid = True
                                break
                    else:
                        valid = True
                    if valid:
                        npc2world_list.append(npc2world)
                        num_points_list.append(num_points)
                        gt_boxes.append(np.concatenate([local_center,size,np.array([yaw_local_in_lidar_box,speed_x,speed_y])]))
                        gt_names.append(npc_type)
                        gt_ids.append(int(npc['id']))
                        fused_gt_ids.append(int(npc['id']))
                        fused_gt_boxes.append(np.concatenate([local_center,size,np.array([yaw_local_in_lidar_box,speed_x,speed_y])]))
                        fused_gt_names.append(npc_type)
                        fused_npc2world_list.append(npc2world)

                # handling roadside gt_boxes
                # 1. distance filtering

                rs_pos = rs_calib['camera']['location']
                rs_pos = [rs_pos[0], -rs_pos[1], rs_pos[2]]
                if 'matrix' in npc.keys():
                    npc_pos = [
                        npc['matrix'][0][3],
                        -npc['matrix'][1][3],
                        npc['matrix'][2][3]
                    ]
                dist_to_rs = math.sqrt((npc_pos[0] - rs_pos[0])**2 + (npc_pos[1] - rs_pos[1])**2 + (npc_pos[2] - rs_pos[2])**2)
                if dist_to_rs > MAX_DISTANCE:
                    continue

                # 2. filtering bounding_boxes
                rs_world2cam = left2right @ rs_calib['camera']['matrix'] @ left2right
                rs_cam2world = np.linalg.inv(rs_world2cam)
                rs_local_center = apply_trans(center, rs_cam2world)
                if 'matrix' in npc.keys():
                    world2vehicle = left2right @ np.array(npc['matrix']) @ left2right
                    vehicle2roadside = rs_world2cam @ np.linalg.inv(world2vehicle)
                    yaw_roadside = np.arctan2(vehicle2roadside[1,0], vehicle2roadside[0,0])
                yaw_local_in_roadside_box = -yaw_roadside - np.pi / 2
                while yaw_roadside < -np.pi:
                    yaw_roadside += 2*np.pi
                while yaw_roadside > np.pi:
                    yaw_roadside -= 2*np.pi
                speed_rs_x = speed * np.cos(yaw_roadside)
                speed_rs_y = speed * np.sin(yaw_roadside)
                if 'rs_num_points' in npc.keys():
                    roadside_num_points = npc['rs_num_points']
                else:
                    roadside_num_points = -1

                if FILTER_INVISINLE:
                    rs_valid = False
                    box2roadside = np.eye(4)
                    box2roadside[0:3,0:3] = Quaternion(axis=[0, 0, 1], radians=yaw_roadside).rotation_matrix
                    box2roadside[0:3,3] = rs_local_center
                    roadside2box = np.linalg.inv(box2roadside)
                    rs_raw_verts = calculate_cube_vertices(rs_local_center,extent)
                    rs_verts = []
                    for rs_raw_vert in rs_raw_verts:
                        tmp = np.dot(roadside2box, [rs_raw_vert[0], rs_raw_vert[1], rs_raw_vert[2], 1])
                        tmp[0:3] += rs_local_center
                        rs_verts.append(tmp.tolist()[:-1])
                    rs_lidar2cam = np.array([
                        [ 0.0, -1.0,  0.0,  0.0],
                        [ 0.0,  0.0,  1.0,  0.0],
                        [ 1.0,  0.0,  0.0,  0.0],
                        [ 0.0,  0.0,  0.0,  1.0]
                    ])
                    rs_test_points = []
                    rs_test_depth = []
                    for vert in rs_verts:
                        point, depth = get_image_point(vert, frame_data['rs_cam_intrinsic'], rs_lidar2cam)
                        if depth > 0:
                            rs_test_points.append(point)
                            rs_test_depth.append(depth)
                    rs_num_visible_vertices, rs_num_invisible_vertices, rs_num_vertices_outside_camera, rs_colored_points = (
                        calculate_occlusion_stats(
                            np.array(rs_test_points), np.array(rs_test_depth), rs_cam_gray_depth,
                            max_render_depth=MAX_DISTANCE,
                            **({} if legacy_visibility else {'canvas_shape': rs_cam_gray_depth.shape[:2]}))
                    )
                    if rs_num_visible_vertices>NUM_VISIBLE_SHRESHOLD and rs_num_vertices_outside_camera<NUM_OUTPOINT_SHRESHOLD:
                        rs_valid = True
                else:
                    rs_valid = True
                if rs_valid:
                    rs_npc2world_list.append(npc2world)
                    rs_num_points_list.append(roadside_num_points)
                    rs_gt_boxes.append(np.concatenate([rs_local_center,size,np.array([yaw_local_in_roadside_box,speed_rs_x,speed_rs_y])]))
                    rs_gt_names.append(npc_type)
                    rs_gt_ids.append(int(npc['id']))

                if not is_ego_car:
                    if rs_valid and (not valid):
                        fused_gt_ids.append(int(npc['id']))
                        fused_gt_boxes.append(np.concatenate([local_center,size,np.array([yaw_local_in_lidar_box,speed_x,speed_y])]))
                        fused_gt_names.append(npc_type)
                        fused_npc2world_list.append(npc2world)

            last_position_dict = position_dict.copy()
            if len(gt_boxes) != 0:
                gt_ids = np.array(gt_ids)
                gt_names = np.array(gt_names)
                num_points_list = np.array(num_points_list)
                gt_boxes = np.stack(gt_boxes)
                npc2world = np.stack(npc2world_list)
                frame_data['gt_ids'] = gt_ids
                frame_data['gt_boxes'] = gt_boxes
                frame_data['gt_names'] = gt_names
                frame_data['num_points'] = num_points_list
                frame_data['npc2world'] = npc2world
            else:
                frame_data['gt_ids'] = np.array([], dtype=np.int64)
                frame_data['gt_boxes'] = np.zeros((0, 9), dtype=np.float32)
                frame_data['gt_names'] = np.array([], dtype=str)
                frame_data['num_points'] = np.array([], dtype=np.int64)
                frame_data['npc2world'] = np.zeros((0, 4, 4), dtype=np.float32)

            if len(rs_gt_boxes) != 0:
                rs_gt_ids = np.array(rs_gt_ids)
                rs_gt_names = np.array(rs_gt_names)
                rs_num_points_list = np.array(rs_num_points_list)
                rs_gt_boxes = np.stack(rs_gt_boxes)
                rs_npc2world = np.stack(rs_npc2world_list)
                frame_data['rs_gt_ids'] = rs_gt_ids
                frame_data['rs_gt_boxes'] = rs_gt_boxes
                frame_data['rs_gt_names'] = rs_gt_names
                frame_data['rs_num_points'] = rs_num_points_list
                frame_data['rs_npc2world'] = rs_npc2world
            else:
                frame_data['rs_gt_ids'] = np.array([], dtype=np.int64)
                frame_data['rs_gt_boxes'] = np.zeros((0, 9), dtype=np.float32)
                frame_data['rs_gt_names'] = np.array([], dtype=str)
                frame_data['rs_num_points'] = np.array([], dtype=np.int64)
                frame_data['rs_npc2world'] = np.zeros((0, 4, 4), dtype=np.float32)

            if len(fused_gt_boxes) != 0:
                fused_gt_ids = np.array(fused_gt_ids)
                fused_gt_names = np.array(fused_gt_names)
                fused_gt_boxes = np.stack(fused_gt_boxes)
                fused_npc2world = np.stack(fused_npc2world_list)
                frame_data['fused_gt_ids'] = fused_gt_ids
                frame_data['fused_gt_boxes'] = fused_gt_boxes
                frame_data['fused_gt_names'] = fused_gt_names
                frame_data['fused_npc2world'] = fused_npc2world
            else:
                frame_data['fused_gt_ids'] = np.array([], dtype=np.int64)
                frame_data['fused_gt_boxes'] = np.zeros((0, 9), dtype=np.float32)
                frame_data['fused_gt_names'] = np.array([], dtype=str)
                frame_data['fused_npc2world'] = np.zeros((0, 4, 4), dtype=np.float32)

            final_data.append(frame_data)


    write_pickle(final_data, shard)

def write_pickle(value, target):
    temporary = target.with_suffix('.tmp')
    with temporary.open('wb') as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(target)

def generate_infos(routes, workers, split, out_dir, legacy_visibility=False):
    if not routes:
        raise ValueError(f'No routes selected for {split}')
    workers = min(workers, len(routes))
    with TemporaryDirectory(prefix='v2xbench-', dir=out_dir) as temporary:
        shards = [Path(temporary) / f'{i}.pkl' for i in range(workers)]
        if workers == 1:
            preprocess(routes, 0, shards[0], legacy_visibility)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                jobs = [pool.submit(preprocess, routes[i*len(routes)//workers:(i+1)*len(routes)//workers], i, shard, legacy_visibility)
                        for i, shard in enumerate(shards)]
                for job in jobs:
                    job.result()
        records = []
        for shard in shards:
            with shard.open('rb') as handle:
                records.extend(pickle.load(handle))
        if not records:
            raise ValueError(f'No valid frames for {split}')
        path = out_dir / f'V2Xbench_infos_{split}.pkl'
        write_pickle(records, path)
        print(f'{split}: {len(routes)} routes, {len(records)} frames -> {path}')

def main():
    parser = argparse.ArgumentParser(description='Build AURORA V2XBench frame and map indexes.')
    parser.add_argument('--data-root', type=Path, default=REPO / 'data/V2Xbench/data')
    parser.add_argument('--map-root', type=Path, default=REPO / 'data/V2Xbench/maps')
    parser.add_argument('--out-dir', type=Path, default=REPO / 'data/infos')
    parser.add_argument('--split-file', type=Path, default=REPO / 'data/splits/V2Xbench_base_train_val_split.json')
    parser.add_argument('--split', choices=['all', 'train', 'val', 'maps'], default='all')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--legacy-visibility', action='store_true',
                        help='Use the submission converter fixed image canvas instead of actual depth-map dimensions')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.split != 'maps':
        val_names = set(json.loads(args.split_file.read_text())['val'])
        candidates = sorted(p for p in args.data_root.glob('*/Town*_route*') if p.is_dir())
        by_name = {p.name: p for p in candidates}
        if len(by_name) != len(candidates):
            raise ValueError('Route basenames must be unique.')
        missing = val_names - by_name.keys()
        if missing:
            raise ValueError(f'Validation routes not found: {sorted(missing)}')
        for split_name in ('train', 'val'):
            if args.split in ('all', split_name):
                generate_infos([p for p in candidates if (p.name in val_names) == (split_name == 'val')],
                               args.workers, split_name, args.out_dir, args.legacy_visibility)
    if args.split in ('all', 'maps'):
        generate_map(args.map_root, args.out_dir)

if __name__ == '__main__':
    main()
