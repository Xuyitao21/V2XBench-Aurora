# Modified from Bench2Drive(https://github.com/Thinklab-SJTU/Bench2Drive)
# Copyright (c) Xiaomi, Inc. All rights reserved.


import copy
import numpy as np
import os
from os import path as osp
import torch
import random
import json, pickle
import tempfile
import cv2
import pyquaternion
from pyquaternion import Quaternion
import mmcv
from mmcv.datasets import DATASETS
from mmcv.utils import save_tensor
from mmcv.parallel import DataContainer as DC
from mmcv.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes
from mmcv.fileio.io import load, dump
from mmcv.utils import track_iter_progress, mkdir_or_exist
from mmcv.datasets.pipelines import to_tensor
from .custom_3d import Custom3DDataset
from .pipelines import Compose
from mmcv.datasets.map_utils.struct import LiDARInstanceLines
from shapely.geometry import LineString
from nuscenes.eval.common.utils import quaternion_yaw, Quaternion
from nuscenes.eval.common.utils import center_distance
import random
from nuscenes.utils.data_classes import Box as NuScenesBox
from mmcv.core.bbox.structures.nuscenes_box import CustomNuscenesBox
from shapely import affinity, ops
from shapely.geometry import LineString, box, MultiPolygon, MultiLineString
from nuscenes.map_expansion.map_api import NuScenesMap, NuScenesMapExplorer
from nuscenes.eval.detection.constants import DETECTION_NAMES
from mmcv.datasets.map_utils.mean_ap import eval_map
from mmcv.datasets.map_utils.mean_ap import format_res_gt_by_classes
from .nuscenes_styled_eval_utils import DetectionMetrics, EvalBoxes, DetectionBox,center_distance,accumulate,DetectionMetricDataList,calc_ap, calc_tp, quaternion_yaw
import math

@DATASETS.register_module(name='V2XbenchAURORADataset')
class V2XbenchAuroraDataset(Custom3DDataset):
    def __init__(self, queue_length=4, seq_mode=False, seq_split_num=1, overlap_test=False,with_velocity=True,sample_interval=5,name_mapping= None,eval_cfg = None, map_root =None,map_file=None,past_frames=2, future_frames=6,point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0] , roadside_point_cloud_range=None, polyline_points_num=20, roadside_fov_filter=True, roadside_fov_margin=0.0, *args, eval_mode=['lane', 'det'], **kwargs):
        self.eval_lane = kwargs.pop('eval_lane', True)
        self.det_eval_gt_mode = kwargs.pop('det_eval_gt_mode', None)
        self.seq_resample_cfg = kwargs.pop('seq_resample_cfg', None)
        super().__init__(*args, **kwargs)
        self.queue_length = queue_length
        self.overlap_test = overlap_test
        self.with_velocity = with_velocity
        self.roadside_fov_filter = roadside_fov_filter
        self.roadside_fov_margin = roadside_fov_margin
        self.NameMapping  = name_mapping
        self.eval_cfg  = eval_cfg
        self.sample_interval = sample_interval
        self.past_frames = past_frames
        self.future_frames = future_frames
        self.map_root = map_root
        self.map_file = map_file
        self.point_cloud_range = np.array(point_cloud_range)
        if roadside_point_cloud_range is None:
            roadside_point_cloud_range = point_cloud_range
        self.roadside_point_cloud_range = np.array(roadside_point_cloud_range)
        self.polyline_points_num = polyline_points_num
        self.map_element_class = {'Broken':0, 'Solid':1, 'SolidSolid':2,'Center':3,'TrafficLight':4,'StopSign':5}
        self.MAPCLASSES = list(self.map_element_class.keys())
        self.NUM_MAPCLASSES = len(self.MAPCLASSES)
        self.map_eval_use_same_gt_sample_num_flag = True
        self.map_ann_file = 'data/infos'
        self.eval_cfg  = eval_cfg
        self.eval_mode = eval_mode
        with open(self.map_file,'rb') as f:
            self.map_infos = pickle.load(f)
        if seq_mode:
            self.num_frame_losses = 1
            self.queue_length = 1
            self.seq_split_num = seq_split_num
            self.random_length = 0
            self._set_sequence_group_flag()
        self._build_pain_rep()

    def _build_pain_rep(self):
        n = len(self.data_infos)
        self.pain_rep = np.ones(n, dtype=np.int64)
        cfg = self.seq_resample_cfg
        if not cfg:
            return
        import json
        labels = json.load(open(cfg['labels']))
        factors = cfg.get('factors', {})
        folder_start = {}
        for i, info in enumerate(self.data_infos):
            f = info['folder']
            if f not in folder_start:
                folder_start[f] = i
        hit_frames = 0
        for i, info in enumerate(self.data_infos):
            f = info['folder']
            lab = labels.get(f)
            if lab is None:
                continue
            rel = i - folder_start[f]
            best = 1
            for cat, segs in lab.get('pain_frames', {}).items():
                fac = factors.get(cat, 1)
                if fac <= 1:
                    continue
                for s, e in segs:
                    if s <= rel < e:
                        best = max(best, fac)
                        break
            if best > 1:
                self.pain_rep[i] = best
                hit_frames += 1
        eff = int(self.pain_rep.sum())
        print(f"[seq_resample] pain frames={hit_frames}/{n} "
              f"({100*hit_frames/max(n,1):.1f}%), effective stream len "
              f"{eff} (x{eff/max(n,1):.2f}), factors={factors}")

    def _set_sequence_group_flag(self):
        res = []

        curr_sequence = 0
        curr_scene_token = self.data_infos[0]['folder']

        for idx in range(len(self.data_infos)):
            if idx != 0 and self.data_infos[idx]['folder'] != curr_scene_token:
                curr_sequence += 1
                curr_scene_token = self.data_infos[idx]['folder']
            res.append(curr_sequence)

        self.flag = np.array(res, dtype=np.int64)

        if self.seq_split_num != 1:
            if self.seq_split_num == 'all':
                self.flag = np.array(range(len(self.data_infos)), dtype=np.int64)
            else:
                bin_counts = np.bincount(self.flag)
                new_flags = []
                curr_new_flag = 0
                for curr_flag in range(len(bin_counts)):
                    curr_sequence_length = np.array(
                        list(range(0,
                                bin_counts[curr_flag],
                                math.ceil(bin_counts[curr_flag] / self.seq_split_num)))
                        + [bin_counts[curr_flag]])

                    for sub_seq_idx in (curr_sequence_length[1:] - curr_sequence_length[:-1]):
                        for _ in range(sub_seq_idx):
                            new_flags.append(curr_new_flag)
                        curr_new_flag += 1

                assert len(new_flags) == len(self.flag)
                assert len(np.bincount(new_flags)) == len(np.bincount(self.flag)) * self.seq_split_num
                self.flag = np.array(new_flags, dtype=np.int64)

    def invert_pose(self, pose):
        inv_pose = np.eye(4)
        inv_pose[:3, :3] = np.transpose(pose[:3, :3])
        inv_pose[:3, -1] = - inv_pose[:3, :3] @ pose[:3, -1]
        return inv_pose

    _RS_LIDAR2CAM = np.array([
        [0.0, -1.0,  0.0, 0.0],
        [0.0,  0.0, -1.0, 0.0],
        [1.0,  0.0,  0.0, 0.0],
        [0.0,  0.0,  0.0, 1.0],
    ], dtype=np.float64)

    def _roadside_fov_keep(self, info, boxes):
        n = len(boxes)
        if n == 0 or 'rs_cam_intrinsic' not in info or info['rs_cam_intrinsic'] is None:
            return np.ones(n, dtype=bool)
        K = np.asarray(info['rs_cam_intrinsic'], dtype=np.float64)
        intrinsic_pad = np.eye(4, dtype=np.float64)
        intrinsic_pad[:K.shape[0], :K.shape[1]] = K
        rs_lidar2img = intrinsic_pad @ self._RS_LIDAR2CAM
        cx, cy = float(K[0, 2]), float(K[1, 2])
        W, H = cx * 2.0, cy * 2.0
        m = float(self.roadside_fov_margin)

        centers = np.asarray(boxes, dtype=np.float64)[:, :3]
        homo = np.concatenate([centers, np.ones((n, 1))], axis=1)
        cam = (rs_lidar2img @ homo.T).T
        depth = cam[:, 2]
        safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
        u = cam[:, 0] / safe
        v = cam[:, 1] / safe
        keep = (depth > 0) & (u >= -m) & (u < W + m) & (v >= -m) & (v < H + m)
        return keep

    def prepare_train_data(self, index):
        queue = []
        index_list = list(range(index-self.queue_length*self.sample_interval, index,self.sample_interval))
        random.shuffle(index_list)
        index_list = sorted(index_list[1:])
        index_list.append(index)
        for i in index_list:
            i = max(0, i)
            input_dict = self.get_data_info(i)
            if input_dict is None:
                return None
            self.pre_pipeline(input_dict)
            example = self.pipeline(input_dict)
            if example is None:
                return None
            gt_labels,gt_bboxes = self.get_map_info(index)
            example['map_gt_labels_3d'] = DC(gt_labels, cpu_only=False)
            example['map_gt_bboxes_3d'] = DC(gt_bboxes, cpu_only=True)

            rs_gt_labels, rs_gt_bboxes = self.get_rs_map_info(index)
            example['rs_map_gt_labels_3d'] = DC(rs_gt_labels, cpu_only=False)
            example['rs_map_gt_bboxes_3d'] = DC(rs_gt_bboxes, cpu_only=True)

            if self.filter_empty_gt and \
                    (example is None or ~(example['gt_labels_3d']._data != -1).any()):
                return None
            queue.append(example)

        return self.union2one(queue)


    def union2one(self, queue):
        imgs_list = [each['img'].data for each in queue]
        metas_map = {}
        for i, each in enumerate(queue):
            metas_map[i] = each['img_metas'].data

        queue[-1]['img'] = DC(torch.stack(imgs_list), cpu_only=False, stack=True)
        queue[-1]['img_metas'] = DC(metas_map, cpu_only=True)
        queue = queue[-1]
        return queue

    def get_data_info(self, index):
        info = self.data_infos[index]

        if 'gt_names' in info and info['gt_names'] is not None:
            for i in range(len(info['gt_names'])):
                if info['gt_names'][i] in self.NameMapping.keys():
                    info['gt_names'][i] = self.NameMapping[info['gt_names'][i]]
                elif 'walker' in info['gt_names'][i] or 'pedestrian' in info['gt_names'][i]:
                    info['gt_names'][i] = 'pedestrian'
                elif 'bike' in info['gt_names'][i] or 'cycle' in info['gt_names'][i] or 'motor' in info['gt_names'][i]:
                    info['gt_names'][i] = 'bicycle'
                elif 'truck' in info['gt_names'][i] or 'bus' in info['gt_names'][i]:
                    info['gt_names'][i] = 'truck'
                elif 'van' in info['gt_names'][i]:
                    info['gt_names'][i] = 'van'
                elif 'vehicle' in info['gt_names'][i]:
                    info['gt_names'][i] = 'car'

        if 'rs_gt_names' in info and info['rs_gt_names'] is not None:
            for i in range(len(info['rs_gt_names'])):
                if info['rs_gt_names'][i] in self.NameMapping.keys():
                    info['rs_gt_names'][i] = self.NameMapping[info['rs_gt_names'][i]]
                elif 'walker' in info['rs_gt_names'][i] or 'pedestrian' in info['rs_gt_names'][i]:
                    info['rs_gt_names'][i] = 'pedestrian'
                elif 'bike' in info['rs_gt_names'][i] or 'cycle' in info['rs_gt_names'][i] or 'motor' in info['rs_gt_names'][i]:
                    info['rs_gt_names'][i] = 'bicycle'
                elif 'truck' in info['rs_gt_names'][i] or 'bus' in info['rs_gt_names'][i]:
                    info['rs_gt_names'][i] = 'truck'
                elif 'van' in info['rs_gt_names'][i]:
                    info['rs_gt_names'][i] = 'van'
                elif 'vehicle' in info['rs_gt_names'][i]:
                    info['rs_gt_names'][i] = 'car'

        if 'fused_gt_names' in info and info['fused_gt_names'] is not None:
            for i in range(len(info['fused_gt_names'])):
                if info['fused_gt_names'][i] in self.NameMapping.keys():
                    info['fused_gt_names'][i] = self.NameMapping[info['fused_gt_names'][i]]
                elif 'walker' in info['fused_gt_names'][i] or 'pedestrian' in info['fused_gt_names'][i]:
                    info['fused_gt_names'][i] = 'pedestrian'
                elif 'bike' in info['fused_gt_names'][i] or 'cycle' in info['fused_gt_names'][i] or 'motor' in info['fused_gt_names'][i]:
                    info['fused_gt_names'][i] = 'bicycle'
                elif 'truck' in info['fused_gt_names'][i] or 'bus' in info['fused_gt_names'][i]:
                    info['fused_gt_names'][i] = 'truck'
                elif 'van' in info['fused_gt_names'][i]:
                    info['fused_gt_names'][i] = 'van'
                elif 'vehicle' in info['fused_gt_names'][i]:
                    info['fused_gt_names'][i] = 'car'

        ego2global = np.linalg.inv(info['sensors']['LIDAR_TOP']['world2lidar'])
        ego_pose = ego2global

        ego_pose_inv = invert_matrix_egopose_numpy(ego_pose)

        input_dict = dict(
            folder=info['folder'],
            scene_token=info['folder'],
            sample_idx='{}_{}'.format(info['folder'], info['frame_idx']),
            frame_idx=info['frame_idx'],
            ego_yaw=np.nan_to_num(info['ego_yaw'],nan=np.pi/2),
            ego_translation=info['ego_translation'],
            sensors=info['sensors'],
            ego_pose=ego_pose,
            ego_pose_inv = ego_pose_inv,
            world2lidar=info['sensors']['LIDAR_TOP']['world2lidar'],
            lidar2ego=info['sensors']['LIDAR_TOP']['lidar2ego'],
            gt_ids=info.get('gt_ids', np.array([])),
            gt_boxes=info.get('gt_boxes', []),
            gt_names=info.get('gt_names', []),
            rs_gt_ids=info.get('rs_gt_ids', np.array([])),
            rs_gt_boxes=info.get('rs_gt_boxes', []),
            rs_gt_names=info.get('rs_gt_names', []),
            fused_gt_ids=info.get('fused_gt_ids', np.array([])),
            fused_gt_boxes=info.get('fused_gt_boxes', []),
            fused_gt_names=info.get('fused_gt_names', []),
            ego_vel = info['ego_vel'],
            ego_accel = info['ego_accel'],
            ego_rotation_rate = info['ego_rotation_rate'],
            npc2world=info['npc2world'],
            timestamp=info['frame_idx']/10
        )

        pts_path = info.get('pts_path', info['sensors']['LIDAR_TOP'].get('data_path'))
        if pts_path:
            input_dict.update(dict(
                pts_filename=osp.join(self.data_root, pts_path),
                pts_path=pts_path,
                pts_dim=info.get('pts_dim', 5),
                sweeps=info.get('sweeps', [])))

        rs_pts_path = info.get('rs_pts_path')
        if rs_pts_path:
            input_dict.update(dict(
                rs_pts_filename=osp.join(self.data_root, rs_pts_path),
                roadside_pts_filename=osp.join(self.data_root, rs_pts_path),
                rs_pts_path=rs_pts_path,
                rs_pts_dim=info.get('rs_pts_dim', 5)))

        if self.modality['use_camera']:
            image_paths = []
            lidar2img_rts = []
            lidar2cam_rts = []
            cam_intrinsics = []
            lidar2ego = info['sensors']['LIDAR_TOP']['lidar2ego']
            lidar2global =  self.invert_pose(info['sensors']['LIDAR_TOP']['world2lidar'])
            for sensor_type, cam_info in info['sensors'].items():
                if not 'camera' in sensor_type:
                    continue
                image_paths.append(osp.join(self.data_root,cam_info['data_path']))
                cam2ego = cam_info['cam2ego']
                intrinsic = cam_info['intrinsic']
                intrinsic_pad = np.eye(4)
                intrinsic_pad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                lidar2cam = self.invert_pose(cam2ego) @ lidar2ego
                lidar2img = intrinsic_pad @ lidar2cam
                lidar2img_rts.append(lidar2img)
                cam_intrinsics.append(intrinsic_pad)
                lidar2cam_rts.append(lidar2cam)

            input_dict.update(
                dict(
                    img_filename=image_paths,
                    lidar2img=lidar2img_rts,
                    cam_intrinsic=cam_intrinsics,
                    lidar2cam = lidar2cam_rts,
                    l2g_r_mat=lidar2global[0:3,0:3],
                    l2g_t=lidar2global[0:3,3]

                ))

        if 'rs_cam_intrinsic' in info:
            rs_img_path = osp.join(self.data_root, info.get('rs_cam_datapath', ''))

            rs_intrinsic = info['rs_cam_intrinsic']
            rs_intrinsic_pad = np.eye(4)
            rs_intrinsic_pad[:rs_intrinsic.shape[0], :rs_intrinsic.shape[1]] = rs_intrinsic

            rs_lidar2cam = np.array([
                [ 0.0, -1.0,  0.0, 0.0],
                [ 0.0,  0.0, -1.0, 0.0],
                [ 1.0,  0.0,  0.0, 0.0],
                [ 0.0,  0.0,  0.0, 1.0],
            ], dtype=np.float64)
            rs_lidar2img = rs_intrinsic_pad @ rs_lidar2cam

            rs_cam2ego = info['rs_cam2ego']
            roadside2ego = np.asarray(rs_cam2ego, dtype=np.float64) @ rs_lidar2cam

            input_dict.update(dict(
                roadside_img_filename=[rs_img_path],
                roadside_cam_intrinsic=[rs_intrinsic_pad],
                roadside_lidar2img=[rs_lidar2img],
                roadside2ego=[roadside2ego],
                rs_world2cam=[info['rs_world2cam']]
            ))
        else:
            input_dict.update(dict(
                roadside_img_filename=[],
                roadside_cam_intrinsic=[],
                roadside_lidar2img=[],
                roadside2ego=[],
                rs_world2cam=[]
            ))

        annos = self.get_ann_info(index)
        input_dict['ann_info'] = annos
        yaw = input_dict['ego_yaw']
        rotation = list(Quaternion(axis=[0, 0, 1], radians=yaw))

        if yaw < 0:
            yaw += 2*np.pi
        yaw_in_degree = yaw / np.pi * 180

        can_bus = np.zeros(18)
        can_bus[:3] = input_dict['ego_translation']
        can_bus[3:7] = rotation
        can_bus[7:10] = input_dict['ego_vel']
        can_bus[10:13] = input_dict['ego_accel']
        can_bus[13:16] = input_dict['ego_rotation_rate']
        can_bus[16] = yaw
        can_bus[17] = yaw_in_degree
        input_dict['can_bus'] = can_bus
        ego_lcf_feat = np.zeros(9)
        ego_lcf_feat[0:2] = input_dict['ego_translation'][0:2]
        ego_lcf_feat[2:4] = input_dict['ego_accel'][2:4]
        ego_lcf_feat[4] = input_dict['ego_rotation_rate'][-1]
        ego_lcf_feat[5] = info['ego_size'][1]
        ego_lcf_feat[6] = info['ego_size'][0]
        ego_lcf_feat[7] = np.sqrt(input_dict['ego_translation'][0]**2+input_dict['ego_translation'][1]**2)
        ego_lcf_feat[8] = info['steer']
        ego_his_trajs, ego_fut_trajs, ego_fut_masks, command, command_nohot = self.get_ego_trajs(index,self.sample_interval,self.past_frames,self.future_frames)
        input_dict['ego_his_trajs'] = ego_his_trajs
        input_dict['ego_fut_trajs'] = ego_fut_trajs
        input_dict['ego_fut_masks'] = ego_fut_masks
        input_dict['ego_fut_cmd'] = command
        input_dict['command'] = command_nohot
        input_dict['ego_lcf_feat'] = ego_lcf_feat
        input_dict['fut_valid_flag'] = (ego_fut_masks==1).all()

        return input_dict

    def _rebuilt_world2ego(self, ann_info):
        return np.linalg.inv(np.asarray(ann_info['world2ego'], dtype=np.float64))

    def _rebuilt_world2rs(self, ann_info):
        S = np.array([[0, 0, 1, 0],
                      [1, 0, 0, 0],
                      [0, -1, 0, 0],
                      [0, 0, 0, 1]], dtype=np.float64)
        L = np.eye(4)
        L[1, 1] = -1.0
        stored = np.asarray(ann_info['rs_world2cam'], dtype=np.float64)
        return np.linalg.inv(L @ S @ stored)

    def get_map_info(self, index):

        gt_masks = []
        gt_labels = []
        gt_bboxes = []

        ann_info = self.data_infos[index]
        town_name = ann_info['town_name']
        map_info = self.map_infos[town_name]
        lane_points = map_info['lane_points']
        lane_sample_points = map_info['lane_sample_points']
        lane_types = map_info['lane_types']
        trigger_volumes_points = map_info['trigger_volumes_points']
        trigger_volumes_sample_points = map_info['trigger_volumes_sample_points']
        trigger_volumes_types = map_info['trigger_volumes_types']
        world2lidar = self._rebuilt_world2ego(ann_info)
        ego_xy = np.linalg.inv(world2lidar)[0:2,3]
        max_distance = 50
        chosed_idx = []

        for idx in range(len(lane_sample_points)):
            single_sample_points = lane_sample_points[idx]
            distance = np.linalg.norm((single_sample_points[:,0:2]-ego_xy),axis=-1)
            if np.min(distance) < max_distance:
                chosed_idx.append(idx)

        polylines = []

        for idx in chosed_idx:
            if not lane_types[idx] in self.map_element_class.keys():
                continue
            points = lane_points[idx]
            points = np.concatenate([points,np.ones((points.shape[0],1))],axis=-1)
            points_in_lidar = (world2lidar @ points.T).T
            mask = (points_in_lidar[:,0]>self.point_cloud_range[0]) & (points_in_lidar[:,0]<self.point_cloud_range[3]) & (points_in_lidar[:,1]>self.point_cloud_range[1]) & (points_in_lidar[:,1]<self.point_cloud_range[4])
            points_in_lidar_range = points_in_lidar[mask,0:2]
            if len(points_in_lidar_range) > 1:
                polylines.append(LineString(points_in_lidar_range))
                gt_label =  self.map_element_class[lane_types[idx]]
                gt_labels.append(gt_label)

        for idx in range(len(trigger_volumes_points)):
            if not trigger_volumes_types[idx] in self.map_element_class.keys():
                continue
            points = trigger_volumes_points[idx]
            points = np.concatenate([points,np.ones((points.shape[0],1))],axis=-1)
            points_in_lidar = (world2lidar @ points.T).T
            mask = (points_in_lidar[:,0]>self.point_cloud_range[0]) & (points_in_lidar[:,0]<self.point_cloud_range[3]) & (points_in_lidar[:,1]>self.point_cloud_range[1]) & (points_in_lidar[:,1]<self.point_cloud_range[4])
            points_in_lidar_range = points_in_lidar[mask,0:2]
            if mask.all():
                polylines.append(LineString(np.concatenate((points_in_lidar_range,points_in_lidar_range[0:1]),axis=0)))
                gt_label = self.map_element_class[trigger_volumes_types[idx]]
                gt_labels.append(gt_label)

        polylines, gt_labels = dedup_lane_polylines(polylines, gt_labels)
        gt_labels = torch.tensor(gt_labels)
        gt_bboxes = LiDARInstanceLines(polylines,fixed_num=self.polyline_points_num,patch_size=(self.point_cloud_range[4]-self.point_cloud_range[1],self.point_cloud_range[3]-self.point_cloud_range[0]))
        return gt_labels, gt_bboxes

    def get_rs_map_info(self, index):
        gt_masks = []
        gt_labels = []
        gt_bboxes = []

        ann_info = self.data_infos[index]

        town_name = ann_info['town_name']
        map_info = self.map_infos[town_name]
        lane_points = map_info['lane_points']
        lane_sample_points = map_info['lane_sample_points']
        lane_types = map_info['lane_types']
        trigger_volumes_points = map_info['trigger_volumes_points']
        trigger_volumes_sample_points = map_info['trigger_volumes_sample_points']
        trigger_volumes_types = map_info['trigger_volumes_types']

        world2rs = self._rebuilt_world2rs(ann_info)
        rs_xy = np.linalg.inv(world2rs)[0:2, 3]
        max_distance = 50
        chosed_idx = []

        for idx in range(len(lane_sample_points)):
            single_sample_points = lane_sample_points[idx]
            distance = np.linalg.norm((single_sample_points[:, 0:2] - rs_xy), axis=-1)
            if np.min(distance) < max_distance:
                chosed_idx.append(idx)

        polylines = []

        for idx in chosed_idx:
            if not lane_types[idx] in self.map_element_class.keys():
                continue
            points = lane_points[idx]
            points = np.concatenate([points, np.ones((points.shape[0], 1))], axis=-1)

            points_in_rs = (world2rs @ points.T).T
            rs_pc_range = self.roadside_point_cloud_range
            mask = (points_in_rs[:, 0] > rs_pc_range[0]) & (points_in_rs[:, 0] < rs_pc_range[3]) & (points_in_rs[:, 1] > rs_pc_range[1]) & (points_in_rs[:, 1] < rs_pc_range[4])
            points_in_rs_range = points_in_rs[mask, 0:2]
            if len(points_in_rs_range) > 1:
                polylines.append(LineString(points_in_rs_range))
                gt_label = self.map_element_class[lane_types[idx]]
                gt_labels.append(gt_label)

        for idx in range(len(trigger_volumes_points)):
            if not trigger_volumes_types[idx] in self.map_element_class.keys():
                continue
            points = trigger_volumes_points[idx]
            points = np.concatenate([points, np.ones((points.shape[0], 1))], axis=-1)

            points_in_rs = (world2rs @ points.T).T
            rs_pc_range = self.roadside_point_cloud_range
            mask = (points_in_rs[:, 0] > rs_pc_range[0]) & (points_in_rs[:, 0] < rs_pc_range[3]) & (points_in_rs[:, 1] > rs_pc_range[1]) & (points_in_rs[:, 1] < rs_pc_range[4])
            points_in_rs_range = points_in_rs[mask, 0:2]
            if mask.all():
                polylines.append(LineString(np.concatenate((points_in_rs_range, points_in_rs_range[0:1]), axis=0)))
                gt_label = self.map_element_class[trigger_volumes_types[idx]]
                gt_labels.append(gt_label)

        polylines, gt_labels = dedup_lane_polylines(polylines, gt_labels)
        gt_labels = torch.tensor(gt_labels, dtype=torch.long)
        rs_pc_range = self.roadside_point_cloud_range
        patch_x = 2.0 * max(abs(rs_pc_range[0]), abs(rs_pc_range[3]))
        patch_y = 2.0 * max(abs(rs_pc_range[1]), abs(rs_pc_range[4]))
        gt_bboxes = LiDARInstanceLines(polylines, fixed_num=self.polyline_points_num, patch_size=(patch_y, patch_x))
        return gt_labels, gt_bboxes

    def _fix_velocity_dir(self, prefix, index, raw_boxes, raw_ids):
        if len(raw_boxes) == 0 or raw_boxes.shape[1] < 9:
            return raw_boxes
        info = self.data_infos[index]
        n2w_key = {'': 'npc2world', 'rs_': 'rs_npc2world',
                   'fused_': 'fused_npc2world'}[prefix]
        ids_key = f'{prefix}gt_ids'
        cur_n2w = info.get(n2w_key, None)
        if cur_n2w is None or len(cur_n2w) != len(raw_boxes):
            return raw_boxes
        if prefix == 'rs_':
            w2cur = self._rebuilt_world2rs(info)
        else:
            w2cur = np.linalg.inv(np.asarray(info['world2ego'], dtype=np.float64))
        Rwc = w2cur[:2, :2]
        sr = self.sample_interval
        cand = []
        if index + sr < len(self.data_infos):
            cand.append((index + sr, +1.0))
        if index - sr >= 0:
            cand.append((index - sr, -1.0))
        boxes = raw_boxes.copy()
        for bi in range(len(boxes)):
            spd = float(np.hypot(boxes[bi, 7], boxes[bi, 8]))
            if spd < 0.2:
                continue
            cur_w = np.linalg.inv(np.asarray(cur_n2w[bi], dtype=np.float64))[0:2, 3]
            disp_world = None
            for adj_idx, sign in cand:
                adj = self.data_infos[adj_idx]
                if adj['folder'] != info['folder']:
                    continue
                adj_ids = np.asarray(adj.get(ids_key, np.array([])))
                m = np.where(adj_ids == raw_ids[bi])[0]
                if len(m) == 0:
                    continue
                adj_n2w = adj.get(n2w_key, None)
                if adj_n2w is None or m[0] >= len(adj_n2w):
                    continue
                adj_w = np.linalg.inv(np.asarray(adj_n2w[m[0]], dtype=np.float64))[0:2, 3]
                d = (adj_w - cur_w) * sign
                if np.linalg.norm(d) > 0.05:
                    disp_world = d
                    break
            if disp_world is None:
                continue
            v_cur = Rwc @ disp_world
            nv = np.linalg.norm(v_cur)
            if nv < 1e-6:
                continue
            boxes[bi, 7:9] = (v_cur / nv) * spd
        return boxes

    def get_ann_info(self, index):
        info = self.data_infos[index]
        anns_results = dict()

        def process_gt(prefix=''):
            boxes_key = f'{prefix}gt_boxes'
            names_key = f'{prefix}gt_names'
            ids_key = f'{prefix}gt_ids'
            pts_key = f'{prefix}num_points'

            if boxes_key not in info:
                print(f"\nwarning:{prefix} Index: {index}, scene: {info.get('folder')}, frame: {info.get('frame_idx')}\n")
                return None

            raw_boxes = info[boxes_key]
            raw_names = info[names_key]
            raw_ids = info[ids_key]

            if self.with_velocity:
                raw_boxes = self._fix_velocity_dir(prefix, index, np.asarray(raw_boxes), np.asarray(raw_ids))

            mapped_names = []
            for name in raw_names:
                if name in self.NameMapping.keys():
                    mapped_names.append(self.NameMapping[name])
                elif 'walker' in name or 'pedestrian' in name:
                    mapped_names.append('pedestrian')
                elif 'bike' in name or 'cycle' in name or 'motor' in name:
                    mapped_names.append('bicycle')
                elif 'truck' in name or 'bus' in name:
                    mapped_names.append('truck')
                elif 'van' in name:
                    mapped_names.append('van')
                elif 'vehicle' in name:
                    mapped_names.append('car')
                else:
                    mapped_names.append(name)
            mapped_names = np.array(mapped_names)

            if prefix == '' and pts_key in info \
                    and info[pts_key] is not None \
                    and len(info[pts_key]) == len(raw_boxes):
                mask = (np.asarray(info[pts_key]) != 0)
            else:
                mask = np.ones(len(raw_boxes), dtype=bool)

            if prefix == 'rs_' and getattr(self, 'roadside_fov_filter', False):
                fov_keep = self._roadside_fov_keep(info, np.asarray(raw_boxes))
                if len(fov_keep) == len(mask):
                    mask = mask & fov_keep

            filtered_boxes = raw_boxes[mask]
            filtered_names = mapped_names[mask]
            filtered_ids = raw_ids[mask]

            labels = []
            for cat in filtered_names:
                if cat in self.CLASSES:
                    labels.append(self.CLASSES.index(cat))
                else:
                    labels.append(-1)
            labels = np.array(labels)

            if not self.with_velocity:
                filtered_boxes = filtered_boxes[:, 0:7]

            if len(filtered_boxes) > 0:
                boxes_3d = LiDARInstance3DBoxes(
                    filtered_boxes,
                    box_dim=filtered_boxes.shape[-1],
                    origin=(0.5, 0.5, 0.5)).convert_to(self.box_mode_3d)
            else:
                empty_dim = 9 if self.with_velocity else 7
                boxes_3d = LiDARInstance3DBoxes(
                    np.zeros((0, empty_dim)),
                    box_dim=empty_dim,
                    origin=(0.5, 0.5, 0.5)).convert_to(self.box_mode_3d)

            return boxes_3d, labels, filtered_names, filtered_ids, mask

        ego_res = process_gt(prefix='')
        if ego_res is not None:
            gt_bboxes_3d, gt_labels_3d, gt_names_3d, gt_inds, ego_mask = ego_res
            anns_results['gt_bboxes_3d'] = gt_bboxes_3d
            anns_results['gt_labels_3d'] = gt_labels_3d
            anns_results['gt_names'] = gt_names_3d
            anns_results['gt_ids'] = gt_inds
            attr_labels = self.get_box_attr_labels(index, self.sample_interval, self.future_frames)
            anns_results['attr_labels'] = attr_labels[ego_mask]

        rs_res = process_gt(prefix='rs_')
        if rs_res is not None:
            rs_gt_bboxes_3d, rs_gt_labels_3d, rs_gt_names_3d, rs_gt_inds, rs_mask = rs_res
            anns_results['rs_gt_bboxes_3d'] = rs_gt_bboxes_3d
            anns_results['rs_gt_labels_3d'] = rs_gt_labels_3d
            anns_results['rs_gt_names'] = rs_gt_names_3d
            anns_results['rs_gt_ids'] = rs_gt_inds
            rs_attr_labels = self.get_rs_box_attr_labels(index, self.sample_interval, self.future_frames)
            anns_results['rs_attr_labels'] = rs_attr_labels[rs_mask]

        fused_res = process_gt(prefix='fused_')
        if fused_res is not None:
            fused_gt_bboxes_3d, fused_gt_labels_3d, fused_gt_names_3d, fused_gt_inds, fused_mask = fused_res
            anns_results['fused_gt_bboxes_3d'] = fused_gt_bboxes_3d
            anns_results['fused_gt_labels_3d'] = fused_gt_labels_3d
            anns_results['fused_gt_names'] = fused_gt_names_3d
            anns_results['fused_gt_ids'] = fused_gt_inds
            fused_attr_labels = self.get_fused_box_attr_labels(index, self.sample_interval, self.future_frames)
            anns_results['fused_attr_labels'] = fused_attr_labels[fused_mask]

        return anns_results

    def __getitem__(self, idx):
        if self.test_mode:
            return self.prepare_test_data(idx)
        while True:
            data = self.prepare_train_data(idx)
            if data is None:
                idx = self._rand_another(idx)
                continue
            return data

    def get_ego_trajs(self,idx,sample_rate,past_frames,future_frames):
        adj_idx_list = range(idx-past_frames*sample_rate, idx+(future_frames+1)*sample_rate, sample_rate)
        cur_frame = self.data_infos[idx]
        full_adj_track = np.zeros((past_frames+future_frames+1, 2))
        full_adj_adj_mask = np.zeros(past_frames+future_frames+1)
        cur_world_xy = np.asarray(cur_frame['ego_translation'][:2], dtype=np.float64)
        cur_world2lidar = np.linalg.inv(np.asarray(cur_frame['sensors']['LIDAR_TOP']['world2lidar'], dtype=np.float64))
        cur_rot = cur_world2lidar[:2, :2]
        cur_frame_idx = cur_frame['frame_idx']
        max_step_dist = 30.0

        for j, adj_idx in enumerate(adj_idx_list):
            if adj_idx < 0 or adj_idx >= len(self.data_infos):
                continue
            adj_frame = self.data_infos[adj_idx]
            if adj_frame['folder'] != cur_frame['folder']:
                continue

            expected_frame_idx = cur_frame_idx + (j - past_frames) * sample_rate
            if adj_frame['frame_idx'] != expected_frame_idx:
                continue

            adj_world_xy = np.asarray(adj_frame['ego_translation'][:2], dtype=np.float64)
            xy = cur_rot @ (adj_world_xy - cur_world_xy)
            full_adj_track[j, 0:2] = xy
            full_adj_adj_mask[j] = 1

        full_adj_track[past_frames] = 0
        full_adj_adj_mask[past_frames] = 1
        offset_track = full_adj_track[1:] - full_adj_track[:-1]

        for j in range(past_frames-1, -1, -1):
            if full_adj_adj_mask[j] == 0:
                offset_track[j] = offset_track[j+1]
        for j in range(past_frames, past_frames+future_frames, 1):
            if full_adj_adj_mask[j+1] == 0 or np.linalg.norm(offset_track[j]) > max_step_dist:
                offset_track[j] = 0
                full_adj_adj_mask[j+1:] = 0
        command = self.command2hot(cur_frame['command_near'])
        command_nohot = self.command2nohot(cur_frame['command_near'])
        return offset_track[:past_frames].copy(), offset_track[past_frames:].copy(), full_adj_adj_mask[-future_frames:].copy(), command,command_nohot

    def command2hot(self,command,max_dim=6):
        if command < 0:
            command = 4
        command -= 1
        cmd_one_hot = np.zeros(max_dim)
        cmd_one_hot[command] = 1
        return cmd_one_hot

    def command2nohot(self,command,max_dim=6):
        if command < 0:
            command = 4
        command -= 1
        return command

    def get_box_attr_labels(self,idx,sample_rate,frames):

        adj_idx_list = range(idx,idx+(frames+1)*sample_rate,sample_rate)
        cur_frame = self.data_infos[idx]
        cur_box_names = cur_frame['gt_names']
        for i in range(len(cur_box_names)):
            if cur_box_names[i] in self.NameMapping.keys():
                cur_box_names[i] = self.NameMapping[cur_box_names[i]]
        cur_boxes = cur_frame['gt_boxes'].copy()
        box_ids = cur_frame['gt_ids']
        future_track = np.zeros((len(box_ids),frames+1,2))
        future_mask = np.zeros((len(box_ids),frames+1))
        future_yaw = np.zeros((len(box_ids),frames+1))
        gt_fut_goal = np.zeros((len(box_ids),1))
        agent_lcf_feat = np.zeros((len(box_ids),9))
        world2lidar_lidar_cur = np.linalg.inv(np.asarray(cur_frame['sensors']['LIDAR_TOP']['world2lidar'], dtype=np.float64))
        for i in range(len(box_ids)):
            agent_lcf_feat[i,0:2] = cur_boxes[i,0:2]
            agent_lcf_feat[i,2] = cur_boxes[i,6]
            agent_lcf_feat[i,3:5] = cur_boxes[i,7:]
            agent_lcf_feat[i,5:8] = cur_boxes[i,3:6]
            cur_box_name = cur_box_names[i]
            if cur_box_name in self.CLASSES:
                agent_lcf_feat[i, 8] = self.CLASSES.index(cur_box_name)
            else:
                agent_lcf_feat[i, 8] = -1

            box_id = box_ids[i]
            cur_box2lidar = world2lidar_lidar_cur @ np.linalg.inv(cur_frame['npc2world'][i])
            cur_xy = cur_box2lidar[0:2,3]
            for j in range(len(adj_idx_list)):
                adj_idx = adj_idx_list[j]
                if adj_idx <0 or adj_idx>=len(self.data_infos):
                    break
                adj_frame = self.data_infos[adj_idx]
                if adj_frame['folder'] != cur_frame ['folder']:
                    break


                adj_gt_ids = adj_frame.get('gt_ids', np.array([]))
                matched_indices = np.where(adj_gt_ids == box_id)[0]
                if len(matched_indices) == 0:
                    continue

                if len(matched_indices) > 1:
                    min_dist = float('inf')
                    best_idx = matched_indices[0]
                    for m_idx in matched_indices:
                        test_box2lidar = world2lidar_lidar_cur @ np.linalg.inv(adj_frame['npc2world'][m_idx])
                        test_xy = test_box2lidar[0:2, 3]
                        dist = np.linalg.norm(test_xy - cur_xy)
                        if dist < min_dist:
                            min_dist = dist
                            best_idx = m_idx
                    adj_idx = best_idx
                else:
                    adj_idx = matched_indices[0]

                adj_box2lidar = world2lidar_lidar_cur @ np.linalg.inv(adj_frame['npc2world'][adj_idx])
                adj_xy = adj_box2lidar[0:2,3]
                future_track[i,j,:] = adj_xy
                future_mask[i,j] = 1
                future_yaw[i,j] = np.arctan2(adj_box2lidar[1,0],adj_box2lidar[0,0])

            valid_indices = np.where(future_mask[i] == 1)[0]
            if len(valid_indices) > 0:
                last_valid_idx = valid_indices[-1]
                first_valid_idx = valid_indices[0]
                coord_diff = future_track[i, last_valid_idx] - future_track[i, first_valid_idx]
            else:
                coord_diff = np.array([0.0, 0.0])

            if np.abs(coord_diff).max() < 1.0:
                gt_fut_goal[i] = 9
            else:
                box_mot_yaw = np.arctan2(coord_diff[1], coord_diff[0]) + np.pi
                gt_fut_goal[i] = box_mot_yaw // (np.pi / 4)

        future_track_offset = future_track[:,1:,:] - future_track[:,:-1,:]
        future_mask_offset = future_mask[:,1:]
        future_track_offset[future_mask_offset==0] = 0
        future_yaw_offset = future_yaw[:,1:] - future_yaw[:,:-1]
        mask1 = np.where(future_yaw_offset>np.pi)
        mask2 = np.where(future_yaw_offset<-np.pi)
        future_yaw_offset[mask1] -=np.pi*2
        future_yaw_offset[mask2] +=np.pi*2
        attr_labels = np.concatenate([future_track_offset.reshape(-1,frames*2), future_mask_offset, gt_fut_goal, agent_lcf_feat, future_yaw_offset],axis=-1).astype(np.float32)
        return attr_labels.copy()

    def get_rs_box_attr_labels(self,idx,sample_rate,frames):

        adj_idx_list = range(idx,idx+(frames+1)*sample_rate,sample_rate)
        cur_frame = self.data_infos[idx]
        cur_box_names = cur_frame['rs_gt_names']
        for i in range(len(cur_box_names)):
            if cur_box_names[i] in self.NameMapping.keys():
                cur_box_names[i] = self.NameMapping[cur_box_names[i]]
        cur_boxes = cur_frame['rs_gt_boxes'].copy()
        box_ids = cur_frame['rs_gt_ids']
        future_track = np.zeros((len(box_ids),frames+1,2))
        future_mask = np.zeros((len(box_ids),frames+1))
        future_yaw = np.zeros((len(box_ids),frames+1))
        gt_fut_goal = np.zeros((len(box_ids),1))
        agent_lcf_feat = np.zeros((len(box_ids),9))
        world2road_lidar_cur = self._rebuilt_world2rs(cur_frame)
        for i in range(len(box_ids)):
            agent_lcf_feat[i,0:2] = cur_boxes[i,0:2]
            agent_lcf_feat[i,2] = cur_boxes[i,6]
            agent_lcf_feat[i,3:5] = cur_boxes[i,7:]
            agent_lcf_feat[i,5:8] = cur_boxes[i,3:6]
            cur_box_name = cur_box_names[i]
            if cur_box_name in self.CLASSES:
                agent_lcf_feat[i, 8] = self.CLASSES.index(cur_box_name)
            else:
                agent_lcf_feat[i, 8] = -1

            box_id = box_ids[i]
            cur_box2lidar = world2road_lidar_cur @ np.linalg.inv(cur_frame['rs_npc2world'][i])
            cur_xy = cur_box2lidar[0:2,3]
            for j in range(len(adj_idx_list)):
                adj_idx = adj_idx_list[j]
                if adj_idx <0 or adj_idx>=len(self.data_infos):
                    break
                adj_frame = self.data_infos[adj_idx]
                if adj_frame['folder'] != cur_frame ['folder']:
                    break


                adj_rs_ids = adj_frame.get('rs_gt_ids', np.array([]))
                matched_indices = np.where(adj_rs_ids == box_id)[0]
                if len(matched_indices) == 0:
                    continue

                if len(matched_indices) > 1:
                    min_dist = float('inf')
                    best_idx = matched_indices[0]
                    for m_idx in matched_indices:
                        test_box2lidar = world2road_lidar_cur @ np.linalg.inv(adj_frame['rs_npc2world'][m_idx])
                        test_xy = test_box2lidar[0:2, 3]
                        dist = np.linalg.norm(test_xy - cur_xy)
                        if dist < min_dist:
                            min_dist = dist
                            best_idx = m_idx
                    adj_idx = best_idx
                else:
                    adj_idx = matched_indices[0]

                adj_box2lidar = world2road_lidar_cur @ np.linalg.inv(adj_frame['rs_npc2world'][adj_idx])
                adj_xy = adj_box2lidar[0:2,3]
                future_track[i,j,:] = adj_xy
                future_mask[i,j] = 1
                future_yaw[i,j] = np.arctan2(adj_box2lidar[1,0],adj_box2lidar[0,0])

            valid_indices = np.where(future_mask[i] == 1)[0]
            if len(valid_indices) > 0:
                last_valid_idx = valid_indices[-1]
                first_valid_idx = valid_indices[0]
                coord_diff = future_track[i, last_valid_idx] - future_track[i, first_valid_idx]
            else:
                coord_diff = np.array([0.0, 0.0])

            if np.abs(coord_diff).max() < 1.0:
                gt_fut_goal[i] = 9
            else:
                box_mot_yaw = np.arctan2(coord_diff[1], coord_diff[0]) + np.pi
                gt_fut_goal[i] = box_mot_yaw // (np.pi / 4)

        future_track_offset = future_track[:,1:,:] - future_track[:,:-1,:]
        future_mask_offset = future_mask[:,1:]
        future_track_offset[future_mask_offset==0] = 0
        future_yaw_offset = future_yaw[:,1:] - future_yaw[:,:-1]
        mask1 = np.where(future_yaw_offset>np.pi)
        mask2 = np.where(future_yaw_offset<-np.pi)
        future_yaw_offset[mask1] -=np.pi*2
        future_yaw_offset[mask2] +=np.pi*2
        attr_labels = np.concatenate([future_track_offset.reshape(-1,frames*2), future_mask_offset, gt_fut_goal, agent_lcf_feat, future_yaw_offset],axis=-1).astype(np.float32)
        return attr_labels.copy()


    def get_fused_box_attr_labels(self,idx,sample_rate,frames):

        adj_idx_list = range(idx,idx+(frames+1)*sample_rate,sample_rate)
        cur_frame = self.data_infos[idx]
        cur_box_names = cur_frame['fused_gt_names']
        for i in range(len(cur_box_names)):
            if cur_box_names[i] in self.NameMapping.keys():
                cur_box_names[i] = self.NameMapping[cur_box_names[i]]
        cur_boxes = cur_frame['fused_gt_boxes'].copy()
        box_ids = cur_frame['fused_gt_ids']
        future_track = np.zeros((len(box_ids),frames+1,2))
        future_mask = np.zeros((len(box_ids),frames+1))
        future_yaw = np.zeros((len(box_ids),frames+1))
        gt_fut_goal = np.zeros((len(box_ids),1))
        agent_lcf_feat = np.zeros((len(box_ids),9))
        world2lidar_lidar_cur = np.linalg.inv(np.asarray(cur_frame['sensors']['LIDAR_TOP']['world2lidar'], dtype=np.float64))
        for i in range(len(box_ids)):
            agent_lcf_feat[i,0:2] = cur_boxes[i,0:2]
            agent_lcf_feat[i,2] = cur_boxes[i,6]
            agent_lcf_feat[i,3:5] = cur_boxes[i,7:]
            agent_lcf_feat[i,5:8] = cur_boxes[i,3:6]
            cur_box_name = cur_box_names[i]
            if cur_box_name in self.CLASSES:
                agent_lcf_feat[i, 8] = self.CLASSES.index(cur_box_name)
            else:
                agent_lcf_feat[i, 8] = -1

            box_id = box_ids[i]
            cur_box2lidar = world2lidar_lidar_cur @ np.linalg.inv(cur_frame['fused_npc2world'][i])
            cur_xy = cur_box2lidar[0:2,3]
            for j in range(len(adj_idx_list)):
                adj_idx = adj_idx_list[j]
                if adj_idx <0 or adj_idx>=len(self.data_infos):
                    break
                adj_frame = self.data_infos[adj_idx]
                if adj_frame['folder'] != cur_frame ['folder']:
                    break


                adj_fused_ids = adj_frame.get('fused_gt_ids', np.array([]))
                matched_indices = np.where(adj_fused_ids == box_id)[0]
                if len(matched_indices) == 0:
                    continue

                if len(matched_indices) > 1:
                    min_dist = float('inf')
                    best_idx = matched_indices[0]
                    for m_idx in matched_indices:
                        test_box2lidar = world2lidar_lidar_cur @ np.linalg.inv(adj_frame['fused_npc2world'][m_idx])
                        test_xy = test_box2lidar[0:2, 3]
                        dist = np.linalg.norm(test_xy - cur_xy)
                        if dist < min_dist:
                            min_dist = dist
                            best_idx = m_idx
                    adj_idx = best_idx
                else:
                    adj_idx = matched_indices[0]

                adj_box2lidar = world2lidar_lidar_cur @ np.linalg.inv(adj_frame['fused_npc2world'][adj_idx])
                adj_xy = adj_box2lidar[0:2,3]
                future_track[i,j,:] = adj_xy
                future_mask[i,j] = 1
                future_yaw[i,j] = np.arctan2(adj_box2lidar[1,0],adj_box2lidar[0,0])

            valid_indices = np.where(future_mask[i] == 1)[0]
            if len(valid_indices) > 0:
                last_valid_idx = valid_indices[-1]
                first_valid_idx = valid_indices[0]
                coord_diff = future_track[i, last_valid_idx] - future_track[i, first_valid_idx]
            else:
                coord_diff = np.array([0.0, 0.0])
            if np.abs(coord_diff).max() < 1.0:
                gt_fut_goal[i] = 9
            else:
                box_mot_yaw = np.arctan2(coord_diff[1], coord_diff[0]) + np.pi
                gt_fut_goal[i] = box_mot_yaw // (np.pi / 4)

        future_track_offset = future_track[:,1:,:] - future_track[:,:-1,:]
        future_mask_offset = future_mask[:,1:]
        future_track_offset[future_mask_offset==0] = 0
        future_yaw_offset = future_yaw[:,1:] - future_yaw[:,:-1]
        mask1 = np.where(future_yaw_offset>np.pi)
        mask2 = np.where(future_yaw_offset<-np.pi)
        future_yaw_offset[mask1] -=np.pi*2
        future_yaw_offset[mask2] +=np.pi*2
        attr_labels = np.concatenate([future_track_offset.reshape(-1,frames*2), future_mask_offset, gt_fut_goal, agent_lcf_feat, future_yaw_offset],axis=-1).astype(np.float32)
        return attr_labels.copy()

    def load_gt(self, eval_mode='ego'):
        prefix_map = {
            'ego': ('gt_boxes', 'gt_names', 'num_points'),
            'roadside': ('rs_gt_boxes', 'rs_gt_names', 'rs_num_points'),
            'fused': ('fused_gt_boxes', 'fused_gt_names', None),
        }
        if eval_mode not in prefix_map:
            raise ValueError(f'unsupported eval_mode: {eval_mode}')
        boxes_key, names_key, pts_key = prefix_map[eval_mode]

        all_annotations = EvalBoxes()
        for i in range(len(self.data_infos)):
            sample_boxes = []
            sample_data = self.data_infos[i]
            gt_boxes = sample_data.get(boxes_key, None)
            if gt_boxes is None or len(gt_boxes) == 0:
                all_annotations.add_boxes(
                    sample_data['folder'] + '_' + str(sample_data['frame_idx']),
                    sample_boxes)
                continue
            gt_names = sample_data[names_key]
            num_points = sample_data.get(pts_key, None) if pts_key is not None else None
            for j in range(gt_boxes.shape[0]):
                raw_name = gt_names[j]
                class_name = self.NameMapping.get(raw_name, raw_name)
                if class_name not in self.eval_cfg['class_range'].keys():
                    continue
                range_x, range_y = self.eval_cfg['class_range'][class_name]
                if eval_mode == 'roadside' and getattr(self, 'roadside_point_cloud_range', None) is not None:
                    pcr = self.roadside_point_cloud_range
                    x, y, z = float(gt_boxes[j, 0]), float(gt_boxes[j, 1]), float(gt_boxes[j, 2])
                    if not (pcr[0] <= x <= pcr[3] and pcr[1] <= y <= pcr[4] and pcr[2] <= z <= pcr[5]):
                        continue
                else:
                    if abs(gt_boxes[j, 0]) > range_x or abs(gt_boxes[j, 1]) > range_y:
                        continue
                if num_points is not None and len(num_points) == len(gt_boxes):
                    num_pts = int(num_points[j])
                else:
                    num_pts = -1
                sample_boxes.append(DetectionBox(
                    sample_token=sample_data['folder'] + '_' + str(sample_data['frame_idx']),
                    translation=gt_boxes[j, 0:3],
                    size=gt_boxes[j, 3:6],
                    rotation=list(Quaternion(axis=[0, 0, 1], radians=-gt_boxes[j, 6] - np.pi / 2)),
                    velocity=gt_boxes[j, 7:9],
                    num_pts=num_pts,
                    detection_name=class_name,
                    detection_score=-1.0,
                    attribute_name=class_name,
                ))
            all_annotations.add_boxes(sample_data['folder'] + '_' + str(sample_data['frame_idx']), sample_boxes)
        return all_annotations

    def _format_gt(self):
        gt_annos = []
        print('Start to convert gt map format...')
        if (not os.path.exists(self.map_ann_file)) :
            dataset_length = len(self)
            prog_bar = mmcv.ProgressBar(dataset_length)
            mapped_class_names = self.MAPCLASSES
            for sample_id in range(dataset_length):
                sample_token = self.data_infos[sample_id]['folder'] +  '_' + str(self.data_infos[sample_id]['frame_idx'])
                gt_anno = {}
                gt_anno['sample_token'] = sample_token
                gt_sample_dict = {}
                gt_labels , gt_bboxes = self.get_map_info(sample_id)
                gt_vecs = gt_bboxes.instance_list
                gt_vec_list = []
                for i, (gt_label, gt_vec) in enumerate(zip(gt_labels, gt_vecs)):
                    name = mapped_class_names[gt_label]
                    anno = dict(
                        pts=np.array(list(gt_vec.coords)),
                        pts_num=len(list(gt_vec.coords)),
                        cls_name=name,
                        type=gt_label,
                    )
                    gt_vec_list.append(anno)
                gt_anno['vectors']=gt_vec_list
                gt_annos.append(gt_anno)

                prog_bar.update()
            nusc_submissions = {
                'GTs': gt_annos
            }
            print('\n GT anns writes to', self.map_ann_file)
            dump(nusc_submissions, self.map_ann_file)
        else:
            print(f'{self.map_ann_file} exist, not update')

    def _format_bbox(self, results, jsonfile_prefix=None, score_thresh=0.2):

        nusc_annos = {}
        det_mapped_class_names = self.CLASSES
        map_pred_annos = {}
        map_mapped_class_names = self.MAPCLASSES
        plan_annos = {}
        print('Start to convert detection format...')
        for sample_id, det in enumerate(track_iter_progress(results)):
            annos = []
            box3d = det['boxes_3d']
            scores = det['scores_3d']
            labels = det['labels_3d']
            box_gravity_center = box3d.gravity_center
            box_dims = box3d.dims
            box_yaw = box3d.yaw.numpy()
            box_yaw = -box_yaw - np.pi / 2
            sample_token = self.data_infos[sample_id]['folder'] + '_' + str(self.data_infos[sample_id]['frame_idx'])
            for i in range(len(box3d)):
                if scores[i] < score_thresh:
                    continue
                quat = list(Quaternion(axis=[0, 0, 1], radians=box_yaw[i]))
                velocity = [box3d.tensor[i, 7].item(),box3d.tensor[i, 8].item()]
                name = det_mapped_class_names[labels[i]]
                nusc_anno = dict(
                    sample_token=sample_token,
                    translation=box_gravity_center[i].tolist(),
                    size=box_dims[i].tolist(),
                    rotation=quat,
                    velocity=velocity,
                    detection_name=name,
                    detection_score=scores[i].item(),
                    attribute_name=name)
                annos.append(nusc_anno)
            nusc_annos[sample_token] = annos
            map_pred_anno = {}
            if 'map_pts_3d' not in det:
                map_pred_anno['sample_token'] = (
                    self.data_infos[sample_id]['folder'] + '_' + str(self.data_infos[sample_id]['frame_idx'])
                )
                map_pred_anno['vectors'] = []
                map_pred_annos[map_pred_anno['sample_token']] = map_pred_anno
                continue
            vecs = output_to_vecs(det)
            sample_token = self.data_infos[sample_id]['folder'] +  '_' + str(self.data_infos[sample_id]['frame_idx'])
            map_pred_anno['sample_token'] = sample_token
            pred_vec_list=[]
            for i, vec in enumerate(vecs):
                name = map_mapped_class_names[vec['label']]
                anno = dict(
                    pts=vec['pts'],
                    pts_num=len(vec['pts']),
                    cls_name=name,
                    type=vec['label'],
                    confidence_level=vec['score'])
                pred_vec_list.append(anno)
            map_pred_anno['vectors'] = pred_vec_list
            map_pred_annos[sample_token] = map_pred_anno


        nusc_submissions = {
            'meta': self.modality,
            'results': nusc_annos,
            'map_results': map_pred_annos,
            'plan_results': plan_annos
        }

        mmcv.mkdir_or_exist(jsonfile_prefix)

        res_path = osp.join(jsonfile_prefix, 'results_nusc.json')
        print('Results writes to', res_path)
        dump(nusc_submissions, res_path)
        return res_path

    def format_results(self, results, jsonfile_prefix=None):
        if isinstance(results, dict):
            results = results['bbox_results']
        assert isinstance(results, list)

        if jsonfile_prefix is None:
            tmp_dir = tempfile.TemporaryDirectory()
            jsonfile_prefix = osp.join(tmp_dir.name, 'results')
        else:
            tmp_dir = None

        sample0 = results[0]
        has_nested_det = (
            isinstance(sample0, dict)
            and (
                'pts_bbox' in sample0
                or 'img_bbox' in sample0
                or any(
                    k.startswith('pts_bbox_') and isinstance(sample0.get(k), dict)
                    for k in sample0)))
        if not has_nested_det:
            result_files = self._format_bbox(results, jsonfile_prefix)
        else:
            result_files = dict()
            for name in results[0]:
                if name == 'metric_results':
                    continue
                if name == 'text_out':
                    continue
                print(f'\nFormating bboxes of {name}')
                results_ = [out[name] for out in results]
                tmp_file_ = osp.join(jsonfile_prefix, name)
                score_thresh = 0.01 if 'roadside' in name else 0.2
                result_files.update(
                    {name: self._format_bbox(results_, tmp_file_, score_thresh=score_thresh)})
        return result_files, tmp_dir

    def _evaluate_map(self,
                      result_path,
                      logger=None,
                      eval_mode='ego',
                      thresholds=(0.5, 1.0, 1.5)):
        with open(result_path, 'r') as f:
            result_data = json.load(f)
        map_pred_annos = result_data.get('map_results', {})
        if not map_pred_annos:
            print('[lane eval]  map_results,  ')
            return {}

        if eval_mode == 'roadside' and getattr(self, 'roadside_point_cloud_range', None) is not None:
            pcr = self.roadside_point_cloud_range
        else:
            pcr = self.point_cloud_range
        pc_range = [float(pcr[0]), float(pcr[1]), float(pcr[2]),
                    float(pcr[3]), float(pcr[4]), float(pcr[5])]
        cls_names = self.MAPCLASSES

        token2idx = {
            self.data_infos[i]['folder'] + '_' + str(self.data_infos[i]['frame_idx']): i
            for i in range(len(self.data_infos))
        }
        gen_results = {}
        annotations = []
        n_pred_lane = 0
        n_gt_lane = 0
        for token, pred_anno in map_pred_annos.items():
            idx = token2idx.get(token, None)
            if idx is None:
                continue
            pred_vecs = []
            for v in pred_anno.get('vectors', []):
                pts = np.asarray(v['pts'], dtype=np.float64)[:, :2]
                pred_vecs.append(dict(pts=pts, pts_num=len(pts),
                                      type=v['type'],
                                      confidence_level=v['confidence_level']))
            n_pred_lane += len(pred_vecs)
            gen_results[token] = dict(sample_token=token, vectors=pred_vecs)

            if eval_mode == 'roadside':
                gt_labels, gt_bboxes = self.get_rs_map_info(idx)
            else:
                gt_labels, gt_bboxes = self.get_map_info(idx)
            gt_vec_list = []
            for gt_label, gt_vec in zip(gt_labels, gt_bboxes.instance_list):
                pts = np.array(list(gt_vec.coords), dtype=np.float64)[:, :2]
                gt_vec_list.append(dict(pts=pts, pts_num=len(pts),
                                        type=int(gt_label)))
            n_gt_lane += len(gt_vec_list)
            annotations.append(dict(sample_token=token, vectors=gt_vec_list))

        if len(annotations) == 0:
            print('[lane eval]  GT ,  ')
            return {}

        print('\n========== Lane(map) eval [{}] =========='.format(eval_mode), flush=True)
        print('frames={}, pred_lanes={}, gt_lanes={}, pc_range={}'.format(
            len(annotations), n_pred_lane, n_gt_lane, pc_range), flush=True)

        nproc = int(os.environ.get('LANE_EVAL_NPROC', '8'))
        cls_gens, cls_gts = format_res_gt_by_classes(
            result_path,
            gen_results,
            annotations,
            cls_names=cls_names,
            num_pred_pts_per_instance=self.polyline_points_num,
            eval_use_same_gt_sample_num_flag=self.map_eval_use_same_gt_sample_num_flag,
            pc_range=pc_range,
            nproc=nproc)

        detail = dict()
        prefix = 'lane_NuScenes_{}'.format(eval_mode)
        cls_ap_acc = {c: [] for c in cls_names}
        mean_ap_list = []
        for thr in thresholds:
            mean_ap, cls_results = eval_map(
                gen_results, annotations, cls_gens, cls_gts,
                threshold=thr, cls_names=cls_names, logger=logger,
                pc_range=pc_range, metric='chamfer',
                num_pred_pts_per_instance=self.polyline_points_num,
                nproc=nproc)
            mean_ap_list.append(mean_ap)
            detail['{}/lane_AP_chamfer_{}'.format(prefix, thr)] = float('{:.4f}'.format(mean_ap))
            for i, c in enumerate(cls_names):
                cls_ap_acc[c].append(float(cls_results[i]['ap']))

        lane_map = float(np.mean(mean_ap_list)) if mean_ap_list else 0.0
        detail['{}/lane_mAP'.format(prefix)] = float('{:.4f}'.format(lane_map))
        print('lane mAP (avg over thr {}): {:.4f}'.format(list(thresholds), lane_map))
        print('Per-class lane AP [{}] (avg over thr):'.format(eval_mode))
        for c in cls_names:
            cap = float(np.mean(cls_ap_acc[c])) if cls_ap_acc[c] else 0.0
            detail['{}/{}_lane_AP'.format(prefix, c)] = float('{:.4f}'.format(cap))
            print('  {:<12s}\t{:.4f}'.format(c, cap))
        return detail

    def _evaluate_single(self,
                         result_path,
                         logger=None,
                         metric='bbox',
                         map_metric='chamfer',
                         result_name='pts_bbox',
                         eval_mode='ego'):
        detail = dict()
        with open(result_path,'r') as f:
            result_data = json.load(f)
        pred_boxes = EvalBoxes.deserialize(result_data['results'], DetectionBox)
        meta = result_data['meta']


        gt_boxes = self.load_gt(eval_mode=eval_mode)

        metric_data_list = DetectionMetricDataList()
        for class_name in self.eval_cfg['class_names']:
            for dist_th in self.eval_cfg['dist_ths']:
                md = accumulate(gt_boxes, pred_boxes, class_name, center_distance, dist_th)
                metric_data_list.set(class_name, dist_th, md)
                metrics = DetectionMetrics(self.eval_cfg)

        for class_name in self.eval_cfg['class_names']:
            for dist_th in self.eval_cfg['dist_ths']:
                metric_data = metric_data_list[(class_name, dist_th)]
                ap = calc_ap(metric_data, self.eval_cfg['min_recall'], self.eval_cfg['min_precision'])
                metrics.add_label_ap(class_name, dist_th, ap)

            for metric_name in self.eval_cfg['tp_metrics']:
                metric_data = metric_data_list[(class_name, self.eval_cfg['dist_th_tp'])]
                tp = calc_tp(metric_data, self.eval_cfg['min_recall'], metric_name)
                metrics.add_label_tp(class_name, metric_name, tp)

        metrics_summary = metrics.serialize()
        metrics_summary['meta'] = meta.copy()
        print('========== Detection eval [{}] =========='.format(eval_mode))
        print('mAP: %.4f' % (metrics_summary['mean_ap']))
        err_name_mapping = {
            'trans_err': 'mATE',
            'scale_err': 'mASE',
            'orient_err': 'mAOE',
            'vel_err': 'mAVE',
        }
        for tp_name, tp_val in metrics_summary['tp_errors'].items():
            print('%s: %.4f' % (err_name_mapping[tp_name], tp_val))
        print('NDS: %.4f' % (metrics_summary['nd_score']))

        print()
        print('Per-class results [{}]:'.format(eval_mode))
        print('Object Class\tAP\tATE\tASE\tAOE\tAVE')
        class_aps = metrics_summary['mean_dist_aps']
        class_tps = metrics_summary['label_tp_errors']
        for class_name in class_aps.keys():
            print('%s\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f'
                  % (class_name, class_aps[class_name],
                     class_tps[class_name]['trans_err'],
                     class_tps[class_name]['scale_err'],
                     class_tps[class_name]['orient_err'],
                     class_tps[class_name]['vel_err']))

        detail = dict()
        metric_prefix = 'bbox_NuScenes_{}'.format(eval_mode)
        for name in self.eval_cfg['class_names']:
            for k, v in metrics_summary['label_aps'][name].items():
                val = float('{:.4f}'.format(v))
                detail['{}/{}_AP_dist_{}'.format(metric_prefix, name, k)] = val
            for k, v in metrics_summary['label_tp_errors'][name].items():
                val = float('{:.4f}'.format(v))
                detail['{}/{}_{}'.format(metric_prefix, name, k)] = val
            for k, v in metrics_summary['tp_errors'].items():
                val = float('{:.4f}'.format(v))
                detail['{}/{}'.format(metric_prefix,self.eval_cfg['err_name_maping'][k])] = val
        detail['{}/NDS'.format(metric_prefix)] = metrics_summary['nd_score']
        detail['{}/mAP'.format(metric_prefix)] = metrics_summary['mean_ap']

        if getattr(self, 'eval_lane', True):
            try:
                lane_detail = self._evaluate_map(
                    result_path, logger=logger, eval_mode=eval_mode)
                detail.update(lane_detail)
            except Exception as e:
                print('[lane eval] , : {}'.format(repr(e)))

        return detail

    def evaluate(self,
                 results,
                 metric='bbox',
                 map_metric='chamfer',
                 logger=None,
                 jsonfile_prefix=None,
                 result_names=['pts_bbox'],
                 show=False,
                 out_dir=None,
                 pipeline=None):

        result_files, tmp_dir = self.format_results(results, jsonfile_prefix)

        planning_metrics = {}
        has_planning_metric = any(
            isinstance(res.get('metric_results'), dict)
            and any(k.startswith('plan_') for k in res['metric_results'].keys())
            for res in results
        )
        if has_planning_metric:
            print('\n')
            print('-------------- Planning --------------')
            metric_dict = None
            num_valid = 0
            for res in results:
                if not res.get('metric_results', {}).get('fut_valid_flag', False):
                    continue
                num_valid += 1
                if metric_dict is None:
                    metric_dict = copy.deepcopy(res['metric_results'])
                else:
                    for k in res['metric_results'].keys():
                        metric_dict[k] += res['metric_results'][k]

            if metric_dict is not None and num_valid > 0:
                for k in metric_dict:
                    metric_dict[k] = metric_dict[k] / num_valid
                    print("{}:{}".format(k, metric_dict[k]))
                    if k.startswith("plan_"):
                        planning_metrics[k] = float(metric_dict[k])
                planning_metrics["planning_valid_frames"] = num_valid
            else:
                print('No valid frames for planning metric.')
        else:
            print('\n[Planning eval skipped: no planning metric in results '
                  '(model.qa_pretrain=True or planning head not enabled)]')

        default_eval_mode = getattr(self, 'default_eval_mode', 'fused')
        det_eval_gt_mode = getattr(self, 'det_eval_gt_mode', None)
        results_dict = dict()
        if isinstance(result_files, dict):
            for name in result_files.keys():
                if name.startswith('pts_bbox_'):
                    mode = name[len('pts_bbox_'):]
                elif name == 'pts_bbox':
                    mode = det_eval_gt_mode or default_eval_mode
                else:
                    mode = default_eval_mode
                print('Evaluating bboxes of {} (eval_mode={})'.format(name, mode))
                ret_dict = self._evaluate_single(
                    result_files[name],
                    metric=metric,
                    map_metric=map_metric,
                    eval_mode=mode)
                results_dict.update(ret_dict)
        elif isinstance(result_files, str):
            results_dict = self._evaluate_single(
                result_files,
                metric=metric,
                map_metric=map_metric,
                eval_mode=det_eval_gt_mode or default_eval_mode)

        if tmp_dir is not None:
            tmp_dir.cleanup()

        if show:
            self.show(results, out_dir, pipeline=pipeline)
        results_dict.update(planning_metrics)
        return results_dict

def output_to_nusc_box(detection):
    box3d = detection['boxes_3d']
    scores = detection['scores_3d'].numpy()
    labels = detection['labels_3d'].numpy()
    trajs = detection['trajs_3d'].numpy()


    box_gravity_center = box3d.gravity_center.numpy()
    box_dims = box3d.dims.numpy()
    box_yaw = box3d.yaw.numpy()
    box_yaw = -box_yaw - np.pi / 2

    box_list = []
    for i in range(len(box3d)):
        quat = pyquaternion.Quaternion(axis=[0, 0, 1], radians=box_yaw[i])
        velocity = (*box3d.tensor[i, 7:9], 0.0)
        box = CustomNuscenesBox(
            center=box_gravity_center[i],
            size=box_dims[i],
            orientation=quat,
            fut_trajs=trajs[i],
            label=labels[i],
            score=scores[i],
            velocity=velocity)
        box_list.append(box)
    return box_list

def lidar_nusc_box_to_global(info,
                             boxes,
                             classes,
                             eval_configs,
                             eval_version='detection_cvpr_2019'):
    box_list = []
    for box in boxes:
        box.rotate(pyquaternion.Quaternion(info['lidar2ego_rotation']))
        box.translate(np.array(info['lidar2ego_translation']))
        cls_range_x_map = eval_configs.class_range_x
        cls_range_y_map = eval_configs.class_range_y
        x_distance, y_distance = box.center[0], box.center[1]
        det_range_x = cls_range_x_map[classes[box.label]]
        det_range_y = cls_range_y_map[classes[box.label]]
        if abs(x_distance) > det_range_x or abs(y_distance) > det_range_y:
            continue
        box.rotate(pyquaternion.Quaternion(info['ego2global_rotation']))
        box.translate(np.array(info['ego2global_translation']))
        box_list.append(box)
    return box_list

def dedup_lane_polylines(polylines, gt_labels, ndec=1, nsample=12):
    seen = set()
    keep_poly, keep_label = [], []
    for poly, lab in zip(polylines, gt_labels):
        coords = np.asarray(poly.coords)
        if len(coords) > nsample:
            step = max(1, len(coords) // nsample)
            coords = coords[::step]
        sig = (int(lab),) + tuple(np.round(coords[:, :2], ndec).reshape(-1).tolist())
        if sig in seen:
            continue
        seen.add(sig)
        keep_poly.append(poly)
        keep_label.append(lab)
    return keep_poly, keep_label

def output_to_vecs(detection):
    scores = detection['map_scores_3d'].numpy()
    labels = detection['map_labels_3d'].numpy()
    pts = detection['map_pts_3d'].numpy()

    vec_list = []
    for i in range(labels.shape[0]):
        vec = dict(
            label=labels[i],
            score=scores[i],
            pts=pts[i],
        )
        vec_list.append(vec)
    return vec_list

def invert_matrix_egopose_numpy(egopose):
    """ Compute the inverse transformation of a 4x4 egopose numpy matrix."""
    inverse_matrix = np.zeros((4, 4), dtype=np.float32)
    rotation = egopose[:3, :3]
    translation = egopose[:3, 3]
    inverse_matrix[:3, :3] = rotation.T
    inverse_matrix[:3, 3] = -np.dot(rotation.T, translation)
    inverse_matrix[3, 3] = 1.0
    return inverse_matrix

def convert_egopose_to_matrix_numpy(rotation, translation):
    transformation_matrix = np.zeros((4, 4), dtype=np.float32)
    transformation_matrix[:3, :3] = rotation
    transformation_matrix[:3, 3] = translation
    transformation_matrix[3, 3] = 1.0
    return transformation_matrix
V2XbenchAURORADataset = V2XbenchAuroraDataset
