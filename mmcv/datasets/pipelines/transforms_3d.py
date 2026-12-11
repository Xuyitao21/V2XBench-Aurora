# Copyright (c) OpenMMLab. All rights reserved.

# Modified from Bench2Drive(https://github.com/Thinklab-SJTU/Bench2Drive)
# Copyright (c) Xiaomi, Inc. All rights reserved.

from unittest import result
import numpy as np
from numpy import random
import warnings
from mmcv.parallel import DataContainer as DC

import mmcv
from mmcv.core.bbox.structures.cam_box3d import CameraInstance3DBoxes
from mmcv.core.bbox.structures.depth_box3d import DepthInstance3DBoxes
from mmcv.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes
from mmcv.datasets.builder import PIPELINES
from mmcv.image import impad, impad_to_multiple, imnormalize, imresize,is_list_of ,bgr2hsv, hsv2bgr, imrescale

from transformers import AutoTokenizer
import json
import re
import os
import copy
import torch
import math
import pickle
from ..data_utils.constants import DEFAULT_IMAGE_TOKEN
from ..data_utils.data_utils import preprocess
from PIL import Image
from pathlib import Path

@PIPELINES.register_module()
class PadMultiViewImage(object):

    def __init__(self, size=None, size_divisor=None, pad_val=0):
        self.size = size
        self.size_divisor = size_divisor
        self.pad_val = pad_val
        assert size is not None or size_divisor is not None
        assert size is None or size_divisor is None

    def _pad_img(self, results):
        """Pad images according to ``self.size``."""
        if self.size is not None:
            padded_img = [impad(
                img, shape=self.size, pad_val=self.pad_val) for img in results['img']]
        elif self.size_divisor is not None:
            padded_img = [impad_to_multiple(
                img, self.size_divisor, pad_val=self.pad_val) for img in results['img']]

        results['ori_shape'] = [img.shape for img in results['img']]
        results['img'] = padded_img
        results['img_shape'] = [img.shape for img in padded_img]
        results['pad_shape'] = [img.shape for img in padded_img]
        results['pad_fixed_size'] = self.size
        results['pad_size_divisor'] = self.size_divisor

    def __call__(self, results):
        self._pad_img(results)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.size}, '
        repr_str += f'size_divisor={self.size_divisor}, '
        repr_str += f'pad_val={self.pad_val})'
        return repr_str

@PIPELINES.register_module()
class ResizeMultiview3D:

    def __init__(self,
                 img_scale=None,
                 multiscale_mode='range',
                 ratio_range=None,
                 keep_ratio=True,
                 bbox_clip_border=True,
                 backend='cv2',
                 override=False):
        if img_scale is None:
            self.img_scale = None
        else:
            if isinstance(img_scale, list):
                self.img_scale = img_scale
            else:
                self.img_scale = [img_scale]
            assert is_list_of(self.img_scale, tuple)

        if ratio_range is not None:
            assert len(self.img_scale) == 1
        else:
            assert multiscale_mode in ['value', 'range']

        self.backend = backend
        self.multiscale_mode = multiscale_mode
        self.ratio_range = ratio_range
        self.keep_ratio = keep_ratio
        self.override = override
        self.bbox_clip_border = bbox_clip_border

    @staticmethod
    def random_select(img_scales):

        assert is_list_of(img_scales, tuple)
        scale_idx = np.random.randint(len(img_scales))
        img_scale = img_scales[scale_idx]
        return img_scale, scale_idx

    @staticmethod
    def random_sample(img_scales):

        assert is_list_of(img_scales, tuple) and len(img_scales) == 2
        img_scale_long = [max(s) for s in img_scales]
        img_scale_short = [min(s) for s in img_scales]
        long_edge = np.random.randint(
            min(img_scale_long),
            max(img_scale_long) + 1)
        short_edge = np.random.randint(
            min(img_scale_short),
            max(img_scale_short) + 1)
        img_scale = (long_edge, short_edge)
        return img_scale, None

    @staticmethod
    def random_sample_ratio(img_scale, ratio_range):

        assert isinstance(img_scale, tuple) and len(img_scale) == 2
        min_ratio, max_ratio = ratio_range
        assert min_ratio <= max_ratio
        ratio = np.random.random_sample() * (max_ratio - min_ratio) + min_ratio
        scale = int(img_scale[0] * ratio), int(img_scale[1] * ratio)
        return scale, None

    def _random_scale(self, results):

        if self.ratio_range is not None:
            scale, scale_idx = self.random_sample_ratio(
                self.img_scale[0], self.ratio_range)
        elif len(self.img_scale) == 1:
            scale, scale_idx = self.img_scale[0], 0
        elif self.multiscale_mode == 'range':
            scale, scale_idx = self.random_sample(self.img_scale)
        elif self.multiscale_mode == 'value':
            scale, scale_idx = self.random_select(self.img_scale)
        else:
            raise NotImplementedError

        results['scale'] = scale
        results['scale_idx'] = scale_idx

    def _resize_img(self, results):
        """Resize images with ``results['scale']``."""
        img_shapes = []
        pad_shapes = []
        scale_factors = []
        keep_ratios = []
        for i in range(len(results['img'])):
            if self.keep_ratio:
                img, scale_factor = imrescale(
                    results['img'][i],
                    results['scale'],
                    return_scale=True,
                    backend=self.backend)
                new_h, new_w = img.shape[:2]
                h, w = results['img'][i].shape[:2]
                w_scale = new_w / w
                h_scale = new_h / h
            else:
                img, w_scale, h_scale = imresize(
                    results['img'][i],
                    results['scale'],
                    return_scale=True,
                    backend=self.backend)
            results['img'][i] = img
            scale_factor = np.array([w_scale, h_scale, w_scale, h_scale],
                                dtype=np.float32)
            img_shapes.append(img.shape)
            pad_shapes.append(img.shape)
            scale_factors.append(scale_factor)
            keep_ratios.append(self.keep_ratio)
            results['cam_intrinsic'][i][0, 0] *= w_scale
            results['cam_intrinsic'][i][0, 2] *= w_scale
            results['cam_intrinsic'][i][1, 1] *= h_scale
            results['cam_intrinsic'][i][1, 2] *= h_scale

        results['img_shape'] = img_shapes
        results['pad_shape'] = pad_shapes
        results['scale_factor'] = scale_factors
        results['keep_ratio'] = keep_ratios
        results['lidar2img'] = [results['cam_intrinsic'][i] @ results['lidar2cam'][i] for i in range(len(results['lidar2cam']))]

    def __call__(self, results):

        if 'scale' not in results:
            self._random_scale(results)
        else:
            if not self.override:
                assert 'scale_factor' not in results, (
                    'scale and scale_factor cannot be both set.')
            else:
                results.pop('scale')
                if 'scale_factor' in results:
                    results.pop('scale_factor')
                self._random_scale(results)

        self._resize_img(results)

        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(img_scale={self.img_scale}, '
        repr_str += f'multiscale_mode={self.multiscale_mode}, '
        repr_str += f'ratio_range={self.ratio_range}, '
        repr_str += f'keep_ratio={self.keep_ratio}, '
        return repr_str

@PIPELINES.register_module()
class NormalizeMultiviewImage(object):

    def __init__(self, mean, std, to_rgb=True):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.to_rgb = to_rgb


    def __call__(self, results):

        results['img'] = [imnormalize(img, self.mean, self.std, self.to_rgb) for img in results['img']]
        results['img_norm_cfg'] = dict(
            mean=self.mean, std=self.std, to_rgb=self.to_rgb)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})'
        return repr_str

@PIPELINES.register_module()
class PhotoMetricDistortionMultiViewImage:

    def __init__(self,
                 brightness_delta=32,
                 contrast_range=(0.5, 1.5),
                 saturation_range=(0.5, 1.5),
                 hue_delta=18):
        self.brightness_delta = brightness_delta
        self.contrast_lower, self.contrast_upper = contrast_range
        self.saturation_lower, self.saturation_upper = saturation_range
        self.hue_delta = hue_delta

    def __call__(self, results):
        imgs = results['img']
        new_imgs = []
        for img in imgs:
            assert img.dtype == np.float32, \
                'PhotoMetricDistortion needs the input image of dtype np.float32,'\
                ' please set "to_float32=True" in "LoadImageFromFile" pipeline'

            if random.randint(2):
                delta = random.uniform(-self.brightness_delta,
                                    self.brightness_delta)
                img += delta

            mode = random.randint(2)
            if mode == 1:
                if random.randint(2):
                    alpha = random.uniform(self.contrast_lower,
                                        self.contrast_upper)
                    img *= alpha

            img = bgr2hsv(img)


            if random.randint(2):
                img[..., 1] *= random.uniform(self.saturation_lower,
                                            self.saturation_upper)


            if random.randint(2):
                img[..., 0] += random.uniform(-self.hue_delta, self.hue_delta)
                img[..., 0][img[..., 0] > 360] -= 360
                img[..., 0][img[..., 0] < 0] += 360

            img = hsv2bgr(img)


            if mode == 0:
                if random.randint(2):
                    alpha = random.uniform(self.contrast_lower,
                                        self.contrast_upper)
                    img *= alpha


            if random.randint(2):
                img = img[..., random.permutation(3)]
            new_imgs.append(img)
        results['img'] = new_imgs
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(\nbrightness_delta={self.brightness_delta},\n'
        repr_str += 'contrast_range='
        repr_str += f'{(self.contrast_lower, self.contrast_upper)},\n'
        repr_str += 'saturation_range='
        repr_str += f'{(self.saturation_lower, self.saturation_upper)},\n'
        repr_str += f'hue_delta={self.hue_delta})'
        return repr_str

@PIPELINES.register_module()
class CustomCollect3D(object):

    def __init__(self,
                 keys,
                 meta_keys=('filename', 'ori_shape', 'img_shape', 'lidar2img',
                            'depth2img', 'cam2img', 'pad_shape', 'gt_bboxes_3d','gt_labels_3d',
                            'scale_factor', 'flip', 'pcd_horizontal_flip',
                            'pcd_vertical_flip', 'box_mode_3d', 'box_type_3d',
                            'img_norm_cfg', 'pcd_trans', 'sample_idx', 'prev_idx', 'next_idx',
                            'pcd_scale_factor', 'pcd_rotation', 'pts_filename',
                            'transformation_3d_flow', 'scene_token',
                            'can_bus','folder','frame_idx','vlm_labels', 'lidar2ego',
                            'traffic_state_mask', 'traffic_state',
                            )):
        self.keys = keys
        self.meta_keys = meta_keys

    def __call__(self, results):

        data = {}
        img_metas = {}
        for key in self.meta_keys:
            if key in results:
                img_metas[key] = results[key]

        data['img_metas'] = DC(img_metas, cpu_only=True)
        for key in self.keys:
            data[key] = results[key]
        return data

    def __repr__(self):
        """str: Return a string that describes the module."""
        return self.__class__.__name__ + \
            f'(keys={self.keys}, meta_keys={self.meta_keys})'

@PIPELINES.register_module()
class RandomScaleImageMultiViewImage(object):

    def __init__(self, scales=[]):
        self.scales = scales
        assert len(self.scales)==1

    def __call__(self, results):
        rand_ind = np.random.permutation(range(len(self.scales)))[0]
        rand_scale = self.scales[rand_ind]

        y_size = [int(img.shape[0] * rand_scale) for img in results['img']]
        x_size = [int(img.shape[1] * rand_scale) for img in results['img']]
        scale_factor = np.eye(4)
        scale_factor[0, 0] *= rand_scale
        scale_factor[1, 1] *= rand_scale
        results['img'] = [imresize(img, (x_size[idx], y_size[idx]), return_scale=False) for idx, img in
                          enumerate(results['img'])]
        lidar2img = [scale_factor @ l2i for l2i in results['lidar2img']]
        results['lidar2img'] = lidar2img
        results['img_shape'] = [img.shape for img in results['img']]
        results['ori_shape'] = [img.shape for img in results['img']]

        return results


    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.scales}, '
        return repr_str

@PIPELINES.register_module()
class VADObjectRangeFilter(object):

    def __init__(self, point_cloud_range, roadside_point_cloud_range=None):
        self.pcd_range = np.array(point_cloud_range, dtype=np.float32)
        if roadside_point_cloud_range is None:
            self.roadside_pcd_range = self.pcd_range
        else:
            self.roadside_pcd_range = np.array(
                roadside_point_cloud_range, dtype=np.float32)

    def __call__(self, input_dict):
        if isinstance(input_dict['gt_bboxes_3d'],
                      (LiDARInstance3DBoxes, DepthInstance3DBoxes)):
            bev_range = self.pcd_range[[0, 1, 3, 4]]
            rs_bev_range = self.roadside_pcd_range[[0, 1, 3, 4]]
        elif isinstance(input_dict['gt_bboxes_3d'], CameraInstance3DBoxes):
            bev_range = self.pcd_range[[0, 2, 3, 5]]
            rs_bev_range = self.roadside_pcd_range[[0, 2, 3, 5]]

        gt_bboxes_3d = input_dict['gt_bboxes_3d']
        gt_labels_3d = input_dict['gt_labels_3d']


        mask = gt_bboxes_3d.in_range_bev(bev_range)
        gt_bboxes_3d = gt_bboxes_3d[mask]
        gt_labels_3d = gt_labels_3d[mask.numpy().astype(np.bool_)]
        if 'traffic_state_mask' in input_dict:
            gt_traffic_state = input_dict['traffic_state']
            gt_traffic_state_mask = input_dict['traffic_state_mask']
            gt_traffic_state = gt_traffic_state[mask.numpy().astype(np.bool_)]
            gt_traffic_state_mask = gt_traffic_state_mask[mask.numpy().astype(np.bool_)]
            input_dict['traffic_state'] = gt_traffic_state
            input_dict['traffic_state_mask'] = gt_traffic_state_mask


        gt_bboxes_3d.limit_yaw(offset=0.5, period=2 * np.pi)
        input_dict['gt_bboxes_3d'] = gt_bboxes_3d
        input_dict['gt_labels_3d'] = gt_labels_3d

        if 'attr_labels' in input_dict:
            gt_attr_labels = input_dict['attr_labels']
            gt_attr_labels = gt_attr_labels[mask.numpy().astype(np.bool_)]
            input_dict['gt_attr_labels'] = gt_attr_labels

        self._filter_extra_gt_by_range(input_dict, bev_range, prefix='fused_')
        self._filter_extra_gt_by_range(input_dict, rs_bev_range, prefix='rs_')

        return input_dict

    def _filter_extra_gt_by_range(self, input_dict, bev_range, prefix):
        bbox_key = f'{prefix}gt_bboxes_3d'
        label_key = f'{prefix}gt_labels_3d'
        attr_key = f'{prefix}gt_attr_labels'
        if bbox_key not in input_dict or label_key not in input_dict:
            return
        bboxes = input_dict[bbox_key]
        labels = input_dict[label_key]
        if len(bboxes) == 0:
            bboxes.limit_yaw(offset=0.5, period=2 * np.pi)
            input_dict[bbox_key] = bboxes
            return
        mask = bboxes.in_range_bev(bev_range)
        bboxes = bboxes[mask]
        np_mask = mask.numpy().astype(np.bool_)
        if isinstance(labels, torch.Tensor):
            labels = labels[mask]
        else:
            labels = labels[np_mask]
        bboxes.limit_yaw(offset=0.5, period=2 * np.pi)
        input_dict[bbox_key] = bboxes
        input_dict[label_key] = labels
        if attr_key in input_dict and input_dict[attr_key] is not None:
            attr = input_dict[attr_key]
            if isinstance(attr, torch.Tensor):
                input_dict[attr_key] = attr[mask]
            else:
                input_dict[attr_key] = attr[np_mask]

    def __repr__(self):
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__
        repr_str += f'(point_cloud_range={self.pcd_range.tolist()})'
        return repr_str

@PIPELINES.register_module()
class VADObjectNameFilter(object):

    def __init__(self, classes):
        self.classes = classes
        self.labels = list(range(len(self.classes)))

    def __call__(self, input_dict):
        gt_labels_3d = input_dict['gt_labels_3d']
        gt_bboxes_mask = np.array([n in self.labels for n in gt_labels_3d],
                                  dtype=np.bool_)
        input_dict['gt_bboxes_3d'] = input_dict['gt_bboxes_3d'][gt_bboxes_mask]
        input_dict['gt_labels_3d'] = input_dict['gt_labels_3d'][gt_bboxes_mask]
        if 'gt_attr_labels' in input_dict:
            input_dict['gt_attr_labels'] = input_dict['gt_attr_labels'][gt_bboxes_mask]
        if 'traffic_state_mask' in input_dict:
            input_dict['traffic_state_mask'] = input_dict['traffic_state_mask'][gt_bboxes_mask]
            input_dict['traffic_state'] = input_dict['traffic_state'][gt_bboxes_mask]
        for prefix in ('rs_', 'fused_'):
            self._filter_extra_gt_by_name(input_dict, prefix)
        return input_dict

    def _filter_extra_gt_by_name(self, input_dict, prefix):
        bbox_key = f'{prefix}gt_bboxes_3d'
        label_key = f'{prefix}gt_labels_3d'
        attr_key = f'{prefix}gt_attr_labels'
        if bbox_key not in input_dict or label_key not in input_dict:
            return
        labels = input_dict[label_key]
        if len(labels) == 0:
            return
        mask_np = np.array([int(n) in self.labels for n in labels],
                           dtype=np.bool_)
        if isinstance(labels, torch.Tensor):
            mask = torch.from_numpy(mask_np)
            input_dict[bbox_key] = input_dict[bbox_key][mask]
            input_dict[label_key] = labels[mask]
        else:
            input_dict[bbox_key] = input_dict[bbox_key][mask_np]
            input_dict[label_key] = labels[mask_np]
        if attr_key in input_dict and input_dict[attr_key] is not None:
            attr = input_dict[attr_key]
            if isinstance(attr, torch.Tensor):
                input_dict[attr_key] = attr[torch.from_numpy(mask_np)]
            else:
                input_dict[attr_key] = attr[mask_np]

    def __repr__(self):
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__
        repr_str += f'(classes={self.classes})'
        return repr_str

def format_number(n, decimal_places=1):
    if abs(round(n, decimal_places)) <= 1e-2:
         return 0.0
    else:
        format_string = f"{{n:+.{decimal_places}f}}"
        return format_string.format(n=n)

@PIPELINES.register_module()
class ResizeCropFlipRotImage():
    def __init__(self, data_aug_conf=None, with_2d=False, filter_invisible=True, training=True):
        self.data_aug_conf = data_aug_conf
        self.training = training
        self.min_size = 2.0
        self.with_2d = with_2d
        self.filter_invisible = filter_invisible

    def __call__(self, results):

        imgs = results['img']
        N = len(imgs)
        new_imgs = []
        assert self.data_aug_conf['rot_lim'] == (0.0, 0.0), "Rotation is not currently supported"
        resize, resize_dims, crop, flip, rotate = self._sample_augmentation()

        for i in range(N):
            img = Image.fromarray(np.uint8(imgs[i]))
            img, ida_mat = self._img_transform(
                img,
                resize=resize,
                resize_dims=resize_dims,
                crop=crop,
                flip=flip,
                rotate=rotate,
            )

            new_imgs.append(np.array(img).astype(np.float32))
            results['cam_intrinsic'][i][:3, :3] = ida_mat @ results['cam_intrinsic'][i][:3, :3]

        results['img'] = new_imgs
        results['lidar2img'] = [results['cam_intrinsic'][i] @ results['lidar2cam'][i] for i in range(len(results['lidar2cam']))]

        return results

    def _bboxes_transform(self, bboxes, centers2d, gt_labels, depths,resize, crop, flip):
        assert len(bboxes) == len(centers2d) == len(gt_labels) == len(depths)
        fH, fW = self.data_aug_conf["final_dim"]
        bboxes = bboxes * resize
        bboxes[:, 0] = bboxes[:, 0] - crop[0]
        bboxes[:, 1] = bboxes[:, 1] - crop[1]
        bboxes[:, 2] = bboxes[:, 2] - crop[0]
        bboxes[:, 3] = bboxes[:, 3] - crop[1]
        bboxes[:, 0] = np.clip(bboxes[:, 0], 0, fW)
        bboxes[:, 2] = np.clip(bboxes[:, 2], 0, fW)
        bboxes[:, 1] = np.clip(bboxes[:, 1], 0, fH)
        bboxes[:, 3] = np.clip(bboxes[:, 3], 0, fH)
        keep = ((bboxes[:, 2] - bboxes[:, 0]) >= self.min_size) & ((bboxes[:, 3] - bboxes[:, 1]) >= self.min_size)


        if flip:
            x0 = bboxes[:, 0].copy()
            x1 = bboxes[:, 2].copy()
            bboxes[:, 2] = fW - x0
            bboxes[:, 0] = fW - x1
        bboxes = bboxes[keep]

        centers2d  = centers2d * resize
        centers2d[:, 0] = centers2d[:, 0] - crop[0]
        centers2d[:, 1] = centers2d[:, 1] - crop[1]
        centers2d[:, 0] = np.clip(centers2d[:, 0], 0, fW)
        centers2d[:, 1] = np.clip(centers2d[:, 1], 0, fH)
        if flip:
            centers2d[:, 0] = fW - centers2d[:, 0]

        centers2d = centers2d[keep]
        gt_labels = gt_labels[keep]
        depths = depths[keep]

        return bboxes, centers2d, gt_labels, depths


    def _filter_invisible(self, bboxes, centers2d, gt_labels, depths):
        assert len(bboxes) == len(centers2d) == len(gt_labels) == len(depths)
        fH, fW = self.data_aug_conf["final_dim"]
        indices_maps = np.zeros((fH,fW))
        tmp_bboxes = np.zeros_like(bboxes)
        tmp_bboxes[:, :2] = np.ceil(bboxes[:, :2])
        tmp_bboxes[:, 2:] = np.floor(bboxes[:, 2:])
        tmp_bboxes = tmp_bboxes.astype(np.int64)
        sort_idx = np.argsort(-depths, axis=0, kind='stable')
        tmp_bboxes = tmp_bboxes[sort_idx]
        bboxes = bboxes[sort_idx]
        depths = depths[sort_idx]
        centers2d = centers2d[sort_idx]
        gt_labels = gt_labels[sort_idx]
        for i in range(bboxes.shape[0]):
            u1, v1, u2, v2 = tmp_bboxes[i]
            indices_maps[v1:v2, u1:u2] = i
        indices_res = np.unique(indices_maps).astype(np.int64)
        bboxes = bboxes[indices_res]
        depths = depths[indices_res]
        centers2d = centers2d[indices_res]
        gt_labels = gt_labels[indices_res]

        return bboxes, centers2d, gt_labels, depths


    def _get_rot(self, h):
        return torch.Tensor(
            [
                [np.cos(h), np.sin(h)],
                [-np.sin(h), np.cos(h)],
            ]
        )

    def _img_transform(self, img, resize, resize_dims, crop, flip, rotate):
        ida_rot = torch.eye(2)
        ida_tran = torch.zeros(2)

        img = img.resize(resize_dims)
        img = img.crop(crop)
        if flip:
            img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
        img = img.rotate(rotate)

        ida_rot *= resize
        ida_tran -= torch.Tensor(crop[:2])
        if flip:
            A = torch.Tensor([[-1, 0], [0, 1]])
            b = torch.Tensor([crop[2] - crop[0], 0])
            ida_rot = A.matmul(ida_rot)
            ida_tran = A.matmul(ida_tran) + b
        A = self._get_rot(rotate / 180 * np.pi)
        b = torch.Tensor([crop[2] - crop[0], crop[3] - crop[1]]) / 2
        b = A.matmul(-b) + b
        ida_rot = A.matmul(ida_rot)
        ida_tran = A.matmul(ida_tran) + b
        ida_mat = torch.eye(3)
        ida_mat[:2, :2] = ida_rot
        ida_mat[:2, 2] = ida_tran
        return img, ida_mat

    def _sample_augmentation(self):
        H, W = self.data_aug_conf["H"], self.data_aug_conf["W"]
        fH, fW = self.data_aug_conf["final_dim"]
        if self.training:
            resize = np.random.uniform(*self.data_aug_conf["resize_lim"])
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.random.uniform(*self.data_aug_conf["bot_pct_lim"])) * newH) - fH
            crop_w = int(np.random.uniform(0, max(0, newW - fW)))
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False
            if self.data_aug_conf["rand_flip"] and np.random.choice([0, 1]):
                flip = True
            rotate = np.random.uniform(*self.data_aug_conf["rot_lim"])
        else:
            resize = max(fH / H, fW / W)
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.mean(self.data_aug_conf["bot_pct_lim"])) * newH) - fH
            crop_w = int(max(0, newW - fW) / 2)
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False
            rotate = 0
        return resize, resize_dims, crop, flip, rotate

@PIPELINES.register_module()
class LoadAnnoatationVQA():
    def __init__(
            self,
            tokenizer,
            max_length,
            base_desc_path=None,
            n_gen=1,
            planning_qa_only=False,
            planning_qa_last=False,
            use_gen_token=False,
            pretrain = False,
            planning_qa_ratio=0.8,
            mix_qa_training=False,
            ):

        self.tokenizer =  AutoTokenizer.from_pretrained(tokenizer,
                                            model_max_length=max_length,
                                            padding_side="right",
                                            use_fast=False,
                                            )
        self.n_gen = n_gen
        self.tokenizer.pad_token = self.tokenizer.unk_token
        self.planning_qa_only = planning_qa_only
        self.planning_qa_last = planning_qa_last
        self.base_desc_path = base_desc_path
        self.mix_qa_training = mix_qa_training
        self.planning_qa_ratio = planning_qa_ratio
        self.r_random_generator = np.random.default_rng(seed=42)
        self.shuffle_random_generator = np.random.default_rng(seed=99)
        CLASSES = ('car','van','truck','bicycle','traffic_sign','traffic_cone','traffic_light','pedestrian','others')
        self.id2cat = {i: name for i, name in enumerate(CLASSES)}
        self.side = {
        'singapore': 'left',
        'boston': 'right',
        }
        self.template = [
                        "What can you tell about the current driving conditions from the images?",
                        "What can be observed in the panoramic images provided?",
                        "Can you provide a summary of the current driving scenario based on the input images?",
                        "What can you observe from the provided images regarding the driving conditions?",
                        "Please describe the current driving conditions based on the images provided.",
                        "Can you describe the current weather conditions and the general environment depicted in the images?",
                        "Please describe the current driving conditions based on the input images.",
                        "Could you summarize the current driving conditions based on the input images?",
                        "Please provide an overview of the current driving conditions based on the images.",
                        "Can you summarize what the panoramic images show?",
                        "Can you describe the overall conditions and environment based on the images?",
                        "Could you describe the overall environment and objects captured in the images provided?"
                        ]
        self.critical_object_template = [
                        "Where are the critical objects in the scene and what impact do they have on the ego vehicle?",
                        "Identify the significant objects in the scene and their specific impacts on the ego vehicle.",
                        "Can you pinpoint the critical objects in the scene and describe their influence on the ego vehicle?",
                        "Which objects in the scene are critical, and what effects do they have on the ego vehicle's movement?",
                        "Please describe the critical objects in the scene, their positions, and the influence they have on the ego vehicle."
                        ]
        self.command_template = [
                                "The current driving instruction is to turn left.",
                                "The current driving instruction is to turn right.",
                                "The current driving instruction is to go straight.",
                                "The current driving instruction is to drive following the lane.",
                                "The current driving instruction is to change lanes to the left.",
                                "The current driving instruction is to change lanes to the right."]
        self.use_gen_token = use_gen_token
        self.pretrain = pretrain

    def preprocess_vqa(self, results):
        sources = []
        image_path = Path(results['img_filename'][0])

        route_qa_path = None
        if len(image_path.parents) >= 3:
            route_dir = image_path.parents[2]
            route_qa_path = route_dir / "QA" / f"{image_path.stem}.json"

        if route_qa_path is not None and route_qa_path.exists():
            with open(route_qa_path, 'r') as f:
                desc = json.load(f)
            sources.extend(desc)
        return sources

    def online_vqa(self, results):
        sources = []
        gt_bboxes_2d = []
        gt_bboxes_3d = copy.deepcopy(results['gt_bboxes_3d'])
        gt_bboxes_3d_points = gt_bboxes_3d.corners
        gt_bboxes_points = gt_bboxes_3d_points.view(-1, 3)
        gt_bboxes_points = np.concatenate((gt_bboxes_points[:, :3], np.ones(gt_bboxes_points.shape[0])[:, None]), axis=1)

        if len(gt_bboxes_3d) >= 1:
            centers = torch.FloatTensor(max(self.n_gen, len(gt_bboxes_3d)), 2).uniform_(0, 20)
            bbox_center = gt_bboxes_3d.center[:, :2] + 5 * (torch.rand_like(gt_bboxes_3d.center[:, :2]) * 2 - 1)
            centers = torch.cat([bbox_center, centers], dim=0)
            indices = torch.randperm(centers.size(0))[:self.n_gen]
            centers = centers[indices]

            for center in centers:
                objs_near = []
                for i in range(len(gt_bboxes_3d)):
                    gt_box = gt_bboxes_3d[i]
                    dis = torch.norm(gt_box.center[0, :2] - center)
                    if dis < 10:
                        objs_near.append(self.format_det_answer(i, gt_bboxes_3d, results))
                if len(objs_near) == 0:
                    answer = f"There are no objects nearby."
                else:
                    answer = "There are the following objects nearby:"
                    answer += ' '.join(objs_near)
                sources.append(
                [
                    {"from": 'human',
                    "value": f"What objects are there near the position ({format_number(center[0].item())}, {format_number(center[1].item())})?"},
                    {"from": 'gpt',
                    "value": f"{answer}",}
                    ]
            )

        return sources

    def format_det_answer(self, index, gt_bboxes_3d, results):
        x = gt_bboxes_3d.tensor[index][0].item()
        y = gt_bboxes_3d.tensor[index][1].item()
        z = gt_bboxes_3d.tensor[index][2].item()
        l = gt_bboxes_3d.tensor[index][3].item()
        w = gt_bboxes_3d.tensor[index][4].item()
        h = gt_bboxes_3d.tensor[index][5].item()
        yaw = gt_bboxes_3d.tensor[index][6].item()
        vx = gt_bboxes_3d.tensor[index][7].item()
        vy = gt_bboxes_3d.tensor[index][8].item()
        yaw = math.degrees(yaw)
        position = analyze_position(x, y, yaw)
        answer = f"{self.id2cat[results['gt_labels_3d'][index]]} in the {position} "
        answer += f"location: <{format_number(x)}, {format_number(y)}>, "
        answer += f"length: {l:.1f}, width: {w:.1f}, height: {h:.1f}, "
        answer += f"angles in degrees: {format_number(yaw)}"
        if np.sqrt(vx**2 + vy**2) > 0.2:
            answer += f", velocity: <{format_number(vx)}, {format_number(vy)}>.  "
        else:
            answer += "."

        return answer

    def __call__(self, results):
        traj = None
        prompt = f"You are driving a car."
        sources= []

        if self.planning_qa_only:
            sources = []
        else:
            sources += self.preprocess_vqa(results)
            prompt = f"You are driving a car."
            online_sources = self.online_vqa(results)
            sources += online_sources

        if self.use_gen_token:
            planning_qa = [
                [{"from": 'human',
                "value": "Based on the above information, please provide a safe, executable, and reasonable planning trajectory for the ego car."},
                {"from": 'gpt',
                "value": "Here is the planning trajectory <waypoint_ego>"}]
            ]

        if not self.pretrain:
            if self.mix_qa_training:
                r = self.r_random_generator.uniform()
                if r < self.planning_qa_ratio:
                    sources =[]
                    if self.planning_qa_last:
                        sources += planning_qa
                    else:
                        sources = planning_qa + sources
                else:
                    self.shuffle_random_generator.shuffle(sources)
            else:
                if self.planning_qa_last:
                    sources += planning_qa
                else:
                    sources = planning_qa + sources

        vqa_anno = [item for pair in sources for item in pair]
        if len(vqa_anno) == 0:
            return None
        if self.use_gen_token:
            num_new_tokens = self.tokenizer.add_tokens(["<waypoint_ego>"], special_tokens = True)
        vqa_anno[0]['value'] = DEFAULT_IMAGE_TOKEN + '\n' + prompt + vqa_anno[0]['value']
        vqa_converted = preprocess([vqa_anno], self.tokenizer, True)
        input_ids = vqa_converted['input_ids'][0]
        vlm_labels = vqa_converted['labels'][0]
        if not self.pretrain:
            if self.planning_qa_last and (len(vqa_converted['input_ids'][0]) == self.tokenizer.model_max_length):
                print('Token indices sequence length is too long, only basic planning QA is reserved.')
                sources = planning_qa
                vqa_anno = [item for pair in sources for item in pair]
                vqa_anno[0]['value'] = DEFAULT_IMAGE_TOKEN + '\n' + prompt + vqa_anno[0]['value']
                vqa_converted = preprocess([vqa_anno], self.tokenizer, True)
                input_ids = vqa_converted['input_ids'][0]
                vlm_labels = vqa_converted['labels'][0]


        results['input_ids'] = input_ids
        results['vlm_labels'] = vlm_labels

        return results

    def remove_object_numbers(self, text):
        pattern = f'\s\(object \d+\)'
        cleaned_text = re.sub(pattern, '', text)
        return cleaned_text

@PIPELINES.register_module()
class LoadAnnoatationCriticalVQATest():
    def __init__(
            self,
            tokenizer,
            max_length,
            load_type=["conv", "planning", "counter"],
            planning_qa_command=False,
            desc_qa=False,
            use_gen_token=False,
            merge_multiround_qa_into_one=False,
            ):
        self.tokenizer =  AutoTokenizer.from_pretrained(tokenizer,
                                            model_max_length=max_length,
                                            padding_side="right",
                                            use_fast=False,
                                            )
        self.tokenizer.pad_token = self.tokenizer.unk_token
        self.load_type = load_type
        self.template = [
                        "What can you tell about the current driving conditions from the images?",
                        "What can be observed in the panoramic images provided?",
                        "Can you provide a summary of the current driving scenario based on the input images?",
                        "What can you observe from the provided images regarding the driving conditions?",
                        "Please describe the current driving conditions based on the images provided.",
                        "Can you describe the current weather conditions and the general environment depicted in the images?",
                        "Please describe the current driving conditions based on the input images.",
                        "Could you summarize the current driving conditions based on the input images?",
                        "Please provide an overview of the current driving conditions based on the images.",
                        "Can you summarize what the panoramic images show?",
                        "Can you describe the overall conditions and environment based on the images?",
                        "Could you describe the overall environment and objects captured in the images provided?"
                        ]

        self.critical_object_template = [
                        "Where are the critical objects in the scene and what impact do they have on the ego vehicle?",
                        "Identify the significant objects in the scene and their specific impacts on the ego vehicle.",
                        "Can you pinpoint the critical objects in the scene and describe their influence on the ego vehicle?",
                        "Which objects in the scene are critical, and what effects do they have on the ego vehicle's movement?",
                        "Please describe the critical objects in the scene, their positions, and the influence they have on the ego vehicle."
                        ]

        self.command_template = [
                                "The current driving instruction is to turn left.",
                                "The current driving instruction is to turn right.",
                                "The current driving instruction is to go straight.",
                                "The current driving instruction is to drive following the lane.",
                                "The current driving instruction is to change lanes to the left.",
                                "The current driving instruction is to change lanes to the right."]

        self.desc_qa = desc_qa
        self.use_gen_token = use_gen_token
        self.merge_multiround_qa_into_one = merge_multiround_qa_into_one
        self.merge_qa_prompt = ['I will ask you three questions, and you need to answer them one by one.',
                                'The first question is: ',
                                'The second question is: ',
                                'The third question is: ',
                                ]

    def preprocess_vqa(self, results):
        sources = []
        question = str(random.choice(self.template))
        critical_object_question = str(random.choice(self.critical_object_template))
        if "critical_qa" in self.load_type:
                sources.append(
                    [
                        {"from": 'human',
                        "value": question},
                        {"from": 'gpt',
                        "value": ""}
                        ]
                )
                sources.append(
                            [
                                {"from": 'human',
                                "value": critical_object_question},
                                {"from": 'gpt',
                                "value": ""}
                                ]
                        )
                sources.append(
                        [
                            {"from": 'human',
                            "value": "Please describe your driving behavior and explain the reasons."},
                            {"from": 'gpt',
                            "value": ""}
                            ]
                    )
                if self.merge_multiround_qa_into_one:
                    sources = []
                    sources.append(
                            [
                                {"from": 'human',
                                "value": self.merge_qa_prompt[0] + ' ' + self.merge_qa_prompt[1] + question + ' ' + self.merge_qa_prompt[2] + critical_object_question + ' ' + self.merge_qa_prompt[3] + "Please describe your driving behavior and explain the reasons."},
                                {"from": 'gpt',
                                "value": ""}
                                ]
                        )
        if "planning" in self.load_type:
            sources.append(
                    [
                        {"from": 'human',
                        "value": "Please provide the planning trajectory for the ego car without reasons."},
                        {"from": 'gpt',
                        "value": ""}
                        ]
                )


        return sources


    def __call__(self, results):
        sources = self.preprocess_vqa(results)
        prompt = f"You are driving a car."

        if self.use_gen_token:
            if not self.desc_qa:
                sources = []
            sources += [
                [{"from": 'human',
                "value": "Please provide the planning trajectory for the ego car without reasons."},
                {"from": 'gpt',
                "value": "Here is the planning trajectory <waypoint_ego>"}]
            ]
        vlm_labels = [anno[0]['value'] for anno in sources]

        if self.use_gen_token:
            vqa_anno = [item for pair in sources for item in pair]
            num_new_tokens = self.tokenizer.add_tokens(["<waypoint_ego>"], special_tokens = True)
            vqa_anno[0]['value'] = DEFAULT_IMAGE_TOKEN + '\n' + prompt + vqa_anno[0]['value']
        else:
            vqa_anno = [item for pair in sources for item in pair]
            vqa_anno[0]['value'] = DEFAULT_IMAGE_TOKEN + '\n' + prompt + vqa_anno[0]['value']

        vqa_converted = preprocess(sources, self.tokenizer, has_image=True, training_mode=False, only_one_system_prompt = True)
        input_ids = vqa_converted['input_ids']

        results['input_ids'] = input_ids
        results['vlm_labels'] = vlm_labels

        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        return repr_str

def analyze_position(x, y, angle_deg):
    direction = ''
    if x > 0:
        direction += 'front'
    elif x < 0:
        direction += 'back'

    if y > 2.5:
        direction += ' left'
    elif y < -2.5:
        direction += ' right'

    if abs(angle_deg) < 45:
        direction += ", same direction as you, "
    elif abs(abs(angle_deg) - 180) < 45:
        direction += ", opposite direction from you, "
    elif abs(angle_deg - 90) < 45:
        direction += ", heading from right to left, "
    elif abs(angle_deg + 90) < 45:
        direction += ", heading from left to right, "

    return direction.strip()

@PIPELINES.register_module()
class LoadRoadsideImage:
    """"""
    def __init__(self, to_float32=False, color_type='color'):
        self.to_float32 = to_float32
        self.color_type = color_type

    def __call__(self, results):
        filename = results.get('roadside_img_filename', [])
        if len(filename) == 0:
            results['roadside_img'] = None
            print("detected filename = none")
            return results

        img = mmcv.imread(filename[0], self.color_type)
        if self.to_float32:
            img = img.astype(np.float32)

        results['roadside_img'] = [img]
        results['roadside_img_shape'] = [img.shape]
        return results

    def __repr__(self):
        return self.__class__.__name__

@PIPELINES.register_module()
class ResizeRoadsideImage:
    """ 3D"""
    def __init__(self, img_scale=(640, 640)):
        self.img_scale = img_scale

    def __call__(self, results):
        if results.get('roadside_img') is None or len(results['roadside_img']) == 0:
            return results

        img = results['roadside_img'][0]

        resized_img, w_scale, h_scale = imresize(
            img, self.img_scale, return_scale=True)

        results['roadside_img'][0] = resized_img
        results['roadside_img_shape'][0] = resized_img.shape

        scale_matrix = np.eye(4, dtype=np.float32)
        scale_matrix[0, 0] = w_scale
        scale_matrix[1, 1] = h_scale

        if 'roadside_cam_intrinsic' in results and len(results['roadside_cam_intrinsic']) > 0:
            results['roadside_cam_intrinsic'][0] = scale_matrix @ results['roadside_cam_intrinsic'][0]
        if 'roadside_lidar2img' in results and len(results['roadside_lidar2img']) > 0:
            results['roadside_lidar2img'][0] = scale_matrix @ results['roadside_lidar2img'][0]

        return results

    def __repr__(self):
        return self.__class__.__name__ + f'(img_scale={self.img_scale})'

@PIPELINES.register_module()
class NormalizeRoadsideImage:
    """"""
    def __init__(self, mean, std, to_rgb=True):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.to_rgb = to_rgb

    def __call__(self, results):
        if results.get('roadside_img') is not None and len(results['roadside_img']) > 0:
            img = results['roadside_img'][0]
            img = imnormalize(img, self.mean, self.std, self.to_rgb)
            results['roadside_img'][0] = img
        return results

    def __repr__(self):
        return self.__class__.__name__ + f'(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})'

@PIPELINES.register_module()
class PadRoadsideImage(object):
    """  32 """
    def __init__(self, size=None, size_divisor=None, pad_val=0):
        self.size = size
        self.size_divisor = size_divisor
        self.pad_val = pad_val
        assert size is not None or size_divisor is not None
        assert size is None or size_divisor is None

    def __call__(self, results):
        if results.get('roadside_img') is None or len(results['roadside_img']) == 0:
            return results

        if self.size is not None:
            padded_img = [impad(img, shape=self.size, pad_val=self.pad_val) for img in results['roadside_img']]
        elif self.size_divisor is not None:
            padded_img = [impad_to_multiple(img, self.size_divisor, pad_val=self.pad_val) for img in results['roadside_img']]

        results['roadside_img'] = padded_img
        results['roadside_img_shape'] = [img.shape for img in padded_img]
        results['roadside_pad_shape'] = [img.shape for img in padded_img]

        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.size}, '
        repr_str += f'size_divisor={self.size_divisor}, '
        repr_str += f'pad_val={self.pad_val})'
        return repr_str

from mmcv.parallel import DataContainer as DC
import torch
import numpy as np

@PIPELINES.register_module()
class RoadsideFormatBundle(object):
    def __call__(self, results):
        img_filename = results.get('img_filename', 'Unknown_Path')
        if isinstance(img_filename, list): img_filename = img_filename[0]

        is_rs_img_empty = False
        if 'roadside_img' not in results or results['roadside_img'] is None:
            is_rs_img_empty = True
        elif isinstance(results['roadside_img'], list) and len(results['roadside_img']) == 0:
            is_rs_img_empty = True

        is_rs_mat_empty = False
        if 'roadside_cam_intrinsic' not in results or not results['roadside_cam_intrinsic']:
            is_rs_mat_empty = True


        imgs = results['roadside_img']
        if isinstance(imgs, DC): imgs = imgs.data
        if torch.is_tensor(imgs):
            if imgs.ndim == 3:
                if imgs.shape[-1] == 3:
                    imgs = imgs.permute(2, 0, 1).contiguous().unsqueeze(0)
                elif imgs.shape[0] == 3:
                    imgs = imgs.contiguous().unsqueeze(0)
            elif imgs.ndim == 4:
                if imgs.shape[-1] == 3:
                    imgs = imgs.permute(0, 3, 1, 2).contiguous()
                else:
                    imgs = imgs.contiguous()
            results['roadside_img'] = DC(imgs.float(), stack=True)
        else:
            processed_imgs = []
            for img in imgs:
                if isinstance(img, DC): img = img.data
                if torch.is_tensor(img):
                    if img.ndim == 3 and img.shape[-1] == 3:
                        img = img.permute(2, 0, 1).contiguous()
                    processed_imgs.append(img.float())
                    continue
                if img.ndim == 3 and img.shape[-1] == 3:
                    img = np.ascontiguousarray(img.transpose(2, 0, 1))
                processed_imgs.append(torch.from_numpy(np.ascontiguousarray(img)).float())

            results['roadside_img'] = DC(torch.stack(processed_imgs, dim=0), stack=True)

        for key in ['roadside_cam_intrinsic', 'roadside_lidar2img', 'roadside2ego', 'rs_world2cam']:
            mat = results[key]
            if isinstance(mat, DC):
                mat = mat.data
            if torch.is_tensor(mat):
                results[key] = DC(mat.float(), stack=True)
                continue
            if isinstance(mat, list):
                mat = [m.data if isinstance(m, DC) else m for m in mat]
                mat = torch.stack([torch.tensor(m).float() for m in mat], dim=0)
            results[key] = DC(mat, stack=True)

        return results

    def __repr__(self):
        return self.__class__.__name__
