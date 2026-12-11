_base_ = ["../_base_/datasets/nus-3d.py",
          "../_base_/default_runtime.py"]
backbone_norm_cfg = dict(type='LN', requires_grad=True)

point_cloud_range = [-51.2, -51.2, -10.0, 51.2, 51.2, 3.0]
roadside_point_cloud_range = [0.0, -60.0, -5.0, 80.0, 60.0, 10.0]
voxel_size = [0.2, 0.2, 8]

img_norm_cfg = dict(
   mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

map_classes = ['Broken','Solid','SolidSolid','Center','TrafficLight','StopSign']

map_fixed_ptsnum_per_gt_line = 11
map_eval_use_same_gt_sample_num_flag = True
map_num_classes = len(map_classes)
past_frames = 2
future_frames = 6
_dim_ = 256
_ffn_dim_ = _dim_*2
ida_aug_conf = {
        "resize_lim": (0.37, 0.45),
        "final_dim": (320, 640),
        "bot_pct_lim": (0.0, 0.0),
        "rot_lim": (0.0, 0.0),
        "H": 900,
        "W": 1600,
        "rand_flip": False,
    }

occflow_grid_conf = {
    'xbound': [-50.0, 50.0, 0.5],
    'ybound': [-50.0, 50.0, 0.5],
    'zbound': [-10.0, 10.0, 20.0],
}
NameMapping = {

    'vehicle.bh.crossbike': 'bicycle',
    "vehicle.diamondback.century": 'bicycle',
    "vehicle.gazelle.omafiets": 'bicycle',

    "vehicle.audi.etron": 'car',
    "vehicle.chevrolet.impala": 'car',
    "vehicle.dodge.charger_2020": 'car',
    "vehicle.dodge.charger_police": 'car',
    "vehicle.dodge.charger_police_2020": 'car',
    "vehicle.lincoln.mkz_2017": 'car',
    "vehicle.lincoln.mkz_2020": 'car',
    "vehicle.mini.cooper_s_2021": 'car',
    "vehicle.mercedes.coupe_2020": 'car',
    "vehicle.ford.mustang": 'car',
    "vehicle.nissan.patrol_2021": 'car',
    "vehicle.audi.tt": 'car',
    "vehicle.audi.etron": 'car',
    "vehicle.ford.crown": 'car',
    "vehicle.ford.mustang": 'car',
    "vehicle.tesla.model3": 'car',
    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/FordCrown/SM_FordCrown_parked.SM_FordCrown_parked": 'car',
    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/Charger/SM_ChargerParked.SM_ChargerParked": 'car',
    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/Lincoln/SM_LincolnParked.SM_LincolnParked": 'car',
    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/MercedesCCC/SM_MercedesCCC_Parked.SM_MercedesCCC_Parked": 'car',
    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/Mini2021/SM_Mini2021_parked.SM_Mini2021_parked": 'car',
    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/NissanPatrol2021/SM_NissanPatrol2021_parked.SM_NissanPatrol2021_parked": 'car',
    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/TeslaM3/SM_TeslaM3_parked.SM_TeslaM3_parked": 'car',
    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/VolkswagenT2/SM_VolkswagenT2_2021_Parked.SM_VolkswagenT2_2021_Parked": 'car',
    "vehicle.TeslaM3": 'car',
    "vehicle.Lincoln": 'car',
    "vehicle.Mini2021": 'car',
    "vehicle.MercedesCCC": 'car',
    "vehicle.FordCrown": 'car',
    "vehicle.NissanPatrol2021": 'car',
    "vehicle.Charger": 'car',
    "vehicle.mini.cooper_s": 'car',


    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/VolkswagenT2/SM_VolkswagenT2_2021_Parked.SM_VolkswagenT2_2021_Parked": "van",
    "vehicle.ford.ambulance": "van",
    "vehicle.mercedes.sprinter": 'van',
    "vehicle.volkswagen.t2": 'van',
    "vehicle.volkswagen.t2_2021": 'van',
    "vehicle.VolkswagenT2": 'van',

    "vehicle.carlamotors.firetruck": 'truck',
    "vehicle.carlamotors.carlacola": 'truck',
    "vehicle.carlamotors.european_hgv": 'truck',

    "traffic.speed_limit.30": 'traffic_sign',
    "traffic.speed_limit.40": 'traffic_sign',
    "traffic.speed_limit.50": 'traffic_sign',
    "traffic.speed_limit.60": 'traffic_sign',
    "traffic.speed_limit.90": 'traffic_sign',
    "traffic.speed_limit.120": 'traffic_sign',

    "traffic.stop": 'traffic_sign',
    "traffic.yield": 'traffic_sign',
    "traffic.traffic_light": 'traffic_light',

    "static.prop.warningconstruction" : 'traffic_cone',
    "static.prop.warningaccident": 'traffic_cone',
    "static.prop.trafficwarning": "traffic_cone",

    "static.prop.constructioncone": 'traffic_cone',

    "walker.pedestrian.0001": 'pedestrian',
    "walker.pedestrian.0003": 'pedestrian',
    "walker.pedestrian.0004": 'pedestrian',
    "walker.pedestrian.0005": 'pedestrian',
    "walker.pedestrian.0007": 'pedestrian',
    "walker.pedestrian.0010": 'pedestrian',
    "walker.pedestrian.0013": 'pedestrian',
    "walker.pedestrian.0014": 'pedestrian',
    "walker.pedestrian.0015": 'pedestrian',
    "walker.pedestrian.0016": 'pedestrian',
    "walker.pedestrian.0017": 'pedestrian',
    "walker.pedestrian.0018": 'pedestrian',
    "walker.pedestrian.0019": 'pedestrian',
    "walker.pedestrian.0020": 'pedestrian',
    "walker.pedestrian.0021": 'pedestrian',
    "walker.pedestrian.0022": 'pedestrian',
    "walker.pedestrian.0025": 'pedestrian',
    "walker.pedestrian.0027": 'pedestrian',
    "walker.pedestrian.0030": 'pedestrian',
    "walker.pedestrian.0031": 'pedestrian',
    "walker.pedestrian.0032": 'pedestrian',
    "walker.pedestrian.0034": 'pedestrian',
    "walker.pedestrian.0035": 'pedestrian',
    "walker.pedestrian.0041": 'pedestrian',
    "walker.pedestrian.0042": 'pedestrian',
    "walker.pedestrian.0046": 'pedestrian',
    "walker.pedestrian.0047": 'pedestrian',
    "walker.pedestrian.0043": 'pedestrian',
    "walker.pedestrian.0002": 'pedestrian',
    "walker.pedestrian.0006": 'pedestrian',
    "walker.pedestrian.0008": 'pedestrian',
    "walker.pedestrian.0009": 'pedestrian',
    "walker.pedestrian.0011": 'pedestrian',
    "walker.pedestrian.0012": 'pedestrian',
    "walker.pedestrian.0023": 'pedestrian',
    "walker.pedestrian.0024": 'pedestrian',
    "walker.pedestrian.0026": 'pedestrian',
    "walker.pedestrian.0028": 'pedestrian',
    "walker.pedestrian.0029": 'pedestrian',
    "walker.pedestrian.0033": 'pedestrian',
    "walker.pedestrian.0036": 'pedestrian',
    "walker.pedestrian.0037": 'pedestrian',
    "walker.pedestrian.0038": 'pedestrian',
    "walker.pedestrian.0039": 'pedestrian',
    "walker.pedestrian.0040": 'pedestrian',
    "walker.pedestrian.0044": 'pedestrian',
    "walker.pedestrian.0045": 'pedestrian',
    "walker.pedestrian.0048": 'pedestrian',
    "walker.pedestrian.0049": 'pedestrian',
    "walker.pedestrian.0050": 'pedestrian',
    "walker.pedestrian.0051": 'pedestrian',

    "static.prop.dirtdebris01": 'others',
    "static.prop.dirtdebris02": 'others',
    'static.prop.mesh': 'others',
    "static.prop.vendingmachine": 'others',
    "static.prop.haybalelb": 'others',
    "static.prop.foodcart": 'others',
    "static.prop.container": 'others',
    "static.prop.advertisement": 'others',
    "static.prop.busstoplb": 'others',
}


class_names = [
'car','van','truck','bicycle','traffic_sign','traffic_cone','traffic_light','pedestrian','others'
]

eval_cfg = {
            "dist_ths": [0.5, 1.0, 2.0, 4.0],
            "dist_th_tp": 2.0,
            "min_recall": 0.1,
            "min_precision": 0.1,
            "mean_ap_weight": 5,
            "class_names":['car','van','truck','bicycle','traffic_sign','traffic_cone','traffic_light','pedestrian'],
            "tp_metrics":['trans_err', 'scale_err', 'orient_err', 'vel_err'],
            "err_name_maping":{'trans_err': 'mATE','scale_err': 'mASE','orient_err': 'mAOE','vel_err': 'mAVE','attr_err': 'mAAE'},
            "class_range":{'car':(50,50),'van':(50,50),'truck':(50,50),'bicycle':(40,40),'traffic_sign':(30,30),'traffic_cone':(30,30),'traffic_light':(30,30),'pedestrian':(40,40)}
            }

queue_length = 1
predict_steps = 12
predict_modes = 6
use_nonlinear_optimizer = True
use_memory = True
num_gpus = 8
batch_size = 8
num_iters_per_epoch = 127067 // (num_gpus * batch_size)
num_epochs = 4
llm_path = 'ckpts/pretrain_qformer/'
use_gen_token = False
collect_keys = ['lidar2img', 'cam_intrinsic', 'timestamp', 'ego_pose', 'ego_pose_inv', 'command', 'roadside_lidar2img', 'roadside_cam_intrinsic', 'roadside_img', 'roadside2ego', 'rs_world2cam']
pretrain = True

use_col_loss = False
input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=True)

model = dict(
    type='AURORA',
    save_path='./results_planning_only/',
    use_grid_mask=True,
    frozen=False,
    use_lora=True,
    freeze_perception_heads=False,
    tokenizer=llm_path,
    lm_head=llm_path,
    use_gen_token = use_gen_token,
    use_diff_decoder = False,
    use_col_loss = use_col_loss,
    qa_pretrain = pretrain,
    loss_plan_reg=dict(type='L1Loss', loss_weight=3.0),
    loss_plan_bound=dict(type='PlanMapBoundLoss', loss_weight=3.0, dis_thresh=1.0),
    loss_vae_gen=dict(type='ProbabilisticLoss', loss_weight=3.0),
    eval_mode='multi',
    roadside_position_range=[-5.0, -65.0, -10.0, 85.0, 65.0, 15.0],
    img_backbone=dict(
        type='EVAViT',
        img_size=640,
        patch_size=16,
        window_size=16,
        in_chans=3,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4*2/3,
        window_block_indexes = (
        list(range(0, 2)) + list(range(3, 5)) + list(range(6, 8)) + list(range(9, 11)) + list(range(12, 14)) + list(range(15, 17)) + list(range(18, 20)) + list(range(21, 23))
        ),
        qkv_bias=True,
        drop_path_rate=0.3,
        flash_attn=True,
        with_cp=True,
        frozen=False,),
    roadside_img_backbone=dict(
        type='EVAViT',
        img_size=640,
        patch_size=16,
        window_size=16,
        in_chans=3,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4*2/3,
        window_block_indexes = (
        list(range(0, 2)) + list(range(3, 5)) + list(range(6, 8)) + list(range(9, 11)) + list(range(12, 14)) + list(range(15, 17)) + list(range(18, 20)) + list(range(21, 23))
        ),
        qkv_bias=True,
        drop_path_rate=0.3,
        flash_attn=True,
        with_cp=True,
        frozen=False
    ),
    map_head=dict(
        type='AURORAHeadM',
        num_classes=6,
        in_channels=1024,
        out_dims=4096,
        memory_len=600,
        with_mask=True,
        topk_proposals=300,
        num_lane=1800,
        num_lanes_one2one=300,
        k_one2many=5,
        lambda_one2many=1.0,
        num_extra=256,
        n_control=11,
        pc_range=point_cloud_range,
        code_weights = [1.0, 1.0],
        score_threshold=0.2,
        transformer=dict(
            type='PETRTemporalTransformer',
                 input_dimension=256,
                 output_dimension=256,
                 num_layers=6,
                 embed_dims=256,
                 num_heads=8,
                 feedforward_dims=2048,
                 dropout=0.1,
                 with_cp=True,
                 flash_attn=True,),
        train_cfg=dict(
                assigner=dict(
                    type='LaneHungarianAssigner',
                    cls_cost=dict(type='FocalLossCost', weight=1.5),
                    reg_cost=dict(type='LaneL1Cost', weight=0.02),
                    iou_cost=dict(type='IoUCost', weight=0.0))),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.5),
        loss_bbox=dict(type='L1Loss', loss_weight=0.02),
        loss_dir=dict(type='PtsDirCosLoss', loss_weight=0.0)),
    roadside_map_head=dict(
        type='RoadsideAURORAHeadM',
        num_classes=6,
        in_channels=1024,
        out_dims=None,
        memory_len=600,
        with_mask=True,
        topk_proposals=300,
        num_lane=1800,
        num_lanes_one2one=300,
        k_one2many=5,
        lambda_one2many=1.0,
        num_extra=256,
        n_control=11,
        pc_range=roadside_point_cloud_range,
        code_weights = [1.0, 1.0],
        score_threshold=0.2,
        transformer=dict(
            type='PETRTemporalTransformer',
                 input_dimension=256,
                 output_dimension=256,
                 num_layers=6,
                 embed_dims=256,
                 num_heads=8,
                 feedforward_dims=2048,
                 dropout=0.1,
                 with_cp=True,
                 flash_attn=True,),
        train_cfg=dict(
                assigner=dict(
                    type='LaneHungarianAssigner',
                    cls_cost=dict(type='FocalLossCost', weight=1.5),
                    reg_cost=dict(type='LaneL1Cost', weight=0.02),
                    iou_cost=dict(type='IoUCost', weight=0.0))),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.5),
        loss_bbox=dict(type='L1Loss', loss_weight=0.02),
        loss_dir=dict(type='PtsDirCosLoss', loss_weight=0.0)),
    pts_bbox_head=dict(
        type='AURORAHead',
        num_classes=9,
        in_channels=1024,
        out_dims=4096,
        num_query=600,
        with_mask=True,
        memory_len=600,
        topk_proposals=300,
        num_propagated=300,
        num_extra=256,
        n_control=11,
        match_with_velo=False,
        pred_traffic_light_state=True,
        use_memory = use_memory,
        use_col_loss = use_col_loss,
        scalar=10,
        noise_scale = 0.4,
        dn_weight= 1.0,
        split = 0.75,
        memory_decoder_transformer = dict(
            type='AURORATransformerDecoder',
            num_layers=1,
            embed_dims=_dim_,
            num_heads=8,
            dropout=0.0,
            feedforward_dims=_ffn_dim_,
            with_cp=True,
            flash_attn=True,
            return_intermediate=False),
        motion_transformer_decoder=dict(
            type='AURORATransformerDecoder',
            num_layers=1,
            embed_dims=_dim_,
            num_heads=8,
            dropout=0.0,
            feedforward_dims=_ffn_dim_,
            with_cp=True,
            flash_attn=True,
            return_intermediate=False,
            ),
        code_weights = [2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        score_threshold=0.2,
        class_agnostic_nms=dict(
            classes=[0, 1, 2, 3, 4, 5, 6, 7, 8],
            compensate=[0, 0, 0.3, 0, 0, 0, 0, 0.3, 0],
            pre_max_size=1000,
            post_max_size=300,
            nms_thr=0.1,
        ),
        transformer=dict(
            type='PETRTemporalTransformer',
                 input_dimension=256,
                 output_dimension=256,
                 num_layers=6,
                 embed_dims=256,
                 num_heads=8,
                 feedforward_dims=2048,
                 dropout=0.1,
                 with_cp=True,
                 flash_attn=True,
            ),
        bbox_coder=dict(
            type='NMSFreeCoder',
            post_center_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
            pc_range=point_cloud_range,
            max_num=300,
            voxel_size=voxel_size,
            num_classes=9),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_traffic=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_bbox=dict(type='L1Loss', loss_weight=0.25),
        loss_iou=dict(type='GIoULoss', loss_weight=0.0),),
    roadside_pts_bbox_head=dict(
            type='RoadsideAURORAHead',
            num_classes=9,
            in_channels=1024,
            out_dims=None,
            num_query=600,
            with_mask=True,
            memory_len=600,
            topk_proposals=300,
            num_propagated=0,
            num_extra=256,
            n_control=11,
            match_with_velo=False,
            pred_traffic_light_state=False,
            use_memory=use_memory,
            use_col_loss=False,
            scalar=10,
            noise_scale=1.0,
            dn_weight=1.0,
            split=0.75,
            memory_decoder_transformer=dict(
                type='AURORATransformerDecoder',
                num_layers=1,
                embed_dims=_dim_,
                num_heads=8,
                dropout=0.0,
                feedforward_dims=_ffn_dim_,
                with_cp=True,
                flash_attn=True,
                return_intermediate=False),
            code_weights=[2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            score_threshold=0.2,
            class_agnostic_nms=dict(
                classes=[0, 1, 2, 3, 4, 5, 6, 7, 8],
                compensate=[0, 0, 0.3, 0, 0, 0, 0, 0.3, 0],
                pre_max_size=1000,
                post_max_size=300,
                nms_thr=0.1,
            ),
            transformer=dict(
                type='PETRTemporalTransformer',
                input_dimension=256,
                output_dimension=256,
                num_layers=6,
                embed_dims=256,
                num_heads=8,
                feedforward_dims=2048,
                dropout=0.1,
                with_cp=True,
                flash_attn=True,
            ),
            bbox_coder=dict(
                type='NMSFreeCoder',
                post_center_range=[-5.0, -65.0, -10.0, 85.0, 65.0, 15.0],
                pc_range=roadside_point_cloud_range,
                max_num=300,
                voxel_size=voxel_size,
                num_classes=9),
            loss_cls=dict(
                type='FocalLoss',
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=2.0),
            loss_traffic=dict(
                type='FocalLoss',
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=2.0),
            loss_bbox=dict(type='L1Loss', loss_weight=0.25),
            loss_iou=dict(type='GIoULoss', loss_weight=0.0),
        ),
    train_cfg=dict(pts=dict(
        grid_size=[512, 512, 1],
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range,
        out_size_factor=4,
        assigner=dict(
            type='HungarianAssigner3D',
            cls_cost=dict(type='FocalLossCost', weight=2.0),
            reg_cost=dict(type='BBox3DL1Cost', weight=0.25),
            iou_cost=dict(type='IoUCost', weight=0.0),
            pc_range=point_cloud_range),)
            )
            )


dataset_type = "V2XbenchAURORADataset"
data_root = "data/V2Xbench"
info_root = "data/infos"
map_root = "data/V2Xbench/maps"
map_file = "data/infos/V2Xbench_map_infos.pkl"

file_client_args = dict(backend="disk")
ann_file_train=info_root + f"/V2Xbench_infos_train.pkl"
ann_file_val=info_root + f"/V2Xbench_infos_val.pkl"
ann_file_test=info_root + f"/V2Xbench_infos_val.pkl"


train_pipeline = [
    dict(type="LoadMultiViewImageFromFilesInCeph", to_float32=True),
    dict(type="LoadRoadsideImage", to_float32=True),
    dict(type="PhotoMetricDistortionMultiViewImage"),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=True,with_light_state=True),
    dict(type='VADObjectRangeFilter', point_cloud_range=point_cloud_range, roadside_point_cloud_range=roadside_point_cloud_range),
    dict(type='VADObjectNameFilter', classes=class_names),

    dict(type='LoadAnnoatationVQA',
        base_desc_path=None,
        tokenizer=llm_path,
        max_length=2048,
        use_gen_token=use_gen_token,
        pretrain = pretrain,
        ),

    dict(type='ResizeCropFlipRotImage', data_aug_conf = ida_aug_conf, training=True),
    dict(type='ResizeMultiview3D', img_scale=(640, 640), keep_ratio=False, multiscale_mode='value'),
    dict(type='ResizeRoadsideImage', img_scale=(640, 640)),
    dict(type="PadMultiViewImage", size_divisor=32),
    dict(type="PadRoadsideImage", size_divisor=32),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="NormalizeRoadsideImage", **img_norm_cfg),
    dict(
        type='PETRFormatBundle3D',
        class_names=[
            'car', 'van', 'truck', 'bicycle', 'traffic_sign', 'traffic_cone', 'traffic_light', 'pedestrian', 'others'
        ],
        collect_keys=[
            'lidar2img', 'cam_intrinsic', 'timestamp', 'ego_pose', 'ego_pose_inv', 'command'
        ]),
    dict(type='RoadsideFormatBundle'),
    dict(type='CustomCollect3D',\
         keys=['gt_bboxes_3d', 'gt_labels_3d', 'rs_gt_bboxes_3d', 'rs_gt_labels_3d', 'fused_gt_bboxes_3d', 'fused_gt_labels_3d', 'img', 'ego_his_trajs','input_ids', 'gt_attr_labels', 'rs_gt_attr_labels', 'fused_gt_attr_labels', 'ego_fut_trajs', 'ego_fut_masks','ego_fut_cmd', 'ego_lcf_feat','vlm_labels','can_bus', 'traffic_state_mask', 'traffic_state']+collect_keys),
]

test_pipeline = [
    dict(type='LoadMultiViewImageFromFilesInCeph', to_float32=True),
    dict(type="LoadRoadsideImage", to_float32=True),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=True),
    dict(type='VADObjectRangeFilter', point_cloud_range=point_cloud_range, roadside_point_cloud_range=roadside_point_cloud_range),
    dict(type='VADObjectNameFilter', classes=class_names),

    dict(type='ResizeCropFlipRotImage', data_aug_conf = ida_aug_conf, training=False),
    dict(type='ResizeMultiview3D', img_scale=(640, 640), keep_ratio=False, multiscale_mode='value'),
    dict(type='ResizeRoadsideImage', img_scale=(640, 640)),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="NormalizeRoadsideImage", **img_norm_cfg),
    dict(type="PadMultiViewImage", size_divisor=32),
    dict(type="PadRoadsideImage", size_divisor=32),
    dict(type='LoadAnnoatationCriticalVQATest',
         load_type=["critical_qa"],
         tokenizer=llm_path,
         use_gen_token=use_gen_token,
         max_length=2048,),

    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='PETRFormatBundle3D',
                class_names=[
                    'car', 'van', 'truck', 'bicycle', 'traffic_sign', 'traffic_cone', 'traffic_light', 'pedestrian', 'others'
                ],
                collect_keys=[
                    'lidar2img', 'cam_intrinsic', 'timestamp', 'ego_pose', 'ego_pose_inv', 'command'
                ]),
            dict(type='RoadsideFormatBundle'),
            dict(type='CustomCollect3D',\
                keys=['gt_bboxes_3d', 'gt_labels_3d', 'rs_gt_bboxes_3d', 'rs_gt_labels_3d', 'fused_gt_bboxes_3d', 'fused_gt_labels_3d', 'img', 'ego_his_trajs','input_ids','gt_attr_labels', 'rs_gt_attr_labels', 'fused_gt_attr_labels', 'ego_fut_trajs', 'ego_fut_masks','ego_fut_cmd', 'ego_lcf_feat','vlm_labels','can_bus','fut_valid_flag']+collect_keys,
                )]
    )
]

perception_test_pipeline = [
    dict(type='LoadMultiViewImageFromFilesInCeph', to_float32=True),
    dict(type="LoadRoadsideImage", to_float32=True),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=True),
    dict(type='VADObjectRangeFilter', point_cloud_range=point_cloud_range, roadside_point_cloud_range=roadside_point_cloud_range),
    dict(type='VADObjectNameFilter', classes=class_names),
    dict(type='ResizeCropFlipRotImage', data_aug_conf=ida_aug_conf, training=False),
    dict(type='ResizeMultiview3D', img_scale=(640, 640), keep_ratio=False, multiscale_mode='value'),
    dict(type='ResizeRoadsideImage', img_scale=(640, 640)),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="NormalizeRoadsideImage", **img_norm_cfg),
    dict(type="PadMultiViewImage", size_divisor=32),
    dict(type="PadRoadsideImage", size_divisor=32),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='PETRFormatBundle3D',
                class_names=[
                    'car', 'van', 'truck', 'bicycle', 'traffic_sign', 'traffic_cone', 'traffic_light', 'pedestrian', 'others'
                ],
                collect_keys=[
                    'lidar2img', 'cam_intrinsic', 'timestamp', 'ego_pose', 'ego_pose_inv', 'command'
                ]),
            dict(type='RoadsideFormatBundle'),
            dict(type='CustomCollect3D',
                 keys=['gt_bboxes_3d', 'gt_labels_3d', 'rs_gt_bboxes_3d', 'rs_gt_labels_3d',
                       'fused_gt_bboxes_3d', 'fused_gt_labels_3d', 'img', 'can_bus'] + collect_keys,
                 )]
    )
]

inference_only_pipeline = [
    dict(type='LoadMultiViewImageFromFilesInCeph', to_float32=True,
            file_client_args=file_client_args, img_root=data_root),
    dict(type="LoadRoadsideImage", to_float32=True),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="NormalizeRoadsideImage", **img_norm_cfg),
    dict(type="PadMultiViewImage", size_divisor=32),
    dict(type="PadRoadsideImage", size_divisor=32),
    dict(
        type="MultiScaleFlipAug3D",
        img_scale=(1600, 900),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type="DefaultFormatBundle3D", class_names=class_names, with_label=False
            ),
            dict(type='RoadsideFormatBundle'),
            dict(
                type="CustomCollect3D", keys=[
                                            "img",
                                            "timestamp",
                                            "l2g_r_mat",
                                            "l2g_t",
                                            "command",
                                            "roadside_img",
                                            "roadside_cam_intrinsic",
                                            "roadside_lidar2img",
                                            "roadside2ego",
                                        ]
            ),
        ],
    ),
]
data = dict(
    samples_per_gpu=batch_size,
    workers_per_gpu=8,
train=dict(
        type=dataset_type,
        seq_mode=True,
        seq_split_num=1,
        data_root=data_root,
        ann_file=ann_file_train,
        pipeline=train_pipeline,
        classes=class_names,
        name_mapping=NameMapping,
        map_root=map_root,
        map_file=map_file,
        modality=input_modality,
        queue_length=queue_length,
        past_frames=past_frames,
        future_frames=future_frames,
        point_cloud_range=point_cloud_range,
        roadside_point_cloud_range=roadside_point_cloud_range,
        polyline_points_num=map_fixed_ptsnum_per_gt_line,
        box_type_3d='LiDAR',
        ),
    val=dict(type=dataset_type,
            data_root=data_root,
            ann_file=ann_file_val,
            pipeline=test_pipeline,
            classes=class_names,
            name_mapping=NameMapping,
            map_root=map_root,
            map_file=map_file,
            modality=input_modality,
            queue_length=queue_length,
            past_frames=past_frames,
            future_frames=future_frames,
            point_cloud_range=point_cloud_range,
            roadside_point_cloud_range=roadside_point_cloud_range,
            polyline_points_num=map_fixed_ptsnum_per_gt_line,
            eval_cfg=eval_cfg
            ),
    test=dict(type=dataset_type,
            data_root=data_root,
            ann_file=ann_file_val,
            pipeline=perception_test_pipeline,
            classes=class_names,
            name_mapping=NameMapping,
            map_root=map_root,
            map_file=map_file,
            modality=input_modality,
            queue_length=queue_length,
            past_frames=past_frames,
            future_frames=future_frames,
            point_cloud_range=point_cloud_range,
            roadside_point_cloud_range=roadside_point_cloud_range,
            polyline_points_num=map_fixed_ptsnum_per_gt_line,
            eval_cfg=eval_cfg
            ),
    shuffler_sampler=dict(
        type="InfiniteGroupEachSampleInBatchSampler",
        seq_split_num=10,
        warmup_split_num=80,
        num_iters_to_seq=num_iters_per_epoch,),
    nonshuffler_sampler=dict(type="DistributedSampler"),
    )


optimizer = dict(constructor='LearningRateDecayOptimizerConstructor', type='AdamW',
                 lr=4e-5, betas=(0.9, 0.999), weight_decay=1e-5,
                 paramwise_cfg={'decay_rate': 0.9,
                                'head_decay_rate': 4.0,
                                'lm_head_decay_rate': 0.1,
                                'decay_type': 'vit_wise',
                                'num_layers': 24,
                                })


optimizer_config = dict(
    type='Fp16OptimizerHook',
    loss_scale='dynamic',
    grad_clip=dict(max_norm=35, norm_type=2))

lr_config = dict(
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=1.0 / 3,
    min_lr_ratio=1e-3,
    )

evaluation = dict(interval=num_iters_per_epoch*(num_epochs+1), pipeline=test_pipeline)
find_unused_parameters=False
checkpoint_config = dict(interval=num_iters_per_epoch, max_keep_ckpts=3)
runner = dict(
    type='IterBasedRunner', max_iters=num_epochs * num_iters_per_epoch)
log_config = dict(
    interval=10, hooks=[dict(type="TextLoggerHook"), dict(type="TensorboardLoggerHook")]
)

load_from='adzoo/aurora/work_dirs_V2Xbench/aurora_stage1_2_train/stage1_3_init_weights.pth'
resume_from=None
