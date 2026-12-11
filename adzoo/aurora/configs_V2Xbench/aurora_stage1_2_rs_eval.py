_base_ = ['./aurora_stage1_2_train.py']

model = dict(
    eval_mode='roadside',   # 'roadside' / 'ego' / 'fused' / 'multi'
)

data = dict(
    samples_per_gpu=1,
    test=dict(
        test_mode=True,

        roadside_fov_filter=False,
    ),
)
