_base_ = ['./aurora_stage1_3_train.py']

model = dict(
    eval_mode='multi',
)

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=4,
    test=dict(
        test_mode=True,
        eval_lane=False,
        roadside_fov_filter=False,
    ),
)
