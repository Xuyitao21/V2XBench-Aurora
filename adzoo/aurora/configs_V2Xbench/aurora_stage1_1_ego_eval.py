_base_ = ['./aurora_stage1_1_train.py']

model = dict(
    eval_mode='ego',   # 'ego' / 'roadside' / 'fused' / 'multi'
)

data = dict(
    samples_per_gpu=1,
    test=dict(
        test_mode=True,
    ),
)
