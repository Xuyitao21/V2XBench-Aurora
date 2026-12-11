_base_ = ['./aurora_stage3_train.py']

model = dict(
    eval_mode='fused',
)

data = dict(
    test=dict(
        test_mode=True,
    ),
)
