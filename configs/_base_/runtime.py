# runtime settings
hooks = [
    dict(type='CheckpointHook', interval=10),
    dict(
        type='EvalHook',
        high_keys=['MR-full-R1@0.7']),
]
