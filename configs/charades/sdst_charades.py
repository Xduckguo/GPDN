_base_ = [
    '../_base_/models/model_charades_tacos.py', '../_base_/datasets/charades.py',
    '../_base_/schedules/default_np.py', '../_base_/runtime.py'
]
# runtime settings
stages = dict(
    epochs=50,
    optimizer=dict(lr=2.5e-4),
    lr_schedule=dict(step=[30]),
    validation=dict(nms_cfg=dict(_delete_=True, type='linear')))

# 伪查询中间网络梯度独立缩放系数 eta 
pin_lr_scale = 0.1
# 全局先验提示池梯度独立缩放系数 eta_p 
prompt_pool_lr_scale = 0.1
