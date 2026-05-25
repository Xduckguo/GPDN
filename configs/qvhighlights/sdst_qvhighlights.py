_base_ = [
    '../_base_/models/model_qvhighlights.py', '../_base_/datasets/qvhighlights.py',
    '../_base_/schedules/default_np.py', '../_base_/runtime.py'
]

# 伪查询中间网络梯度独立缩放系数 eta 
pin_lr_scale = 0.1
