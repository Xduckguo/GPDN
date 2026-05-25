import os

_base_ = 'datasets'
# dataset settings
dataset_type = 'Grounding'
# 默认数据根（服务器）：/home/raspberry/xdy/SDST/data/qvhighlights
data_root = os.path.normpath(
    os.environ.get(
        'SDST_QV_ROOT',
        '/home/raspberry/xdy/SDST/data/qvhighlights',
    ))
# 伪查询特征（默认 <data_root>/pseudo_query_feats）；可用 SDST_QV_PQ_DIR 覆盖
_pseudo_query_dir = os.path.normpath(
    os.environ.get(
        'SDST_QV_PQ_DIR',
        os.path.join(data_root, 'pseudo_query_feats'),
    ))

data = dict(
    train=dict(
        type='RepeatDataset',
        times=4,
        dataset=dict(
            type=dataset_type,
            label_path=os.path.join(data_root, 'qvhighlights_train.jsonl'),
            video_path=os.path.join(data_root, 'frames_224_0.5fps'),
            cache_path=os.path.join(data_root, 'vid_feats'),
            query_path=os.path.join(data_root, 'txt_feats'),
            pseudo_query_dir=_pseudo_query_dir,
            use_cache=True,
            min_video_len=5,
            fps=0.5,
            unit=2),
        loader=dict(batch_size=32, num_workers=4, pin_memory=True, shuffle=True)),
    val=dict(
        type=dataset_type,
        label_path=os.path.join(data_root, 'qvhighlights_val.jsonl'),
        video_path=os.path.join(data_root, 'frames_224_0.5fps'),
        cache_path=os.path.join(data_root, 'vid_feats'),
        query_path=os.path.join(data_root, 'txt_feats'),
        pseudo_query_dir=_pseudo_query_dir,
        use_cache=True,
        fps=0.5,
        unit=2,
        loader=dict(batch_size=1, num_workers=4, pin_memory=True, shuffle=False)),
    test=dict(
        type=dataset_type,
        label_path=os.path.join(data_root, 'qvhighlights_val.jsonl'),    # Change this for qvhighlights_test.jsonl to dump the test set results
        video_path=os.path.join(data_root, 'frames_224_0.5fps'),
        cache_path=os.path.join(data_root, 'vid_feats'),
        query_path=os.path.join(data_root, 'txt_feats'),
        pseudo_query_dir=_pseudo_query_dir,
        use_cache=True,
        fps=0.5,
        unit=2,
        loader=dict(batch_size=1, num_workers=4, pin_memory=True, shuffle=False)))
