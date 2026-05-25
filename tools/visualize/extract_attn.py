"""提取沿视频时间的跨模态对齐曲线, 用于与论文/示意图中的「Attention Curve」对齐.

默认 ``--signal saliency`` (对齐图1 形态):
    使用 ``R2Tuning.forward`` 中 ``pred_sal_scores[-1]``:
    最后一层 adapter 输出 ``coll_last[-1]`` 与池化文本特征之间的
    **逐帧余弦相似度** ``cosine_similarity(..., dim=-1)``, shape ``[T_video]``.
    该量经整体训练目标间接优化, 更易在 GT 时段呈现「两模型同升、强弱可比」.

可选 ``--signal crossatt`` (原钩子路径):
    在 ``model.adapter.tem.cross_att`` 上复算 softmax(QK^T) 权重,
    再按 head/层/文本维聚合 (受 ``--text-reduce`` 控制).

输出:
- baseline_score_raw.npy / ours_score_raw.npy: 原始标量 (saliency 时为 cos∈[-1,1]);
- baseline_score.npy / ours_score.npy: 默认可视化用 ``[0,1]`` 曲线.
  **saliency 默认** ``--score-scale auto`` -> ``fixed01``: ``(clip(cos,-1,1)+1)/2``,
  两模型同一映射、**无 joint 全局极值拉伸**, 更接近图1 的 0–1 权重观感;
  若仍要 joint, 传 ``--score-scale joint``.

【用法】
    python tools/visualize/extract_attn.py \\
        --config configs/charades/sdst_charades.py \\
        --ours-ckpt /path/to/epoch_50.pth \\
        --baseline-ckpt /path/to/checkpoint_charades_sta.pth \\
        --vid 0J5T4 --out-dir visual

    绘图 (命令行末尾不要多写 ``...``, 否则会当成非法参数):
    python tools/visualize/plot_attn.py --in-dir visual --y-scale joint \\
        --out visual/attn_curve.png
"""
import argparse
import os
import sys
from copy import deepcopy
from typing import Tuple

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)

# 触发模块注册 (MODELS / DATASETS)
import nncore  # noqa: E402
from nncore.engine import load_checkpoint  # noqa: E402
from nncore.nn import build_model  # noqa: E402
from nncore.dataset import build_dataset  # noqa: E402

import models  # noqa: F401, E402  注册 R2Tuning / R2Block 等
import datasets  # noqa: F401, E402  注册 Grounding 等


# ---------------------------------------------------------------------------
# 1) 钩子: 捕获 nncore.MultiHeadAttention 内 Softmax 后的注意力矩阵
# ---------------------------------------------------------------------------
class CrossAttnCapturer:
    """对一个 nncore.MultiHeadAttention 模块挂载 forward_pre_hook,
    复算 softmax(QK^T/sqrt(d_k)) 并保存为 [B, H, T_q, L_k].

    使用 pre-hook 而非 forward_hook 的原因: 原模块 forward 不返回 attn weights.
    我们直接读取 (q, k) 输入, 用同一套线性投影 (module.q / module.k) 和形状
    变换重算, 得到与原 forward 等价的 attention map. 不修改原 forward 行为.
    """

    def __init__(self, module):
        self.module = module
        self.records = []  # 列表中每个元素 shape: [B, H, T_q, L_k]
        self._handle = module.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs):
        # nncore.MultiHeadAttention.forward(q, k=None, v=None, mask=None)
        q = args[0]
        k = args[1] if len(args) > 1 else kwargs.get('k', None)
        mask = kwargs.get('mask', args[3] if len(args) > 3 else None)

        k_in = k if torch.is_tensor(k) else q

        with torch.no_grad():
            # 与 nncore.MultiHeadAttention 中保持一致的投影与 reshape
            q_proj = module.q(q).transpose(0, 1).contiguous()
            k_proj = module.k(k_in).transpose(0, 1).contiguous()

            heads = module._heads
            head_dims = module._head_dims
            bh = q_proj.size(1) * heads

            qh = q_proj.view(-1, bh, head_dims).transpose(0, 1)  # [B*H, T_q, d]
            kh = k_proj.view(-1, bh, head_dims).transpose(0, 1)  # [B*H, L_k, d]

            att = torch.bmm(qh, kh.transpose(1, 2)) / head_dims ** 0.5  # [B*H, T_q, L_k]

            if mask is not None:
                m = torch.where(mask > 0, .0, float('-inf'))
                m = m.repeat_interleave(heads, dim=0)
                att = att + (m if m.dim() == 3 else m.unsqueeze(1))

            att = att.softmax(-1)  # Softmax 之后的注意力图 [B*H, T_q, L_k]

            B = q.size(0)
            att = att.view(B, heads, att.size(1), att.size(2))  # [B, H, T_q, L_k]
            self.records.append(att.detach().cpu())

    def reduce_to_video_curve(self, text_reduce: str = 'mean'):
        """将多次 cross-att 调用结果压成 [T_video].

        text_reduce:
            - ``mean``: 对文本 token 维取均值 (与论文描述一致);
            - ``max``: 对文本维取 max, 曲线通常更有峰谷、便于肉眼看对比.
        """
        assert len(self.records) > 0, '未捕获到注意力, 请确认前向已执行'
        stacked = torch.stack(self.records, dim=0)  # [K_calls, B, H, T_v, L_t]
        stacked = torch.nan_to_num(stacked, nan=0.0, posinf=0.0, neginf=0.0)
        if text_reduce == 'mean':
            curve = stacked.mean(dim=(0, 2, 4))  # [B, T_v]
        elif text_reduce == 'max':
            # 先对层与 head 平均, 再在文本维取峰值 (形状 [B, T_v, L_t] -> [B, T_v])
            curve = stacked.mean(dim=(0, 2)).amax(dim=-1)
        else:
            raise ValueError("text_reduce 须为 'mean' 或 'max'")
        return curve.squeeze(0).numpy()

    def clear(self):
        self.records.clear()

    def remove(self):
        self._handle.remove()


# ---------------------------------------------------------------------------
# 2) 工具函数: Min-Max 归一化、构建数据样本、构建模型
# ---------------------------------------------------------------------------
def joint_minmax_norm(
    a: np.ndarray,
    b: np.ndarray,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """对两条长度相同的曲线使用 **同一** lo/hi 做 Min-Max, 使纵轴在 [0,1] 上可直接对比.

    lo = min(min(a), min(b)), hi = max(max(a), max(b)),再分别对 a、b 做 (x-lo)/(hi-lo).
    若全局几乎常数, 两曲线均置为 0.5 并打印告警."""
    a = np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    b = np.nan_to_num(b.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo = min(float(a.min()), float(b.min()))
    hi = max(float(a.max()), float(b.max()))
    if hi - lo < eps:
        print(
            f'[warn] joint min-max 退化: 两曲线全局近似常数 (lo={lo:.6g}, hi={hi:.6g}), '
            f'归一化结果置为 0.5.',
            flush=True,
        )
        return (
            np.full_like(a, 0.5, dtype=np.float32),
            np.full_like(b, 0.5, dtype=np.float32),
            lo,
            hi,
        )
    an = (a - lo) / (hi - lo)
    bn = (b - lo) / (hi - lo)
    return an.astype(np.float32), bn.astype(np.float32), lo, hi


def cosine_alignment_01(x: np.ndarray) -> np.ndarray:
    """余弦相似度 -> [0,1] 对齐强度: (clip(cos,-1,1)+1)/2.

    两模型使用**同一仿射**, 不做 joint 全局拉伸, 同一时刻纵坐标可直接比大小,
    且与常见「0~1 注意力权重」图示更一致 (负相关接近 0, 强正相关接近 1)."""
    x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
    x = np.clip(x, -1.0, 1.0)
    return ((x + 1.0) * 0.5).astype(np.float32)


def find_sample_by_vid(dataset, vid):
    """在给定 Grounding 数据集中按 vid 定位样本; 命中返回 (idx, label)."""
    for idx in range(len(dataset)):
        anno = dataset.label[idx]
        if str(anno.get('vid', '')) == str(vid):
            return idx, anno
    raise KeyError(f'vid={vid!r} 未在当前数据集中找到')


def _build_dataset_no_loader(cfg, split_key):
    """从 cfg.data[split_key] 构建数据集 (去掉 loader, 避免 DataLoader 依赖)."""
    sub = deepcopy(cfg.data[split_key])
    sub.pop('loader', None)
    return build_dataset(sub)


def resolve_dataset_for_vid(cfg, vid, split):
    """根据 split 选择 train/val 数据集并定位 vid.

    split:
        - 'train' | 'val': 仅在对应 split 中查找;
        - 'auto': 先 val, 找不到再 train.
    返回 (dataset, idx, anno, split_used).
    """
    order = []
    if split == 'auto':
        order = ['val', 'train']
    elif split == 'train':
        order = ['train']
    elif split == 'val':
        order = ['val']
    else:
        raise ValueError(f'未知 --split={split!r}, 请使用 train / val / auto')

    last_err = None
    for sk in order:
        if sk not in cfg.data:
            continue
        ds = _build_dataset_no_loader(cfg, sk)
        # Grounding 在 __init__ 里保存了 label_path, 便于确认「到底在读哪个 jsonl」
        lp = getattr(ds, 'label_path', '(unknown)')
        print(f'[info] 查找 vid={vid!r} 于划分 {sk!r}, label_path={lp}')
        try:
            idx, anno = find_sample_by_vid(ds, vid)
            return ds, idx, anno, sk
        except KeyError as e:
            last_err = e
            print(f'[info]   -> 未命中, 继续下一划分')
            continue

    raise KeyError(
        f'vid={vid!r} 在 {order} 中均未找到. '
        f'若该样本只在训练集, 请使用 --split train 或 --split auto.'
    ) from last_err


def collate_single(sample):
    """将 dataset[idx] 的 DataContainer 包成 batch=1 的可前向 dict.
    模型 forward 内部会自动解包 DataContainer; 这里我们只需保证张量在 CPU/GPU
    上是一维多一层 batch 维度的形态.
    """
    out = {}
    for k, v in sample.items():
        data = v.data if hasattr(v, 'data') else v
        if isinstance(data, torch.Tensor):
            out[k] = data.unsqueeze(0)  # 增加 batch 维
        else:
            out[k] = [data]              # 非张量 (label/duration/fps) 用 list 包装
    return out


def to_device(batch, device):
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(device, non_blocking=True)
    return batch


def unwrap_model(model):
    """剥离 NNDataParallel / DataParallel / DDP 等包装, 得到真正的 R2Tuning.

    nncore 的 build_model 在检测到多 GPU 时可能返回带 ``.module`` 的包装器,
    此时 ``model.adapter`` 不存在, 需用 ``model.module.adapter``."""
    m = model
    while hasattr(m, 'module'):
        inner = m.module
        if not isinstance(inner, torch.nn.Module):
            break
        m = inner
    return m


def build_full_model(cfg, with_pin: bool):
    """根据 config 构造模型. with_pin=False 时丢弃 pin_cfg 以匹配 SDST baseline."""
    model_cfg = deepcopy(cfg.model)
    if not with_pin:
        model_cfg.pop('pin_cfg', None)
    return build_model(model_cfg, dist=False).eval()


def _assert_file(path: str, flag: str) -> str:
    """检查路径非占位且文件存在, 避免把文档里的 ``...`` 当成真实路径."""
    p = (path or '').strip()
    if not p or p == '...':
        raise SystemExit(
            f'无效的 {flag}: 路径为空或为占位符 "..."; 请填写服务器上 **真实存在的** 文件绝对路径.'
        )
    if not os.path.isfile(p):
        raise SystemExit(f'{flag} 文件不存在 (请检查路径与挂载): {p}')
    return p


# ---------------------------------------------------------------------------
# 3) 主流程: saliency (图1) / cross-att 钩子
# ---------------------------------------------------------------------------
def run_one_saliency(model, batch, device, tag: str) -> np.ndarray:
    """与图1一致: ``pred_sal_scores[-1]`` -> 逐帧文本-视频余弦相似度 [T]."""
    core = unwrap_model(model)
    with torch.no_grad():
        out = core(to_device(batch, device), mode='test')
    if not isinstance(out, dict) or '_out' not in out or 'saliency' not in out['_out']:
        raise KeyError(
            'forward 未返回 _out["saliency"]; 请确认 mode=test、batch=1 且模型为 R2Tuning.'
        )
    curve = out['_out']['saliency'].detach().float().cpu().numpy().reshape(-1)
    curve = curve.astype(np.float32)
    print(
        f'[diag] {tag} saliency(raw cos, T={curve.shape[0]}): min={curve.min():.6g}, '
        f'max={curve.max():.6g}, mean={curve.mean():.6g}, std={curve.std():.6g}',
        flush=True,
    )
    return curve


def run_one_crossatt(model, batch, device, text_reduce: str, tag: str) -> np.ndarray:
    """adapter.tem.cross_att 的 softmax 权重经聚合 -> [T_video]."""
    core = unwrap_model(model)
    target_module = core.adapter.tem.cross_att
    capturer = CrossAttnCapturer(target_module)
    try:
        with torch.no_grad():
            _ = core(to_device(batch, device), mode='test')
        curve = capturer.reduce_to_video_curve(text_reduce=text_reduce)
    finally:
        capturer.remove()

    curve = curve.astype(np.float32).reshape(-1)
    print(
        f'[diag] {tag} cross-att agg(raw): min={curve.min():.6g}, max={curve.max():.6g}, '
        f'mean={curve.mean():.6g}, std={curve.std():.6g}, len={curve.shape[0]}',
        flush=True,
    )
    return curve


def run_one(
    model,
    batch,
    device,
    signal: str,
    text_reduce: str,
    tag: str,
) -> np.ndarray:
    if signal == 'saliency':
        return run_one_saliency(model, batch, device, tag=tag)
    if signal == 'crossatt':
        return run_one_crossatt(model, batch, device, text_reduce=text_reduce, tag=tag)
    raise ValueError(f'未知 --signal={signal!r}, 请使用 saliency 或 crossatt')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True,
                        help='nncore config 路径, 如 configs/charades/sdst_charades.py')
    parser.add_argument('--ours-ckpt', required=True)
    parser.add_argument('--baseline-ckpt', required=True)
    parser.add_argument('--vid', default='0J5T4')
    parser.add_argument(
        '--split',
        default='auto',
        choices=('train', 'val', 'auto'),
        help='样本所在划分: train / val; auto=先 val 再 train (适合 0J5T4 等仅在 train 的 vid)',
    )
    parser.add_argument('--out-dir', default='visual')
    parser.add_argument(
        '--signal',
        default='saliency',
        choices=('saliency', 'crossatt'),
        help='saliency=与图1一致: pred_sal_scores[-1] 逐帧余弦(默认); '
        'crossatt=adapter.tem.cross_att 权重聚合',
    )
    parser.add_argument(
        '--text-reduce',
        default='max',
        choices=('mean', 'max'),
        help='仅 --signal crossatt 有效: 文本维 mean 或 max',
    )
    parser.add_argument(
        '--score-scale',
        default='auto',
        choices=('auto', 'fixed01', 'joint'),
        help='写入 *_score.npy: auto=saliency 用 fixed01、crossatt 用 joint; '
        'fixed01=(clip(cos,-1,1)+1)/2; joint=两曲线联合 min-max',
    )
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    _assert_file(args.config, '--config')
    _assert_file(args.ours_ckpt, '--ours-ckpt')
    _assert_file(args.baseline_ckpt, '--baseline-ckpt')

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = nncore.Config.from_file(args.config)
    device = torch.device(args.device)
    print(f'[info] --signal={args.signal}' + (
        ' (pred_sal_scores[-1] 逐帧余弦, 对齐图1式曲线)' if args.signal == 'saliency'
        else ' (adapter.tem.cross_att 聚合)'
    ), flush=True)

    # ---------------- 数据集 & 样本定位 ----------------
    dataset, idx, anno, split_used = resolve_dataset_for_vid(cfg, args.vid, args.split)
    print(f'[info] split={split_used}  hit sample idx={idx}, vid={anno["vid"]}, '
          f'qid={anno.get("qid")}, duration={anno.get("duration")}, '
          f'gt={anno.get("relevant_windows")}')

    if args.score_scale == 'auto':
        score_scale = 'fixed01' if args.signal == 'saliency' else 'joint'
    else:
        score_scale = args.score_scale
    if args.signal == 'crossatt' and score_scale == 'fixed01':
        print(
            '[warn] crossatt 的 raw 并非 cos∈[-1,1], fixed01 映射可能失真; 建议 --score-scale joint',
            flush=True,
        )
    print(f'[info] --score-scale={score_scale} (写入 baseline_score.npy / ours_score.npy)', flush=True)

    sample = dataset[idx]
    batch = collate_single(sample)

    # ---------------- 模型 1: Ours (含 PIN) ----------------
    print('[info] building Ours model (with PIN) ...')
    ours = build_full_model(cfg, with_pin=True).to(device)
    load_checkpoint(ours, args.ours_ckpt, map_location='cpu', strict=False)
    ours_raw = run_one(
        ours, deepcopy(batch), device,
        signal=args.signal,
        text_reduce=args.text_reduce,
        tag='Ours',
    )
    np.save(os.path.join(args.out_dir, 'ours_score_raw.npy'), ours_raw)
    print(f'[ok] ours_score_raw.npy saved, shape={ours_raw.shape}')
    del ours
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    # ---------------- 模型 2: Baseline (SDST, 无 PIN) ----------------
    print('[info] building Baseline model (no PIN) ...')
    baseline = build_full_model(cfg, with_pin=False).to(device)
    load_checkpoint(baseline, args.baseline_ckpt, map_location='cpu', strict=False)
    baseline_raw = run_one(
        baseline, deepcopy(batch), device,
        signal=args.signal,
        text_reduce=args.text_reduce,
        tag='Baseline',
    )
    np.save(os.path.join(args.out_dir, 'baseline_score_raw.npy'), baseline_raw)
    print(f'[ok] baseline_score_raw.npy saved, shape={baseline_raw.shape}')

    if score_scale == 'fixed01':
        ours_j = cosine_alignment_01(ours_raw)
        baseline_j = cosine_alignment_01(baseline_raw)
        lo, hi = None, None
        np.save(os.path.join(args.out_dir, 'ours_score.npy'), ours_j)
        np.save(os.path.join(args.out_dir, 'baseline_score.npy'), baseline_j)
        print(
            '[ok] fixed01: (clip(cos,-1,1)+1)/2 -> *_score.npy '
            '(两模型同一映射、无 joint 极值拉伸, 纵轴可比)',
            flush=True,
        )
    else:
        ours_j, baseline_j, lo, hi = joint_minmax_norm(ours_raw, baseline_raw)
        np.save(os.path.join(args.out_dir, 'ours_score.npy'), ours_j)
        np.save(os.path.join(args.out_dir, 'baseline_score.npy'), baseline_j)
        print(
            f'[ok] joint min-max: lo={lo:.6g}, hi={hi:.6g} -> *_score.npy '
            f'(shape={ours_j.shape})',
            flush=True,
        )

    # 同时输出 meta, 便于绘图脚本读取
    meta = {
        'vid': anno['vid'],
        'qid': anno.get('qid'),
        'split': split_used,
        'duration': float(anno.get('duration', 0.0)),
        'gt_windows': anno.get('relevant_windows', []),
        'query': anno.get('query', ''),
        'signal': args.signal,
        'score_scale': score_scale,
        'text_reduce': args.text_reduce if args.signal == 'crossatt' else None,
        'score_files': {
            'raw': ('baseline_score_raw.npy', 'ours_score_raw.npy'),
            'plot01': ('baseline_score.npy', 'ours_score.npy'),
        },
        'joint_minmax_lo': lo,
        'joint_minmax_hi': hi,
    }
    np.save(os.path.join(args.out_dir, 'meta.npy'), meta, allow_pickle=True)
    print(f'[ok] meta.npy saved: {meta}')


if __name__ == '__main__':
    main()
