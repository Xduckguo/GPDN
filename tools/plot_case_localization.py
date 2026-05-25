#!/usr/bin/env python3
"""离线绘制单个 case 的「时间轴定位置信度曲线」, 用来直观体现第三章方法的优势.

为什么不用 extract_attn.py?
- extract_attn.py 需要重新载入两份 checkpoint 在 GPU 上前向, 出图周期长;
- 论文 3.1 节最直接的「干扰被纠正」证据其实落在 **最终预测分布** 上:
  SDST 的 top-K 窗口集中在视觉同构干扰段, 而 Ours 的 top-K 集中在 GT 段.

本脚本只读 submission jsonl + GT, 画 **Top-K 窗 × 置信度 → 时间轴包络**（与 ``pred_relevant_windows`` 一致）。

默认仅 **双曲线、横纵坐标、图例**；图例默认在 **坐标轴上方（轴外）**，不占用绘图区，
避免与曲线重叠；也可用 ``--legend-loc`` 改为轴外下方、轴外右侧或角点。

需要旧版装饰时加：

  --show-regions     浅绿 GT + 橙色干扰带（干扰仍按 SDST top-1 与 GT 不相交启发式）
  --show-top1-bars   顶部 SDST/Ours top-1 矩形条
  --title "..."      单行标题

**另一张图**（逐帧 saliency / 跨模态曲线）请用 ``tools/visualize/extract_attn.py`` 生成 npy 后
``tools/visualize/plot_attn.py`` 绘制（默认与本书脚本同为极简样式；加 ``--full-decor`` 恢复 GT/干扰与标题）。

每个模型的时间轴包络由其 top-K 预测窗口 ``pred_relevant_windows`` 生成（与评测 dump
排序一致），两种展开方式（``--envelope``）:

  gaussian: 每窗为高斯钟形 × 置信度, FWHM = 窗长, 再逐时刻 max —— 曲线光滑、便于对比.
  rect (默认): 窗内常值 = 该窗 score, 窗外为 0, 再逐时刻 max —— **与「Top-K 窗 × 置信度」字面完全一致**,
        包络在窗边界处呈平台/阶梯, 更贴近解码器候选本身.

纵轴 ``--y-norm``:
  joint: 两模型联合 min-max -> [0,1]（默认, 跨模型可比）.
  none: 不归一化, 纵轴为原始 score（仅单模型或需看绝对置信度时用）.
  each: 两曲线各自 min-max（不推荐写论文, 仅排查用）.

用法:
  python tools/plot_case_localization.py \\
      --ours-jsonl ours_submission.jsonl \\
      --sdst-jsonl hl_test_submission.jsonl \\
      --gt-jsonl   data/charades/charades_test.jsonl \\
      --qid <qid> \\
      --envelope gaussian --y-norm joint \\
      --out visual/topk_envelope.png

仅画一条模型曲线（例如只画 Ours）::
  python tools/plot_case_localization.py \\
      --ours-jsonl ours_submission.jsonl --no-baseline \\
      --gt-jsonl data/charades/charades_test.jsonl --qid test0 \\
      --envelope rect --out visual/ours_envelope.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def load_jsonl(filename):
    """避免 from datasets.eval.utils 触发 nncore 依赖; 内联 jsonl 读取."""
    with open(filename, 'r', encoding='utf-8') as f:
        return [json.loads(l.strip('\n')) for l in f.readlines()]


def _index_by_qid(rows: List[Dict[str, Any]]) -> Dict[Any, Dict[str, Any]]:
    return {r['qid']: r for r in rows}


def windows_to_curve_gaussian(windows: List[List[float]],
                              time_axis: np.ndarray,
                              topk: int,
                              min_sigma: float = 0.25) -> np.ndarray:
    """高斯展开: score(t) = max_k c_k * exp(-((t-mid_k)/sigma_k)^2)."""
    curve = np.zeros_like(time_axis, dtype=np.float32)
    if not windows:
        return curve
    for w in windows[:topk]:
        s, e = float(w[0]), float(w[1])
        c = float(w[2]) if len(w) >= 3 else 1.0
        if e <= s or c <= 0:
            continue
        mid = 0.5 * (s + e)
        sigma = max(min_sigma, (e - s) / (2.0 * (2.0 * np.log(2.0)) ** 0.5))
        bump = c * np.exp(-((time_axis - mid) / sigma) ** 2)
        curve = np.maximum(curve, bump.astype(np.float32))
    return curve


def windows_to_curve_rect(windows: List[List[float]],
                          time_axis: np.ndarray,
                          topk: int) -> np.ndarray:
    """矩形窗包络: score(t) = max_{k: t in [s_k,e_k]} c_k, 否则 0.

    与 ``pred_relevant_windows`` 的「窗 × 置信度」字面一致, 无高斯平滑.
    """
    curve = np.zeros_like(time_axis, dtype=np.float32)
    if not windows:
        return curve
    for w in windows[:topk]:
        s, e = float(w[0]), float(w[1])
        c = float(w[2]) if len(w) >= 3 else 1.0
        if e <= s or c <= 0:
            continue
        inside = (time_axis >= s) & (time_axis <= e)
        curve = np.where(inside, np.maximum(curve, np.float32(c)), curve)
    return curve


def windows_to_curve(windows: List[List[float]],
                     time_axis: np.ndarray,
                     topk: int,
                     envelope: str = 'gaussian',
                     min_sigma: float = 0.25) -> np.ndarray:
    if envelope == 'gaussian':
        return windows_to_curve_gaussian(windows, time_axis, topk, min_sigma)
    if envelope == 'rect':
        return windows_to_curve_rect(windows, time_axis, topk)
    raise ValueError(f"未知 envelope={envelope!r}, 请用 gaussian 或 rect")


def joint_minmax(a: np.ndarray, b: np.ndarray,
                 eps: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    lo = min(float(a.min()), float(b.min()))
    hi = max(float(a.max()), float(b.max()))
    if hi - lo < eps:
        return np.full_like(a, 0.5), np.full_like(b, 0.5)
    return (a - lo) / (hi - lo), (b - lo) / (hi - lo)


def each_minmax(a: np.ndarray, b: np.ndarray,
                eps: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    def _one(x):
        lo, hi = float(x.min()), float(x.max())
        if hi - lo < eps:
            return np.full_like(x, 0.5)
        return (x - lo) / (hi - lo)

    return _one(a), _one(b)


def single_minmax(a: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < eps:
        return np.full_like(a, 0.5)
    return ((a - lo) / (hi - lo)).astype(np.float32)


def detect_distractor(sdst_pred: List[float], gt_windows: List[List[float]],
                      duration: float, min_gap_ratio: float = 0.02
                      ) -> Tuple[float, float] | None:
    """若 SDST 的 top-1 与所有 GT 都不相交、且间隔 > 阈值, 视为视觉同构干扰片段."""
    s, e = float(sdst_pred[0]), float(sdst_pred[1])
    for g in gt_windows:
        gs, ge = float(g[0]), float(g[1])
        if not (e < gs or s > ge):  # 有交集
            return None
    if min(abs(s - g[1]) for g in gt_windows) / max(1.0, duration) < min_gap_ratio \
       and min(abs(e - g[0]) for g in gt_windows) / max(1.0, duration) < min_gap_ratio:
        return None
    return (s, e)


def legend_axes_kwargs(
    legend_loc: str,
    *,
    two_curves: bool,
) -> tuple[dict, bool]:
    """构造 ax.legend 的 kwargs；返回 (kwargs, legend_outside_axes).

    legend_outside_axes=True 时须 leg.set_in_layout(False)，且 savefig 传 bbox_extra_artists.
    """
    ncol = 2 if two_curves else 1
    if legend_loc == 'outside_bottom':
        return {
            'loc': 'upper center',
            'bbox_to_anchor': (0.5, -0.20),
            'ncol': ncol,
            'columnspacing': 1.35,
        }, True
    if legend_loc == 'outside_right':
        return {
            'loc': 'center left',
            'bbox_to_anchor': (1.02, 0.52),
            'ncol': 1,
            'labelspacing': 0.6,
        }, True
    if legend_loc == 'outside_top':
        return {
            'loc': 'lower center',
            'bbox_to_anchor': (0.5, 1.06),
            'ncol': ncol,
            'columnspacing': 1.25,
        }, True
    inside = {
        'upper_left': dict(loc='upper left'),
        'upper_right': dict(loc='upper right'),
        'lower_left': dict(loc='lower left'),
        'lower_right': dict(loc='lower right'),
    }[legend_loc]
    return inside, False


def main():
    p = argparse.ArgumentParser(
        description='Top-K 预测窗 × 窗置信度 → 时间轴包络 (来自 pred_relevant_windows)')
    p.add_argument('--ours-jsonl', required=True)
    p.add_argument(
        '--sdst-jsonl', default=None,
        help='Baseline (SDST) submission jsonl; 与 --no-baseline 二选一')
    p.add_argument('--baseline-jsonl', default=None,
                   help='同 --sdst-jsonl, 便于记名')
    p.add_argument('--no-baseline', action='store_true',
                   help='与省略 --sdst-jsonl 等价, 只画 ours')
    p.add_argument('--gt-jsonl', required=True)
    p.add_argument('--qid', required=True, help='find_better_*.py top-1 输出的 qid')
    p.add_argument('--topk', type=int, default=10,
                   help='用每个模型 top-K 个预测窗口构建包络 (默认 10)')
    p.add_argument(
        '--envelope', choices=('gaussian', 'rect'), default='rect',
        help='rect=窗内常值×score(与 dump 字面一致); gaussian=高斯平滑 (默认 rect)')
    p.add_argument(
        '--y-norm', choices=('joint', 'none', 'each'), default='joint',
        help='joint=两曲线联合 min-max; none=原始 score; each=各自 min-max')
    p.add_argument('--num-samples', type=int, default=600,
                   help='时间轴采样点数 (默认 600)')
    p.add_argument('--min-sigma', type=float, default=0.25,
                   help='仅 gaussian: 高斯 sigma 下限 (秒)')
    p.add_argument('--out', default='visual/case_localization.png')
    p.add_argument('--title', default=None, help='单行标题；默认不画标题')
    p.add_argument(
        '--show-regions', action='store_true',
        help='绘制 GT 浅绿区与（若可判定）SDST 干扰橙色区')
    p.add_argument(
        '--show-top1-bars', action='store_true',
        help='在图顶部绘制 SDST/Ours 的 top-1 时间窗色块（默认关闭）')
    p.add_argument(
        '--legend-loc',
        default='outside_top',
        choices=(
            'outside_top',
            'outside_bottom',
            'outside_right',
            'upper_left',
            'upper_right',
            'lower_left',
            'lower_right',
        ),
        help='图例位置；默认 outside_top（轴外上方横排，不挡曲线）；'
             'outside_bottom=轴外下方；outside_right=轴外右侧',
    )
    args = p.parse_args()

    sdst_path = args.sdst_jsonl or args.baseline_jsonl
    use_baseline = (not args.no_baseline) and bool(sdst_path)
    if use_baseline and not os.path.isfile(sdst_path):
        raise FileNotFoundError(f'找不到 baseline: {sdst_path}')

    ours = _index_by_qid(load_jsonl(args.ours_jsonl))
    sdst: Dict[Any, Dict[str, Any]] = {}
    if use_baseline:
        sdst = _index_by_qid(load_jsonl(sdst_path))
    gt = _index_by_qid(load_jsonl(args.gt_jsonl))

    # qid 在 charades 是字符串 (如 "test0"), 在 qvh 是 int; 做容错匹配
    qid = args.qid
    if qid not in gt:
        try:
            qid = int(qid)
        except ValueError:
            pass
    if qid not in gt or qid not in ours:
        raise KeyError(f'qid={qid!r} 在 gt 或 ours 中找不到')
    if use_baseline and qid not in sdst:
        raise KeyError(f'qid={qid!r} 在 baseline submission 中找不到')

    gt_rec = gt[qid]
    duration = float(gt_rec['duration'])
    gt_windows = gt_rec['relevant_windows']
    query = gt_rec.get('query', '')
    vid = gt_rec.get('vid', '')

    ours_pred = ours[qid]['pred_relevant_windows']
    sdst_pred = sdst[qid]['pred_relevant_windows'] if use_baseline else []

    time_axis = np.linspace(0.0, duration, args.num_samples)
    ours_raw = windows_to_curve(
        ours_pred, time_axis, topk=args.topk,
        envelope=args.envelope, min_sigma=args.min_sigma,
    )
    if use_baseline:
        sdst_raw = windows_to_curve(
            sdst_pred, time_axis, topk=args.topk,
            envelope=args.envelope, min_sigma=args.min_sigma,
        )
    else:
        sdst_raw = None

    if args.y_norm == 'joint' and use_baseline:
        ours_n, sdst_n = joint_minmax(ours_raw, sdst_raw)
    elif args.y_norm == 'each' and use_baseline:
        ours_n, sdst_n = each_minmax(ours_raw, sdst_raw)
    elif args.y_norm == 'none' and use_baseline:
        ours_n, sdst_n = ours_raw.astype(np.float32), sdst_raw.astype(np.float32)
    elif not use_baseline:
        if args.y_norm == 'none':
            ours_n = ours_raw.astype(np.float32)
        else:
            ours_n = single_minmax(ours_raw)
        sdst_n = None
    else:
        raise ValueError(f'无效组合: y_norm={args.y_norm!r}, use_baseline={use_baseline}')

    distractor_meta = None
    if use_baseline:
        distractor_meta = detect_distractor(sdst_pred[0], gt_windows, duration)
    distractor = distractor_meta if (use_baseline and args.show_regions) else None

    # ----------------- 绘图（默认极简：双曲线 + 坐标轴 + 图例）-----------------
    import matplotlib.pyplot as plt

    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except OSError:
        pass
    plt.rcParams.update({
        'font.size': 11,
        'axes.titlesize': 12,
        'axes.labelsize': 12,
        'legend.fontsize': 10,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'axes.linewidth': 0.9,
        'grid.linewidth': 0.7,
    })

    fig, ax = plt.subplots(
        figsize=(10.0, 4.25),
        dpi=180,
        constrained_layout=True,
    )

    if args.show_regions:
        for i, (s, e) in enumerate(gt_windows):
            ax.axvspan(s, e, color='#C8E6C9', alpha=0.45,
                       label='Ground truth' if i == 0 else None, zorder=0)
        if distractor is not None:
            ds, de = distractor
            ax.axvspan(ds, de, color='#FFE0B2', alpha=0.5,
                       label='Distractor (SDST top-1)', zorder=0)

    if use_baseline:
        ax.plot(
            time_axis, sdst_n, color='#C0392B', linestyle='--', linewidth=2.0,
            label='Baseline (SDST)', zorder=2, antialiased=True,
        )
        ax.plot(
            time_axis, ours_n, color='#2471A3', linestyle='-', linewidth=2.2,
            label='Ours', zorder=3, antialiased=True,
        )
    else:
        ax.plot(
            time_axis, ours_n, color='#2471A3', linestyle='-', linewidth=2.2,
            label='Ours', zorder=2, antialiased=True,
        )

    if args.show_top1_bars and use_baseline:
        curve_max = float(max(ours_n.max(), sdst_n.max(), 1e-6))
        if args.y_norm == 'none':
            bar_h = max(curve_max * 0.04, 0.012)
            y_top = curve_max * 1.04
        else:
            bar_h = 0.045
            y_top = 1.01
        op = sdst_pred[0]
        ax.add_patch(
            plt.Rectangle(
                (op[0], y_top), op[1] - op[0], bar_h,
                facecolor='#C0392B', edgecolor='white', linewidth=0.4,
                alpha=0.88, zorder=4, clip_on=False,
            ))
        y_top2 = y_top + bar_h + 0.008
        op = ours_pred[0]
        ax.add_patch(
            plt.Rectangle(
                (op[0], y_top2), op[1] - op[0], bar_h,
                facecolor='#2471A3', edgecolor='white', linewidth=0.4,
                alpha=0.88, zorder=4, clip_on=False,
            ))
        y_extra = y_top2 + bar_h * 1.5
    else:
        y_extra = None

    ax.set_xlim(0, duration)
    ax.set_xlabel('Time (s)')

    if args.y_norm == 'none':
        ax.set_ylabel('Envelope score')
        ymax_data = float(max(ours_n.max(), sdst_n.max() if use_baseline else 0.0, 1e-6))
        y_hi = ymax_data * 1.06 if y_extra is None else max(y_extra, ymax_data * 1.02)
        ax.set_ylim(-0.02 * ymax_data, y_hi)
    else:
        if args.y_norm == 'joint' and use_baseline:
            ax.set_ylabel('Normalized score (joint min–max)')
        else:
            ax.set_ylabel('Normalized score')
        y_hi = 1.02 if y_extra is None else max(y_extra, 1.02)
        ax.set_ylim(-0.02, y_hi)

    ax.grid(True, linestyle=':', alpha=0.55, zorder=1)
    ax.set_axisbelow(True)

    _leg_kw, _leg_outside = legend_axes_kwargs(
        args.legend_loc, two_curves=use_baseline,
    )

    leg = ax.legend(
        frameon=True,
        fancybox=False,
        edgecolor='#BBBBBB',
        framealpha=0.96,
        borderpad=0.55,
        labelspacing=0.35,
        handlelength=2.2,
        handletextpad=0.5,
        **_leg_kw,
    )
    leg.get_frame().set_linewidth(0.6)
    if _leg_outside:
        leg.set_in_layout(False)

    if args.title:
        ax.set_title(args.title, pad=10)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    _save_kw = dict(bbox_inches='tight', pad_inches=0.28, facecolor='white')
    if _leg_outside:
        _save_kw['bbox_extra_artists'] = (leg,)
        if args.legend_loc == 'outside_top':
            _save_kw['pad_inches'] = 0.52
        elif args.legend_loc == 'outside_bottom':
            _save_kw['pad_inches'] = 0.52
        elif args.legend_loc == 'outside_right':
            _save_kw['pad_inches'] = 0.42
        else:
            _save_kw['pad_inches'] = 0.38
    fig.savefig(args.out, **_save_kw)
    plt.close(fig)
    print(f'[ok] figure saved -> {args.out}')

    # 顺手把数值落盘, 方便论文图重绘
    npz_path = os.path.splitext(args.out)[0] + '.npz'
    save_kw = dict(
        time_axis=time_axis,
        ours_curve=ours_n,
        ours_raw=ours_raw,
        gt_windows=np.array(gt_windows, dtype=np.float32),
        ours_pred=np.array(ours_pred, dtype=np.float32),
        meta=np.array(json.dumps(
            {'qid': qid, 'vid': vid, 'duration': duration, 'query': query,
             'distractor': distractor_meta, 'envelope': args.envelope,
             'topk': args.topk, 'y_norm': args.y_norm,
             'show_regions': args.show_regions, 'show_top1_bars': args.show_top1_bars},
            ensure_ascii=False), dtype=object),
    )
    if use_baseline:
        save_kw['sdst_curve'] = sdst_n
        save_kw['sdst_raw'] = sdst_raw
        save_kw['sdst_pred'] = np.array(sdst_pred, dtype=np.float32)
    np.savez(npz_path, **save_kw)
    print(f'[ok] arrays saved -> {npz_path}')


if __name__ == '__main__':
    main()
