#!/usr/bin/env python3
"""绘制第四章「全局先验提示池 (PromptPool)」方法有效性的案例研究图.

展示 2 个典型案例（语义稀疏查询 + 第三章失败 + 第四章成功），
直接对应论文 4.1 节所述"语义稀疏查询导致注意力偏移"的问题及 PromptPool 的纠正效果。

图表布局 (论文用, 2 行):
┌──────────────────────────────────────────────────────────────────────────┐
│ Case 1  Query: "..."  vid=XXXXX  dur=58.4s  IoU: CH3=0.00 → CH4=0.65    │
│  Norm  ┤  ── GPDN (Ours·CH4)   -- PIN-only (CH3)   ▓ Ground Truth       │
│  Score ┤  ___                                                             │
│   1.0  ┼ /   \                                                            │
│        │/     \__                                 (GT)                    │
│   0.0  ┴──────────────────────────────────────────────────               │
│        0   5   10  15  20  25  30  35  40  45  50  55s                   │
│  CH3:  [══════════════════]   (top-1 pred, red bar)                      │
│  CH4:                                    [═════════] (top-1 pred, blue)  │
│  GT:                                       [══════════]                  │
├──────────────────────────────────────────────────────────────────────────┤
│ Case 2  Query: "..."  ...（同上布局）                                     │
└──────────────────────────────────────────────────────────────────────────┘

曲线来源:「Top-K 预测窗 × 窗置信度」包络（与 submission 的 pred_relevant_windows 一致）。
- gaussian 模式: 高斯平滑, 曲线更光滑, 峰谷对比明显, 适合论文展示。
- rect 模式: 矩形展开, 与 dump 输出字面一致。

用法:
  # 方法一: 读取 find_best_cases_chapter4.py 输出的 JSON（推荐）:
  python tools/plot_chapter4_casestudy.py \\
      --cases-json visual/chapter4_cases.json \\
      --ch4-jsonl  gpdn_ch4_submission.jsonl \\
      --ch3-jsonl  pin_only_ch3_submission.jsonl \\
      --gt-jsonl   data/charades/charades_test.jsonl \\
      --out        visual/chapter4_casestudy.png

  # 方法二: 手动指定 2 个 qid:
  python tools/plot_chapter4_casestudy.py \\
      --qids test2301 test2302 \\
      --ch4-jsonl  gpdn_ch4_submission.jsonl \\
      --ch3-jsonl  pin_only_ch3_submission.jsonl \\
      --gt-jsonl   data/charades/charades_test.jsonl \\
      --out        visual/chapter4_casestudy.png

  # 使用 gaussian 曲线（更平滑, 更适合论文）:
  python tools/plot_chapter4_casestudy.py \\
      --cases-json visual/chapter4_cases.json \\
      --ch4-jsonl  gpdn_ch4_submission.jsonl \\
      --ch3-jsonl  pin_only_ch3_submission.jsonl \\
      --gt-jsonl   data/charades/charades_test.jsonl \\
      --envelope gaussian --topk 10 \\
      --out        visual/chapter4_casestudy_gaussian.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------

def load_jsonl(filename: str) -> List[Dict[str, Any]]:
    with open(filename, 'r', encoding='utf-8') as f:
        return [json.loads(line.strip('\n')) for line in f]


def index_by_qid(rows: List[Dict[str, Any]]) -> Dict[Any, Dict[str, Any]]:
    return {r['qid']: r for r in rows}


def coerce_qid(qid_str: str, gt: Dict) -> Any:
    """Charades qid 是字符串 (如 "test2301"), 做类型容错."""
    if qid_str in gt:
        return qid_str
    try:
        k = int(qid_str)
        if k in gt:
            return k
    except ValueError:
        pass
    return qid_str


# ---------------------------------------------------------------------------
# 置信度曲线构建
# ---------------------------------------------------------------------------

def _curve_gaussian(windows: List[List[float]], time_axis: np.ndarray,
                    topk: int, min_sigma: float = 0.3) -> np.ndarray:
    curve = np.zeros_like(time_axis, dtype=np.float32)
    for w in windows[:topk]:
        s, e = float(w[0]), float(w[1])
        c = float(w[2]) if len(w) >= 3 else 1.0
        if e <= s or c <= 0:
            continue
        mid = 0.5 * (s + e)
        sigma = max(min_sigma, (e - s) / (2.0 * (2.0 * np.log(2)) ** 0.5))
        bump = c * np.exp(-((time_axis - mid) / sigma) ** 2)
        curve = np.maximum(curve, bump.astype(np.float32))
    return curve


def _curve_rect(windows: List[List[float]], time_axis: np.ndarray,
                topk: int) -> np.ndarray:
    curve = np.zeros_like(time_axis, dtype=np.float32)
    for w in windows[:topk]:
        s, e = float(w[0]), float(w[1])
        c = float(w[2]) if len(w) >= 3 else 1.0
        if e <= s or c <= 0:
            continue
        inside = (time_axis >= s) & (time_axis <= e)
        curve = np.where(inside, np.maximum(curve, np.float32(c)), curve)
    return curve


def build_curve(windows: List[List[float]], time_axis: np.ndarray,
                topk: int = 10, envelope: str = 'gaussian',
                min_sigma: float = 0.3) -> np.ndarray:
    if envelope == 'gaussian':
        return _curve_gaussian(windows, time_axis, topk, min_sigma)
    return _curve_rect(windows, time_axis, topk)


def joint_minmax(a: np.ndarray, b: np.ndarray,
                 eps: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    lo = min(float(a.min()), float(b.min()))
    hi = max(float(a.max()), float(b.max()))
    if hi - lo < eps:
        return np.full_like(a, 0.5), np.full_like(b, 0.5)
    return (a - lo) / (hi - lo), (b - lo) / (hi - lo)


def compute_iou(pred: List[float], gts: List[List[float]]) -> float:
    """top-1 预测与所有 GT 中最大 IoU."""
    ps, pe = float(pred[0]), float(pred[1])
    best = 0.0
    for g in gts:
        gs, ge = float(g[0]), float(g[1])
        inter = max(0.0, min(pe, ge) - max(ps, gs))
        union = (pe - ps) + (ge - gs) - inter
        if union > 0:
            best = max(best, inter / union)
    return best


def detect_distractor(ch3_pred: List[float], gt_windows: List[List[float]],
                      duration: float,
                      min_gap_ratio: float = 0.02) -> Optional[Tuple[float, float]]:
    """若 CH3 top-1 与所有 GT 不相交且间隔 > 阈值, 视为视觉干扰片段."""
    s, e = float(ch3_pred[0]), float(ch3_pred[1])
    for g in gt_windows:
        gs, ge = float(g[0]), float(g[1])
        if not (e < gs or s > ge):
            return None   # 有交集
    if (min(abs(s - g[1]) for g in gt_windows) / max(1.0, duration) < min_gap_ratio
            and min(abs(e - g[0]) for g in gt_windows) / max(1.0, duration) < min_gap_ratio):
        return None
    return (s, e)


# ---------------------------------------------------------------------------
# 绘图核心: 单个 case 渲染到给定 axes 对
# ---------------------------------------------------------------------------

def render_case(
    ax_curve,
    ax_bars,
    *,
    time_axis: np.ndarray,
    ch4_curve: np.ndarray,
    ch3_curve: np.ndarray,
    gt_windows: List[List[float]],
    ch4_pred_top1: List[float],
    ch3_pred_top1: List[float],
    iou_ch4: float,
    iou_ch3: float,
    query: str,
    vid: str,
    duration: float,
    case_label: str = 'Case',
    show_distractor: bool = True,
    show_sparsity: bool = True,
    sparsity_score: Optional[float] = None,
    legend_only_first: bool = False,
    draw_legend: bool = True,
) -> None:
    """将一个 case 绘制到 ax_curve (曲线) + ax_bars (预测条) 两个 Axes 上."""

    # ── 背景色块 ──────────────────────────────────────────────────
    for i, (gs, ge) in enumerate(gt_windows):
        ax_curve.axvspan(gs, ge, color='#C8E6C9', alpha=0.45,
                         label='Ground truth' if i == 0 else None, zorder=0)

    if show_distractor and ch3_pred_top1:
        dist = detect_distractor(ch3_pred_top1, gt_windows, duration)
        if dist is not None:
            ds, de = dist
            ax_curve.axvspan(ds, de, color='#FFE0B2', alpha=0.50,
                             label='Distractor (CH3 top-1)' if draw_legend else None,
                             zorder=0)

    # ── 曲线 ──────────────────────────────────────────────────────
    ax_curve.plot(time_axis, ch3_curve,
                  color='#C0392B', linestyle='--', linewidth=2.0,
                  label='PIN-only (CH3)', zorder=2, antialiased=True)
    ax_curve.plot(time_axis, ch4_curve,
                  color='#1A5276', linestyle='-', linewidth=2.4,
                  label='GPDN (Ours·CH4)', zorder=3, antialiased=True)

    ax_curve.set_xlim(0, duration)
    ax_curve.set_ylim(-0.04, 1.08)
    ax_curve.set_ylabel('Norm. score', fontsize=10)
    ax_curve.tick_params(labelbottom=False)     # x 刻度标签由 ax_bars 显示
    ax_curve.grid(True, linestyle=':', alpha=0.50, zorder=1)
    ax_curve.set_axisbelow(True)

    # ── 标题: case 编号 + query + IoU 信息 ──────────────────────────
    delta_iou = iou_ch4 - iou_ch3
    iou_label = (f'CH3 IoU={iou_ch3:.2f}  →  CH4 IoU={iou_ch4:.2f}  '
                 f'(Δ={delta_iou:+.2f})')
    sp_label = (f'  [sparsity={sparsity_score:.2f}]'
                if (show_sparsity and sparsity_score is not None) else '')
    title_line1 = f'{case_label}  |  vid={vid}  dur={duration:.1f}s'
    title_line2 = f'Query: "{query}"{sp_label}'
    title_line3 = iou_label
    ax_curve.set_title(
        f'{title_line1}\n{title_line2}\n{title_line3}',
        fontsize=9.5, loc='left', pad=6,
        color='#1C1C1C',
    )

    # ── 图例 ──────────────────────────────────────────────────────
    if draw_legend:
        leg = ax_curve.legend(
            loc='upper right',
            fontsize=9,
            frameon=True,
            fancybox=False,
            edgecolor='#BBBBBB',
            framealpha=0.92,
            borderpad=0.5,
            labelspacing=0.3,
            handlelength=2.0,
            handletextpad=0.45,
            ncol=1,
        )
        leg.get_frame().set_linewidth(0.6)

    # ── 预测条 (ax_bars) ─────────────────────────────────────────
    ax_bars.set_xlim(0, duration)
    ax_bars.set_ylim(0, 1)
    ax_bars.set_xlabel('Time (s)', fontsize=10)
    ax_bars.tick_params(left=False, labelleft=False)
    ax_bars.grid(False)
    ax_bars.spines['top'].set_visible(False)
    ax_bars.spines['left'].set_visible(False)
    ax_bars.spines['right'].set_visible(False)

    bar_configs = [
        # (start, end, color, alpha, y_center, label)
        (ch3_pred_top1[0], ch3_pred_top1[1],
         '#C0392B', 0.82, 0.72, f'CH3  IoU={iou_ch3:.2f}'),
        (ch4_pred_top1[0], ch4_pred_top1[1],
         '#1A5276', 0.82, 0.42, f'CH4  IoU={iou_ch4:.2f}'),
    ]
    for gs, ge in gt_windows:
        bar_configs.append((gs, ge, '#27AE60', 0.70, 0.12, 'GT' if gs == gt_windows[0][0] else ''))

    bar_height = 0.22
    for s, e, color, alpha, yc, label in bar_configs:
        rect = __import__('matplotlib').patches.FancyBboxPatch(
            (s, yc - bar_height / 2), e - s, bar_height,
            boxstyle='round,pad=0.005',
            facecolor=color, edgecolor='white',
            linewidth=0.5, alpha=alpha, zorder=3,
        )
        ax_bars.add_patch(rect)
        if label:
            mid = (s + e) / 2
            ax_bars.text(
                mid, yc, label,
                ha='center', va='center',
                fontsize=7.5, color='white', fontweight='bold', zorder=4,
            )

    # ── bars 区域 y 轴标签 ────────────────────────────────────────
    ax_bars.set_yticks([0.72, 0.42, 0.12])
    ax_bars.set_yticklabels(['CH3', 'CH4', 'GT'], fontsize=8.5)
    ax_bars.tick_params(left=True, labelleft=True)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def load_cases_from_json(path: str) -> List[Dict[str, Any]]:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(
        description='绘制第四章 PromptPool 案例研究图 (2-case 时序置信度对比)')
    ap.add_argument('--cases-json', default='',
                    help='find_best_cases_chapter4.py 输出的 JSON (与 --qids 二选一)')
    ap.add_argument('--qids', nargs='+', default=[],
                    help='手动指定 2 个 qid (与 --cases-json 二选一)')
    ap.add_argument('--ch4-jsonl', required=True,
                    help='完整 GPDN (CH4) submission jsonl')
    ap.add_argument('--ch3-jsonl', required=True,
                    help='PIN-only (CH3) submission jsonl')
    ap.add_argument('--gt-jsonl',
                    default='data/charades/charades_test.jsonl')
    ap.add_argument('--topk', type=int, default=10,
                    help='用每模型前 K 个预测窗构建曲线 (默认 10)')
    ap.add_argument('--envelope', choices=('gaussian', 'rect'), default='gaussian',
                    help='gaussian=高斯平滑(推荐); rect=矩形展开 (默认 gaussian)')
    ap.add_argument('--min-sigma', type=float, default=0.4,
                    help='仅 gaussian: 高斯 sigma 下限 (秒, 默认 0.4)')
    ap.add_argument('--num-samples', type=int, default=600,
                    help='时间轴采样点数 (默认 600)')
    ap.add_argument('--show-distractor', action='store_true', default=True,
                    help='标注 CH3 被「干扰段拐走」的橙色区域 (默认开启)')
    ap.add_argument('--no-distractor', dest='show_distractor', action='store_false')
    ap.add_argument('--show-sparsity', action='store_true', default=True,
                    help='在标题中显示查询稀疏度分数 (默认开启)')
    ap.add_argument('--no-sparsity', dest='show_sparsity', action='store_false')
    ap.add_argument('--dpi', type=int, default=200)
    ap.add_argument('--fig-width', type=float, default=12.5)
    ap.add_argument('--out', default='visual/chapter4_casestudy.png')
    args = ap.parse_args()

    # ── 检查输入 ──────────────────────────────────────────────────
    for f, tag in [(args.ch4_jsonl, '--ch4-jsonl'),
                   (args.ch3_jsonl, '--ch3-jsonl'),
                   (args.gt_jsonl,  '--gt-jsonl')]:
        if not os.path.isfile(f):
            raise FileNotFoundError(f'找不到 {tag}: {f}')

    ch4_idx = index_by_qid(load_jsonl(args.ch4_jsonl))
    ch3_idx = index_by_qid(load_jsonl(args.ch3_jsonl))
    gt_idx  = index_by_qid(load_jsonl(args.gt_jsonl))

    # ── 确定要画的 qid 列表 ────────────────────────────────────────
    if args.cases_json:
        if not os.path.isfile(args.cases_json):
            raise FileNotFoundError(f'找不到 --cases-json: {args.cases_json}')
        cases_meta = load_cases_from_json(args.cases_json)
        qids = [str(c['qid']) for c in cases_meta[:2]]
    elif args.qids:
        qids = args.qids[:2]
        cases_meta = []
    else:
        raise ValueError('请指定 --cases-json 或 --qids')

    if len(qids) < 2:
        raise ValueError(f'需要 2 个 qid, 但只找到 {len(qids)} 个')

    # ── 构建每个 case 的数据 ───────────────────────────────────────
    cases_data = []
    for i, qid_str in enumerate(qids):
        qid = coerce_qid(qid_str, gt_idx)
        if qid not in gt_idx:
            raise KeyError(f'qid={qid_str!r} 不在 GT 中')
        if qid not in ch4_idx:
            raise KeyError(f'qid={qid_str!r} 不在 CH4 submission 中')
        if qid not in ch3_idx:
            raise KeyError(f'qid={qid_str!r} 不在 CH3 submission 中')

        gt_rec  = gt_idx[qid]
        ch4_rec = ch4_idx[qid]
        ch3_rec = ch3_idx[qid]

        duration    = float(gt_rec['duration'])
        gt_windows  = gt_rec['relevant_windows']
        query       = gt_rec.get('query', '')
        vid         = gt_rec.get('vid', '')

        ch4_preds = ch4_rec['pred_relevant_windows']
        ch3_preds = ch3_rec['pred_relevant_windows']

        time_axis = np.linspace(0.0, duration, args.num_samples)
        ch4_raw = build_curve(ch4_preds, time_axis, args.topk,
                              args.envelope, args.min_sigma)
        ch3_raw = build_curve(ch3_preds, time_axis, args.topk,
                              args.envelope, args.min_sigma)
        ch4_n, ch3_n = joint_minmax(ch4_raw, ch3_raw)

        ch4_top1 = ch4_preds[0][:2]
        ch3_top1 = ch3_preds[0][:2]
        iou_4 = compute_iou(ch4_top1, gt_windows)
        iou_3 = compute_iou(ch3_top1, gt_windows)

        # 稀疏度 (优先从 cases_meta 读取, 保持与筛选脚本一致)
        sp_score = None
        if cases_meta and i < len(cases_meta):
            sp_score = cases_meta[i].get('sparsity_score')
        if sp_score is None:
            from case_selection_utils import query_sparsity
            sp_score = query_sparsity(query)

        cases_data.append({
            'time_axis':  time_axis,
            'ch4_curve':  ch4_n,
            'ch3_curve':  ch3_n,
            'gt_windows': gt_windows,
            'ch4_top1':   ch4_top1,
            'ch3_top1':   ch3_top1,
            'iou_ch4':    iou_4,
            'iou_ch3':    iou_3,
            'query':      query,
            'vid':        vid,
            'duration':   duration,
            'sparsity':   sp_score,
        })

    # ── 绘图 ────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.rcParams['font.family'] = ['DejaVu Sans', 'Arial', 'sans-serif']
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import matplotlib.patches  # noqa: F401 (used via __import__ in render_case)

    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except OSError:
        pass
    plt.rcParams.update({
        'font.size': 10.5,
        'axes.titlesize': 10,
        'axes.labelsize': 10,
        'legend.fontsize': 9,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'axes.linewidth': 0.9,
        'grid.linewidth': 0.6,
    })

    fig = plt.figure(figsize=(args.fig_width, 10.0), dpi=args.dpi)
    outer_gs = gridspec.GridSpec(
        2, 1,
        figure=fig,
        hspace=0.52,
        top=0.96, bottom=0.06, left=0.07, right=0.97,
    )

    for idx, cd in enumerate(cases_data):
        # 每个 case: 上方主曲线区(4份) + 下方预测条区(1份)
        inner_gs = gridspec.GridSpecFromSubplotSpec(
            2, 1,
            subplot_spec=outer_gs[idx],
            height_ratios=[4, 1],
            hspace=0.0,
        )
        ax_curve = fig.add_subplot(inner_gs[0])
        ax_bars  = fig.add_subplot(inner_gs[1], sharex=ax_curve)

        render_case(
            ax_curve, ax_bars,
            time_axis=cd['time_axis'],
            ch4_curve=cd['ch4_curve'],
            ch3_curve=cd['ch3_curve'],
            gt_windows=cd['gt_windows'],
            ch4_pred_top1=cd['ch4_top1'],
            ch3_pred_top1=cd['ch3_top1'],
            iou_ch4=cd['iou_ch4'],
            iou_ch3=cd['iou_ch3'],
            query=cd['query'],
            vid=cd['vid'],
            duration=cd['duration'],
            case_label=f'Case {idx + 1}',
            show_distractor=args.show_distractor,
            show_sparsity=args.show_sparsity,
            sparsity_score=cd['sparsity'],
            draw_legend=(idx == 0),   # 只在第一个 case 绘图例
        )

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out, bbox_inches='tight', pad_inches=0.30, facecolor='white')
    plt.close(fig)
    print(f'[ok] figure saved -> {args.out}')

    # 同时输出 npz 便于论文重绘
    npz_path = os.path.splitext(args.out)[0] + '.npz'
    np.savez(
        npz_path,
        **{
            f'case{i+1}_{k}': np.array(v, dtype=object) if isinstance(v, (str, list)) else v
            for i, cd in enumerate(cases_data)
            for k, v in cd.items()
        }
    )
    print(f'[ok] arrays saved -> {npz_path}')


if __name__ == '__main__':
    main()
