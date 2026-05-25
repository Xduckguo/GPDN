#!/usr/bin/env python3
"""单 case 下同时对比三份 submission 的「时间轴定位置信度包络」曲线.

典型用途: SDST 基线 vs 第三章 (PIN-only) vs 第四章 (完整 GPDN / PromptPool).

曲线定义与 ``tools/plot_case_localization.py`` 一致: 由各模型 ``pred_relevant_windows``
的 top-K 窗 × score 经 rect / gaussian 展开后在时间上取 max.

示例 (路径按你机器上的实际文件改):

  python tools/plot_triple_case_localization.py \\
      --sdst-jsonl /home/raspberry/xdy/GPDN/SDST_submission.jsonl \\
      --ch3-jsonl  /home/raspberry/xdy/GPDN/pin_only_ch3_submission.jsonl \\
      --ch4-jsonl  /home/raspberry/xdy/GPDN/gpdn_ch4_submission.jsonl \\
      --gt-jsonl   data/charades/charades_test.jsonl \\
      --qid        test2301 \\
      --envelope   gaussian \\
      --out        visual/triple_case_test2301.png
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


def load_jsonl(filename: str) -> List[Dict[str, Any]]:
    with open(filename, 'r', encoding='utf-8') as f:
        return [json.loads(line.strip('\n')) for line in f.readlines()]


def _index_by_qid(rows: List[Dict[str, Any]]) -> Dict[Any, Dict[str, Any]]:
    return {r['qid']: r for r in rows}


def windows_to_curve_gaussian(
    windows: List[List[float]],
    time_axis: np.ndarray,
    topk: int,
    min_sigma: float = 0.25,
) -> np.ndarray:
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


def windows_to_curve_rect(
    windows: List[List[float]],
    time_axis: np.ndarray,
    topk: int,
) -> np.ndarray:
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


def windows_to_curve(
    windows: List[List[float]],
    time_axis: np.ndarray,
    topk: int,
    envelope: str = 'gaussian',
    min_sigma: float = 0.25,
) -> np.ndarray:
    if envelope == 'gaussian':
        return windows_to_curve_gaussian(windows, time_axis, topk, min_sigma)
    if envelope == 'rect':
        return windows_to_curve_rect(windows, time_axis, topk)
    raise ValueError(f"未知 envelope={envelope!r}")


def joint_minmax_n(*arrays: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, ...]:
    arrs = [np.asarray(a, dtype=np.float32) for a in arrays]
    lo = min(float(a.min()) for a in arrs)
    hi = max(float(a.max()) for a in arrs)
    if hi - lo < eps:
        return tuple(np.full_like(a, 0.5, dtype=np.float32) for a in arrs)
    return tuple(((a - lo) / (hi - lo)).astype(np.float32) for a in arrs)


def each_minmax_n(*arrays: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, ...]:
    out = []
    for a in arrays:
        a = np.asarray(a, dtype=np.float32)
        lo, hi = float(a.min()), float(a.max())
        if hi - lo < eps:
            out.append(np.full_like(a, 0.5, dtype=np.float32))
        else:
            out.append(((a - lo) / (hi - lo)).astype(np.float32))
    return tuple(out)


def detect_distractor(
    sdst_pred: List[float],
    gt_windows: List[List[float]],
    duration: float,
    min_gap_ratio: float = 0.02,
) -> Tuple[float, float] | None:
    s, e = float(sdst_pred[0]), float(sdst_pred[1])
    for g in gt_windows:
        gs, ge = float(g[0]), float(g[1])
        if not (e < gs or s > ge):
            return None
    if (
        min(abs(s - g[1]) for g in gt_windows) / max(1.0, duration) < min_gap_ratio
        and min(abs(e - g[0]) for g in gt_windows) / max(1.0, duration) < min_gap_ratio
    ):
        return None
    return (s, e)


def legend_axes_kwargs(legend_loc: str, *, n_curves: int) -> tuple[dict, bool]:
    ncol = min(max(1, n_curves), 3)
    if legend_loc == 'outside_bottom':
        return {
            'loc': 'upper center',
            'bbox_to_anchor': (0.5, -0.22),
            'ncol': ncol,
            'columnspacing': 1.2,
        }, True
    if legend_loc == 'outside_right':
        return {
            'loc': 'center left',
            'bbox_to_anchor': (1.02, 0.52),
            'ncol': 1,
            'labelspacing': 0.55,
        }, True
    if legend_loc == 'outside_top':
        return {
            'loc': 'lower center',
            'bbox_to_anchor': (0.5, 1.08),
            'ncol': ncol,
            'columnspacing': 1.15,
        }, True
    inside = {
        'upper_left': dict(loc='upper left'),
        'upper_right': dict(loc='upper right'),
        'lower_left': dict(loc='lower left'),
        'lower_right': dict(loc='lower right'),
    }[legend_loc]
    return inside, False


def _coerce_qid(qid: Any, gt: Dict[Any, Any]) -> Any:
    if qid in gt:
        return qid
    try:
        k = int(qid)
        if k in gt:
            return k
    except (TypeError, ValueError):
        pass
    return qid


def main() -> None:
    p = argparse.ArgumentParser(
        description='SDST / 第三章 PIN-only / 第四章 GPDN 三模型 Top-K 包络对比',
    )
    p.add_argument('--sdst-jsonl', required=True, help='SDST baseline submission')
    p.add_argument('--ch3-jsonl', required=True, help='第三章 PIN-only submission')
    p.add_argument('--ch4-jsonl', required=True, help='第四章完整 GPDN submission')
    p.add_argument('--gt-jsonl', required=True, help='GT jsonl (如 charades_test.jsonl)')
    p.add_argument('--qid', required=True, help='样本 qid，如 test2301')
    p.add_argument('--topk', type=int, default=10)
    p.add_argument('--envelope', choices=('gaussian', 'rect'), default='gaussian')
    p.add_argument('--min-sigma', type=float, default=0.25)
    p.add_argument(
        '--y-norm',
        choices=('joint', 'none', 'each'),
        default='joint',
        help='joint=三曲线联合 min-max; none=原始 score; each=各自 min-max',
    )
    p.add_argument('--num-samples', type=int, default=600)
    p.add_argument('--out', default='visual/triple_localization.png')
    p.add_argument('--title', default=None)
    p.add_argument('--show-regions', action='store_true')
    p.add_argument('--show-top1-bars', action='store_true')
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
    )
    args = p.parse_args()

    for path, tag in [
        (args.sdst_jsonl, 'SDST'),
        (args.ch3_jsonl, 'CH3'),
        (args.ch4_jsonl, 'CH4'),
        (args.gt_jsonl, 'GT'),
    ]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f'找不到 {tag}: {path}')

    sdst = _index_by_qid(load_jsonl(args.sdst_jsonl))
    ch3 = _index_by_qid(load_jsonl(args.ch3_jsonl))
    ch4 = _index_by_qid(load_jsonl(args.ch4_jsonl))
    gt = _index_by_qid(load_jsonl(args.gt_jsonl))

    qid = _coerce_qid(args.qid, gt)
    for name, m in [('GT', gt), ('SDST', sdst), ('CH3', ch3), ('CH4', ch4)]:
        if qid not in m:
            raise KeyError(f'qid={args.qid!r} 不在 {name} 中')

    gt_rec = gt[qid]
    duration = float(gt_rec['duration'])
    gt_windows = gt_rec['relevant_windows']
    query = gt_rec.get('query', '')
    vid = gt_rec.get('vid', '')

    sdst_pred = sdst[qid]['pred_relevant_windows']
    ch3_pred = ch3[qid]['pred_relevant_windows']
    ch4_pred = ch4[qid]['pred_relevant_windows']

    time_axis = np.linspace(0.0, duration, args.num_samples)
    kw = dict(topk=args.topk, envelope=args.envelope, min_sigma=args.min_sigma)
    raw_s = windows_to_curve(sdst_pred, time_axis, **kw)
    raw_3 = windows_to_curve(ch3_pred, time_axis, **kw)
    raw_4 = windows_to_curve(ch4_pred, time_axis, **kw)

    if args.y_norm == 'joint':
        n_s, n_3, n_4 = joint_minmax_n(raw_s, raw_3, raw_4)
    elif args.y_norm == 'each':
        n_s, n_3, n_4 = each_minmax_n(raw_s, raw_3, raw_4)
    else:
        n_s = np.asarray(raw_s, dtype=np.float32)
        n_3 = np.asarray(raw_3, dtype=np.float32)
        n_4 = np.asarray(raw_4, dtype=np.float32)

    distractor_meta = detect_distractor(sdst_pred[0], gt_windows, duration)
    distractor = distractor_meta if args.show_regions else None

    import matplotlib.pyplot as plt

    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except OSError:
        pass
    plt.rcParams.update({
        'font.size': 11,
        'axes.titlesize': 12,
        'axes.labelsize': 12,
        'legend.fontsize': 9,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'axes.linewidth': 0.9,
        'grid.linewidth': 0.7,
    })

    fig, ax = plt.subplots(figsize=(11.0, 4.5), dpi=180, constrained_layout=True)

    if args.show_regions:
        for i, (s, e) in enumerate(gt_windows):
            ax.axvspan(
                s, e, color='#C8E6C9', alpha=0.45,
                label='Ground truth' if i == 0 else None, zorder=0,
            )
        if distractor is not None:
            ds, de = distractor
            ax.axvspan(
                ds, de, color='#FFE0B2', alpha=0.5,
                label='Distractor (SDST top-1)', zorder=0,
            )

    ax.plot(
        time_axis, n_s, color='#C0392B', linestyle='--', linewidth=2.0,
        label='SDST', zorder=2, antialiased=True,
    )
    ax.plot(
        time_axis, n_3, color='#CA6F1E', linestyle='-.', linewidth=2.0,
        label='Ch3', zorder=3, antialiased=True,
    )
    ax.plot(
        time_axis, n_4, color='#1A5276', linestyle='-', linewidth=2.4,
        label='Ours', zorder=4, antialiased=True,
    )

    y_extra = None
    if args.show_top1_bars:
        if args.y_norm == 'none':
            ymax = float(max(n_s.max(), n_3.max(), n_4.max(), 1e-6))
            bar_h = max(ymax * 0.035, 0.012)
            y_top = ymax * 1.04
        else:
            bar_h = 0.042
            y_top = 1.01
        colors_preds = [
            (sdst_pred[0], '#C0392B'),
            (ch3_pred[0], '#CA6F1E'),
            (ch4_pred[0], '#1A5276'),
        ]
        y_cur = y_top
        for w, col in colors_preds:
            ax.add_patch(
                plt.Rectangle(
                    (w[0], y_cur), w[1] - w[0], bar_h,
                    facecolor=col, edgecolor='white', linewidth=0.35,
                    alpha=0.9, zorder=5, clip_on=False,
                ))
            y_cur += bar_h + 0.007
        y_extra = y_cur + bar_h * 0.4

    ax.set_xlim(0, duration)
    ax.set_xlabel('Time (s)')
    if args.y_norm == 'none':
        ax.set_ylabel('Envelope score')
        ymax_data = float(max(n_s.max(), n_3.max(), n_4.max(), 1e-6))
        y_hi = ymax_data * 1.06 if y_extra is None else max(y_extra, ymax_data * 1.02)
        ax.set_ylim(-0.02 * ymax_data, y_hi)
    else:
        ylab = (
            'Normalized score (joint min–max)'
            if args.y_norm == 'joint' else 'Normalized score (per model)'
        )
        ax.set_ylabel(ylab)
        y_hi = 1.02 if y_extra is None else max(y_extra, 1.02)
        ax.set_ylim(-0.02, y_hi)

    ax.grid(True, linestyle=':', alpha=0.55, zorder=1)
    ax.set_axisbelow(True)

    _leg_kw, _leg_outside = legend_axes_kwargs(args.legend_loc, n_curves=3)
    leg = ax.legend(
        frameon=True,
        fancybox=False,
        edgecolor='#BBBBBB',
        framealpha=0.96,
        borderpad=0.5,
        labelspacing=0.32,
        handlelength=2.0,
        handletextpad=0.45,
        **_leg_kw,
    )
    leg.get_frame().set_linewidth(0.6)
    if _leg_outside:
        leg.set_in_layout(False)

    if args.title:
        ax.set_title(args.title, pad=8)
    else:
        qshort = (query or '')[:200] + ('…' if len(query or '') > 200 else '')
        ax.set_title(
            f' ',
            fontsize=9.5,
            loc='left',
            color='#333',
            pad=8,
        )

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    _save_kw: dict[str, Any] = dict(bbox_inches='tight', pad_inches=0.3, facecolor='white')
    if _leg_outside:
        _save_kw['bbox_extra_artists'] = (leg,)
        _save_kw['pad_inches'] = 0.55 if args.legend_loc in ('outside_top', 'outside_bottom') else 0.42
    fig.savefig(args.out, **_save_kw)
    plt.close(fig)
    print(f'[ok] figure saved -> {args.out}')

    npz_path = os.path.splitext(args.out)[0] + '.npz'
    np.savez(
        npz_path,
        time_axis=time_axis,
        sdst_curve=n_s,
        ch3_curve=n_3,
        ch4_curve=n_4,
        sdst_raw=raw_s,
        ch3_raw=raw_3,
        ch4_raw=raw_4,
        gt_windows=np.array(gt_windows, dtype=np.float32),
        meta=np.array(
            json.dumps(
                {
                    'qid': qid,
                    'vid': vid,
                    'duration': duration,
                    'query': query,
                    'envelope': args.envelope,
                    'topk': args.topk,
                    'y_norm': args.y_norm,
                    'distractor': distractor_meta,
                },
                ensure_ascii=False,
            ),
            dtype=object,
        ),
    )
    print(f'[ok] arrays saved -> {npz_path}')


if __name__ == '__main__':
    main()
