"""绘制 Baseline vs Ours 的时序曲线 (默认同 extract 的 ``signal=saliency`` 对齐图1).

- ``--y-scale joint`` (默认): 读联合 min-max 后的 ``*_score.npy``;
- ``--y-scale raw``: 读 ``*_score_raw.npy`` (saliency 时为逐帧余弦, 典型范围约 [-1,1]);
- 纵轴标签随 ``meta.npy`` 中的 ``signal`` (saliency / crossatt) 自动切换.

**论文用极简图（默认）**：加 ``--full-decor`` 才绘制 GT/干扰带、默认长标题与 query 副标题；
默认仅 **双曲线 + 坐标轴 + 图例**；图例默认在 **坐标轴上方（轴外）**（``--legend-loc outside_top``），避免与曲线重叠。

与 ``tools/plot_case_localization.py``（Top-K 包络）互为「两种图」脚本。
"""
from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np


def parse_intervals(s):
    """解析形如 "2,10;15,17" 的多区间字符串, 返回 [(2,10), (15,17)]."""
    if not s:
        return []
    out = []
    for seg in s.split(';'):
        seg = seg.strip()
        if not seg:
            continue
        a, b = seg.split(',')
        out.append((float(a), float(b)))
    return out


def per_model_minmax(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < eps:
        return np.full_like(x, 0.5, dtype=np.float32)
    return (x - lo) / (hi - lo)


def legend_axes_kwargs(legend_loc: str, *, two_curves: bool) -> tuple[dict, bool]:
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
    parser = argparse.ArgumentParser()
    parser.add_argument('--in-dir', default='visual')
    parser.add_argument('--baseline', default='baseline_score.npy')
    parser.add_argument('--ours', default='ours_score.npy')
    parser.add_argument('--baseline-raw', default='baseline_score_raw.npy')
    parser.add_argument('--ours-raw', default='ours_score_raw.npy')
    parser.add_argument('--meta', default='meta.npy')
    parser.add_argument(
        '--y-scale',
        default='joint',
        choices=('joint', 'raw', 'per_model'),
        help='joint=联合 min-max 的 score.npy(默认, 两模型同尺度); raw=原始标量; '
        'per_model=各自 min-max(仅兼容旧流程, 纵轴不可跨模型比绝对大小)',
    )
    parser.add_argument('--duration', type=float, default=None,
                        help='视频总时长 (秒). 不指定则从 meta.npy 读取, 否则默认 36s')
    parser.add_argument('--gt', default=None,
                        help='Ground Truth 区间, 格式 "start,end;start,end". 不指定则尝试从 meta 读取')
    parser.add_argument('--distractor', default='',
                        help='同构干扰区间 "start,end;..."；默认不画（避免误用 12–13 等硬编码）')
    parser.add_argument('--out', default='visual/attn_curve.png')
    parser.add_argument('--title', default=None,
                        help='图标题; 默认 saliency 为 Attention curve, crossatt 为 Cross-Attention Activation')
    parser.add_argument(
        '--full-decor', action='store_true',
        help='绘制 GT/干扰竖条区、默认主标题与 query 副标题（旧版完整装饰）',
    )
    parser.add_argument(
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
        help='图例位置；默认 outside_top（轴外上方）；outside_bottom=轴外下方；outside_right=轴外右侧',
    )
    args = parser.parse_args()

    # ---------------- 读取数据 ----------------
    if args.y_scale == 'raw':
        br = os.path.join(args.in_dir, args.baseline_raw)
        oraw = os.path.join(args.in_dir, args.ours_raw)
        if not (os.path.isfile(br) and os.path.isfile(oraw)):
            raise FileNotFoundError(
                f'--y-scale raw 需要 {br} 与 {oraw}, 请先运行新版 extract_attn.py 生成 raw 文件.'
            )
        baseline = np.load(br)
        ours = np.load(oraw)
    else:
        baseline = np.load(os.path.join(args.in_dir, args.baseline))
        ours = np.load(os.path.join(args.in_dir, args.ours))
        if args.y_scale == 'per_model':
            baseline = per_model_minmax(baseline)
            ours = per_model_minmax(ours)
    assert baseline.shape == ours.shape, (
        f'两条曲线长度不一致: baseline={baseline.shape}, ours={ours.shape}')

    meta_path = os.path.join(args.in_dir, args.meta)
    meta = {}
    if os.path.isfile(meta_path):
        meta = np.load(meta_path, allow_pickle=True).item()
    signal = meta.get('signal', 'saliency')
    score_scale = meta.get('score_scale', 'joint')

    duration = args.duration if args.duration is not None else float(meta.get('duration', 36.0))
    gt_intervals = parse_intervals(args.gt) if args.gt else list(
        map(lambda w: (float(w[0]), float(w[1])), meta.get('gt_windows', [])))
    distractor_intervals = parse_intervals(args.distractor)

    T_len = baseline.shape[0]
    time_axis = np.linspace(0.0, duration, T_len)

    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except OSError:
        pass
    plt.rcParams.update({
        'font.size': 11,
        'axes.labelsize': 12,
        'legend.fontsize': 10,
        'axes.linewidth': 0.9,
        'grid.linewidth': 0.7,
    })

    fig, ax = plt.subplots(figsize=(10.0, 4.25), dpi=180, constrained_layout=True)

    if args.full_decor:
        for i, (s, e) in enumerate(gt_intervals):
            ax.axvspan(s, e, color='#C8E6C9', alpha=0.45,
                       label='Ground truth' if i == 0 else None, zorder=0)
        for i, (s, e) in enumerate(distractor_intervals):
            ax.axvspan(s, e, color='#FFE0B2', alpha=0.5,
                       label='Distractor' if i == 0 else None, zorder=0)

    ax.plot(
        time_axis, baseline, color='#C0392B', linestyle='--', linewidth=2.0,
        label='Baseline (SDST)', zorder=2, antialiased=True,
    )
    ax.plot(
        time_axis, ours, color='#2471A3', linestyle='-', linewidth=2.2,
        label='Ours (PIN)', zorder=3, antialiased=True,
    )

    if args.y_scale == 'raw':
        if signal == 'saliency':
            ax.set_ylabel('Attention (raw cosine)')
        else:
            ax.set_ylabel('Cross-attention (raw)')
        y0 = min(float(baseline.min()), float(ours.min()))
        y1 = max(float(baseline.max()), float(ours.max()))
        pad = 0.05 * (y1 - y0 + 1e-8)
        ax.set_ylim(y0 - pad, y1 + pad)
    elif args.y_scale == 'joint':
        if signal == 'saliency':
            if score_scale == 'fixed01':
                ax.set_ylabel('Attention ((cos+1)/2)')
            else:
                ax.set_ylabel('Attention (joint min–max)')
        else:
            ax.set_ylabel('Attention (joint min–max)')
        ax.set_ylim(-0.02, 1.02)
    else:
        ax.set_ylabel('Attention (per-model norm.)')
        ax.set_ylim(-0.02, 1.02)

    plot_title = args.title
    if args.full_decor and plot_title is None:
        plot_title = (
            'Cross-modal attention: Baseline vs Ours'
            if signal == 'saliency' else 'Cross-attention: Baseline vs Ours'
        )

    ax.set_xlabel('Time (s)')
    ax.set_xlim(0, duration)
    ax.grid(True, linestyle=':', alpha=0.55, zorder=1)
    ax.set_axisbelow(True)

    _leg_kw, _leg_outside = legend_axes_kwargs(args.legend_loc, two_curves=True)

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

    if plot_title:
        ax.set_title(plot_title, pad=10)

    if args.full_decor and meta.get('query'):
        _sy = 1.14 if args.legend_loc == 'outside_top' else 1.02
        fig.suptitle(
            f'Query: "{meta["query"]}"  |  vid={meta.get("vid", "")}',
            fontsize=9, color='#444', y=_sy,
        )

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


if __name__ == '__main__':
    main()
