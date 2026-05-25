#!/usr/bin/env python3
"""
Parse train_log.jsonl / metrics.json (JSONL, one JSON object per line) and plot
training loss, learning rate, loss breakdown, and validation VTG metrics.

Dependencies: matplotlib, numpy only (no pandas / seaborn required).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np

# Approximates seaborn color_palette("deep") for consistent, publication-friendly lines.
_PALETTE_DEEP = (
    "#4C72B0",
    "#DD8452",
    "#55A868",
    "#C44E52",
    "#8172B3",
    "#937860",
    "#DA8BC3",
    "#8C8C8C",
)


def _apply_whitegrid_style() -> None:
    """Mimic sns.set_theme(style='whitegrid') using matplotlib built-in styles or a small fallback."""
    for style_name in ("seaborn-v0_8-whitegrid", "seaborn-whitegrid"):
        try:
            plt.style.use(style_name)
            return
        except OSError:
            continue
    plt.rcParams.update(
        {
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
        }
    )


def resolve_log_path(directory: Path) -> Path:
    """Prefer train_log.jsonl; fall back to metrics.json (common in mmcv/Detectron2-style projects)."""
    primary = directory / "train_log.jsonl"
    fallback = directory / "metrics.json"
    if primary.is_file():
        return primary
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(
        f"No train_log.jsonl or metrics.json found under {directory.resolve()}"
    )


def iter_jsonl_records(path: Path) -> Iterable[dict[str, Any]]:
    """Yield dict records from a JSONL file; skip empty lines and malformed JSON."""
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Warning: skip line {line_no} in {path}: {e}", file=sys.stderr)
                continue
            if isinstance(obj, dict):
                yield obj


def max_train_iter_per_epoch(train_rows: list[dict[str, Any]]) -> dict[int, int]:
    """For each epoch, maximum `iter` seen on training logs (within-epoch step index)."""
    max_iter: dict[int, int] = defaultdict(int)
    for row in train_rows:
        ep = row.get("epoch")
        it = row.get("iter")
        if ep is None or it is None:
            continue
        try:
            ep_i = int(ep)
            it_i = int(it)
        except (TypeError, ValueError):
            continue
        max_iter[ep_i] = max(max_iter[ep_i], it_i)
    return dict(max_iter)


def global_train_iter(epoch: int, within_epoch_iter: int, epoch_max_iters: dict[int, int]) -> int:
    """Cumulative global iteration: sum(max iter for epochs < epoch) + within_epoch_iter."""
    s = 0
    for e in sorted(epoch_max_iters.keys()):
        if e < epoch:
            s += epoch_max_iters[e]
    return s + within_epoch_iter


def _float_field(row: dict[str, Any], key: str) -> float:
    v = row.get(key)
    if v is None:
        return float("nan")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def rolling_mean_nan(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing window mean with min_periods=1; NaNs ignored in each window (like pandas)."""
    x = np.asarray(x, dtype=np.float64)
    w = max(1, int(window))
    n = x.size
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - w + 1)
        chunk = x[lo : i + 1]
        out[i] = np.nanmean(chunk)
    return out


def load_train_val(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Return (train, val) as dicts of numpy arrays.
    train keys: global_iter (int64), epoch, iter, lr, loss, loss_reg, loss_iou, loss_cls (float64; int cols as float ok for plot)
    val keys: epoch (int64), MR-full-* (float64)
    """
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    for rec in iter_jsonl_records(path):
        mode = rec.get("mode")
        if mode == "train":
            train_rows.append(rec)
        elif mode == "val":
            val_rows.append(rec)

    epoch_max = max_train_iter_per_epoch(train_rows)
    train_records: list[dict[str, Any]] = []
    for row in train_rows:
        ep = row.get("epoch")
        it = row.get("iter")
        if ep is None or it is None:
            continue
        try:
            ep_i = int(ep)
            it_i = int(it)
        except (TypeError, ValueError):
            continue
        g_it = global_train_iter(ep_i, it_i, epoch_max)
        train_records.append(
            {
                "global_iter": g_it,
                "epoch": ep_i,
                "iter": it_i,
                "lr": row.get("lr"),
                "loss": row.get("loss"),
                "loss_reg": row.get("loss_reg"),
                "loss_iou": row.get("loss_iou"),
                "loss_cls": row.get("loss_cls"),
            }
        )

    train_records.sort(key=lambda r: (r["global_iter"], r["epoch"], r["iter"]))

    if not train_records:
        train: dict[str, np.ndarray] = {
            "global_iter": np.array([], dtype=np.int64),
            "epoch": np.array([], dtype=np.float64),
            "iter": np.array([], dtype=np.float64),
            "lr": np.array([], dtype=np.float64),
            "loss": np.array([], dtype=np.float64),
            "loss_reg": np.array([], dtype=np.float64),
            "loss_iou": np.array([], dtype=np.float64),
            "loss_cls": np.array([], dtype=np.float64),
        }
    else:
        train = {
            "global_iter": np.array([r["global_iter"] for r in train_records], dtype=np.int64),
            "epoch": np.array([float(r["epoch"]) for r in train_records], dtype=np.float64),
            "iter": np.array([float(r["iter"]) for r in train_records], dtype=np.float64),
            "lr": np.array([_float_field(r, "lr") for r in train_records], dtype=np.float64),
            "loss": np.array([_float_field(r, "loss") for r in train_records], dtype=np.float64),
            "loss_reg": np.array([_float_field(r, "loss_reg") for r in train_records], dtype=np.float64),
            "loss_iou": np.array([_float_field(r, "loss_iou") for r in train_records], dtype=np.float64),
            "loss_cls": np.array([_float_field(r, "loss_cls") for r in train_records], dtype=np.float64),
        }

    val_by_epoch: dict[int, dict[str, Any]] = {}
    for row in val_rows:
        ep = row.get("epoch")
        if ep is None:
            continue
        try:
            ep_i = int(ep)
        except (TypeError, ValueError):
            continue
        val_by_epoch[ep_i] = row

    val_metric_keys = (
        "MR-full-R1@0.5",
        "MR-full-R1@0.7",
        "MR-full-mIoU",
        "MR-full-mAP",
        "MR-full-mAP@0.5",
    )
    epochs_sorted = sorted(val_by_epoch.keys())
    if not epochs_sorted:
        val = {"epoch": np.array([], dtype=np.int64)}
        for k in val_metric_keys:
            val[k] = np.array([], dtype=np.float64)
    else:
        val = {
            "epoch": np.array(epochs_sorted, dtype=np.int64),
        }
        for k in val_metric_keys:
            val[k] = np.array(
                [_float_field(val_by_epoch[ep], k) for ep in epochs_sorted],
                dtype=np.float64,
            )

    return train, val


def plot_figures(
    train: dict[str, np.ndarray],
    val: dict[str, np.ndarray],
    *,
    rolling_window: int,
    output_path: Path | None,
    show: bool,
) -> None:
    _apply_whitegrid_style()
    palette = _PALETTE_DEEP

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)

    # --- Fig 1: Training loss & LR (twin y) ---
    ax1 = axes[0, 0]
    x_train = train["global_iter"]
    loss_arr = train["loss"]
    has_train = x_train.size > 0
    loss_ok = has_train and np.any(np.isfinite(loss_arr))

    if loss_ok:
        x = x_train.astype(np.float64)
        loss_raw = loss_arr.astype(np.float64)
        win = max(1, int(rolling_window))
        loss_smooth = rolling_mean_nan(loss_raw, win)

        color_loss = palette[0]
        ax1.plot(x, loss_raw, color=color_loss, alpha=0.3, linewidth=1.0, label="Loss (raw)")
        ax1.plot(
            x,
            loss_smooth,
            color=color_loss,
            linewidth=2.0,
            linestyle="-",
            label=f"Loss (rolling-{win})",
        )
        ax1.set_xlabel("Global iteration")
        ax1.set_ylabel("Training loss", color=color_loss)
        ax1.tick_params(axis="y", labelcolor=color_loss)

        ax1r = ax1.twinx()
        lr_arr = train["lr"]
        if np.any(np.isfinite(lr_arr)):
            color_lr = palette[3]
            ax1r.plot(
                x,
                lr_arr,
                color=color_lr,
                linewidth=2.0,
                linestyle="--",
                label="Learning rate",
            )
            ax1r.set_ylabel("Learning rate", color=color_lr)
            ax1r.tick_params(axis="y", labelcolor=color_lr)

        ax1.set_title("Training Loss & Learning Rate")
        lines_l, labels_l = ax1.get_legend_handles_labels()
        lines_r, labels_r = ax1r.get_legend_handles_labels()
        ax1.legend(lines_l + lines_r, labels_l + labels_r, loc="upper right", frameon=True)
    else:
        ax1.set_title("Training Loss & Learning Rate (no data)")
        ax1.text(0.5, 0.5, "No training loss rows", ha="center", va="center", transform=ax1.transAxes)

    # --- Fig 2: Core training losses ---
    ax2 = axes[0, 1]
    if has_train:
        x = x_train.astype(np.float64)
        pairs = [
            ("loss_reg", "loss_reg (boundary)"),
            ("loss_iou", "loss_iou (IoU)"),
            ("loss_cls", "loss_cls (classification)"),
        ]
        for i, (col, label) in enumerate(pairs):
            arr = train.get(col)
            if arr is not None and arr.size and np.any(np.isfinite(arr)):
                ax2.plot(
                    x,
                    arr,
                    color=palette[i % len(palette)],
                    linewidth=2.0,
                    label=label,
                )
        ax2.set_xlabel("Global iteration")
        ax2.set_ylabel("Loss")
        ax2.set_title("Core Training Losses")
        ax2.legend(loc="upper right", frameon=True)
    else:
        ax2.set_title("Core Training Losses (no data)")

    # --- Fig 3: Val R@1 & mIoU ---
    ax3 = axes[1, 0]
    epochs = val["epoch"]
    if epochs.size > 0:
        keys = [
            ("MR-full-R1@0.5", "MR-full-R1@0.5"),
            ("MR-full-R1@0.7", "MR-full-R1@0.7"),
            ("MR-full-mIoU", "MR-full-mIoU"),
        ]
        n_ep = int(epochs.size)
        for i, (col, leg) in enumerate(keys):
            if col not in val:
                continue
            y = val[col].astype(np.float64)
            color = palette[i % len(palette)]
            if n_ep <= 1:
                ax3.scatter(epochs, y, color=color, s=80, zorder=3, label=leg)
                for xe, ye in zip(epochs, y):
                    if np.isfinite(ye):
                        ax3.annotate(
                            f"{ye:.2f}",
                            (float(xe), float(ye)),
                            textcoords="offset points",
                            xytext=(4, 4),
                            fontsize=8,
                            color=color,
                        )
            else:
                ax3.plot(epochs, y, color=color, linewidth=2.0, marker="o", markersize=5, label=leg)
                for xe, ye in zip(epochs, y):
                    if np.isfinite(ye):
                        ax3.annotate(
                            f"{ye:.2f}",
                            (float(xe), float(ye)),
                            textcoords="offset points",
                            xytext=(4, 4),
                            fontsize=8,
                            color=color,
                        )
        ax3.set_xlabel("Epoch")
        ax3.set_ylabel("Metric value")
        ax3.set_title("Validation: R@1 & mIoU (MR-full)")
        ax3.grid(True, which="major", linestyle="--", alpha=0.6)
        ax3.legend(loc="best", frameon=True)
    else:
        ax3.set_title("Validation R@1 & mIoU (no data)")

    # --- Fig 4: Val mAP ---
    ax4 = axes[1, 1]
    if epochs.size > 0:
        keys = [
            ("MR-full-mAP", "MR-full-mAP"),
            ("MR-full-mAP@0.5", "MR-full-mAP@0.5"),
        ]
        n_ep = int(epochs.size)
        for i, (col, leg) in enumerate(keys):
            if col not in val:
                continue
            y = val[col].astype(np.float64)
            color = palette[i % len(palette)]
            if n_ep <= 1:
                ax4.scatter(epochs, y, color=color, s=80, zorder=3, label=leg)
                for xe, ye in zip(epochs, y):
                    if np.isfinite(ye):
                        ax4.annotate(
                            f"{ye:.2f}",
                            (float(xe), float(ye)),
                            textcoords="offset points",
                            xytext=(4, 4),
                            fontsize=8,
                            color=color,
                        )
            else:
                ax4.plot(epochs, y, color=color, linewidth=2.0, marker="s", markersize=5, label=leg)
                for xe, ye in zip(epochs, y):
                    if np.isfinite(ye):
                        ax4.annotate(
                            f"{ye:.2f}",
                            (float(xe), float(ye)),
                            textcoords="offset points",
                            xytext=(4, 4),
                            fontsize=8,
                            color=color,
                        )
        ax4.set_xlabel("Epoch")
        ax4.set_ylabel("mAP")
        ax4.set_title("Validation mAP (MR-full)")
        ax4.grid(True, which="major", linestyle="--", alpha=0.6)
        ax4.legend(loc="best", frameon=True)
    else:
        ax4.set_title("Validation mAP (no data)")

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot VTG training logs from JSONL metrics files.")
    p.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Directory containing train_log.jsonl or metrics.json (default: script directory's parent).",
    )
    p.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Explicit path to a JSONL log file (overrides --log-dir resolution).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Where to save the figure (PNG). Default: <log-dir>/training_curves.png",
    )
    p.add_argument(
        "--rolling",
        type=int,
        default=50,
        help="Rolling window size for training loss smoothing (default: 50).",
    )
    p.add_argument("--show", action="store_true", help="Display the figure interactively.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.input is not None:
        log_path = args.input.expanduser().resolve()
        if not log_path.is_file():
            print(f"Error: input file not found: {log_path}", file=sys.stderr)
            return 1
        log_dir = log_path.parent
    else:
        log_dir = (args.log_dir or Path(__file__).resolve().parent.parent).expanduser().resolve()
        try:
            log_path = resolve_log_path(log_dir)
        except FileNotFoundError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1

    out = args.output
    if out is None:
        out = log_dir / "training_curves.png"
    else:
        out = out.expanduser().resolve()

    train, val = load_train_val(log_path)
    train_empty = train["global_iter"].size == 0
    val_empty = val["epoch"].size == 0
    if train_empty and val_empty:
        print(f"Error: no train/val records parsed from {log_path}", file=sys.stderr)
        return 1

    print(f"Loaded log: {log_path}")
    print(f"  Train rows: {train['global_iter'].size}, Val epochs: {val['epoch'].size}")

    plot_figures(
        train,
        val,
        rolling_window=args.rolling,
        output_path=out,
        show=args.show,
    )
    if not args.show:
        print(f"Saved figure: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
