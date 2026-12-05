"""Training curves of a stroke network run (`train.json` of `scripts/stroke_net_train.py`).

Usage: PY scripts/stroke_net_curves.py RUN_DIR, PY any Python with matplotlib (third_party/engines/isaacsim/.venv)

Writes `RUN_DIR/curves.png`, three panels against the step, each its own axis:
- the training loss of every step (imitation, then soft-IoU fine-tuning if any), a moving average of `SMOOTH` steps,
  log scale;
- the label error (mean squared, normalised frame) on the training and validation strokes, log scale;
- the exact IoU of the training and validation strokes, each written alone.
Training and validation are the first two categorical colours of the dataviz default palette (blue, orange), labelled
at their line ends; the best validation IoU is marked.
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

TRAIN_COLOUR: str = "#257de0"
VAL_COLOUR: str = "#f47230"
TEXT: str = "#191919"
MUTED: str = "#666666"
GRID: str = "#e6e6e6"
SMOOTH: int = 50
FONT: str = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def main() -> None:
    run = Path(sys.argv[1])
    log = json.loads((run / "train.json").read_text())
    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=FONT).get_name(), "font.size": 10,
                         "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                         "ytick.color": MUTED})
    curve = log["curve"]
    steps = np.array([c["step"] for c in curve])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    loss = np.array(log["imitate"] + [x[0] for x in log["finetune"]], dtype=float)
    smooth = np.convolve(loss, np.ones(SMOOTH) / SMOOTH, mode="valid")
    ax = axes[0]
    ax.plot(np.arange(len(smooth)) + SMOOTH, smooth, color=TRAIN_COLOUR, lw=2)
    ax.set_yscale("log")
    ax.set_title("训练损失（逐步，滑动平均）", color=TEXT, loc="left")
    for ax, key, title, log_scale in ((axes[1], "mse", "标签误差（均方，归一化坐标）", True),
                                      (axes[2], "iou", "单笔真实 IoU", False)):
        for split, colour, name in (("train", TRAIN_COLOUR, "训练集"), ("val", VAL_COLOUR, "验证集")):
            y = np.array([c[f"{split}_{key}"] for c in curve])
            ax.plot(steps, y, color=colour, lw=2, marker="o", ms=4, markeredgecolor="white", markeredgewidth=1)
            ax.annotate(f"{name} {y[-1]:.4f}" if key == "mse" else f"{name} {y[-1]:.3f}", (steps[-1], y[-1]),
                        xytext=(6, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)
        if log_scale:
            ax.set_yscale("log")
        ax.set_title(title, color=TEXT, loc="left")
    val = np.array([c["val_iou"] for c in curve])
    best = int(np.argmax(val))
    axes[2].scatter([steps[best]], [val[best]], s=90, facecolors="none", edgecolors=TEXT, linewidths=1.2, zorder=5)
    axes[2].annotate(f"验证最好 {val[best]:.3f}（第 {steps[best]} 步）", (steps[best], val[best]), xytext=(0, -16),
                     textcoords="offset points", ha="center", color=MUTED, fontsize=9)
    for ax in axes:
        ax.set_xlabel("训练步")
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.margins(x=0.12)
    fig.tight_layout()
    fig.savefig(run / "curves.png", dpi=130, facecolor="white")
    print(run / "curves.png")


if __name__ == "__main__":
    main()
