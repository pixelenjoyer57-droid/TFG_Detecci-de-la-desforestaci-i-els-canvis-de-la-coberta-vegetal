"""Regenerate the clean, professional figures used in the final report.

These are the summary charts and the architecture diagram. They are drawn here
(rather than left as one-off images) so they are reproducible and consistent:
the same fonts, the same colours, value labels on every bar, generous margins so
no text runs past the edges, and no special dash characters.

  python scripts/18_report_figures.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
})
BLUE, ORANGE, GREEN, GREY = "#2b6cb0", "#dd6b20", "#2f855a", "#a0aec0"
FIG = config.FIGURES_DIR


def _bars(ax, groups, series, ymax=0.85):
    """Grouped bar chart with a value label on top of every bar."""
    import numpy as np
    x = np.arange(len(groups))
    w = 0.8 / len(series)
    for i, (label, vals, color) in enumerate(series):
        bars = ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=label,
                      color=color, edgecolor="white", linewidth=0.6)
        ax.bar_label(bars, fmt="%.2f", fontsize=9.5, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=11, loc="upper right")


def fig_comparison():
    fig, ax = plt.subplots(figsize=(8, 4.6))
    _bars(ax, ["IoU", "F1", "Precision", "Recall"],
          [("Single-image (4 channels)", [0.272, 0.428, 0.539, 0.354], GREY),
           ("Bi-temporal (8 channels)", [0.376, 0.547, 0.710, 0.445], BLUE)])
    ax.set_title("Single-image vs bi-temporal on the honest test set (297 patches)")
    fig.tight_layout()
    fig.savefig(FIG / "report_model_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_leakage():
    fig, ax = plt.subplots(figsize=(8, 4.6))
    _bars(ax, ["IoU", "F1", "Precision", "Recall"],
          [("Contaminated test patches", [0.360, 0.529, 0.606, 0.470], ORANGE),
           ("Clean test patches", [0.191, 0.320, 0.362, 0.287], GREEN)])
    ax.set_title("Spatial leakage inflates the score by +0.21 F1")
    fig.tight_layout()
    fig.savefig(FIG / "report_leakage_effect.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_secondref():
    fig, ax = plt.subplots(figsize=(8, 4.6))
    import numpy as np
    pairs = ["model\nvs Hansen", "model\nvs MapBiomas", "Hansen\nvs MapBiomas"]
    vals = [0.504, 0.533, 0.488]
    colors = [BLUE, GREEN, GREY]
    bars = ax.bar(np.arange(3), vals, 0.55, color=colors, edgecolor="white")
    ax.bar_label(bars, fmt="%.3f", fontsize=11, fontweight="bold", padding=3)
    ax.axhline(0.488, ls="--", color=GREY, lw=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(pairs)
    ax.set_ylim(0, 0.62); ax.set_ylabel("Agreement (micro F1)")
    ax.grid(axis="y", alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("The model agrees with each reference more than\nthe two references agree with each other")
    fig.tight_layout()
    fig.savefig(FIG / "report_second_reference.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_architecture():
    """A clean block diagram of the bi-temporal Attention Res-UNet."""
    fig, ax = plt.subplots(figsize=(11.5, 6.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 66); ax.axis("off")

    def box(x, y, w, h, text, fc, ec, fs=10.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                    fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold")

    def arrow(x1, y1, x2, y2, color="#444444"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=13, lw=1.6, color=color))

    ENC, DEC, AG, IN = "#cfe2f3", "#d9ead3", "#fce5cd", "#efefef"

    # column titles, well above the top boxes
    ax.text(37, 62, "ENCODER:  ResNet34 (ImageNet pretrained)",
            ha="center", fontsize=11.5, fontweight="bold", color=BLUE)
    ax.text(86, 62, "DECODER:  attention-gated U-Net",
            ha="center", fontsize=11.5, fontweight="bold", color=GREEN)

    # inputs (left)
    box(1, 47, 17, 6, "HLS year Y\n(R, G, B, NIR)", IN, "#888", fs=9.5)
    box(1, 38, 17, 6, "HLS year Y-1\n(R, G, B, NIR)", IN, "#888", fs=9.5)
    ax.text(9.5, 35.6, "8-channel early fusion", ha="center", fontsize=9, style="italic", color="#555")

    # encoder stack, top (conv1) to bottom (bottleneck); data flows downward
    enc = [("conv1: 8 to 64\n(multispectral injection)", 45),
           ("maxpool + layer1", 36), ("layer2", 27), ("layer3", 18), ("layer4 (bottleneck)", 9)]
    for txt, y in enc:
        box(24, y, 26, 6, txt, ENC, BLUE, fs=9 if "conv1" in txt else 10.5)
    for i in range(len(enc) - 1):
        arrow(37, enc[i][1], 37, enc[i + 1][1] + 6)
    arrow(18, 50, 24, 48); arrow(18, 41, 24, 47)

    # decoder stack, bottom to top; data flows upward
    dec_y = [18, 27, 36, 45]
    for y in dec_y:
        box(74, y, 24, 6, "Up + ConvBlock", DEC, GREEN)
    for i in range(len(dec_y) - 1):
        arrow(86, dec_y[i] + 6, 86, dec_y[i + 1])
    arrow(50, 12, 74, 21, color=GREEN)            # bottleneck into the first decoder block

    # attention gates on every skip (encoder level y == decoder level y)
    for y in dec_y:
        box(57, y, 10, 6, "AG", AG, ORANGE, fs=11)
        arrow(50, y + 3, 57, y + 3)               # encoder skip -> gate
        arrow(67, y + 3, 74, y + 3)               # gated skip -> decoder
        arrow(74, y + 1, 67, y + 1, color=ORANGE)  # gating signal (decoder -> gate)

    # output, clearly above the decoder column and below its title
    box(72, 53, 26, 6, "1x1 conv + sigmoid\n-> deforestation prob. (256 x 256)", IN, "#888", fs=9)
    arrow(86, 51, 86, 53)

    ax.text(50, 2.4,
            "Attention gates (AG) use the deeper decoder signal to suppress the intact-forest "
            "background in each skip before concatenation.\n"
            "Phase 1: encoder frozen, decoder trained.     Phase 2: whole network fine-tuned.",
            ha="center", fontsize=9.5, color="#444")
    fig.suptitle("Bi-temporal Attention Res-UNet", fontsize=15, fontweight="bold", y=1.0)
    fig.savefig(FIG / "report_architecture.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    config.ensure_dirs()
    fig_comparison(); print("saved report_model_comparison.png")
    fig_leakage(); print("saved report_leakage_effect.png")
    fig_secondref(); print("saved report_second_reference.png")
    fig_architecture(); print("saved report_architecture.png")


if __name__ == "__main__":
    main()
