"""Best and worst bi-temporal predictions on the honest test set.

Honesty matters for the report, so this figure shows both ends: the patches where
the model does very well and the patches where it does badly, side by side. It
scores every test patch by F1 (with the prior-year ignore mask honoured), keeps
only patches that actually contain deforestation (so a "bad" case is a real
failure, not an empty patch), and renders the clear best and worst ones.

Columns: year Y-1 composite, year Y composite, Hansen label, model prediction.

  python scripts/17_prediction_gallery.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import create_spatial_dataloaders
from src.model.attention_resunet import load_checkpoint
from src.viz import display_rgb

CKPT = config.MODELS_DIR / "bitemporal_phase2_best.pth"
THRESHOLD = 0.6          # the report's validation-tuned operating point
MIN_LOSS_PX = 800        # only judge patches that really contain deforestation
N_EACH = 3               # how many good and how many bad to show


@torch.no_grad()
def score_patches(model, dataset, device):
    """Return (index, f1, loss_px) for every test patch with enough real loss."""
    scored = []
    for i in range(len(dataset)):
        stacked, mask, valid = dataset[i]
        m = mask[0].numpy()
        v = valid[0].numpy()
        loss_px = int((m > 0.5).sum())
        if loss_px < MIN_LOSS_PX:
            continue
        prob = model(stacked.unsqueeze(0).to(device))[0, 0].cpu().numpy()
        pred = (prob > THRESHOLD) & (v > 0.5)
        gt = (m > 0.5) & (v > 0.5)
        tp = float(np.sum(pred & gt))
        fp = float(np.sum(pred & ~gt))
        fn = float(np.sum(~pred & gt))
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-6)
        scored.append((i, f1, loss_px))
    scored.sort(key=lambda x: x[1])
    return scored


@torch.no_grad()
def render(model, dataset, device, picks, out):
    rows = len(picks)
    fig, axes = plt.subplots(rows, 4, figsize=(11.5, 2.9 * rows))
    cols = ["Year Y-1 (before)", "Year Y (after)", "Reference (Hansen)", "Model prediction"]
    for r, (idx, f1, _px, tag) in enumerate(picks):
        stacked, mask, valid = dataset[idx]
        cur = display_rgb(stacked[:4].numpy())          # year Y  = channels 0-3
        prev = display_rgb(stacked[4:8].numpy())        # year Y-1 = channels 4-7
        prob = model(stacked.unsqueeze(0).to(device))[0, 0].cpu().numpy()
        pred = (prob > THRESHOLD).astype(float)
        gt = mask[0].numpy()

        axes[r, 0].imshow(prev)
        axes[r, 1].imshow(cur)
        axes[r, 2].imshow(gt, cmap="Reds", vmin=0, vmax=1)
        axes[r, 3].imshow(pred, cmap="Reds", vmin=0, vmax=1)
        for c in range(4):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(cols[c], fontsize=13, fontweight="bold", pad=10)
        # left-margin label: which group, and the patch F1
        colour = "#1a7a3a" if tag == "good" else "#b3261e"
        axes[r, 0].set_ylabel(f"{'GOOD' if tag == 'good' else 'POOR'}\nF1 = {f1:.2f}",
                              fontsize=12, fontweight="bold", color=colour, rotation=0,
                              ha="right", va="center", labelpad=38)

    fig.suptitle("Bi-temporal model on unseen test patches: best and worst cases",
                 fontsize=16, fontweight="bold", y=0.995)
    fig.text(0.5, 0.005,
             "The model is precise on large, clear clearings (top) and misses small, "
             "scattered disturbances (bottom), where the Hansen reference is also least certain.",
             ha="center", fontsize=10.5, style="italic", color="#444444")
    plt.tight_layout(rect=[0.04, 0.02, 1, 0.97])
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out.name)


def render_distribution(scored, out):
    """Histogram of per-patch F1, which is strongly bimodal: patches tend to be
    either almost entirely correct or almost entirely missed."""
    f1s = [f1 for _, f1, _ in scored]
    mean = float(np.mean(f1s))
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.hist(f1s, bins=20, range=(0, 1), color="#2b6cb0", edgecolor="white")
    ax.axvline(mean, color="#dd6b20", ls="--", lw=2, label=f"mean F1 = {mean:.2f}")
    ax.set_xlabel("per-patch F1", fontsize=12)
    ax.set_ylabel("number of test patches", fontsize=12)
    ax.set_title("Per-patch F1 is bimodal: patches are mostly right or mostly wrong",
                 fontsize=13, fontweight="bold")
    ax.legend(frameon=False, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out.name)


def main():
    config.ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading bi-temporal model on {device}...")
    model = load_checkpoint(CKPT, device)
    _, _, test = create_spatial_dataloaders(batch_size=1, verbose=False, bitemporal=True)
    scored = score_patches(model, test.dataset, device)
    print(f"scored {len(scored)} test patches with >= {MIN_LOSS_PX} loss px")
    worst = [(i, f1, px, "poor") for i, f1, px in scored[:N_EACH]]
    best = [(i, f1, px, "good") for i, f1, px in scored[-N_EACH:][::-1]]
    render(model, test.dataset, device, best + worst,
           config.FIGURES_DIR / "report_predictions_good_bad.png")
    render_distribution(scored, config.FIGURES_DIR / "report_f1_distribution.png")


if __name__ == "__main__":
    main()
