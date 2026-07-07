"""Figure generation: RGB display stretch, prediction grids, loss curves."""
import matplotlib

matplotlib.use("Agg")  # headless: scripts save figures, never open windows
import matplotlib.pyplot as plt
import numpy as np


def display_rgb(img_chw: np.ndarray, gamma: float = 1.4) -> np.ndarray:
    """(C,H,W) normalized model input -> (H,W,3) gamma-brightened RGB.

    Forest surface reflectance is low, so the raw RGB looks very dark. A gamma
    above 1 brightens the mid-tones for display only; it never touches the data
    the model sees. The first three channels are R, G, B (the 4th is NIR).
    """
    rgb = np.asarray(img_chw)[:3].transpose(1, 2, 0)
    return np.clip(np.power(np.clip(rgb, 0, 1), 1.0 / gamma), 0, 1)


def prediction_grid(images, masks, preds, out_path, max_rows: int = 4, title: str | None = None):
    """Side-by-side Input / Ground Truth / Prediction comparison figure."""
    n = min(max_rows, images.shape[0])
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n), squeeze=False)
    if title:
        fig.suptitle(title, fontsize=16, fontweight="bold", y=0.995)

    for j in range(n):
        axes[j][0].imshow(display_rgb(images[j].numpy()))
        axes[j][1].imshow(masks[j, 0].numpy(), cmap="Reds", vmin=0, vmax=1)
        axes[j][2].imshow(preds[j, 0].numpy(), cmap="Reds", vmin=0, vmax=1)
        for k in range(3):
            axes[j][k].axis("off")
        if j == 0:
            axes[j][0].set_title("Input (HLS RGB)", fontsize=13, fontweight="bold")
            axes[j][1].set_title("Ground Truth (Hansen)", fontsize=13, fontweight="bold")
            axes[j][2].set_title("Prediction", fontsize=13, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Figure saved: {out_path}")


def loss_curves(history: dict, out_path, title: str = "Training vs Validation Loss"):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(history["epoch"], history["train_loss"], label="Training loss", color="tab:blue")
    ax.plot(history["epoch"], history["val_loss"], label="Validation loss", color="tab:red")
    best_i = int(np.argmin(history["val_loss"]))
    ax.scatter(history["epoch"][best_i], history["val_loss"][best_i],
               color="gold", edgecolor="black", zorder=5, s=80, label="Best checkpoint")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Combined loss (Focal + Dice)")
    ax.set_title(title, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Figure saved: {out_path}")
