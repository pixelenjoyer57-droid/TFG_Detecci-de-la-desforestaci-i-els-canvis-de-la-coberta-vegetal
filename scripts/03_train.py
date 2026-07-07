"""Two-phase transfer-learning training (replaces legacy train.py + train_fase2.py).

CONCEPT - transfer learning in two phases. The encoder (ResNet34) already knows
generic visual features from ImageNet; the decoder starts random. Training
everything at once would let the random decoder's large early gradients corrupt
those good encoder features. So we train in two phases:

Phase 1 - feature extraction:
  python scripts/03_train.py --phase 1 --epochs 100
  ResNet34 encoder frozen (except the new multispectral conv1), LR 1e-4. Only the
  decoder learns, adapting to the good frozen features.
  Saves best model to models/phase1_best.pth.

Phase 2 - end-to-end fine-tuning:
  python scripts/03_train.py --phase 2 --epochs 40 --init models/phase1_best.pth
  Everything unfrozen, LR 1e-5 (10x smaller) so the whole network adapts gently
  without forgetting. Saves best model to models/phase2_best.pth.

After training, the BEST checkpoint (lowest validation loss, not the last epoch)
is evaluated on the held-out test set and a prediction grid + loss-curve figure
are written to outputs/figures.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, viz
from src.data import create_spatial_dataloaders, create_stratified_dataloaders
from src.engine import evaluate_model, train_model
from src.model import AmazonTransferUNet, CombinedLoss
from src.model.attention_resunet import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, choices=(1, 2), required=True)
    parser.add_argument("--epochs", type=int, default=None, help="default: 100 (phase 1) / 40 (phase 2)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=None, help="default: 1e-4 (phase 1) / 1e-5 (phase 2)")
    parser.add_argument("--init", default=None, help="checkpoint to start phase 2 from")
    parser.add_argument("--out", default=None, help="output checkpoint path")
    parser.add_argument("--split", choices=("random", "spatial"), default="spatial",
                        help="'spatial' (default) prevents geographic leakage between "
                             "train and evaluation; 'random' reproduces the legacy split")
    parser.add_argument("--bitemporal", action="store_true",
                        help="8-channel input: stack year Y-1 with year Y and apply the "
                             "prior-year/no-data ignore mask (change-detection formulation)")
    args = parser.parse_args()

    config.ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    epochs = args.epochs or (100 if args.phase == 1 else 40)
    lr = args.lr or (1e-4 if args.phase == 1 else 1e-5)
    in_channels = 8 if args.bitemporal else 4
    tag = "bitemporal" if args.bitemporal else "single"
    out_path = Path(args.out) if args.out else config.MODELS_DIR / f"{tag}_phase{args.phase}_best.pth"

    print(f"Building dataloaders ({args.split} split, {tag}, {in_channels}ch)...")
    loader_fn = create_spatial_dataloaders if args.split == "spatial" else create_stratified_dataloaders
    train_loader, val_loader, test_loader = loader_fn(batch_size=args.batch_size,
                                                      bitemporal=args.bitemporal)

    if args.phase == 1:
        model = AmazonTransferUNet(num_classes=1, in_channels=in_channels, verbose=True).to(device)
        model.freeze_encoder()
        print(f"[Phase 1] Encoder frozen (except {in_channels}-channel conv1).")
    else:
        default_init = config.MODELS_DIR / f"{tag}_phase1_best.pth"
        init = Path(args.init) if args.init else default_init
        if not init.exists():
            init = config.CHECKPOINTS["phase1"]
        print(f"[Phase 2] Loading initial weights from {init}")
        model = load_checkpoint(init, device, in_channels=in_channels)
        model.unfreeze_all()

    # Focal + Dice in equal parts: with ~98% forest, plain cross-entropy is
    # minimised by predicting "forest" everywhere. Focal focuses on the rare hard
    # pixels; Dice optimises overlap directly. Together they force real detection.
    criterion = CombinedLoss(weight_dice=0.5, weight_focal=0.5)
    history_csv = config.TABLES_DIR / f"loss_history_{tag}_phase{args.phase}.csv"

    history, best_val = train_model(
        model, criterion, train_loader, val_loader, device,
        epochs=epochs, lr=lr, checkpoint_path=out_path, history_csv=history_csv,
    )
    print(f"\nBest validation loss: {best_val:.4f} (checkpoint: {out_path})")

    viz.loss_curves(history, config.FIGURES_DIR / f"loss_curve_{tag}_phase{args.phase}.png",
                    title=f"{tag.capitalize()} Phase {args.phase}: Training vs Validation Loss")

    # Evaluate the BEST saved weights (not the last epoch) on the test set.
    model = load_checkpoint(out_path, device, in_channels=in_channels)
    micro, batch_mean, first_batch = evaluate_model(model, test_loader, device)

    print("\n" + "=" * 56)
    print(f"TEST-SET RESULTS ({tag} phase {args.phase}, best checkpoint)")
    print("=" * 56)
    print(f"{'metric':<10}{'global (micro)':>18}{'batch-mean':>18}")
    for key in ("IoU", "F1", "Precision", "Recall"):
        print(f"{key:<10}{micro.as_dict()[key]:>18.4f}{batch_mean.as_dict()[key]:>18.4f}")
    print("=" * 56)

    images, masks, preds = first_batch
    viz.prediction_grid(images, masks, preds,
                        config.FIGURES_DIR / f"predictions_{tag}_phase{args.phase}.png",
                        title=f"Attention Res-UNet ({tag}) - Phase {args.phase} predictions")


if __name__ == "__main__":
    main()
