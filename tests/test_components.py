"""Fast unit tests for the individual building blocks.

These need no data, no checkpoints and no GPU, so they run in a second and check
that the core functions and the model behave as documented.
"""
from collections import namedtuple

import numpy as np
import torch

from src.data.dataset import (_boxes_overlap, crop_or_pad, normalize_reflectance)
from src.data.downloader import _axis_km, chebyshev_km
from src.engine.metrics import _metrics_from_counts
from src.model import AmazonTransferUNet
from src.model.attention_resunet import AttentionGate
from src.model.losses import CombinedLoss, DiceLoss, FocalLoss


# ----------------------------- data utilities -----------------------------
def test_normalize_reflectance_maps_to_unit_range():
    # file value * 10000 / 0.25 = value * 40000, clipped to [0, 1].
    x = np.array([[0.0, 0.0000125, 0.0000250, 0.001]], dtype=np.float32)
    out = normalize_reflectance(x)
    assert np.allclose(out, [0.0, 0.5, 1.0, 1.0], atol=1e-4)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_crop_or_pad_crops_and_pads_to_size():
    # too big -> cropped
    assert crop_or_pad(np.ones((4, 300, 300), np.float32), 256).shape == (4, 256, 256)
    # too small -> padded with zeros in the new region
    out = crop_or_pad(np.ones((4, 200, 200), np.float32), 256)
    assert out.shape == (4, 256, 256)
    assert out[:, 0, 0].sum() == 4 and out[:, 255, 255].sum() == 0
    # 2D mask handled too
    assert crop_or_pad(np.ones((256, 256), np.float32), 256).shape == (256, 256)


# ----------------------------- geometry / overlap -----------------------------
def test_chebyshev_distance_and_axes():
    assert chebyshev_km(-60, -6, -60, -6) == 0.0           # same point
    x, y = _axis_km(-60, -6, -59, -6)                      # one degree of longitude
    assert 108 < x < 112 and y == 0.0                      # ~110 km east-west, 0 north-south


def test_boxes_overlap_logic():
    B = namedtuple("B", "left bottom right top")
    a = B(0, 0, 1, 1)
    overlapping = B(0.5, 0.5, 1.5, 1.5)
    disjoint = B(2, 2, 3, 3)
    assert _boxes_overlap(a, overlapping) is True
    assert _boxes_overlap(a, disjoint) is False


# ----------------------------- metrics -----------------------------
def test_metrics_perfect_and_known_values():
    perfect = _metrics_from_counts(tp=10, fp=0, fn=0)
    assert abs(perfect.f1 - 1) < 1e-3 and abs(perfect.iou - 1) < 1e-3

    m = _metrics_from_counts(tp=5, fp=5, fn=0)            # precision 0.5, recall 1.0
    assert abs(m.precision - 0.5) < 1e-3
    assert abs(m.recall - 1.0) < 1e-3
    assert abs(m.iou - 0.5) < 1e-3
    assert abs(m.f1 - 2 / 3) < 1e-3                       # harmonic mean of 0.5 and 1.0

    missed = _metrics_from_counts(tp=0, fp=0, fn=10)
    assert missed.recall < 1e-3                           # caught nothing


# ----------------------------- losses -----------------------------
def test_dice_loss_overlap():
    ones = torch.ones(2, 1, 8, 8)
    zeros = torch.zeros(2, 1, 8, 8)
    assert DiceLoss()(ones, ones).item() < 0.01           # perfect overlap -> ~0 loss
    assert DiceLoss()(zeros, ones).item() > 0.9           # no overlap -> ~1 loss


def test_focal_loss_focuses_on_hard_pixels():
    ones = torch.ones(2, 1, 8, 8)
    fc = FocalLoss()
    confident_right = torch.full((2, 1, 8, 8), 0.95)      # close to the truth
    confident_wrong = torch.full((2, 1, 8, 8), 0.05)      # far from the truth
    assert fc(confident_right, ones).item() < fc(confident_wrong, ones).item()


def test_combined_loss_scalar_and_valid_mask():
    pred = torch.rand(2, 1, 8, 8)
    target = (torch.rand(2, 1, 8, 8) > 0.5).float()
    loss = CombinedLoss()(pred, target)
    assert loss.dim() == 0 and loss.item() >= 0           # a single non-negative number
    # with a valid mask the loss must stay finite even if nothing is valid
    masked = CombinedLoss()(pred, target, valid=torch.zeros(2, 1, 8, 8))
    assert torch.isfinite(masked)


# ----------------------------- model -----------------------------
def test_attention_gate_preserves_skip_shape():
    g = torch.rand(2, 64, 8, 8)
    x = torch.rand(2, 64, 8, 8)
    out = AttentionGate(F_g=64, F_l=64, F_int=32)(g, x)
    assert out.shape == x.shape                           # gate re-weights, not reshapes


def test_model_forward_4_and_8_channels():
    for ch in (4, 8):
        model = AmazonTransferUNet(in_channels=ch).eval()
        x = torch.rand(2, ch, 128, 128)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 1, 128, 128)              # one probability per pixel
        assert out.min().item() >= 0.0 and out.max().item() <= 1.0  # sigmoid range


def test_freeze_and_unfreeze():
    model = AmazonTransferUNet(in_channels=4)
    model.freeze_encoder()
    # an encoder stage is frozen, but the new input layer stays trainable
    assert all(not p.requires_grad for p in model.encoder2.parameters())
    assert all(p.requires_grad for p in model.conv1.parameters())
    model.unfreeze_all()
    assert all(p.requires_grad for p in model.parameters())
