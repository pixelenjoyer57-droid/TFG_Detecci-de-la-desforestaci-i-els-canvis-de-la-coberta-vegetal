"""Integration tests that use the real downloaded patches and trained checkpoints.

They are skipped automatically if the data or the checkpoint is not present (for
example on a fresh clone), so the suite still passes anywhere. The `slow` test at
the end actually reproduces the headline result on the real test set.
"""
import os

import pytest

from conftest import BITEMPORAL_CKPT, have_data


requires_data = pytest.mark.skipif(not have_data(), reason="no downloaded patches present")
requires_ckpt = pytest.mark.skipif(not os.path.exists(BITEMPORAL_CKPT),
                                   reason="bi-temporal checkpoint not present")


@requires_data
def test_spatial_split_is_disjoint_and_builds():
    from src.data import create_spatial_dataloaders
    train, val, test = create_spatial_dataloaders(batch_size=2, verbose=False)
    assert len(train.dataset) > 0 and len(test.dataset) > 0
    # the single-image loader yields 4-channel images
    img, mask = next(iter(test))
    assert img.shape[1] == 4 and mask.shape[1] == 1


@requires_data
def test_bitemporal_loader_shapes_and_valid_mask():
    from src.data import create_spatial_dataloaders
    train, val, test = create_spatial_dataloaders(batch_size=2, verbose=False, bitemporal=True)
    img, mask, valid = next(iter(train))
    assert img.shape[1] == 8                       # two dates stacked
    assert valid.min().item() >= 0.0 and valid.max().item() <= 1.0
    assert 0.5 < valid.float().mean().item() <= 1.0  # most pixels are valid


@requires_ckpt
def test_checkpoint_loads_and_autodetects_channels(device):
    from src.model.attention_resunet import load_checkpoint
    model = load_checkpoint(BITEMPORAL_CKPT, device)
    assert model.in_channels == 8                  # detected from the saved weights


@requires_ckpt
@requires_data
def test_checkpoint_runs_on_one_real_batch(device):
    import torch
    from src.data import create_spatial_dataloaders
    from src.model.attention_resunet import load_checkpoint
    _, _, test = create_spatial_dataloaders(batch_size=2, verbose=False, bitemporal=True)
    model = load_checkpoint(BITEMPORAL_CKPT, device)
    img, mask, valid = next(iter(test))
    with torch.no_grad():
        out = model(img.to(device))
    assert out.shape == mask.shape
    assert out.min().item() >= 0.0 and out.max().item() <= 1.0


@pytest.mark.slow
@requires_ckpt
@requires_data
def test_bitemporal_model_reproduces_headline_f1(device):
    """The bi-temporal model should score a sane F1 (~0.55) on the honest test set.

    This is the result-reproduction test: it confirms the trained model, the data
    and the evaluation code together still produce the number reported in the
    thesis. Run with: pytest -m slow
    """
    from src.data import create_spatial_dataloaders
    from src.engine import evaluate_model
    from src.model.attention_resunet import load_checkpoint

    _, _, test = create_spatial_dataloaders(batch_size=8, verbose=False, bitemporal=True)
    model = load_checkpoint(BITEMPORAL_CKPT, device)
    micro, _, _ = evaluate_model(model, test, device)
    print(f"\nbi-temporal test-set: F1={micro.f1:.3f} IoU={micro.iou:.3f} "
          f"P={micro.precision:.3f} R={micro.recall:.3f}")
    assert 0.40 < micro.f1 < 0.75                  # sane range around the reported 0.55
