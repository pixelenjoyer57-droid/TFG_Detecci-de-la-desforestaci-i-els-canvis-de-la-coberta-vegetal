"""Loss functions engineered for the ~98/2 class imbalance of the dataset.

The loss is the single number training minimises. With about 98% of pixels being
intact forest, an ordinary loss (binary cross-entropy) is minimised by predicting
"forest" everywhere: high accuracy, zero detection. We therefore combine two
losses that both push the model to find the rare deforestation class:

  CombinedLoss = 0.5 * FocalLoss + 0.5 * DiceLoss

- Focal loss down-weights the easy, overwhelming "intact forest" pixels and
  concentrates the gradient on the hard, rare deforestation pixels.
- Dice loss optimises the global spatial OVERLAP with the Hansen mask (it is
  closely related to the IoU metric), which is robust on background-dominated
  patches.

Every loss accepts an optional `valid` mask. In the bi-temporal model some
pixels (old clearings, no-data) are excluded from training and scoring; the mask
is 1 where a pixel counts and 0 where it should be ignored.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _flatten(*tensors):
    # Losses do not care about spatial layout, only about the set of pixel
    # values, so we flatten each tensor to 1D before computing.
    return [t.reshape(-1) for t in tensors]


class DiceLoss(nn.Module):
    """Dice loss = 1 - Dice coefficient.

    The Dice coefficient is 2*|A and B| / (|A| + |B|), the overlap between the
    predicted mask A and the true mask B. It is 1 for a perfect match and 0 for
    no overlap, so 1 - Dice is a loss to minimise. `smooth` avoids dividing by
    zero when a patch has no deforestation at all.
    """

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, inputs, targets, valid=None) -> torch.Tensor:
        inputs, targets = _flatten(inputs, targets)
        if valid is not None:
            # Zero out ignored pixels so they contribute to neither the overlap
            # nor the totals.
            (valid,) = _flatten(valid)
            inputs = inputs * valid
            targets = targets * valid
        # Soft intersection: inputs are probabilities in (0,1), not hard 0/1.
        intersection = (inputs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth)
        return 1 - dice


class FocalLoss(nn.Module):
    """Focal loss (Lin et al., 2017).

    It starts from binary cross-entropy and multiplies it by (1 - pt)^gamma,
    where pt is the probability the model assigned to the correct class. For an
    easy pixel the model is already confident (pt near 1), so (1 - pt)^gamma is
    near 0 and that pixel barely contributes; for a hard, misclassified pixel
    (pt small) the factor is near 1 and it contributes fully. The effect is to
    focus the training on the hard, rare deforestation pixels. `alpha` is an
    overall weight and `gamma` controls how aggressively easy pixels are
    down-weighted (gamma=2 is the standard value).
    """

    def __init__(self, alpha: float = 0.8, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets, valid=None) -> torch.Tensor:
        inputs, targets = _flatten(inputs, targets)
        # Per-pixel cross-entropy (no averaging yet).
        bce = F.binary_cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-bce)  # exp(-cross_entropy) = probability of the true class
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        if valid is not None:
            # Average only over the pixels that count (mask out the rest).
            (valid,) = _flatten(valid)
            return (focal * valid).sum() / (valid.sum() + 1e-6)
        return focal.mean()


class CombinedLoss(nn.Module):
    """Half Dice, half Focal. The two are complementary: Dice cares about the
    global overlap (good for thin, sparse targets), Focal cares about hard
    individual pixels (good for the imbalance). Soundararajan et al. (2025) use
    focal loss for the same imbalance; combining it with Dice is common practice
    for imbalanced segmentation.
    """

    def __init__(self, weight_dice: float = 0.5, weight_focal: float = 0.5):
        super().__init__()
        self.dice = DiceLoss()
        self.focal = FocalLoss(alpha=0.8, gamma=2)
        self.w_d = weight_dice
        self.w_f = weight_focal

    def forward(self, inputs, targets, valid=None) -> torch.Tensor:
        # `valid`: optional {0,1} mask of pixels that count (excludes prior-year
        # loss and no-data in the bi-temporal model). None means all pixels count.
        return self.w_d * self.dice(inputs, targets, valid) + \
            self.w_f * self.focal(inputs, targets, valid)
