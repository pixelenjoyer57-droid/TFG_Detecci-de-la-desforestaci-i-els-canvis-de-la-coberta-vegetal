"""The model and its loss functions.

  attention_resunet.py  the Attention Res-UNet: a ResNet34 encoder pretrained on
                        ImageNet, an attention-gated U-Net decoder, the
                        multispectral injection (4 or 8 input channels) and the
                        two-phase freeze/unfreeze helpers
  losses.py             Focal + Dice combined loss for the ~98/2 class imbalance
"""
from .attention_resunet import AmazonTransferUNet, AttentionGate, ConvBlock
from .losses import CombinedLoss, DiceLoss, FocalLoss

__all__ = [
    "AmazonTransferUNet",
    "AttentionGate",
    "ConvBlock",
    "CombinedLoss",
    "DiceLoss",
    "FocalLoss",
]
