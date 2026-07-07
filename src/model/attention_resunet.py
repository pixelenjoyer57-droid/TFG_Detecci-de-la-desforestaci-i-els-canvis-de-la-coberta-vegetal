"""Attention Res-UNet: ResNet34 encoder (ImageNet) + attention-gated U-Net decoder.

This is the model of the project. It is a U-Net (an encoder-decoder for image
segmentation) where:
  - the ENCODER is a ResNet34 pre-trained on ImageNet (transfer learning, to
    fight overfitting on a small dataset);
  - the first convolution is rebuilt to accept 4 channels (R,G,B,NIR) or 8
    channels (two dates, for bi-temporal change detection) instead of the 3
    (RGB) that ResNet expects ("multispectral injection");
  - the DECODER uses ATTENTION GATES on every skip connection. The gates act as
    learned spatial filters that suppress the ~98% intact-forest background and
    keep the ~2% deforestation signal, which directly fights the class imbalance.

The shapes below assume a 256x256 input. Each encoder stage halves the spatial
size and (mostly) doubles the channels; the decoder reverses that.

IMPORTANT: the attribute names (encoder0..encoder4, Up4/Att4/Up_conv4, ...,
final_up, outc) are the keys under which the trained weights are saved in the
.pth files. Renaming them would break loading of existing checkpoints.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import ResNet34_Weights


class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al., 2018).

    It receives two inputs:
      g = the "gating signal", the deeper, semantically richer decoder features
          (they know *what* is in the image but at low resolution);
      x = the high-resolution encoder features arriving through the skip
          connection (they know *where* things are but carry a lot of irrelevant
          background).
    The gate computes a per-pixel coefficient in [0, 1] (a soft mask) and
    multiplies it into x. Pixels the deeper signal considers irrelevant (intact
    forest) are pushed toward 0 before they are concatenated into the decoder.
    """

    def __init__(self, F_g: int, F_l: int, F_int: int):
        # F_g: channels of the gating signal g; F_l: channels of the skip x;
        # F_int: shared intermediate channel size where g and x are compared.
        super().__init__()
        # Project the gating signal to the intermediate space (1x1 conv = a
        # per-pixel linear mix of channels, no spatial mixing).
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
        )
        # Project the skip features to the same intermediate space.
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
        )
        # Collapse the intermediate features to a single-channel attention map
        # and squash it to [0, 1] with a sigmoid (this is the soft mask).
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # Add the two projections and pass through ReLU: where g and x "agree"
        # that something relevant is present, the sum is large and positive.
        psi = self.relu(self.W_g(g) + self.W_x(x))
        # Turn that into a 0..1 attention coefficient per pixel.
        psi = self.psi(psi)
        # Re-weight the skip features: relevant pixels kept, background suppressed.
        return x * psi


class ConvBlock(nn.Module):
    """The standard U-Net decoder block: two (3x3 conv -> BatchNorm -> ReLU).

    The 3x3 convolutions mix neighbouring pixels (spatial context); BatchNorm
    stabilises training; ReLU adds the non-linearity. Used after each upsampling
    + concatenation step to refine the merged features.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),  # padding=1 keeps the size
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class AmazonTransferUNet(nn.Module):
    """The full Attention Res-UNet.

    num_classes=1 because the task is binary per pixel (deforestation or not),
    so the output is a single probability channel.
    in_channels=4 is the single-image model (R,G,B,NIR). in_channels=8 is the
    bi-temporal model (year Y-1 stacked with year Y, 4 bands each).
    """

    def __init__(self, num_classes: int = 1, in_channels: int = 4, verbose: bool = False):
        super().__init__()
        self.in_channels = in_channels

        # ----- ENCODER: a ResNet34 pre-trained on ImageNet -----
        # Transfer learning: the encoder already knows generic visual features
        # (edges, textures), so it needs far less data to adapt than training
        # from scratch would. This was essential given the small dataset.
        if verbose:
            print("Loading pre-trained ResNet34 encoder...")
        base_model = models.resnet34(weights=ResNet34_Weights.DEFAULT)

        # ----- Multispectral injection -----
        # ResNet's first conv (conv1) expects 3 input channels (RGB). Our input
        # has 4 (RGB + NIR) or 8 (two dates). We rebuild conv1 for in_channels
        # but keep the pretrained knowledge: for each group of 4 channels (one
        # satellite image), the R,G,B filters are copied from ImageNet, and the
        # new NIR filter is set to the MEAN of the R,G,B filters, so it starts as
        # a sensible edge/texture detector rather than random noise (which would
        # destabilise early training). For the 8-channel (two-date) model both
        # groups are initialised the same way; the network then learns to compare
        # the two dates by itself.
        old_conv = base_model.conv1
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            for blk in range(in_channels // 4):     # one block of 4 per date
                off = blk * 4
                self.conv1.weight[:, off:off + 3] = old_conv.weight          # R,G,B cloned
                self.conv1.weight[:, off + 3] = old_conv.weight.mean(dim=1)   # NIR = mean(RGB)
            # safety for any channel count that is not a multiple of 4
            for c in range((in_channels // 4) * 4, in_channels):
                self.conv1.weight[:, c] = old_conv.weight.mean(dim=1)

        # Re-expose the ResNet stages as named encoder levels. The comments give
        # the output (channels) and, for a 256x256 input, the spatial size.
        self.encoder0 = nn.Sequential(self.conv1, base_model.bn1, base_model.relu)  # 64 ch, 128x128
        self.encoder1 = nn.Sequential(base_model.maxpool, base_model.layer1)        # 64 ch, 64x64
        self.encoder2 = base_model.layer2                                           # 128 ch, 32x32
        self.encoder3 = base_model.layer3                                           # 256 ch, 16x16
        self.encoder4 = base_model.layer4                                           # 512 ch, 8x8 (bottleneck)

        # ----- DECODER: upsample, gate the skip, concatenate, refine -----
        # Each level: ConvTranspose2d doubles the spatial size; an AttentionGate
        # filters the matching encoder skip; the two are concatenated and a
        # ConvBlock refines them. Channel sizes mirror the encoder.
        self.Up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)  # 8x8 -> 16x16
        self.Att4 = AttentionGate(F_g=256, F_l=256, F_int=128)
        self.Up_conv4 = ConvBlock(512, 256)   # 256 (upsampled) + 256 (skip) = 512 in

        self.Up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)  # 16 -> 32
        self.Att3 = AttentionGate(F_g=128, F_l=128, F_int=64)
        self.Up_conv3 = ConvBlock(256, 128)

        self.Up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)   # 32 -> 64
        self.Att2 = AttentionGate(F_g=64, F_l=64, F_int=32)
        self.Up_conv2 = ConvBlock(128, 64)

        self.Up1 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)    # 64 -> 128
        self.Att1 = AttentionGate(F_g=64, F_l=64, F_int=32)
        self.Up_conv1 = ConvBlock(128, 64)

        # Final upsample back to full 256x256, then a 1x1 conv to 1 channel and a
        # sigmoid to turn the score into a probability in (0, 1).
        self.final_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)  # 128 -> 256
        self.outc = nn.Conv2d(32, num_classes, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def freeze_encoder(self) -> None:
        """Phase 1 (feature extraction). Freeze the pretrained ResNet stages so
        their good ImageNet weights are not corrupted by the large early
        gradients coming from the randomly-initialised decoder. The new input
        layer (conv1) stays trainable because it has the never-seen NIR channel.
        """
        for enc in (self.encoder0, self.encoder1, self.encoder2, self.encoder3, self.encoder4):
            for param in enc.parameters():
                param.requires_grad = False
        for param in self.conv1.parameters():
            param.requires_grad = True

    def unfreeze_all(self) -> None:
        """Phase 2 (fine-tuning). Once the decoder has stabilised, unfreeze
        everything and train end-to-end with a small learning rate so the
        encoder adapts gently to satellite imagery."""
        for param in self.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ----- Encoder pass (going down: smaller, deeper) -----
        e0 = self.encoder0(x)   # 128x128 x 64
        e1 = self.encoder1(e0)  # 64x64  x 64
        e2 = self.encoder2(e1)  # 32x32  x 128
        e3 = self.encoder3(e2)  # 16x16  x 256
        e4 = self.encoder4(e3)  # 8x8    x 512 (bottleneck)

        # ----- Decoder pass (going up: larger, with gated skips) -----
        # The `if shape != shape: interpolate` guards handle the off-by-one
        # pixel sizes that can occur when an input is not a clean power of two,
        # so the upsampled tensor always matches its skip before concatenation.
        d4 = self.Up4(e4)
        if d4.shape != e3.shape:
            d4 = F.interpolate(d4, size=e3.shape[2:])
        x3 = self.Att4(g=d4, x=e3)                       # gate the e3 skip
        d4 = self.Up_conv4(torch.cat((x3, d4), dim=1))   # concat + refine

        d3 = self.Up3(d4)
        if d3.shape != e2.shape:
            d3 = F.interpolate(d3, size=e2.shape[2:])
        x2 = self.Att3(g=d3, x=e2)
        d3 = self.Up_conv3(torch.cat((x2, d3), dim=1))

        d2 = self.Up2(d3)
        if d2.shape != e1.shape:
            d2 = F.interpolate(d2, size=e1.shape[2:])
        x1 = self.Att2(g=d2, x=e1)
        d2 = self.Up_conv2(torch.cat((x1, d2), dim=1))

        d1 = self.Up1(d2)
        if d1.shape != e0.shape:
            d1 = F.interpolate(d1, size=e0.shape[2:])
        x0 = self.Att1(g=d1, x=e0)
        d1 = self.Up_conv1(torch.cat((x0, d1), dim=1))

        # Back to full resolution; make sure it matches the input size exactly.
        out = self.final_up(d1)
        if out.shape[2:] != x.shape[2:]:
            out = F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)

        # 1x1 conv to a single channel, sigmoid -> per-pixel probability.
        return self.sigmoid(self.outc(out))


def load_checkpoint(path, device, num_classes: int = 1, in_channels: int = 4) -> AmazonTransferUNet:
    """Build the network and load a saved state dict onto the given device.

    in_channels must match how the checkpoint was trained (4 for the
    single-image model, 8 for the bi-temporal one). It is auto-detected from the
    saved conv1 weights, so the caller does not have to remember which is which.
    """
    state = torch.load(path, map_location=device)
    # conv1.weight has shape (64, in_channels, 7, 7); its 2nd dim tells us 4 or 8.
    if "conv1.weight" in state:
        in_channels = state["conv1.weight"].shape[1]
    model = AmazonTransferUNet(num_classes=num_classes, in_channels=in_channels).to(device)
    model.load_state_dict(state)
    model.eval()  # evaluation mode: disables any train-only behaviour (e.g. BN stats update)
    return model
