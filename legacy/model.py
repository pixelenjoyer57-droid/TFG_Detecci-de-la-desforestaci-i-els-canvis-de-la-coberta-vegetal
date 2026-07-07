import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import ResNet34_Weights

# ==========================================
# 1. FUNCIONES DE PÉRDIDA (Para el Desbalance)
# ==========================================
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    def forward(self, inputs, targets):
        inputs = inputs.view(-1); targets = targets.view(-1)
        intersection = (inputs * targets).sum()                            
        return 1 - ((2.*intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth))

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.8, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha; self.gamma = gamma
    def forward(self, inputs, targets):
        inputs = inputs.view(-1); targets = targets.view(-1)
        BCE = F.binary_cross_entropy(inputs, targets, reduction='none')
        BCE_EXP = torch.exp(-BCE)
        return (self.alpha * (1 - BCE_EXP)**self.gamma * BCE).mean()

class CombinedLoss(nn.Module):
    def __init__(self, weight_dice=0.5, weight_focal=0.5):
        super(CombinedLoss, self).__init__()
        self.dice = DiceLoss(); self.focal = FocalLoss(alpha=0.8, gamma=2)
        self.w_d = weight_dice; self.w_f = weight_focal
    def forward(self, inputs, targets):
        return self.w_d * self.dice(inputs, targets) + self.w_f * self.focal(inputs, targets)

# ==========================================
# 2. BLOQUES DE ATENCIÓN Y DECODER (De Eliason et al.)
# ==========================================
class AttentionGate(nn.Module):
    """Filtra el ruido del bosque y se centra en las cicatrices de deforestación"""
    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate, self).__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g); x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.conv(x)

# ==========================================
# 3. LA JOYA DEL TFG: ATTENTION RES-UNET (4 CANALES)
# ==========================================
class AmazonTransferUNet(nn.Module):
    def __init__(self, num_classes=1):
        super(AmazonTransferUNet, self).__init__()
        
        # --- ENCODER: PREENTRENADO (RESNET34) ---
        print("Cargando Encoder ResNet34 preentrenado...")
        base_model = models.resnet34(weights=ResNet34_Weights.DEFAULT)
        
        # Adaptar la primera capa para RGB + NIR (4 canales)
        old_conv = base_model.conv1
        self.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            self.conv1.weight[:, :3] = old_conv.weight
            self.conv1.weight[:, 3] = old_conv.weight.mean(dim=1)
            
        self.encoder0 = nn.Sequential(self.conv1, base_model.bn1, base_model.relu) # -> 64
        self.encoder1 = nn.Sequential(base_model.maxpool, base_model.layer1)       # -> 64
        self.encoder2 = base_model.layer2                                          # -> 128
        self.encoder3 = base_model.layer3                                          # -> 256
        self.encoder4 = base_model.layer4                                          # -> 512
        
        # --- DECODER: ESTADO DEL ARTE CON ATTENTION GATES ---
        print("Ensamblando Decoder con Attention Gates...")
        self.Up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.Att4 = AttentionGate(F_g=256, F_l=256, F_int=128)
        self.Up_conv4 = ConvBlock(512, 256)

        self.Up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.Att3 = AttentionGate(F_g=128, F_l=128, F_int=64)
        self.Up_conv3 = ConvBlock(256, 128)

        self.Up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.Att2 = AttentionGate(F_g=64, F_l=64, F_int=32)
        self.Up_conv2 = ConvBlock(128, 64)

        self.Up1 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.Att1 = AttentionGate(F_g=64, F_l=64, F_int=32)
        self.Up_conv1 = ConvBlock(128, 64)

        self.final_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.outc = nn.Conv2d(32, num_classes, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # ENCODER
        e0 = self.encoder0(x)  
        e1 = self.encoder1(e0) 
        e2 = self.encoder2(e1) 
        e3 = self.encoder3(e2) 
        e4 = self.encoder4(e3) 
        
        # DECODER CON ATTENTION GATES
        d4 = self.Up4(e4)
        if d4.shape != e3.shape: d4 = F.interpolate(d4, size=e3.shape[2:])
        x3 = self.Att4(g=d4, x=e3)
        d4 = self.Up_conv4(torch.cat((x3, d4), dim=1))
        
        d3 = self.Up3(d4)
        if d3.shape != e2.shape: d3 = F.interpolate(d3, size=e2.shape[2:])
        x2 = self.Att3(g=d3, x=e2)
        d3 = self.Up_conv3(torch.cat((x2, d3), dim=1))
        
        d2 = self.Up2(d3)
        if d2.shape != e1.shape: d2 = F.interpolate(d2, size=e1.shape[2:])
        x1 = self.Att2(g=d2, x=e1)
        d2 = self.Up_conv2(torch.cat((x1, d2), dim=1))
        
        d1 = self.Up1(d2)
        if d1.shape != e0.shape: d1 = F.interpolate(d1, size=e0.shape[2:])
        x0 = self.Att1(g=d1, x=e0)
        d1 = self.Up_conv1(torch.cat((x0, d1), dim=1))
        
        out = self.final_up(d1)
        if out.shape[2:] != x.shape[2:]:
            out = F.interpolate(out, size=x.shape[2:], mode='bilinear', align_corners=False)
            
        return self.sigmoid(self.outc(out))