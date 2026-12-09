"""Bộ dò biển báo kiểu CenterNet trên nền MobileNetV3-Large (torchvision, BSD).

Đầu vào: ảnh RGB float 0..255, NCHW, 512x512 (khung camera kéo giãn thành vuông,
giống cách bộ ảnh Roboflow được chuẩn hoá về 640x640).
Đầu ra: [N, C+4, 64, 64] = heatmap (sigmoid, C lớp) + wh (log, theo ô lưới) + offset.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

SIZE = 512
STRIDE = 8
GRID = SIZE // STRIDE

CLASSES = [
    'bus_station', 'danger_left', 'danger_right', 'no_u_turn', 'no_entry',
    'no_container', 'no_left', 'no_parking', 'no_right', 'no_stopping',
    'keep_right', 'pedestrian', 'roundabout', 'slow', 'max40', 'max50', 'max60',
    'stop', 'traffic_light', 'weight_limit', 'junction', 'side_left', 'side_right',
]
NC = len(CLASSES)


class SignNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        w = torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        f = torchvision.models.mobilenet_v3_large(weights=w).features
        self.s8, self.s16, self.s32 = f[:7], f[7:13], f[13:]
        ch = 96
        self.l8 = nn.Conv2d(40, ch, 1)
        self.l16 = nn.Conv2d(112, ch, 1)
        self.l32 = nn.Conv2d(960, ch, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True),
        )
        self.hm = nn.Conv2d(ch, NC, 1)
        self.reg = nn.Conv2d(ch, 4, 1)
        nn.init.constant_(self.hm.bias, -4.6)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def forward(self, x):
        x = (x - self.mean) / self.std
        a = self.s8(x)
        b = self.s16(a)
        c = self.s32(b)
        p = self.l32(c)
        p = F.interpolate(p, scale_factor=2.0, mode='nearest') + self.l16(b)
        p = F.interpolate(p, scale_factor=2.0, mode='nearest') + self.l8(a)
        p = self.fuse(p)
        return torch.cat([torch.sigmoid(self.hm(p)), self.reg(p)], 1)
