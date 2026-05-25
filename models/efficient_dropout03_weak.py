import torch
import torch.nn as nn
import torch.nn.functional as F


class PocketSE(nn.Module):
    def __init__(self, channels, se_ratio=0.25):
        super().__init__()
        hidden = max(8, int(channels * se_ratio))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x):
        scale = self.pool(x)
        scale = F.silu(self.fc1(scale))
        scale = torch.sigmoid(self.fc2(scale))
        return x * scale


class LiteBottle(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, expand_ratio=4, se_ratio=0.25, drop_rate=0.0):
        super().__init__()
        hidden = in_ch * expand_ratio if expand_ratio != 1 else in_ch
        self.shortcut = stride == 1 and in_ch == out_ch
        layers = []
        if expand_ratio != 1:
            layers.extend([nn.Conv2d(in_ch, hidden, kernel_size=1, bias=False), nn.BatchNorm2d(hidden), nn.SiLU()])
        layers.extend(
            [
                nn.Conv2d(hidden, hidden, kernel_size=3, stride=stride, padding=1, groups=hidden, bias=False),
                nn.BatchNorm2d(hidden),
                nn.SiLU(),
            ]
        )
        self.pre = nn.Sequential(*layers)
        self.se = PocketSE(hidden, se_ratio=se_ratio)
        self.proj = nn.Sequential(nn.Conv2d(hidden, out_ch, kernel_size=1, bias=False), nn.BatchNorm2d(out_ch))
        self.drop = nn.Dropout2d(drop_rate) if drop_rate > 0 else nn.Identity()

    def forward(self, x):
        y = self.pre(x)
        y = self.se(y)
        y = self.proj(y)
        if self.shortcut:
            y = self.drop(y)
            y = y + x
        return y


class PocketEff(nn.Module):
    def __init__(self, dropout=0.4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        self.body = nn.Sequential(
            LiteBottle(24, 24, stride=1, expand_ratio=1, drop_rate=0.00),
            LiteBottle(24, 40, stride=2, expand_ratio=4, drop_rate=0.00),
            LiteBottle(40, 40, stride=1, expand_ratio=4, drop_rate=0.02),
            LiteBottle(40, 64, stride=2, expand_ratio=4, drop_rate=0.02),
            LiteBottle(64, 64, stride=1, expand_ratio=4, drop_rate=0.04),
            LiteBottle(64, 96, stride=2, expand_ratio=4, drop_rate=0.04),
            LiteBottle(96, 96, stride=1, expand_ratio=4, drop_rate=0.06),
            LiteBottle(96, 160, stride=2, expand_ratio=6, drop_rate=0.06),
            LiteBottle(160, 160, stride=1, expand_ratio=6, drop_rate=0.08),
        )
        self.tail = nn.Sequential(
            nn.Conv2d(160, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.body(x)
        x = self.tail(x)
        return x.squeeze(1)


model = PocketEff(dropout=0.30)
