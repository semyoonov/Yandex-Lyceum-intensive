import torch
import torch.nn as nn


class SplitWiseConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=kernel_size, stride=stride, padding=padding, groups=in_ch, bias=bias)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return self.bn(self.pw(self.dw(x)))


class ResidualPebble(nn.Module):
    def __init__(self, in_ch, out_ch, reps=2, stride=1, grow_first=True):
        super().__init__()
        layers = []
        now = in_ch
        if grow_first:
            layers.extend([nn.ReLU(), SplitWiseConv(now, out_ch)])
            now = out_ch
            for _ in range(reps - 1):
                layers.extend([nn.ReLU(), SplitWiseConv(now, now)])
        else:
            for _ in range(reps - 1):
                layers.extend([nn.ReLU(), SplitWiseConv(now, now)])
            layers.extend([nn.ReLU(), SplitWiseConv(now, out_ch)])
            now = out_ch
        if stride != 1:
            layers.append(nn.MaxPool2d(kernel_size=3, stride=stride, padding=1))
        self.body = nn.Sequential(*layers)
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        return self.body(x) + self.skip(x)


class PocketXcep(nn.Module):
    def __init__(self, dropout=0.5):
        super().__init__()
        self.entry = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.stack = nn.Sequential(
            ResidualPebble(64, 128, reps=2, stride=2, grow_first=True),
            ResidualPebble(128, 256, reps=2, stride=2, grow_first=True),
            ResidualPebble(256, 512, reps=2, stride=2, grow_first=True),
            ResidualPebble(512, 512, reps=3, stride=1, grow_first=True),
            ResidualPebble(512, 512, reps=3, stride=1, grow_first=True),
            ResidualPebble(512, 512, reps=3, stride=1, grow_first=True),
            ResidualPebble(512, 768, reps=2, stride=2, grow_first=False),
        )
        self.head = nn.Sequential(
            nn.ReLU(),
            SplitWiseConv(768, 1024),
            nn.ReLU(),
            SplitWiseConv(1024, 1280),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(1280, 1),
        )

    def forward(self, x):
        x = self.entry(x)
        x = self.stack(x)
        x = self.head(x)
        return x.squeeze(1)


model = PocketXcep(dropout=0.50)
