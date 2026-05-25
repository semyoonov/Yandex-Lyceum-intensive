import torch
import torch.nn as nn


class R50Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_ch, mid_ch, stride=1):
        super().__init__()
        out_ch = mid_ch * self.expansion
        self.conv1 = nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        self.conv2 = nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_ch)
        self.conv3 = nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.downsample = nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = out + residual
        out = self.relu(out)
        return out


class RGBGlobalResNet50(nn.Module):
    def __init__(self, dropout=0.20):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.stage1 = self._make_stage(64, 64, blocks=3, stride=1)
        self.stage2 = self._make_stage(256, 128, blocks=4, stride=2)
        self.stage3 = self._make_stage(512, 256, blocks=6, stride=2)
        self.stage4 = self._make_stage(1024, 512, blocks=3, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2048, 1)

    def _make_stage(self, in_ch, mid_ch, blocks, stride):
        layers = [R50Bottleneck(in_ch, mid_ch, stride=stride)]
        for _ in range(1, blocks):
            layers.append(R50Bottleneck(mid_ch * 4, mid_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = x.float()
        if x.detach().amax() > 1.5:
            x = x / 255.0
        x = (x - 0.5) / 0.5
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.drop(x)
        x = self.fc(x)
        return x.squeeze(1)


model = RGBGlobalResNet50(dropout=0.20)
