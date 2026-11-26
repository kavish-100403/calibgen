"""EEGNet-8,2 (Lawhern et al., 2018), the fixed decoder ("yardstick") for all methods.

Kernel lengths follow the paper's 128 Hz settings: temporal kernel 64 (0.5 s),
separable kernel 16. Max-norm constraints are applied by `apply_max_norm`
after every optimizer step.
"""
import torch
from torch import nn


class EEGNet(nn.Module):
    def __init__(self, n_ch=22, n_times=512, n_classes=2, F1=8, D=2, F2=16,
                 kern=64, sep_kern=16, dropout=0.5):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern), padding="same", bias=False),
            nn.BatchNorm2d(F1),
        )
        self.spatial = nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False)
        self.block1 = nn.Sequential(
            nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, sep_kern), padding="same", groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(F2 * (n_times // 32), n_classes)

    def forward(self, x):  # x: (batch, channels, time)
        x = self.temporal(x.unsqueeze(1))
        x = self.block1(self.spatial(x))
        x = self.block2(x)
        return self.classifier(x.flatten(1))

    @torch.no_grad()
    def apply_max_norm(self):
        self.spatial.weight.data = torch.renorm(self.spatial.weight.data, 2, 0, 1.0)
        self.classifier.weight.data = torch.renorm(self.classifier.weight.data, 2, 0, 0.25)
