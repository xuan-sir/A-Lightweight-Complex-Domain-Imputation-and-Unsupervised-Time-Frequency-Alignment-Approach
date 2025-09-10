import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_


class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """

    def __init__(self, Length):
        super(moving_avg, self).__init__()
        self.avg = nn.AdaptiveAvgPool1d(Length)

    def forward(self, x):
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class Time_Domain(nn.Module):
    """
    Series decomposition block
    """

    def __init__(self, Length , dim):
        super().__init__()
        self.moving_avg = moving_avg(Length)
        self.weight1 = nn.Parameter(torch.randn(dim,  dtype=torch.float32) * 0.02)
        trunc_normal_(self.weight1, std=.02)
        self.weight2 = nn.Parameter(torch.randn(dim, dtype=torch.float32) * 0.02)
        trunc_normal_(self.weight2, std=.02)
    def forward(self, x):
        mean = self.moving_avg(x)
        res = x - mean
        x = mean * self.weight1 + res * self.weight2
        return x