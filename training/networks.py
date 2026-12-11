"""PyTorch architectures and augmentation shared by the handwriting trainers."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


class CNN(nn.Module):
    def __init__(self, classes, channels, features):
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, 3)
        self.conv2 = nn.Conv2d(channels, 2 * channels, 3)
        self.embed = nn.Linear(2 * channels * 6 * 6, features)
        self.head = nn.Linear(features, classes)

    def convolution_features(self, x):
        x = F.max_pool2d(self.conv1(x).relu(), 2)
        x = F.max_pool2d(self.conv2(x).relu(), 2)
        return x.flatten(1)

    def forward(self, x):
        return self.head(self.embed(self.convolution_features(x)).relu())


class GRU(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.gru = nn.GRU(5, 64, batch_first=True)
        self.head = nn.Linear(64, classes)

    def features(self, sequences):
        padded = pad_sequence(sequences, batch_first=True)
        states, _ = self.gru(padded)
        return states[range(len(sequences)), [len(s) - 1 for s in sequences]]

    def forward(self, sequences):
        return self.head(self.features(sequences))


def augment(x, coordinate_slant=None):
    n = len(x)
    matrix = torch.rand(n, 2, 3) * 2 - 1
    matrix *= torch.tensor([[0.22, 0.34, 0.10], [0.17, 0.20, 0.10]])
    if coordinate_slant is not None:
        matrix[coordinate_slant, 0, 1] = 0
        matrix[coordinate_slant, 1, 0] = 0
    matrix[:, 0, 0] += 1
    matrix[:, 1, 1] += 1
    grid = F.affine_grid(matrix, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)
    thickness = torch.rand(n, 1, 1, 1) - 0.45
    thick = F.max_pool2d(x, 3, 1, 1)
    thin = -F.max_pool2d(-x, 3, 1, 1)
    return x + thickness.clamp(min=0) * (thick - x) + (-thickness).clamp(min=0) * (thin - x)
