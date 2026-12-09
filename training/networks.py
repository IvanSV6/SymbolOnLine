"""PyTorch architectures shared by the handwriting trainers."""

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
