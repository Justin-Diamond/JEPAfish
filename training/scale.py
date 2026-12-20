"""Incremental piece encoder and two-layer residual predictor."""
import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from train import Model

SEED = 42


class Accumulator(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.feature = nn.Parameter(torch.randn(768, width) * .028)
        self.bias = nn.Parameter(torch.full((width,), .09))

    def forward(self, x):
        a = self.bias.new_zeros((len(x)*2, 769))
        a.scatter_(1, x.reshape(-1, 32).long(), 1.)
        return (a[:, :768] @ self.feature + self.bias).clamp(0,1).reshape(len(x),-1)


class Readout(nn.Linear):
    def __init__(self, width, isolate):
        super().__init__(2*width, 9)
        self.isolate = isolate

    def forward(self, z):
        if self.isolate:
            # The value and all eight concept outputs can learn to USE the extra
            # channels, but they cannot update any of the new feature columns.
            views = z.reshape(len(z),2,-1)
            z = torch.cat((views[:,:,:256], views[:,:,256:].detach()), 2).flatten(1)
        return F.linear(z, self.weight, self.bias)


class Scaled(Model):
    def __init__(self, width, isolate=False):
        nn.Module.__init__(self)
        self.encoder = Accumulator(width)
        self.head = Readout(width, isolate)
        self.predictor = nn.Sequential(nn.Linear(2*width,64), nn.ReLU(), nn.Linear(64,2*width))
        with torch.no_grad():
            self.predictor[-1].weight.mul_(.1)
            self.predictor[-1].bias.zero_()


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
