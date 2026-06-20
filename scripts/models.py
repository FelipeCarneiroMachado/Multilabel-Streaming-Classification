import torch
import torch.nn as nn


class MLPLayer(nn.Module):
    """
    Module for each layer in the MLP baseline
    """
    def __init__(self, in_features, out_features, activation=None):
        super().__init__()
        if activation is None:
            self.activation = nn.ReLU()
        self.linear = nn.Linear(in_features, out_features)
        self.layer_norm = nn.LayerNorm(out_features)


    def forward(self, x):
        return self.activation(self.layer_norm(self.linear(x)))


class BaselineOnlineMLP(nn.Module):
    """
    Baseline MLP to work with online learning, no specific concept drift handling
    """
    def __init__(self, in_features, out_labels, layers = (128, 128)):
        super().__init__()
        dims = [in_features, *layers]
        self.layers = nn.ModuleList(
            MLPLayer(dims[i], dims[i+1]) for i in range(len(layers))
        )
        self.out = nn.Linear(layers[-1], out_labels)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.out(x)


class HedgeBackPropagationNetwork(nn.Module):
    """
    Implementation of HBP with FC layers
    """
    def __init__(self, in_features, out_labels, layers = (128, 128, 128)):
        super().__init__()
        dims = [in_features, *layers]
        