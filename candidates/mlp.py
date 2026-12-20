# idea: baseline MLP, no spatial prior
import torch.nn as nn

def make_model():
    return nn.Sequential(nn.Flatten(), nn.Linear(196, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
