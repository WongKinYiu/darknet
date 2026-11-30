"""Shim for the mish_cuda extension imported by WongKinYiu/ScaledYOLOv4 (and pickled in its checkpoints), as plain
PyTorch with the same math: x * tanh(softplus(x))."""
import torch
import torch.nn.functional as F


class MishCuda(torch.nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))
