"""Pure-PyTorch replacements for the few torch_scatter functions PressNet++ uses.

torch_scatter ships no wheel for the newest PyTorch builds. The models import it when available (fastest)
and fall back to this module otherwise, so `pip install -r requirements.txt` is enough to run everything.
"""
import torch
from torch_geometric.utils import scatter as _scatter
from torch_geometric.utils import softmax as _softmax


def scatter_add(src, index, dim=0, out=None, dim_size=None):
    return _scatter(src, index, dim, dim_size=dim_size, reduce="sum")


def scatter_mean(src, index, dim=0, out=None, dim_size=None):
    return _scatter(src, index, dim, dim_size=dim_size, reduce="mean")


def scatter_max(src, index, dim=0, out=None, dim_size=None):
    return _scatter(src, index, dim, dim_size=dim_size, reduce="max"), None


def scatter_min(src, index, dim=0, out=None, dim_size=None):
    return _scatter(src, index, dim, dim_size=dim_size, reduce="min"), None


def scatter_std(src, index, dim=0, out=None, dim_size=None, unbiased=True):
    n = _scatter(torch.ones_like(src), index, dim, dim_size=dim_size, reduce="sum").clamp(min=1)
    mean = _scatter(src, index, dim, dim_size=dim_size, reduce="sum") / n
    var = _scatter((src - mean.index_select(dim, index)) ** 2, index, dim, dim_size=dim_size, reduce="sum")
    var = var / (n - 1).clamp(min=1) if unbiased else var / n
    return var.sqrt()


def scatter_softmax(src, index, dim=-1, dim_size=None):
    return _softmax(src, index, dim=dim, num_nodes=dim_size)
