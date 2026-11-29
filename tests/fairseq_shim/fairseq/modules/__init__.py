import torch
import torch.nn as nn

from .fairseq_dropout import FairseqDropout  # noqa: F401
from .layer_norm import LayerNorm  # noqa: F401
from ..utils import gelu  # noqa: F401


def gelu_accurate(x):
    import math
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


class AdaptiveSoftmax(nn.Module):
    def __init__(self, *a, **k):
        raise NotImplementedError("adaptive softmax is not used by BiomedGPT")


class BaseLayer(nn.Module):
    def __init__(self, *a, **k):
        raise NotImplementedError("base layers are not used by BiomedGPT")


class LayerDropModuleList(nn.ModuleList):
    def __init__(self, p, modules=None):
        super().__init__(modules)
        self.p = p

    def __iter__(self):
        dropout_probs = torch.empty(len(self)).uniform_()
        for i, m in enumerate(super().__iter__()):
            if not self.training or (dropout_probs[i] > self.p):
                yield m


class SinusoidalPositionalEmbedding(nn.Module):
    pass


class GradMultiply(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.new(x)

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.scale, None
