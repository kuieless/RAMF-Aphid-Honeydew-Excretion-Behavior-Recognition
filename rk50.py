"""Inference for the original RT-DETR-RK50-2 checkpoint (exp5).

Backbone adapted from RT-DETR and Gram KAN convolutions. The checkpoint
stores initialized modules, so only the evaluation paths are needed here.
"""
import hashlib
import pickle
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

SHA256 = "66bb40205a4cfc929760ca3b3fdc482f046cb2ca9a81fd84396ce24c14abcb8b"


class ConvNormLayer(nn.Module):
    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class Blocks(nn.Module):
    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class BottleNeck(nn.Module):
    def forward(self, x):
        residual = x if self.shortcut else self.short(x)
        features = self.branch2c(self.branch2b(self.branch2a(x)))
        return self.act(features + residual)


class KAGNConv2DLayer(nn.Module):
    """Gram polynomial convolution used in branch2b of stages 4 and 5."""

    def gram_basis(self, x):
        # No tensor cache: every input is unique during evaluation.
        terms = [torch.ones_like(x), x]
        for m in range(2, self.degree + 1):
            n = m - 1
            scale = (m + n) * (m - n) * n**2 / (m**2 / (4 * n**2 - 1))
            terms.append(x * terms[-1] - scale * self.beta_weights[n] * terms[-2])
        return torch.cat(terms, dim=1)

    def forward(self, x):
        outputs = []
        for i, group in enumerate(x.chunk(self.groups, dim=1)):
            base = self.base_conv[i](self.base_activation(group))
            basis = self.gram_basis(group.tanh().contiguous())
            poly = F.conv2d(self.base_activation(basis), self.poly_weights[i],
                            stride=self.stride, padding=self.padding, dilation=self.dilation)
            outputs.append(self.base_activation(self.layer_norm[i](base + poly)))
        return torch.cat(outputs, dim=1)


# Keep legacy class names local to this checkpoint, without patching Ultralytics.
class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        legacy = {
            ("ultralytics.nn.modules.block", "ConvNormLayer"): ConvNormLayer,
            ("ultralytics.nn.modules.block", "Blocks"): Blocks,
            ("ultralytics.nn.modules.block", "BottleNeck"): BottleNeck,
            ("ultralytics.nn.extra_modules.block", "BottleNeck_KAN"): BottleNeck,
            ("ultralytics.nn.extra_modules.kan_convs.kagn_conv", "KAGNConv2DLayer"): KAGNConv2DLayer,
        }
        return legacy.get((module, name)) or super().find_class(module, name)


def load_model(weights, device):
    # Legacy .pt contains pickled Python objects. Verify the exact bytes first.
    import io
    import sys

    data = Path(weights).read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Expected the original RK50-2 kan.pt from the rk50-v1 release")
    checkpoint = torch.load(io.BytesIO(data), map_location="cpu",
                            pickle_module=sys.modules[__name__], weights_only=False)
    model = checkpoint["model"].float().eval()
    return model.to(device)
