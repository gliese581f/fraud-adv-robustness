"""Low-rank adapters (Hu et al. 2022) on the attention projections of a tabular foundation model, the same
recipe as the study's Chronos-2 / TimesFM LoRA families (fraudadv.models.foundation_adapt): rank 8, alpha 16,
pretrained weights frozen, B initialised to zero so training starts from the pretrained model.

Implemented as weight parametrizations (W_eff = W + alpha/r * B A), so it works both for nn.Linear projections
(TabPFN-3.5: q/k/v/out_projection) and for the packed in_proj_weight of nn.MultiheadAttention (TabICLv2)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.nn.utils import parametrize

LORA_R, LORA_ALPHA = 8, 16
LINEAR_NAMES = ("q_projection", "k_projection", "v_projection", "out_projection", "out_proj")


class LoRADelta(nn.Module):
    def __init__(self, out_f, in_f, r=LORA_R, alpha=LORA_ALPHA, device=None):
        super().__init__()
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, in_f, device=device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, W):
        return W + (self.scale * (self.B @ self.A)).to(W.dtype)


def targets(model):
    """(qualified name, module, parameter name) of every attention projection weight."""
    out = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.MultiheadAttention):
            if getattr(mod, "in_proj_weight", None) is not None:
                out.append((name, mod, "in_proj_weight"))
            else:
                out += [(name, mod, p) for p in ("q_proj_weight", "k_proj_weight", "v_proj_weight")]
        elif isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] in LINEAR_NAMES:
            out.append((name, mod, "weight"))
    return out


def inject(model, r=LORA_R, alpha=LORA_ALPHA):
    """Freeze every parameter of `model` and add trainable adapters to its attention projections.
    Returns the number of trainable adapter parameters."""
    for p in model.parameters():
        p.requires_grad = False
    n = 0
    for _, mod, pname in targets(model):
        W = getattr(mod, pname)
        d = LoRADelta(W.shape[0], W.shape[1], r, alpha, device=W.device)
        parametrize.register_parametrization(mod, pname, d)
        n += d.A.numel() + d.B.numel()
    if n == 0:
        raise RuntimeError("no attention projections found for LoRA")
    return n


def adapter_state(model):
    """The adapter tensors only (small enough for the project folder)."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if ".parametrizations." in k and not k.endswith(".original")}


def merge(model):
    """Fold the adapters into the weights (W <- W + alpha/r B A) and remove the parametrizations."""
    for _, mod, pname in targets(model):
        if parametrize.is_parametrized(mod, pname):
            parametrize.remove_parametrizations(mod, pname, leave_parametrized=True)
    return model
