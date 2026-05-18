from types import SimpleNamespace

import torch
from einops import rearrange
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return output.type_as(x) * self.weight


class DotProductAttention(nn.Module):
    def __init__(self, *_, **__) -> None:
        super().__init__()

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **_) -> torch.Tensor:
        q = rearrange(q, "b s h d -> b h s d")
        k = rearrange(k, "b s h d -> b h s d")
        v = rearrange(v, "b s h d -> b h s d")
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return rearrange(out, "b h s d -> b s h d")


def apply_rotary_pos_emb(
    tensor: torch.Tensor,
    rope_emb: torch.Tensor,
    *,
    tensor_format: str = "bshd",
    fused: bool = True,
) -> torch.Tensor:
    del fused
    cos = rope_emb.cos().to(dtype=tensor.dtype, device=tensor.device)
    sin = rope_emb.sin().to(dtype=tensor.dtype, device=tensor.device)
    if tensor_format == "bshd" and cos.ndim == 4:
        cos = cos.permute(1, 0, 2, 3)
        sin = sin.permute(1, 0, 2, 3)
    while cos.ndim < tensor.ndim:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    x1, x2 = tensor.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    return tensor * cos + rotated * sin


te = SimpleNamespace(pytorch=SimpleNamespace(RMSNorm=RMSNorm))
