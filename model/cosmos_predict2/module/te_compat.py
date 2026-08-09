"""transformer_engine compatibility shim.

`transformer_engine` needs to be compiled against CUDA and is pinned to
torch 2.6/2.8 upstream, which makes it the single hardest dependency in this
repo to install. This module lets the DiT sources import cleanly without it
and pushes the failure to the exact call that genuinely needs it.

Three things were imported from transformer_engine:

* ``te.pytorch.RMSNorm`` -- replaced outright. ``torch.nn.RMSNorm`` (torch
  >= 2.4) is the same operation with the same single learnable ``weight``
  parameter of shape ``(hidden_size,)`` initialised to ones, so checkpoints
  round-trip unchanged. This is a real removal, not a deferral.
* ``apply_rotary_pos_emb`` -- deferred, NOT reimplemented. Hand-rolling RoPE
  risks silently disagreeing with the convention the pretrained Cosmos
  backbone was trained under, which would degrade quality without raising.
  Import is deferred so only code that actually applies rope needs TE.
* ``DotProductAttention`` -- deferred. Only reachable via
  ``atten_backend="transformer_engine"``; the ``"torch"`` and
  ``"flash_attn_no_cp"`` backends do not touch it.

Practical consequence: the action decoder (``World2ActionDIT``) passes
``rope_emb_L_D=None`` and so runs with no TE at all. The video backbone
(``text2image_dit`` / ``video2world_dit``) does apply rope and therefore
still requires a real transformer_engine install.
"""

from __future__ import annotations

import torch

try:  # pragma: no cover - depends on the host environment
    import transformer_engine as _te

    HAVE_TRANSFORMER_ENGINE = True
except Exception:  # noqa: BLE001 - TE raises assorted errors when CUDA is absent
    _te = None
    HAVE_TRANSFORMER_ENGINE = False


_MISSING = (
    "transformer_engine is not installed. It is only required for the video "
    "backbone's rotary embeddings and for atten_backend='transformer_engine'. "
    "The action decoder does not need it. To install: "
    "`uv pip install transformer_engine[pytorch]` (needs a CUDA toolchain), or "
    "switch atten_backend to 'torch'."
)


if HAVE_TRANSFORMER_ENGINE:
    RMSNorm = _te.pytorch.RMSNorm
else:

    class RMSNorm(torch.nn.RMSNorm):
        """torch.nn.RMSNorm behind transformer_engine's constructor signature.

        TE takes ``RMSNorm(hidden_size, eps=...)`` positionally and accepts
        extra keyword arguments this codebase never sets; torch takes
        ``normalized_shape``. Both expose ``weight`` of shape
        ``(hidden_size,)`` initialised to ones.
        """

        def __init__(self, hidden_size: int, eps: float = 1e-5, **_ignored) -> None:
            super().__init__(hidden_size, eps=eps)


def apply_rotary_pos_emb(*args, **kwargs):
    """Defer to transformer_engine; raise a clear error when it is absent."""
    if not HAVE_TRANSFORMER_ENGINE:
        raise ImportError(_MISSING)
    from transformer_engine.pytorch.attention import (
        apply_rotary_pos_emb as _apply_rotary_pos_emb,
    )

    return _apply_rotary_pos_emb(*args, **kwargs)


def DotProductAttention(*args, **kwargs):  # noqa: N802 - mirrors the TE class name
    """Defer to transformer_engine; raise a clear error when it is absent."""
    if not HAVE_TRANSFORMER_ENGINE:
        raise ImportError(_MISSING)
    from transformer_engine.pytorch.attention import (
        DotProductAttention as _DotProductAttention,
    )

    return _DotProductAttention(*args, **kwargs)
