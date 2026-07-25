"""TinyLM -- a small causal language model with a Qwen3.5-style hybrid trunk.

Three Gated DeltaNet layers, then one gated grouped-query attention layer,
repeated five times -- the Qwen3-Next block pattern, scaled down:

    gdn | gdn | gdn | gqa   x5      dim=512, depth=20, 91.49M non-embedding

GDN layers are linear attention: they carry a fixed-size recurrent state instead
of a growing KV cache, so during generation only the 5 attention layers scale
with sequence length.  The other 15 cost the same at token 10 as at token 10,000.

Everything lives in this file: one `TinyLMConfig` datamodel, the layers, the
model, generation, and a CLI.

    python model.py --help
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

__all__ = [
    "DEFAULT_TOKENIZER",
    "Block",
    "CausalShortConv",
    "GatedAttention",
    "GatedDeltaNet",
    "GatedRMSNorm",
    "HybridCache",
    "RMSNorm",
    "SwiGLU",
    "TinyLM",
    "TinyLMConfig",
    "build_model",
    "build_training_batch",
    "chunk_gated_delta_rule",
    "delta_rule_step",
    "load_tokenizer",
    "param_report",
    "recurrent_gated_delta_rule",
    "rope_cos_sin",
]

DEFAULT_TOKENIZER = "HuggingFaceTB/SmolLM2-135M"  # 49,152-token BPE


# ===========================================================================
# Config
# ===========================================================================


@dataclass
class TinyLMConfig:
    """Every knob for TinyLM in one place.

    Defaults describe the 91.49M-non-embedding-parameter model.  Anything
    derivable (head counts, layer pattern, RoPE width) is a read-only property
    rather than a stored field, so the dataclass round-trips cleanly through
    `to_dict` / `from_dict`.
    """

    # ---- tokenizer / vocabulary -------------------------------------------
    tokenizer_name: str = DEFAULT_TOKENIZER
    vocab_size: int = 49152
    pad_vocab_to_multiple_of: int = 128
    eos_token_id: int = 0
    pad_token_id: int = 0
    tie_word_embeddings: bool = True

    # ---- trunk -------------------------------------------------------------
    dim: int = 512
    depth: int = 20
    layer_period: int = 4  # 3 GDN + 1 GQA per group
    mlp_ratio: float = 3.5
    norm_eps: float = 1e-6
    drop_path: float = 0.0
    init_std: float = 0.02
    max_seq_len: int = 2048  # informational; RoPE itself is unbounded

    # ---- gated deltanet layers --------------------------------------------
    gdn_head_dim: int = 64
    gdn_expand_v: int = 2  # num_v_heads = expand_v * num_k_heads
    gdn_conv_kernel: int = 4  # causal depthwise short conv
    gdn_chunk_size: int = 64

    # ---- gated attention layers -------------------------------------------
    attn_head_dim: int = 64
    attn_kv_heads: int = 2
    rope_frac: float = 0.25  # partial RoPE, as in Qwen3-Next
    rope_theta: float = 100_000.0

    # ---- validation --------------------------------------------------------
    def __post_init__(self) -> None:
        if self.depth % self.layer_period:
            raise ValueError(
                f"depth ({self.depth}) must be a multiple of "
                f"layer_period ({self.layer_period})"
            )
        if self.layer_period < 2:
            raise ValueError("layer_period must be >= 2 (need at least one GDN + GQA)")
        for name, hd in (
            ("gdn_head_dim", self.gdn_head_dim),
            ("attn_head_dim", self.attn_head_dim),
        ):
            if self.dim % hd:
                raise ValueError(f"dim ({self.dim}) must be divisible by {name} ({hd})")
        if self.attn_heads % self.attn_kv_heads:
            raise ValueError(
                f"query heads ({self.attn_heads}) must be divisible by "
                f"attn_kv_heads ({self.attn_kv_heads})"
            )
        if self.gdn_conv_kernel < 1:
            raise ValueError("gdn_conv_kernel must be >= 1")
        if self.gdn_chunk_size < 1:
            raise ValueError("gdn_chunk_size must be >= 1")
        if self.rope_dim < 2:
            raise ValueError(
                f"rope_frac ({self.rope_frac}) gives rope_dim={self.rope_dim}; "
                "need at least 2 channels to rotate"
            )
        if self.eos_token_id >= self.vocab_size:
            raise ValueError(
                f"eos_token_id={self.eos_token_id} outside vocab_size={self.vocab_size}"
            )

    # ---- derived -----------------------------------------------------------
    @property
    def layer_types(self) -> tuple[str, ...]:
        """`gdn` for every layer but the last of each group, which is `gqa`."""
        return tuple(
            "gqa" if (i + 1) % self.layer_period == 0 else "gdn"
            for i in range(self.depth)
        )

    @property
    def n_gdn_layers(self) -> int:
        return self.depth - self.n_gqa_layers

    @property
    def n_gqa_layers(self) -> int:
        return self.depth // self.layer_period

    @property
    def gdn_k_heads(self) -> int:
        return self.dim // self.gdn_head_dim

    @property
    def gdn_v_heads(self) -> int:
        return self.gdn_k_heads * self.gdn_expand_v

    @property
    def attn_heads(self) -> int:
        return self.dim // self.attn_head_dim

    @property
    def mlp_hidden(self) -> int:
        return int(self.dim * self.mlp_ratio)

    @property
    def rope_dim(self) -> int:
        """Rotated channels per head, rounded down to an even number."""
        return int(self.attn_head_dim * self.rope_frac) // 2 * 2

    # ---- construction / serialization --------------------------------------
    @classmethod
    def from_tokenizer(cls, tokenizer, **kw) -> TinyLMConfig:
        """Size the vocab to a loaded tokenizer and bind its special-token ids."""
        pad_to = kw.pop("pad_vocab_to_multiple_of", 128)
        vocab = (len(tokenizer) + pad_to - 1) // pad_to * pad_to
        return cls(
            vocab_size=vocab,
            pad_vocab_to_multiple_of=pad_to,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id,
            tokenizer_name=tokenizer.name_or_path or DEFAULT_TOKENIZER,
            **kw,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TinyLMConfig:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load_json(cls, path: str | Path) -> TinyLMConfig:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def summary(self) -> str:
        return (
            f"TinyLMConfig(dim={self.dim}, depth={self.depth}, "
            f"{self.n_gdn_layers} GDN + {self.n_gqa_layers} GQA, "
            f"vocab={self.vocab_size})"
        )


def load_tokenizer(name: str = DEFAULT_TOKENIZER):
    """Load a pretrained HF tokenizer."""
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(name)
    except Exception:
        # a stale/expired HF_TOKEN in the environment 401s; anonymous still works
        tok = AutoTokenizer.from_pretrained(name, token=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


# ===========================================================================
# Primitives
# ===========================================================================


class RMSNorm(nn.Module):
    """Zero-centered RMSNorm (Qwen3-Next): scale is `1 + w`, `w` init at 0.

    Centering the learnable scale on zero lets weight decay pull it toward the
    identity instead of toward zero.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * (1.0 + self.weight.float())).to(dtype)


class GatedRMSNorm(nn.Module):
    """RMSNorm with a SiLU gate applied *before* normalization (Qwen3-Next)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float() * F.silu(gate.float())
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * (1.0 + self.weight.float())).to(dtype)


class SwiGLU(nn.Module):
    """SwiGLU MLP with a fused gate/up projection."""

    def __init__(self, dim: int, hidden: int, out_dim: int | None = None):
        super().__init__()
        self.gate_up_proj = nn.Linear(dim, 2 * hidden, bias=False)
        self.down_proj = nn.Linear(hidden, out_dim or dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class DropPath(nn.Module):
    """Stochastic depth per sample."""

    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep

    def extra_repr(self) -> str:
        return f"p={self.p}"


class CausalShortConv(nn.Module):
    """Depthwise causal conv over the sequence, with a rolling decode state."""

    def __init__(self, dim: int, kernel_size: int):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(dim, dim, kernel_size, groups=dim, bias=False)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, L, D); state: (B, D, K-1) of previous inputs."""
        B, L, _ = x.shape
        pad = self.kernel_size - 1
        xt = x.transpose(1, 2)
        left = state if state is not None else xt.new_zeros(B, self.dim, pad)
        xt = torch.cat([left, xt], dim=-1)
        y = F.conv1d(xt, self.conv.weight, groups=self.dim)  # 'valid' -> L outputs
        return F.silu(y.transpose(1, 2)), (xt[..., -pad:] if pad else left)


# ===========================================================================
# Rotary embeddings (partial, as in Qwen3-Next)
# ===========================================================================


def rope_cos_sin(
    positions: torch.Tensor, rope_dim: int, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """positions: (B, L) of token indices -> cos/sin of (B, L, rope_dim)."""
    pairs = rope_dim // 2
    inv_freq = 1.0 / (
        theta
        ** (torch.arange(0, pairs, device=positions.device, dtype=torch.float32) / pairs)
    )
    ang = positions.float().unsqueeze(-1) * inv_freq  # (B, L, pairs)
    ang = torch.cat([ang, ang], dim=-1)  # duplicated for the rotate_half layout
    return ang.cos(), ang.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """x: (B, H, L, Dh). Rotates only the leading `cos.shape[-1]` channels."""
    d = cos.shape[-1]
    if d == 0:
        return x
    rot, keep = x[..., :d], x[..., d:]
    cos, sin = cos.to(x.dtype).unsqueeze(1), sin.to(x.dtype).unsqueeze(1)
    return torch.cat((rot * cos + rotate_half(rot) * sin, keep), dim=-1)


# ===========================================================================
# Gated delta rule
# ===========================================================================


def delta_rule_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    S: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One timestep. q, k: (B,H,Dk); v: (B,H,Dv); g, beta: (B,H); S: (B,H,Dv,Dk)."""
    a = g.exp().unsqueeze(-1)  # (B, H, 1)
    Sk = (S * k.unsqueeze(-2)).sum(-1)  # (B, H, Dv)
    u = beta.unsqueeze(-1) * (v - a * Sk)
    S = a.unsqueeze(-1) * S + u.unsqueeze(-1) * k.unsqueeze(-2)
    return (S * q.unsqueeze(-2)).sum(-1), S


def recurrent_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference O(L) recurrence -- slow, used to validate the chunked form.

    q, k: (B, H, L, Dk)   v: (B, H, L, Dv)   g, beta: (B, H, L), `g` is log-decay.
    """
    B, H, L, Dk = q.shape
    S = (
        torch.zeros(B, H, v.shape[-1], Dk, dtype=q.dtype, device=q.device)
        if state is None
        else state
    )
    out = []
    for t in range(L):
        o, S = delta_rule_step(
            q[:, :, t], k[:, :, t], v[:, :, t], g[:, :, t], beta[:, :, t], S
        )
        out.append(o)
    return torch.stack(out, dim=2), S


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunkwise-parallel gated delta rule (WY / UT-transform form).

    The recurrence

        S_t = a_t S_{t-1} (I - b_t k_t k_t^T) + b_t v_t k_t^T,  o_t = S_t q_t

    rewrites as S_t = a_t S_{t-1} + u_t k_t^T with u_t = b_t(v_t - a_t S_{t-1}k_t).
    Unrolling a chunk from state S0, with y_t the within-chunk cumulative
    log-decay:

        u = (I + T)^-1 w,  T[t,s] = b_t exp(y_t - y_s)(k_s . k_t)  for s < t
                           w_t    = b_t (v_t - exp(y_t) S0 k_t)
        o_t = exp(y_t) S0 q_t + sum_{s<=t} exp(y_t - y_s)(k_s . q_t) u_s
        S_C = exp(y_C) S0 + sum_s exp(y_C - y_s) u_s k_s^T

    Only the loop over chunks is sequential.  Decay enters through an
    exp(y_t - y_s) matrix rather than being folded into q/k, so every exponent
    is non-positive and nothing needs rescaling.
    """
    B, H, L, Dk = q.shape
    Dv = v.shape[-1]
    dtype = q.dtype
    q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))

    C = min(chunk_size, L)
    pad = (C - L % C) % C
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        g = F.pad(g, (0, pad))  # log-decay 0 -> no decay
        beta = F.pad(beta, (0, pad))  # write strength 0 -> no update
    T = L + pad
    NC = T // C

    q, k = (t.view(B, H, NC, C, Dk) for t in (q, k))
    v = v.view(B, H, NC, C, Dv)
    g = g.view(B, H, NC, C)
    beta = beta.view(B, H, NC, C)

    y = g.cumsum(-1)  # non-increasing within a chunk
    exp_y = y.exp().unsqueeze(-1)  # decay from chunk start
    exp_end = (y[..., -1:] - y).exp().unsqueeze(-1)  # decay to chunk end

    idx = torch.arange(C, device=q.device)
    tri_incl = idx[:, None] >= idx[None, :]
    diff = y.unsqueeze(-1) - y.unsqueeze(-2)  # [.., t, s]
    decay = diff.masked_fill(~tri_incl, float("-inf")).exp()
    del diff

    kT = k.transpose(-1, -2)
    attn_qk = (q @ kT) * decay
    # `decay` is already zero above the diagonal, so one tril(-1) yields the
    # strictly-lower matrix without allocating a second (C, C) decay tensor
    mat = (beta.unsqueeze(-1) * ((k @ kT) * decay)).tril(-1)
    del decay
    mat = mat + torch.eye(C, device=q.device, dtype=q.dtype)

    q_g, k_g, k_end = q * exp_y, k * exp_y, k * exp_end

    S = (
        torch.zeros(B, H, Dv, Dk, dtype=q.dtype, device=q.device)
        if state is None
        else state.float()
    )
    out = []
    for i in range(NC):
        St = S.transpose(-1, -2)  # (B, H, Dk, Dv)
        w = beta[:, :, i].unsqueeze(-1) * (v[:, :, i] - k_g[:, :, i] @ St)
        u = torch.linalg.solve_triangular(
            mat[:, :, i], w, upper=False, unitriangular=True
        )
        out.append(attn_qk[:, :, i] @ u + q_g[:, :, i] @ St)
        S = exp_y[:, :, i, -1].unsqueeze(-1) * S + u.transpose(-1, -2) @ k_end[:, :, i]

    o = torch.stack(out, dim=2).reshape(B, H, T, Dv)[:, :, :L]
    return o.to(dtype), S.to(dtype)


# ===========================================================================
# Mixers
# ===========================================================================


class GatedDeltaNet(nn.Module):
    """Qwen3-Next Gated DeltaNet: linear attention with a data-dependent forget
    gate and a delta-rule write, carrying an O(1) state for decoding."""

    def __init__(self, cfg: TinyLMConfig):
        super().__init__()
        self.k_heads = cfg.gdn_k_heads
        self.v_heads = cfg.gdn_v_heads
        self.head_dim = cfg.gdn_head_dim
        self.expand = cfg.gdn_expand_v
        self.chunk_size = cfg.gdn_chunk_size

        self.key_dim = self.k_heads * self.head_dim
        self.val_dim = self.v_heads * self.head_dim

        # q | k | v | z (output gate)
        self.in_proj_qkvz = nn.Linear(
            cfg.dim, 2 * self.key_dim + 2 * self.val_dim, bias=False
        )
        # beta (write strength) | alpha (forget gate), one scalar per value head
        self.in_proj_ba = nn.Linear(cfg.dim, 2 * self.v_heads, bias=False)
        self.conv = CausalShortConv(2 * self.key_dim + self.val_dim, cfg.gdn_conv_kernel)

        self.A_log = nn.Parameter(torch.empty(self.v_heads))
        self.dt_bias = nn.Parameter(torch.empty(self.v_heads))

        self.norm = GatedRMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.out_proj = nn.Linear(self.val_dim, cfg.dim, bias=False)
        self.reset_gate_parameters()

    def reset_gate_parameters(self) -> None:
        """Mamba2/Qwen3-Next init: decay rates spread over [1, 16], dt in
        [1e-3, 0.1] pushed through an inverse softplus."""
        with torch.no_grad():
            self.A_log.copy_(torch.empty_like(self.A_log).uniform_(1, 16).log())
            dt = (
                torch.empty_like(self.dt_bias)
                .uniform_(math.log(1e-3), math.log(0.1))
                .exp()
                .clamp_min(1e-4)
            )
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        B, L, _ = x.shape
        qkvz = self.in_proj_qkvz(x)
        qkv, z = qkvz.split([2 * self.key_dim + self.val_dim, self.val_dim], dim=-1)
        qkv, conv_state = self.conv(
            qkv, cache.get("conv") if cache is not None else None
        )
        if cache is not None:
            cache["conv"] = conv_state
        q, k, v = qkv.split([self.key_dim, self.key_dim, self.val_dim], dim=-1)

        q = q.view(B, L, self.k_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.k_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.v_heads, self.head_dim).transpose(1, 2)
        # L2 normalization keeps the delta-rule updates well conditioned
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        # each key head serves `expand` value heads
        q = q.repeat_interleave(self.expand, dim=1)
        k = k.repeat_interleave(self.expand, dim=1)

        b_raw, a_raw = self.in_proj_ba(x).chunk(2, dim=-1)
        beta = b_raw.transpose(1, 2).sigmoid()  # (B, Hv, L)
        a_raw = a_raw.transpose(1, 2)
        # view as (1, Hv, 1) so per-head gates broadcast over batch and length
        g = -self.A_log.view(1, -1, 1).exp() * F.softplus(
            a_raw + self.dt_bias.view(1, -1, 1)
        )

        state = cache.get("gdn") if cache is not None else None
        if L == 1 and state is not None:
            # decode fast path: plain recurrence, no triangular solve
            o, state = delta_rule_step(
                q[:, :, 0], k[:, :, 0], v[:, :, 0], g[:, :, 0], beta[:, :, 0], state
            )
            o = o.unsqueeze(2)
        else:
            o, state = chunk_gated_delta_rule(
                q, k, v, g, beta, self.chunk_size, state=state
            )
        if cache is not None:
            cache["gdn"] = state

        o = o.transpose(1, 2).reshape(B, L, self.v_heads, self.head_dim)
        o = self.norm(o, z.view(B, L, self.v_heads, self.head_dim))
        return self.out_proj(o.reshape(B, L, self.val_dim))


class GatedAttention(nn.Module):
    """Causal GQA with QK-norm, partial RoPE and a sigmoid output gate."""

    def __init__(self, cfg: TinyLMConfig):
        super().__init__()
        self.n_heads = cfg.attn_heads
        self.n_kv = cfg.attn_kv_heads
        self.head_dim = cfg.attn_head_dim
        self.rope_dim = cfg.rope_dim

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv * self.head_dim
        self.q_proj = nn.Linear(cfg.dim, q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, kv_dim, bias=False)
        self.gate_proj = nn.Linear(cfg.dim, q_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, cfg.dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: dict | None = None,
    ) -> torch.Tensor:
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_kv, self.head_dim).transpose(1, 2)

        q, k = self.q_norm(q), self.k_norm(k)
        q = apply_partial_rope(q, cos, sin)
        k = apply_partial_rope(k, cos, sin)

        past = cache.get("kv") if cache is not None else None
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        if cache is not None:
            cache["kv"] = (k, v)

        n_past = k.shape[2] - L
        if L == 1:
            o = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        elif n_past == 0:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            # is_causal aligns to the top-left, which is wrong when a cached
            # prefix precedes the query block -- build the offset mask instead
            i = torch.arange(L, device=x.device) + n_past
            j = torch.arange(k.shape[2], device=x.device)
            mask = (j[None, :] <= i[:, None])[None, None]
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)

        o = o.transpose(1, 2).reshape(B, L, -1)
        return self.o_proj(o * torch.sigmoid(self.gate_proj(x)))


class Block(nn.Module):
    """Pre-norm residual block: mixer (GDN or GQA), then a SwiGLU MLP."""

    def __init__(self, cfg: TinyLMConfig, layer_type: str, drop_path: float = 0.0):
        super().__init__()
        self.layer_type = layer_type
        self.norm1 = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.mixer = GatedDeltaNet(cfg) if layer_type == "gdn" else GatedAttention(cfg)
        self.norm2 = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.mlp = SwiGLU(cfg.dim, cfg.mlp_hidden)
        self.drop_path = DropPath(drop_path)

    def forward(self, x, cos, sin, cache=None):
        h = self.norm1(x)
        h = (
            self.mixer(h, cache)
            if self.layer_type == "gdn"
            else self.mixer(h, cos, sin, cache)
        )
        x = x + self.drop_path(h)
        return x + self.drop_path(self.mlp(self.norm2(x)))


# ===========================================================================
# Cache
# ===========================================================================


class HybridCache:
    """Per-layer state: recurrent for GDN layers, growing KV for GQA layers.

    Only the `n_gqa_layers` attention layers grow with sequence length; the GDN
    layers hold a fixed (B, Hv, Dv, Dk) state plus a short-conv window.
    """

    def __init__(self, cfg: TinyLMConfig):
        self.cfg = cfg
        self.layers: list[dict] = [{} for _ in range(cfg.depth)]
        self.next_pos: torch.Tensor | None = None  # (B,) next token index

    def __getitem__(self, i: int) -> dict:
        return self.layers[i]

    def __len__(self) -> int:
        return len(self.layers)

    @property
    def seq_len(self) -> int:
        for layer in self.layers:
            if "kv" in layer:
                return layer["kv"][0].shape[2]
        return 0

    def memory_bytes(self) -> int:
        total = 0
        for layer in self.layers:
            for val in layer.values():
                tensors = val if isinstance(val, tuple) else (val,)
                total += sum(t.numel() * t.element_size() for t in tensors)
        return total


# ===========================================================================
# Model
# ===========================================================================


class TinyLM(nn.Module):
    """Decoder-only causal language model."""

    def __init__(self, cfg: TinyLMConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or TinyLMConfig()
        self.grad_checkpointing = False

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.dim)
        dpr = torch.linspace(0, cfg.drop_path, cfg.depth).tolist()
        self.blocks = nn.ModuleList(
            Block(cfg, t, dpr[i]) for i, t in enumerate(cfg.layer_types)
        )
        self.norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def _init_weights(self, m: nn.Module) -> None:
        std = self.cfg.init_std
        if isinstance(m, (nn.Linear, nn.Conv1d)):
            nn.init.trunc_normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.trunc_normal_(m.weight, std=std)

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        """Recompute block activations in backward.  The chunkwise scan holds
        (chunk x chunk) decay matrices per head, so activations dominate."""
        self.grad_checkpointing = enable

    # ---- forward -----------------------------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        cache: HybridCache | None = None,
    ) -> dict:
        """Returns {"logits", "positions"} plus "loss" when `labels` is given."""
        cfg = self.cfg
        B, L = input_ids.shape
        x = self.embed_tokens(input_ids)

        if positions is None:
            offset = (
                cache.next_pos.view(-1, 1)
                if cache is not None and cache.next_pos is not None
                else 0
            )
            positions = torch.arange(L, device=input_ids.device).unsqueeze(0) + offset
            positions = positions.expand(B, L)
        cos, sin = rope_cos_sin(positions, cfg.rope_dim, cfg.rope_theta)

        for i, blk in enumerate(self.blocks):
            layer_cache = cache[i] if cache is not None else None
            if self.grad_checkpointing and self.training:
                x = checkpoint(blk, x, cos, sin, layer_cache, use_reentrant=False)
            else:
                x = blk(x, cos, sin, layer_cache)
        x = self.norm(x)
        logits = self.lm_head(x)

        if cache is not None:
            cache.next_pos = positions.amax(dim=-1) + 1

        out = {"logits": logits, "positions": positions}
        if labels is not None:
            out["loss"] = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return out

    # ---- generation --------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Prefill, then decode one token at a time reusing the hybrid cache."""
        self.eval()
        eos = self.cfg.eos_token_id if eos_token_id is None else eos_token_id
        cache = HybridCache(self.cfg)
        out = self(input_ids, cache=cache)

        generated = input_ids
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for _ in range(max_new_tokens):
            logits = out["logits"][:, -1].float()
            if temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    kth = logits.topk(min(top_k, logits.shape[-1]), dim=-1).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                if top_p:
                    srt, idx = logits.sort(dim=-1, descending=True)
                    cum = srt.softmax(-1).cumsum(-1)
                    drop = cum - srt.softmax(-1) > top_p
                    logits = logits.masked_fill(
                        drop.scatter(1, idx, drop), float("-inf")
                    )
                nxt = torch.multinomial(logits.softmax(-1), 1)
            nxt = torch.where(done.unsqueeze(-1), torch.full_like(nxt, eos), nxt)
            generated = torch.cat([generated, nxt], dim=1)
            done |= nxt.squeeze(-1) == eos
            if bool(done.all()):
                break
            out = self(nxt, cache=cache)
        return generated

    # ---- parameter accounting ---------------------------------------------
    def embedding_parameters(self) -> int:
        """Token embedding, tied with `lm_head`."""
        seen, total = set(), 0
        for mod in (self.embed_tokens, self.lm_head):
            for p in mod.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    total += p.numel()
        return total

    def num_parameters(self, non_embedding: bool = True) -> int:
        total = sum(p.numel() for p in set(self.parameters()))
        return total - self.embedding_parameters() if non_embedding else total

    # ---- checkpointing -----------------------------------------------------
    def save_checkpoint(self, path: str | Path, **extra) -> None:
        torch.save(
            {"config": self.cfg.to_dict(), "state_dict": self.state_dict(), **extra},
            path,
        )

    @classmethod
    def load_checkpoint(cls, path: str | Path, map_location="cpu") -> TinyLM:
        blob = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(TinyLMConfig.from_dict(blob["config"]))
        model.load_state_dict(blob["state_dict"])
        return model


# ===========================================================================
# Helpers
# ===========================================================================


def build_training_batch(
    tokenizer,
    cfg: TinyLMConfig,
    prompts: str | list[str],
    targets: str | list[str] | None = None,
    device: torch.device | str = "cpu",
    append_eos: bool = True,
) -> dict:
    """Supervised batch.

    With `targets`, the prompt and the padding are masked to -100 so loss comes
    only from the target text (instruction tuning).  Without `targets`, every
    token is supervised (plain pretraining) and padding is still masked.
    """
    if isinstance(prompts, str):
        prompts = [prompts]
    if isinstance(targets, str):
        targets = [targets]
    if targets is not None and len(prompts) != len(targets):
        raise ValueError(f"{len(prompts)} prompts but {len(targets)} targets")

    seqs, labs = [], []
    for i, prompt in enumerate(prompts):
        p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if targets is None:
            ids = p_ids + ([cfg.eos_token_id] if append_eos else [])
            seqs.append(ids)
            labs.append(list(ids))
        else:
            t_ids = tokenizer(targets[i], add_special_tokens=False)["input_ids"]
            if append_eos:
                t_ids = t_ids + [cfg.eos_token_id]
            seqs.append(p_ids + t_ids)
            # labels line up with input_ids; `forward` does the causal shift
            labs.append([-100] * len(p_ids) + t_ids)

    L = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), L), cfg.pad_token_id, dtype=torch.long)
    labels = torch.full((len(seqs), L), -100, dtype=torch.long)
    for i, (s, lab) in enumerate(zip(seqs, labs)):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        labels[i, : len(lab)] = torch.tensor(lab, dtype=torch.long)
    return {"input_ids": input_ids.to(device), "labels": labels.to(device)}


def build_model(tokenizer=None, **kw) -> tuple[TinyLM, Any]:
    """Load the tokenizer, size the vocab to it, and build the model."""
    tokenizer = tokenizer or load_tokenizer(kw.pop("tokenizer_name", DEFAULT_TOKENIZER))
    cfg = TinyLMConfig.from_tokenizer(tokenizer, **kw)
    return TinyLM(cfg), tokenizer


def param_report(model: TinyLM) -> str:
    cfg = model.cfg
    non_emb = model.num_parameters(non_embedding=True)
    per_type: dict[str, int] = {}
    for blk in model.blocks:
        n = sum(p.numel() for p in blk.parameters())
        per_type[blk.layer_type] = per_type.get(blk.layer_type, 0) + n
    tok = sum(p.numel() for p in model.embed_tokens.parameters())
    groups = cfg.depth // cfg.layer_period
    return "\n".join(
        [
            f"TinyLM  dim={cfg.dim} depth={cfg.depth} vocab={cfg.vocab_size}",
            f"  pattern: (gdn x{cfg.layer_period - 1} | gqa) x{groups}"
            f"  ->  {cfg.n_gdn_layers} GDN + {cfg.n_gqa_layers} GQA",
            f"  gdn blocks     : {per_type.get('gdn', 0) / 1e6:7.2f}M",
            f"  gqa blocks     : {per_type.get('gqa', 0) / 1e6:7.2f}M",
            f"  NON-EMBEDDING  : {non_emb / 1e6:7.2f}M",
            f"  token embed    : {tok / 1e6:7.2f}M  (tied with lm_head, excluded)",
            f"  TOTAL          : {model.num_parameters(False) / 1e6:7.2f}M",
        ]
    )


# ===========================================================================
# CLI
# ===========================================================================


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Build TinyLM, print its budget, run a step and a generation."
    )
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--load", help="checkpoint to load instead of random init")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-checkpointing", action="store_true")
    ap.add_argument("--dump-config", metavar="PATH", help="write the config as JSON")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    if args.load:
        model = TinyLM.load_checkpoint(args.load)
        tok = load_tokenizer(model.cfg.tokenizer_name)
    else:
        model, tok = build_model(tokenizer_name=args.tokenizer)
    model = model.to(device)
    model.set_grad_checkpointing(not args.no_checkpointing)
    print(param_report(model))
    if args.dump_config:
        model.cfg.save_json(args.dump_config)
        print(f"\nconfig written to {args.dump_config}")

    amp = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    ids = torch.randint(
        0, model.cfg.vocab_size, (args.batch_size, args.seq_len), device=device
    )
    model.train()
    with amp:
        out = model(ids, labels=ids)
    out["loss"].backward()
    print(f"\nstep ok on {tuple(ids.shape)}, loss {out['loss'].item():.3f}")
    if device.type == "cuda":
        print(f"peak train memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

    model.eval()
    prompt = tok(args.prompt, return_tensors="pt")["input_ids"].to(device)
    t0 = time.perf_counter()
    with amp:
        gen = model.generate(
            prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    n = gen.shape[1] - prompt.shape[1]
    print(f"generated {n} tokens in {dt:.2f}s ({n / dt:.1f} tok/s)")
    print("  " + repr(tok.decode(gen[0])))


if __name__ == "__main__":
    main()
