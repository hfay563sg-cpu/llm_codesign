"""
Flexible Decoder-only Transformer with MoE FFN, GQA, and RoPE.
Accepts ArchConfig dataclass as input to allow architecture search.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Architecture configuration
# ---------------------------------------------------------------------------

@dataclass
class ArchConfig:
    """Architecture hyperparameters for one candidate model."""
    # Core dimensions
    num_layers: int = 12            # l: number of transformer layers
    hidden_dim: int = 768           # d: hidden (model) dimension
    ffn_ratio: float = 4.0          # r: FFN expansion ratio (ffn_dim = r * d)
    # GQA
    num_heads: int = 12             # number of query heads
    gqa_ratio: int = 1              # num_heads / num_kv_heads; 1 = MHA
    # MoE
    num_experts: int = 1            # E: total experts; 1 = Dense FFN
    activation_ratio: float = 1.0  # rho = K/E; fraction of experts activated
    # Vocabulary / sequences
    vocab_size: int = 50257         # GPT-NeoX tokenizer
    max_seq_len: int = 2048
    # Regularisation
    dropout: float = 0.0

    # --- derived ---
    @property
    def num_kv_heads(self) -> int:
        assert self.num_heads % self.gqa_ratio == 0, (
            f"num_heads {self.num_heads} must be divisible by gqa_ratio {self.gqa_ratio}"
        )
        return self.num_heads // self.gqa_ratio

    @property
    def head_dim(self) -> int:
        return self.hidden_dim // self.num_heads

    @property
    def kv_dim(self) -> int:  # d_m in the paper
        return self.num_kv_heads * self.head_dim

    @property
    def ffn_dim(self) -> int:
        return int(self.ffn_ratio * self.hidden_dim)

    @property
    def num_active_experts(self) -> int:  # K
        if self.num_experts == 1:
            return 1
        return max(1, round(self.activation_ratio * self.num_experts))

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 1

    def validate(self):
        assert self.hidden_dim % self.num_heads == 0, "hidden_dim must be divisible by num_heads"
        assert self.num_heads % self.gqa_ratio == 0, "num_heads must be divisible by gqa_ratio"
        assert 0 < self.activation_ratio <= 1.0
        assert self.num_active_experts >= 1

    def __repr__(self):
        moe_str = f", E={self.num_experts}, K={self.num_active_experts}" if self.is_moe else ""
        gqa_str = f", GQA={self.gqa_ratio}" if self.gqa_ratio > 1 else ""
        return (f"ArchConfig(l={self.num_layers}, d={self.hidden_dim}, "
                f"r={self.ffn_ratio}{moe_str}{gqa_str})")


# ---------------------------------------------------------------------------
# Rotary Position Embedding (RoPE)
# ---------------------------------------------------------------------------

class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 2048, base: int = 10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device).float()
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cache", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cache", emb.sin()[None, None, :, :])

    def forward(self, q: torch.Tensor, k: torch.Tensor, offset: int = 0):
        seq_len = q.shape[2] + offset
        if seq_len > self.cos_cache.shape[2]:
            self._build_cache(seq_len)
        cos = self.cos_cache[:, :, offset:offset + q.shape[2], :q.shape[-1]]
        sin = self.sin_cache[:, :, offset:offset + q.shape[2], :q.shape[-1]]
        q_rot = _apply_rotary(q, cos, sin)

        cos_k = self.cos_cache[:, :, offset:offset + k.shape[2], :k.shape[-1]]
        sin_k = self.sin_cache[:, :, offset:offset + k.shape[2], :k.shape[-1]]
        k_rot = _apply_rotary(k, cos_k, sin_k)
        return q_rot, k_rot


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + _rotate_half(x) * sin


# ---------------------------------------------------------------------------
# Grouped Query Attention (GQA)
# ---------------------------------------------------------------------------

class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: ArchConfig):
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim ** -0.5

        # Q projects to full num_heads; K,V project to num_kv_heads
        self.q_proj = nn.Linear(cfg.hidden_dim, cfg.num_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_dim, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_dim, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.out_proj = nn.Linear(cfg.num_heads * cfg.head_dim, cfg.hidden_dim, bias=False)

        self.rotary = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,               # (B, S, D)
        attention_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[tuple] = None,
        use_cache: bool = False,
    ):
        B, S, D = x.shape
        offset = past_kv[0].shape[2] if past_kv is not None else 0

        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = self.rotary(q, k, offset=offset)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        present_kv = (k, v) if use_cache else None

        # Expand KV heads to match Q heads (GQA repeat)
        if self.num_kv_heads != self.num_heads:
            repeat = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)

        # Scaled dot-product attention (uses flash attention when available)
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=(attention_mask is None),
        )

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, -1)
        return self.out_proj(attn_out), present_kv


# ---------------------------------------------------------------------------
# Feed-Forward Network (Dense)
# ---------------------------------------------------------------------------

class DenseFFN(nn.Module):
    """SwiGLU FFN: gate * up → SiLU → down."""
    def __init__(self, cfg: ArchConfig):
        super().__init__()
        ffn_dim = cfg.ffn_dim
        self.gate_proj = nn.Linear(cfg.hidden_dim, ffn_dim, bias=False)
        self.up_proj   = nn.Linear(cfg.hidden_dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, cfg.hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ---------------------------------------------------------------------------
# Mixture of Experts FFN (Top-K routing)
# ---------------------------------------------------------------------------

class MoEFFN(nn.Module):
    """
    Sparse MoE with Top-K routing.
    Each token is routed to K out of E experts.
    Uses token-choice routing (each token picks its top-K experts).
    """
    def __init__(self, cfg: ArchConfig):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.num_active = cfg.num_active_experts
        self.hidden_dim = cfg.hidden_dim

        # Router: linear projection to expert logits
        self.router = nn.Linear(cfg.hidden_dim, cfg.num_experts, bias=False)

        # Each expert is a small FFN (ffn_dim per expert is smaller in MoE)
        # For fair param count, expert_ffn_dim = ffn_dim / num_experts * some_factor
        # Here we keep per-expert ffn_dim = cfg.ffn_dim for simplicity
        self.experts = nn.ModuleList([
            DenseFFN(cfg) for _ in range(cfg.num_experts)
        ])

        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        x_flat = x.view(-1, D)  # (B*S, D)
        N = x_flat.shape[0]

        # Router logits → top-K selection
        router_logits = self.router(x_flat)  # (N, E)
        router_weights, selected_experts = torch.topk(
            router_logits, self.num_active, dim=-1
        )  # both (N, K)
        router_weights = F.softmax(router_weights, dim=-1)  # normalize over top-K

        # Compute expert outputs (efficient token-batched approach)
        output = torch.zeros_like(x_flat)
        for k in range(self.num_active):
            expert_idx = selected_experts[:, k]   # (N,) which expert each token uses
            weights_k  = router_weights[:, k]      # (N,) routing weight for this slot

            # Group tokens by expert
            for e in range(self.num_experts):
                mask = (expert_idx == e)
                if mask.any():
                    expert_out = self.experts[e](x_flat[mask])
                    output[mask] += weights_k[mask].unsqueeze(-1) * expert_out

        return output.view(B, S, D)

    def load_balancing_loss(self, x: torch.Tensor) -> torch.Tensor:
        """Auxiliary load balancing loss to prevent expert collapse."""
        x_flat = x.view(-1, self.hidden_dim)
        router_logits = self.router(x_flat)
        probs = F.softmax(router_logits, dim=-1)
        # Fraction of tokens routed to each expert
        fraction = probs.mean(dim=0)
        # Uniform target
        target = torch.ones_like(fraction) / self.num_experts
        return F.mse_loss(fraction, target)


# ---------------------------------------------------------------------------
# Transformer Block
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    def __init__(self, cfg: ArchConfig):
        super().__init__()
        self.attn_norm = nn.RMSNorm(cfg.hidden_dim)
        self.ffn_norm  = nn.RMSNorm(cfg.hidden_dim)
        self.attn = GroupedQueryAttention(cfg)
        self.ffn  = MoEFFN(cfg) if cfg.is_moe else DenseFFN(cfg)
        self.is_moe = cfg.is_moe

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[tuple] = None,
        use_cache: bool = False,
    ):
        # Pre-norm attention
        attn_out, present_kv = self.attn(
            self.attn_norm(x),
            attention_mask=attention_mask,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        x = x + attn_out

        # Pre-norm FFN
        x = x + self.ffn(self.ffn_norm(x))

        return x, present_kv


# ---------------------------------------------------------------------------
# Full Decoder-only LM
# ---------------------------------------------------------------------------

class CoDesignLM(nn.Module):
    """
    Decoder-only language model for architecture search.
    Supports Dense and MoE FFN, GQA, RoPE.
    """
    def __init__(self, cfg: ArchConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg

        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.layers = nn.ModuleList([
            TransformerBlock(cfg) for _ in range(cfg.num_layers)
        ])
        self.norm = nn.RMSNorm(cfg.hidden_dim)
        self.lm_head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)

        # Weight tying
        self.lm_head.weight = self.embed.weight

        self._init_weights()

    def _init_weights(self):
        std = 0.02
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=std)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[list] = None,
        use_cache: bool = False,
    ):
        B, S = input_ids.shape
        x = self.embed(input_ids)

        past_kvs = past_key_values or [None] * self.cfg.num_layers
        new_kvs = []
        aux_loss = torch.tensor(0.0, device=x.device)

        for i, layer in enumerate(self.layers):
            x, present_kv = layer(
                x,
                attention_mask=attention_mask,
                past_kv=past_kvs[i],
                use_cache=use_cache,
            )
            if use_cache:
                new_kvs.append(present_kv)

            # Accumulate MoE load balancing loss
            if layer.is_moe:
                aux_loss = aux_loss + layer.ffn.load_balancing_loss(x)

        x = self.norm(x)
        logits = self.lm_head(x)  # (B, S, V)

        loss = None
        if labels is not None:
            # Shift: predict next token
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.cfg.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            # Add MoE auxiliary loss (scaled)
            if self.cfg.is_moe:
                moe_scale = 0.01
                loss = loss + moe_scale * aux_loss / self.cfg.num_layers

        return {
            "loss": loss,
            "logits": logits,
            "past_key_values": new_kvs if use_cache else None,
        }

    def num_parameters(self, exclude_embedding: bool = False) -> int:
        params = sum(p.numel() for p in self.parameters())
        if exclude_embedding:
            params -= self.embed.weight.numel()
        return params

    def num_active_parameters(self) -> int:
        """Parameters activated per forward pass (sparse for MoE)."""
        total = self.num_parameters()
        if not self.cfg.is_moe:
            return total
        # For MoE: only K/E fraction of expert params active
        expert_params = sum(
            p.numel()
            for layer in self.layers
            for name, p in layer.named_parameters()
            if "expert" in name
        )
        active_fraction = self.cfg.activation_ratio
        return total - expert_params + int(expert_params * active_fraction)


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def build_model(cfg: ArchConfig) -> CoDesignLM:
    """Convenience function to build a model from config."""
    return CoDesignLM(cfg)


def config_from_dict(d: dict) -> ArchConfig:
    """Build ArchConfig from a plain dict (e.g., loaded from JSON)."""
    return ArchConfig(
        num_layers=int(d.get("num_layers", d.get("l", 12))),
        hidden_dim=int(d.get("hidden_dim", d.get("d", 768))),
        ffn_ratio=float(d.get("ffn_ratio", d.get("r", 4.0))),
        num_heads=int(d.get("num_heads", max(1, int(d.get("d", 768)) // 64))),
        gqa_ratio=int(d.get("gqa_ratio", 1)),
        num_experts=int(d.get("num_experts", d.get("E", 1))),
        activation_ratio=float(d.get("activation_ratio", d.get("rho", 1.0))),
        vocab_size=int(d.get("vocab_size", 50257)),
        max_seq_len=int(d.get("max_seq_len", 2048)),
        dropout=float(d.get("dropout", 0.0)),
    )


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Dense baseline
    cfg_dense = ArchConfig(num_layers=12, hidden_dim=768, ffn_ratio=4.0,
                           num_heads=12, gqa_ratio=1, num_experts=1)
    model_dense = build_model(cfg_dense)
    print(f"Dense: {cfg_dense}")
    print(f"  Total params: {model_dense.num_parameters():,}")

    # MoE with GQA
    cfg_moe = ArchConfig(num_layers=8, hidden_dim=1024, ffn_ratio=2.0,
                         num_heads=16, gqa_ratio=4, num_experts=16,
                         activation_ratio=0.25)
    model_moe = build_model(cfg_moe)
    print(f"\nMoE: {cfg_moe}")
    print(f"  Total params:  {model_moe.num_parameters():,}")
    print(f"  Active params: {model_moe.num_active_parameters():,}")

    # Forward pass
    x = torch.randint(0, 50257, (2, 16))
    out = model_moe(x, labels=x)
    print(f"\n  Loss: {out['loss'].item():.4f}")
