"""
FLOPs and memory access (bytes) counter for Transformer operators.

For each operator in a decoder-only Transformer, computes:
  - arithmetic_ops: number of multiply-add operations (FLOPs)
  - bytes_read:     bytes read from memory
  - bytes_written:  bytes written to memory
  - total_bytes:    bytes_read + bytes_written

Key operators:
  - Linear (GEMM): attention projections, FFN up/gate/down, LM head
  - Attention scores: Q·K^T + softmax + ·V
  - MoE routing: router + expert dispatch
  - LayerNorm / RMSNorm: per-element ops
  - RoPE: per-element ops

References:
  Paper Eq.3–7 (prefill) and Eq.8–12 (decode)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Precision = Literal["fp16", "int8", "bf16", "fp32"]
BYTES = {"fp16": 2, "int8": 1, "bf16": 2, "fp32": 4}


@dataclass
class OpCost:
    """FLOPs and bytes for one operator."""
    flops: float         # arithmetic operations (multiply-add = 1 op)
    bytes_accessed: float  # total memory traffic (read + write)

    def __add__(self, other: "OpCost") -> "OpCost":
        return OpCost(self.flops + other.flops,
                      self.bytes_accessed + other.bytes_accessed)

    def __mul__(self, n: float) -> "OpCost":
        return OpCost(self.flops * n, self.bytes_accessed * n)

    @property
    def arithmetic_intensity(self) -> float:
        return self.flops / max(self.bytes_accessed, 1.0)


# ---------------------------------------------------------------------------
# Individual operators
# ---------------------------------------------------------------------------

def gemm_cost(
    M: int, N: int, K: int,
    weight_precision: Precision = "int8",
    act_precision: Precision = "fp16",
) -> OpCost:
    """
    Cost of a batched GEMM: output = input @ weight^T
    M = batch * seq (tokens)
    K = input features
    N = output features

    FLOPs = 2 * M * N * K  (multiply-add counts as 2)
    Bytes = weight_bytes + input_bytes + output_bytes
    """
    flops = 2.0 * M * N * K
    weight_bytes = N * K * BYTES[weight_precision]
    input_bytes  = M * K * BYTES[act_precision]
    output_bytes = M * N * BYTES[act_precision]   # accumulate in FP16
    return OpCost(
        flops=flops,
        bytes_accessed=weight_bytes + input_bytes + output_bytes,
    )


def attention_score_cost(
    B: int, num_heads: int, seq_q: int, seq_kv: int, head_dim: int,
    act_precision: Precision = "fp16",
) -> OpCost:
    """
    Q·K^T attention score computation.
    FLOPs = 2 * B * H * S_q * S_kv * D_head
    Bytes = Q(B*H*S_q*D) + K(B*H*S_kv*D) + scores(B*H*S_q*S_kv)
    """
    flops = 2.0 * B * num_heads * seq_q * seq_kv * head_dim
    bpe = BYTES[act_precision]
    bytes_q      = B * num_heads * seq_q  * head_dim * bpe
    bytes_k      = B * num_heads * seq_kv * head_dim * bpe
    bytes_scores = B * num_heads * seq_q  * seq_kv   * bpe
    return OpCost(flops=flops, bytes_accessed=bytes_q + bytes_k + bytes_scores)


def attention_value_cost(
    B: int, num_heads: int, seq_q: int, seq_kv: int, head_dim: int,
    act_precision: Precision = "fp16",
) -> OpCost:
    """
    Softmax(scores) · V computation.
    """
    flops = 2.0 * B * num_heads * seq_q * seq_kv * head_dim
    bpe = BYTES[act_precision]
    bytes_scores = B * num_heads * seq_q  * seq_kv   * bpe
    bytes_v      = B * num_heads * seq_kv * head_dim * bpe
    bytes_out    = B * num_heads * seq_q  * head_dim * bpe
    return OpCost(flops=flops, bytes_accessed=bytes_scores + bytes_v + bytes_out)


def softmax_cost(
    B: int, num_heads: int, seq_q: int, seq_kv: int,
    act_precision: Precision = "fp16",
) -> OpCost:
    """
    Softmax: exp + normalize. ~5 ops per element.
    """
    n = B * num_heads * seq_q * seq_kv
    flops = 5.0 * n
    bpe = BYTES[act_precision]
    return OpCost(flops=flops, bytes_accessed=2 * n * bpe)


def rmsnorm_cost(
    B: int, seq: int, dim: int,
    act_precision: Precision = "fp16",
) -> OpCost:
    """
    RMSNorm: sqrt + normalize + scale. ~6 ops per element.
    """
    n = B * seq * dim
    flops = 6.0 * n
    bpe = BYTES[act_precision]
    # Read input + weight, write output
    return OpCost(flops=flops, bytes_accessed=2 * n * bpe + dim * bpe)


def rope_cost(
    B: int, seq: int, num_heads: int, head_dim: int,
    act_precision: Precision = "fp16",
) -> OpCost:
    """
    RoPE: 4 ops per element (rotate + scale).
    Applied to Q and K.
    """
    n = B * seq * num_heads * head_dim
    flops = 4.0 * 2 * n  # applied to both Q and K
    bpe = BYTES[act_precision]
    return OpCost(flops=flops, bytes_accessed=2 * 2 * n * bpe)


def moe_router_cost(
    B: int, seq: int, hidden_dim: int, num_experts: int,
    weight_precision: Precision = "int8",
    act_precision: Precision = "fp16",
) -> OpCost:
    """
    MoE router: linear (hidden→E) + topk.
    """
    tokens = B * seq
    # Router linear
    router = gemm_cost(tokens, num_experts, hidden_dim, weight_precision, act_precision)
    # TopK: O(E log K) ≈ 2*E ops per token
    topk_flops = 2.0 * tokens * num_experts
    topk_bytes = tokens * num_experts * BYTES[act_precision]
    return router + OpCost(topk_flops, topk_bytes)


# ---------------------------------------------------------------------------
# Full layer cost: prefill and decode
# ---------------------------------------------------------------------------

@dataclass
class LayerCost:
    """Breakdown of costs for one transformer layer."""
    attn_qkv:     OpCost
    attn_scores:  OpCost
    attn_values:  OpCost
    attn_softmax: OpCost
    attn_out:     OpCost
    ffn:          OpCost
    norms:        OpCost
    rope:         OpCost
    moe_router:   OpCost

    @property
    def total(self) -> OpCost:
        return (self.attn_qkv + self.attn_scores + self.attn_values +
                self.attn_softmax + self.attn_out + self.ffn +
                self.norms + self.rope + self.moe_router)

    @property
    def attention_total(self) -> OpCost:
        return self.attn_qkv + self.attn_scores + self.attn_values + self.attn_softmax + self.attn_out

    @property
    def ffn_total(self) -> OpCost:
        return self.ffn + self.moe_router


def compute_layer_cost(
    cfg,
    batch_size: int,
    seq_q: int,
    seq_kv: int,
    weight_precision: Precision = "int8",
    act_precision: Precision = "fp16",
) -> LayerCost:
    """
    Compute FLOPs and bytes for one transformer layer.

    Args:
        cfg:             ArchConfig
        batch_size:      Batch size B
        seq_q:           Query sequence length (1 for decode, S for prefill)
        seq_kv:          Key/Value sequence length (S_in + S_out for decode)
        weight_precision: Quantization of weights
        act_precision:   Activation precision

    Returns:
        LayerCost with breakdown per operator
    """
    B = batch_size
    S_q = seq_q
    S_kv = seq_kv
    D = cfg.hidden_dim
    H = cfg.num_heads
    Hkv = cfg.num_kv_heads
    dh = cfg.head_dim
    tokens = B * S_q

    # --- Attention projections ---
    # Q: (tokens, D) → (tokens, H*dh)
    q_proj = gemm_cost(tokens, H * dh,   D, weight_precision, act_precision)
    # K,V: (tokens, D) → (tokens, Hkv*dh)
    k_proj = gemm_cost(tokens, Hkv * dh, D, weight_precision, act_precision)
    v_proj = gemm_cost(tokens, Hkv * dh, D, weight_precision, act_precision)
    attn_qkv = q_proj + k_proj + v_proj

    # RoPE
    rope = rope_cost(B, S_q, H + Hkv, dh, act_precision)

    # Attention scores Q·K^T  (uses all H heads, but K is from Hkv expanded)
    attn_scores  = attention_score_cost(B, H, S_q, S_kv, dh, act_precision)
    attn_softmax = softmax_cost(B, H, S_q, S_kv, act_precision)
    attn_values  = attention_value_cost(B, H, S_q, S_kv, dh, act_precision)

    # Output projection
    attn_out = gemm_cost(tokens, D, H * dh, weight_precision, act_precision)

    # --- FFN ---
    if cfg.is_moe:
        # MoE: router + K active experts each doing gate+up+down
        router = moe_router_cost(B, S_q, D, cfg.num_experts,
                                 weight_precision, act_precision)
        # Each active expert: SwiGLU = gate + up (2*ffn_dim) + down
        expert_ffn_dim = cfg.ffn_dim
        expert_gate = gemm_cost(tokens, expert_ffn_dim, D, weight_precision, act_precision)
        expert_up   = gemm_cost(tokens, expert_ffn_dim, D, weight_precision, act_precision)
        expert_down = gemm_cost(tokens, D, expert_ffn_dim, weight_precision, act_precision)
        # Scale by activation_ratio (only K/E experts active per token)
        expert_cost = (expert_gate + expert_up + expert_down) * cfg.activation_ratio
        ffn_cost = router + expert_cost
    else:
        # Dense SwiGLU FFN
        gate = gemm_cost(tokens, cfg.ffn_dim, D, weight_precision, act_precision)
        up   = gemm_cost(tokens, cfg.ffn_dim, D, weight_precision, act_precision)
        down = gemm_cost(tokens, D, cfg.ffn_dim, weight_precision, act_precision)
        ffn_cost = gate + up + down
        router = OpCost(0, 0)

    # --- LayerNorm ---
    # 2 RMSNorms per layer (pre-attn, pre-ffn)
    norm_cost = rmsnorm_cost(B, S_q, D, act_precision) * 2

    return LayerCost(
        attn_qkv=attn_qkv,
        attn_scores=attn_scores,
        attn_values=attn_values,
        attn_softmax=attn_softmax,
        attn_out=attn_out,
        ffn=ffn_cost if not cfg.is_moe else ffn_cost,
        norms=norm_cost,
        rope=rope,
        moe_router=OpCost(0, 0),  # already included in ffn_cost for MoE
    )


def compute_total_model_cost(
    cfg,
    batch_size: int = 1,
    prefill_len: int = 512,
    decode_len:  int = 128,
    weight_precision: Precision = "int8",
    act_precision: Precision = "fp16",
) -> dict:
    """
    Compute total FLOPs and bytes for a full inference pass
    (prefill + autoregressive decode).

    Returns:
        dict with 'prefill', 'decode', 'total' OpCosts
        plus 'model_size_bytes'
    """
    # Prefill: seq_q = prefill_len, seq_kv = prefill_len
    prefill_cost = OpCost(0, 0)
    for _ in range(cfg.num_layers):
        layer = compute_layer_cost(
            cfg, batch_size, prefill_len, prefill_len,
            weight_precision, act_precision,
        )
        prefill_cost = prefill_cost + layer.total

    # Decode: seq_q = 1 per step, seq_kv grows from prefill_len to prefill+decode
    decode_cost = OpCost(0, 0)
    for step in range(decode_len):
        seq_kv = prefill_len + step + 1
        layer = compute_layer_cost(
            cfg, batch_size, 1, seq_kv,
            weight_precision, act_precision,
        )
        decode_cost = decode_cost + layer.total * cfg.num_layers

    # Break the decode loop correctly (we already multiply by num_layers above)
    # Actually re-do correctly:
    decode_cost = OpCost(0, 0)
    for step in range(decode_len):
        seq_kv = prefill_len + step + 1
        layer = compute_layer_cost(
            cfg, batch_size, 1, seq_kv,
            weight_precision, act_precision,
        )
        decode_cost = decode_cost + layer.total

    # Prefill cost already multiplied over layers, re-compute properly:
    prefill_per_layer = compute_layer_cost(
        cfg, batch_size, prefill_len, prefill_len,
        weight_precision, act_precision,
    ).total
    prefill_total = prefill_per_layer * cfg.num_layers

    decode_total = OpCost(0, 0)
    for step in range(decode_len):
        seq_kv = prefill_len + step + 1
        per_layer = compute_layer_cost(
            cfg, batch_size, 1, seq_kv,
            weight_precision, act_precision,
        ).total
        decode_total = decode_total + (per_layer * cfg.num_layers)

    # Model weight size (for memory budget check)
    model_size = model_weight_bytes(cfg, weight_precision)

    return {
        "prefill": prefill_total,
        "decode":  decode_total,
        "total":   prefill_total + decode_total,
        "model_size_bytes": model_size,
    }


def model_weight_bytes(cfg, precision: Precision = "int8") -> float:
    """
    Estimate total model weight storage (bytes).
    Used for memory budget constraint.
    """
    bpe = BYTES[precision]
    D = cfg.hidden_dim
    V = cfg.vocab_size

    embed   = V * D * 2    # embed + lm_head (tied, but count once for storage)
    per_layer = (
        # Q,K,V,O projections
        D * cfg.num_heads * cfg.head_dim +          # Q
        D * cfg.num_kv_heads * cfg.head_dim +       # K
        D * cfg.num_kv_heads * cfg.head_dim +       # V
        cfg.num_heads * cfg.head_dim * D +          # O
        # FFN (total, including all experts for MoE)
        cfg.num_experts * (2 * D * cfg.ffn_dim + cfg.ffn_dim * D) +
        # Router (for MoE)
        (D * cfg.num_experts if cfg.is_moe else 0) +
        # 2x RMSNorm (just D params each)
        2 * D
    )
    total = embed + cfg.num_layers * per_layer
    return total * bpe
