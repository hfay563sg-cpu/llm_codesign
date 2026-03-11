"""
Roofline latency predictor for Transformer inference.

Implements the paper's Equation:
    T = max(F/πH, M/βH)
    T_total = l·T^pre_layer(S_in) + Σ_{S=1}^{S_out} l·T^dec_layer(S + S_in)

Supports:
  - Prefill phase (full sequence, parallel)
  - Decode phase (autoregressive, one token at a time)
  - KV-cache memory accounting
  - Multiple hardware presets
  - Model weight memory constraint checking
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from src.roofline.hardware import HardwareSpec, Precision
from src.roofline.flops_counter import (
    compute_layer_cost,
    model_weight_bytes,
    OpCost,
)


# ---------------------------------------------------------------------------
# Latency breakdown
# ---------------------------------------------------------------------------

@dataclass
class LatencyBreakdown:
    """Full latency decomposition for one architecture."""
    prefill_s:   float    # seconds for prefill phase
    decode_s:    float    # seconds for decode phase
    total_s:     float    # prefill + decode

    # Per-component prefill costs (seconds)
    prefill_attn_s: float = 0.0
    prefill_ffn_s:  float = 0.0

    # Per-component decode costs (seconds)
    decode_attn_s: float = 0.0
    decode_ffn_s:  float = 0.0

    # Memory info
    model_memory_gb:  float = 0.0
    kvcache_memory_gb: float = 0.0

    @property
    def fits_in_memory(self) -> bool:
        return (self.model_memory_gb + self.kvcache_memory_gb) > 0

    def __repr__(self):
        return (
            f"LatencyBreakdown("
            f"total={self.total_s*1000:.1f}ms, "
            f"prefill={self.prefill_s*1000:.1f}ms, "
            f"decode={self.decode_s*1000:.1f}ms, "
            f"model={self.model_memory_gb:.2f}GB)"
        )


# ---------------------------------------------------------------------------
# Core predictor
# ---------------------------------------------------------------------------

class RooflineLatencyPredictor:
    """
    Predicts inference latency using the Roofline model.

    T_total = l * T_prefill_layer + Σ_s l * T_decode_layer(s)

    where each T_layer = max(FLOPs/π_H, bytes/β_H) * (1 + overhead)
    """

    def __init__(
        self,
        hardware: HardwareSpec,
        weight_precision: Precision = "int8",
        act_precision: Precision = "fp16",
        batch_size: int = 1,
    ):
        self.hw = hardware
        self.weight_precision = weight_precision
        self.act_precision = act_precision
        self.batch_size = batch_size

    def predict(
        self,
        cfg,
        prefill_len: int = 512,
        decode_len:  int = 128,
    ) -> LatencyBreakdown:
        """
        Predict full inference latency for an architecture config.

        Args:
            cfg:         ArchConfig
            prefill_len: Number of input tokens (prompt length S_in)
            decode_len:  Number of output tokens to generate S_out

        Returns:
            LatencyBreakdown with total and per-phase latency
        """
        # --- Prefill phase ---
        # All input tokens processed in one forward pass
        prefill_layer = compute_layer_cost(
            cfg, self.batch_size,
            seq_q=prefill_len,
            seq_kv=prefill_len,
            weight_precision=self.weight_precision,
            act_precision=self.act_precision,
        )
        t_prefill_layer = self.hw.roofline_time(
            prefill_layer.total.flops,
            prefill_layer.total.bytes_accessed,
            precision=self.act_precision,
        )
        t_prefill = cfg.num_layers * t_prefill_layer

        # Per-component prefill
        t_prefill_attn = cfg.num_layers * self.hw.roofline_time(
            prefill_layer.attention_total.flops,
            prefill_layer.attention_total.bytes_accessed,
            precision=self.act_precision,
        )
        t_prefill_ffn = cfg.num_layers * self.hw.roofline_time(
            prefill_layer.ffn_total.flops,
            prefill_layer.ffn_total.bytes_accessed,
            precision=self.act_precision,
        )

        # --- Decode phase ---
        # Autoregressive: one token at a time, KV-cache grows
        t_decode = 0.0
        t_decode_attn = 0.0
        t_decode_ffn  = 0.0

        for step in range(decode_len):
            seq_kv = prefill_len + step  # KV-cache grows by 1 per step
            decode_layer = compute_layer_cost(
                cfg, self.batch_size,
                seq_q=1,
                seq_kv=seq_kv,
                weight_precision=self.weight_precision,
                act_precision=self.act_precision,
            )
            # KV-cache read adds to memory traffic for attention
            kv_cache_bytes = self._kv_cache_step_bytes(cfg, seq_kv)
            total_bytes = decode_layer.total.bytes_accessed + kv_cache_bytes

            t_step = self.hw.roofline_time(
                decode_layer.total.flops,
                total_bytes,
                precision=self.act_precision,
            )
            t_decode += cfg.num_layers * t_step

            t_decode_attn += cfg.num_layers * self.hw.roofline_time(
                decode_layer.attention_total.flops,
                decode_layer.attention_total.bytes_accessed + kv_cache_bytes,
                precision=self.act_precision,
            )
            t_decode_ffn += cfg.num_layers * self.hw.roofline_time(
                decode_layer.ffn_total.flops,
                decode_layer.ffn_total.bytes_accessed,
                precision=self.act_precision,
            )

        # --- Memory accounting ---
        model_bytes  = model_weight_bytes(cfg, self.weight_precision)
        kvcache_bytes = self._kv_cache_total_bytes(cfg, prefill_len + decode_len)

        return LatencyBreakdown(
            prefill_s=t_prefill,
            decode_s=t_decode,
            total_s=t_prefill + t_decode,
            prefill_attn_s=t_prefill_attn,
            prefill_ffn_s=t_prefill_ffn,
            decode_attn_s=t_decode_attn,
            decode_ffn_s=t_decode_ffn,
            model_memory_gb=model_bytes / 1e9,
            kvcache_memory_gb=kvcache_bytes / 1e9,
        )

    def predict_latency_only(
        self,
        cfg,
        prefill_len: int = 512,
        decode_len:  int = 128,
    ) -> float:
        """Convenience: return only total latency (seconds)."""
        return self.predict(cfg, prefill_len, decode_len).total_s

    def fits_memory(
        self,
        cfg,
        prefill_len: int = 512,
        decode_len:  int = 128,
        memory_fraction: float = 0.80,
    ) -> bool:
        """Check if the model + KV-cache fit within hardware memory budget."""
        model_bytes  = model_weight_bytes(cfg, self.weight_precision)
        kvcache_bytes = self._kv_cache_total_bytes(cfg, prefill_len + decode_len)
        budget = self.hw.memory_bytes * memory_fraction
        return (model_bytes + kvcache_bytes) <= budget

    # ------------------------------------------------------------------
    # KV-cache helpers
    # ------------------------------------------------------------------

    def _kv_cache_step_bytes(self, cfg, seq_kv: int) -> float:
        """
        Memory traffic for reading the KV-cache at one decode step.
        K-cache: (seq_kv, Hkv, dh)
        V-cache: (seq_kv, Hkv, dh)
        """
        from src.roofline.flops_counter import BYTES
        bpe = BYTES[self.act_precision]
        return 2 * seq_kv * cfg.num_kv_heads * cfg.head_dim * bpe * self.batch_size

    def _kv_cache_total_bytes(self, cfg, total_seq: int) -> float:
        """
        Total KV-cache memory (stored across all layers).
        KV-cache = 2 * num_layers * seq * Hkv * dh * bpe
        """
        from src.roofline.flops_counter import BYTES
        bpe = BYTES[self.act_precision]
        return (2 * cfg.num_layers * total_seq *
                cfg.num_kv_heads * cfg.head_dim *
                bpe * self.batch_size)


# ---------------------------------------------------------------------------
# Convenience wrapper for Pareto search
# ---------------------------------------------------------------------------

def make_latency_fn(
    hardware: HardwareSpec,
    prefill_len: int = 512,
    decode_len:  int = 128,
    weight_precision: Precision = "int8",
    act_precision: Precision = "fp16",
):
    """
    Returns a callable (cfg) -> latency_seconds for use in Pareto search.
    """
    predictor = RooflineLatencyPredictor(
        hardware=hardware,
        weight_precision=weight_precision,
        act_precision=act_precision,
    )

    def latency_fn(cfg) -> float:
        return predictor.predict_latency_only(cfg, prefill_len, decode_len)

    return latency_fn


def make_memory_fn(
    hardware: HardwareSpec,
    prefill_len: int = 512,
    decode_len:  int = 128,
    weight_precision: Precision = "int8",
    act_precision: Precision = "fp16",
    memory_fraction: float = 0.80,
):
    """
    Returns a callable (cfg) -> bool (fits in memory).
    """
    predictor = RooflineLatencyPredictor(
        hardware=hardware,
        weight_precision=weight_precision,
        act_precision=act_precision,
    )

    def memory_fn(cfg) -> bool:
        return predictor.fits_memory(cfg, prefill_len, decode_len, memory_fraction)

    return memory_fn


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.architecture.model import ArchConfig
    from src.roofline.hardware import HardwareSpec

    hw = HardwareSpec.jetson_orin()
    predictor = RooflineLatencyPredictor(hw, weight_precision="int8")

    # Dense baseline
    cfg_dense = ArchConfig(num_layers=12, hidden_dim=768, ffn_ratio=4.0,
                           num_heads=12, gqa_ratio=1, num_experts=1)
    result = predictor.predict(cfg_dense, prefill_len=512, decode_len=128)
    print(f"Dense baseline: {result}")
    print(f"  Prefill: {result.prefill_s*1000:.1f}ms")
    print(f"  Decode:  {result.decode_s*1000:.1f}ms")
    print(f"  Total:   {result.total_s*1000:.1f}ms")
    print(f"  Model:   {result.model_memory_gb:.2f}GB")
    print(f"  Fits:    {predictor.fits_memory(cfg_dense)}")

    # MoE architecture
    cfg_moe = ArchConfig(num_layers=8, hidden_dim=1024, ffn_ratio=2.0,
                         num_heads=16, gqa_ratio=4, num_experts=16,
                         activation_ratio=0.25)
    result_moe = predictor.predict(cfg_moe, prefill_len=512, decode_len=128)
    print(f"\nMoE: {result_moe}")
