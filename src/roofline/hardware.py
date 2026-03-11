"""
Hardware characterization for Roofline modeling.

Loads hardware specs from YAML and provides:
  - Peak compute (FLOPS/s) for FP16/INT8/BF16
  - Memory bandwidth (bytes/s)
  - Derived ridge point (compute/bandwidth)

Usage:
    hw = HardwareSpec.from_yaml("configs/hardware.yaml", preset="jetson_orin")
    print(hw.ridge_point_fp16)   # bytes per FLOP where compute = bandwidth bound
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml


Precision = Literal["fp16", "int8", "bf16"]

# Bytes per element for each precision
BYTES_PER_ELEMENT = {
    "fp16": 2,
    "int8": 1,
    "bf16": 2,
    "fp32": 4,
}


@dataclass
class HardwareSpec:
    """Roofline hardware parameters."""
    name: str

    # Peak compute (operations per second)
    fp16_flops: float    # FLOPS (float16)
    int8_ops:   float    # OPS  (int8)
    bf16_flops: float    # FLOPS (bfloat16)

    # Peak memory bandwidth (bytes per second)
    bandwidth_bps: float

    # Effective efficiency factors
    compute_efficiency: float = 0.85
    memory_efficiency:  float = 0.90

    # Non-linear operation overhead (fraction of time)
    nonlinear_overhead_fp16: float = 0.05
    nonlinear_overhead_int8: float = 0.12
    nonlinear_overhead_bf16: float = 0.05

    # Available memory (bytes)
    memory_bytes: float = 32e9

    @property
    def effective_fp16_flops(self) -> float:
        return self.fp16_flops * self.compute_efficiency

    @property
    def effective_int8_ops(self) -> float:
        return self.int8_ops * self.compute_efficiency

    @property
    def effective_bf16_flops(self) -> float:
        return self.bf16_flops * self.compute_efficiency

    @property
    def effective_bandwidth(self) -> float:
        return self.bandwidth_bps * self.memory_efficiency

    def peak_compute(self, precision: Precision) -> float:
        """Effective peak compute in ops/sec for given precision."""
        if precision == "fp16":
            return self.effective_fp16_flops
        if precision == "int8":
            return self.effective_int8_ops
        if precision == "bf16":
            return self.effective_bf16_flops
        raise ValueError(f"Unknown precision: {precision}")

    def ridge_point(self, precision: Precision) -> float:
        """
        Ridge point = compute / bandwidth (ops per byte).
        Below ridge: memory-bound; above ridge: compute-bound.
        """
        return self.peak_compute(precision) / self.effective_bandwidth

    def nonlinear_overhead(self, precision: Precision) -> float:
        """Fraction of latency added by non-linear ops."""
        if precision == "fp16":
            return self.nonlinear_overhead_fp16
        if precision == "int8":
            return self.nonlinear_overhead_int8
        if precision == "bf16":
            return self.nonlinear_overhead_bf16
        return 0.05

    def roofline_time(
        self,
        flops: float,
        bytes_accessed: float,
        precision: Precision = "fp16",
        include_nonlinear: bool = True,
    ) -> float:
        """
        Roofline latency estimate for a single operation.

        T = max(FLOPs / π_H, bytes / β_H) * (1 + nonlinear_overhead)

        Args:
            flops:          Number of floating-point ops
            bytes_accessed: Memory traffic in bytes
            precision:      Weight/activation precision
            include_nonlinear: Add overhead for softmax/layernorm/activation

        Returns:
            Estimated latency in seconds
        """
        compute_time = flops / self.peak_compute(precision)
        memory_time  = bytes_accessed / self.effective_bandwidth
        t = max(compute_time, memory_time)
        if include_nonlinear:
            t *= (1 + self.nonlinear_overhead(precision))
        return t

    def arithmetic_intensity(self, flops: float, bytes_accessed: float) -> float:
        """ops/byte - determines compute vs memory bound."""
        return flops / max(bytes_accessed, 1.0)

    def is_memory_bound(
        self,
        flops: float,
        bytes_accessed: float,
        precision: Precision = "fp16",
    ) -> bool:
        """True if the operation is memory-bandwidth limited."""
        ai = self.arithmetic_intensity(flops, bytes_accessed)
        return ai < self.ridge_point(precision)

    def __repr__(self):
        return (f"HardwareSpec({self.name}, "
                f"FP16={self.effective_fp16_flops/1e12:.1f}TFLOPS, "
                f"BW={self.effective_bandwidth/1e9:.0f}GB/s)")

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str,
        preset: str = "jetson_orin",
    ) -> "HardwareSpec":
        """Load hardware spec from YAML config file."""
        with open(yaml_path) as f:
            cfg = yaml.safe_load(f)

        presets = cfg.get("hardware_presets", {})
        if preset not in presets:
            available = list(presets.keys())
            raise ValueError(f"Preset '{preset}' not found. Available: {available}")

        hw = presets[preset]
        comp = hw["compute"]
        eff  = hw["efficiency"]
        nl   = hw.get("nonlinear_overhead", {})

        return cls(
            name=hw["name"],
            fp16_flops=comp["fp16_tflops"] * 1e12,
            int8_ops=comp["int8_tops"] * 1e12,
            bf16_flops=comp["bf16_tflops"] * 1e12,
            bandwidth_bps=hw["bandwidth"]["peak_gbps"] * 1e9,
            compute_efficiency=eff.get("compute", 0.85),
            memory_efficiency=eff.get("memory", 0.90),
            nonlinear_overhead_fp16=nl.get("fp16", 0.05),
            nonlinear_overhead_int8=nl.get("int8", 0.12),
            nonlinear_overhead_bf16=nl.get("bf16", 0.05),
            memory_bytes=hw["memory"]["capacity_gb"] * 1e9,
        )

    @classmethod
    def jetson_orin(cls) -> "HardwareSpec":
        """Convenience: Jetson Orin 32GB preset."""
        return cls(
            name="NVIDIA Jetson Orin 32GB",
            fp16_flops=1.99e12,
            int8_ops=3.97e12,
            bf16_flops=1.99e12,
            bandwidth_bps=204.8e9,
            memory_bytes=32e9,
        )

    @classmethod
    def a100(cls) -> "HardwareSpec":
        """Convenience: A100 80GB preset."""
        return cls(
            name="NVIDIA A100 80GB",
            fp16_flops=312e12,
            int8_ops=624e12,
            bf16_flops=312e12,
            bandwidth_bps=2000e9,
            memory_bytes=80e9,
        )


if __name__ == "__main__":
    hw = HardwareSpec.jetson_orin()
    print(hw)
    print(f"  Ridge point FP16: {hw.ridge_point('fp16'):.1f} ops/byte")
    print(f"  Ridge point INT8: {hw.ridge_point('int8'):.1f} ops/byte")

    # Example: a small GEMM
    flops = 2 * 512 * 512 * 768   # matmul
    bw    = (512 * 768 + 768 * 512 + 512 * 512) * 2  # FP16 bytes
    t = hw.roofline_time(flops, bw, precision="fp16")
    print(f"\n  Example GEMM: {flops:.0f} FLOPs, {bw:.0f} bytes")
    print(f"  Memory bound: {hw.is_memory_bound(flops, bw)}")
    print(f"  Roofline time: {t*1000:.3f} ms")
