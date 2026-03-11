#!/usr/bin/env python3
"""
Step 4: Profile hardware parameters (or load from YAML config).

Two modes:
  1. --measure: Actually benchmark GEMM throughput and memory bandwidth
     on the current machine. Requires CUDA.
  2. --preset:  Load from hardware.yaml without benchmarking.
     Used when targeting a different device (e.g., Jetson Orin).

Also validates Roofline predictions by comparing against a few
actual inference benchmarks (if --benchmark-model is provided).

Usage:
    # Use Jetson Orin preset (no measurement)
    python scripts/04_profile_hardware.py --preset jetson_orin

    # Measure actual hardware (current machine)
    python scripts/04_profile_hardware.py --measure

    # Benchmark a specific architecture against roofline prediction
    python scripts/04_profile_hardware.py --measure --benchmark-arch results/training_subset.jsonl --arch-idx 0
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from src.roofline.hardware import HardwareSpec
from src.roofline.latency import RooflineLatencyPredictor


def parse_args():
    parser = argparse.ArgumentParser(description="Profile hardware")
    parser.add_argument("--preset",  default="jetson_orin",
                        help="Hardware preset name from hardware.yaml")
    parser.add_argument("--measure", action="store_true",
                        help="Benchmark current hardware")
    parser.add_argument("--benchmark-arch", default=None,
                        help="JSONL file of archs to benchmark vs roofline")
    parser.add_argument("--arch-idx", type=int, default=0)
    parser.add_argument("--output", default="results/hardware_profile.yaml")
    return parser.parse_args()


def measure_gemm_throughput(device="cuda"):
    """Benchmark peak GEMM TFLOPS via large matrix multiply."""
    import torch
    import numpy as np

    N = 4096
    A = torch.randn(N, N, dtype=torch.float16, device=device)
    B = torch.randn(N, N, dtype=torch.float16, device=device)

    # Warmup
    for _ in range(5):
        C = torch.mm(A, B)
    torch.cuda.synchronize()

    # Benchmark
    n_iters = 50
    t0 = time.perf_counter()
    for _ in range(n_iters):
        C = torch.mm(A, B)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    flops_per_iter = 2 * N ** 3
    tflops = (flops_per_iter * n_iters) / elapsed / 1e12
    return tflops


def measure_memory_bandwidth(device="cuda"):
    """Benchmark peak memory bandwidth via large copy."""
    import torch

    N = 256 * 1024 * 1024  # 256M float16 = 512MB
    A = torch.randn(N, dtype=torch.float16, device=device)
    B = torch.empty_like(A)

    # Warmup
    for _ in range(3):
        B.copy_(A)
    torch.cuda.synchronize()

    n_iters = 20
    t0 = time.perf_counter()
    for _ in range(n_iters):
        B.copy_(A)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    bytes_per_iter = N * 2 * 2  # read + write, float16
    gbps = (bytes_per_iter * n_iters) / elapsed / 1e9
    return gbps


def benchmark_inference(cfg, hw: HardwareSpec, device="cuda"):
    """
    Benchmark actual inference latency vs Roofline prediction.
    Returns (measured_ms, predicted_ms).
    """
    import torch
    from src.architecture.model import build_model

    model = build_model(cfg).to(device).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 512), device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(3):
            _ = model(x)
    if device == "cuda":
        torch.cuda.synchronize()

    # Benchmark
    n_iters = 10
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_iters):
            _ = model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    measured_ms = elapsed / n_iters * 1000

    # Roofline prediction
    predictor = RooflineLatencyPredictor(hw)
    pred_s = predictor.predict_latency_only(cfg, prefill_len=512, decode_len=0)
    predicted_ms = pred_s * 1000

    return measured_ms, predicted_ms


def main():
    args = parse_args()

    # Load hardware config
    cfg_path = Path(__file__).parent.parent / "configs" / "hardware.yaml"
    with open(cfg_path) as f:
        hw_yaml = yaml.safe_load(f)

    if args.measure:
        import torch
        if not torch.cuda.is_available():
            print("Error: --measure requires CUDA")
            sys.exit(1)

        device = "cuda"
        device_name = torch.cuda.get_device_name(0)
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"Benchmarking: {device_name} ({mem_gb:.0f}GB)")

        print("\nMeasuring GEMM throughput (FP16)...")
        fp16_tflops = measure_gemm_throughput(device)
        print(f"  FP16 TFLOPS: {fp16_tflops:.1f}")

        print("Measuring memory bandwidth...")
        bw_gbps = measure_memory_bandwidth(device)
        print(f"  Bandwidth: {bw_gbps:.0f} GB/s")

        # Build measured spec
        hw = HardwareSpec(
            name=device_name,
            fp16_flops=fp16_tflops * 1e12,
            int8_ops=fp16_tflops * 2e12,  # INT8 typically 2x FP16
            bf16_flops=fp16_tflops * 1e12,
            bandwidth_bps=bw_gbps * 1e9,
            memory_bytes=mem_gb * 1e9,
        )

        # Save measured profile
        profile = {
            "name": device_name,
            "measured": True,
            "fp16_tflops": fp16_tflops,
            "bw_gbps": bw_gbps,
            "ridge_point_fp16": hw.ridge_point("fp16"),
        }

    else:
        # Load from YAML preset
        print(f"Loading hardware preset: {args.preset}")
        try:
            hw = HardwareSpec.from_yaml(str(cfg_path), args.preset)
        except Exception as e:
            print(f"  Warning: {e}")
            hw = HardwareSpec.jetson_orin()

        profile = {
            "name": hw.name,
            "measured": False,
            "preset": args.preset,
            "fp16_tflops": hw.fp16_flops / 1e12,
            "bw_gbps": hw.bandwidth_bps / 1e9,
            "ridge_point_fp16": hw.ridge_point("fp16"),
        }

    print(f"\nHardware spec:")
    print(f"  {hw}")
    print(f"  Ridge point FP16: {hw.ridge_point('fp16'):.1f} ops/byte")
    print(f"  Ridge point INT8: {hw.ridge_point('int8'):.1f} ops/byte")

    # Benchmark against architectures if requested
    if args.benchmark_arch:
        from src.architecture.search_space import ArchitectureSampler
        candidates = ArchitectureSampler.load_candidates(args.benchmark_arch)
        if args.arch_idx < len(candidates):
            cfg = candidates[args.arch_idx]
            print(f"\nBenchmarking arch {args.arch_idx}: {cfg}")
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
                measured_ms, predicted_ms = benchmark_inference(cfg, hw, device)
                ratio = measured_ms / max(predicted_ms, 0.001)
                print(f"  Measured:  {measured_ms:.1f}ms")
                print(f"  Predicted: {predicted_ms:.1f}ms")
                print(f"  Ratio:     {ratio:.2f}x")
                profile["benchmark"] = {
                    "arch_idx": args.arch_idx,
                    "measured_ms": measured_ms,
                    "predicted_ms": predicted_ms,
                    "ratio": ratio,
                }
            except Exception as e:
                print(f"  Benchmark failed: {e}")

    # Save profile
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        yaml.dump(profile, f, default_flow_style=False)
    print(f"\nSaved hardware profile to {out_path}")
    print(f"\nNext: python scripts/05_compute_pareto.py")


if __name__ == "__main__":
    main()
