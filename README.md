# LLM Co-Design: Hardware Scaling Laws via Roofline Modelling

A complete reproduction framework for the paper:

> **Hardware Co-Design Scaling Laws via Roofline Modelling for On-Device LLMs**
> arXiv: 2602.10377

This framework jointly optimizes LLM architecture and target hardware to find the Pareto-optimal designs that minimize validation loss under a given inference latency constraint — specifically targeting resource-constrained edge devices (robotics, autonomous vehicles, etc.).

---

## Core Idea

Two-stage joint optimization:

1. **Scaling Law** — fit a parametric formula (Eq. 2) predicting validation loss from architecture hyperparameters `(l, d, d_m, r, ρ)`, trained on 5–170 small models.
2. **Roofline Model** — predict inference latency analytically using `T = max(F/πH, M/βH)`, decomposed across prefill and decode phases.
3. **Pareto Search** — sweep 10 000+ candidates through both models, find the non-dominated frontier.

**Key paper findings reproduced:**
- MoE architectures occupy 100% of the Pareto frontier
- Wide-and-shallow beats narrow-and-deep
- INT8 quantization has sub-linear speedup (non-linear op overhead)
- Best MoE achieves 19.42% lower perplexity than Qwen2.5-0.5B at equal latency

---

## Quick Start

```bash
pip install -r requirements.txt

# Toy mode: 5 models × 10M tokens ≈ 30 min on one GPU
python scripts/01_sample_architectures.py --mode toy
python scripts/02_train_models.py         --mode toy
python scripts/03_fit_scaling_law.py
python scripts/04_profile_hardware.py     --preset jetson_orin
python scripts/05_compute_pareto.py
python scripts/06_evaluate.py
```

Three runnable modes — same code, different scale:

| Mode     | Models | Tokens/model | Est. GPU time | Purpose                       |
|----------|--------|-------------|---------------|-------------------------------|
| `toy`    | 5      | 10M         | ~30 min       | End-to-end pipeline test      |
| `verify` | 20     | 100M        | ~40 h total   | Validate scaling law          |
| `paper`  | 170    | 10B         | ~1700 h total | Full paper reproduction       |

---

## Project Structure

```
llm_codesign/
├── configs/
│   ├── search_space.yaml
│   ├── hardware.yaml
│   └── training.yaml
├── src/
│   ├── architecture/
│   │   ├── model.py
│   │   └── search_space.py
│   ├── training/
│   │   ├── trainer.py
│   │   └── dataset.py
│   ├── scaling_law/
│   │   ├── fitting.py
│   │   └── predict.py
│   ├── roofline/
│   │   ├── hardware.py
│   │   ├── flops_counter.py
│   │   └── latency.py
│   └── pareto/
│       ├── frontier.py
│       └── sampler.py
├── scripts/
│   ├── 01_sample_architectures.py
│   ├── 02_train_models.py
│   ├── 03_fit_scaling_law.py
│   ├── 04_profile_hardware.py
│   ├── 05_compute_pareto.py
│   └── 06_evaluate.py
├── notebooks/
│   └── visualization.ipynb
├── results/          ← generated outputs land here
├── requirements.txt
└── README.md
```

---

## File Descriptions

### `configs/`

#### `configs/search_space.yaml`
Defines the 6-dimensional architecture hyperparameter search space:

| Parameter | Range | Description |
|-----------|-------|-------------|
| `num_layers` | 8–32 | Number of transformer layers (l) |
| `hidden_dim` | 512–2048 | Model hidden dimension (d), multiples of 64 |
| `ffn_ratio` | 1.0–4.0 | FFN expansion ratio r (ffn_dim = r × d) |
| `num_experts` | 1, 8, 16, …, 256 | Total MoE experts E (1 = dense) |
| `activation_ratio` | 0.125–1.0 | Active expert fraction ρ = K/E |
| `gqa_ratio` | 1, 2, 4, 8 | GQA head grouping (1 = MHA) |

Also configures total candidates (1942), per-mode training budgets (toy=5, verify=20, paper=170), and stratified-selection strategy.

#### `configs/hardware.yaml`
Hardware specifications for Roofline modeling. Contains four presets:

- **`jetson_orin`** — NVIDIA Jetson Orin 32GB: 1.99 TFLOPS FP16, 204.8 GB/s bandwidth (primary target)
- **`a100`** — NVIDIA A100 80GB: 312 TFLOPS FP16, 2000 GB/s bandwidth (training reference)
- **`rtx4090`** — NVIDIA RTX 4090 24GB: 165 TFLOPS FP16, 1008 GB/s bandwidth (developer)
- **`custom`** — Blank template for user-defined hardware

Each preset includes compute efficiency factors, memory efficiency factors, and non-linear operation overhead fractions (INT8 overhead is higher due to requantization: 12% vs 5% for FP16).

Also holds inference constraints: weight/activation precision, max latency, memory budget, prefill/decode lengths.

#### `configs/training.yaml`
Training hyperparameters with three switchable modes (`mode: toy/verify/paper`):

- Per-mode: `tokens_per_model`, `batch_size`, `gradient_accumulation`, `warmup_tokens`, `eval_interval_tokens`, `save_checkpoint`
- Shared optimizer: AdamW (β₁=0.9, β₂=0.95), cosine LR decay, grad clip=1.0
- Data: C4 streaming via HuggingFace, GPT-NeoX tokenizer, seq_len=2048, 90/10 train/val split
- Scaling law: `fit_mode` (simplified / regularized / paper_params), L2 λ, CV folds

---

### `src/architecture/`

#### `src/architecture/model.py`
Core model definition. Everything is controlled by the `ArchConfig` dataclass, which holds all architecture hyperparameters and derives secondary values (e.g., `kv_dim`, `ffn_dim`, `num_active_experts`).

**Components implemented:**
- `ArchConfig` — dataclass with `num_layers`, `hidden_dim`, `ffn_ratio`, `num_heads`, `gqa_ratio`, `num_experts`, `activation_ratio`; auto-derives `kv_dim`, `head_dim`, `num_active_experts`, `is_moe`
- `RotaryEmbedding` — RoPE with lazy cache extension, applied to both Q and K
- `GroupedQueryAttention` — GQA with `repeat_interleave` KV expansion, uses `F.scaled_dot_product_attention` (flash-attention when available), supports KV-cache for decode
- `DenseFFN` — SwiGLU: `down(SiLU(gate(x)) × up(x))`
- `MoEFFN` — Top-K token-choice routing; router linear → topk → weighted sum of expert outputs; includes auxiliary load-balancing loss
- `TransformerBlock` — pre-norm RMSNorm on both attention and FFN paths
- `CoDesignLM` — full decoder-only LM with weight tying (embed ↔ lm_head), MoE auxiliary loss scaled by 0.01

Factory functions: `build_model(cfg)`, `config_from_dict(d)`.

#### `src/architecture/search_space.py`
Architecture search space sampler using Latin Hypercube Sampling (LHS) for uniform coverage of the 6D space.

**Key functions:**
- `ArchitectureSampler.sample_lhs(n)` — generates n candidates via `scipy.stats.qmc.LatinHypercube`; maps [0,1]⁶ samples to valid discrete/continuous architecture configs; falls back to stratified random if scipy unavailable
- `sample_boundary_configs()` — hand-crafted extreme configs: dense baseline, wide-shallow MoE, narrow-deep dense, large MoE, minimal model
- `select_training_subset(candidates, budget)` — stratified selection by latency bucket (5 buckets), preserving 60% MoE ratio; always includes boundary configs
- `refine_near_pareto(pareto_configs, n_new)` — adaptive densification: perturbs Pareto-optimal configs with Gaussian noise in LHS space
- `save_candidates` / `load_candidates` — JSONL serialization

---

### `src/training/`

#### `src/training/dataset.py`
Streaming dataset loader for C4 (Colossal Clean Crawled Corpus).

- `StreamingTokenDataset` — `IterableDataset` that streams from HuggingFace `datasets` with `streaming=True` (no full download). Tokenizes documents, appends EOS, packs into fixed-length sequences of `seq_len+1` tokens. Supports `max_tokens` cutoff for budget-controlled training.
- `build_dataloaders(tokenizer, data_cfg, training_cfg)` — constructs train (90%) and val (10%) DataLoaders; handles per-rank seed offset for distributed training
- `load_tokenizer(name)` — loads HuggingFace tokenizer with EOS fallback

#### `src/training/trainer.py`
Training loop for one architecture configuration.

- `CosineWarmupScheduler` — token-counted learning rate: linear warmup then cosine decay from `max_lr` to `min_lr`
- `Trainer` — main training class: AdamW optimizer, BF16 AMP (via `torch.cuda.amp`), gradient accumulation, periodic validation every `eval_interval_tokens`, checkpoint saving on best val loss. Reports loss/perplexity/throughput.
- `ResultsLogger` — appends `{arch_id, num_layers, hidden_dim, …, val_loss, perplexity}` rows to a CSV file
- `train_one_arch(arch_cfg, training_yaml)` — end-to-end convenience function: builds model + dataloaders, runs training, returns result dict

---

### `src/scaling_law/`

#### `src/scaling_law/fitting.py`
Fits the paper's parametric scaling law (Eq. 2) to measured `(architecture, val_loss)` pairs.

**Full formula (Eq. 2, 10 parameters):**
```
L̂ = κl/l^αl + (κr·ρ^αr)/(r^αr·d^β1) + κd/(r^αr·d^β2) + κm/dm^αm + L∞
```

Three fit modes selectable via `fit_mode`:

| Mode | Params | Min data | Method |
|------|--------|----------|--------|
| `simplified` | 4 | 5+ | `scipy.curve_fit`, normalized inputs |
| `regularized` | 10 + L2 | 50+ | L-BFGS-B multi-start, regularized toward priors |
| `paper_params` | 0 (fixed) | 0 | Hard-coded prior values |

Auto-degrades from `regularized` → `simplified` when data is insufficient.

- `ArchResult` — dataclass holding one `(architecture, val_loss)` training data point
- `records_from_csv(path)` — loads training results CSV into `ArchResult` list
- `ScalingLawFitter.fit(data)` — fits parameters, prints summary
- `ScalingLawFitter.predict(arch)` — predicts val_loss for any `ArchConfig`, `ArchResult`, or dict
- `r_squared()`, `cross_validate()` — fit quality metrics
- `save(path)` / `load(path)` — JSON persistence

#### `src/scaling_law/predict.py`
Thin prediction utilities for batch use in Pareto search:

- `predict_losses(fitter, candidates)` — batch predict over a list of arch configs
- `load_and_predict(params_json, candidates)` — load params from disk + predict
- `evaluate_fit_quality(fitter, test_data)` — R², MAE, RMSE, max error on held-out data
- `ranking_accuracy(fitter, test_data, top_k)` — fraction of true top-K archs predicted in top-K

---

### `src/roofline/`

#### `src/roofline/hardware.py`
Hardware characterization for Roofline analysis.

- `HardwareSpec` — dataclass holding peak FP16/INT8/BF16 compute (FLOPS/s), memory bandwidth (bytes/s), efficiency factors, non-linear op overhead, memory capacity
- `peak_compute(precision)` — effective peak ops/sec after applying efficiency
- `ridge_point(precision)` — compute / bandwidth ratio (ops/byte); below = memory-bound, above = compute-bound
- `roofline_time(flops, bytes, precision)` — implements `T = max(F/πH, M/βH) × (1 + overhead)`
- `is_memory_bound(flops, bytes)` — diagnoses bottleneck
- `from_yaml(path, preset)` — factory from `hardware.yaml`
- Convenience factories: `HardwareSpec.jetson_orin()`, `HardwareSpec.a100()`

#### `src/roofline/flops_counter.py`
Per-operator FLOPs and memory access byte counter for every operation in a Transformer layer.

`OpCost` dataclass carries `(flops, bytes_accessed)` and supports addition/scaling.

**Operators modeled:**
- `gemm_cost(M, N, K)` — `FLOPs = 2·M·N·K`, bytes = weight + input + output at respective precisions
- `attention_score_cost` — Q·Kᵀ computation
- `attention_value_cost` — softmax(scores)·V computation
- `softmax_cost` — 5 ops/element (exp + normalize)
- `rmsnorm_cost` — 6 ops/element
- `rope_cost` — 4 ops/element, applied to Q and K
- `moe_router_cost` — router linear + TopK dispatch
- `compute_layer_cost(cfg, B, seq_q, seq_kv)` — full layer breakdown returning `LayerCost` with `.total`, `.attention_total`, `.ffn_total`
- `model_weight_bytes(cfg, precision)` — total weight storage for memory budget checking

#### `src/roofline/latency.py`
Full inference latency predictor using the Roofline model.

Implements the paper's formula:
```
T_total = l·T^pre_layer(S_in) + Σ_{S=1}^{S_out} l·T^dec_layer(S + S_in)
```

- `RooflineLatencyPredictor.predict(cfg, prefill_len, decode_len)` — returns `LatencyBreakdown` with prefill/decode split, per-component costs (attention vs FFN), model and KV-cache memory
- Decode loop accounts for KV-cache growth: memory traffic increases each step as `seq_kv = prefill_len + step`
- `fits_memory(cfg)` — checks model + KV-cache vs hardware memory budget
- `make_latency_fn(hw, ...)` — returns a `Callable(cfg) -> float` for use in Pareto search
- `make_memory_fn(hw, ...)` — returns a `Callable(cfg) -> bool` filter

---

### `src/pareto/`

#### `src/pareto/frontier.py`
Pareto frontier computation and visualization in (latency, loss) space.

- `ParetoPoint` — data container: `arch_id`, `latency_s`, `pred_loss`, `is_moe`, architecture fields
- `compute_pareto_fast(points)` — O(n log n) algorithm: sort by latency, scan for monotonically decreasing loss
- `compute_pareto_frontier(points)` — O(n²) reference implementation for small sets
- `ParetoOptimizer` — wraps scaling law fitter + latency predictor:
  - `evaluate_candidates(candidates)` — calls fitter + roofline on each, applies latency/memory filters
  - `find_pareto_frontier(candidates)` → `(all_points, pareto_points)`
  - `pareto_statistics(pareto)` — MoE fraction, latency/loss ranges
- `plot_pareto_frontier(all_points, pareto_points, baseline)` — scatter plot with MoE/Dense coloring, Pareto frontier curve, baseline marker, MoE fraction annotation
- `plot_architecture_breakdown(pareto_points)` — 3-panel bar/histogram: MoE vs Dense count, layer distribution, hidden dim distribution

#### `src/pareto/sampler.py`
Adaptive sampler for iterative densification near the Pareto frontier.

- `AdaptiveSampler.generate(pareto_points, n)` — splits budget into exploitation (70%: perturb Pareto configs with Gaussian noise) and exploration (30%: fresh LHS); optionally filters by latency budget
- `estimate_pareto_improvement(old, new)` — reports improvement statistics between successive Pareto iterations: frontier growth, min loss improvement, new points added

---

### `scripts/`

#### `scripts/01_sample_architectures.py`
**Step 1 — Generate candidates and select training subset.**

1. Loads `configs/search_space.yaml` + `configs/hardware.yaml`
2. Generates `--n-candidates` (default 1942) LHS samples
3. Filters by memory constraint
4. Stratified selection of `budget` architectures for training (by latency bucket, preserving MoE ratio)
5. Saves `results/candidates.jsonl` (full pool) and `results/training_subset.jsonl` (to train)

```bash
python scripts/01_sample_architectures.py --mode toy
python scripts/01_sample_architectures.py --mode verify --budget 20
```

#### `scripts/02_train_models.py`
**Step 2 — Train all architectures in the subset.**

Iterates over `results/training_subset.jsonl`, trains each with `train_one_arch()`, and logs results to `results/training_results.csv`. Supports `--resume` to skip already-trained architectures and `--arch-id N` to train a single model.

```bash
python scripts/02_train_models.py --mode toy
python scripts/02_train_models.py --arch-id 3 --mode verify
python scripts/02_train_models.py --resume
```

#### `scripts/03_fit_scaling_law.py`
**Step 3 — Fit the scaling law to training results.**

Reads `results/training_results.csv`, performs train/test split (80/20), fits the scaling law in the configured mode (`simplified` / `regularized` / `paper_params`), reports R² and MAE on the test set, optionally runs k-fold cross-validation, saves parameters to `results/scaling_law_params.json`.

```bash
python scripts/03_fit_scaling_law.py --fit-mode simplified
python scripts/03_fit_scaling_law.py --fit-mode regularized --cv
```

#### `scripts/04_profile_hardware.py`
**Step 4 — Characterize the target hardware.**

Two modes:
- `--preset jetson_orin` (default): loads specs from `configs/hardware.yaml`, no benchmarking needed
- `--measure`: runs GEMM throughput and memory bandwidth microbenchmarks on the current CUDA device

Optionally benchmarks a specific architecture (`--benchmark-arch`) to compare measured vs Roofline-predicted latency. Saves profile to `results/hardware_profile.yaml`.

```bash
python scripts/04_profile_hardware.py --preset jetson_orin
python scripts/04_profile_hardware.py --measure
```

#### `scripts/05_compute_pareto.py`
**Step 5 — Compute the Pareto frontier over 10 000+ candidates.**

Loads the fitted scaling law and hardware spec, generates/loads a large candidate pool, evaluates all with loss prediction + latency prediction, computes the Pareto-optimal non-dominated set, checks the paper's claim (MoE dominance ≥ 80%), and saves:
- `results/pareto_frontier.json` — Pareto data + statistics
- `results/pareto_frontier.png` — loss vs latency scatter with frontier
- `results/pareto_architecture_breakdown.png` — architecture analysis plots

```bash
python scripts/05_compute_pareto.py --n-candidates 10000 --hardware jetson_orin
python scripts/05_compute_pareto.py --max-latency 0.5
```

#### `scripts/06_evaluate.py`
**Step 6 — Evaluate the best architecture.**

Loads `results/pareto_frontier.json`, displays the top-N Pareto architectures, compares the best MoE against a Dense model at equal latency (predicts PPL improvement), and optionally evaluates WikiText-2 perplexity from a saved checkpoint.

```bash
python scripts/06_evaluate.py
python scripts/06_evaluate.py --ckpt checkpoints/arch_0003_best.pt --eval-wikitext
```

---

### `notebooks/visualization.ipynb`
Interactive Jupyter notebook with six sections:

1. **Roofline Chart** — log-log roofline plot for Jetson Orin with example architectures plotted at their arithmetic intensity
2. **Search Space Coverage** — scatter/histogram plots of LHS sample distribution across layer depth, hidden dim, FFN ratio, and MoE activation ratio
3. **Scaling Law Fit Quality** — predicted vs actual loss scatter + residual plot with R² annotation; falls back to synthetic data demo if no training results exist
4. **Pareto Frontier** — loss-latency scatter with MoE/Dense coloring and frontier curve; can load from saved JSON or run a live demo with `paper_params` mode
5. **Architecture Breakdown** — 6-panel analysis of Pareto architectures: width vs depth, latency vs loss, layer histogram, hidden dim histogram, expert count bar chart, MoE/Dense pie chart
6. **WikiText-2 Evaluation** — loads checkpoint and computes perplexity on WikiText-2 test set; displays comparison table

---

## Dependencies

```
torch >= 2.0
transformers >= 4.35
datasets >= 2.14      # HuggingFace C4 streaming
scipy >= 1.11         # LHS sampling, curve_fit
numpy >= 1.24
matplotlib >= 3.7
pyyaml >= 6.0
accelerate >= 0.24    # distributed training
pandas >= 2.0         # results CSV handling
scikit-learn >= 1.3   # optional: additional metrics
tqdm >= 4.65
```

---

## Architecture Search Space

The paper samples and trains 170 models covering:

```
l   ∈ {8, 9, ..., 32}           num_layers
d   ∈ {512, 576, ..., 2048}     hidden_dim  (multiples of 64)
r   ∈ [1.0, 4.0]                ffn_ratio
E   ∈ {1, 8, 16, 32, 64, 128, 256}   num_experts
ρ   ∈ {1/E, 2/E, ..., 1.0}     activation_ratio
GQA ∈ {1, 2, 4, 8}             gqa_ratio
```

`d_m = d / GQA` (KV dimension), `K = round(ρ·E)` (active experts per token).

---

## Equation Reference

**Scaling Law (Eq. 2):**
```
L̂(θ) = κl/l^αl + (κr·ρ^αr)/(r^αr · d^β1) + κd/(r^αr · d^β2) + κm/dm^αm + L∞
```
10 parameters: `{κl, κr, κd, κm, αl, αr, αm, β1, β2, L∞}`, fit to validation cross-entropy.

**Roofline Latency:**
```
T_layer = max(FLOPs / π_H, bytes / β_H) × (1 + overhead)
T_total = l·T^pre_layer(S_in) + Σ_{S=1}^{S_out} l·T^dec_layer(S + S_in)
```
where `π_H` = peak compute, `β_H` = memory bandwidth, overhead accounts for softmax/layernorm.
