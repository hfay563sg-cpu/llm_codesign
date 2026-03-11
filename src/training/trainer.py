"""
Training loop for architecture search models.

Supports:
  - Single GPU and multi-GPU (DDP via accelerate)
  - AdamW with cosine learning rate schedule
  - Gradient accumulation for large effective batch sizes
  - Periodic evaluation and early stopping
  - Records final validation loss to CSV

Usage:
    trainer = Trainer(cfg, model, train_loader, val_loader)
    result  = trainer.train()
    # result = {"arch_id": ..., "val_loss": ..., "perplexity": ...}
"""

from __future__ import annotations

import csv
import math
import os
import time
from pathlib import Path
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
from torch.optim import AdamW


# ---------------------------------------------------------------------------
# Learning rate scheduler (cosine with warmup)
# ---------------------------------------------------------------------------

class CosineWarmupScheduler:
    """
    Linear warmup followed by cosine decay.
    Operates on token count rather than step count.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_lr: float,
        min_lr: float,
        warmup_tokens: int,
        total_tokens: int,
    ):
        self.optimizer = optimizer
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_tokens = warmup_tokens
        self.total_tokens = total_tokens
        self._tokens_seen = 0

    def step(self, n_tokens: int):
        self._tokens_seen += n_tokens
        lr = self._compute_lr(self._tokens_seen)
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr

    def _compute_lr(self, t: int) -> float:
        if t < self.warmup_tokens:
            return self.max_lr * t / max(1, self.warmup_tokens)
        if t >= self.total_tokens:
            return self.min_lr
        # Cosine decay
        progress = (t - self.warmup_tokens) / max(1, self.total_tokens - self.warmup_tokens)
        return self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """
    Trains one architecture configuration for a fixed token budget.

    Args:
        cfg:          Full training config dict (from training.yaml, active mode resolved)
        model:        CoDesignLM instance
        train_loader: Training DataLoader
        val_loader:   Validation DataLoader
        arch_id:      Identifier for this architecture run
        device:       torch device
        use_amp:      Whether to use mixed precision (BF16)
    """

    def __init__(
        self,
        cfg: dict,
        model: nn.Module,
        train_loader,
        val_loader,
        arch_id: str = "unknown",
        device: Optional[torch.device] = None,
        use_amp: bool = True,
    ):
        self.cfg = cfg
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.arch_id = arch_id
        self.device = device or self._auto_device()
        self.use_amp = use_amp and self.device.type == "cuda"

        self.model.to(self.device)

        # Optimizer
        opt_cfg = cfg.get("optimizer", {})
        self.optimizer = AdamW(
            model.parameters(),
            lr=opt_cfg.get("max_lr", 3e-4),
            betas=(opt_cfg.get("beta1", 0.9), opt_cfg.get("beta2", 0.95)),
            eps=opt_cfg.get("eps", 1e-8),
            weight_decay=opt_cfg.get("weight_decay", 0.1),
        )

        mode_cfg = cfg.get("mode_cfg", cfg)  # caller resolves mode
        self.total_tokens   = mode_cfg.get("tokens_per_model", 10_000_000)
        self.warmup_tokens  = mode_cfg.get("warmup_tokens", max(1000, self.total_tokens // 10))
        self.eval_interval  = mode_cfg.get("eval_interval_tokens", self.total_tokens // 10)
        self.grad_accumulate = mode_cfg.get("gradient_accumulation", 8)
        self.max_lr         = opt_cfg.get("max_lr", 3e-4)
        self.min_lr         = opt_cfg.get("min_lr", 3e-5)
        self.grad_clip      = opt_cfg.get("grad_clip", 1.0)
        self.save_ckpt      = mode_cfg.get("save_checkpoint", False)
        self.ckpt_dir       = cfg.get("output", {}).get("checkpoints_dir", "checkpoints/")

        self.scheduler = CosineWarmupScheduler(
            self.optimizer,
            max_lr=self.max_lr,
            min_lr=self.min_lr,
            warmup_tokens=self.warmup_tokens,
            total_tokens=self.total_tokens,
        )

        # AMP scaler
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None

        # Metrics
        self._tokens_trained = 0
        self._step = 0

    @staticmethod
    def _auto_device() -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self) -> Dict[str, Any]:
        """
        Run training for the configured token budget.
        Returns a dict with arch_id, val_loss, perplexity.
        """
        self.model.train()
        t0 = time.time()
        train_loss_accum = 0.0
        accum_steps = 0
        best_val_loss = float("inf")
        last_eval_tokens = 0

        self.optimizer.zero_grad()

        for batch in self.train_loader:
            if self._tokens_trained >= self.total_tokens:
                break

            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            labels    = batch["labels"].to(self.device, non_blocking=True)
            B, S = input_ids.shape

            # Mixed precision forward
            with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=torch.bfloat16):
                outputs = self.model(input_ids, labels=labels)
                loss    = outputs["loss"] / self.grad_accumulate

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            train_loss_accum += loss.item() * self.grad_accumulate
            accum_steps += 1
            self._tokens_trained += B * S

            # Gradient accumulation step
            if accum_steps == self.grad_accumulate:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.scheduler.step(B * S * self.grad_accumulate)
                self.optimizer.zero_grad()
                self._step += 1
                accum_steps = 0

            # Periodic evaluation
            tokens_since_eval = self._tokens_trained - last_eval_tokens
            if tokens_since_eval >= self.eval_interval:
                val_loss = self.evaluate()
                elapsed = time.time() - t0
                print(
                    f"[{self.arch_id}] tokens={self._tokens_trained:,}  "
                    f"train_loss={train_loss_accum / max(1, self._step):.4f}  "
                    f"val_loss={val_loss:.4f}  "
                    f"ppl={math.exp(val_loss):.2f}  "
                    f"elapsed={elapsed:.0f}s"
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    if self.save_ckpt:
                        self._save_checkpoint(val_loss)
                last_eval_tokens = self._tokens_trained
                self.model.train()

        # Final evaluation
        final_val_loss = self.evaluate()
        perplexity = math.exp(final_val_loss)
        elapsed = time.time() - t0

        print(
            f"\n[{self.arch_id}] Training complete. "
            f"Final val_loss={final_val_loss:.4f}, ppl={perplexity:.2f}, "
            f"tokens={self._tokens_trained:,}, time={elapsed:.0f}s"
        )

        return {
            "arch_id": self.arch_id,
            "val_loss": final_val_loss,
            "perplexity": perplexity,
            "tokens_trained": self._tokens_trained,
            "training_time_s": elapsed,
        }

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self, max_batches: int = 50) -> float:
        """Compute validation cross-entropy loss."""
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        n_batches = 0

        for batch in self.val_loader:
            if n_batches >= max_batches:
                break
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            labels    = batch["labels"].to(self.device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=torch.bfloat16):
                outputs = self.model(input_ids, labels=labels)

            B, S = input_ids.shape
            total_loss   += outputs["loss"].item() * B * S
            total_tokens += B * S
            n_batches    += 1

        return total_loss / max(1, total_tokens)

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def _save_checkpoint(self, val_loss: float):
        path = Path(self.ckpt_dir) / f"{self.arch_id}_best.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
            "tokens_trained": self._tokens_trained,
            "arch_cfg": str(self.model.cfg),
        }, path)
        print(f"  Checkpoint saved to {path}")


# ---------------------------------------------------------------------------
# Results logger
# ---------------------------------------------------------------------------

class ResultsLogger:
    """Appends training results to a CSV file."""

    FIELDS = [
        "arch_id", "num_layers", "hidden_dim", "ffn_ratio",
        "num_heads", "gqa_ratio", "num_experts", "activation_ratio",
        "kv_dim", "is_moe", "val_loss", "perplexity",
        "tokens_trained", "training_time_s",
    ]

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        if not Path(csv_path).exists():
            with open(csv_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self.FIELDS).writeheader()

    def log(self, result: dict, arch_cfg):
        """Log a training result with arch config to CSV."""
        row = {
            "arch_id":           result["arch_id"],
            "num_layers":        arch_cfg.num_layers,
            "hidden_dim":        arch_cfg.hidden_dim,
            "ffn_ratio":         arch_cfg.ffn_ratio,
            "num_heads":         arch_cfg.num_heads,
            "gqa_ratio":         arch_cfg.gqa_ratio,
            "num_experts":       arch_cfg.num_experts,
            "activation_ratio":  arch_cfg.activation_ratio,
            "kv_dim":            arch_cfg.kv_dim,
            "is_moe":            int(arch_cfg.is_moe),
            "val_loss":          round(result["val_loss"], 6),
            "perplexity":        round(result["perplexity"], 4),
            "tokens_trained":    result["tokens_trained"],
            "training_time_s":   round(result.get("training_time_s", 0), 1),
        }
        with open(self.csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.FIELDS).writerow(row)
        print(f"  Logged result to {self.csv_path}")


# ---------------------------------------------------------------------------
# Convenience wrapper: train_one_arch
# ---------------------------------------------------------------------------

def train_one_arch(
    arch_cfg,
    training_yaml: dict,
    arch_id: str = "arch_0",
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Complete pipeline: build model + dataloaders, train, return result.

    Args:
        arch_cfg:       ArchConfig dataclass
        training_yaml:  Parsed training.yaml content
        arch_id:        Unique ID string for this run
        device:         torch device (auto-detect if None)

    Returns:
        Dict with val_loss, perplexity, etc.
    """
    from src.architecture.model import build_model
    from src.training.dataset import build_dataloaders, load_tokenizer

    # Resolve active mode
    mode = training_yaml.get("mode", "toy")
    mode_cfg = training_yaml["modes"][mode]
    data_cfg = training_yaml.get("data", {})

    # Override vocab_size from tokenizer
    tokenizer = load_tokenizer(data_cfg.get("tokenizer", "EleutherAI/gpt-neox-20b"))
    arch_cfg.vocab_size = len(tokenizer)

    model = build_model(arch_cfg)
    n_params = model.num_parameters()
    print(f"\n[{arch_id}] {arch_cfg}")
    print(f"  Parameters: {n_params:,} ({n_params/1e6:.1f}M)")

    train_loader, val_loader = build_dataloaders(
        tokenizer=tokenizer,
        data_cfg=data_cfg,
        training_cfg=mode_cfg,
    )

    trainer = Trainer(
        cfg={**training_yaml, "mode_cfg": mode_cfg},
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        arch_id=arch_id,
        device=device,
    )

    return trainer.train()
