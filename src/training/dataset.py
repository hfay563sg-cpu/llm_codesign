"""
Dataset loading for LLM pre-training.
Uses HuggingFace `datasets` with streaming support (no full download needed).
Primary dataset: C4 (allenai/c4, English subset).
"""

from __future__ import annotations

import random
from typing import Iterator, Optional

import numpy as np
import torch
from torch.utils.data import IterableDataset


# ---------------------------------------------------------------------------
# Streaming token dataset
# ---------------------------------------------------------------------------

class StreamingTokenDataset(IterableDataset):
    """
    Streams tokens from HuggingFace datasets (e.g., C4).
    Packs consecutive documents into fixed-length sequences with EOS separation.

    Args:
        dataset_name:    HuggingFace dataset identifier (e.g., "allenai/c4")
        dataset_config:  Config name (e.g., "en")
        split:           "train" or "validation"
        tokenizer:       HuggingFace tokenizer object
        seq_len:         Target sequence length (context window)
        max_tokens:      Stop after this many tokens (None = stream forever)
        seed:            Random seed for shuffling
        text_field:      Field name containing raw text ("text" for C4)
    """

    def __init__(
        self,
        dataset_name: str,
        dataset_config: str,
        split: str,
        tokenizer,
        seq_len: int = 2048,
        max_tokens: Optional[int] = None,
        seed: int = 42,
        text_field: str = "text",
        buffer_size: int = 10_000,
    ):
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.split = split
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.max_tokens = max_tokens
        self.seed = seed
        self.text_field = text_field
        self.buffer_size = buffer_size

    def _load_hf_dataset(self):
        """Load the HuggingFace dataset in streaming mode."""
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("pip install datasets")

        ds = load_dataset(
            self.dataset_name,
            self.dataset_config,
            split=self.split,
            streaming=True,
            trust_remote_code=True,
        )
        # Shuffle the stream with a buffer
        ds = ds.shuffle(seed=self.seed, buffer_size=self.buffer_size)
        return ds

    def __iter__(self) -> Iterator[dict]:
        """
        Yields batches of shape (seq_len,) input_ids and (seq_len,) labels.
        Labels are shifted by 1 (next-token prediction).
        """
        ds = self._load_hf_dataset()
        eos_id = self.tokenizer.eos_token_id or 0

        buffer = []
        token_count = 0

        for example in ds:
            # Tokenize document
            text = example[self.text_field]
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            ids.append(eos_id)
            buffer.extend(ids)

            # Emit complete sequences
            while len(buffer) >= self.seq_len + 1:
                seq = buffer[:self.seq_len + 1]
                buffer = buffer[self.seq_len + 1:]

                input_ids = torch.tensor(seq[:-1], dtype=torch.long)
                labels    = torch.tensor(seq[1:],  dtype=torch.long)

                yield {"input_ids": input_ids, "labels": labels}

                token_count += self.seq_len
                if self.max_tokens is not None and token_count >= self.max_tokens:
                    return


def build_dataloaders(
    tokenizer,
    data_cfg: dict,
    training_cfg: dict,
    rank: int = 0,
    world_size: int = 1,
):
    """
    Build train and validation DataLoaders.

    Args:
        tokenizer:      HuggingFace tokenizer
        data_cfg:       Dict with dataset config (from training.yaml)
        training_cfg:   Dict with active mode config (tokens, batch_size, etc.)
        rank:           Current process rank (for distributed)
        world_size:     Total number of processes

    Returns:
        (train_loader, val_loader)
    """
    from torch.utils.data import DataLoader

    seq_len = data_cfg.get("sequence_length", 2048)
    total_tokens = training_cfg.get("tokens_per_model", 10_000_000)
    # Split: 90% train, 10% validation
    train_tokens = int(total_tokens * 0.9)
    val_tokens   = int(total_tokens * 0.1)

    # Shard across workers
    # Simple sharding: offset seed per rank
    train_ds = StreamingTokenDataset(
        dataset_name=data_cfg.get("dataset_name", "allenai/c4"),
        dataset_config=data_cfg.get("dataset_config", "en"),
        split="train",
        tokenizer=tokenizer,
        seq_len=seq_len,
        max_tokens=train_tokens // world_size,
        seed=data_cfg.get("seed", 42) + rank,
    )
    val_ds = StreamingTokenDataset(
        dataset_name=data_cfg.get("dataset_name", "allenai/c4"),
        dataset_config=data_cfg.get("dataset_config", "en"),
        split="validation",
        tokenizer=tokenizer,
        seq_len=seq_len,
        max_tokens=val_tokens,
        seed=data_cfg.get("seed", 42),
    )

    batch_size = training_cfg.get("batch_size", 32)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        num_workers=1,
        pin_memory=True,
    )
    return train_loader, val_loader


def load_tokenizer(tokenizer_name: str = "EleutherAI/gpt-neox-20b"):
    """Load tokenizer, falling back gracefully."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_name)
        if tok.eos_token_id is None:
            tok.add_special_tokens({"eos_token": "<|endoftext|>"})
        return tok
    except Exception as e:
        raise RuntimeError(
            f"Could not load tokenizer '{tokenizer_name}'. "
            f"Run: pip install transformers\nError: {e}"
        )
