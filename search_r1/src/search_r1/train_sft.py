"""Tiny LoRA SFT warm-start so Qwen emits Search-R1 protocol tags.

Trains only on policy tokens inside scripted interleaved trajectories.
Environment <information> tokens are context (label -100).

  PYTHONPATH=src python -m search_r1.train_sft
  PYTHONPATH=src python -m search_r1.train_sft --epochs 8 --lr 1e-4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from .model_policy import DEFAULT_MODEL_NAME, resolve_device
from .ownership import IGNORE_INDEX
from .sft_data import SFTExample, build_warmstart_examples


class SFTTensorDataset(Dataset):
    def __init__(self, examples: list[SFTExample]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> SFTExample:
        return self.examples[idx]


def collate(batch: list[SFTExample], pad_token_id: int):
    input_ids = pad_sequence(
        [torch.tensor(x.input_ids, dtype=torch.long) for x in batch],
        batch_first=True,
        padding_value=pad_token_id,
    )
    labels = pad_sequence(
        [torch.tensor(x.labels, dtype=torch.long) for x in batch],
        batch_first=True,
        padding_value=IGNORE_INDEX,
    )
    attention_mask = (input_ids != pad_token_id).long()
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-files-only", action="store_true", default=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = resolve_device()
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "experiments" / "sft_warmstart"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading tokenizer/model {args.model} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=args.local_files_only
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    examples = build_warmstart_examples(tokenizer)
    print(
        "sft examples:",
        [(e.example_id, e.n_policy_targets, len(e.input_ids)) for e in examples],
    )

    dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=args.local_files_only,
        dtype=dtype,
    )
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)
    model.to(device)
    model.train()
    model.print_trainable_parameters()

    loader = DataLoader(
        SFTTensorDataset(examples),
        batch_size=1,
        shuffle=True,
        collate_fn=lambda b: collate(b, tokenizer.pad_token_id),
    )
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr
    )

    history = []
    step = 0
    for epoch in range(args.epochs):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            row = {"epoch": epoch, "step": step, "loss": float(loss.detach().cpu())}
            history.append(row)
            print(f"epoch {epoch} step {step}: loss={row['loss']:.4f}")

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    meta = {
        "model": args.model,
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "device": device,
        "examples": [e.example_id for e in examples],
        "history": history,
    }
    (out_dir / "train_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"saved adapter -> {adapter_dir}")


if __name__ == "__main__":
    main()
