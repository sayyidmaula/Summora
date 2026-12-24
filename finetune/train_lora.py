"""Multi-model LoRA (PEFT) Fine-Tuning script for Summora academic summarization models."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import torch
from peft import LoraConfig, TaskType, get_peft_model
from rouge_score import rouge_scorer
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    get_linear_schedule_with_warmup,
)

MODEL_LORA_CONFIGS: Dict[str, Dict[str, object]] = {
    "indonlp/cendol-mt5-small-inst": {
        "short_name": "cendol-mt5-small-inst-lora",
        "target_modules": ["q", "v"],
        "max_source_len": 384,
        "max_target_len": 112,
        "lang_filter": None,  # Bilingual (Indonesian + English)
    },
    "indonlp/cendol-mt5-small-chat": {
        "short_name": "cendol-mt5-small-chat-lora",
        "target_modules": ["q", "v"],
        "max_source_len": 384,
        "max_target_len": 112,
        "lang_filter": None,
    },
    "facebook/bart-large-cnn": {
        "short_name": "bart-large-cnn-lora",
        "target_modules": ["q_proj", "v_proj"],
        "max_source_len": 512,
        "max_target_len": 128,
        "lang_filter": "en",  # English academic baseline
    },
}


class SummarizationJsonlDataset(Dataset):
    """Tokenized Seq2Seq dataset backed by JSONL instruction/target records."""

    def __init__(
        self,
        records: List[Dict[str, str]],
        tokenizer,
        max_source_len: int,
        max_target_len: int,
    ) -> None:
        self.samples: List[Dict[str, List[int]]] = []
        for row in records:
            model_inputs = tokenizer(
                row["instruction"],
                max_length=max_source_len,
                truncation=True,
            )
            labels = tokenizer(
                text_target=row["target"],
                max_length=max_target_len,
                truncation=True,
            )
            model_inputs["labels"] = labels["input_ids"]
            self.samples.append(model_inputs)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.samples[idx]


def load_jsonl_records(path: Path, lang_filter: str | None = None, limit: int = 0) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if lang_filter and item.get("language") != lang_filter:
                continue
            rows.append(item)
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def evaluate_model(
    model,
    tokenizer,
    val_loader: DataLoader,
    val_records: List[Dict[str, str]],
    device: str,
    max_source_len: int,
    eval_gen_count: int = 8,
) -> Dict[str, float]:
    """Compute validation cross-entropy loss and sample ROUGE F1 scores."""
    model.eval()
    total_loss = 0.0
    batches = 0
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            total_loss += float(outputs.loss.item())
            batches += 1

    avg_loss = total_loss / max(1, batches)

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1_list, r2_list, rl_list = [], [], []
    eval_subset = val_records[:eval_gen_count]
    with torch.no_grad():
        for row in eval_subset:
            inputs = tokenizer(
                row["instruction"],
                return_tensors="pt",
                truncation=True,
                max_length=max_source_len,
            ).to(device)
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=96,
                num_beams=2,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2,
                early_stopping=True,
            )
            pred = tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
            scores = scorer.score(row["target"], pred)
            r1_list.append(scores["rouge1"].fmeasure * 100)
            r2_list.append(scores["rouge2"].fmeasure * 100)
            rl_list.append(scores["rougeL"].fmeasure * 100)

    return {
        "val_loss": round(avg_loss, 4),
        "rouge1": round(sum(r1_list) / max(1, len(r1_list)), 2),
        "rouge2": round(sum(r2_list) / max(1, len(r2_list)), 2),
        "rougeL": round(sum(rl_list) / max(1, len(rl_list)), 2),
    }


def finetune_single_model(
    model_name: str,
    train_path: Path,
    val_path: Path,
    output_root: Path,
    max_train_samples: int = 0,
    max_val_samples: int = 40,
    epochs: int = 2,
    batch_size: int = 2,
    grad_accum: int = 4,
    lr: float = 3e-4,
    lora_r: int = 8,
    eval_gen_count: int = 6,
) -> Dict[str, object]:
    """Run LoRA fine-tuning on a single Seq2Seq Transformer and save the adapter."""
    if model_name not in MODEL_LORA_CONFIGS:
        raise ValueError(f"Model tidak didukung untuk fine-tuning: {model_name}")

    cfg = MODEL_LORA_CONFIGS[model_name]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = output_root / str(cfg["short_name"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 70}")
    print(f"[Fine-Tune] Model: {model_name} | Device: {device.upper()}")
    print(f"{'=' * 70}")

    lang_filter = cfg["lang_filter"]
    train_records = load_jsonl_records(train_path, lang_filter=lang_filter, limit=max_train_samples)
    val_records = load_jsonl_records(val_path, lang_filter=lang_filter, limit=max_val_samples)
    print(f"Data loaded -> Train: {len(train_records)} | Val: {len(val_records)} (lang_filter={lang_filter})")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        base_model = AutoModelForSeq2SeqLM.from_pretrained(model_name, local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        base_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        target_modules=list(cfg["target_modules"]),
        bias="none",
    )
    model = get_peft_model(base_model, lora_config)
    model.to(device)
    model.print_trainable_parameters()

    max_src = int(cfg["max_source_len"])
    max_tgt = int(cfg["max_target_len"])
    train_ds = SummarizationJsonlDataset(train_records, tokenizer, max_src, max_tgt)
    val_ds = SummarizationJsonlDataset(val_records, tokenizer, max_src, max_tgt)

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

    print("Mengukur baseline (sebelum fine-tuning)...")
    baseline_metrics = evaluate_model(
        model, tokenizer, val_loader, val_records, device, max_src, eval_gen_count=eval_gen_count
    )
    print(f"Baseline -> {baseline_metrics}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(train_loader) / grad_accum) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(total_steps * 0.1)), num_training_steps=total_steps
    )

    t_start = time.perf_counter()
    step_history: List[Dict[str, float]] = []
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()

        for step_idx, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / grad_accum
            loss.backward()
            running_loss += float(outputs.loss.item())

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 5 == 0 or step_idx == len(train_loader):
                    avg_train_loss = running_loss / step_idx
                    print(
                        f"Epoch {epoch}/{epochs} | Batch {step_idx}/{len(train_loader)} | "
                        f"OptStep {global_step}/{total_steps} | Avg Loss: {avg_train_loss:.4f}"
                    )
                    step_history.append({"epoch": epoch, "step": global_step, "train_loss": round(avg_train_loss, 4)})

    train_seconds = round(time.perf_counter() - t_start, 2)

    print("Mengukur performa setelah fine-tuning...")
    after_metrics = evaluate_model(
        model, tokenizer, val_loader, val_records, device, max_src, eval_gen_count=eval_gen_count
    )
    print(f"After Fine-Tuning -> {after_metrics}")

    # Save LoRA adapter weights (~1.4 MB) + metrics report (tokenizer uses base model)
    model.save_pretrained(out_dir)

    trainable_params, total_params = model.get_nb_trainable_parameters()
    report = {
        "base_model": model_name,
        "adapter_dir": str(out_dir),
        "device": device,
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "epochs": epochs,
        "lora_r": lora_r,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100 * trainable_params / max(1, total_params), 4),
        "train_seconds": train_seconds,
        "baseline": baseline_metrics,
        "after_finetune": after_metrics,
        "step_history": step_history,
    }
    (out_dir / "training_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Fine-Tune] Adapter & metrics tersimpan di {out_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA Fine-Tuning for Summora Transformer models.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["indonlp/cendol-mt5-small-inst"],
        choices=list(MODEL_LORA_CONFIGS.keys()),
    )
    parser.add_argument("--train-path", type=Path, default=Path("scrapping/data/train_dataset.jsonl"))
    parser.add_argument("--val-path", type=Path, default=Path("scrapping/data/val_dataset.jsonl"))
    parser.add_argument("--output-root", type=Path, default=Path("models"))
    parser.add_argument("--max-train-samples", type=int, default=0, help="0 = gunakan seluruh data train.")
    parser.add_argument("--max-val-samples", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--eval-gen-count", type=int, default=6)
    args = parser.parse_args()

    summary_path = args.output_root / "finetune_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    existing: Dict[str, Dict[str, object]] = {}
    if summary_path.exists():
        try:
            for item in json.loads(summary_path.read_text(encoding="utf-8")):
                existing[str(item["base_model"])] = item
        except Exception:
            existing = {}

    for m in args.models:
        rep = finetune_single_model(
            model_name=m,
            train_path=args.train_path,
            val_path=args.val_path,
            output_root=args.output_root,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            lora_r=args.lora_r,
            eval_gen_count=args.eval_gen_count,
        )
        existing[str(rep["base_model"])] = rep
        summary_path.write_text(json.dumps(list(existing.values()), indent=2), encoding="utf-8")
    print(f"\nRingkasan seluruh fine-tuning tersimpan di {summary_path}")


if __name__ == "__main__":
    main()
