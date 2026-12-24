"""Combine scraped OpenAlex (ID), arXiv (EN), and local CSV into unified train/val JSONL datasets."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path
from typing import Dict, List

csv.field_size_limit(10_000_000)


def clean_text(text: str) -> str:
    text = re.sub(r"@x(?:cite|math\d*|ref)", "", text or "")
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_first_sentences_target(abstract: str) -> tuple[str, str]:
    """Create a (source, concise_summary) pair from an abstract when full-text is unavailable."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", abstract) if len(s.strip()) > 15]
    if len(sentences) >= 3:
        # Use full abstract as input and first 2 + last sentence as concise academic summary target
        target = " ".join([sentences[0], sentences[-1]])
        return abstract, target
    return abstract, abstract


def load_jsonl(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_corpus(
    openalex_path: Path,
    arxiv_path: Path,
    csv_path: Path,
    output_dir: Path,
    max_csv_rows: int = 2500,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, int]:
    """Build instruction-tuned seq2seq training/validation JSONL splits."""
    output_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, str]] = []

    # 1. Indonesian academic articles from OpenAlex
    for row in load_jsonl(openalex_path):
        abstract = clean_text(row.get("abstract", ""))
        title = clean_text(row.get("title", ""))
        if len(abstract.split()) < 45 or not title:
            continue
        src_text, concise = split_first_sentences_target(abstract)
        records.append(
            {
                "source_dataset": "openalex_id",
                "language": "id",
                "instruction": (
                    f"Jelaskan inti penelitian dan buatlah judul serta ringkasan singkat untuk abstrak artikel ilmiah "
                    f"({row.get('venue', 'Jurnal Indonesia')}) berikut:\n\n{src_text}\n\nRingkasan:"
                ),
                "target": f"{title}. {concise}",
            }
        )

    # 2. Fresh English academic papers from arXiv API
    for row in load_jsonl(arxiv_path):
        abstract = clean_text(row.get("abstract", ""))
        title = clean_text(row.get("title", ""))
        if len(abstract.split()) < 40 or not title:
            continue
        src_text, concise = split_first_sentences_target(abstract)
        records.append(
            {
                "source_dataset": "arxiv_api",
                "language": "en",
                "instruction": (
                    f"Explain the core contribution and summarize this {row.get('category', 'CS')} research abstract:\n\n"
                    f"{src_text}\n\nSummary:"
                ),
                "target": f"{title}. {concise}",
            }
        )

    # 3. Full-paper -> Abstract pairs from existing local arXiv CSV
    if csv_path.exists() and max_csv_rows > 0:
        with csv_path.open("r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                if idx >= max_csv_rows:
                    break
                doc = clean_text(row.get("dokumen", ""))
                ref = clean_text(row.get("ringkasan", ""))
                if len(doc.split()) < 80 or len(ref.split()) < 20:
                    continue
                # Keep first ~420 words of the paper body to match mT5-small 512-token window cleanly
                doc_excerpt = " ".join(doc.split()[:420])
                ref_excerpt = " ".join(ref.split()[:140])
                records.append(
                    {
                        "source_dataset": "arxiv_fulltext_csv",
                        "language": "en",
                        "instruction": (
                            "Explain the core objective, proposed method, and main conclusion of this academic document:\n\n"
                            f"{doc_excerpt}\n\nSummary:"
                        ),
                        "target": ref_excerpt,
                    }
                )

    random.Random(seed).shuffle(records)
    val_size = max(1, int(len(records) * val_ratio))
    val_records = records[:val_size]
    train_records = records[val_size:]

    train_path = output_dir / "train_dataset.jsonl"
    val_path = output_dir / "val_dataset.jsonl"

    for p, subset in [(train_path, train_records), (val_path, val_records)]:
        with p.open("w", encoding="utf-8") as f:
            for item in subset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    stats = {
        "total": len(records),
        "train": len(train_records),
        "val": len(val_records),
        "id_count": sum(1 for r in records if r["language"] == "id"),
        "en_count": sum(1 for r in records if r["language"] == "en"),
    }
    stats_path = output_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[Corpus Builder] Selesai! Stats: {stats}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge scraped datasets into train/val JSONL splits.")
    parser.add_argument("--openalex", type=Path, default=Path("scrapping/data/openalex_indonesian.jsonl"))
    parser.add_argument("--arxiv", type=Path, default=Path("scrapping/data/arxiv_scraped.jsonl"))
    parser.add_argument("--csv", type=Path, default=Path("dataset_akademik_asli.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("scrapping/data"))
    parser.add_argument("--max-csv-rows", type=int, default=2500)
    args = parser.parse_args()
    build_corpus(args.openalex, args.arxiv, args.csv, args.output_dir, max_csv_rows=args.max_csv_rows)


if __name__ == "__main__":
    main()
