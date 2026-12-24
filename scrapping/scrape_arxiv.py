"""Scraper for computer science & NLP academic papers via the official arXiv Atom API."""

from __future__ import annotations

import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List

import requests

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


def clean_whitespace(text: str) -> str:
    """Normalize newlines and spaces in scraped arXiv text."""
    return re.sub(r"\s+", " ", (text or "")).strip()


def scrape_arxiv_papers(
    categories: List[str],
    per_category: int = 200,
    output_path: Path = Path("scrapping/data/arxiv_scraped.jsonl"),
) -> int:
    """Fetch academic paper titles and abstracts across arXiv categories."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seen_ids = set()
    collected: List[Dict[str, str]] = []

    session = requests.Session()
    session.headers.update({"User-Agent": "SummoraNLPResearch/1.0"})

    for cat in categories:
        start = 0
        cat_count = 0
        batch_size = 100

        while cat_count < per_category:
            params = {
                "search_query": f"cat:{cat}",
                "start": start,
                "max_results": min(batch_size, per_category - cat_count),
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
            resp = session.get(ARXIV_API_URL, params=params, timeout=30)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            entries = root.findall("atom:entry", ATOM_NS)
            if not entries:
                break

            for entry in entries:
                arxiv_id = clean_whitespace(entry.findtext("atom:id", default="", namespaces=ATOM_NS))
                if arxiv_id in seen_ids:
                    continue
                seen_ids.add(arxiv_id)

                title = clean_whitespace(entry.findtext("atom:title", default="", namespaces=ATOM_NS))
                abstract = clean_whitespace(entry.findtext("atom:summary", default="", namespaces=ATOM_NS))
                published = clean_whitespace(entry.findtext("atom:published", default="", namespaces=ATOM_NS))[:10]
                authors = [
                    clean_whitespace(a.findtext("atom:name", default="", namespaces=ATOM_NS))
                    for a in entry.findall("atom:author", ATOM_NS)
                ]

                if not title or len(abstract.split()) < 40:
                    continue

                collected.append(
                    {
                        "id": arxiv_id,
                        "title": title,
                        "authors": ", ".join(authors[:5]),
                        "category": cat,
                        "published": published,
                        "language": "en",
                        "abstract": abstract,
                    }
                )
                cat_count += 1

            start += len(entries)
            print(f"[arXiv:{cat}] Terkumpul: {cat_count}/{per_category} (Total: {len(collected)})")
            time.sleep(1.0)  # Respect arXiv API rate limit

    with output_path.open("w", encoding="utf-8") as f:
        for row in collected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[arXiv] Selesai! {len(collected)} paper disimpan ke {output_path}")
    return len(collected)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape recent academic papers from arXiv API.")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["cs.CL", "cs.LG", "cs.AI", "stat.ML"],
        help="Kategori arXiv yang diambil.",
    )
    parser.add_argument("--per-category", type=int, default=200, help="Jumlah paper per kategori.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("scrapping/data/arxiv_scraped.jsonl"),
        help="Lokasi output JSONL.",
    )
    args = parser.parse_args()
    scrape_arxiv_papers(categories=args.categories, per_category=args.per_category, output_path=args.output)


if __name__ == "__main__":
    main()
