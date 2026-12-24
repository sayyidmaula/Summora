"""Scraper for Indonesian academic papers using the OpenAlex open academic API."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests

OPENALEX_URL = "https://api.openalex.org/works"


def reconstruct_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    """Reconstruct plain-text abstract from OpenAlex inverted index representation."""
    if not inverted_index:
        return ""
    max_pos = max((pos for positions in inverted_index.values() for pos in positions), default=-1)
    if max_pos < 0:
        return ""
    words = [""] * (max_pos + 1)
    for token, positions in inverted_index.items():
        for pos in positions:
            if 0 <= pos <= max_pos:
                words[pos] = token
    return " ".join(w for w in words if w).strip()


def scrape_openalex_indonesian(
    target_count: int = 1000,
    per_page: int = 200,
    output_path: Path = Path("scrapping/data/openalex_indonesian.jsonl"),
) -> int:
    """Fetch Indonesian academic works with abstracts via OpenAlex page pagination across years."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    collected: List[Dict[str, str]] = []
    seen_ids = set()
    session = requests.Session()
    session.headers.update({"User-Agent": "SummoraNLPResearch/1.0 (mailto:smaularafsanjani@gmail.com)"})

    years = [2025, 2024, 2023, 2022, 2021, 2020, 2019]
    for year in years:
        if len(collected) >= target_count:
            break
        for page in range(1, 6):
            if len(collected) >= target_count:
                break
            params = {
                "filter": f"language:id,has_abstract:true,type:article,publication_year:{year}",
                "per-page": min(per_page, 200),
                "page": page,
                "select": "id,doi,title,publication_year,primary_location,abstract_inverted_index,concepts",
            }
            resp = session.get(OPENALEX_URL, params=params, timeout=30)
            if resp.status_code in (401, 403, 429):
                print(f"[OpenAlex-ID] Stop year={year} page={page} status={resp.status_code}")
                break
            resp.raise_for_status()
            payload = resp.json()

            results = payload.get("results", [])
            if not results:
                break

            for item in results:
                oid = item.get("id", "")
                if oid in seen_ids:
                    continue
                seen_ids.add(oid)
                title = (item.get("title") or "").strip()
                abstract = reconstruct_abstract(item.get("abstract_inverted_index"))
                if not title or len(abstract.split()) < 45:
                    continue

                loc = item.get("primary_location") or {}
                source = (loc.get("source") or {}).get("display_name") or "OpenAlex Indonesian Journal"
                topics = [c.get("display_name") for c in (item.get("concepts") or [])[:4] if c.get("display_name")]

                collected.append(
                    {
                        "id": oid,
                        "doi": item.get("doi") or "",
                        "title": title,
                        "year": str(item.get("publication_year") or ""),
                        "venue": source,
                        "topics": ", ".join(topics),
                        "language": "id",
                        "abstract": abstract,
                    }
                )
                if len(collected) >= target_count:
                    break

            print(f"[OpenAlex-ID] year={year} page={page} | Terkumpul: {len(collected)}/{target_count} artikel...")
            time.sleep(0.25)

    with output_path.open("w", encoding="utf-8") as f:
        for row in collected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[OpenAlex-ID] Selesai! {len(collected)} artikel disimpan ke {output_path}")
    return len(collected)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape Indonesian academic abstracts from OpenAlex API.")
    parser.add_argument("--count", type=int, default=1000, help="Jumlah target artikel bahasa Indonesia.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("scrapping/data/openalex_indonesian.jsonl"),
        help="Lokasi output JSONL.",
    )
    args = parser.parse_args()
    scrape_openalex_indonesian(target_count=args.count, output_path=args.output)


if __name__ == "__main__":
    main()
