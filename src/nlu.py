"""Natural Language Understanding (NLU) module for Summora Conversational Agent."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class NLUResult:
    """Structured output produced by the NLU intent and slot parser."""

    intent: str
    confidence: float
    matched_keywords: List[str] = field(default_factory=list)
    parameters: Dict[str, object] = field(default_factory=dict)
    raw_query: str = ""


class SummoraNLU:
    """Bilingual (Indonesian & English) rule-and-scoring NLU for academic summarization."""

    INTENT_PATTERNS: Dict[str, List[Tuple[str, str]]] = {
        "BANTUAN": [
            (r"\b(halo|hai|hello|hi|pagi|siang|sore|malam)\b", "sapaan"),
            (r"\b(bantuan|help|panduan|menu|fitur|bisa apa|cara pakai)\b", "permintaan bantuan"),
        ],
        "RINGKAS_TLDR": [
            (r"\btl;?dr\b", "tldr"),
            (r"\b(singkat|pendek|ringkas sekali|intisarinya|poin|bullet|garis besar|short|brief)\b", "ringkasan singkat"),
        ],
        "TANYA_METODOLOGI": [
            (r"\b(metode|metodologi|methodology|method|pendekatan|approach)\b", "metodologi"),
            (r"\b(algoritma|algorithm|arsitektur|architecture|framework|model apa|teknik)\b", "arsitektur/algoritma"),
            (r"\b(dataset|data yang digunakan|eksperimen|experiment|propose)\b", "desain eksperimen"),
        ],
        "TANYA_TEMUAN_KESIMPULAN": [
            (r"\b(kesimpulan|conclusion|simpulan|ringkasan hasil)\b", "kesimpulan"),
            (r"\b(hasil|temuan|finding|result|performa|performance|evaluasi|akurasi|rouge)\b", "hasil & evaluasi"),
            (r"\b(kontribusi|contribution|keunggulan|dampak|impact|limitasi|kekurangan)\b", "kontribusi/dampak"),
        ],
        "RINGKAS_LENGKAP": [
            (r"\b(ringkas|ringkasan|rangkum|rangkuman|summarize|summary|ikhtisar)\b", "perintah ringkas"),
            (r"\b(lengkap|detail|mendalam|komprehensif|comprehensive|keseluruhan|full)\b", "ringkasan lengkap"),
        ],
    }

    INTENT_PRIORITY = [
        "TANYA_METODOLOGI",
        "TANYA_TEMUAN_KESIMPULAN",
        "RINGKAS_TLDR",
        "RINGKAS_LENGKAP",
        "BANTUAN",
    ]

    def parse(self, user_text: str) -> NLUResult:
        """Analyze a user utterance to classify intent and extract generation slots."""
        cleaned = (user_text or "").strip()
        text_lower = cleaned.lower()

        scores: Dict[str, int] = {}
        matched: Dict[str, List[str]] = {}

        for intent, rules in self.INTENT_PATTERNS.items():
            hits: List[str] = []
            for pattern, label in rules:
                if re.search(pattern, text_lower):
                    hits.append(label)
            if hits:
                scores[intent] = len(hits)
                matched[intent] = hits

        detected_intent = "TANYA_KONTEN_BEBAS"
        confidence = 0.65
        matched_keywords: List[str] = []

        if scores:
            best_score = max(scores.values())
            candidates = [i for i, s in scores.items() if s == best_score]
            for priority_intent in self.INTENT_PRIORITY:
                if priority_intent in candidates:
                    detected_intent = priority_intent
                    break
            matched_keywords = matched[detected_intent]
            confidence = min(0.98, 0.72 + 0.12 * best_score)
        elif "?" in cleaned or re.search(r"\b(apa|siapa|mengapa|kenapa|bagaimana|kapan|dimana|berapa|what|how|why|which)\b", text_lower):
            detected_intent = "TANYA_KONTEN_BEBAS"
            confidence = 0.80
            matched_keywords = ["pertanyaan bebas"]

        params = self._extract_slots(text_lower, detected_intent)
        return NLUResult(
            intent=detected_intent,
            confidence=round(confidence, 2),
            matched_keywords=matched_keywords,
            parameters=params,
            raw_query=cleaned,
        )

    def _extract_slots(self, text_lower: str, intent: str) -> Dict[str, object]:
        """Extract generation length, output format, and target language slots."""
        output_lang = "id"
        if re.search(r"\b(in english|bahasa inggris|english)\b", text_lower):
            output_lang = "en"
        elif re.search(r"\b(bahasa indonesia|indonesia|indo)\b", text_lower):
            output_lang = "id"
        elif re.search(r"\b(summarize|what is|explain|give me|how does|conclusion)\b", text_lower) and not re.search(
            r"\b(tolong|apa|ringkas|rangkum|jelaskan|bagaimana|buatkan)\b", text_lower
        ):
            output_lang = "en"

        if intent == "RINGKAS_TLDR" or re.search(r"\b(singkat|pendek|poin|bullet|tldr|short)\b", text_lower):
            max_new_tokens = 110
            min_length = 25
            fmt = "bullet_points"
            length_mode = "short"
        elif intent == "RINGKAS_LENGKAP" or re.search(r"\b(lengkap|detail|mendalam|komprehensif|panjang)\b", text_lower):
            max_new_tokens = 220
            min_length = 65
            fmt = "paragraph"
            length_mode = "long"
        else:
            max_new_tokens = 160
            min_length = 35
            fmt = "standard"
            length_mode = "medium"

        return {
            "max_new_tokens": max_new_tokens,
            "min_length": min_length,
            "format": fmt,
            "length_mode": length_mode,
            "output_lang": output_lang,
        }
