"""Conversational AI Agent Dialogue Manager for Summora."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .doc_loader import chunk_text_by_words, split_into_sentences
from .nlu import NLUResult, SummoraNLU
from .summarizer import SummoraTransformerEngine


@dataclass
class AgentTurnResult:
    """Complete trace of a single conversational turn through NLU -> Retrieval -> NLG."""

    user_query: str
    reply: str
    nlu: NLUResult
    retrieved_context_preview: str
    raw_generation: str
    latency_seconds: float
    prompt_used: str = ""
    model_name: str = ""
    backend_mode: str = ""


class SummoraAgent:
    """Conversational Academic Summarizer Agent combining NLU, context retrieval, and Transformer NLG."""

    METHOD_KEYWORDS = {
        "method", "methodology", "approach", "propose", "proposed", "algorithm",
        "architecture", "framework", "model", "dataset", "experiment", "training",
        "metode", "metodologi", "pendekatan", "algoritma", "arsitektur", "kerangka",
        "data", "pelatihan", "tahap", "eksperimen", "transformer", "token",
    }

    RESULT_KEYWORDS = {
        "result", "results", "show", "demonstrate", "conclude", "conclusion",
        "finding", "findings", "performance", "achieve", "accuracy", "rouge",
        "outperform", "hasil", "temuan", "kesimpulan", "membuktikan", "performa",
        "evaluasi", "skor", "akurasi", "menunjukkan", "disimpulkan",
    }

    def __init__(
        self,
        engine: SummoraTransformerEngine,
        nlu: Optional[SummoraNLU] = None,
    ) -> None:
        self.engine = engine
        self.nlu = nlu or SummoraNLU()
        self.active_document: str = ""
        self.document_title: str = "Dokumen Akademik"
        self.ground_truth_abstract: str = ""
        self.cached_full_summary: str = ""
        self.history: List[AgentTurnResult] = []

    def load_document(self, text: str, title: str = "Dokumen Akademik", reference_abstract: str = "") -> None:
        """Register a new active academic document in the agent's session state."""
        self.active_document = text.strip()
        self.document_title = title.strip() or "Dokumen Akademik"
        self.ground_truth_abstract = reference_abstract.strip()
        self.cached_full_summary = ""

    def _retrieve_relevant_context(self, query: str, boost_keywords: Optional[set] = None, max_words: int = 380) -> str:
        """Select the highest-scoring sentences from the active document via lexical overlap."""
        sentences = split_into_sentences(self.active_document)
        if not sentences:
            return " ".join(self.active_document.split()[:max_words])

        query_tokens = set(re.findall(r"[a-zA-Z0-9]+", query.lower()))
        target_terms = query_tokens | (boost_keywords or set())

        scored = []
        for idx, sent in enumerate(sentences):
            sent_tokens = set(re.findall(r"[a-zA-Z0-9]+", sent.lower()))
            overlap = len(sent_tokens & target_terms)
            # Slight position prior so abstract/intro sentences still carry baseline relevance
            score = overlap + (0.15 if idx < 5 else 0.0)
            scored.append((score, idx, sent))

        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen: List[tuple[int, str]] = []
        word_budget = 0
        for score, idx, sent in scored:
            w = len(sent.split())
            if word_budget + w > max_words and chosen:
                continue
            chosen.append((idx, sent))
            word_budget += w
            if word_budget >= max_words:
                break

        # Restore original document reading order
        chosen.sort(key=lambda item: item[0])
        return " ".join(sent for _, sent in chosen)

    def _summarize_document_chunks(self, output_lang: str, max_new_tokens: int, min_length: int) -> tuple[str, str]:
        """Summarize up to the first 2 key chunks so long papers remain coherent and fast."""
        chunks = chunk_text_by_words(self.active_document, max_words=380, overlap_words=40)
        selected_chunks = chunks[:2]
        chunk_summaries: List[str] = []
        last_prompt = ""

        for ch in selected_chunks:
            prompt = self.engine.build_prompt("summary", ch, output_lang=output_lang)
            last_prompt = prompt
            summary_piece = self.engine.generate_text(
                prompt,
                max_new_tokens=max_new_tokens if len(selected_chunks) == 1 else max(90, max_new_tokens // 2 + 30),
                min_length=min_length if len(selected_chunks) == 1 else max(25, min_length // 2),
            )
            chunk_summaries.append(summary_piece)

        # Deduplicate repeated sentences caused by overlapping chunks
        seen: set[str] = set()
        unique_sentences: List[str] = []
        for piece in chunk_summaries:
            for sent in re.split(r"(?<=[.!?])\s+", piece.strip()):
                norm = sent.strip()
                if norm and norm.lower() not in seen:
                    seen.add(norm.lower())
                    unique_sentences.append(norm)

        combined = " ".join(unique_sentences).strip()
        return combined, last_prompt

    def respond(self, user_query: str) -> AgentTurnResult:
        """Process a user message through NLU, context selection, Transformer NLG, and formatting."""
        start_time = time.perf_counter()
        nlu_res = self.nlu.parse(user_query)
        intent = nlu_res.intent
        params = nlu_res.parameters
        output_lang = str(params.get("output_lang", "id"))
        max_new_tokens = int(params.get("max_new_tokens", 160))
        min_length = int(params.get("min_length", 35))

        if intent == "BANTUAN":
            reply = (
                "Halo! Saya **Summora**, Conversational AI Agent Peringkas Dokumen Akademik berbasis "
                f"`{self.engine.model_name}`.\n\n"
                "Anda dapat berinteraksi dengan saya menggunakan perintah seperti:\n"
                "- **\"Tolong buatkan ringkasan lengkap dari paper ini\"**\n"
                "- **\"Berikan versi TL;DR poin-poin singkatnya\"**\n"
                "- **\"Metodologi atau algoritma apa yang digunakan?\"**\n"
                "- **\"Apa hasil evaluasi dan kesimpulan penelitiannya?\"**\n"
                "- Atau ajukan **pertanyaan spesifik bebas** mengenai isi dokumen."
            )
            result = AgentTurnResult(
                user_query=user_query,
                reply=reply,
                nlu=nlu_res,
                retrieved_context_preview="- (Greeting / Help Intent, tidak memerlukan konteks dokumen)",
                raw_generation=reply,
                latency_seconds=round(time.perf_counter() - start_time, 3),
                model_name=self.engine.model_name,
                backend_mode=self.engine.backend_mode,
            )
            self.history.append(result)
            return result

        if not self.active_document:
            reply = (
                "Belum ada dokumen akademik yang dimuat. Silakan pilih **Contoh Paper Dataset** di sidebar, "
                "unggah file **PDF/TXT**, atau tempelkan teks artikel ilmiah terlebih dahulu."
            )
            result = AgentTurnResult(
                user_query=user_query,
                reply=reply,
                nlu=nlu_res,
                retrieved_context_preview="- (Belum ada dokumen aktif)",
                raw_generation="",
                latency_seconds=round(time.perf_counter() - start_time, 3),
                model_name=self.engine.model_name,
                backend_mode=self.engine.backend_mode,
            )
            self.history.append(result)
            return result

        context_preview = ""
        prompt_used = ""
        raw_gen = ""

        if intent == "RINGKAS_TLDR":
            context_preview = " ".join(self.active_document.split()[:380])
            prompt_used = self.engine.build_prompt("tldr", context_preview, output_lang=output_lang)
            raw_gen = self.engine.generate_text(prompt_used, max_new_tokens=max_new_tokens, min_length=min_length)
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw_gen) if s.strip()]
            if len(sentences) <= 1 and ";" in raw_gen:
                sentences = [s.strip() for s in raw_gen.split(";") if s.strip()]
            bullets = "\n".join(f"- {s if s.endswith('.') else s + '.'}" for s in sentences)
            reply = f"**TL;DR — Poin Intisari ({self.document_title})**\n\n{bullets}"

        elif intent == "RINGKAS_LENGKAP":
            raw_gen, prompt_used = self._summarize_document_chunks(
                output_lang=output_lang,
                max_new_tokens=max_new_tokens,
                min_length=min_length,
            )
            context_preview = " ".join(self.active_document.split()[:380])
            self.cached_full_summary = raw_gen
            reply = f"**Ringkasan Komprehensif — {self.document_title}**\n\n{raw_gen}"

        elif intent == "TANYA_METODOLOGI":
            context_preview = self._retrieve_relevant_context(user_query, boost_keywords=self.METHOD_KEYWORDS)
            prompt_used = self.engine.build_prompt("methodology", context_preview, output_lang=output_lang)
            raw_gen = self.engine.generate_text(prompt_used, max_new_tokens=max_new_tokens, min_length=min_length)
            reply = f"**Intisari Metodologi & Pendekatan**\n\n{raw_gen}"

        elif intent == "TANYA_TEMUAN_KESIMPULAN":
            context_preview = self._retrieve_relevant_context(user_query, boost_keywords=self.RESULT_KEYWORDS)
            prompt_used = self.engine.build_prompt("results", context_preview, output_lang=output_lang)
            raw_gen = self.engine.generate_text(prompt_used, max_new_tokens=max_new_tokens, min_length=min_length)
            reply = f"**Temuan Utama & Kesimpulan**\n\n{raw_gen}"

        else:  # TANYA_KONTEN_BEBAS
            context_preview = self._retrieve_relevant_context(user_query)
            prompt_used = self.engine.build_prompt(
                "qa", context_preview, output_lang=output_lang, question=user_query
            )
            raw_gen = self.engine.generate_text(prompt_used, max_new_tokens=max_new_tokens, min_length=20)
            reply = f"**Jawaban Berdasarkan Dokumen ({self.document_title})**\n\n{raw_gen}"

        result = AgentTurnResult(
            user_query=user_query,
            reply=reply,
            nlu=nlu_res,
            retrieved_context_preview=context_preview[:420] + ("..." if len(context_preview) > 420 else ""),
            raw_generation=raw_gen,
            latency_seconds=round(time.perf_counter() - start_time, 3),
            prompt_used=prompt_used,
            model_name=self.engine.model_name,
            backend_mode=self.engine.backend_mode,
        )
        self.history.append(result)
        return result
