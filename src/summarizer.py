"""Transformer NLG, Tokenization Inspector, and ROUGE Evaluation engine for Summora."""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from rouge_score import rouge_scorer

SUPPORTED_MODELS: Dict[str, Dict[str, str]] = {
    "indonlp/cendol-mt5-small-inst": {
        "label": "Cendol mT5-small Instruct (Recommended)",
        "family": "mT5 (Multilingual T5) - IndoNLP",
        "params": "~300M Parameter",
        "tokenizer_algo": "SentencePiece (Unigram, Vocab 250.100)",
        "paper": "Cahyawijaya et al. (ACL 2024) - Cendol: Open Instruction-tuned Generative LLMs for Indonesian Languages",
        "hf_url": "https://huggingface.co/indonlp/cendol-mt5-small-inst",
        "prompt_style": "instruct",
        "adapter_dir": "models/cendol-mt5-small-inst-lora",
    },
    "indonlp/cendol-mt5-small-chat": {
        "label": "Cendol mT5-small Chat",
        "family": "mT5 (Multilingual T5) - IndoNLP",
        "params": "~300M Parameter",
        "tokenizer_algo": "SentencePiece (Unigram, Vocab 250.100)",
        "paper": "Cahyawijaya et al. (ACL 2024) - Cendol: Open Instruction-tuned Generative LLMs for Indonesian Languages",
        "hf_url": "https://huggingface.co/indonlp/cendol-mt5-small-chat",
        "prompt_style": "instruct",
        "adapter_dir": "models/cendol-mt5-small-chat-lora",
    },
    "facebook/bart-large-cnn": {
        "label": "BART Large CNN (English Academic Baseline)",
        "family": "BART Seq2Seq Transformer",
        "params": "~406M Parameter",
        "tokenizer_algo": "Byte-Level BPE (Vocab 50.265)",
        "paper": "Lewis et al. (ACL 2020) - BART: Denoising Seq2Seq Pre-training",
        "hf_url": "https://huggingface.co/facebook/bart-large-cnn",
        "prompt_style": "raw",
        "adapter_dir": "models/bart-large-cnn-lora",
    },
}

STOPWORDS_LITE = {
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dengan", "ini", "itu",
    "adalah", "sebagai", "dalam", "atau", "juga", "oleh", "bahwa", "akan", "tidak",
    "bisa", "dapat", "telah", "saat", "secara", "lebih", "serta", "the", "and",
    "of", "to", "in", "a", "is", "that", "for", "on", "as", "with", "by", "this",
    "are", "from", "at", "be", "or", "an", "which", "we", "our", "these", "their",
}


def get_available_ram_gb() -> float:
    """Return total system RAM in GB (used to detect low-RAM cloud tiers)."""
    try:
        import psutil

        return round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except Exception:
        return 8.0


def is_low_memory_environment(threshold_gb: float = 3.5) -> bool:
    """Detect memory-constrained hosts such as Streamlit Community Cloud free tier (~1 GB)."""
    if os.environ.get("SUMMORA_FORCE_LOCAL", "").strip() == "1":
        return False
    if os.environ.get("SUMMORA_CLOUD_MODE", "").strip() == "1":
        return True
    return get_available_ram_gb() < threshold_gb


def get_hf_token() -> Optional[str]:
    """Read optional Hugging Face token from environment for Inference API mode."""
    token = os.environ.get("HF_TOKEN", "").strip()
    return token or None


def load_finetune_reports(summary_path: Path = Path("models/finetune_summary.json")) -> List[Dict[str, Any]]:
    """Load saved LoRA fine-tuning metrics reports if available."""
    if not summary_path.exists():
        return []
    try:
        return json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return []


def extractive_fallback_summary(text: str, max_sentences: int = 3) -> str:
    """Low-memory extractive summarizer (term-frequency + position scoring) for cloud free tier."""
    # Extract document body if wrapped in an instruction prompt
    body = text
    if "\n\n" in text:
        parts = [p.strip() for p in text.split("\n\n") if p.strip()]
        if len(parts) >= 2:
            candidates = [p for p in parts if not p.endswith(":")]
            if candidates:
                body = max(candidates, key=len)

    raw_sentences = re.split(r"(?<=[.!?])\s+", body.strip())
    sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 20]
    if not sentences:
        return body[:450].strip()
    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    tokens_all = [
        t for t in re.findall(r"[a-zA-Z0-9]+", body.lower())
        if len(t) > 2 and t not in STOPWORDS_LITE
    ]
    freq = Counter(tokens_all)
    if not freq:
        return " ".join(sentences[:max_sentences])

    scored = []
    for idx, sent in enumerate(sentences):
        stoks = [
            t for t in re.findall(r"[a-zA-Z0-9]+", sent.lower())
            if len(t) > 2 and t not in STOPWORDS_LITE
        ]
        if not stoks:
            continue
        tf_score = sum(freq[t] for t in set(stoks)) / (len(stoks) ** 0.5)
        pos_bonus = 1.25 if idx == 0 else (1.1 if idx == len(sentences) - 1 else 1.0)
        scored.append((tf_score * pos_bonus, idx, sent))

    top = sorted(scored, key=lambda item: -item[0])[:max_sentences]
    top.sort(key=lambda item: item[1])
    return " ".join(s for _, _, s in top)


class SummoraTransformerEngine:
    """Wrapper around Hugging Face Seq2Seq Transformers with low-RAM cloud safeguards."""

    def __init__(
        self,
        model_name: str = "indonlp/cendol-mt5-small-inst",
        use_lora: bool = True,
        hf_token: Optional[str] = None,
        cloud_safe_mode: Optional[bool] = None,
    ) -> None:
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Model tidak didukung: {model_name}")
        self.model_name = model_name
        self.meta = SUPPORTED_MODELS[model_name]
        self.use_lora = use_lora
        self.hf_token = hf_token or get_hf_token()
        self.cloud_safe_mode = is_low_memory_environment() if cloud_safe_mode is None else cloud_safe_mode
        self.active_adapter: Optional[str] = None
        self.backend_mode: str = self._resolve_backend_mode()
        self.device: str = "cpu"
        self.tokenizer: Optional[Any] = None
        self.model: Optional[Any] = None

    def _resolve_backend_mode(self) -> str:
        if self.cloud_safe_mode:
            return "hf_inference_api" if self.hf_token else "cloud_extractive"
        return "local_pytorch"

    def load_tokenizer(self) -> Any:
        """Lazy-load and cache the Hugging Face tokenizer (preferring local cache first)."""
        if self.tokenizer is None:
            from transformers import AutoTokenizer

            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            except OSError:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        return self.tokenizer

    def load_model(self) -> Any:
        """Lazy-load PyTorch Seq2Seq model only when running in local_pytorch mode."""
        if self.cloud_safe_mode:
            raise RuntimeError("Model PyTorch lokal dinonaktifkan pada mode hemat RAM cloud.")

        import torch
        from transformers import AutoModelForSeq2SeqLM

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.load_tokenizer()
        if self.model is None:
            load_kwargs: Dict[str, Any] = {}
            if importlib.util.find_spec("accelerate") is not None:
                load_kwargs["low_cpu_mem_usage"] = True
            if self.device == "cuda":
                load_kwargs["torch_dtype"] = torch.float16
            try:
                base_model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name, local_files_only=True, **load_kwargs
                )
            except OSError:
                base_model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, **load_kwargs)

            adapter_path = Path(self.meta.get("adapter_dir", ""))
            if (
                self.use_lora
                and (adapter_path / "adapter_config.json").exists()
                and importlib.util.find_spec("peft") is not None
            ):
                from peft import PeftModel

                self.model = PeftModel.from_pretrained(base_model, str(adapter_path))
                self.active_adapter = str(adapter_path)
            else:
                self.model = base_model
                self.active_adapter = None

            self.model.to(self.device)
            self.model.eval()
            gc.collect()
        return self.model

    def inspect_tokenization(self, text: str, max_tokens: int = 128) -> Dict[str, Any]:
        """Tokenize text and return detailed subword token mapping for inspection."""
        is_sentencepiece = "mT5" in self.meta["family"]
        words_count = max(1, len(text.split()))

        try:
            tok = self.load_tokenizer()
            encoded = tok(
                text,
                truncation=True,
                max_length=max_tokens,
            )
            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]
            tokens = tok.convert_ids_to_tokens(input_ids)
            vocab_size = tok.vocab_size
            decoded = tok.decode(input_ids, skip_special_tokens=True)
        except Exception:
            # Lightweight fallback visualization if tokenizer files cannot be loaded
            tokens = [f"▁{w}" if is_sentencepiece else f"Ġ{w}" for w in text.split()[:max_tokens]] + ["</s>"]
            input_ids = [100 + i for i in range(len(tokens) - 1)] + [1]
            attention_mask = [1] * len(tokens)
            vocab_size = 250100 if is_sentencepiece else 50265
            decoded = text

        rows: List[Dict[str, Any]] = []
        for idx, (tid, tstr, mask) in enumerate(zip(input_ids, tokens, attention_mask)):
            if tstr in ("</s>", "<s>", "<pad>", "<unk>"):
                note = f"Special Token ({tstr})"
            elif is_sentencepiece:
                note = "Awal kata (spasi '▁')" if tstr.startswith("▁") else "Subword lanjutan"
            else:
                note = "Awal kata (spasi 'Ġ')" if tstr.startswith("Ġ") else "Subword lanjutan"

            rows.append(
                {
                    "Index": idx,
                    "Token ID": tid,
                    "Subword Token": tstr,
                    "Attention Mask": mask,
                    "Keterangan": note,
                }
            )

        return {
            "model_name": self.model_name,
            "tokenizer_algo": self.meta["tokenizer_algo"],
            "vocab_size": vocab_size,
            "total_tokens": len(tokens),
            "word_count": words_count,
            "fertility_ratio": round(len(tokens) / words_count, 2),
            "rows": rows,
            "decoded": decoded,
        }

    def build_prompt(self, task_mode: str, context: str, output_lang: str = "id", question: str = "") -> str:
        """Build an instruction prompt suited for Cendol mT5-small or raw text for BART."""
        if self.meta["prompt_style"] == "raw":
            return context

        if task_mode == "tldr":
            if output_lang == "en":
                return f"What are the 3 key takeaways from this academic document?\n\n{context}\n\nKey Points:"
            return f"Sebutkan poin-poin inti utama dari dokumen akademik berikut secara singkat:\n\n{context}\n\nPoin Utama:"

        if task_mode == "qa":
            if output_lang == "en":
                return (
                    f"Answer the following question based on the academic document excerpt.\n\n"
                    f"Document:\n{context}\n\nQuestion: {question}\nAnswer:"
                )
            return (
                f"Berdasarkan kutipan dokumen akademik berikut, jawablah pertanyaan secara jelas dan akurat.\n\n"
                f"Dokumen:\n{context}\n\nPertanyaan: {question}\nJawaban:"
            )

        if task_mode == "methodology":
            if output_lang == "en":
                return f"What methodology, algorithm, and research approach are proposed in this excerpt?\n\n{context}\n\nMethodology:"
            return f"Apa metodologi, algoritma, dan pendekatan penelitian yang diusulkan pada teks berikut?\n\n{context}\n\nMetodologi:"

        if task_mode == "results":
            if output_lang == "en":
                return f"What are the main findings, evaluation results, and conclusions in this excerpt?\n\n{context}\n\nConclusion:"
            return f"Apa temuan utama, hasil evaluasi, dan kesimpulan pada teks akademik berikut?\n\n{context}\n\nKesimpulan:"

        if output_lang == "en":
            return f"Explain the core objective, proposed method, and main conclusion of this academic document:\n\n{context}\n\nSummary:"
        return f"Jelaskan inti penelitian, metode yang diusulkan, dan kesimpulan utama dari dokumen akademik berikut:\n\n{context}\n\nRingkasan:"

    def _generate_via_hf_api(self, prompt: str, max_new_tokens: int) -> Optional[str]:
        """Run remote inference on Hugging Face Inference API to keep local RAM tiny."""
        if not self.hf_token:
            return None
        url = f"https://api-inference.huggingface.co/models/{self.model_name}"
        headers = {"Authorization": f"Bearer {self.hf_token}"}
        payload = {
            "inputs": prompt,
            "parameters": {"max_new_tokens": max_new_tokens, "do_sample": False},
            "options": {"wait_for_model": True},
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=45)
            if not resp.ok:
                return None
            data = resp.json()
            if isinstance(data, list) and data:
                first = data[0]
                if isinstance(first, dict):
                    return str(first.get("generated_text") or first.get("summary_text") or "").strip() or None
        except Exception:
            return None
        return None

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 160,
        min_length: int = 30,
        num_beams: int = 2,
    ) -> str:
        """Run Seq2Seq Transformer generation locally, via HF API, or safe extractive fallback."""
        if self.cloud_safe_mode:
            remote = self._generate_via_hf_api(prompt, max_new_tokens=max_new_tokens)
            if remote:
                self.backend_mode = "hf_inference_api"
                return remote
            self.backend_mode = "cloud_extractive"
            target_sentences = 2 if max_new_tokens <= 120 else 3
            return extractive_fallback_summary(prompt, max_sentences=target_sentences)

        import torch

        model = self.load_model()
        tok = self.load_tokenizer()

        max_input_len = 512 if "mT5" in self.meta["family"] else 1024
        inputs = tok(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_len,
        ).to(self.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                min_length=min_length,
                num_beams=num_beams,
                no_repeat_ngram_size=3,
                repetition_penalty=1.25,
                length_penalty=1.2,
                early_stopping=num_beams > 1,
                do_sample=False,
            )

        self.backend_mode = "local_pytorch"
        return tok.decode(output_ids[0], skip_special_tokens=True).strip()

    @staticmethod
    def compute_rouge(prediction: str, reference: str) -> Dict[str, float]:
        """Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 scores in percentage (0-100)."""
        if not prediction.strip() or not reference.strip():
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = scorer.score(reference, prediction)
        return {
            "rouge1": round(scores["rouge1"].fmeasure * 100, 2),
            "rouge2": round(scores["rouge2"].fmeasure * 100, 2),
            "rougeL": round(scores["rougeL"].fmeasure * 100, 2),
        }
