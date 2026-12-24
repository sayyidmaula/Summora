"""Transformer NLG, Tokenization Inspector, and ROUGE Evaluation engine for Summora."""

from __future__ import annotations

import gc
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from rouge_score import rouge_scorer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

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


def load_finetune_reports(summary_path: Path = Path("models/finetune_summary.json")) -> List[Dict[str, Any]]:
    """Load saved LoRA fine-tuning metrics reports if available."""
    if not summary_path.exists():
        return []
    try:
        return json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return []


class SummoraTransformerEngine:
    """Wrapper around Hugging Face Seq2Seq Transformers (Cendol mT5-small & DistilBART)."""

    def __init__(self, model_name: str = "indonlp/cendol-mt5-small-inst", use_lora: bool = True) -> None:
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Model tidak didukung: {model_name}")
        self.model_name = model_name
        self.meta = SUPPORTED_MODELS[model_name]
        self.use_lora = use_lora
        self.active_adapter: Optional[str] = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer: Optional[Any] = None
        self.model: Optional[Any] = None

    def load_tokenizer(self) -> Any:
        """Load and cache the Hugging Face tokenizer, preferring local cache first."""
        if self.tokenizer is None:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            except OSError:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        return self.tokenizer

    def load_model(self) -> Any:
        """Load both tokenizer and Seq2Seq Transformer model efficiently."""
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
        tok = self.load_tokenizer()
        encoded = tok(
            text,
            truncation=True,
            max_length=max_tokens,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"][0].tolist()
        attention_mask = encoded["attention_mask"][0].tolist()
        tokens = tok.convert_ids_to_tokens(input_ids)

        is_sentencepiece = "mT5" in self.meta["family"]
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

        words_count = max(1, len(text.split()))
        return {
            "model_name": self.model_name,
            "tokenizer_algo": self.meta["tokenizer_algo"],
            "vocab_size": tok.vocab_size,
            "total_tokens": len(tokens),
            "word_count": words_count,
            "fertility_ratio": round(len(tokens) / words_count, 2),
            "rows": rows,
            "decoded": tok.decode(input_ids, skip_special_tokens=True),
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

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 160,
        min_length: int = 30,
        num_beams: int = 2,
    ) -> str:
        """Run Seq2Seq Transformer autoregressive beam-search decoding."""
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
