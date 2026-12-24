"""Unit tests for Summora NLU, document loader, and agent context retrieval."""

import json
import os
import unittest
from pathlib import Path
from unittest import mock

from src.agent import SummoraAgent
from src.doc_loader import chunk_text_by_words, clean_academic_text, get_document_stats
from src.nlu import SummoraNLU
from src.summarizer import (
    SUPPORTED_MODELS,
    SummoraTransformerEngine,
    extractive_fallback_summary,
    get_available_ram_gb,
    is_low_memory_environment,
    load_finetune_reports,
)


class DummyEngine(SummoraTransformerEngine):
    """Lightweight stub engine so NLU + Agent routing can be tested without model download."""

    def __init__(self) -> None:
        super().__init__(model_name="indonlp/cendol-mt5-small-inst")

    def generate_text(self, prompt: str, max_new_tokens: int = 160, min_length: int = 30, num_beams: int = 2) -> str:
        return "Ringkasan simulasi untuk verifikasi alur agent NLU dan NLG."


class TestSummoraCore(unittest.TestCase):
    def setUp(self) -> None:
        self.nlu = SummoraNLU()

    def test_nlu_intents(self) -> None:
        self.assertEqual(self.nlu.parse("Halo, kamu bisa apa?").intent, "BANTUAN")
        self.assertEqual(self.nlu.parse("Tolong buatkan ringkasan lengkap paper ini").intent, "RINGKAS_LENGKAP")
        self.assertEqual(self.nlu.parse("Minta TLDR poin singkatnya").intent, "RINGKAS_TLDR")
        self.assertEqual(self.nlu.parse("Metodologi dan algoritma apa yang dipakai?").intent, "TANYA_METODOLOGI")
        self.assertEqual(self.nlu.parse("Apa kesimpulan dan hasil penelitiannya?").intent, "TANYA_TEMUAN_KESIMPULAN")
        self.assertEqual(self.nlu.parse("Siapa target pengguna yang dibahas dalam penelitian tersebut?").intent, "TANYA_KONTEN_BEBAS")

    def test_nlu_language_slot(self) -> None:
        res_en = self.nlu.parse("Summarize this paper in English")
        self.assertEqual(res_en.parameters["output_lang"], "en")
        res_id = self.nlu.parse("Tolong ringkas artikel ini")
        self.assertEqual(res_id.parameters["output_lang"], "id")

    def test_doc_loader_cleaning_and_chunking(self) -> None:
        dirty = "Additive models @xcite show strong @xmath0 performance ."
        cleaned = clean_academic_text(dirty)
        self.assertNotIn("@xcite", cleaned)
        self.assertNotIn("@xmath0", cleaned)
        self.assertTrue(cleaned.endswith("performance."))

        long_text = " ".join(["token"] * 900)
        chunks = chunk_text_by_words(long_text, max_words=380, overlap_words=40)
        self.assertGreaterEqual(len(chunks), 3)

        stats = get_document_stats(long_text)
        self.assertEqual(stats["words"], 900)

    def test_agent_flow_with_sample_papers(self) -> None:
        sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_papers.json"
        samples = json.loads(sample_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(samples), 3)

        agent = SummoraAgent(engine=DummyEngine(), nlu=self.nlu)
        agent.load_document(samples[0]["document"], title=samples[0]["title"], reference_abstract=samples[0]["reference_abstract"])

        turn = agent.respond("Tolong buatkan ringkasan lengkap")
        self.assertEqual(turn.nlu.intent, "RINGKAS_LENGKAP")
        self.assertIn("Ringkasan Komprehensif", turn.reply)
        self.assertIn("Jelaskan inti penelitian", turn.prompt_used)

    def test_supported_models_include_cendol_and_bart(self) -> None:
        self.assertIn("indonlp/cendol-mt5-small-inst", SUPPORTED_MODELS)
        self.assertIn("indonlp/cendol-mt5-small-chat", SUPPORTED_MODELS)
        self.assertIn("facebook/bart-large-cnn", SUPPORTED_MODELS)

    def test_scrapping_corpus_and_finetune_reports(self) -> None:
        stats_path = Path(__file__).resolve().parent.parent / "scrapping" / "data" / "dataset_stats.json"
        self.assertTrue(stats_path.exists())
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        self.assertGreater(stats["total"], 1000)

        reports = load_finetune_reports(Path(__file__).resolve().parent.parent / "models" / "finetune_summary.json")
        self.assertEqual(len(reports), 3)

    def test_cloud_low_memory_mode_no_crash(self) -> None:
        engine = SummoraTransformerEngine(
            model_name="indonlp/cendol-mt5-small-inst",
            cloud_safe_mode=True,
            hf_token=None,
        )
        self.assertEqual(engine.backend_mode, "cloud_extractive")
        sample_text = (
            "Pertumbuhan publikasi ilmiah membuat mahasiswa mengalami kelebihan informasi. "
            "Summora mengintegrasikan modul NLU dan NLG berbasis Cendol mT5-small. "
            "Evaluasi ROUGE membuktikan ringkasan yang dihasilkan akurat dan relevan. "
            "Sistem dapat diakses langsung melalui antarmuka web Streamlit."
        )
        summary = extractive_fallback_summary(sample_text, max_sentences=2)
        self.assertTrue(len(summary) > 30)
        out = engine.generate_text(f"Ringkaslah:\n\n{sample_text}\n\nRingkasan:", max_new_tokens=100)
        self.assertTrue(len(out) > 30)

    def test_cloud_detection_respects_cgroup_and_streamlit_cloud(self) -> None:
        # Simulate Streamlit Cloud container (high host RAM, 1 GB cgroup cap)
        with mock.patch("src.summarizer._read_cgroup_memory_limit_bytes", return_value=1024 ** 3):
            ram_gb = get_available_ram_gb()
            self.assertLessEqual(ram_gb, 1.0)

        with mock.patch("src.summarizer.has_local_ml_stack", return_value=False):
            self.assertTrue(is_low_memory_environment())

        with (
            mock.patch.dict(os.environ, {"SUMMORA_FORCE_LOCAL": "", "SUMMORA_CLOUD_MODE": ""}),
            mock.patch("src.summarizer.has_local_ml_stack", return_value=True),
            mock.patch("src.summarizer.is_streamlit_cloud", return_value=True),
            mock.patch("src.summarizer.get_available_ram_gb", return_value=64.0),
        ):
            self.assertTrue(is_low_memory_environment())

    def test_extractive_qa_strips_prefix_and_matches_query(self) -> None:
        doc = (
            "Pertumbuhan publikasi ilmiah membuat mahasiswa mengalami kelebihan informasi. "
            "Algoritma beam search dengan 4 beam dan no-repeat n-gram blocking digunakan untuk menjaga kualitas teks. "
            "Sistem dapat diakses langsung melalui antarmuka web Streamlit."
        )
        prompt = (
            "Berdasarkan kutipan dokumen akademik berikut, jawablah pertanyaan secara jelas dan akurat.\n\n"
            f"Dokumen:\n{doc}\n\nPertanyaan: Algoritma apa yang digunakan untuk menjaga kualitas teks?\nJawaban:"
        )
        ans = extractive_fallback_summary(prompt, max_sentences=1)
        self.assertFalse(ans.startswith("Dokumen:"))
        self.assertIn("beam search", ans.lower())

    def test_rouge_computation(self) -> None:
        scores = SummoraTransformerEngine.compute_rouge(
            "Model Cendol mT5-small meringkas dokumen akademik Indonesia dengan akurat.",
            "Model Cendol mT5-small meringkas dokumen ilmiah Indonesia secara akurat.",
        )
        self.assertGreater(scores["rouge1"], 50.0)
        self.assertGreater(scores["rougeL"], 50.0)


if __name__ == "__main__":
    unittest.main()
