"""Summora — Conversational Academic Document Summarizer AI Agent (Streamlit App)."""

from __future__ import annotations

import gc
import html
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

from src.agent import AgentTurnResult, SummoraAgent
from src.doc_loader import clean_academic_text, get_document_stats, load_text_from_file
from src.nlu import SummoraNLU
from src.summarizer import (
    SUPPORTED_MODELS,
    SummoraTransformerEngine,
    get_available_ram_gb,
    is_low_memory_environment,
    load_finetune_reports,
    resolve_project_path,
)

MAX_CHAT_TURNS = 30

DATA_PATH = Path(__file__).parent / "data" / "sample_papers.json"
SCRAPPING_STATS_PATH = Path(__file__).parent / "scrapping" / "data" / "dataset_stats.json"

st.set_page_config(
    page_title="Summora | Academic AI Summarizer Agent",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .summora-hero {
        background: linear-gradient(135deg, #1E1B4B 0%, #312E81 55%, #0F172A 100%);
        border: 1px solid rgba(129, 140, 248, 0.35);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.1rem;
    }
    .summora-hero h1 {
        margin: 0;
        font-size: 1.85rem;
        color: #F8FAFC;
        letter-spacing: -0.02em;
    }
    .summora-hero p {
        margin: 0.35rem 0 0 0;
        color: #CBD5E1;
        font-size: 0.96rem;
    }
    .badge-pill {
        display: inline-block;
        background: rgba(79, 70, 229, 0.25);
        border: 1px solid rgba(129, 140, 248, 0.45);
        color: #C7D2FE;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        margin-right: 0.4rem;
        margin-top: 0.55rem;
    }
    .token-chip {
        display: inline-block;
        padding: 4px 8px;
        margin: 3px;
        border-radius: 6px;
        font-family: monospace;
        font-size: 0.85rem;
        border: 1px solid rgba(148, 163, 184, 0.3);
    }
    .token-start {
        background: rgba(79, 70, 229, 0.28);
        color: #E0E7FF;
    }
    .token-cont {
        background: rgba(16, 185, 129, 0.22);
        color: #D1FAE5;
    }
    .token-special {
        background: rgba(245, 158, 11, 0.25);
        color: #FEF3C7;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(max_entries=1)
def load_sample_papers() -> List[Dict[str, str]]:
    """Load curated bilingual sample papers from local JSON."""
    if not DATA_PATH.exists():
        return []
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def _read_optional_hf_token() -> str | None:
    """Safely read HF_TOKEN from Streamlit secrets if deployed on cloud."""
    try:
        tok = st.secrets.get("HF_TOKEN", "")
        return str(tok).strip() or None
    except Exception:
        return None


@st.cache_resource(max_entries=1, show_spinner="Menyiapkan mesin Summora...")
def get_cached_engine(model_name: str, use_lora: bool = True) -> SummoraTransformerEngine:
    """Cache at most one engine across reruns to stay safely inside Streamlit Cloud's 1 GB RAM limit."""
    low_mem = is_low_memory_environment()
    hf_token = _read_optional_hf_token()
    engine = SummoraTransformerEngine(
        model_name=model_name,
        use_lora=use_lora,
        hf_token=hf_token,
        cloud_safe_mode=low_mem,
    )
    if not low_mem:
        engine.load_tokenizer()
    gc.collect()
    return engine


def init_session_state() -> None:
    """Initialize required Streamlit session keys."""
    defaults = {
        "doc_text": "",
        "doc_title": "Belum Ada Dokumen",
        "doc_ref": "",
        "chat_turns": [],
        "cached_summary": "",
        "pending_prompt": None,
        "selected_model": "indonlp/cendol-mt5-small-inst",
        "use_lora": True,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def sync_agent(engine: SummoraTransformerEngine) -> SummoraAgent:
    """Build a fresh agent bound to the cached engine and current session document."""
    agent = SummoraAgent(engine=engine, nlu=SummoraNLU())
    if st.session_state.doc_text:
        agent.load_document(
            text=st.session_state.doc_text,
            title=st.session_state.doc_title,
            reference_abstract=st.session_state.doc_ref,
        )
    return agent


def render_turn_trace(turn: AgentTurnResult) -> None:
    """Display transparent NLU + Transformer NLG trace below an agent reply."""
    with st.expander(
        f"Trace NLU & NLG Pipeline | Intent: {turn.nlu.intent} ({int(turn.nlu.confidence * 100)}%) | {turn.latency_seconds}s"
    ):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Intent NLU", turn.nlu.intent)
        c2.metric("Confidence", f"{int(turn.nlu.confidence * 100)}%")
        c3.metric("Output Format", str(turn.nlu.parameters.get("format", "-")))
        c4.metric("Latensi", f"{turn.latency_seconds} dtk")

        backend_info = f" | **Backend:** `{turn.backend_mode}`" if getattr(turn, "backend_mode", "") else ""
        st.caption(
            f"**Model Aktif:** `{turn.model_name}`{backend_info} | "
            f"**Slot Bahasa:** `{turn.nlu.parameters.get('output_lang')}` | "
            f"**Max New Tokens:** `{turn.nlu.parameters.get('max_new_tokens')}` | "
            f"**Kata Kunci NLU:** {', '.join(turn.nlu.matched_keywords) or '-'}"
        )
        if turn.retrieved_context_preview:
            st.markdown("**Konteks Dokumen Terpilih (Context Retriever):**")
            st.code(turn.retrieved_context_preview, language="text")
        if turn.prompt_used:
            st.markdown("**Instruction Prompt ke Transformer:**")
            st.code(turn.prompt_used[:500] + ("..." if len(turn.prompt_used) > 500 else ""), language="text")


def render_token_chips(rows: List[Dict[str, object]]) -> str:
    """Render subword tokens as color-coded HTML chips."""
    chips: List[str] = []
    for r in rows:
        tok = str(r["Subword Token"])
        note = str(r["Keterangan"])
        if "Special" in note:
            cls = "token-special"
        elif "Awal kata" in note:
            cls = "token-start"
        else:
            cls = "token-cont"
        safe_tok = html.escape(tok)
        chips.append(f'<span class="token-chip {cls}" title="ID: {r["Token ID"]} | {html.escape(note)}">{safe_tok}</span>')
    return "".join(chips)


init_session_state()
samples = load_sample_papers()

# =====================================================================
# SIDEBAR: MODEL & DOCUMENT SELECTION
# =====================================================================
with st.sidebar:
    st.markdown("## 📚 Summora Control Panel")
    st.caption("Conversational AI Agent Peringkas Dokumen Akademik")

    model_options = list(SUPPORTED_MODELS.keys())
    selected_model = st.selectbox(
        "Pre-trained Model Transformer",
        options=model_options,
        index=model_options.index(st.session_state.selected_model),
        format_func=lambda m: SUPPORTED_MODELS[m]["label"],
    )
    if selected_model != st.session_state.selected_model:
        st.session_state.selected_model = selected_model

    model_meta = SUPPORTED_MODELS[selected_model]
    adapter_exists = (resolve_project_path(model_meta.get("adapter_dir", "")) / "adapter_config.json").exists()
    use_lora = st.checkbox(
        "Gunakan Adapter Fine-Tuned (LoRA)",
        value=st.session_state.use_lora if adapter_exists else False,
        disabled=not adapter_exists,
        help="Menggunakan bobot LoRA hasil fine-tuning pada korpus akademik scraping.",
    )
    st.session_state.use_lora = use_lora

    with st.expander("Info Model Terpilih", expanded=False):
        st.markdown(f"- **ID HuggingFace:** `{selected_model}`")
        st.markdown(f"- **Arsitektur:** {model_meta['family']}")
        st.markdown(f"- **Ukuran:** {model_meta['params']}")
        st.markdown(f"- **Tokenizer:** {model_meta['tokenizer_algo']}")
        st.markdown(f"- **Adapter LoRA:** `{'Aktif (' + model_meta['adapter_dir'] + ')' if (use_lora and adapter_exists) else 'Base Pre-trained'}`")
        st.markdown(f"- **Referensi:** {model_meta['paper']}")

    ram_gb = get_available_ram_gb()
    if is_low_memory_environment():
        mode_badge = "HF Inference API" if _read_optional_hf_token() else "Cloud Hemat RAM"
        st.caption(f"⚙️ **Mode Eksekusi:** `{mode_badge}` (RAM tersedia: {ram_gb} GB)")
    else:
        st.caption(f"⚙️ **Mode Eksekusi:** `Local PyTorch + LoRA` (RAM tersedia: {ram_gb} GB)")

    st.divider()
    st.markdown("### 📄 Sumber Dokumen Akademik")
    input_mode = st.radio(
        "Pilih metode input:",
        ["Contoh Paper Dataset", "Upload PDF / TXT", "Tempel Teks Manual"],
        label_visibility="collapsed",
    )

    if input_mode == "Contoh Paper Dataset":
        if samples:
            sample_titles = [s["title"] for s in samples]
            chosen_idx = st.selectbox(
                "Pilih dokumen sampel:",
                range(len(samples)),
                format_func=lambda i: sample_titles[i],
            )
            chosen = samples[chosen_idx]
            if st.button("Muat Dokumen Sampel", use_container_width=True, type="primary"):
                st.session_state.doc_text = chosen["document"]
                st.session_state.doc_title = chosen["title"]
                st.session_state.doc_ref = chosen.get("reference_abstract", "")
                st.session_state.chat_turns = []
                st.session_state.cached_summary = ""
                st.success("Dokumen berhasil dimuat!")
            if not st.session_state.doc_text:
                # Auto-load first Indonesian academic paper on first visit
                first = samples[0]
                st.session_state.doc_text = first["document"]
                st.session_state.doc_title = first["title"]
                st.session_state.doc_ref = first.get("reference_abstract", "")
        else:
            st.warning("Berkas sample_papers.json tidak ditemukan.")

    elif input_mode == "Upload PDF / TXT":
        uploaded = st.file_uploader("Unggah paper (.pdf, .txt, .md)", type=["pdf", "txt", "md"])
        ref_input = st.text_area("Abstrak Referensi (Opsional untuk skor ROUGE)", height=80)
        if uploaded is not None and st.button("Proses File Unggahan", use_container_width=True, type="primary"):
            extracted = load_text_from_file(uploaded)
            if extracted:
                st.session_state.doc_text = extracted
                st.session_state.doc_title = uploaded.name
                st.session_state.doc_ref = clean_academic_text(ref_input)
                st.session_state.chat_turns = []
                st.session_state.cached_summary = ""
                st.success(f"Berhasil mengekstrak {len(extracted.split())} kata dari {uploaded.name}!")
            else:
                st.error("Gagal membaca teks dari file yang diunggah.")

    else:
        manual_title = st.text_input("Judul Dokumen", value="Paper Akademik Kustom")
        manual_text = st.text_area("Tempel Isi Dokumen / Artikel Ilmiah", height=160)
        manual_ref = st.text_area("Abstrak Asli / Ground Truth (Opsional)", height=80)
        if st.button("Gunakan Teks Ini", use_container_width=True, type="primary"):
            cleaned = clean_academic_text(manual_text)
            if cleaned:
                st.session_state.doc_text = cleaned
                st.session_state.doc_title = manual_title.strip() or "Dokumen Kustom"
                st.session_state.doc_ref = clean_academic_text(manual_ref)
                st.session_state.chat_turns = []
                st.session_state.cached_summary = ""
                st.success("Teks berhasil dimuat ke memori agent!")
            else:
                st.warning("Mohon isi teks dokumen terlebih dahulu.")

    st.divider()
    stats = get_document_stats(st.session_state.doc_text)
    st.markdown("### 📊 Statistik Dokumen Aktif")
    st.caption(f"**Judul:** {st.session_state.doc_title}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Kata", stats["words"])
    m2.metric("Kalimat", stats["sentences"])
    m3.metric("Baca", f"{stats['reading_minutes']}m")

    if st.session_state.doc_text:
        with st.expander("Pratinjau Teks Dokumen"):
            st.write(st.session_state.doc_text[:1200] + ("..." if len(st.session_state.doc_text) > 1200 else ""))

    if st.button("Reset Percakapan", use_container_width=True):
        st.session_state.chat_turns = []
        st.session_state.cached_summary = ""
        st.rerun()

# =====================================================================
# HEADER HERO
# =====================================================================
st.markdown(
    f"""
    <div class="summora-hero">
        <h1>📚 Summora — Academic Document Summarizer AI Agent</h1>
        <p>Conversational NLP Agent berbasis modul <b>NLU (Intent & Slot Parsing)</b> dan <b>NLG (Pre-trained Transformer {selected_model})</b>.</p>
        <span class="badge-pill">CPMK0503 UAS Project</span>
        <span class="badge-pill">Model: {selected_model}</span>
        <span class="badge-pill">Seq2Seq Generative AI</span>
        <span class="badge-pill">ROUGE & Tokenization Inspector</span>
    </div>
    """,
    unsafe_allow_html=True,
)

engine = get_cached_engine(selected_model, use_lora=st.session_state.use_lora)
agent = sync_agent(engine)

tab_chat, tab_tok, tab_rouge, tab_arch = st.tabs(
    [
        "💬 Conversational Agent",
        "🧩 Tokenisasi Transformer",
        "📊 Evaluasi ROUGE",
        "🧠 Arsitektur & Sumber Model",
    ]
)

# =====================================================================
# TAB 1: CONVERSATIONAL AI AGENT
# =====================================================================
with tab_chat:
    st.caption("Pilih aksi cepat di bawah ini atau ketik pesan percakapan secara bebas (mendukung Bahasa Indonesia & Inggris):")
    qcols = st.columns(4)
    quick_actions = [
        ("📑 Ringkasan Lengkap", "Tolong buatkan ringkasan lengkap dari paper akademik ini"),
        ("📌 TL;DR Poin Singkat", "Bisa berikan versi TLDR poin-poin singkatnya saja?"),
        ("🔬 Metodologi Riset", "Metodologi atau algoritma apa yang digunakan dalam penelitian ini?"),
        ("🎯 Temuan & Kesimpulan", "Apa hasil evaluasi dan kesimpulan utama penelitian ini?"),
    ]
    for col, (btn_label, prompt_text) in zip(qcols, quick_actions):
        if col.button(btn_label, use_container_width=True):
            st.session_state.pending_prompt = prompt_text

    if not st.session_state.chat_turns:
        with st.chat_message("assistant"):
            st.markdown(
                f"Halo! Saya **Summora**, asisten peringkas dokumen akademik menggunakan model `{selected_model}`.\n\n"
                f"Saat ini dokumen aktif adalah **{st.session_state.doc_title}** ({stats['words']} kata). "
                "Silakan klik tombol aksi cepat di atas atau tuliskan instruksi Anda di kolom chat."
            )

    for turn in st.session_state.chat_turns:
        with st.chat_message("user"):
            st.markdown(turn.user_query)
        with st.chat_message("assistant"):
            st.markdown(turn.reply)
            render_turn_trace(turn)

    user_input = st.chat_input("Ketik perintah atau pertanyaan tentang dokumen akademik...")
    active_query = st.session_state.pending_prompt or user_input
    if active_query:
        st.session_state.pending_prompt = None
        with st.chat_message("user"):
            st.markdown(active_query)

        with st.chat_message("assistant"):
            with st.spinner(f"Memproses NLU dan membangkitkan ringkasan via {selected_model}..."):
                turn_result = agent.respond(active_query)
                if turn_result.nlu.intent == "RINGKAS_LENGKAP" and turn_result.raw_generation:
                    st.session_state.cached_summary = turn_result.raw_generation
            st.markdown(turn_result.reply)
            render_turn_trace(turn_result)

        st.session_state.chat_turns.append(turn_result)
        if len(st.session_state.chat_turns) > MAX_CHAT_TURNS:
            st.session_state.chat_turns = st.session_state.chat_turns[-MAX_CHAT_TURNS:]

# =====================================================================
# TAB 2: TOKENISASI TRANSFORMER
# =====================================================================
with tab_tok:
    st.subheader("Inspeksi Tokenisasi Algoritma Transformer")
    st.markdown(
        f"Demonstrasi langsung bagaimana tokenizer bawaan `{selected_model}` (**{model_meta['tokenizer_algo']}**) "
        "memecah kalimat akademik menjadi *subword tokens* dan *Token IDs* sebelum masuk ke Transformer Encoder."
    )

    default_tok_text = (
        st.session_state.doc_text[:320]
        if st.session_state.doc_text
        else "Arsitektur Transformer Cendol mT5-small menggunakan SentencePiece untuk meringkas dokumen akademik berbahasa Indonesia."
    )
    tok_input = st.text_area("Teks untuk diuji tokenisasinya:", value=default_tok_text, height=110)

    if st.button("Jalankan Analisis Tokenisasi", type="primary"):
        if tok_input.strip():
            tok_info = engine.inspect_tokenization(tok_input.strip(), max_tokens=128)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Token", tok_info["total_tokens"])
            k2.metric("Jumlah Kata", tok_info["word_count"])
            k3.metric("Fertility (Token/Kata)", tok_info["fertility_ratio"])
            k4.metric("Vocab Size", f"{tok_info['vocab_size']:,}")

            st.markdown("**Visualisasi Subword Tokens:**")
            st.caption("Biru = Awal kata baru (`▁` / `Ġ`) | Hijau = Subword lanjutan | Kuning = Special token (`</s>`)")
            st.markdown(render_token_chips(tok_info["rows"]), unsafe_allow_html=True)

            st.markdown("**Tabel Pemetaan Token IDs & Attention Mask:**")
            st.dataframe(pd.DataFrame(tok_info["rows"]), use_container_width=True, hide_index=True)

            st.markdown("**Verifikasi Rekonstruksi (Decode Token IDs -> Teks):**")
            st.info(tok_info["decoded"])
        else:
            st.warning("Masukkan teks terlebih dahulu.")

# =====================================================================
# TAB 3: EVALUASI KUANTITATIF (ROUGE)
# =====================================================================
with tab_rouge:
    st.subheader("Evaluasi Kualitas Ringkasan dengan Metrik ROUGE")
    st.markdown(
        "Mengukur kesesuaian ringkasan hasil generasi model Transformer (*Prediction*) terhadap abstrak asli "
        "dokumen akademik (*Ground Truth Reference*) menggunakan metrik **ROUGE-1**, **ROUGE-2**, dan **ROUGE-L**."
    )

    ref_text = st.text_area(
        "Abstrak Referensi / Ground Truth:",
        value=st.session_state.doc_ref,
        height=130,
        placeholder="Tempelkan abstrak asli paper sebagai pembanding evaluasi...",
    )
    pred_text = st.text_area(
        "Ringkasan Hasil Generasi Model (Prediction):",
        value=st.session_state.cached_summary,
        height=130,
        placeholder="Klik tombol 'Generate Ringkasan & Hitung ROUGE' di bawah jika kolom ini masih kosong...",
    )

    c_btn1, c_btn2 = st.columns(2)
    run_eval_only = c_btn1.button("Hitung Skor ROUGE dari Teks di Atas", use_container_width=True)
    run_gen_and_eval = c_btn2.button("Generate Ringkasan Baru & Hitung ROUGE", type="primary", use_container_width=True)

    if run_gen_and_eval:
        if not st.session_state.doc_text:
            st.warning("Muat dokumen akademik terlebih dahulu di sidebar.")
        else:
            with st.spinner(f"Membangkitkan ringkasan dengan {selected_model}..."):
                turn_eval = agent.respond("Tolong buatkan ringkasan lengkap dari paper akademik ini")
                pred_text = turn_eval.raw_generation
                st.session_state.cached_summary = pred_text
                run_eval_only = True

    if run_eval_only:
        if not pred_text.strip() or not ref_text.strip():
            st.warning("Pastikan kolom Abstrak Referensi dan Ringkasan Model sama-sama terisi.")
        else:
            scores = engine.compute_rouge(pred_text, ref_text)
            r1, r2, r3 = st.columns(3)
            r1.metric("ROUGE-1 (Unigram F1)", f"{scores['rouge1']}%")
            r2.metric("ROUGE-2 (Bigram F1)", f"{scores['rouge2']}%")
            r3.metric("ROUGE-L (LCS F1)", f"{scores['rougeL']}%")

            chart_df = pd.DataFrame(
                {
                    "Metrik": ["ROUGE-1", "ROUGE-2", "ROUGE-L"],
                    "Skor (%)": [scores["rouge1"], scores["rouge2"], scores["rougeL"]],
                }
            ).set_index("Metrik")
            st.bar_chart(chart_df)

            comp1, comp2 = st.columns(2)
            with comp1:
                st.markdown("**Ground Truth Abstract (Referensi Asli):**")
                st.success(ref_text)
            with comp2:
                st.markdown(f"**Ringkasan Model (`{selected_model}`):**")
                st.info(pred_text)

# =====================================================================
# TAB 4: ARSITEKTUR & SUMBER MODEL
# =====================================================================
with tab_arch:
    st.subheader("Arsitektur Pipeline Summora (NLU + NLG Transformers)")
    st.code(
        """
[Dokumen Akademik (PDF/TXT/Dataset)] + [Pesan Percakapan Pengguna]
                       │
                       ▼
      ┌────────────────────────────────────────┐
      │              1. MODUL NLU              │
      │  • Intent Classification (6 Kategori)  │
      │  • Slot Extraction (Panjang & Bahasa)  │
      └────────────────────┬───────────────────┘
                           │
                           ▼
      ┌────────────────────────────────────────┐
      │       2. CONTEXT CHUNKING & RETRIEVAL  │
      │  • Pemecahan Chunk / Overlap Dokumen   │
      │  • Pemilihan Kalimat Relevan (Query)   │
      └────────────────────┬───────────────────┘
                           │
                           ▼
      ┌────────────────────────────────────────┐
      │     3. MODUL NLG (TRANSFORMER SEQ2SEQ) │
      │  • Pre-trained Cendol mT5-small        │
      │  • SentencePiece Unigram Tokenization  │
      │  • Beam Search + N-Gram Blocking       │
      └────────────────────┬───────────────────┘
                           │
                           ▼
      ┌────────────────────────────────────────┐
      │       4. DIALOGUE MANAGER & ROUGE      │
      │  • Penyusunan Respon Chat Terstruktur  │
      │  • Trace Pipeline & Evaluasi ROUGE     │
      └────────────────────────────────────────┘
        """,
        language="text",
    )

    st.subheader("Benchmark Fine-Tuning Multi-Model (Dataset Scraping + LoRA)")
    if SCRAPPING_STATS_PATH.exists():
        ds_stats = json.loads(SCRAPPING_STATS_PATH.read_text(encoding="utf-8"))
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Total Korpus Scraping", f"{ds_stats.get('total', 0):,}")
        s2.metric("Data Latih (Train)", f"{ds_stats.get('train', 0):,}")
        s3.metric("Data Validasi (Val)", f"{ds_stats.get('val', 0):,}")
        s4.metric("Artikel Indonesia", f"{ds_stats.get('id_count', 0):,}")

    ft_reports = load_finetune_reports()
    if ft_reports:
        rows = []
        for rep in ft_reports:
            base = rep.get("baseline", {})
            after = rep.get("after_finetune", {})
            rows.append(
                {
                    "Model Base": rep.get("base_model"),
                    "Trainable Params": f"{rep.get('trainable_params', 0):,} ({rep.get('trainable_pct', 0)}%)",
                    "Sampel Train": rep.get("train_samples"),
                    "Val Loss (Before)": base.get("val_loss"),
                    "Val Loss (After)": after.get("val_loss"),
                    "ROUGE-1 (After)": f"{after.get('rouge1', 0)}%",
                    "ROUGE-L (After)": f"{after.get('rougeL', 0)}%",
                    "Waktu (dtk)": rep.get("train_seconds"),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("Sumber Pre-trained Model & Sitasi Akademik")
    st.markdown(
        """
1. **Cendol mT5-small (`indonlp/cendol-mt5-small-inst` & `indonlp/cendol-mt5-small-chat`)** — *Model Utama*
   * **Repositori Hugging Face:** [https://huggingface.co/indonlp/cendol-mt5-small-inst](https://huggingface.co/indonlp/cendol-mt5-small-inst)
   * **Arsitektur:** Encoder-Decoder Transformer berbasis Google `mT5-small` (~300 juta parameter), di-*instruction-tune* penuh pada dataset tugas NLP Indonesia termasuk peringkasan dan tanya jawab.
   * **Tokenizer:** SentencePiece (Unigram, kosakata 250.100 token).
   * **Paper Ilmiah:** Cahyawijaya, S., Lovenia, H., Koto, F., Putri, R. A., et al. (2024). *Cendol: Open Instruction-tuned Generative Large Language Models for Indonesian Languages*. **Proceedings of ACL 2024**, [aclanthology.org/2024.acl-long.796](https://aclanthology.org/2024.acl-long.796/).

2. **BART Large CNN (`facebook/bart-large-cnn`)** — *Model Pembanding Bahasa Inggris*
   * **Repositori Hugging Face:** [https://huggingface.co/facebook/bart-large-cnn](https://huggingface.co/facebook/bart-large-cnn)
   * **Paper Ilmiah:** Lewis, M., et al. (2020). *BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension*. **ACL 2020**.
        """
    )
