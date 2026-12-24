# Summora — Academic Document Summarizer AI Agent

**Summora** adalah implementasi **Conversational AI Agent** untuk peringkasan otomatis dokumen akademik (jurnal ilmiah/paper) yang mengintegrasikan modul **Natural Language Understanding (NLU)** dan **Natural Language Generation (NLG)** berbasis model Transformer pre-trained **Cendol mT5-small** (`indonlp/cendol-mt5-small-inst`).

Proyek ini dikembangkan untuk memenuhi **Asesmen CPMK0503 (UAS) Mata Kuliah Natural Language Processing (NLP)** — *Sistem Peringkas Dokumen Akademik Otomatis Berbasis Conversational AI Agent Menggunakan Modul NLU dan NLG*.

---

## Fitur Utama

1. **Conversational AI Agent (NLU + NLG Pipeline):**
   - **Modul NLU (`src/nlu.py`):** Klasifikasi 6 kategori intent (*Ringkasan Lengkap*, *TL;DR Poin Singkat*, *Tanya Metodologi*, *Tanya Temuan & Kesimpulan*, *Tanya Konten Bebas*, *Bantuan*) serta ekstraksi slot panjang keluaran dan bahasa (`id` / `en`).
   - **Context Chunking & Lexical Retrieval (`src/agent.py`, `src/doc_loader.py`):** Memilih bagian dokumen yang paling relevan dengan pertanyaan pengguna dan menangani dokumen panjang melalui chunking.
   - **Modul NLG Transformer (`src/summarizer.py`):** Menggunakan **Cendol mT5-small** (`indonlp/cendol-mt5-small-inst` & `indonlp/cendol-mt5-small-chat`) serta pembanding **BART** (`facebook/bart-large-cnn`) dengan *Beam Search* dan *N-gram blocking*.
2. **Inspeksi Tokenisasi Interaktif:**
   - Memvisualisasikan pemecahan *subword tokens* menggunakan **SentencePiece (Unigram)** pada mT5 (`▁`) atau **Byte-Level BPE** pada BART (`Ġ`), lengkap dengan *Token IDs*, *Attention Mask*, *Fertility Ratio*, dan verifikasi *decoding*.
3. **Evaluasi Kuantitatif Otomatis (ROUGE):**
   - Menghitung skor **ROUGE-1**, **ROUGE-2**, dan **ROUGE-L** terhadap abstrak referensi (*ground truth*).
4. **Input Dokumen Fleksibel:**
   - Mendukung 5 sampel paper akademik bilingual bawaan (`data/sample_papers.json`), unggah file **PDF / TXT / MD**, maupun tempel teks manual.

---

## Struktur Proyek

```text
Summora/
├── app.py                              # Aplikasi web Streamlit utama
├── requirements.txt                    # Dependensi Python untuk lokal & Streamlit Cloud
├── .streamlit/config.toml              # Konfigurasi tema gelap & server Streamlit
├── src/
│   ├── __init__.py
│   ├── agent.py                        # Dialogue Manager & Context Retriever
│   ├── nlu.py                          # Modul NLU (Intent & Slot Parsing)
│   ├── summarizer.py                   # Engine Pre-trained Transformer, Tokenizer & ROUGE
│   └── doc_loader.py                   # Ekstraksi PDF/TXT, pembersihan teks, & chunking
├── data/
│   └── sample_papers.json              # 5 sampel dokumen akademik (Indonesia & Inggris)
├── scrapping/
│   ├── scrape_openalex_id.py           # Scraper 1.200+ artikel akademik Indonesia (OpenAlex API)
│   ├── scrape_arxiv.py                 # Scraper paper CS/AI/ML/Stat (arXiv Atom API)
│   ├── build_training_corpus.py        # Penggabung korpus latih & validasi (4.491 sampel)
│   └── data/                           # Dataset hasil scraping (train/val JSONL & stats)
├── finetune/
│   ├── train_lora.py                   # Pipeline multi-model LoRA (PEFT) Fine-Tuning
│   └── Summora_FineTuning_Colab.ipynb  # Notebook full-dataset fine-tuning di Colab T4 GPU
├── models/                             # Adapter bobot LoRA (~1.4 MB/model) & hasil evaluasi
├── Paper/                              # Dokumentasi paper & sumber pre-trained model
├── addons/                             # Notebook eksperimen Google Colab terakhir
├── presentasi/                         # Materi & panduan presentasi 10 menit
└── tests/                              # Unit test untuk NLU, loader, dan tokenizer
```

---

## Cara Menjalankan Secara Lokal

1. **Clone repositori:**
   ```bash
   git clone https://github.com/sayyidmaula/Summora.git
   cd Summora
   ```

2. **Install dependensi:**
   - Untuk mode ringan (sama seperti Streamlit Cloud):
     ```bash
     pip install -r requirements.txt
     ```
   - Untuk inferensi lokal penuh menggunakan PyTorch + LoRA adapter (atau fine-tuning):
     ```bash
     pip install -r requirements-local.txt
     ```

3. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```

---

## Cara Deploy ke Streamlit Community Cloud

1. Push seluruh kode ke repositori GitHub `sayyidmaula/Summora` (branch `main`).
2. Buka [share.streamlit.io](https://share.streamlit.io/) dan login dengan akun GitHub.
3. Klik **New app** → pilih repository `sayyidmaula/Summora`, branch `main`, dan Main file path `app.py`.
4. Klik **Deploy!** — aplikasi akan otomatis terpasang menggunakan `requirements.txt`.

---

## Referensi Model Pre-trained

- **Cendol mT5-small (`indonlp/cendol-mt5-small-inst`):**  
  Cahyawijaya, S., Lovenia, H., Koto, F., Putri, R. A., et al. (2024). *Cendol: Open Instruction-tuned Generative Large Language Models for Indonesian Languages*. ACL 2024.
- **BART (`facebook/bart-large-cnn`):**  
  Lewis, M., et al. (2020). *BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension*. ACL 2020.
