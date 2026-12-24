# Panduan Presentasi 10 Menit — Summora (CPMK0503 UAS)

Gunakan alur presentasi berikut agar penyampaian tepat waktu (8–9 menit bicara + 1–2 menit buffer) dan mencakup seluruh poin penilaian dosen.

---

## Pembagian Waktu (Total 10 Menit)

| Menit | Bagian | Fokus Penyampaian | Media |
| :---: | :--- | :--- | :--- |
| **0:00 – 1:30** | **1. Latar Belakang & Produk** | Masalah *information overload* saat membaca paper panjang; kenalkan **Summora**, Conversational AI Agent Peringkas Dokumen Akademik. | Slide PDF (`presentasi/`) |
| **1:30 – 3:00** | **2. Arsitektur NLU + NLG** | Jelaskan alur: User Query → **Modul NLU** (6 Intent + Slot Panjang/Bahasa) → **Context Retriever** → **Modul NLG** (Transformer Seq2Seq) → Respon. | Slide PDF / Tab 4 App |
| **3:00 – 4:30** | **3. Pre-trained Model & Tokenisasi** | Mengapa **Cendol mT5-small** (`indonlp/cendol-mt5-small-inst`, ~300M param, ACL 2024) + tunjukkan cara kerja **SentencePiece** (tanda `▁`). | Tab 2 App (**Tokenisasi**) |
| **4:30 – 7:30** | **4. Live Demo Aplikasi Streamlit** | Demo langsung di web Streamlit:<br>1) Pilih paper sampel Indonesia (atau upload PDF).<br>2) Klik **Ringkasan Lengkap** → buka *Trace NLU & NLG* (tunjukkan Intent, Confidence, Latency, Prompt).<br>3) Klik **TL;DR Poin Singkat** & tanya bebas (*"Apa metodenya?"*). | Tab 1 App (**Conversational Agent**) |
| **7:30 – 9:00** | **5. Evaluasi Kuantitatif (ROUGE)** | Tunjukkan Tab 3 (**Evaluasi ROUGE**): bandingkan ringkasan model vs abstrak asli dengan skor **ROUGE-1, ROUGE-2, ROUGE-L**. | Tab 3 App (**ROUGE**) |
| **9:00 – 10:00** | **6. Kesimpulan & Penutup** | Tekankan peran Generative AI (abstractive seq2seq dengan beam search), keterbatasan (panjang token input / komputasi CPU), dan rencana pengembangan. | Slide Penutup |

---

## Checklist Persiapan Sebelum Presentasi
- [ ] Jalankan aplikasi Streamlit 5 menit sebelum giliran presentasi agar model `indonlp/cendol-mt5-small-inst` sudah ter-cache di RAM (sehingga saat demo responnya cepat).
- [ ] Siapkan satu file PDF paper pendek jika dosen meminta uji upload PDF langsung.
- [ ] Siapkan link GitHub (`https://github.com/sayyidmaula/Summora`) dan link Streamlit Cloud untuk ditempel di Padlet sebelum **Sabtu, 26 Desember 2026 pukul 23:59 WIB**.
