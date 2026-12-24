# Ringkasan Akademik Paper: Cendol mT5-small (Cahyawijaya et al., ACL 2024)

**Judul Paper:** *Cendol: Open Instruction-tuned Generative Large Language Models for Indonesian Languages*  
**Penulis:** Samuel Cahyawijaya, Holy Lovenia, Fajri Koto, Rifki Afina Putri, dkk. (IndoNLP)  
**Publikasi:** ACL 2024 ([aclanthology.org/2024.acl-long.796](https://aclanthology.org/2024.acl-long.796/))  
**Preprint:** [arXiv:2404.06138](https://arxiv.org/abs/2404.06138)

---

## 1. Motivasi Penelitian
Model bahasa besar (LLM) global umumnya didominasi oleh data berbahasa Inggris sehingga representasi dan efisiensi tokenisasi untuk Bahasa Indonesia (serta bahasa daerah) kurang optimal. **Cendol** hadir sebagai keluarga LLM *open-source* yang di-*instruction-tune* khusus untuk Bahasa Indonesia.

---

## 2. Arsitektur Cendol mT5-small (`indonlp/cendol-mt5-small-inst`)
* **Backbone:** Google **mT5-small** (*Multilingual Text-to-Text Transfer Transformer*), arsitektur **Encoder-Decoder** (~300M parameter).
* **Strategi Training:** *Full-parameter instruction tuning* pada beragam instruksi tugas NLP (*summarization*, *QA*, *translation*, *sentiment*, *paraphrase*).
* **Tokenizer:** **SentencePiece (Unigram)** dengan 250.100 subword token sehingga mampu memproses teks Bahasa Indonesia maupun Bahasa Inggris dengan efisien.

---

## 3. Alasan Pemilihan pada Proyek Summora
1. **Mendukung Bilingual (Indonesia & Inggris):** Sangat relevan untuk mahasiswa Indonesia yang meringkas paper lokal maupun jurnal internasional arXiv.
2. **Ringan untuk Deployment:** Ukuran ~300M parameter jauh lebih ringan dibanding model 7B/13B sehingga dapat dijalankan di aplikasi web **Streamlit**.
3. **Instruction-Following:** Tidak memerlukan template khusus yang rumit — cukup diberikan instruksi bahasa alami seperti *"Ringkaslah dokumen akademik berikut..."* atau pertanyaan spesifik atas dokumen.
