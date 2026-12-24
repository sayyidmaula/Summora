# DOKUMENTASI SUMBER PRE-TRAINED MODEL TRANSFORMERS
**Proyek:** Summora — Sistem Peringkas Dokumen Akademik Otomatis Berbasis Conversational AI Agent (Modul NLU & NLG)  
**Asesmen:** CPMK0503 (UAS) Natural Language Processing

---

## 1. Model Utama yang Digunakan pada Produk (Streamlit App)

### **Cendol mT5-small (`indonlp/cendol-mt5-small-inst` & `indonlp/cendol-mt5-small-chat`)**
* **Model ID Hugging Face (Utama):** [`indonlp/cendol-mt5-small-inst`](https://huggingface.co/indonlp/cendol-mt5-small-inst)
* **Varian Chat:** [`indonlp/cendol-mt5-small-chat`](https://huggingface.co/indonlp/cendol-mt5-small-chat)
* **Pengembang:** IndoNLP Research Group
* **Arsitektur:** Encoder-Decoder Sequence-to-Sequence Transformer berbasis Google `mT5-small` (~300 Juta Parameter).
* **Strategi Pelatihan:** *Full instruction-tuning* pada dataset instruksi tugas NLP Bahasa Indonesia & daerah (termasuk *summarization*, *question answering*, *translation*, dan *paraphrasing*).
* **Algoritma Tokenizer:** **SentencePiece (Unigram)** multilingual dengan ukuran kosakata (*vocabulary size*) **250.100 token**.
  * Penanda awal kata (spasi): karakter underscore Unicode `▁`.
  * Special tokens: `</s>` (EOS, ID: 1), `<pad>` (Pad, ID: 0), `<unk>` (Unknown, ID: 2).
* **Lisensi:** Apache 2.0.

---

## 2. Model Pembanding / Baseline Notebook Awal (English)

### **BART / DistilBART (`sshleifer/distilbart-cnn-12-6` & `facebook/bart-large-cnn`)**
* **Model ID Hugging Face:** [`sshleifer/distilbart-cnn-12-6`](https://huggingface.co/sshleifer/distilbart-cnn-12-6)
* **Arsitektur:** Sequence-to-Sequence Transformer (12-layer Bidirectional Encoder + 6-layer Autoregressive Decoder, ~306 Juta Parameter).
* **Algoritma Tokenizer:** **Byte-Pair Encoding (BPE)** berbasis Byte-Level (Vocabulary: 50.265 token, penanda spasi: `Ġ`).
* **Fine-Tuning Domain:** Peringkasan dokumen panjang berbahasa Inggris pada korpus CNN/DailyMail.

---

## 3. Sitasi Ilmiah Formal

### Format APA 7th Edition:
> Cahyawijaya, S., Lovenia, H., Koto, F., Putri, R. A., Emmanuel, D., et al. (2024). Cendol: Open Instruction-tuned Generative Large Language Models for Indonesian Languages. *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024)*, 14706–14732. https://aclanthology.org/2024.acl-long.796/

> Xue, L., Constant, N., Roberts, A., Kale, M., Al-Rfou, R., Siddhant, A., Barua, A., & Raffel, C. (2021). mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer. *Proceedings of NAACL-HLT 2021*, 483–498. https://aclanthology.org/2021.naacl-main.41/

> Lewis, M., Liu, Y., Goyal, N., Ghazvininejad, M., Mohamed, A., Levy, O., Stoyanov, V., & Zettlemoyer, L. (2020). BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension. *Proceedings of ACL 2020*, 7871–7880. https://doi.org/10.18653/v1/2020.acl-main.703
