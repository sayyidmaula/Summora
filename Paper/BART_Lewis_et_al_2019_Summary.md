# Ringkasan Akademik Paper: BART (Lewis et al., 2019/2020)

**Judul Asli:** *BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension*  
**Penulis:** Mike Lewis, Yinhan Liu, Naman Goyal, Marjan Ghazvininejad, Abdelrahman Mohamed, Omer Levy, Veselin Stoyanov, Luke Zettlemoyer (Facebook AI)  
**Publikasi:** ACL 2020  
**Tautan arXiv:** [https://arxiv.org/abs/1910.13461](https://arxiv.org/abs/1910.13461)

---

## 1. Latar Belakang & Motivasi
Sebelum BART, model Transformer pre-trained terpecah menjadi dua paradigma:
1. **Autoregressive Models (seperti GPT)**: Sangat baik untuk pembangkitan teks (*generation*), tetapi representasinya searah (*left-to-right*), sehingga kurang optimal dalam memahami konteks menyeluruh (*bidirectional context*).
2. **Autoencoding Models (seperti BERT)**: Sangat baik untuk pemahaman (*understanding/classification*) menggunakan *Masked Language Modeling (MLM)* bidirectional, tetapi tidak dirancang secara alami untuk membangkitkan teks panjang secara autoregresif.

BART menggabungkan kekuatan keduanya ke dalam arsitektur **Sequence-to-Sequence (Seq2Seq)** standar.

---

## 2. Arsitektur Model
* **Encoder:** Bidirectional Transformer (seperti BERT), memproses seluruh konteks input tanpa masking urutan.
* **Decoder:** Autoregressive Transformer (seperti GPT), memprediksi token berikutnya satu per satu dengan *causal masking*.
* Terdapat *cross-attention* layer di decoder yang memperhatikan output encoder.

```
       [Input Rusak / Korup]
                 │
                 ▼
     ┌───────────────────────┐
     │ Bidirectional Encoder │ (Memahami konteks dokumen lengkap)
     └───────────────────────┘
                 │
           Cross-Attention
                 │
                 ▼
     ┌───────────────────────┐
     │ Autoregressive Decoder│ (Membangkitkan ringkasan kata per kata)
     └───────────────────────┘
                 │
                 ▼
       [Teks Rekonstruksi/Ringkasan]
```

---

## 3. Strategi Noising (Pre-training Objectives)
BART dilatih dengan merusak teks input menggunakan 5 teknik:
1. **Token Masking:** Mengganti token acak dengan token `<mask>`.
2. **Token Deletion:** Menghapus token acak dari input.
3. **Text Infilling:** Mengganti beberapa token sekaligus (panjang acak yang diambil dari distribusi Poisson $\lambda = 3$) dengan satu token `<mask>`.
4. **Sentence Permutation:** Membagi dokumen berdasarkan tanda titik dan mengacak urutan kalimat.
5. **Document Rotation:** Memilih satu token acak sebagai awal baru dokumen agar model belajar mendeteksi awal teks.

---

## 4. Relevansi Terhadap Task Peringkasan Dokumen (Abstractive Summarization)
Peringkasan dokumen ilmiah membutuhkan:
* Pemahaman mendalam atas teks panjang (ditangani oleh Bidirectional Encoder).
* Kemampuan memparafrase dan menghasilkan kalimat baru yang koheren, padat, dan faktual (ditangani oleh Autoregressive Decoder).
* Oleh karena itu, BART dan variannya (seperti `facebook/bart-large-cnn` dan `distilbart`) menjadi salah satu fondasi paling unggul dalam Natural Language Generation (NLG).

