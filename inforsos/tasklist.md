# Product Requirement Document (PRD)
## Web Sistem Prediksi Analisis Sentimen (Django + Inference IndoBERT)

### 1. Tujuan Produk (Product Goals)
Membangun aplikasi web interaktif berbasis Django untuk menganalisis sentimen ulasan berbahasa Indonesia secara *real-time* menggunakan satu model Transformer IndoBERT yang tersedia untuk inference.

---

### 2. Spesifikasi Bahasa & Input
* **Bahasa Input:**
  * Hanya mendukung input dalam **Bahasa Indonesia (ID)**.
  * Teks non-Indonesia ditolak dengan pesan yang jelas. Tidak ada tombol pilihan bahasa atau deteksi bahasa otomatis.
* **Batasan Input:**
  * Teks dikirim lewat kotak teks (textarea) dan divalidasi sebelum inference: wajib string, tidak kosong, dan maksimal 1.000 karakter.
  * Request dibatasi 30 permintaan per menit per alamat IP.

---

### 3. Rekomendasi Teknologi & Model Spesifik

* **Model Spesifik (Satu Model: *Transformer / Fine-tuned IndoBERT*):**
  * Menggunakan **IndoBERT** (`indobenchmark/indobert-base-p1`) yang sudah di-*fine-tune* untuk klasifikasi sentimen biner (Positif/Negatif).
  * Model dimuat sekali oleh pipeline inference dari folder `results/final_model/`.
  * Tidak ada model kedua dan tidak ada dukungan bahasa lain.
  * *Alasan:* Model berbasis Transformer memberikan performa deep learning terbaik untuk pemahaman konteks teks dibandingkan LSTM konvensional, dan satu model menyederhanakan pipeline, evaluasi, serta pemeliharaan.

* **Backend (Sesuai Permintaan):**
  * **Django (Python):** Menangani routing web, endpoint inference `/api/predict/`, database SQLite, serta integrasi *inference pipeline* Hugging Face Transformers / PyTorch.

* **Frontend (Implementasi):**
  * **Django Templates + CSS custom properties + JavaScript Fetch API:**
    * *Alasan:* Sangat natural diintegrasikan langsung dengan Django tanpa perlu setup SPA (Single Page Application) yang rumit seperti React/Vue, membuat pengembangan lebih cepat, ringan, dan mudah dikelola dalam satu repository monolitik. Fetch API dipakai untuk interaksi *asynchronous* (kirim teks → tampil hasil tanpa *reload* halaman), lengkap dengan state loading dan error.

---

### 4. Alur & Fitur Utama
1. **Halaman Antarmuka Web (UI):**
   * Kotak teks (*Textarea*) untuk memasukkan ulasan berbahasa Indonesia.
   * Tombol "Analisis Sentimen".
2. **Hasil Prediksi (Output):**
   * Label Sentimen (**Positif** atau **Negatif**).
   * Skor Keyakinan (*Confidence Score* dalam bentuk persentase, misal: 98.5%).
   * Waktu inferensi.

---

### 5. Kriteria Keberhasilan (Acceptance Criteria)
* Backend Django menyediakan endpoint `/api/predict/` yang memvalidasi input Bahasa Indonesia dan mengembalikan label, skor keyakinan, serta waktu inferensi.
* Tanpa artefak model, API mengembalikan `503`; tidak ada prediksi mock.
* Frontend responsif, menerima input teks Bahasa Indonesia, menolak teks non-Indonesia, dan menampilkan hasil prediksi tanpa *reload* halaman dengan state loading serta error.
