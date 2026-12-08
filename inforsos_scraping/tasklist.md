# Product Requirement Document (PRD)
## Web Sistem Prediksi Analisis Sentimen (Deep Learning / LLM)

### 1. Tujuan Produk (Product Goals)
Membangun aplikasi web interaktif berbasis Django untuk menganalisis sentimen ulasan (Google Play Store) secara *real-time* menggunakan model Deep Learning / Transformer (LLM) berbahasa Indonesia dan Inggris.

---

### 2. Spesifikasi Bahasa & Dataset
* **Pilihan Bahasa Teks:**
  * Mendukung input dalam **Bahasa Indonesia (ID)** dan **Bahasa Inggris (ENG)**.
  * (Opsional/Pengembangan lanjutan: Deteksi bahasa otomatis atau tombol pilihan manual ID/ENG).
* **Dataset (40.000 data seimbang):**
  * Total 40.000 ulasan Play Store.
  * **Bintang 5** → Positif (20.000 data).
  * **Bintang 1** → Negatif (20.000 data).
  * Terdistribusi seimbang untuk mencegah bias model.

---

### 3. Rekomendasi Teknologi & Model Spesifik

* **Model Spesifik (Rekomendasi: *Transformer / Fine-tuned LLM*):**
  * **Untuk Bahasa Indonesia:** Menggunakan **IndoBERT** (`indobenchmark/indobert-base-p1`) yang di-*fine-tune* khusus untuk klasifikasi sentimen biner (Positif/Negatif).
  * **Untuk Bahasa Inggris (atau Multilingual):** Menggunakan **DistilBERT** (`distilbert-base-uncased`) atau **RoBERTa-base** yang ringan dan cepat untuk inferensi.
  * *Alasan:* Model berbasis Transformer memberikan performa deep learning terbaik untuk pemahaman konteks teks dibandingkan LSTM konvensional.

* **Backend (Sesuai Permintaan):**
  * **Django (Python):** Menangani routing web, manajemen database (jika ada riwayat prediksi), serta integrasi *inference pipeline* Hugging Face Transformers / PyTorch.

* **Frontend (Rekomendasi):**
  * **Django Templates + Tailwind CSS (atau Bootstrap):**
    * *Alasan:* Sangat natural diintegrasikan langsung dengan Django tanpa perlu setup SPA (Single Page Application) yang rumit seperti React/Vue, membuat pengembangan lebih cepat, ringan, dan mudah dikelola dalam satu repository monolitik. Dilengkapi JavaScript (Fetch API) untuk interaksi *asynchronous* (kirim teks → tampil hasil tanpa *reload* halaman).

---

### 4. Alur & Fitur Utama
1. **Halaman Antarmuka Web (UI):**
   * Pilihan bahasa/model (ID / ENG).
   * Kotak teks (*Textarea*) untuk memasukkan ulasan.
   * Tombol "Analisis Sentimen".
2. **Hasil Prediksi (Output):**
   * Label Sentimen (**Positif** atau **Negatif**).
   * Skor Keyakinan (*Confidence Score* dalam bentuk persentase, misal: 98.5%).
   * Waktu inferensi.

---

### 5. Kriteria Keberhasilan (Acceptance Criteria)
* Dataset 40.000 terbagi rata (20k bintang 5 & 20k bintang 1) dan telah melalui tahap *preprocessing* (cleaning, tokenization).
* Model Deep Learning/LLM berhasil dilatih (*trained*) dengan metrik evaluasi yang baik.
* Aplikasi web responsif, menerima input teks, dan mengembalikan hasil prediksi sentimen secara akurat sesuai ketentuan.