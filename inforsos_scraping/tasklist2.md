# Urutan Pengerjaan & Integrasi Antislop
## Sistem Prediksi Analisis Sentimen (Django + Deep Learning/LLM)

---

## Tahap 1: Persiapan Dataset & Preprocessing (40.000 Data Seimbang)

### 1.1 Pengumpulan & Balancing Data
- [x] Kumpulkan ulasan Google Play Store.
- [x] **Prinsip Antislop (R-17, R-18):** Gunakan data nyata saja. Jangan pernah membuat data palsu atau statistik imajiner untuk mengisi kekosongan.
- [x] Filter ketat: **20.000 data bintang 5** (label Positif) dan **20.000 data bintang 1** (label Negatif).
- [x] Abaikan bintang 2, 3, dan 4 untuk menjaga batas sentimen yang tegas.

### 1.2 Data Cleansing & Preprocessing
- [x] Pembersihan teks (hapus karakter khusus, duplikat, noise).
- [x] Tokenisasi sesuai kebutuhan model Transformer.
- [x] Pisahkan dataset untuk Bahasa Indonesia (ID) dan Bahasa Inggris (ENG).

---

## Tahap 2: Training & Fine-Tuning Model Deep Learning / LLM

### 2.1 Setup Lingkungan ML
- [x] Instalasi PyTorch dan Hugging Face Transformers.
- [x] Konfigurasi GPU/CUDA (jika tersedia) untuk akselerasi training.

### 2.2 Pemilihan & Fine-Tuning Model
- [x] **Bahasa Indonesia:** Fine-tuning **IndoBERT** (`indobenchmark/indobert-base-p1`).
- [x] **Bahasa Inggris:** Fine-tuning **DistilBERT** (`distilbert-base-uncased`) atau **RoBERTa-base**.
- [x] Latih dengan pembagian data train/validation/test.
- [x] Evaluasi metrik (Akurasi, F1-Score, Precision, Recall).
- [x] Simpan artifak model (*model weights* dan *tokenizer*) untuk deployment.

---

## Tahap 3: Pengembangan Backend Django

### 3.1 Struktur Proyek Django
- [x] Konfigurasi `settings.py`, `urls.py`, dan `wsgi.py`.
- [x] Siapkan *virtual environment* (`inforsos/`).
- [x] Atur database (`db.sqlite3` atau PostgreSQL untuk produksi).

### 3.2 Integrasi Inference Pipeline
- [x] Buat modul utilitas untuk memuat model IndoBERT/DistilBERT ke memori server.
- [x] Buat endpoint/view Django yang menerima input teks dan mengembalikan hasil prediksi.
- [x] **Prinsip Antislop-Code:** Hindari komentar yang merely mengulang apa yang dilakukan kode. Contoh:
  - ❌ `# Function to predict sentiment`
  - ✅ `# Returns sentiment label and confidence score for a given review text`

### 3.3 API Endpoint
- [x] Endpoint `/api/predict/` menerima JSON input `{ "text": "...", "language": "id|eng" }`.
- [x] Returns: `{ "label": "Positif|Negatif", "confidence": 0.985, "latency": "0.23s" }`

---

## Tahap 4: Pengembangan Frontend dengan Integrasi Antislop

### 4.1 Desain UI/UX (Mengikuti antislop-ui)
- [x] **Palet Warna:** Menggunakan palet warna kustom yang sudah ditentukan (bukan default gradient AI):
  - **Background:** `#101828` (warna dasar gelap yang solid)
  - **Surface:** `#1E293B` (warna untuk kartu/container/komponen)
  - **Primary:** `#2563EB` (warna utama untuk tombol/CTA interaktif)
  - **Accent:** `#38BDF8` (warna aksen untuk sorotan, border aktif, indikator fokus)
  - **Text:** `#F8FAFC` (warna teks utama yang cerah dan mudah dibaca)
- [x] **Token CSS:** Definisikan sebagai CSS Custom Properties (`--bg-main`, `--surface`, `--primary`, `--accent`, `--text-main`) pada file CSS utama atau konfigurasi Tailwind.
- [x] **Validasi Kontras:** Pastikan kombinasi teks `#F8FAFC` di atas background `#101828` dan surface `#1E293B` memenuhi rasio kontras minimum WCAG AA (4.5:1).
- [x] **Dosis Kaca (Glassmorphism):** Maksimum 1-2 elemen, bukan di semua komponen (R-10).
- [x] **Border Radius:** Gunakan secara konsisten dan sengaja, bukan semua elemen berbentuk pil (R-11).
- [x] **Shadow & Glow:** Gunakan sebagai penanda elevasi, bukan default untuk semua elemen (R-12, R-13).
- [x] **Responsif:** Pastikan tata letak berfungsi di mobile (R-03), tanpa overflow horizontal.
- [x] **Navigasi:** Setiap tautan memiliki destinasi nyata, bukan *dead links* (R-24).
- [x] **UI States:** Sediakan Empty, Loading, dan Error states (R-27).
- [x] **Aksesibilitas:** Kontras warna memenuhi WCAG AA (R-25), navigasi keyboard berfungsi (R-32).

### 4.2 Copywriting & Teks (Mengikuti antislop-copywriting)
- [x] **Hindari em dash (`—`)** dalam teks apa pun (R-02). Gunakan koma, titik, atau tanda baca lain yang sesuai.
- [x] **CTAs Spesifik:** Jangan gunakan "Get Started" atau "Learn More" generik. Gunakan teks yang menjelaskan tindakan nyata, misalnya "Analisis Sentimen" atau "Prediksi Sekarang".
- [x] **Hindari Buzzwords:** Jangan gunakan kata-kata seperti "AI Powered", "Revolutionary", "Seamless", "Cutting-edge" (R-16).
- [x] **Suara Alami:** Tulislah seperti manusia, bukan seperti mesin. Hindari frasa AI seperti "Let's dive in", "Here's what you need to know", "I hope this helps!" (R-36).
- [x] **Tidak Ada Klaim Palsu:** Jangan tampilkan statistik atau testimonial yang tidak terverifikasi (R-17, R-18, R-36).

### 4.3 Interaksi JavaScript
- [x] Gunakan **Fetch API** untuk pengiriman teks secara asinkron tanpa reload halaman.
- [x] Tampilkan *loading state* yang jelas saat prediksi sedang diproses.
- [x] Tampilkan hasil dengan label (Positif/Negatif), skor keyakinan, dan waktu proses.

---

## Tahap 5: Testing & Quality Assurance

### 5.1 Pengujian Fungsional
- [x] Uji input teks untuk berbagai kasus (ulasan pendek, panjang, dengan emoji, dll.).
- [x] Verifikasi bahwa model mengembalikan hasil yang konsisten melalui unit test (`inforsos_scraping/tests.py`).

### 5.2 Pengujian UI/UX (Delivery Gate)
- [x] Jalankan *Delivery Gate* dari antislop-core:
  - [x] Tidak ada em dash di teks (R-02)
  - [x] Responsif di mobile tanpa broken layout (R-03)
  - [x] Tidak ada statistik tanpa sumber nyata (R-17)
  - [x] Tidak ada testimonial fiktif (R-18)
  - [x] Semua navigasi memiliki tujuan nyata (R-24)
  - [x] Kontras warna memenuhi WCAG AA (R-25)
  - [x] Semua kontrol interaktif berfungsi atau dihapus (R-26)
  - [x] Empty/Loading/Error states ada dan informatif (R-27)
  - [x] Keyboard navigation berfungsi (R-32)

### 5.3 Pengujian Kode & Komentar (Antislop-Code)
- [x] Setiap komentar menambah informasi yang tidak sudah ditunjukkan kode (R-31)
- [x] Tidak ada komentar dekoratif (`// ============`)
- [x] Tidak ada penulisan ulang yang jelas (`// Initialize variable` di atas `let x = 0`)
- [x] Tidak ada emoji dekoratif dalam komentar
- [x] Komentar dibaca alami dan pendek

---

## Tahap 6: Deployment & Dokumentasi

### 6.1 Deployment
- [x] Konfigurasi server (Django + Gunicorn/nginx).
- [x] Pastikan model ter-load dengan benar di production.

### 6.2 Dokumentasi
- [x] Dokumentasikan cara penggunaan API (`inforsos_scraping/API_DOCS.md`).
- [x] Sertakan contoh request dan response.
- [x] **Prinsip Antislop-Copywriting:** Dokumentasi harus jelas, spesifik, dan bebas dari jargon AI.
