# Urutan Pengerjaan & Integrasi Antislop
## Sistem Prediksi Analisis Sentimen (Django + Inference IndoBERT)

> **Cakupan:** tasklist ini mencakup pengujian API dan inference, UI/UX, kualitas kode, serta deployment dan dokumentasi aplikasi web prediksi sentimen. Kriteria yang diuji mengacu pada Acceptance Criteria di `tasklist.md`.

---

## Tahap 1: Testing & Quality Assurance

### 1.1 Pengujian Fungsional
- [x] Unit test untuk API: teks kosong, whitespace, JSON rusak, tipe salah, terlalu panjang, teks Inggris/non-Indonesia ditolak, bahasa tidak didukung, model absen, sukses, method salah, rate limit.
- [x] Unit test pemetaan probabilitas biner dan deteksi bahasa.
- [x] Seluruh unit test lulus (18 test, `python manage.py test`).

### 1.2 Pengujian UI/UX (Delivery Gate)
- [x] Tidak ada em dash di teks.
- [x] Responsif di mobile tanpa overflow horizontal.
- [x] Tidak ada statistik tanpa sumber nyata.
- [x] Kontras teks memenuhi WCAG AA.
- [x] State loading dan error tampil saat permintaan berjalan atau gagal.

### 1.3 Pengujian Kode & Komentar (Antislop-Code)
- [x] Komentar menambah informasi yang tidak ditunjukkan kode.
- [x] Tidak ada komentar dekoratif.
- [x] Tidak ada duplikasi modul inference.

---

## Tahap 2: Deployment & Dokumentasi

### 2.1 Deployment
- [x] Gunicorn tersedia di `requirements.txt` dan perintah menjalankannya dengan satu worker sudah ditulis di README.

### 2.2 Dokumentasi
- [x] Dokumentasi API diperbarui (`API_DOCS.md`): `language`, batas input, kode 400/429/503, serta penempatan artefak model di `results/final_model/`.
- [x] README memuat langkah menjalankan aplikasi, pengujian API, dan penempatan artefak model di `results/final_model/`.
