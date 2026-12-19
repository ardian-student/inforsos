# API Documentation: Prediksi Analisis Sentimen

Endpoint JSON untuk memprediksi sentimen ulasan berbahasa Indonesia. Hanya tersedia dua label: **Positif** dan **Negatif**. Sentimen netral tidak ditampilkan; skor dihitung ulang dari probabilitas positif dan negatif.

## Endpoint: Prediksi Sentimen

- **URL:** `/api/predict/`
- **Method:** `POST`
- **Content-Type:** `application/json`

### Request Body

```json
{
  "text": "Aplikasi ini sangat membantu dan mudah digunakan.",
  "language": "id"
}
```

- `text` wajib, string, maksimal 1.000 karakter.
- `language` opsional, default `id`. Nilai selain `id` ditolak.
- Teks yang terdeteksi bukan Bahasa Indonesia ditolak. Teks pendek (di bawah 20 karakter) dilewati dari deteksi agar tidak salah tolak.

### Response 200 OK

```json
{
  "label": "Positif",
  "confidence": 93.42,
  "latency": "0.150s"
}
```

`confidence` adalah persentase keyakinan untuk label yang dipilih setelah renormalisasi `P(pos) / (P(pos) + P(neg))`.

### Error

| Status | Kondisi | Contoh body |
| --- | --- | --- |
| `400` | JSON tidak valid, `text` kosong/bukan string, lebih dari 1.000 karakter, `language` tidak didukung, atau teks bukan Bahasa Indonesia | `{"error": "Teks ulasan wajib diisi."}` |
| `429` | Lebih dari 30 permintaan per menit dari satu alamat IP | `{"error": "Terlalu banyak permintaan. Coba lagi sebentar."}` |
| `503` | Model belum tersedia | `{"error": "Model sentimen belum tersedia. Letakkan artefak model di results/final_model/."}` |
| `500` | Kesalahan internal, detail hanya dicatat di log server | `{"error": "Terjadi kesalahan saat memproses prediksi."}` |

### Catatan CSRF

Endpoint ini bersifat stateless dan tidak memakai sesi atau cookie autentikasi, sehingga CSRF dinonaktifkan khusus untuk `/api/predict/`. Permintaan dari browser tetap mengirim header `X-CSRFToken` bila cookie tersedia.

### Contoh curl

```bash
curl -X POST http://127.0.0.1:8000/api/predict/ \
  -H "Content-Type: application/json" \
  -d '{"text":"Aplikasi ini sangat membantu","language":"id"}'
```

## Menyiapkan Model

Model tidak disertakan di repository. Letakkan artefak model IndoBERT (`indobenchmark/indobert-base-p1`) yang sudah di-fine-tune di:

```
inforsos/results/final_model/
```

Folder tersebut harus memuat konfigurasi model dan tokenizer. Tanpa folder itu, endpoint mengembalikan `503`.

## Menjalankan Server

```bash
cd inforsos
python manage.py runserver
```
