# Sistem Prediksi Analisis Sentimen

Aplikasi Django untuk memprediksi sentimen ulasan aplikasi (Positif atau Negatif) memakai satu model Transformer IndoBERT untuk teks Bahasa Indonesia. Halaman utama menerima teks ulasan, mengirimnya ke endpoint `/api/predict/`, lalu menampilkan label, skor keyakinan, dan waktu proses.

Repository ini memuat aplikasi Django dan pipeline inference. Artefak model IndoBERT diletakkan di `results/final_model/`.

## Yang perlu disiapkan

- Python 3.12 (64-bit)
- Git
- Koneksi internet untuk mengunduh dependensi (PyTorch berukuran ratusan MB)

Virtualenv `venv/`, database `db.sqlite3`, dan folder `results/` tidak ikut masuk repository. Artefak model IndoBERT diletakkan di `results/final_model/`.

## Menjalankan di Linux atau macOS

```bash
git clone <URL-REPO> inforsos-project
cd inforsos-project

python3.12 -m venv venv
source venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

cd inforsos
python manage.py migrate
python manage.py runserver
```

Buka `http://127.0.0.1:8000/` di browser.

Untuk CPU saja di Linux, PyTorch bisa diinstal dari indeks khusus agar tidak menarik paket CUDA:

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

### Menjalankan dengan Gunicorn

`runserver` hanya untuk pengembangan. Untuk pemakaian bersama, jalankan Gunicorn dengan satu worker supaya model tidak dimuat berkali-kali ke RAM:

```bash
cd inforsos
DJANGO_DEBUG=false DJANGO_ALLOWED_HOSTS=127.0.0.1,localhost \
  ../venv/bin/gunicorn views.wsgi:application \
  --workers 1 --bind 0.0.0.0:8000 --timeout 120
```

`--timeout 120` diperlukan karena permintaan pertama memuat model sekitar 500 MB.

Jika punya GPU NVIDIA dan ingin akselerasi, ganti `cpu` dengan `cu121` atau versi CUDA yang sesuai.

## Menjalankan di Windows

Jalankan di PowerShell dari folder hasil clone:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

cd inforsos
python manage.py migrate
python manage.py runserver
```

Buka `http://127.0.0.1:8000/` di browser. Saat Windows Firewall bertanya, pilih Allow untuk jaringan privat.

Catatan Windows:

- Jika aktivasi gagal dengan pesan `running scripts is disabled on this system`, jalankan `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` lalu ulangi aktivasi.
- Di CMD, aktifkan virtualenv dengan `venv\Scripts\activate.bat`.
- Jangan menulis `torch==2.15.0+cpu` di `requirements.txt`. Sufiks `+cpu` hanya tersedia di indeks PyTorch untuk Linux.
- Jika muncul error path terlalu panjang, clone ke folder pendek seperti `C:\projects\inforsos`.

## Struktur project

```
inforsos-project/
├── venv/                         # virtualenv, tidak masuk git
├── requirements.txt              # dependensi runtime
└── inforsos/
    ├── manage.py
    ├── db.sqlite3                # dibuat oleh migrate
    ├── predictor.py              # salinan modul inference
    ├── API_DOCS.md
    └── views/
        ├── settings.py
        ├── urls.py
        ├── views.py
        ├── predictor.py          # inference yang dipakai Django
        ├── tests.py
        └── templates/index.html
```

## Menguji API

Dari terminal lain, tanpa perlu mengaktifkan virtualenv:

```bash
curl -X POST http://127.0.0.1:8000/api/predict/ \
  -H "Content-Type: application/json" \
  -d '{"text":"Aplikasi ini sangat membantu"}'
```

Di PowerShell:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/predict/" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"text":"Aplikasi ini sangat membantu"}'
```

Contoh respons:

```json
{"label": "Positif", "confidence": 98.5, "latency": "0.213s"}
```

Menjalankan unit test:

```bash
cd inforsos
python manage.py test
```

## Status model

Folder `results/final_model` belum ada di repository. Tanpa folder itu, endpoint `/api/predict/` mengembalikan `503` dan UI menampilkan status model belum tersedia. Tidak ada prediksi pengganti.

Untuk memakai model:

1. Letakkan artefak model IndoBERT yang sudah di-fine-tune di `inforsos/results/final_model/`.
2. Pastikan folder memuat konfigurasi model dan tokenizer.
3. Restart `runserver`.

Pipeline inference hanya memerlukan dependensi yang tercantum di `requirements.txt`.

## Troubleshooting

| Masalah | Penyebab dan solusi |
| --- | --- |
| `ModuleNotFoundError: torch` atau `django` | Virtualenv belum aktif, atau paket diinstal sebelum aktivasi. Aktifkan venv lalu instal ulang. |
| `Activate.ps1 cannot be loaded` | Kebijakan eksekusi PowerShell. Jalankan `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`. |
| `That port is already in use` | Ganti port dengan `python manage.py runserver 8080`. |
| `ALLOWED_HOSTS` error saat diakses dari perangkat lain | Jalankan `python manage.py runserver 0.0.0.0:8000` dan tambahkan IP laptop ke `ALLOWED_HOSTS` di `settings.py`. |
| Halaman terbuka tetapi hasil selalu error | Periksa log di terminal server, biasanya masalah import atau body request. |
| Model belum tersedia atau prediksi mengembalikan 503 | Artefak model belum ada di `results/final_model/`. Letakkan artefak model di sana lalu restart server. |

## Referensi

- Dokumentasi endpoint: `inforsos/API_DOCS.md`
- Rencana kerja dan checklist: `inforsos/tasklist.md` dan `inforsos/tasklist2.md`
