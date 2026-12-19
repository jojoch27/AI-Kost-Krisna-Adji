# Klasifikasi Intent Chatbot – Kost Krisna Aji

Modul klasifikasi intent untuk chatbot Kost Krisna Aji (divisi AI). Pertanyaan calon penyewa diklasifikasikan ke salah satu intent FAQ, lalu chatbot mengembalikan jawaban yang sudah terverifikasi dari dataset. Jika model tidak yakin, pertanyaan dialihkan ke RAG atau ke kontak pengelola.

## Masalah
Calon penyewa sering menanyakan hal yang sama (tarif, fasilitas, aturan, booking) dengan kalimat berbeda. Pengelola harus membalas manual lewat WhatsApp. Klasifikasi intent memetakan berbagai variasi kalimat ke satu fakta yang sama sehingga jawaban konsisten dan akurat.

## Data
| File | Isi | Sumber |
|---|---|---|
| `data/kos_faq_dataset.csv` | 121 pertanyaan (31 intent F01–F32, kolom `jenis` = asli/variasi) | Tim Data Science |
| `data/intent_tambahan.csv` | 31 contoh intent non-FAQ: `sapaan` (6), `terima_kasih` (5), dan `fallback` (20) | Dibuat tim AI |
| `data/variasi_tambahan.csv` | 253 variasi pertanyaan tambahan (5–11 per intent), hanya untuk melatih klasifikasi intent | Dibuat tim AI |
| `data/uji_unseen.csv` | 48 pertanyaan baru yang tidak ada di data latih (38 in-scope + 10 di luar topik → `fallback`) | Dibuat tim AI untuk pengujian |

- **Label intent** = `id_fakta` (bukan `kategori`), supaya hasil klasifikasi langsung menunjuk ke satu jawaban.
- **Variasi tambahan** hanya berisi pertanyaan, bukan fakta baru: jawabannya tetap diambil dari dataset FAQ tim Data Science. Variasi mencakup bahasa santai, singkatan, dan salah ketik (`brp`, `nginep`, `kost`, `wa`).
- **Pencegahan kebocoran data uji:** setiap variasi dicek kemiripannya (cosine similarity TF-IDF karakter) terhadap `uji_unseen.csv`. Variasi dengan kemiripan ≥ 0.75 ditulis ulang, sehingga kemiripan tertinggi sekarang < 0.75.
- **Perbandingan dengan dataset FAQ:** tidak ada pertanyaan yang sama persis dengan `kos_faq_dataset.csv` (setelah normalisasi). Sebanyak 24 dari 253 variasi cukup mirip (kemiripan ≥ 0.75) dengan pertanyaan FAQ, dan semuanya berlabel intent yang sama. Label variasi juga dicek agar tidak bertentangan dengan label FAQ.
- **Intent `fallback`** dilatih dari contoh pertanyaan yang jawabannya tidak ada di dataset: hewan peliharaan, topik kos yang belum ada faktanya (merokok, masak di kamar), dan topik di luar kos. Beberapa contoh sengaja memakai kata yang mirip pertanyaan kos (`harga emas hari ini`, `sekarang jam berapa`) agar model tidak hanya mengandalkan kata kunci. Pertanyaan berintent `fallback` diteruskan ke RAG. Kemiripan tertingginya dengan data uji 0.60.
- **Jawaban** diambil dari baris `jenis = asli` tiap intent. Intent berstatus `perlu konfirmasi` (F22, F30) diberi catatan agar penyewa mengecek ulang ke pengelola.

## Preprocessing (`preprocessing.py`, ditulis oleh notebook)
1. Lowercase dan hapus tanda baca.
2. Normalisasi kata tidak baku/singkatan (`kost→kos`, `brp→berapa`, `gak→tidak`, `cowok→putra`, `wa→whatsapp`, `uang muka→dp`, dll).
3. Stemming Sastrawi (opsional, diuji sebagai konfigurasi E).

## Perbandingan Model
Lima konfigurasi model diuji pada dua versi data latih (FAQ saja vs FAQ + variasi tambahan) dengan metrik yang sama:
- **LOOCV** (Leave-One-Out) pada data latih. Dipakai karena ada intent dengan hanya 2 contoh (F11) di dataset FAQ, sehingga split train/test biasa akan menghilangkan intent itu dari salah satu sisi.
- **Data uji unseen** (48 pertanyaan yang tidak ada di data latih): akurasi tanpa threshold (hanya in-scope), serta akurasi dan macro-F1 dengan threshold fallback (termasuk 10 pertanyaan di luar topik).

Karena ukuran data latih berbeda, LOOCV antar-versi data tidak bisa dibandingkan langsung. Perbandingan yang adil antar-versi ada di kolom data uji unseen.

| Data latih | Model | LOOCV Akurasi | LOOCV Macro-F1 | Unseen Akurasi (tanpa threshold) | Threshold | Unseen Akurasi (+fallback) | Unseen Macro-F1 (+fallback) |
|---|---|---:|---:|---:|---:|---:|---:|
| FAQ (152) | A – Naive Bayes, TF-IDF kata | 0.362 | 0.330 | 0.684 | 0.00 | 0.708 | 0.623 |
| FAQ (152) | B – Logistic Regression, TF-IDF kata | 0.507 | 0.498 | 0.658 | 0.00 | 0.646 | 0.607 |
| FAQ (152) | C – Logistic Regression, kata + karakter | 0.664 | 0.652 | 0.658 | 0.00 | 0.646 | 0.587 |
| FAQ (152) | D – Linear SVM, kata + karakter | 0.678 | 0.683 | 0.789 | 0.29 | 0.792 | 0.761 |
| FAQ (152) | E – Linear SVM, kata + karakter + stemming | 0.664 | 0.675 | 0.816 | 0.30 | 0.792 | 0.769 |
| FAQ + variasi (405) | A – Naive Bayes, TF-IDF kata | 0.756 | 0.767 | 0.947 | 0.00 | 0.875 | 0.914 |
| FAQ + variasi (405) | B – Logistic Regression, TF-IDF kata | 0.785 | 0.796 | 0.947 | 0.11 | 0.875 | 0.921 |
| FAQ + variasi (405) | C – Logistic Regression, kata + karakter | 0.844 | 0.849 | 0.974 | 0.54 | 0.938 | 0.947 |
| **FAQ + variasi (405)** | **D – Linear SVM, kata + karakter** | **0.852** | **0.853** | 0.974 | 0.68 | **0.979** | **0.984** |
| FAQ + variasi (405) | E – Linear SVM, kata + karakter + stemming | 0.842 | 0.843 | 1.000 | 0.72 | 0.938 | 0.951 |

Jumlah data latih sudah termasuk intent `sapaan`, `terima_kasih`, dan `fallback` (total 34 intent).

**Model terpilih: D (Linear SVM, TF-IDF kata 1–2 gram + karakter 2–5 gram) dengan data FAQ + variasi, threshold 0.68.**

Temuan:
- Menambah variasi pertanyaan adalah perbaikan terbesar: macro-F1 data uji naik dari 0.761 ke 0.984 untuk model yang sama.
- N-gram karakter konsisten membantu karena tahan terhadap salah ketik dan variasi imbuhan (`ngekos`, `nginep`, `kenceng`).
- Stemming tidak membantu pada data sekecil ini karena menghilangkan sebagian pembeda antar-intent.
- Melatih intent `fallback` membuat pertanyaan di luar topik dikenali dengan yakin. Contohnya, "boleh bawa kucing?" sebelumnya terbaca F13 (tamu menginap) dengan confidence 0.729, hanya 0.001 di bawah threshold lama. Sekarang terbaca `fallback` dengan confidence 0.853, sedangkan F13 turun ke 0.048. Kesepuluh pertanyaan di luar topik pada data uji terklasifikasi benar, termasuk hewan yang tidak ada di data latih ("boleh pelihara kelinci gak kak").
- Satu-satunya kesalahan tersisa: "ada promo sewa 3 bulanan?" terbaca F03 (tarif 1 bulan), seharusnya F04.

## Keterbatasan
- Variasi tambahan dan data uji ditulis oleh tim yang sama, jadi gaya bahasanya mirip dan skor di atas kemungkinan optimistis. Sebaiknya kumpulkan 30–50 pertanyaan dari calon penyewa atau anggota tim lain sebagai data uji independen.
- Model dan threshold dipilih dari data uji yang sama (48 pertanyaan, 10 di luar topik), jadi skor 0.984 bukan hasil uji yang sepenuhnya independen.
- Intent `fallback` hanya mengenal jenis topik yang ada di contohnya. Topik di luar kos yang sangat berbeda tetap bergantung pada threshold dan RAG sebagai lapisan kedua. Jika suatu topik nanti punya fakta di dataset (misalnya aturan hewan peliharaan), contoh `fallback` yang terkait harus dihapus atau dipindah ke intent barunya.
- Intent F11 (akses 24 jam), F12 (jam malam), F13 (tamu menginap) saling tumpang tindih, tetapi jawabannya mirip sehingga dampak salah klasifikasi kecil.

## Alur Chatbot
```
pesan → preprocessing → Linear SVM → intent + confidence
   ├─ intent FAQ/percakapan dan confidence ≥ threshold
   │     → jawaban dari jawaban_intent.json (+ catatan jika "perlu konfirmasi")
   └─ intent = fallback, atau confidence < threshold
         → KosRAGEngine.answer() (FAISS + Gemini)
             └─ RAG tidak aktif / error → arahkan ke WhatsApp pengelola
```

Nomor WhatsApp pengelola tidak ditulis di kode. `chatbot.py` dan `rag_engine.py` mengambilnya dari fakta berkategori `kontak` (F27) di dataset, jadi jika nomornya berubah cukup perbarui `data/kos_faq_dataset.csv`.

## Cara Menjalankan
Yang dibutuhkan hanya `pipeline_intent.ipynb` dan folder `data/` di folder yang sama, serta Python 3.10 atau lebih baru.

1. Buka `pipeline_intent.ipynb` (Jupyter atau VS Code) lalu jalankan semua sel (Run All). Sel pertama memasang library yang dibutuhkan.
2. Notebook memuat data, melakukan EDA dan preprocessing, melatih dan membandingkan 10 kombinasi model, menyimpan model terbaik, lalu menulis `preprocessing.py`, `chatbot.py`, dan `app.py`. Tahap LOOCV memakan waktu sekitar 3–5 menit.
3. Uji chatbot atau jalankan API dari folder yang sama:
   ```bash
   python chatbot.py               # uji interaktif di terminal
   uvicorn app:app --reload        # REST API di http://127.0.0.1:8000/docs
   ```

Jika dataset FAQ diperbarui tim Data Science, cukup ganti `data/kos_faq_dataset.csv` lalu jalankan ulang notebook.

### Endpoint
Format request dan response `/api/v1/chat` mengikuti kontrak di PRD Full-stack (bagian 8.1), sehingga backend Express bisa memanggilnya tanpa perubahan kode.

| Method | Path | Body | Keterangan |
|---|---|---|---|
| GET | `/health` | – | Status API, RAG aktif atau tidak, threshold, jumlah intent |
| POST | `/api/v1/chat` | `{"session_id": "...", "message": "...", "available_rooms": 2}` | Jawaban chatbot. Endpoint default yang dipanggil backend Express. `session_id` dan `available_rooms` opsional |
| POST | `/chat` | sama dengan di atas | Alias dari `/api/v1/chat` |
| POST | `/predict` | `{"message": "..."}` | Top-3 intent beserta confidence, tanpa jawaban |

Contoh respons `/api/v1/chat`:
```json
{
  "status": "success",
  "session_id": "sess_98a7bc",
  "intent": "F03",
  "confidence": 0.9991,
  "reply": "Rp1.500.000 per bulan untuk sewa 1 bulan.",
  "is_out_of_context": false,
  "sumber_jawaban": "intent",
  "perlu_konfirmasi": false,
  "kandidat": [{"intent": "F03", "confidence": 0.9991}, ...]
}
```
- `status`, `intent`, `confidence`, `reply`, `is_out_of_context` adalah field kontrak PRD. Backend Express memakai `reply` sebagai teks balasan.
- `is_out_of_context` bernilai `true` jika tidak ada data yang bisa menjawab (pesan fallback ke WhatsApp pengelola, atau RAG tidak menemukan konteks).
- `sumber_jawaban`, `perlu_konfirmasi`, `kandidat` adalah field tambahan untuk log dan debugging.

### Integrasi dengan Website
Sesuai PRD, alurnya: frontend → backend Express (`POST /api/v1/chat`) → API ini. Frontend tidak memanggil API ini secara langsung, sehingga API ini tidak membuka CORS.

Di `backend/.env` website, cukup atur:
```
AI_SERVICE_URL=http://localhost:8000
AI_MOCK_MODE=false
```

### Integrasi RAG
RAG bersifat opsional. Jika `rag_engine.py` (dibuat rekan divisi AI) diletakkan di folder yang sama dengan notebook, `app.py` otomatis memuatnya:
- Buat file `.env` di folder yang sama berisi `GEMINI_API_KEY=...`, lalu jalankan `uvicorn` dari folder itu.
- Pertanyaan dengan intent yakin dijawab langsung dari dataset, tanpa memanggil API Gemini (lebih cepat dan hemat kuota).
- Pertanyaan yang tidak yakin diteruskan ke `KosRAGEngine.answer()`, beserta `available_rooms` jika dikirim oleh Full-stack.
- Jika `GEMINI_API_KEY` belum di-set atau API error (misalnya kuota 429), chatbot tetap berjalan dan mengarahkan ke WhatsApp pengelola. Status RAG terlihat di `GET /health` (`rag_aktif`).

Field `sumber_jawaban` di respons `/chat` bernilai `intent`, `rag`, atau `default`, sehingga bisa dipakai untuk log/monitoring.

## Sumber Data, Library, dan API

### Data
| Item | Sumber |
|---|---|
| `data/kos_faq_dataset.csv` | Tim Data Science A26-CS245: https://github.com/Hisyam-L/Capstone_Projek_Data_Science |
| `data/intent_tambahan.csv`, `data/variasi_tambahan.csv`, `data/uji_unseen.csv` | Dibuat sendiri oleh tim AI A26-CS245 |
| Jumlah kamar kosong (`available_rooms`) | Dikirim backend website: https://github.com/Abidzan12/Website-Kost-Krisna-aji |

### API model
| Item | Kegunaan | Sumber |
|---|---|---|
| Gemini API, `gemini-embedding-001` | Embedding fakta dan pertanyaan untuk RAG | https://ai.google.dev/gemini-api/docs |
| Gemini API, `gemini-3.5-flash-lite` | Menyusun jawaban RAG | https://ai.google.dev/gemini-api/docs |

### Library
| Library | Kegunaan | Sumber |
|---|---|---|
| scikit-learn | TF-IDF, model klasifikasi, dan evaluasi | https://scikit-learn.org |
| Sastrawi | Stemming bahasa Indonesia (konfigurasi E) | https://pypi.org/project/Sastrawi/ |
| pandas | Membaca dan mengolah data | https://pandas.pydata.org |
| NumPy | Operasi numerik | https://numpy.org |
| SciPy | Softmax untuk menghitung confidence | https://scipy.org |
| Matplotlib | Grafik di notebook | https://matplotlib.org |
| joblib | Menyimpan dan memuat model | https://joblib.readthedocs.io |
| FAISS (`faiss-cpu`) | Mencari fakta yang relevan untuk RAG | https://github.com/facebookresearch/faiss |
| Google Gen AI SDK (`google-genai`) | Memanggil Gemini API | https://github.com/googleapis/python-genai |
| FastAPI | REST API chatbot | https://fastapi.tiangolo.com |
| Pydantic | Validasi request dan response API | https://docs.pydantic.dev |
| Uvicorn | Server untuk menjalankan FastAPI | https://www.uvicorn.org |

## Struktur
```
pipeline_intent.ipynb   pipeline lengkap (wajib)
data/                   dataset FAQ, intent tambahan, variasi tambahan, data uji unseen (wajib)
rag_engine.py           RAG dari rekan divisi AI (opsional)

Dihasilkan oleh notebook:
preprocessing.py, chatbot.py, app.py
model/                  intent_model.joblib, intent_config.json, jawaban_intent.json, perbandingan_model.csv
```

File yang dihasilkan notebook tidak perlu di-commit karena selalu bisa dibuat ulang dengan menjalankan notebook. `.gitignore` di repo sudah mengecualikan file-file itu, beserta `.env`, `.rag_cache/`, `__pycache__/`, dan `.ipynb_checkpoints/`. Jika tim Full-stack perlu menjalankan API tanpa membuka notebook, hapus baris `model/`, `preprocessing.py`, `chatbot.py`, dan `app.py` dari `.gitignore`.
