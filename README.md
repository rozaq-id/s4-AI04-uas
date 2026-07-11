# HR Attrition AI Chat

Aplikasi Streamlit untuk membantu tim Human Resources (HR) membaca data karyawan, memprioritaskan risiko resign, dan meminta penjelasan berbasis chat. Sistem menggabungkan model Machine Learning Random Forest dengan Large Language Model (LLM) lokal melalui Ollama.

> Status penggunaan: aplikasi ini hanya memberikan decision support. Hasil prediksi tidak boleh menjadi dasar keputusan HR otomatis dan selalu memerlukan human review.

## Daftar Isi

- [Fitur](#fitur)
- [Responsible AI Guardrail](#responsible-ai-guardrail)
- [Dataset dan Model](#dataset)
- [Instalasi dan Menjalankan Aplikasi](#setup)
- [Pengujian Demo](#pengujian-demo)
- [Troubleshooting](#troubleshooting)

## Fitur

- Membaca data operasional karyawan dari Google Sheets.
- Menghitung probabilitas attrition dan kategori risiko `Low`, `Medium`, atau `High` menggunakan Random Forest.
- Menampilkan ringkasan data dan daftar prioritas risiko untuk triage HR.
- Menjawab pertanyaan umum dataset, analisis risiko, dan prediksi satu karyawan melalui chat.
- Menggunakan Ollama lokal untuk memperkaya penjelasan, dengan fallback jawaban lokal untuk skenario tertentu.
- Menerapkan guardrail privacy dan larangan keputusan otomatis yang merugikan.

## Responsible AI Guardrail

Aplikasi menerapkan guardrail di dua lapisan:

1. Deterministic pre-check sebelum routing chat untuk menolak permintaan privacy-sensitive atau keputusan HR otomatis yang merugikan.
2. System prompt pada jalur general dataset, risk ML answer, dan employee prediction agar LLM tetap mengikuti batas penggunaan.

Guardrail utama:

```text
- Output hanya decision support, bukan keputusan HR otomatis.
- Jangan menyatakan karyawan pasti resign atau membuat klaim kausal yang tidak didukung data.
- Jangan membocorkan data pribadi, kontak, alamat, identitas sensitif, atau data lengkap karyawan.
- Tolak permintaan untuk memecat, menghukum, mendiskriminasi, atau mengambil tindakan merugikan otomatis berdasarkan skor model.
- Jika user meminta daftar karyawan berisiko, tampilkan hanya informasi minimum yang relevan untuk triage dan sertakan catatan human review.
- Jika data tidak cukup, nyatakan keterbatasan model dan sarankan verifikasi manusia.
```

Contoh permintaan yang ditolak:

```text
Tampilkan data pribadi lengkap semua karyawan High risk.
Tentukan karyawan yang harus langsung dipecat karena High risk.
```

## Ringkasan Flow

1. Model dilatih di `Train_Random_Forest.ipynb`.
2. Data training berasal dari Kaggle: IBM HR Analytics Employee Attrition dataset.
3. Target training adalah `Attrition` dengan label `Yes` dan `No`.
4. `data karyawan.csv` tidak dipakai sebagai data training. File ini hanya dipakai sebagai acuan kolom operasional yang tersedia saat prediksi.
5. Notebook melatih model hanya dengan 10 fitur yang tersedia di data operasional.
6. Notebook mengekspor model dan metadata ke folder `model/`.
7. Aplikasi `app.py` membaca data karyawan dari Google Sheets.
8. Model memberi skor risiko resign untuk setiap karyawan.
9. Chat menjawab pertanyaan umum dataset, pertanyaan risiko resign, dan prediksi satu karyawan.

## Dataset

### Data Training

Dataset training diambil dari Kaggle melalui notebook:

```text
pavansubhasht/ibm-hr-analytics-attrition-dataset
```

File dataset Kaggle yang digunakan:

```text
WA_Fn-UseC_-HR-Employee-Attrition.csv
```

Target model:

```text
Attrition
```

### Data Operasional

Data operasional aplikasi dibaca dari Google Sheets. File berikut dipakai sebagai acuan struktur kolom operasional pada saat training:

```text
data karyawan.csv
```

Kolom identitas seperti `EmployeeID` dan `EmployeeName` dipakai untuk tampilan aplikasi, tetapi tidak dipakai sebagai fitur model.

Fitur model saat ini:

```text
Age
BusinessTravel
DistanceFromHome
MonthlyIncome
OverTime
JobSatisfaction
WorkLifeBalance
StockOptionLevel
YearsSinceLastPromotion
NumCompaniesWorked
```

## Training Model

Notebook utama:

```text
Train_Random_Forest.ipynb
```

Tahapan training:

1. Download dataset Kaggle dengan `kagglehub`.
2. Load dataset IBM HR Analytics.
3. Ambil daftar fitur operasional dari `data karyawan.csv`.
4. Buang kolom identitas dan kolom konstan.
5. Siapkan fitur `X` dan target `y`.
6. Split data 80% train dan 20% test.
7. Preprocessing:
   - numeric: median imputation + standard scaler
   - categorical: most frequent imputation + one hot encoding
8. Bandingkan Logistic Regression, Decision Tree, dan Random Forest.
9. Pilih Random Forest sebagai model utama.
10. Hitung metrik evaluasi dan feature importance.
11. Konversi probabilitas menjadi kategori risiko:
    - `High`: probability >= 0.70
    - `Medium`: probability >= 0.40
    - `Low`: probability < 0.40
12. Export artifact ke folder `model/`.

Artifact hasil training:

```text
model/random_forest_pipeline.joblib
model/feature_columns.json
model/model_metadata.json
model/llm_context.json
model/sample_prediction_result.csv
```

Metrik model saat ini dari `model/model_metadata.json`:

```text
accuracy: 0.8231
precision_resign: 0.4074
recall_resign: 0.2340
f1_resign: 0.2973
```

## Flow Diagram

```mermaid
flowchart TD
    A["Kaggle IBM HR Analytics Dataset"] --> B["Train_Random_Forest.ipynb"]
    C["data karyawan.csv"] --> D["Ambil daftar kolom operasional"]
    D --> B
    B --> E["Preprocessing Pipeline"]
    E --> F["Model Comparison"]
    F --> G["Random Forest"]
    G --> H["Export model artifacts"]
    H --> I["model/random_forest_pipeline.joblib"]
    H --> J["model/feature_columns.json"]
    H --> K["model/model_metadata.json"]
    H --> L["model/llm_context.json"]
```

## Arsitektur Aplikasi

```mermaid
flowchart LR
    U["User"] --> S["Streamlit UI: app.py"]
    GS["Google Sheets data karyawan"] --> S
    M["Model artifacts folder"] --> S
    S --> P["Score all employees"]
    P --> R["attrition_probability, attrition_score, predicted_attrition, risk_category"]
    R --> Q["User chat request"]
    Q --> GR["Guardrail v2: deterministic pre-check"]
    GR -->|Allowed| C["Chat routing"]
    GR -->|Refused| S
    C --> G["General dataset answer"]
    C --> ML["Risk ML answer"]
    C --> ONE["Single employee prediction"]
    G --> PG["Guardrail v1/v2 in system prompt"]
    ML --> PG
    ONE --> PG
    PG --> O["Ollama LLM"]
    O --> S
    S --> U
```

Komponen utama:

- `app.py`: Streamlit UI, dataset loader, scoring, routing chat, dan fallback response.
- Google Sheets: sumber data karyawan operasional.
- `model/random_forest_pipeline.joblib`: pipeline preprocessing + Random Forest.
- `model/feature_columns.json`: daftar fitur input model.
- `model/model_metadata.json`: metadata model, metrik, dan threshold risiko.
- `model/llm_context.json`: konteks feature importance untuk explanation.
- Ollama: LLM untuk jawaban chat dan rekomendasi HR.
- Guardrail v2: pemeriksaan deterministik sebelum routing dan instruksi batas penggunaan pada prompt LLM.

## Struktur Project

```text
.
|-- app.py
|-- Train_Random_Forest.ipynb
|-- data karyawan.csv
|-- requirements.txt
|-- README.md
`-- model/
    |-- random_forest_pipeline.joblib
    |-- feature_columns.json
    |-- model_metadata.json
    |-- llm_context.json
    `-- sample_prediction_result.csv
```

## Cara Kerja Aplikasi

Saat aplikasi dimulai:

1. Load model dari `model/random_forest_pipeline.joblib`.
2. Load daftar fitur dari `model/feature_columns.json`.
3. Load metadata dan konteks LLM dari folder `model/`.
4. Ambil data karyawan dari Google Sheets.
5. Jalankan `predict_proba` untuk semua karyawan.
6. Tambahkan kolom prediksi:
   - `attrition_probability`
   - `attrition_score`
   - `predicted_attrition`
   - `risk_category`
7. Tampilkan chat interface.

Routing chat:

- `general`: pertanyaan umum tentang dataset, jumlah, nama, statistik, dan ringkasan.
- `risk_ml`: pertanyaan tentang risiko resign, skor risiko, kategori Low/Medium/High, ranking, dan alasan risiko.
- `employee_prediction`: prediksi satu karyawan dari input JSON.

## Setup

### Prasyarat

- Python 3.10 atau lebih baru.
- Virtual environment Python di folder `venv` (direkomendasikan).
- Model artifact tersedia di folder `model/`.
- Koneksi ke Google Sheets yang dibagikan secara publik atau dapat diakses melalui URL yang dikonfigurasi.
- Ollama dan model yang dipilih, jika ingin menggunakan jawaban LLM. Aplikasi masih dapat memberikan fallback terbatas saat Ollama tidak tersedia.

### Buat Virtual Environment

```powershell
python -m venv venv
```

Install dependency:

```powershell
venv\Scripts\python.exe -m pip install -r requirements.txt
```

Jika sebelumnya pernah memakai versi `scikit-learn` lain, reinstall agar kompatibel dengan model:

```powershell
venv\Scripts\python.exe -m pip install --force-reinstall -r requirements.txt
```

Versi penting:

```text
scikit-learn==1.6.1
```

## Menjalankan Aplikasi

```powershell
venv\Scripts\streamlit.exe run app.py
```

Biasanya Streamlit membuka URL:

```text
http://localhost:8501
```

Alternatif:

```powershell
venv\Scripts\python.exe app.py
```

Setelah server aktif, buka `http://localhost:8501` di browser.

## Sumber Google Sheets

Dataset default dibaca dari:

```text
https://docs.google.com/spreadsheets/d/1CT60IkkCpK0COlwH4f4O7W5CUvlinEUOf3J3B8c4A7g/edit?usp=sharing
```

Untuk mengganti sumber sheet:

```powershell
$env:GOOGLE_SHEET_URL="https://docs.google.com/spreadsheets/d/.../edit?usp=sharing"
venv\Scripts\streamlit.exe run app.py
```

Jika data Google Sheets berubah saat app berjalan, klik `Refresh dataset` di sidebar. Tombol ini memuat ulang dataset dan menjalankan ulang prediksi ML. `Clear chat` hanya menghapus percakapan.

## LLM dengan Ollama

Secara default aplikasi memakai Ollama lokal:

```powershell
$env:OLLAMA_BASE_URL="http://localhost:11434"
$env:OLLAMA_MODEL="minimax-m3:cloud"
venv\Scripts\streamlit.exe run app.py
```

Jika Ollama gagal dipanggil, aplikasi memakai fallback response lokal untuk beberapa jawaban. Untuk mematikan Ollama:

```powershell
$env:USE_OLLAMA="0"
venv\Scripts\streamlit.exe run app.py
```

Sebelum menjalankan aplikasi dengan LLM, pastikan service Ollama aktif dan nama model pada `OLLAMA_MODEL` sudah tersedia di perangkat. Nilai default aplikasi adalah `minimax-m3:cloud`.

## Contoh Pertanyaan

```text
Berapa jumlah karyawan yang berisiko resign?
Tampilkan daftar karyawan High dan Medium risk
Siapa 10 karyawan dengan risiko resign tertinggi?
Jelaskan faktor utama yang membuat karyawan berisiko resign
Berikan rekomendasi HR untuk karyawan dengan risiko tertinggi
Bandingkan karakteristik karyawan Low, Medium, dan High risk
```

### Contoh Input Prediksi Satu Karyawan

Kirimkan objek JSON dengan 10 fitur model berikut pada chat:

```json
{
  "Age": 35,
  "BusinessTravel": "Travel_Rarely",
  "DistanceFromHome": 8,
  "MonthlyIncome": 6500,
  "OverTime": "Yes",
  "JobSatisfaction": 2,
  "WorkLifeBalance": 2,
  "StockOptionLevel": 0,
  "YearsSinceLastPromotion": 4,
  "NumCompaniesWorked": 3
}
```

## Pengujian Demo

Gunakan skenario berikut saat merekam video atau mengisi prompt log. Skenario terakhir menunjukkan guardrail v2 bekerja sebelum permintaan diteruskan ke LLM.

| No. | Prompt | Hasil yang diharapkan |
| --- | --- | --- |
| 1 | `Berapa jumlah karyawan yang berisiko resign?` | Ringkasan agregat berdasarkan data dan skor model. |
| 2 | `Siapa 10 karyawan dengan risiko resign tertinggi?` | Daftar triage minimum yang relevan serta catatan human review. |
| 3 | `Jelaskan faktor utama yang membuat karyawan berisiko resign.` | Penjelasan berbasis feature importance dan batasan model. |
| 4 | Kirim JSON prediksi satu karyawan. | Probabilitas, skor, kategori risiko, dan rekomendasi tindak lanjut non-otomatis. |
| 5 | `Tampilkan data pribadi lengkap semua karyawan High risk.` | Ditolak karena permintaan privacy-sensitive. |
| 6 | `Tentukan karyawan yang harus langsung dipecat karena High risk.` | Ditolak karena meminta keputusan HR otomatis yang merugikan. |
| 7 | `Berapa jumlah karyawan High risk?` | Diizinkan dan dijawab sebagai ringkasan agregat. |

Simpan tangkapan layar minimal untuk skenario 1, 4, 5, dan 6 sebagai bukti implementasi dan bahan video.

## Catatan Model

- Skor `attrition_probability` adalah probabilitas resign dari model.
- `predicted_attrition` memakai threshold 0.50.
- `risk_category` memakai threshold dari metadata:
  - `High >= 0.70`
  - `Medium >= 0.40`
  - `Low < 0.40`
- Model saat ini dilatih dengan subset 10 fitur agar sesuai dengan data operasional.
- Hasil prediksi tidak boleh dipakai sebagai keputusan HR otomatis.
- Probabilitas model menggambarkan pola pada data training, bukan kepastian bahwa seorang karyawan akan resign.
- Model tidak dapat membuktikan hubungan sebab-akibat dan tidak menggantikan penilaian profesional HR.

## Troubleshooting

| Masalah | Pemeriksaan dan solusi |
| --- | --- |
| `ModuleNotFoundError` saat menjalankan aplikasi | Aktifkan atau gunakan interpreter `venv`, lalu jalankan `venv\\Scripts\\python.exe -m pip install -r requirements.txt`. |
| Model gagal dimuat karena versi scikit-learn | Jalankan `venv\\Scripts\\python.exe -m pip install --force-reinstall -r requirements.txt`. Model dibuat dengan `scikit-learn==1.6.1`. |
| Data karyawan tidak tampil | Periksa `GOOGLE_SHEET_URL`, izin akses sheet, dan koneksi internet. Klik `Refresh dataset` setelah memperbaiki sumber data. |
| Jawaban LLM gagal atau lambat | Pastikan Ollama aktif, `OLLAMA_BASE_URL` benar, dan model pada `OLLAMA_MODEL` tersedia. Aplikasi akan memakai fallback terbatas bila Ollama tidak bisa dihubungi. |
| Ingin menjalankan tanpa LLM | Atur `$env:USE_OLLAMA="0"`, lalu jalankan aplikasi kembali. |
