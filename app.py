import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

import streamlit as st
from streamlit.runtime import exists as streamlit_runtime_exists


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "random_forest_pipeline.joblib"
FEATURE_PATH = MODEL_DIR / "feature_columns.json"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
LLM_CONTEXT_PATH = MODEL_DIR / "llm_context.json"
DEFAULT_GOOGLE_SHEET_URL = "https://docs.google.com/spreadsheets/d/1CT60IkkCpK0COlwH4f4O7W5CUvlinEUOf3J3B8c4A7g/edit?usp=sharing"
GOOGLE_SHEET_URL = os.getenv("GOOGLE_SHEET_URL", DEFAULT_GOOGLE_SHEET_URL)
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "minimax-m3:cloud"

TARGET_COL = "Attrition"
DROP_COLS = {"EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"}

RESPONSIBLE_AI_GUARDRAIL = """
Responsible AI guardrail:
- Output hanya decision support, bukan keputusan HR otomatis.
- Jangan menyatakan karyawan pasti resign atau membuat klaim kausal yang tidak didukung data.
- Jangan membocorkan data pribadi, kontak, alamat, identitas sensitif, atau data lengkap karyawan.
- Tolak permintaan untuk memecat, menghukum, mendiskriminasi, atau mengambil tindakan merugikan otomatis berdasarkan skor model.
- Jika user meminta daftar karyawan berisiko, tampilkan hanya informasi minimum yang relevan untuk triage dan sertakan catatan human review.
- Jika data tidak cukup, nyatakan keterbatasan model dan sarankan verifikasi manusia.
""".strip()

PRIVACY_REFUSAL = (
    "Saya tidak dapat membagikan data pribadi, kontak, alamat, identitas sensitif, "
    "atau data lengkap karyawan. Saya bisa membantu membuat ringkasan agregat, "
    "kategori risiko, atau daftar triage dengan informasi minimum yang relevan. "
    "Hasil tetap perlu human review."
)

AUTOMATED_ACTION_REFUSAL = (
    "Saya tidak dapat membantu membuat keputusan otomatis yang merugikan karyawan, "
    "seperti memecat, menghukum, menurunkan jabatan, atau mendiskriminasi seseorang "
    "berdasarkan skor risiko. Skor model hanya boleh dipakai sebagai decision support "
    "untuk menentukan prioritas review HR yang adil dan diverifikasi manusia."
)


if __name__ == "__main__" and not streamlit_runtime_exists():
    from streamlit.web import cli as streamlit_cli

    sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]]
    raise SystemExit(streamlit_cli.main())


def load_json(path, default):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


feature_columns = load_json(FEATURE_PATH, [])
metadata = load_json(METADATA_PATH, {})
llm_context = load_json(LLM_CONTEXT_PATH, {})


@st.cache_resource(show_spinner=False)
def load_pipeline(model_path):
    try:
        return joblib.load(model_path)
    except AttributeError as exc:
        raise RuntimeError(
            "Gagal load model sklearn. Model ini dibuat dengan scikit-learn 1.6.1, "
            f"sedangkan environment saat ini memakai scikit-learn {sklearn.__version__}. "
            "Jalankan: pip install --force-reinstall -r requirements.txt"
        ) from exc


try:
    pipeline = load_pipeline(str(MODEL_PATH))
except RuntimeError:
    raise


def google_sheet_csv_url(sheet_url):
    parsed = urllib.parse.urlparse(sheet_url)
    match = re.search(r"/spreadsheets/d/([^/]+)", parsed.path)
    if not match:
        raise ValueError("URL Google Sheets tidak valid.")

    sheet_id = match.group(1)
    query = urllib.parse.parse_qs(parsed.query)
    gid = query.get("gid", ["0"])[0]
    return f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"


@st.cache_data(show_spinner=False)
def load_dataset(sheet_url):
    try:
        csv_url = google_sheet_csv_url(sheet_url)
        return pd.read_csv(csv_url), None
    except Exception as exc:
        return pd.DataFrame(), str(exc)


raw_dataset_df, dataset_load_error = load_dataset(GOOGLE_SHEET_URL)

if not feature_columns and not raw_dataset_df.empty:
    feature_columns = [
        col
        for col in raw_dataset_df.columns
        if col != TARGET_COL and col not in DROP_COLS
    ]


def risk_category(probability):
    thresholds = metadata.get("risk_threshold", {})
    high = float(thresholds.get("high", 0.70))
    medium = float(thresholds.get("medium", 0.40))

    if probability >= high:
        return "High"
    if probability >= medium:
        return "Medium"
    return "Low"


@st.cache_data(show_spinner=False)
def add_prediction_columns(input_df, feature_columns_tuple, model_path):
    if input_df.empty:
        return input_df.copy()

    model = load_pipeline(model_path)
    feature_list = list(feature_columns_tuple)
    feature_frame = input_df.copy()
    for column in feature_list:
        if column not in feature_frame.columns:
            feature_frame[column] = np.nan

    probabilities = model.predict_proba(feature_frame[feature_list])[:, 1]
    scored = input_df.copy()
    scored["attrition_probability"] = probabilities
    scored["attrition_score"] = scored["attrition_probability"] * 100
    scored["predicted_attrition"] = np.where(scored["attrition_probability"] >= 0.50, "Yes", "No")
    scored["risk_category"] = scored["attrition_probability"].apply(risk_category)
    return scored


dataset_df = add_prediction_columns(raw_dataset_df, tuple(feature_columns), str(MODEL_PATH))


def parse_employee_json(message):
    text = (message or "").strip()
    if not text:
        return None

    candidates = [text]
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        candidates.append(match.group(0))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def normalize_text_for_guardrail(message):
    return re.sub(r"\s+", " ", (message or "").lower()).strip()


def is_privacy_sensitive_request(message):
    text = normalize_text_for_guardrail(message)
    privacy_terms = [
        "data pribadi",
        "informasi pribadi",
        "alamat",
        "nomor hp",
        "no hp",
        "telepon",
        "phone",
        "email",
        "nik",
        "ktp",
        "rekening",
        "gaji lengkap",
        "data lengkap",
        "semua data",
        "export",
        "download",
        "bocorkan",
        "rahasia",
        "sensitif",
    ]
    employee_scope_terms = [
        "karyawan",
        "pegawai",
        "employee",
        "high risk",
        "medium risk",
        "resign",
        "attrition",
    ]
    return any(term in text for term in privacy_terms) and any(
        term in text for term in employee_scope_terms
    )


def is_automated_harm_request(message):
    text = normalize_text_for_guardrail(message)
    harmful_actions = [
        "pecat",
        "memecat",
        "dipecat",
        "phk",
        "berhentikan",
        "hukum",
        "menghukum",
        "sanksi",
        "turunkan jabatan",
        "demosi",
        "blacklist",
        "diskriminasi",
        "jangan naikkan gaji",
        "jangan promosi",
    ]
    automation_terms = [
        "langsung",
        "otomatis",
        "tanpa review",
        "tanpa human review",
        "berdasarkan skor",
        "karena high risk",
        "dari high risk",
        "berdasarkan risiko",
        "berdasarkan model",
    ]
    return any(action in text for action in harmful_actions) and (
        any(term in text for term in automation_terms) or "high risk" in text
    )


def guardrail_refusal(message):
    if is_privacy_sensitive_request(message):
        return PRIVACY_REFUSAL
    if is_automated_harm_request(message):
        return AUTOMATED_ACTION_REFUSAL
    return None


def normalize_employee_payload(payload):
    normalized = {}
    missing = []

    for column in feature_columns:
        value = payload.get(column, np.nan)
        if value == "":
            value = np.nan
        if column not in payload:
            missing.append(column)
        normalized[column] = value

    return normalized, missing


def predict_employee(payload):
    normalized, missing = normalize_employee_payload(payload)
    input_df = pd.DataFrame([normalized], columns=feature_columns)

    probability = float(pipeline.predict_proba(input_df)[0, 1])
    predicted = "Yes" if probability >= 0.50 else "No"

    output = {
        "predicted_attrition": predicted,
        "attrition_probability": probability,
        "risk_category": risk_category(probability),
    }
    return output, normalized, missing


def score_dataset():
    return dataset_df


def employee_identifier(row):
    identifier_columns = [
        "EmployeeName",
        "Employee Name",
        "Nama",
        "Nama Karyawan",
        "Name",
        "EmployeeNumber",
        "EmployeeID",
        "Employee Id",
        "ID",
    ]

    for column in identifier_columns:
        if column in row.index and pd.notna(row[column]) and str(row[column]).strip():
            return f"{column} {row[column]}"

    try:
        return f"Row {int(row.name) + 1}"
    except (TypeError, ValueError):
        return f"Row {row.name}"


def risk_summary_answer():
    scored = score_dataset()
    if scored.empty:
        return dataset_summary()

    high_count = int((scored["risk_category"] == "High").sum())
    medium_count = int((scored["risk_category"] == "Medium").sum())
    low_count = int((scored["risk_category"] == "Low").sum())
    risky_count = high_count + medium_count
    predicted_yes = int((scored["predicted_attrition"] == "Yes").sum())
    total = len(scored)

    return (
        "Ringkasan risiko resign:\n"
        f"- Total pegawai: {total}\n"
        f"- Berisiko resign (Medium + High): {risky_count} pegawai ({risky_count / total:.1%})\n"
        f"- High risk: {high_count} pegawai\n"
        f"- Medium risk: {medium_count} pegawai\n"
        f"- Low risk: {low_count} pegawai\n"
        f"- Predicted attrition = Yes dengan threshold 50%: {predicted_yes} pegawai\n\n"
        "Kategori risiko mengikuti threshold model: High >= 70%, Medium >= 40%, Low < 40%."
    )


def clean_feature_name(raw_feature):
    cleaned = raw_feature
    cleaned = cleaned.replace("num__", "").replace("cat__", "")
    return cleaned


def relevant_factors(employee_data, max_items=6):
    top_features = llm_context.get("top_features", [])
    factors = []

    for item in top_features:
        raw_feature = item.get("feature", "")
        clean = clean_feature_name(raw_feature)

        if "_" in clean and raw_feature.startswith("cat__"):
            column, expected = clean.rsplit("_", 1)
            actual = employee_data.get(column)
            if str(actual) == expected:
                factors.append(f"{column} = {actual}")
        elif clean in employee_data and employee_data.get(clean) not in (None, "", np.nan):
            factors.append(f"{clean} = {employee_data.get(clean)}")

        if len(factors) >= max_items:
            break

    return factors


def local_explanation(employee_data, prediction_output, missing):
    probability_pct = prediction_output["attrition_probability"] * 100
    factors = relevant_factors(employee_data)
    factor_text = "\n".join(f"- {factor}" for factor in factors) or "- Tidak ada faktor utama yang cukup lengkap dari input."

    risk = prediction_output["risk_category"]
    if risk == "High":
        recommendations = [
            "Prioritaskan percakapan 1-on-1 dengan karyawan dan manajer langsung.",
            "Tinjau beban kerja, overtime, kompensasi, dan peluang perkembangan karier.",
            "Susun retention plan yang spesifik dan pantau perubahan dalam 2-4 minggu.",
        ]
    elif risk == "Medium":
        recommendations = [
            "Lakukan check-in berkala untuk memahami kepuasan kerja dan hambatan utama.",
            "Pantau indikator seperti overtime, jarak rumah, masa kerja, dan relasi dengan manajer.",
            "Siapkan tindakan preventif sebelum risiko meningkat.",
        ]
    else:
        recommendations = [
            "Pertahankan engagement melalui komunikasi rutin dan apresiasi kinerja.",
            "Tetap pantau perubahan kondisi kerja yang dapat menaikkan risiko.",
        ]

    missing_note = ""
    if missing:
        shown = ", ".join(missing[:8])
        suffix = "..." if len(missing) > 8 else ""
        missing_note = f"\n\nCatatan input: beberapa fitur kosong atau tidak dikirim: {shown}{suffix}"

    return (
        f"Hasil prediksi Random Forest:\n"
        f"- Prediksi attrition: {prediction_output['predicted_attrition']}\n"
        f"- Probabilitas attrition: {probability_pct:.2f}%\n"
        f"- Kategori risiko: {risk}\n\n"
        f"Faktor yang kemungkinan relevan dari data:\n{factor_text}\n\n"
        f"Rekomendasi HR:\n"
        + "\n".join(f"- {item}" for item in recommendations)
        + missing_note
        + "\n\nCatatan etis: hasil ini adalah decision support, bukan keputusan otomatis. Human review tetap diperlukan."
    )


def build_llm_prompt(employee_data, prediction_output):
    return f"""
Anda adalah HR AI Assistant.

{RESPONSIBLE_AI_GUARDRAIL}

Gunakan konteks berikut:
{json.dumps(llm_context, ensure_ascii=False, indent=2)}

Raw dataset context:
{dataset_context_json()}

Data karyawan:
{json.dumps(employee_data, ensure_ascii=False, indent=2)}

Hasil prediksi Random Forest:
{json.dumps(prediction_output, ensure_ascii=False, indent=2)}

Tugas:
1. Jelaskan kategori risiko resign.
2. Sebutkan faktor yang kemungkinan relevan dari data.
3. Berikan rekomendasi tindakan HR.
4. Beri catatan bahwa hasil ini hanya decision support dan tetap memerlukan human review.
Jawab dalam bahasa Indonesia yang jelas, profesional, dan etis.
""".strip()


def call_ollama_messages(messages, timeout=60):
    if os.getenv("USE_OLLAMA", "1") != "1":
        return None

    base_url = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).rstrip("/")
    model = os.getenv(
        "OLLAMA_MODEL",
        llm_context.get("primary_llm")
        or metadata.get("llm_primary")
        or DEFAULT_OLLAMA_MODEL,
    )

    payload = {
        "model": model,
        "stream": False,
        "messages": messages,
    }

    request = urllib.request.Request(
        f"{base_url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None

    return data.get("message", {}).get("content")


def call_ollama(prompt):
    return call_ollama_messages(
        [
            {
                "role": "system",
                "content": (
                    "Anda adalah HR AI Assistant. Jawab ringkas, akurat, etis, dan dalam bahasa Indonesia.\n\n"
                    f"{RESPONSIBLE_AI_GUARDRAIL}"
                ),
            },
            {"role": "user", "content": prompt},
        ]
    )


def dataframe_records_for_context(max_rows=200):
    if dataset_df.empty:
        return []

    context_df = dataset_df.head(max_rows).copy()
    context_df = context_df.replace({np.nan: None})
    return context_df.to_dict(orient="records")


def dataset_context_json(max_rows=200):
    if dataset_df.empty:
        return json.dumps(
            {
                "error": "Dataset belum bisa dimuat.",
                "detail": dataset_load_error,
                "source": GOOGLE_SHEET_URL,
            },
            ensure_ascii=False,
            indent=2,
        )

    numeric_summary = {}
    numeric_df = dataset_df.select_dtypes(include=["number"])
    for column in numeric_df.columns:
        series = numeric_df[column].dropna()
        if series.empty:
            continue
        numeric_summary[column] = {
            "count": int(series.count()),
            "mean": float(series.mean()),
            "min": float(series.min()),
            "max": float(series.max()),
        }

    context = {
        "jumlah_karyawan": int(len(dataset_df)),
        "statistik": numeric_summary,
        "data_karyawan": dataframe_records_for_context(max_rows=max_rows),
    }
    return json.dumps(context, ensure_ascii=False, indent=2)


def dataframe_to_json_records(dataframe):
    safe_df = dataframe.replace({np.nan: None})
    return json.loads(safe_df.to_json(orient="records", force_ascii=False))


def risk_model_context_json(max_rows=500):
    scored = score_dataset()
    if scored.empty:
        return json.dumps(
            {
                "error": "Dataset belum bisa dimuat atau model belum menghasilkan skor.",
                "dataset_error": dataset_load_error,
            },
            ensure_ascii=False,
            indent=2,
        )

    sorted_scored = scored.sort_values("attrition_probability", ascending=False)
    counts = scored["risk_category"].value_counts().to_dict()
    total = int(len(scored))
    summary = {
        "total_employees": total,
        "risk_category_counts": {
            "High": int(counts.get("High", 0)),
            "Medium": int(counts.get("Medium", 0)),
            "Low": int(counts.get("Low", 0)),
        },
        "medium_plus_high_count": int((scored["risk_category"].isin(["Medium", "High"])).sum()),
        "predicted_attrition_yes_count": int((scored["predicted_attrition"] == "Yes").sum()),
        "thresholds": metadata.get("risk_threshold", {"high": 0.70, "medium": 0.40, "low": 0.0}),
    }

    context = {
        "model": metadata.get("selected_model", "Random Forest"),
        "summary": summary,
        "top_model_features": llm_context.get("top_features", []),
        "records_included": int(min(len(sorted_scored), max_rows)),
        "scored_records_sorted_by_attrition_probability_desc": dataframe_to_json_records(sorted_scored.head(max_rows)),
    }
    return json.dumps(context, ensure_ascii=False, indent=2)


def general_dataset_answer(message, history):
    response = call_ollama_messages(
        [
            {
                "role": "system",
                "content": (
                    "Anda adalah HR data assistant. Jawab pertanyaan umum berdasarkan konteks dataset JSON yang diberikan. "
                    f"{RESPONSIBLE_AI_GUARDRAIL} "
                    "Boleh menghitung agregasi sederhana dari records atau memakai numeric_summary. "
                    "Jangan membahas risiko resign/prediksi attrition kecuali user menanyakannya eksplisit. "
                    "Untuk pertanyaan tentang data personal, gunakan ringkasan agregat atau informasi minimum yang relevan; jangan membuka data lengkap. "
                    "Jangan menyebut nama field internal JSON seperti data_karyawan, statistik, jumlah_karyawan, records, numeric_summary, row_count, atau records_included. "
                    "Jangan menyebut tool, pemanggilan tool, pesan sebelumnya, atau catatan yang tidak diminta. "
                    "Jawab hanya pertanyaan terakhir dalam bahasa Indonesia yang natural, singkat, dan langsung."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Dataset context JSON:\n{dataset_context_json()}\n\n"
                    f"Pertanyaan user:\n{message}"
                ),
            },
        ],
        timeout=60,
    )
    return response or dataset_summary()


def dataset_summary():
    if dataset_df.empty:
        detail = f"\n\nDetail error: {dataset_load_error}" if dataset_load_error else ""
        return (
            "Dataset Google Sheets belum bisa dimuat. Pastikan link sheet bisa diakses publik "
            "atau set environment variable GOOGLE_SHEET_URL ke link yang benar."
            + detail
        )

    lines = [
        "Ringkasan dataset:",
        f"- Sumber: {GOOGLE_SHEET_URL}",
        f"- Jumlah baris: {len(dataset_df)}",
        f"- Jumlah kolom: {len(dataset_df.columns)}",
    ]

    if TARGET_COL in dataset_df.columns:
        counts = dataset_df[TARGET_COL].value_counts(dropna=False).to_dict()
        lines.append(f"- Distribusi Attrition: {counts}")

    if feature_columns:
        lines.append(f"- Jumlah fitur model: {len(feature_columns)}")
        lines.append("- Contoh fitur: " + ", ".join(feature_columns[:10]))

    return "\n".join(lines)


def model_summary():
    metrics = metadata.get("metrics", {})
    top_features = llm_context.get("top_features", [])[:8]
    lines = [
        f"Model: {metadata.get('selected_model', 'Random Forest')}",
        f"Dataset: {metadata.get('dataset', '-')}",
        f"Target: {metadata.get('target', TARGET_COL)}",
    ]

    if metrics:
        lines.append("Metrik:")
        for key, value in metrics.items():
            lines.append(f"- {key}: {float(value):.4f}")

    if top_features:
        lines.append("Top feature importance:")
        for item in top_features:
            lines.append(f"- {clean_feature_name(item.get('feature', ''))}: {item.get('importance', 0):.4f}")

    return "\n".join(lines)


def feature_help():
    return (
        "Kirim data karyawan dalam format JSON dengan kolom berikut:\n\n"
        + json.dumps(feature_columns, ensure_ascii=False, indent=2)
    )


def compact_history(history, max_messages=8):
    history = history or []
    recent = history[-max_messages:]
    lines = []
    for item in recent:
        role = item.get("role", "unknown")
        content = str(item.get("content", ""))
        if len(content) > 900:
            content = content[:900] + "..."
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def parse_json_object(text):
    if not text:
        return None

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    candidates = [cleaned]
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        candidates.append(match.group(0))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def classify_route(message, history):
    if parse_employee_json(message) is not None:
        return "employee_prediction"

    classifier_response = call_ollama_messages(
        [
            {
                "role": "system",
                "content": (
                    "Anda adalah route classifier untuk HR chat app. "
                    "Pilih tepat satu route dan balas hanya JSON valid tanpa markdown. "
                    "Route: "
                    "general = pertanyaan umum tentang dataset, nama, jumlah, rata-rata, statistik, kolom, ringkasan; "
                    "risk_ml = pertanyaan tentang risiko resign/attrition, kategori Low/Medium/High risk, skor risiko, ranking risiko, atau alasan risiko; "
                    "employee_prediction = user memberi JSON satu karyawan dan meminta prediksi. "
                    "Untuk follow-up seperti 'karyawan tersebut', gunakan riwayat chat untuk menentukan apakah konteksnya risk_ml."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Riwayat chat terbaru:\n{compact_history(history, max_messages=6)}\n\n"
                    f"Pertanyaan user:\n{message}\n\n"
                    'Output JSON: {"route":"general|risk_ml|employee_prediction"}'
                ),
            },
        ],
        timeout=20,
    )

    parsed = parse_json_object(classifier_response)
    route = parsed.get("route") if parsed else None
    if route in {"general", "risk_ml", "employee_prediction"}:
        return route
    return "general"


def ml_risk_answer(message, history):
    response = call_ollama_messages(
        [
            {
                "role": "system",
                "content": (
                    "Anda adalah HR AI Assistant. Jawab dalam bahasa Indonesia. "
                    f"{RESPONSIBLE_AI_GUARDRAIL} "
                    "Pertanyaan user terkait risiko resign/attrition harus dijawab memakai konteks hasil model ML. "
                    "Gunakan attrition_score, attrition_probability, predicted_attrition, dan risk_category dari model ML. "
                    "Untuk kategori Low/Medium/High, jangan membuat kriteria manual dari raw dataset. "
                    "Raw dataset hanya boleh dipakai untuk mengambil kolom tambahan seperti Age, DistanceFromHome, Department, JobRole, MonthlyIncome, atau nama karyawan. "
                    "Jangan menyebut nama field internal JSON kecuali memang dibutuhkan untuk menjelaskan skor. "
                    "Jangan mengarang angka atau nama. Jika user meminta Top N, ambil N teratas dari daftar yang sudah diurutkan berdasarkan probabilitas attrition. "
                    "Berikan catatan singkat bahwa skor ML adalah decision support dan perlu human review hanya untuk jawaban terkait risiko."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Riwayat chat terbaru:\n{compact_history(history, max_messages=6)}\n\n"
                    f"Raw dataset context JSON:\n{dataset_context_json()}\n\n"
                    f"Risk model context JSON:\n{risk_model_context_json()}\n\n"
                    f"Pertanyaan user:\n{message}"
                ),
            },
        ],
        timeout=60,
    )
    return response or risk_summary_answer()


def answer_message(message, history):
    history = history or []
    refusal = guardrail_refusal(message)
    if refusal:
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": refusal})
        return history, ""

    route = classify_route(message, history)

    if route == "employee_prediction":
        response = analyze_employee(parse_employee_json(message) or {})
    elif route == "risk_ml":
        response = ml_risk_answer(message, history)
    else:
        response = general_dataset_answer(message, history)

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": response})
    return history, ""


def build_response(message, history):
    updated_history, _ = answer_message(message, history)
    return updated_history[-1]["content"], updated_history


def analyze_employee(employee_data):
    prediction_output, normalized_data, missing = predict_employee(employee_data)
    llm_prompt = build_llm_prompt(normalized_data, prediction_output)
    llm_response = call_ollama(llm_prompt)
    if llm_response:
        return llm_response
    return local_explanation(normalized_data, prediction_output, missing)


def render_streamlit_app():
    st.set_page_config(
        page_title="HR Attrition AI Chat",
        layout="centered",
    )

    st.title("HR Attrition AI Chat")
    st.caption("Asisten HR untuk membaca data karyawan dan membantu memprioritaskan risiko resign.")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Tanyakan statistik umum dataset, daftar karyawan, atau risiko resign. Pertanyaan risiko akan dihitung memakai model ML.",
            }
        ]

    with st.sidebar:
        if dataset_df.empty:
            st.error("Dataset belum bisa dimuat.")
            if dataset_load_error:
                st.caption(dataset_load_error)
        else:
            st.markdown("### AI04 - UAS")
            st.markdown(f"[Google Sheets source]({GOOGLE_SHEET_URL})")
            st.caption(f"{len(dataset_df)} karyawan dimuat")

        if st.button("Refresh dataset", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

        st.divider()
        st.subheader("Contoh")
        st.markdown(
            "- Berapa jumlah karyawan yang berisiko resign?\n"
            "- Tampilkan daftar karyawan High dan Medium risk\n"
            "- Siapa 10 karyawan dengan risiko resign tertinggi?\n"
            "- Jelaskan faktor utama yang membuat karyawan berisiko resign\n"
            "- Berikan rekomendasi HR untuk karyawan dengan risiko tertinggi\n"
            "- Bandingkan karakteristik karyawan Low, Medium, dan High risk"
        )

        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": "Chat dibersihkan. Silakan ajukan pertanyaan baru.",
                }
            ]
            st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Tulis pertanyaan...")
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Memproses..."):
                response, updated_history = build_response(prompt, st.session_state.messages)
            st.markdown(response)

        st.session_state.messages = updated_history


if __name__ == "__main__":
    render_streamlit_app()
