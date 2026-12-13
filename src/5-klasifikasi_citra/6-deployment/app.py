import base64
import io
import json
import time
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
import numpy as np
import joblib
from feature_extraction import FEATURE_COLUMNS, extract_image_features
from ssl_helper import run_uvicorn_cli
from ui_rapiin import render_rapiin_page

app = FastAPI(
    title="Footwear Tidiness Classifier API",
    description="API Klasifikasi Kerapian Sandal dan Sepatu (Alas Kaki) Berbasis Hybrid Computer Vision & Machine Learning",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CLASSES = ["Tidak Rapi (Berantakan)", "Rapi (Tidy)"]

# Load Model, Scaler, and Features configuration
CURRENT_DIR = Path(__file__).resolve().parent
MODEL_PATH = CURRENT_DIR / "best_model.joblib"
SCALER_PATH = CURRENT_DIR / "scaler.joblib"
FEATURE_COLS_PATH = CURRENT_DIR / "feature_columns.json"
if not FEATURE_COLS_PATH.exists():
    FEATURE_COLS_PATH = CURRENT_DIR.parent / "4-modeling" / "models" / "feature_columns.json"

model = None
scaler = None
feature_cols = None

try:
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
    if SCALER_PATH.exists():
        scaler = joblib.load(SCALER_PATH)
    if FEATURE_COLS_PATH.exists():
        with open(FEATURE_COLS_PATH, "r", encoding="utf-8") as f:
            feature_cols = json.load(f)
    if feature_cols is None:
        feature_cols = FEATURE_COLUMNS
    print("Model, scaler, and feature definitions loaded successfully.")
except Exception as e:
    print(f"Warning: Failed to load model/scaler: {e}")


def extract_features_from_image(img_rgb: Image.Image) -> list[float]:
    features = extract_image_features(img_rgb)
    columns = feature_cols or FEATURE_COLUMNS
    try:
        return [float(features[column]) for column in columns]
    except KeyError as e:
        raise RuntimeError(f"Fitur model tidak dikenali: {e.args[0]}") from e


def predict_pil_image(image: Image.Image) -> dict:
    """Inferensi citra dengan koreksi orientasi EXIF + Mirror Test-Time Augmentation (TTA)."""
    if model is None or scaler is None:
        raise RuntimeError("Model atau Scaler belum dimuat di server.")

    im_oriented = ImageOps.exif_transpose(image).convert("RGB")
    feats_orig = extract_features_from_image(im_oriented)
    feats_mirror = extract_features_from_image(ImageOps.mirror(im_oriented))

    X_pair = np.asarray([feats_orig, feats_mirror], dtype=np.float64)
    X_scaled = scaler.transform(X_pair)
    probs_pair = model.predict_proba(X_scaled)
    probs = 0.5 * (probs_pair[0] + probs_pair[1])

    class_probabilities = {
        int(class_label): float(probability)
        for class_label, probability in zip(model.classes_, probs)
    }
    if 0 not in class_probabilities or 1 not in class_probabilities:
        raise RuntimeError("Model tidak memiliki dua kelas yang diharapkan.")

    prob_berantakan = class_probabilities[0]
    prob_rapi = class_probabilities[1]
    pred_label = 1 if prob_rapi >= 0.5 else 0
    confidence = float(max(prob_rapi, prob_berantakan))
    predicted_class = "Rapi (Tidy)" if pred_label == 1 else "Tidak Rapi (Berantakan)"

    return {
        "image_size": im_oriented.size,
        "predicted_class": predicted_class,
        "label": pred_label,
        "confidence": confidence,
        "prob_rapi": prob_rapi,
        "prob_berantakan": prob_berantakan,
    }


SAMPLE_DIR = CURRENT_DIR.parent / "2-data_understanding" / "data"
SAMPLE_IMAGES = {
    "rapi": SAMPLE_DIR / "RAPI" / "Kelompok 2" / "IMG_20261104_122311.jpg",
    "tidak-rapi": SAMPLE_DIR / "BERANTAKAN" / "Kelompok 2" / "IMG_20261104_122321.jpg",
}


def has_sample_images() -> bool:
    return all(path.is_file() for path in SAMPLE_IMAGES.values())


def predict_sample_image(kind: str) -> dict:
    """Jalankan inferensi nyata pada berkas contoh uji (Kelompok 2) untuk tombol Simulasi."""
    key = kind.strip().lower()
    if key not in SAMPLE_IMAGES:
        raise HTTPException(status_code=404, detail="Jenis simulasi harus 'rapi' atau 'tidak-rapi'.")
    sample_path = SAMPLE_IMAGES[key]
    if not sample_path.is_file():
        raise HTTPException(status_code=404, detail="Berkas sampel uji lokal tidak tersedia.")
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model atau Scaler belum dimuat di server.")

    start_time = time.time()
    with Image.open(sample_path) as image:
        image.load()
        result = predict_pil_image(image)
        preview = ImageOps.exif_transpose(image).convert("RGB")
        preview.thumbnail((640, 480), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        preview.save(buf, format="JPEG", quality=88)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    latency_ms = (time.time() - start_time) * 1000
    return {
        "filename": f"Kelompok 2/{sample_path.name}",
        "image_size": result["image_size"],
        "image_data_uri": f"data:image/jpeg;base64,{b64}",
        "predicted_class": result["predicted_class"],
        "label": result["label"],
        "confidence": round(result["confidence"], 4),
        "class_probabilities": {
            "Rapi (Tidy)": round(result["prob_rapi"], 4),
            "Tidak Rapi (Berantakan)": round(result["prob_berantakan"], 4),
        },
        "inference_latency_ms": round(latency_ms, 2),
        "status": "success",
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return render_rapiin_page(mode="deployment", has_samples=has_sample_images())


@app.post("/api/v1/sample-predict/{kind}")
def predict_sample(kind: str):
    return predict_sample_image(kind)


@app.get("/health")
def health_check():
    model_ready = model is not None and scaler is not None
    return {
        "status": "healthy" if model_ready else "unavailable",
        "service": "footwear-tidiness-classifier",
        "model_loaded": model_ready,
        "feature_count": len(feature_cols) if feature_cols is not None else 0,
        "timestamp": time.time()
    }


@app.post("/api/v1/predict")
async def predict_image(file: UploadFile = File(...)):
    start_time = time.time()
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(status_code=400, detail="File yang diunggah harus berformat gambar.")

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Gagal memproses file citra: {str(e)}")

    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model atau Scaler belum dimuat di server.")

    try:
        result = predict_pil_image(image)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal mengekstrak fitur atau memprediksi citra: {str(e)}")

    latency_ms = (time.time() - start_time) * 1000

    return {
        "filename": file.filename,
        "image_size": result["image_size"],
        "predicted_class": result["predicted_class"],
        "label": result["label"],
        "confidence": round(result["confidence"], 4),
        "class_probabilities": {
            "Rapi (Tidy)": round(result["prob_rapi"], 4),
            "Tidak Rapi (Berantakan)": round(result["prob_berantakan"], 4)
        },
        "inference_latency_ms": round(latency_ms, 2),
        "status": "success"
    }


if __name__ == "__main__":
    run_uvicorn_cli(
        app,
        default_port=8016,
        description="Jalankan Microservice Rapiin (Kamera Laptop / HP & REST API)",
    )
