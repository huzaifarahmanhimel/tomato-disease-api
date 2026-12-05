"""Tomato Leaf Disease API (FastAPI + ONNX Runtime).

Endpoints
  GET  /          simple upload page
  GET  /health    health check (Render uses this)
  GET  /classes   list of classes the model knows
  POST /predict   form-data field "file" (jpg/png) -> JSON prediction
"""
import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

HERE = Path(__file__).parent
LABELS = json.loads((HERE / "model" / "labels.json").read_text())
NAMES = LABELS["display_names"]
CONFIDENCE_THRESHOLD = 0.70  # below this we flag the result as "unsure"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
SESSION = ort.InferenceSession(
    str(HERE / "model" / "tomato_leaf_model.onnx"), opts, providers=["CPUExecutionProvider"]
)
INPUT_NAME = SESSION.get_inputs()[0].name

app = FastAPI(title="Tomato Leaf Disease API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def preprocess(data: bytes) -> np.ndarray:
    """Same steps as training: 128 -> 112 resize, centre crop 96, scale to 0..1."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    img = img.resize((128, 128), Image.BILINEAR).resize((112, 112), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)[8:104, 8:104] / 255.0
    return arr.transpose(2, 0, 1)[None]  # 1 x 3 x 96 x 96


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/classes")
def classes():
    return {"classes": NAMES}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image too large (max 10 MB)")
    try:
        x = preprocess(data)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Could not read image. Send a JPG or PNG.")

    probs = SESSION.run(None, {INPUT_NAME: x})[0][0]
    order = np.argsort(probs)[::-1]
    top = order[0]
    confidence = float(probs[top])
    return {
        "prediction": NAMES[top],
        "confidence": round(confidence, 4),
        "is_healthy": NAMES[top] == "healthy",
        "unsure": confidence < CONFIDENCE_THRESHOLD,
        "top3": [{"label": NAMES[i], "confidence": round(float(probs[i]), 4)} for i in order[:3]],
    }
