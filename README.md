# Tomato Leaf Disease API

FastAPI + ONNX Runtime. Detects 9 tomato leaf diseases + healthy (98.9% on the test set).
Runs in about 110 MB of RAM, so it fits Render's free plan.

## Deploy on Render

1. Create a new GitHub repo (e.g. `tomato-disease-api`) and upload everything in this folder.
   Keep the folder structure: `app.py`, `requirements.txt`, `render.yaml`, `model/`, `static/`.
2. On render.com: **New + > Blueprint**, pick the repo. Render reads `render.yaml` and sets everything up.
   (Or **New + > Web Service** and enter by hand:
   Build: `pip install -r requirements.txt`
   Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`
   Env var: `PYTHON_VERSION` = `3.12.8`)
3. Wait for "Live". Open `https://<your-service>.onrender.com` and upload a leaf photo.

Free plan note: the service sleeps after 15 min idle, so the first request after that takes ~30-60 s.

## API

`POST /predict` with form-data field `file` (JPG/PNG, max 10 MB)

```bash
curl -F "file=@leaf.jpg" https://<your-service>.onrender.com/predict
```

```json
{
  "prediction": "Late blight",
  "confidence": 0.8521,
  "is_healthy": false,
  "unsure": false,
  "top3": [
    {"label": "Late blight", "confidence": 0.8521},
    {"label": "Early blight", "confidence": 0.1111},
    {"label": "Septoria leaf spot", "confidence": 0.0098}
  ]
}
```

JavaScript:

```js
const fd = new FormData();
fd.append("file", fileInput.files[0]);
const res = await fetch("https://<your-service>.onrender.com/predict", { method: "POST", body: fd });
const data = await res.json();
```

Other endpoints: `GET /health`, `GET /classes`, `GET /docs` (interactive API docs).

## Run locally

```bash
pip install -r requirements.txt
uvicorn app:app --reload
# open http://localhost:8000
```

## Notes
- `unsure: true` means confidence under 70%. Show "try a clearer photo" instead of a diagnosis.
- Trained on lab-style photos (one leaf, plain background). Real field photos will score lower.
- Any image gets forced into one of the 10 classes, even a non-tomato image.
- CORS is open to all origins. Restrict `allow_origins` in `app.py` before going to production.
