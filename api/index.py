"""HTTP API. On Vercel, vercel.json routes /api/* to this FastAPI app."""

from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import InvalidImage, analyze  # noqa: E402

# Vercel rejects request bodies above 4.5 MB before they reach this code.
MAX_UPLOAD_BYTES = 4_500_000

app = FastAPI(title="Chest X-ray Classifier", docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/predict")
async def predict(request: Request):
    """Accept the raw image bytes as the request body."""
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "The image is larger than 4.5 MB.")
    if not data:
        raise HTTPException(400, "No image was uploaded.")
    try:
        return await run_in_threadpool(analyze, bytes(data))
    except InvalidImage as exc:
        raise HTTPException(400, str(exc)) from exc
