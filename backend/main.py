"""FastAPI inference service for the FaceForensics++ PyTorch models."""
from __future__ import annotations

import base64
import io
import logging
import os
import time
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

from train_pipeline import FaceDataset, gradcam_overlay, make_model

LOGGER = logging.getLogger("deepfake.api")
ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class InferenceService:
    def __init__(self) -> None:
        self.models: dict[str, torch.nn.Module] = {}
        self.detector: Any = None
        self.loaded_checkpoints: dict[str, str] = {}
        self.demo_mode = True
        self.ready = False
        self.init_error: str | None = None
        self.lock = threading.Lock()

    def load(self) -> None:
        """Initialize models without downloads; load optional local fine-tuned state dicts."""
        try:
            from facenet_pytorch import MTCNN

            self.detector = MTCNN(keep_all=True, device=DEVICE)
            checkpoint_paths = {
                "efficientnet_b4": Path(os.getenv("EFFICIENTNET_CHECKPOINT", ROOT / "results/checkpoints/efficientnet_b4.pth")),
                "xception": Path(os.getenv("XCEPTION_CHECKPOINT", ROOT / "results/checkpoints/xception.pth")),
            }
            for name in checkpoint_paths:
                model = make_model(name, pretrained=False)
                checkpoint_path = checkpoint_paths[name]
                if checkpoint_path.is_file():
                    try:
                        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    except TypeError:
                        checkpoint = torch.load(checkpoint_path, map_location="cpu")
                    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
                    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
                        state_dict = state_dict["model_state_dict"]
                    model.load_state_dict(state_dict, strict=True)
                    metadata = checkpoint.get("metadata", {}) if isinstance(checkpoint, dict) else {}
                    if metadata.get("training_source") == "faceforensics_dataset":
                        self.loaded_checkpoints[name] = str(checkpoint_path)
                    else:
                        LOGGER.warning("Ignoring checkpoint without real-dataset provenance: %s", checkpoint_path)
                model.eval().to(DEVICE)
                self.models[name] = model
            self.demo_mode = len(self.loaded_checkpoints) != 2
            self.ready = True
            LOGGER.info("Inference ready on %s; fine-tuned checkpoints=%s; demo_mode=%s", DEVICE, list(self.loaded_checkpoints), self.demo_mode)
        except Exception as exc:  # Keep /health available and return a useful API error.
            self.init_error = f"{type(exc).__name__}: {exc}"
            LOGGER.exception("Model initialization failed")

    @staticmethod
    def _encode_jpeg(image: Image.Image) -> str:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90, optimize=True)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def analyze(self, image: Image.Image) -> dict[str, Any]:
        if not self.ready:
            raise HTTPException(status_code=503, detail=f"Inference service is not ready: {self.init_error or 'initializing'}")
        rgb = np.asarray(image.convert("RGB"))
        try:
            boxes, scores, landmarks = self.detector.detect(rgb, landmarks=True)
        except Exception as exc:
            LOGGER.exception("MTCNN detection failed")
            raise HTTPException(status_code=503, detail=f"Face detector unavailable: {exc}") from exc
        if boxes is None or scores is None or len(boxes) == 0:
            raise HTTPException(status_code=422, detail="No face detected. Upload a clear, front-facing face image.")
        face_index = int(np.argmax(scores))
        if scores[face_index] is None or scores[face_index] < 0.80:
            raise HTTPException(status_code=422, detail="Face detection confidence is too low. Try a clearer image.")

        x1, y1, x2, y2 = boxes[face_index]
        left_eye, right_eye = landmarks[face_index][:2]
        angle = float(np.degrees(np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0])))
        eye_center = (float((left_eye[0] + right_eye[0]) / 2), float((left_eye[1] + right_eye[1]) / 2))
        aligned = image.convert("RGB").rotate(angle, resample=Image.Resampling.BICUBIC, center=eye_center, expand=False)
        center_x, center_y = float((x1 + x2) / 2), float((y1 + y2) / 2)
        half_width, half_height = float((x2 - x1) * 1.3 / 2), float((y2 - y1) * 1.3 / 2)
        crop_box = (
            max(0, int(center_x - half_width)),
            max(0, int(center_y - half_height)),
            min(aligned.width, int(center_x + half_width)),
            min(aligned.height, int(center_y + half_height)),
        )
        face = aligned.crop(crop_box)
        if face.width < 2 or face.height < 2:
            raise HTTPException(status_code=422, detail="Detected face crop is invalid. Try another image.")

        efficient_tensor, _ = FaceDataset([(face, 0)], image_size=224)[0]
        xception_tensor, _ = FaceDataset([(face, 0)], image_size=299)[0]
        try:
            # Grad-CAM installs a temporary module hook; serialize model use so
            # concurrent requests cannot mix activations between image uploads.
            with self.lock:
                with torch.inference_mode():
                    efficient_probability = float(torch.sigmoid(self.models["efficientnet_b4"](efficient_tensor.unsqueeze(0).to(DEVICE)).reshape(-1)[0]).item())
                    xception_probability = float(torch.sigmoid(self.models["xception"](xception_tensor.unsqueeze(0).to(DEVICE)).reshape(-1)[0]).item())
                overlay_array = gradcam_overlay(self.models["xception"], xception_tensor, DEVICE)
        except Exception as exc:
            LOGGER.exception("Grad-CAM generation failed")
            raise HTTPException(status_code=500, detail=f"Could not generate Grad-CAM: {exc}") from exc
        ensemble_probability = 0.5 * efficient_probability + 0.5 * xception_probability
        verdict = "FAKE" if ensemble_probability >= 0.5 else "REAL"
        confidence = ensemble_probability if verdict == "FAKE" else 1.0 - ensemble_probability
        overlay = Image.fromarray(overlay_array)
        return {
            "verdict": verdict,
            "confidence": round(confidence * 100, 2),
            "scores": {
                "efficientnet_b4": round(efficient_probability * 100, 2),
                "xception": round(xception_probability * 100, 2),
                "ensemble_fake_probability": round(ensemble_probability * 100, 2),
            },
            "face_detected": True,
            "alignment": {"method": "MTCNN eye landmarks", "crop_margin": 1.3},
            "cropped_face_base64": self._encode_jpeg(face),
            "gradcam_overlay_base64": self._encode_jpeg(overlay),
            "processing_notice": "DEMO / UNTRAINED MODEL WEIGHTS — predictions are not validated until local FaceForensics++ checkpoints are trained and loaded." if self.demo_mode else None,
            "processing_time_ms": None,
            "device": str(DEVICE),
        }


service = InferenceService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    service.load()
    yield


app = FastAPI(title="Cyber-Forensic AI Studio API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if service.ready else "degraded",
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "models_ready": service.ready,
        "fine_tuned_weights_loaded": len(service.loaded_checkpoints) == 2,
        "loaded_checkpoints": service.loaded_checkpoints,
        "mode": "fine_tuned" if len(service.loaded_checkpoints) == 2 else "demo_untrained",
        "demo_notice": "Model outputs are illustrative only until FaceForensics++-trained checkpoints are loaded." if service.demo_mode else None,
        "initialization_error": service.init_error,
    }


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)) -> dict[str, Any]:
    content_type = (file.content_type or "").lower()
    suffix = Path(file.filename or "").suffix.lower()
    if content_type not in {"image/jpeg", "image/png", "image/webp"} and suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(status_code=415, detail="Supported image types: JPG, PNG, WEBP.")
    payload = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large; maximum upload size is 10 MB.")
    started = time.perf_counter()
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(payload))).convert("RGB")
        image.load()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.") from exc
    if image.width > 6000 or image.height > 6000:
        raise HTTPException(status_code=413, detail="Image dimensions exceed the 6000px limit.")
    result = await run_in_threadpool(service.analyze, image)
    result["processing_time_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return result
