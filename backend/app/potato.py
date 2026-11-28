"""Inferencia de MobileNetV2 para una foto de hoja de papa."""

import hashlib
import io
import json
import threading

import numpy as np
from PIL import Image, ImageOps

from app.config import ARTIFACTS_DIR
from app.predictor import ModelNotReadyError

MODEL_PATH = ARTIFACTS_DIR / "papa_ajuste_visual.keras"
CONFIG_PATH = ARTIFACTS_DIR / "papa_umbrales.json"

STATUSES = {
    "sin_signos_claros": "Sin signos claros de tizón en la foto",
    "signos_compatibles": "Signos compatibles con tizón",
    "no_concluyente": "Imagen no concluyente",
}


class PotatoPredictor:
    def __init__(self):
        self._lock = threading.RLock()
        self._model = None
        self._thresholds = None

    def load(self):
        with self._lock:
            if self._model is not None:
                return
            try:
                import tensorflow as tf

                config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                low, high = config["bajo"], config["alto"]
                if not 0 <= low < high <= 1:
                    raise ValueError("Umbrales de papa inválidos.")
                if hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() != config["sha256_modelo"]:
                    raise ValueError("Los umbrales corresponden a otro modelo de papa.")
                model = tf.keras.models.load_model(MODEL_PATH, compile=False)
                if model.input_shape != (None, 160, 160, 3) or model.output_shape != (None, 1):
                    raise ValueError("Dimensiones del modelo de papa inválidas.")
                self._thresholds = (low, high)
                self._model = model
            except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
                raise ModelNotReadyError("Revisa los artefactos del modelo de papa.") from exc

    def predict(self, payload: bytes):
        self.load()
        with Image.open(io.BytesIO(payload)) as image:
            image.draft("RGB", (320, 320))
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            pixels = np.asarray(rgb.resize((160, 160), Image.Resampling.BILINEAR), dtype=np.float32)
        with self._lock:
            score = float(self._model(pixels[None, ...], training=False).numpy()[0, 0])
        if not 0 <= score <= 1:
            raise ValueError("La puntuación de papa no es válida.")
        low, high = self._thresholds
        if score < low:
            status = "sin_signos_claros"
        elif score >= high:
            status = "signos_compatibles"
        else:
            status = "no_concluyente"
        return {
            "class_name": f"Potato___{status}",
            "crop": "Potato",
            "crop_name": "Papa",
            "condition": status,
            "condition_name": STATUSES[status],
            "confidence": None,
            "model": "MobileNetV2",
            "top_3": [],
        }


potato_predictor = PotatoPredictor()
