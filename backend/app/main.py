
"""API HTTP para clasificar imágenes de hojas con ResNet50."""

from __future__ import annotations

import io
import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.config import (
    ALLOWED_ORIGINS,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIZE_BYTES,
    MAX_IMAGE_SIZE_MB,
    MODEL_NAME,
)
from app.labels import describe_class
from app.potato import potato_predictor
from app.predictor import ModelNotReadyError, predictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


class ClassLabel(BaseModel):
    class_name: str
    crop: str
    condition: str
    crop_name: str
    condition_name: str


class TopPrediction(ClassLabel):
    confidence: float = Field(ge=0.0, le=1.0)


class PredictionResponse(ClassLabel):
    confidence: float | None = Field(ge=0.0, le=1.0)
    model: str
    top_3: list[TopPrediction]


class ModelResponse(BaseModel):
    model: str
    input_size: str
    max_files: int
    max_image_size_mb: int
    max_image_pixels: int
    image_formats: list[str]
    classes: list[ClassLabel]


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        predictor.load()
    except ModelNotReadyError as exc:
        logger.warning("Modelo aún no disponible: %s", exc)
    yield


app = FastAPI(
    title="ProyectoIA - API de clasificación foliar",
    description=(
        "API para clasificar imágenes de hojas de manzana, maíz, "
        "pimiento, papa y tomate mediante ResNet50."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# CORS: utiliza los orígenes configurados en config.py y .env
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["General"])
def root() -> dict[str, str]:
    return {
        "project": "ProyectoIA",
        "service": "API de clasificación de patologías foliares",
        "model": MODEL_NAME,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["General"])
def health() -> dict:
    model_status = predictor.status()
    return {
        "status": "ok" if model_status["model_loaded"] else "degraded",
        **model_status,
    }


@app.get("/model", response_model=ModelResponse, tags=["General"])
def model_info() -> ModelResponse:
    try:
        class_names = predictor.class_names()
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return ModelResponse(
        model=MODEL_NAME,
        input_size=predictor.status()["input_size"],
        max_files=1,
        max_image_size_mb=MAX_IMAGE_SIZE_MB,
        max_image_pixels=MAX_IMAGE_PIXELS,
        image_formats=sorted(ALLOWED_IMAGE_FORMATS),
        classes=[ClassLabel(**describe_class(name)) for name in class_names],
    )


def crop_filter(
    crop: Annotated[str, Form(description="Cultivo de la hoja según GET /model")],
) -> str:
    if crop == "Potato":
        return crop
    try:
        classes = predictor.class_names()
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not any(name.partition("___")[0] == crop for name in classes):
        raise HTTPException(status_code=422, detail="El cultivo indicado no está disponible.")
    return crop


CropFilter = Annotated[str, Depends(crop_filter)]


async def classify_upload(file: UploadFile, crop: str) -> PredictionResponse:
    try:
        content = await file.read(MAX_IMAGE_SIZE_BYTES + 1)
    finally:
        await file.close()

    if not content:
        raise HTTPException(status_code=400, detail="El archivo está vacío.")

    if len(content) > MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"La imagen supera el límite de {MAX_IMAGE_SIZE_MB} MB.",
        )

    try:
        with Image.open(io.BytesIO(content)) as image:
            image_format = image.format
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="La imagen supera los 25 megapíxeles.")
            image.verify()
    except Image.DecompressionBombError as exc:
        raise HTTPException(status_code=413, detail="La imagen supera los 25 megapíxeles.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="El archivo no contiene una imagen válida.",
        ) from exc

    if image_format not in ALLOWED_IMAGE_FORMATS:
        raise HTTPException(
            status_code=415,
            detail="Formato no compatible. Utilice JPEG, PNG o WEBP.",
        )

    try:
        if crop == "Potato":
            result = await run_in_threadpool(potato_predictor.predict, content)
        else:
            result = await run_in_threadpool(predictor.predict, content, image_format, crop)

    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    except Exception as exc:
        logger.exception("Error inesperado en /predict.")
        raise HTTPException(
            status_code=500,
            detail="Ocurrió un error interno al clasificar la imagen.",
        ) from exc

    return PredictionResponse(**result)


@app.post("/predict", response_model=PredictionResponse, tags=["Predicción"])
async def predict_image(
    file: Annotated[UploadFile, File(description="Imagen de una hoja: JPEG, PNG o WEBP")],
    crop: CropFilter,
) -> PredictionResponse:
    return await classify_upload(file, crop)
