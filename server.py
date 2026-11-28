"""Punto de entrada para servir Hoja Clara y su API en el mismo dominio."""

import os
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("MAX_IMAGE_SIZE_MB", "4")

from app.main import app as backend

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/api", backend)
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True))
