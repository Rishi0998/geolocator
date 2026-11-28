"""FastAPI application providing production image geolocation endpoints."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from geolocator.pipeline import GeolocationPipeline
from geolocator.schemas import Context, PipelineMode, Prediction

# Configure security-safe logger (Never log image content or predicted coordinates)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("geolocator.api")

pipeline = GeolocationPipeline()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager that preloads ML models once at API startup."""
    logger.info("Initializing API and preloading models...")
    pipeline.preload_models()
    yield
    logger.info("Shutting down API...")


app = FastAPI(
    title="Image Geolocation System API",
    description="Multi-signal image geolocation with calibrated confidence regions and privacy policy enforcement.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_IMAGE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB
ALLOWED_MIME_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/heic",
    "image/tiff",
}


@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """Health check probe."""
    return {"status": "healthy", "service": "geolocator-api"}


@app.get("/config")
async def get_config():
    """Return non-sensitive public configuration."""
    return {
        "max_upload_size_mb": 25,
        "allowed_mime_types": list(ALLOWED_MIME_TYPES),
        "supported_modes": ["fast", "accurate"],
        "default_granularity": "city",
        "conformal_nominal_coverage": 0.90,
    }


@app.post("/locate", response_model=Prediction)
async def locate_image(
    file: UploadFile = File(..., description="Target query image file"),
    owner_confirmed: bool = Form(
        default=False,
        description="Tick 'I own this photo or have permission' to unlock street-level resolution",
    ),
    mode: str = Form(default="accurate", description="Execution mode: fast | accurate"),
    time_hint: Optional[str] = Form(default=None, description="Optional ISO timestamp hint"),
    region_hint: Optional[str] = Form(
        default=None, description="Optional bounding box or country hint"
    ),
):
    """Predict geographic coordinates, calibrated uncertainty region, and evidence report."""
    content_type = file.content_type or "image/jpeg"
    if content_type.lower() not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file MIME type: {content_type}. Allowed: {sorted(ALLOWED_MIME_TYPES)}",
        )

    # Read bytes entirely in-memory (Never persist to disk)
    image_bytes = await file.read()
    if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image size exceeds maximum threshold of {MAX_IMAGE_SIZE_BYTES // (1024 * 1024)} MB",
        )

    ctx = Context(
        owner_confirmed=owner_confirmed,
        mode=PipelineMode(mode) if mode in ["fast", "accurate"] else PipelineMode.ACCURATE,
        time_hint=time_hint,
        region_hint=region_hint,
        offline_only=True,
    )

    logger.info(
        "Executing geolocation request (size=%d bytes, owner_confirmed=%s)",
        len(image_bytes),
        owner_confirmed,
    )

    try:
        prediction = await pipeline.locate(image_bytes, ctx)
        logger.info("Request completed successfully (granularity=%s)", prediction.granularity.value)
        return prediction
    except Exception as e:
        logger.error("Internal processing error during geolocation: %s", str(e), exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing the geolocation pipeline.",
        ) from e
