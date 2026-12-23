import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from .config import (
    GEMINI_API_KEY,
    GEMINI_FALLBACK_MODELS,
    GEMINI_MODEL,
    GEMINI_TIMEOUT_SEC,
    HOST,
    PORT,
)
from .orchestrator import orchestrator
from .presets import PRESET_LOCATIONS
from .schemas import AnalyzeRequest, MultiAgentAnalysisResult, PresetLocation
from .services.key_rotator import key_rotator, mask_api_key

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("petroigpuba_backend")

app = FastAPI(
    title="petroIGPUBA Oil & Gas API - Prefactibilidad Geoespacial y HSE",
    description=(
        "Sistema Multiagente con Gemini Decision, Rotador de API Keys y Telemetría "
        "Satelital Real (Microsoft Planetary Computer STAC + OSM) para locaciones, ductos y geotecnia Oil & Gas"
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    rotator_status = key_rotator.get_status()
    return {
        "app": "petroIGPUBA Oil & Gas API - Satelital Real",
        "status": "online",
        "docs": "/docs",
        "multiagent": ["GeoExtractorAgent", "GeoHazardAgent", "SiteFeasibilityAgent"],
        "decision_engine": "gemini_decision",
        "gemini_configured": rotator_status["total_unique_keys"] > 0 or bool(GEMINI_API_KEY),
        "api_keys_pool_size": rotator_status["total_unique_keys"],
        "gemini_model": GEMINI_MODEL,
        "gemini_fallback_models": GEMINI_FALLBACK_MODELS,
        "gemini_timeout_sec": GEMINI_TIMEOUT_SEC,
    }


@app.get("/api/health")
async def health_check():
    rotator_status = key_rotator.get_status()
    return {
        "status": "healthy",
        "decision_engine": "gemini_decision",
        "gemini_api_key_configured": rotator_status["total_unique_keys"] > 0 or bool(GEMINI_API_KEY),
        "api_key_prefix": mask_api_key(GEMINI_API_KEY) if GEMINI_API_KEY else None,
        "gemini_model": GEMINI_MODEL,
        "gemini_fallback_models": GEMINI_FALLBACK_MODELS,
        "gemini_timeout_sec": GEMINI_TIMEOUT_SEC,
        "key_rotator": rotator_status,
        "coverage": "Cuencas Argentinas + Global (Planetary Computer STAC + OSM)",
    }


@app.get("/api/keys/status")
async def get_keys_status():
    return key_rotator.get_status()


@app.get("/api/presets", response_model=list[PresetLocation])
async def get_presets():
    return PRESET_LOCATIONS


@app.post("/api/analyze", response_model=MultiAgentAnalysisResult)
async def analyze_site(request: AnalyzeRequest):
    logger.info(
        f"Evaluación Oil & Gas recibida: ({request.lat}, {request.lon}) - "
        f"'{request.site_name}' [{request.facility_type}]"
    )

    if not (-90.0 <= request.lat <= 90.0 and -180.0 <= request.lon <= 180.0):
        raise HTTPException(status_code=422, detail="Coordenadas WGS84 fuera de rango válido.")

    try:
        return await orchestrator.run(request)
    except Exception as e:
        logger.exception("Error durante la ejecución del pipeline multiagente Oil & Gas")
        raise HTTPException(status_code=500, detail=f"Error en el análisis multiagente: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.main:app", host=HOST, port=PORT, reload=True)
