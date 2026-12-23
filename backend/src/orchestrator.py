import time
import logging
from .schemas import AnalyzeRequest, MultiAgentAnalysisResult
from .agents.geo_extractor import GeoExtractorAgent
from .agents.geohazard_risk import GeoHazardAgent
from .agents.site_feasibility import SiteFeasibilityAgent

logger = logging.getLogger(__name__)


class MultiAgentOrchestrator:
    """
    Orquestador del pipeline multiagente Oil & Gas:
    1. GeoExtractorAgent (STAC + Copernicus DEM + SWIR/SAR + Cuenca)
    2. GeoHazardAgent (Gemini Decision: riesgo geohidrológico, aluvional y geotécnico)
    3. SiteFeasibilityAgent (Gemini Decision: constructibilidad A-D, HSE y obras civiles)
    """

    def __init__(self):
        self.agent1 = GeoExtractorAgent()
        self.agent2 = GeoHazardAgent()
        self.agent3 = SiteFeasibilityAgent()

    async def run(self, request: AnalyzeRequest) -> MultiAgentAnalysisResult:
        total_start = time.perf_counter()
        traces = []

        logger.info(
            f"=== Pipeline Oil & Gas iniciado para ({request.lat}, {request.lon}) [{request.facility_type}] ==="
        )

        geo_state, trace1 = await self.agent1.execute(request)
        traces.append(trace1)

        geohazard_profile, trace2 = await self.agent2.execute(geo_state)
        traces.append(trace2)

        verdict, trace3 = await self.agent3.execute(geo_state, geohazard_profile)
        traces.append(trace3)

        total_elapsed_ms = round((time.perf_counter() - total_start) * 1000, 2)
        logger.info(f"=== Pipeline Oil & Gas completado en {total_elapsed_ms} ms ===")

        return MultiAgentAnalysisResult(
            request=request,
            geospatial=geo_state,
            geohazard=geohazard_profile,
            verdict=verdict,
            traces=traces,
            execution_time_total_ms=total_elapsed_ms,
        )


orchestrator = MultiAgentOrchestrator()
