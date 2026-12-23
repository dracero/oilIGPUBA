import logging
import time
from typing import List, Optional, Protocol

from .agents.geo_extractor import GeoExtractorAgent
from .agents.geohazard_risk import GeoHazardAgent
from .agents.site_feasibility import SiteFeasibilityAgent
from .schemas import AgentExecutionTrace, AnalyzeRequest, MultiAgentAnalysisResult

logger = logging.getLogger(__name__)


class PipelineObserver(Protocol):
    """Interfaz Observer para reaccionar a eventos de ejecución del pipeline."""

    def on_pipeline_start(self, request: AnalyzeRequest) -> None: ...
    def on_agent_complete(self, trace: AgentExecutionTrace) -> None: ...
    def on_pipeline_complete(self, result: MultiAgentAnalysisResult) -> None: ...


class LoggingPipelineObserver:
    """Observador por defecto que registra métricas de ejecución en logging estándar."""

    def on_pipeline_start(self, request: AnalyzeRequest) -> None:
        logger.info(
            f"=== Pipeline Oil & Gas iniciado para ({request.lat}, {request.lon}) [{request.facility_type}] ==="
        )

    def on_agent_complete(self, trace: AgentExecutionTrace) -> None:
        logger.info(
            f"[Observer] {trace.agent_id} ({trace.agent_name}) completado en {trace.duration_ms} ms"
        )

    def on_pipeline_complete(self, result: MultiAgentAnalysisResult) -> None:
        logger.info(f"=== Pipeline Oil & Gas completado en {result.execution_time_total_ms} ms ===")


class MultiAgentOrchestrator:
    """
    Orquestador del pipeline multiagente Oil & Gas con patrón Observer:
    1. GeoExtractorAgent (STAC + Copernicus DEM + SWIR/SAR + Cuenca)
    2. GeoHazardAgent (Gemini Decision: riesgo geohidrológico, aluvional y geotécnico)
    3. SiteFeasibilityAgent (Gemini Decision: constructibilidad A-D, HSE y obras civiles)
    """

    def __init__(self, observers: Optional[List[PipelineObserver]] = None):
        self.agent1 = GeoExtractorAgent()
        self.agent2 = GeoHazardAgent()
        self.agent3 = SiteFeasibilityAgent()
        self._observers: List[PipelineObserver] = (
            list(observers) if observers is not None else [LoggingPipelineObserver()]
        )

    def subscribe(self, observer: PipelineObserver) -> None:
        if observer not in self._observers:
            self._observers.append(observer)

    async def run(self, request: AnalyzeRequest) -> MultiAgentAnalysisResult:
        total_start = time.perf_counter()
        traces: List[AgentExecutionTrace] = []

        for obs in self._observers:
            obs.on_pipeline_start(request)

        geo_state, trace1 = await self.agent1.execute(request)
        traces.append(trace1)
        for obs in self._observers:
            obs.on_agent_complete(trace1)

        geohazard_profile, trace2 = await self.agent2.execute(geo_state)
        traces.append(trace2)
        for obs in self._observers:
            obs.on_agent_complete(trace2)

        verdict, trace3 = await self.agent3.execute(geo_state, geohazard_profile)
        traces.append(trace3)
        for obs in self._observers:
            obs.on_agent_complete(trace3)

        total_elapsed_ms = round((time.perf_counter() - total_start) * 1000, 2)
        result = MultiAgentAnalysisResult(
            request=request,
            geospatial=geo_state,
            geohazard=geohazard_profile,
            verdict=verdict,
            traces=traces,
            execution_time_total_ms=total_elapsed_ms,
        )
        for obs in self._observers:
            obs.on_pipeline_complete(result)
        return result


orchestrator = MultiAgentOrchestrator()
