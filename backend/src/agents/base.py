from abc import ABC, abstractmethod
import time
from typing import Any, Dict, Tuple

from ..schemas import AgentExecutionTrace


class BaseAnalysisAgent(ABC):
    """
    Template Method para agentes del pipeline multiagente petroIGPUBA.
    Mide duración de ejecución, estandariza trazas y delega la lógica específica a `_run`.
    """

    agent_id: str = ""
    name: str = ""

    async def execute(self, *args: Any, **kwargs: Any) -> Tuple[Any, AgentExecutionTrace]:
        start_time = time.perf_counter()
        result, highlights = await self._run(*args, **kwargs)
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        trace = AgentExecutionTrace(
            agent_id=self.agent_id,
            agent_name=self.name,
            status="completed",
            duration_ms=elapsed_ms,
            highlights=highlights,
        )
        return result, trace

    @abstractmethod
    async def _run(self, *args: Any, **kwargs: Any) -> Tuple[Any, Dict[str, Any]]:
        raise NotImplementedError
