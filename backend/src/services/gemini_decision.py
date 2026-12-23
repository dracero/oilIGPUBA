import asyncio
import json
import logging
import re
from typing import Any, Dict, List, Optional, Set

import httpx

from ..config import (
    GEMINI_API_KEY,
    GEMINI_FALLBACK_MODELS,
    GEMINI_MAX_ATTEMPTS,
    GEMINI_MAX_OUTPUT_TOKENS,
    GEMINI_MODEL,
    GEMINI_TIMEOUT_SEC,
)
from .decision_strategies import CalibratedFallbackEngine, ModelConfigFactory
from .decision_types import (
    ChoiceQuestion,
    ChoiceResult,
    DecisionQuestion,
    GeminiDecisionResponse,
    ProbabilityQuestion,
    ProbabilityResult,
    ScoreQuestion,
    ScoreResult,
)
from .key_rotator import ROTATABLE_STATUS_CODES, key_rotator, mask_api_key

logger = logging.getLogger(__name__)

_AUTH_STATUS_CODES: Set[int] = {401, 403}
_fallback_engine = CalibratedFallbackEngine()

__all__ = [
    "ChoiceQuestion",
    "ChoiceResult",
    "DecisionQuestion",
    "GeminiDecisionResponse",
    "GeminiDecisionService",
    "ProbabilityQuestion",
    "ProbabilityResult",
    "ScoreQuestion",
    "ScoreResult",
    "_build_generation_config",
    "_compute_calibrated_fallback",
    "gemini_decision_service",
]


def _build_generation_config(model_name: str) -> Dict[str, Any]:
    """Configuración optimizada para baja latencia vía ModelConfigFactory (Strategy + Factory)."""
    return ModelConfigFactory.for_model(model_name).build(GEMINI_MAX_OUTPUT_TOKENS)


def _compute_calibrated_fallback(
    state: Dict[str, Any], questions: Dict[str, DecisionQuestion]
) -> GeminiDecisionResponse:
    """Wrapper de compatibilidad hacia CalibratedFallbackEngine."""
    return _fallback_engine.evaluate(state, questions)


def _build_gemini_decision_prompt(
    state: Dict[str, Any], questions: Dict[str, DecisionQuestion]
) -> str:
    """Construye prompt compacto y estructurado con instrucciones y criterios explícitos."""
    spec: Dict[str, Any] = {"probabilities": {}, "scores": {}, "choices": {}}
    for q_key, q_obj in questions.items():
        if isinstance(q_obj, ProbabilityQuestion):
            spec["probabilities"][q_key] = q_obj.instructions
        elif isinstance(q_obj, ScoreQuestion):
            spec["scores"][q_key] = {
                "q": q_obj.instructions,
                "scale": {str(i): desc for i, desc in enumerate(q_obj.criteria)},
            }
        elif isinstance(q_obj, ChoiceQuestion):
            spec["choices"][q_key] = {
                "q": q_obj.instructions,
                "options": q_obj.criteria,
            }

    return (
        "Oil & Gas surface-engineering/HSE decision engine (real DEM, WorldCover, JRC, Sentinel-2, OSM). "
        "Rules: "
        "1) ocean/open water -> no_apto_exclusion, clase_D_exclusion, offshore_marino. "
        "2) river/lake/urban -> no_apto_exclusion, clase_D_exclusion. "
        "3) steep>=12% -> no_apto_exclusion (pads/plants) or condicionado_hse_ambiental/clase_C_compleja_hse (linear). "
        "4) riparian/wetland/forest/coast -> clase_C_compleja_hse. "
        "5) dry flat/rolling terrain -> apto_locacion_estandar/clase_A_optima (or apto_con_obras_civiles/clase_B_explanacion if moderate cut/fill). "
        f"State:{json.dumps(state, ensure_ascii=False, separators=(',', ':'))} "
        f"Questions:{json.dumps(spec, ensure_ascii=False, separators=(',', ':'))} "
        "Return ONLY raw JSON: "
        '{"probabilities":{"<k>":0.0},"scores":{"<k>":{"score":0,"confidence":0.92}},'
        '"choices":{"<k>":{"choice":"<opt>","probabilities":{"<opt>":1.0},"confidence":0.92}}}'
    )


def _merge_gemini_json_into_response(
    raw_text: str,
    baseline: GeminiDecisionResponse,
    questions: Dict[str, DecisionQuestion],
    model: str,
) -> GeminiDecisionResponse:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
    data = json.loads(cleaned)

    probabilities = dict(baseline.probabilities)
    scores = dict(baseline.scores)
    choices = dict(baseline.choices)

    raw_probs_map = data.get("probabilities")
    if not isinstance(raw_probs_map, dict):
        raw_probs_map = data.get("nouls", {}) if isinstance(data.get("nouls"), dict) else {}

    for q_key, q_obj in questions.items():
        if isinstance(q_obj, ProbabilityQuestion) and q_key in raw_probs_map:
            val = raw_probs_map[q_key]
            num = float(val.get("probability", val.get("noul", 0.0))) if isinstance(val, dict) else float(val)
            probabilities[q_key] = ProbabilityResult(probability=max(0.0, min(1.0, round(num, 3))))
        elif isinstance(q_obj, ScoreQuestion) and q_key in data.get("scores", {}):
            val = data["scores"][q_key]
            max_idx = max(0, len(q_obj.criteria) - 1)
            if isinstance(val, dict):
                s_num = float(val.get("score", 0.0))
                conf = float(val.get("confidence", 0.92))
            else:
                s_num, conf = float(val), 0.92
            scores[q_key] = ScoreResult(
                score=max(0.0, min(float(max_idx), round(s_num, 2))),
                confidence=max(0.5, min(0.99, round(conf, 3))),
            )
        elif isinstance(q_obj, ChoiceQuestion) and q_key in data.get("choices", {}):
            val = data["choices"][q_key]
            valid_options = list(q_obj.criteria.keys())
            if isinstance(val, dict) and valid_options:
                chosen = str(val.get("choice", ""))
                if chosen not in valid_options:
                    chosen = baseline.choices[q_key].choice
                raw_probs = val.get("probabilities", {})
                probs: Dict[str, float] = {}
                if isinstance(raw_probs, dict) and raw_probs:
                    total_p = sum(max(0.0, float(raw_probs.get(opt, 0.0))) for opt in valid_options)
                    if total_p > 0:
                        probs = {
                            opt: round(max(0.0, float(raw_probs.get(opt, 0.0))) / total_p, 3)
                            for opt in valid_options
                        }
                if not probs:
                    probs = baseline.choices[q_key].probabilities
                conf = float(val.get("confidence", 0.92))
                choices[q_key] = ChoiceResult(
                    choice=chosen,
                    probabilities=probs,
                    confidence=max(0.5, min(0.99, round(conf, 3))),
                )

    return GeminiDecisionResponse(
        probabilities=probabilities,
        scores=scores,
        choices=choices,
        engine="gemini_decision",
        model=model,
        fallback_used=False,
    )


class GeminiDecisionService:
    """Motor de decisiones estructuradas basado en Gemini REST API con rotación de claves y failover."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        fallback_models: Optional[List[str]] = None,
    ):
        self.default_api_key = api_key if api_key is not None else GEMINI_API_KEY
        self.model = model or GEMINI_MODEL
        self.fallback_models = (
            list(fallback_models) if fallback_models is not None else list(GEMINI_FALLBACK_MODELS)
        )
        self.rotator = key_rotator

    async def _call_gemini_with_key(
        self,
        client: httpx.AsyncClient,
        model_name: str,
        api_key: str,
        state: Dict[str, Any],
        questions: Dict[str, DecisionQuestion],
        baseline: GeminiDecisionResponse,
    ) -> GeminiDecisionResponse:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent"
        )
        payload = {
            "contents": [{"role": "user", "parts": [{"text": _build_gemini_decision_prompt(state, questions)}]}],
            "generationConfig": _build_generation_config(model_name),
        }
        resp = await client.post(url, json=payload, headers={"x-goog-api-key": api_key})

        if resp.status_code in (ROTATABLE_STATUS_CODES | _AUTH_STATUS_CODES):
            raise httpx.HTTPStatusError(f"HTTP {resp.status_code}", request=resp.request, response=resp)
        resp.raise_for_status()

        candidates = resp.json().get("candidates", [])
        if not candidates:
            raise ValueError("Respuesta Gemini sin candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        text_out = "".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought"))
        if not text_out:
            raise ValueError("Respuesta Gemini sin texto JSON")

        return _merge_gemini_json_into_response(text_out, baseline, questions, model_name)

    def _next_fallback_model(self, fallback_idx: int) -> tuple[Optional[str], int]:
        if fallback_idx < len(self.fallback_models):
            return self.fallback_models[fallback_idx], fallback_idx + 1
        return None, fallback_idx

    async def evaluate(
        self,
        state: Dict[str, Any],
        questions: Dict[str, DecisionQuestion],
    ) -> GeminiDecisionResponse:
        baseline = _compute_calibrated_fallback(state, questions)
        pool_size = self.rotator.pool_size

        if pool_size == 0 and not self.default_api_key:
            return baseline

        max_attempts = min(max(1, pool_size), max(1, GEMINI_MAX_ATTEMPTS))
        tried_keys: Set[str] = set()
        active_model = self.model
        fallback_idx = 0
        timeout_cfg = httpx.Timeout(GEMINI_TIMEOUT_SEC, connect=2.0)

        async with httpx.AsyncClient(timeout=timeout_cfg) as client:
            for attempt in range(1, max_attempts + 1):
                async with self.rotator.lease_key(exclude=tried_keys) as active_key:
                    key_to_use = active_key or self.default_api_key
                    if not key_to_use:
                        break
                    tried_keys.add(key_to_use)

                    try:
                        result = await self._call_gemini_with_key(
                            client, active_model, key_to_use, state, questions, baseline
                        )
                        self.rotator.report_success(key_to_use, status_code=200)
                        logger.info(
                            f"[GeminiDecision] Inferencia exitosa ({active_model}) con Key {mask_api_key(key_to_use)} "
                            f"(intento {attempt}/{max_attempts})"
                        )
                        return result

                    except httpx.HTTPStatusError as http_err:
                        code = http_err.response.status_code if http_err.response is not None else 503
                        if code in _AUTH_STATUS_CODES:
                            self.rotator.report_error(
                                key_to_use,
                                status_code=code,
                                reason=f"HTTP {code} en intento {attempt}/{max_attempts}",
                                cooldown_override_sec=120.0,
                            )
                        elif code == 503:
                            self.rotator.report_error(
                                key_to_use,
                                status_code=code,
                                reason=f"HTTP 503 ({active_model}) en intento {attempt}/{max_attempts}",
                                cooldown_override_sec=5.0,
                            )
                            if attempt < max_attempts:
                                nxt, fallback_idx = self._next_fallback_model(fallback_idx)
                                if nxt:
                                    active_model = nxt
                                    logger.info(f"[GeminiDecision] Failover rápido a modelo de respaldo: {active_model}")
                        else:
                            self.rotator.report_error(
                                key_to_use,
                                status_code=code,
                                reason=f"HTTP {code} ({active_model}) en intento {attempt}/{max_attempts}",
                            )
                            if attempt < max_attempts:
                                await asyncio.sleep(0.05)

                    except (httpx.TimeoutException, httpx.RequestError) as net_err:
                        self.rotator.report_error(
                            key_to_use,
                            status_code=503,
                            reason=f"{type(net_err).__name__} ({active_model}, 503/Timeout)",
                            cooldown_override_sec=5.0,
                        )
                        if attempt < max_attempts:
                            nxt, fallback_idx = self._next_fallback_model(fallback_idx)
                            if nxt:
                                active_model = nxt
                                logger.info(f"[GeminiDecision] Timeout; failover rápido a modelo de respaldo: {active_model}")

                    except Exception as exc:
                        status_code = getattr(exc, "status_code", None) or 503
                        self.rotator.report_error(
                            key_to_use,
                            status_code=int(status_code),
                            reason=f"{type(exc).__name__} ({active_model})",
                        )
                        if attempt < max_attempts:
                            await asyncio.sleep(0.05)

        logger.warning(
            f"[GeminiDecision] Sin respuesta remota ({len(tried_keys)} intentos); "
            "aplicando inferencia geotécnica/HSE calibrada de respaldo."
        )
        return baseline


gemini_decision_service = GeminiDecisionService()
