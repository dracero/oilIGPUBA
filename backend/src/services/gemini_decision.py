import asyncio
import json
import logging
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Union

import httpx

from ..config import (
    GEMINI_API_KEY,
    GEMINI_FALLBACK_MODELS,
    GEMINI_MAX_ATTEMPTS,
    GEMINI_MAX_OUTPUT_TOKENS,
    GEMINI_MODEL,
    GEMINI_TIMEOUT_SEC,
)
from .key_rotator import ROTATABLE_STATUS_CODES, key_rotator, mask_api_key

logger = logging.getLogger(__name__)

_AUTH_STATUS_CODES: Set[int] = {401, 403}


@dataclass
class ProbabilityQuestion:
    instructions: str


@dataclass
class ScoreQuestion:
    instructions: str
    criteria: List[str] = field(default_factory=list)


@dataclass
class ChoiceQuestion:
    instructions: str
    criteria: Dict[str, str] = field(default_factory=dict)


DecisionQuestion = Union[ProbabilityQuestion, ScoreQuestion, ChoiceQuestion]


@dataclass
class ProbabilityResult:
    probability: float


@dataclass
class ScoreResult:
    score: float
    confidence: float = 0.91


@dataclass
class ChoiceResult:
    choice: str
    probabilities: Dict[str, float]
    confidence: float = 0.92


@dataclass
class GeminiDecisionResponse:
    probabilities: Dict[str, ProbabilityResult]
    scores: Dict[str, ScoreResult]
    choices: Dict[str, ChoiceResult]
    engine: str = "gemini_decision"
    model: Optional[str] = None
    fallback_used: bool = False


def _compute_calibrated_fallback(
    state: Dict[str, Any], questions: Dict[str, DecisionQuestion]
) -> GeminiDecisionResponse:
    """
    Motor de respaldo geotécnico / HSE calibrado para Oil & Gas cuando la API de Gemini
    no está disponible o las claves están en cooldown.
    """
    probabilities: Dict[str, ProbabilityResult] = {}
    scores: Dict[str, ScoreResult] = {}
    choices: Dict[str, ChoiceResult] = {}

    env_type = str(state.get("entorno_detectado", "terreno_continental"))
    facility_type = str(state.get("tipo_obra", "well_pad"))
    water_dist_m = state.get("distancia_agua_m")
    wc_water = float(state.get("cobertura_agua_pct", 0.0))
    wc_wetland = float(state.get("cobertura_humedal_pct", 0.0))
    wc_urban = float(state.get("cobertura_urbana_pct", 0.0))

    dep = float(state.get("indice_depresion_relativa_0_a_1", 0.25))
    jrc = float(state.get("recurrencia_historica_agua_jrc_pct", 0.0))
    slope_pct = float(state.get("pendiente_porcentaje", 0.5))
    ls_factor = float(state.get("factor_erosion_usle_ls", 0.2))
    napa_m = float(state.get("profundidad_napa_m", state.get("profundidad_napa_freatica_estimada_m", 3.0)))
    cut_fill_m3 = float(state.get("corte_relleno_m3", 0.0))

    is_water_body = env_type in (
        "oceano_mar_abierto",
        "cuerpo_agua_abierto",
        "cauce_fluvial_rio",
        "laguna_cuerpo_agua",
    )
    is_ocean = env_type == "oceano_mar_abierto"
    is_urban = env_type == "area_urbana"
    is_coast = env_type == "borde_costero_marino"
    is_wetland = env_type == "humedal_delta"
    is_riparian = env_type == "zona_ribereña_fluvial"
    is_forest = env_type == "bosque_monte"
    is_steep = env_type == "relieve_serrano_escarpado" or (
        not is_water_body and not is_urban and slope_pct >= 10.0
    )
    is_mod_slope = (not is_steep) and (not is_water_body) and (slope_pct >= 4.0 or cut_fill_m3 >= 12000.0)
    is_linear_work = facility_type in ("pipeline", "access_road")

    # Probabilidad de amenaza geohidrológica/aluvional/geotécnica
    if is_water_body:
        hazard_p = 0.98
    elif is_wetland:
        hazard_p = min(0.94, max(0.68, 0.52 + 0.006 * jrc + 0.005 * wc_wetland + 0.006 * wc_water))
    elif is_riparian:
        dist_val = float(water_dist_m) if water_dist_m is not None else 250.0
        prox_term = max(0.0, (500.0 - min(500.0, dist_val)) / 800.0)
        hazard_p = min(0.88, max(0.45, 0.35 + prox_term + 0.007 * jrc + 0.008 * wc_water))
    elif is_steep:
        hazard_p = min(0.92, max(0.60, 0.45 + min(0.40, (slope_pct - 6.0) * 0.025) + min(0.15, ls_factor * 0.03)))
    elif is_coast:
        hazard_p = min(0.82, max(0.38, 0.30 + 0.006 * wc_water + 0.005 * jrc + min(0.25, slope_pct * 0.02)))
    elif is_urban:
        hazard_p = min(0.85, max(0.55, 0.55 + 0.004 * wc_urban))
    else:
        hazard_p = min(
            0.78,
            max(
                0.06,
                0.28 * dep
                + 0.007 * jrc
                + 0.006 * wc_water
                + 0.004 * wc_wetland
                + max(0.0, (1.5 - napa_m) * 0.12)
                + min(0.28, max(0.0, slope_pct - 2.0) * 0.045),
            ),
        )

    hazard_p = round(float(state.get("probabilidad_amenaza_geohidrologica", hazard_p)), 3)

    for q_key, q_obj in questions.items():
        if isinstance(q_obj, ProbabilityQuestion):
            if q_key == "riesgo_geohidrologico_critico":
                probabilities[q_key] = ProbabilityResult(probability=hazard_p)
            elif q_key == "requiere_obras_civiles":
                if is_water_body or is_urban:
                    p_obras = 0.90 if is_linear_work and env_type == "cauce_fluvial_rio" else 0.10
                elif is_steep or is_riparian or is_mod_slope or hazard_p >= 0.32 or cut_fill_m3 >= 3500.0:
                    p_obras = min(0.96, max(0.52, 0.42 + hazard_p * 0.45 + (0.15 if cut_fill_m3 >= 8000 else 0.0)))
                else:
                    p_obras = min(0.55, max(0.18, 0.20 + hazard_p * 0.40 + min(0.20, cut_fill_m3 / 15000.0)))
                probabilities[q_key] = ProbabilityResult(probability=round(p_obras, 3))
            elif q_key == "requiere_estudio_hse":
                if is_urban or is_wetland or is_forest or is_water_body or is_riparian or is_coast:
                    p_hse = 0.92
                elif is_steep or wc_wetland >= 5.0 or jrc >= 10.0:
                    p_hse = 0.78
                else:
                    p_hse = round(min(0.65, max(0.22, 0.24 + hazard_p * 0.35)), 3)
                probabilities[q_key] = ProbabilityResult(probability=round(p_hse, 3))
            else:
                probabilities[q_key] = ProbabilityResult(probability=hazard_p)

        elif isinstance(q_obj, ScoreQuestion):
            if q_key == "severidad_geotecnica":
                if is_water_body or is_urban or (is_steep and slope_pct >= 14.0) or (is_wetland and wc_wetland + wc_water >= 45.0):
                    s_val = 3.0
                elif is_riparian or is_steep or is_coast or is_wetland or hazard_p >= 0.45:
                    s_val = 2.0
                elif is_mod_slope or slope_pct >= 2.5 or hazard_p >= 0.22:
                    s_val = 1.0
                else:
                    s_val = 0.0
                scores[q_key] = ScoreResult(score=s_val, confidence=0.92)
            elif q_key == "viabilidad_logistica":
                if is_water_body or is_urban or (is_steep and not is_linear_work and slope_pct >= 12.0):
                    v_val = 0.0
                elif is_steep or is_wetland or is_riparian or is_forest or is_coast or is_mod_slope or cut_fill_m3 >= 12000.0:
                    v_val = 1.0
                else:
                    v_val = 2.0
                scores[q_key] = ScoreResult(score=v_val, confidence=0.90)
            else:
                scores[q_key] = ScoreResult(score=1.0, confidence=0.88)

        elif isinstance(q_obj, ChoiceQuestion):
            if q_key == "amenaza_dominante":
                if is_ocean or is_coast or env_type == "cuerpo_agua_abierto":
                    probs = {
                        "dinamica_marina_costera": 0.80,
                        "aluvion_socavacion_fluvial": 0.10,
                        "anegamiento_napa_somera": 0.05,
                        "inestabilidad_talud_escarpa": 0.03,
                        "estable_sin_amenaza_critica": 0.02,
                    }
                elif is_riparian or env_type == "cauce_fluvial_rio" or (jrc >= 25.0 and slope_pct >= 0.6):
                    probs = {
                        "aluvion_socavacion_fluvial": 0.74,
                        "anegamiento_napa_somera": 0.14,
                        "inestabilidad_talud_escarpa": 0.06,
                        "dinamica_marina_costera": 0.03,
                        "estable_sin_amenaza_critica": 0.03,
                    }
                elif is_steep or slope_pct >= 6.0 or ls_factor >= 2.0:
                    probs = {
                        "inestabilidad_talud_escarpa": 0.72,
                        "aluvion_socavacion_fluvial": 0.19,
                        "anegamiento_napa_somera": 0.04,
                        "dinamica_marina_costera": 0.02,
                        "estable_sin_amenaza_critica": 0.03,
                    }
                elif is_wetland or env_type == "laguna_cuerpo_agua" or napa_m <= 1.3 or jrc >= 20.0:
                    probs = {
                        "anegamiento_napa_somera": 0.72,
                        "aluvion_socavacion_fluvial": 0.16,
                        "inestabilidad_talud_escarpa": 0.05,
                        "dinamica_marina_costera": 0.03,
                        "estable_sin_amenaza_critica": 0.04,
                    }
                else:
                    probs = {
                        "estable_sin_amenaza_critica": 0.76,
                        "aluvion_socavacion_fluvial": 0.12,
                        "inestabilidad_talud_escarpa": 0.06,
                        "anegamiento_napa_somera": 0.04,
                        "dinamica_marina_costera": 0.02,
                    }
                top_c = max(probs.items(), key=lambda kv: kv[1])[0]
                choices[q_key] = ChoiceResult(choice=top_c, probabilities=probs, confidence=0.92)

            elif q_key == "aptitud_emplazamiento":
                if is_water_body or is_urban or (is_steep and not is_linear_work and slope_pct >= 12.0):
                    probs = {
                        "no_apto_exclusion": 0.89,
                        "condicionado_hse_ambiental": 0.08,
                        "apto_con_obras_civiles": 0.02,
                        "apto_locacion_estandar": 0.01,
                    }
                elif is_wetland or is_forest or is_riparian or is_coast or is_steep:
                    probs = {
                        "condicionado_hse_ambiental": 0.68,
                        "apto_con_obras_civiles": 0.17,
                        "no_apto_exclusion": 0.13,
                        "apto_locacion_estandar": 0.02,
                    }
                elif is_mod_slope or slope_pct >= 2.8 or hazard_p >= 0.28 or cut_fill_m3 >= 4500.0:
                    probs = {
                        "apto_con_obras_civiles": 0.68,
                        "apto_locacion_estandar": 0.20,
                        "condicionado_hse_ambiental": 0.10,
                        "no_apto_exclusion": 0.02,
                    }
                else:
                    probs = {
                        "apto_locacion_estandar": 0.82,
                        "apto_con_obras_civiles": 0.14,
                        "condicionado_hse_ambiental": 0.03,
                        "no_apto_exclusion": 0.01,
                    }
                top_c = max(probs.items(), key=lambda kv: kv[1])[0]
                choices[q_key] = ChoiceResult(choice=top_c, probabilities=probs, confidence=0.92)

            elif q_key == "clase_constructibilidad":
                if is_water_body or is_urban or (is_steep and not is_linear_work and slope_pct >= 12.0):
                    probs = {
                        "clase_D_exclusion": 0.88,
                        "clase_C_compleja_hse": 0.09,
                        "clase_B_explanacion": 0.02,
                        "clase_A_optima": 0.01,
                    }
                elif is_wetland or is_forest or is_riparian or is_coast or is_steep:
                    probs = {
                        "clase_C_compleja_hse": 0.69,
                        "clase_B_explanacion": 0.16,
                        "clase_D_exclusion": 0.13,
                        "clase_A_optima": 0.02,
                    }
                elif is_mod_slope or slope_pct >= 2.8 or hazard_p >= 0.28 or cut_fill_m3 >= 4500.0:
                    probs = {
                        "clase_B_explanacion": 0.69,
                        "clase_A_optima": 0.19,
                        "clase_C_compleja_hse": 0.10,
                        "clase_D_exclusion": 0.02,
                    }
                else:
                    probs = {
                        "clase_A_optima": 0.81,
                        "clase_B_explanacion": 0.15,
                        "clase_C_compleja_hse": 0.03,
                        "clase_D_exclusion": 0.01,
                    }
                top_c = max(probs.items(), key=lambda kv: kv[1])[0]
                choices[q_key] = ChoiceResult(choice=top_c, probabilities=probs, confidence=0.91)

            elif q_key == "restriccion_dominante":
                if is_ocean or env_type == "cuerpo_agua_abierto":
                    probs = {
                        "offshore_marino": 0.86,
                        "hidrologica_aluvional": 0.06,
                        "ambiental_hse_urbana": 0.05,
                        "topografica_geotecnica": 0.02,
                        "sin_restriccion_critica": 0.01,
                    }
                elif is_urban or is_wetland or is_forest or is_coast:
                    probs = {
                        "ambiental_hse_urbana": 0.72,
                        "hidrologica_aluvional": 0.16,
                        "topografica_geotecnica": 0.07,
                        "offshore_marino": 0.03,
                        "sin_restriccion_critica": 0.02,
                    }
                elif is_riparian or env_type in ("cauce_fluvial_rio", "laguna_cuerpo_agua") or jrc >= 20.0:
                    probs = {
                        "hidrologica_aluvional": 0.74,
                        "ambiental_hse_urbana": 0.15,
                        "topografica_geotecnica": 0.07,
                        "offshore_marino": 0.02,
                        "sin_restriccion_critica": 0.02,
                    }
                elif is_steep or is_mod_slope or slope_pct >= 4.0 or cut_fill_m3 >= 10000.0:
                    probs = {
                        "topografica_geotecnica": 0.73,
                        "hidrologica_aluvional": 0.14,
                        "ambiental_hse_urbana": 0.08,
                        "offshore_marino": 0.01,
                        "sin_restriccion_critica": 0.04,
                    }
                else:
                    probs = {
                        "sin_restriccion_critica": 0.78,
                        "topografica_geotecnica": 0.09,
                        "hidrologica_aluvional": 0.07,
                        "ambiental_hse_urbana": 0.05,
                        "offshore_marino": 0.01,
                    }
                top_c = max(probs.items(), key=lambda kv: kv[1])[0]
                choices[q_key] = ChoiceResult(choice=top_c, probabilities=probs, confidence=0.90)

    return GeminiDecisionResponse(
        probabilities=probabilities,
        scores=scores,
        choices=choices,
        engine="deterministic_fallback",
        model=None,
        fallback_used=True,
    )


def _build_generation_config(model_name: str) -> Dict[str, Any]:
    """Configuración optimizada para baja latencia por familia de modelo Gemini."""
    cfg: Dict[str, Any] = {
        "maxOutputTokens": min(GEMINI_MAX_OUTPUT_TOKENS, 1024),
        "responseMimeType": "application/json",
    }
    if model_name.startswith("gemini-3"):
        cfg["thinkingConfig"] = {
            "thinkingLevel": "MINIMAL",
            "includeThoughts": False,
        }
    elif model_name.startswith("gemini-2.5"):
        cfg["temperature"] = 0.1
        cfg["thinkingConfig"] = {
            "thinkingBudget": 0,
        }
    else:
        cfg["temperature"] = 0.1
    return cfg


def _build_gemini_decision_prompt(
    state: Dict[str, Any], questions: Dict[str, DecisionQuestion]
) -> str:
    """Construye prompt compacto y estructurado con instrucciones y criterios explícitos para Gemini Decision."""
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
            if isinstance(val, dict):
                num = float(val.get("probability", val.get("noul", 0.0)))
            else:
                num = float(val)
            probabilities[q_key] = ProbabilityResult(probability=max(0.0, min(1.0, round(num, 3))))
        elif isinstance(q_obj, ScoreQuestion) and q_key in data.get("scores", {}):
            val = data["scores"][q_key]
            max_idx = max(0, len(q_obj.criteria) - 1)
            if isinstance(val, dict):
                s_num = float(val.get("score", 0.0))
                conf = float(val.get("confidence", 0.92))
            else:
                s_num = float(val)
                conf = 0.92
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
    """Motor de decisiones estructuradas basado en Gemini REST API con rotación de claves y failover de modelo."""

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
        prompt = _build_gemini_decision_prompt(state, questions)
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": _build_generation_config(model_name),
        }
        headers = {"x-goog-api-key": api_key}

        resp = await client.post(url, json=payload, headers=headers)

        if resp.status_code in (ROTATABLE_STATUS_CODES | _AUTH_STATUS_CODES):
            raise httpx.HTTPStatusError(
                f"HTTP {resp.status_code}",
                request=resp.request,
                response=resp,
            )
        resp.raise_for_status()

        body = resp.json()
        candidates = body.get("candidates", [])
        if not candidates:
            raise ValueError("Respuesta Gemini sin candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        text_out = "".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought"))
        if not text_out:
            raise ValueError("Respuesta Gemini sin texto JSON")

        return _merge_gemini_json_into_response(text_out, baseline, questions, model_name)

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
                            if attempt < max_attempts:
                                continue
                        elif code == 503:
                            self.rotator.report_error(
                                key_to_use,
                                status_code=code,
                                reason=f"HTTP 503 ({active_model}) en intento {attempt}/{max_attempts}",
                                cooldown_override_sec=5.0,
                            )
                            if attempt < max_attempts:
                                if fallback_idx < len(self.fallback_models):
                                    active_model = self.fallback_models[fallback_idx]
                                    fallback_idx += 1
                                    logger.info(
                                        f"[GeminiDecision] Failover rápido a modelo de respaldo: {active_model}"
                                    )
                                continue
                        else:
                            self.rotator.report_error(
                                key_to_use,
                                status_code=code,
                                reason=f"HTTP {code} ({active_model}) en intento {attempt}/{max_attempts}",
                            )
                            if attempt < max_attempts:
                                await asyncio.sleep(0.05)
                                continue

                    except (httpx.TimeoutException, httpx.RequestError) as net_err:
                        self.rotator.report_error(
                            key_to_use,
                            status_code=503,
                            reason=f"{type(net_err).__name__} ({active_model}, 503/Timeout)",
                            cooldown_override_sec=5.0,
                        )
                        if attempt < max_attempts:
                            if fallback_idx < len(self.fallback_models):
                                active_model = self.fallback_models[fallback_idx]
                                fallback_idx += 1
                                logger.info(
                                    f"[GeminiDecision] Timeout; failover rápido a modelo de respaldo: {active_model}"
                                )
                            continue

                    except Exception as exc:
                        status_code = getattr(exc, "status_code", None) or 503
                        self.rotator.report_error(
                            key_to_use,
                            status_code=int(status_code),
                            reason=f"{type(exc).__name__} ({active_model})",
                        )
                        if attempt < max_attempts:
                            await asyncio.sleep(0.05)
                            continue

        logger.warning(
            f"[GeminiDecision] Sin respuesta remota ({len(tried_keys)} intentos); "
            "aplicando inferencia geotécnica/HSE calibrada de respaldo."
        )
        return baseline


gemini_decision_service = GeminiDecisionService()
