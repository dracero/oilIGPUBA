from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional

from ..domain.constants import (
    CRITICAL_SLOPE_PCT,
    EnvironmentType,
    LINEAR_FACILITIES,
    MODERATE_CUT_FILL_M3,
    MODERATE_SLOPE_PCT,
    STEEP_SLOPE_FEASIBILITY_PCT,
    STEEP_SLOPE_HAZARD_PCT,
    WATER_BODY_ENVIRONMENTS,
    WETLAND_DEEP_COVER_PCT,
)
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


class ModelConfigStrategy(ABC):
    """Estrategia para construir `generationConfig` según la familia de modelo Gemini."""

    @abstractmethod
    def build(self, max_output_tokens: int) -> Dict[str, Any]:
        raise NotImplementedError

    @staticmethod
    def _base(max_output_tokens: int) -> Dict[str, Any]:
        return {
            "maxOutputTokens": min(max_output_tokens, 1024),
            "responseMimeType": "application/json",
        }


class Gemini3ConfigStrategy(ModelConfigStrategy):
    def build(self, max_output_tokens: int) -> Dict[str, Any]:
        cfg = self._base(max_output_tokens)
        cfg["thinkingConfig"] = {
            "thinkingLevel": "MINIMAL",
            "includeThoughts": False,
        }
        return cfg


class Gemini25ConfigStrategy(ModelConfigStrategy):
    def build(self, max_output_tokens: int) -> Dict[str, Any]:
        cfg = self._base(max_output_tokens)
        cfg["temperature"] = 0.1
        cfg["thinkingConfig"] = {"thinkingBudget": 0}
        return cfg


class DefaultGeminiConfigStrategy(ModelConfigStrategy):
    def build(self, max_output_tokens: int) -> Dict[str, Any]:
        cfg = self._base(max_output_tokens)
        cfg["temperature"] = 0.1
        return cfg


class ModelConfigFactory:
    """Fábrica de estrategias de configuración para modelos Gemini."""

    @classmethod
    def for_model(cls, model_name: str) -> ModelConfigStrategy:
        if model_name.startswith("gemini-3"):
            return Gemini3ConfigStrategy()
        if model_name.startswith("gemini-2.5"):
            return Gemini25ConfigStrategy()
        return DefaultGeminiConfigStrategy()


@dataclass(frozen=True)
class _FallbackFlags:
    env_type: str
    water_dist_m: Optional[float]
    wc_water: float
    wc_wetland: float
    wc_urban: float
    dep: float
    jrc: float
    slope_pct: float
    ls_factor: float
    napa_m: float
    cut_fill_m3: float
    is_water_body: bool
    is_ocean: bool
    is_urban: bool
    is_coast: bool
    is_wetland: bool
    is_riparian: bool
    is_forest: bool
    is_steep: bool
    is_mod_slope: bool
    is_linear_work: bool


def _top_choice(probs: Dict[str, float], confidence: float) -> ChoiceResult:
    top_c = max(probs.items(), key=lambda kv: kv[1])[0]
    return ChoiceResult(choice=top_c, probabilities=probs, confidence=confidence)


class CalibratedFallbackEngine:
    """Motor de respaldo geotécnico/HSE calibrado para Oil & Gas."""

    @staticmethod
    def _extract_flags(state: Dict[str, Any]) -> _FallbackFlags:
        env_type = str(state.get("entorno_detectado", EnvironmentType.TERRENO_CONTINENTAL.value))
        facility_type = str(state.get("tipo_obra", "well_pad"))
        water_dist_raw = state.get("distancia_agua_m")
        water_dist_m = float(water_dist_raw) if water_dist_raw is not None else None
        slope_pct = float(state.get("pendiente_porcentaje", 0.5))
        cut_fill_m3 = float(state.get("corte_relleno_m3", 0.0))

        is_water_body = env_type in WATER_BODY_ENVIRONMENTS
        is_urban = env_type == EnvironmentType.AREA_URBANA.value
        is_steep = env_type == EnvironmentType.RELIEVE_SERRANO_ESCARPADO.value or (
            not is_water_body and not is_urban and slope_pct >= STEEP_SLOPE_HAZARD_PCT
        )
        is_mod_slope = (
            (not is_steep)
            and (not is_water_body)
            and (slope_pct >= MODERATE_SLOPE_PCT or cut_fill_m3 >= MODERATE_CUT_FILL_M3)
        )

        return _FallbackFlags(
            env_type=env_type,
            water_dist_m=water_dist_m,
            wc_water=float(state.get("cobertura_agua_pct", 0.0)),
            wc_wetland=float(state.get("cobertura_humedal_pct", 0.0)),
            wc_urban=float(state.get("cobertura_urbana_pct", 0.0)),
            dep=float(state.get("indice_depresion_relativa_0_a_1", 0.25)),
            jrc=float(state.get("recurrencia_historica_agua_jrc_pct", 0.0)),
            slope_pct=slope_pct,
            ls_factor=float(state.get("factor_erosion_usle_ls", 0.2)),
            napa_m=float(
                state.get("profundidad_napa_m", state.get("profundidad_napa_freatica_estimada_m", 3.0))
            ),
            cut_fill_m3=cut_fill_m3,
            is_water_body=is_water_body,
            is_ocean=env_type == EnvironmentType.OCEANO_MAR_ABIERTO.value,
            is_urban=is_urban,
            is_coast=env_type == EnvironmentType.BORDE_COSTERO_MARINO.value,
            is_wetland=env_type == EnvironmentType.HUMEDAL_DELTA.value,
            is_riparian=env_type == EnvironmentType.ZONA_RIBERENA_FLUVIAL.value,
            is_forest=env_type == EnvironmentType.BOSQUE_MONTE.value,
            is_steep=is_steep,
            is_mod_slope=is_mod_slope,
            is_linear_work=facility_type in LINEAR_FACILITIES,
        )

    @staticmethod
    def _estimate_hazard_probability(f: _FallbackFlags, state: Dict[str, Any]) -> float:
        if f.is_water_body:
            hazard_p = 0.98
        elif f.is_wetland:
            hazard_p = min(0.94, max(0.68, 0.52 + 0.006 * f.jrc + 0.005 * f.wc_wetland + 0.006 * f.wc_water))
        elif f.is_riparian:
            dist_val = f.water_dist_m if f.water_dist_m is not None else 250.0
            prox_term = max(0.0, (500.0 - min(500.0, dist_val)) / 800.0)
            hazard_p = min(0.88, max(0.45, 0.35 + prox_term + 0.007 * f.jrc + 0.008 * f.wc_water))
        elif f.is_steep:
            hazard_p = min(
                0.92,
                max(0.60, 0.45 + min(0.40, (f.slope_pct - 6.0) * 0.025) + min(0.15, f.ls_factor * 0.03)),
            )
        elif f.is_coast:
            hazard_p = min(0.82, max(0.38, 0.30 + 0.006 * f.wc_water + 0.005 * f.jrc + min(0.25, f.slope_pct * 0.02)))
        elif f.is_urban:
            hazard_p = min(0.85, max(0.55, 0.55 + 0.004 * f.wc_urban))
        else:
            hazard_p = min(
                0.78,
                max(
                    0.06,
                    0.28 * f.dep
                    + 0.007 * f.jrc
                    + 0.006 * f.wc_water
                    + 0.004 * f.wc_wetland
                    + max(0.0, (1.5 - f.napa_m) * 0.12)
                    + min(0.28, max(0.0, f.slope_pct - 2.0) * 0.045),
                ),
            )
        return round(float(state.get("probabilidad_amenaza_geohidrologica", hazard_p)), 3)

    @staticmethod
    def _eval_probability(q_key: str, f: _FallbackFlags, hazard_p: float) -> ProbabilityResult:
        if q_key == "riesgo_geohidrologico_critico":
            return ProbabilityResult(probability=hazard_p)
        if q_key == "requiere_obras_civiles":
            if f.is_water_body or f.is_urban:
                p_obras = 0.90 if f.is_linear_work and f.env_type == EnvironmentType.CAUCE_FLUVIAL_RIO.value else 0.10
            elif f.is_steep or f.is_riparian or f.is_mod_slope or hazard_p >= 0.32 or f.cut_fill_m3 >= 3500.0:
                p_obras = min(0.96, max(0.52, 0.42 + hazard_p * 0.45 + (0.15 if f.cut_fill_m3 >= 8000 else 0.0)))
            else:
                p_obras = min(0.55, max(0.18, 0.20 + hazard_p * 0.40 + min(0.20, f.cut_fill_m3 / 15000.0)))
            return ProbabilityResult(probability=round(p_obras, 3))
        if q_key == "requiere_estudio_hse":
            if f.is_urban or f.is_wetland or f.is_forest or f.is_water_body or f.is_riparian or f.is_coast:
                p_hse = 0.92
            elif f.is_steep or f.wc_wetland >= 5.0 or f.jrc >= 10.0:
                p_hse = 0.78
            else:
                p_hse = round(min(0.65, max(0.22, 0.24 + hazard_p * 0.35)), 3)
            return ProbabilityResult(probability=round(p_hse, 3))
        return ProbabilityResult(probability=hazard_p)

    @staticmethod
    def _eval_score(q_key: str, f: _FallbackFlags, hazard_p: float) -> ScoreResult:
        if q_key == "severidad_geotecnica":
            if (
                f.is_water_body
                or f.is_urban
                or (f.is_steep and f.slope_pct >= CRITICAL_SLOPE_PCT)
                or (f.is_wetland and f.wc_wetland + f.wc_water >= WETLAND_DEEP_COVER_PCT)
            ):
                return ScoreResult(score=3.0, confidence=0.92)
            if f.is_riparian or f.is_steep or f.is_coast or f.is_wetland or hazard_p >= 0.45:
                return ScoreResult(score=2.0, confidence=0.92)
            if f.is_mod_slope or f.slope_pct >= 2.5 or hazard_p >= 0.22:
                return ScoreResult(score=1.0, confidence=0.92)
            return ScoreResult(score=0.0, confidence=0.92)
        if q_key == "viabilidad_logistica":
            if f.is_water_body or f.is_urban or (f.is_steep and not f.is_linear_work and f.slope_pct >= STEEP_SLOPE_FEASIBILITY_PCT):
                return ScoreResult(score=0.0, confidence=0.90)
            if f.is_steep or f.is_wetland or f.is_riparian or f.is_forest or f.is_coast or f.is_mod_slope or f.cut_fill_m3 >= MODERATE_CUT_FILL_M3:
                return ScoreResult(score=1.0, confidence=0.90)
            return ScoreResult(score=2.0, confidence=0.90)
        return ScoreResult(score=1.0, confidence=0.88)

    @staticmethod
    def _eval_choice(q_key: str, f: _FallbackFlags, hazard_p: float) -> Optional[ChoiceResult]:
        if q_key == "amenaza_dominante":
            if f.is_ocean or f.is_coast or f.env_type == EnvironmentType.CUERPO_AGUA_ABIERTO.value:
                probs = {"dinamica_marina_costera": 0.80, "aluvion_socavacion_fluvial": 0.10, "anegamiento_napa_somera": 0.05, "inestabilidad_talud_escarpa": 0.03, "estable_sin_amenaza_critica": 0.02}
            elif f.is_riparian or f.env_type == EnvironmentType.CAUCE_FLUVIAL_RIO.value or (f.jrc >= 25.0 and f.slope_pct >= 0.6):
                probs = {"aluvion_socavacion_fluvial": 0.74, "anegamiento_napa_somera": 0.14, "inestabilidad_talud_escarpa": 0.06, "dinamica_marina_costera": 0.03, "estable_sin_amenaza_critica": 0.03}
            elif f.is_steep or f.slope_pct >= 6.0 or f.ls_factor >= 2.0:
                probs = {"inestabilidad_talud_escarpa": 0.72, "aluvion_socavacion_fluvial": 0.19, "anegamiento_napa_somera": 0.04, "dinamica_marina_costera": 0.02, "estable_sin_amenaza_critica": 0.03}
            elif f.is_wetland or f.env_type == EnvironmentType.LAGUNA_CUERPO_AGUA.value or f.napa_m <= 1.3 or f.jrc >= 20.0:
                probs = {"anegamiento_napa_somera": 0.72, "aluvion_socavacion_fluvial": 0.16, "inestabilidad_talud_escarpa": 0.05, "dinamica_marina_costera": 0.03, "estable_sin_amenaza_critica": 0.04}
            else:
                probs = {"estable_sin_amenaza_critica": 0.76, "aluvion_socavacion_fluvial": 0.12, "inestabilidad_talud_escarpa": 0.06, "anegamiento_napa_somera": 0.04, "dinamica_marina_costera": 0.02}
            return _top_choice(probs, 0.92)

        if q_key == "aptitud_emplazamiento":
            if f.is_water_body or f.is_urban or (f.is_steep and not f.is_linear_work and f.slope_pct >= STEEP_SLOPE_FEASIBILITY_PCT):
                probs = {"no_apto_exclusion": 0.89, "condicionado_hse_ambiental": 0.08, "apto_con_obras_civiles": 0.02, "apto_locacion_estandar": 0.01}
            elif f.is_wetland or f.is_forest or f.is_riparian or f.is_coast or f.is_steep:
                probs = {"condicionado_hse_ambiental": 0.68, "apto_con_obras_civiles": 0.17, "no_apto_exclusion": 0.13, "apto_locacion_estandar": 0.02}
            elif f.is_mod_slope or f.slope_pct >= 2.8 or hazard_p >= 0.28 or f.cut_fill_m3 >= 4500.0:
                probs = {"apto_con_obras_civiles": 0.68, "apto_locacion_estandar": 0.20, "condicionado_hse_ambiental": 0.10, "no_apto_exclusion": 0.02}
            else:
                probs = {"apto_locacion_estandar": 0.82, "apto_con_obras_civiles": 0.14, "condicionado_hse_ambiental": 0.03, "no_apto_exclusion": 0.01}
            return _top_choice(probs, 0.92)

        if q_key == "clase_constructibilidad":
            if f.is_water_body or f.is_urban or (f.is_steep and not f.is_linear_work and f.slope_pct >= STEEP_SLOPE_FEASIBILITY_PCT):
                probs = {"clase_D_exclusion": 0.88, "clase_C_compleja_hse": 0.09, "clase_B_explanacion": 0.02, "clase_A_optima": 0.01}
            elif f.is_wetland or f.is_forest or f.is_riparian or f.is_coast or f.is_steep:
                probs = {"clase_C_compleja_hse": 0.69, "clase_B_explanacion": 0.16, "clase_D_exclusion": 0.13, "clase_A_optima": 0.02}
            elif f.is_mod_slope or f.slope_pct >= 2.8 or hazard_p >= 0.28 or f.cut_fill_m3 >= 4500.0:
                probs = {"clase_B_explanacion": 0.69, "clase_A_optima": 0.19, "clase_C_compleja_hse": 0.10, "clase_D_exclusion": 0.02}
            else:
                probs = {"clase_A_optima": 0.81, "clase_B_explanacion": 0.15, "clase_C_compleja_hse": 0.03, "clase_D_exclusion": 0.01}
            return _top_choice(probs, 0.91)

        if q_key == "restriccion_dominante":
            if f.is_ocean or f.env_type == EnvironmentType.CUERPO_AGUA_ABIERTO.value:
                probs = {"offshore_marino": 0.86, "hidrologica_aluvional": 0.06, "ambiental_hse_urbana": 0.05, "topografica_geotecnica": 0.02, "sin_restriccion_critica": 0.01}
            elif f.is_urban or f.is_wetland or f.is_forest or f.is_coast:
                probs = {"ambiental_hse_urbana": 0.72, "hidrologica_aluvional": 0.16, "topografica_geotecnica": 0.07, "offshore_marino": 0.03, "sin_restriccion_critica": 0.02}
            elif f.is_riparian or f.env_type in (EnvironmentType.CAUCE_FLUVIAL_RIO.value, EnvironmentType.LAGUNA_CUERPO_AGUA.value) or f.jrc >= 20.0:
                probs = {"hidrologica_aluvional": 0.74, "ambiental_hse_urbana": 0.15, "topografica_geotecnica": 0.07, "offshore_marino": 0.02, "sin_restriccion_critica": 0.02}
            elif f.is_steep or f.is_mod_slope or f.slope_pct >= MODERATE_SLOPE_PCT or f.cut_fill_m3 >= 10000.0:
                probs = {"topografica_geotecnica": 0.73, "hidrologica_aluvional": 0.14, "ambiental_hse_urbana": 0.08, "offshore_marino": 0.01, "sin_restriccion_critica": 0.04}
            else:
                probs = {"sin_restriccion_critica": 0.78, "topografica_geotecnica": 0.09, "hidrologica_aluvional": 0.07, "ambiental_hse_urbana": 0.05, "offshore_marino": 0.01}
            return _top_choice(probs, 0.90)

        return None

    def evaluate(
        self, state: Dict[str, Any], questions: Dict[str, DecisionQuestion]
    ) -> GeminiDecisionResponse:
        flags = self._extract_flags(state)
        hazard_p = self._estimate_hazard_probability(flags, state)

        probabilities: Dict[str, ProbabilityResult] = {}
        scores: Dict[str, ScoreResult] = {}
        choices: Dict[str, ChoiceResult] = {}

        for q_key, q_obj in questions.items():
            if isinstance(q_obj, ProbabilityQuestion):
                probabilities[q_key] = self._eval_probability(q_key, flags, hazard_p)
            elif isinstance(q_obj, ScoreQuestion):
                scores[q_key] = self._eval_score(q_key, flags, hazard_p)
            elif isinstance(q_obj, ChoiceQuestion):
                choice_res = self._eval_choice(q_key, flags, hazard_p)
                if choice_res is not None:
                    choices[q_key] = choice_res

        return GeminiDecisionResponse(
            probabilities=probabilities,
            scores=scores,
            choices=choices,
            engine="deterministic_fallback",
            model=None,
            fallback_used=True,
        )
