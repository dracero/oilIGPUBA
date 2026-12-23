import logging
from typing import Any, Dict, List, Tuple

from ..domain.constants import (
    EROSION_LS_ALERT_THRESHOLD,
    EnvironmentType,
    LINEAR_FACILITIES,
    LandCoverMetrics,
    MODERATE_CUT_FILL_M3,
    MODERATE_SLOPE_PCT,
    SENSITIVE_HSE_ENVIRONMENTS,
    SHALLOW_WATER_TABLE_M,
    STEEP_SLOPE_FEASIBILITY_PCT,
    WATER_BODY_ENVIRONMENTS,
    WETLAND_DEEP_COVER_PCT,
    WETLAND_DEEP_JRC_PCT,
)
from ..schemas import GeoHazardProfile, GeospatialState, OilGasVerdict
from ..services.gemini_decision import (
    ChoiceQuestion,
    ProbabilityQuestion,
    ScoreQuestion,
    gemini_decision_service,
)
from .base import BaseAnalysisAgent

logger = logging.getLogger(__name__)

APTITUD_LABELS = {
    "apto_locacion_estandar": "Apto Locación Estándar (Explanación Liviana)",
    "apto_con_obras_civiles": "Apto con Obras Civiles / Explanación y Drenaje",
    "condicionado_hse_ambiental": "Condicionado por HSE / Ingeniería Especial",
    "no_apto_exclusion": "No Apto (Exclusión Onshore / Riesgo Crítico)",
}

CLASE_LABELS = {
    "clase_A_optima": "Clase A · Óptima (Explanación estándar)",
    "clase_B_explanacion": "Clase B · Moderada (Corte/relleno y drenajes)",
    "clase_C_compleja_hse": "Clase C · Compleja / Condicionada HSE",
    "clase_D_exclusion": "Clase D · Exclusión Onshore / No Viable",
}

RESTRICCION_LABELS = {
    "sin_restriccion_critica": "Sin restricciones críticas de superficie",
    "hidrologica_aluvional": "Restricción Hidrológica / Aluvional / Socavación",
    "topografica_geotecnica": "Restricción Topográfica / Taludes / Corte-Relleno",
    "ambiental_hse_urbana": "Restricción Ambiental HSE / Bosque / Tejido Urbano",
    "offshore_marino": "Entorno Offshore / Plataforma Marina",
}

LOGISTICA_LABELS = {
    0: "Crítica · Inaccesible para equipos pesados sin obra mayor",
    1: "Moderada · Requiere adecuación de caminos, alcantarillas o estudios",
    2: "Favorable · Buena transitabilidad para rigging, fractura y transporte",
}

FACILITY_LABELS = {
    "well_pad": "Well Pad / Locación de Pozo",
    "pipeline": "Traza de Ducto (Pipeline)",
    "access_road": "Camino de Acceso Pesado",
    "surface_facility": "Planta / Batería de Superficie",
}


class SiteFeasibilityAgent(BaseAnalysisAgent):
    """
    Agente 3: Evaluador de Constructibilidad, Ingeniería Civil y HSE para Oil & Gas.
    Emite el dictamen final según el tipo de obra (`well_pad`, `pipeline`, `access_road`,
    `surface_facility`), con salvaguardas físicas deterministas y alertas HSE.
    """

    agent_id = "agent_3_site_feasibility"

    def __init__(self):
        self.name = "SiteFeasibilityAgent (Gemini Decision)"

    @staticmethod
    def _build_decision_state(
        geo_state: GeospatialState,
        geohazard: GeoHazardProfile,
        lc: LandCoverMetrics,
        zones_pct: Dict[str, float],
    ) -> Dict[str, Any]:
        geom = geo_state.topography.geomorphology
        return {
            "sitio": geo_state.site_name,
            "cuenca": geo_state.hydrocarbon_basin,
            "tipo_obra": geo_state.facility_type or "well_pad",
            "entorno_detectado": geo_state.environment_type,
            "distancia_agua_m": geo_state.water_distance_m,
            "costa_detectada": geo_state.coast_detected,
            "rio_detectado": geo_state.river_detected,
            "urbano_detectado": geo_state.urban_detected,
            "cobertura_agua_pct": round(lc.water_pct, 1),
            "cobertura_humedal_pct": round(lc.wetland_pct, 1),
            "cobertura_urbana_pct": round(lc.urban_pct, 1),
            "cobertura_bosque_pct": round(lc.tree_pct, 1),
            "cobertura_suelo_desnudo_pct": round(lc.bare_pct, 1),
            "sustrato_geotecnico": geom.geotechnical_substrate,
            "cota_msnm": geo_state.elevation_m,
            "amplitud_relieve_m": geom.relief_amplitude_m,
            "pendiente_porcentaje": geom.slope_pct,
            "pendiente_maxima_pct": geom.max_slope_pct,
            "corte_relleno_m3": geom.estimated_cut_fill_m3,
            "factor_erosion_usle_ls": geom.ls_erosion_factor,
            "indice_humedad_topografica_twi": geom.twi_value,
            "profundidad_napa_m": geom.estimated_water_table_depth_m,
            "zonas_constructibilidad_pct": zones_pct,
            "recurrencia_historica_agua_jrc_pct": geo_state.jrc_occurrence_pct,
            "probabilidad_amenaza_geohidrologica": geohazard.riesgo_geohidrologico_prob,
            "amenaza_dominante": geohazard.amenaza_dominante_label,
        }

    @staticmethod
    def _build_questions() -> Dict[str, Any]:
        return {
            "aptitud_emplazamiento": ChoiceQuestion(
                instructions=(
                    "Según topografía DEM, cobertura WorldCover, proximidad hídrica/urbana, "
                    "corte/relleno estimado y tipo de obra Oil & Gas, ¿cuál es la aptitud de emplazamiento?"
                ),
                criteria={
                    "apto_locacion_estandar": "Apto para locación o facilidad estándar con mínima explanación",
                    "apto_con_obras_civiles": "Apto ejecutando obras civiles estándar (terraplén, cunetas, alcantarillas)",
                    "condicionado_hse_ambiental": "Condicionado por sensibilidad HSE, cruces fluviales/HDD o geotecnia compleja",
                    "no_apto_exclusion": "Exclusión onshore: agua/océano, urbano consolidado o escarpa extrema",
                },
            ),
            "clase_constructibilidad": ChoiceQuestion(
                instructions="Clasifica la constructibilidad civil y HSE del sitio (A a D).",
                criteria={
                    "clase_A_optima": "Clase A: Terreno firme y plano, sin restricciones críticas",
                    "clase_B_explanacion": "Clase B: Pendiente moderada o drenaje manejable con obras estándar",
                    "clase_C_compleja_hse": "Clase C: Restricciones HSE, ribera, bosque, humedal o fuerte pendiente",
                    "clase_D_exclusion": "Clase D: Exclusión onshore (mar abierto, cauce, urbano o talud crítico)",
                },
            ),
            "restriccion_dominante": ChoiceQuestion(
                instructions="¿Cuál es la restricción principal para el proyecto Oil & Gas?",
                criteria={
                    "sin_restriccion_critica": "Sin restricciones críticas",
                    "hidrologica_aluvional": "Riesgo hídrico, aluvional o socavación",
                    "topografica_geotecnica": "Pendiente, barda, taludes o alto corte/relleno",
                    "ambiental_hse_urbana": "Proximidad urbana, bosque nativo, humedal o sensibilidad HSE",
                    "offshore_marino": "Entorno marino offshore",
                },
            ),
            "viabilidad_logistica": ScoreQuestion(
                instructions="¿Cuál es la viabilidad logística para ingreso de equipos pesados (drilling/frac/ductos)?",
                criteria=[
                    "Crítica: acceso inviable sin obras mayores o exclusión",
                    "Moderada: requiere mejoras viales, alcantarillas o manejo de pendientes",
                    "Favorable: terreno firme y transitabilidad directa",
                ],
            ),
            "requiere_obras_civiles": ProbabilityQuestion(
                instructions="¿Requiere el emplazamiento obras civiles complementarias (terraplén, cunetas aluvionales, gaviones, alcantarillas o contención)?"
            ),
            "requiere_estudio_hse": ProbabilityQuestion(
                instructions="¿Requiere el sitio estudio de impacto ambiental / permiso HSE reforzado (buffer hídrico, Ley de Bosques, humedal o proximidad urbana)?"
            ),
        }

    @staticmethod
    def _apply_hse_safeguards(
        geo_state: GeospatialState,
        lc: LandCoverMetrics,
        aptitud_key: str,
        clase_key: str,
        restriccion_key: str,
        logistica_val: int,
        obras_prob: float,
        hse_prob: float,
        is_linear: bool,
    ) -> Tuple[str, str, str, int, float, float, List[str], Dict[str, bool]]:
        geom = geo_state.topography.geomorphology
        env = geo_state.environment_type
        is_ocean = env == EnvironmentType.OCEANO_MAR_ABIERTO.value
        is_water_body = env in WATER_BODY_ENVIRONMENTS
        is_steep = env == EnvironmentType.RELIEVE_SERRANO_ESCARPADO.value or (
            not is_ocean and not is_water_body and geom.slope_pct >= STEEP_SLOPE_FEASIBILITY_PCT
        )
        wetland_deep = env == EnvironmentType.HUMEDAL_DELTA.value and (
            lc.water_pct + lc.wetland_pct >= WETLAND_DEEP_COVER_PCT
            or geo_state.jrc_occurrence_pct >= WETLAND_DEEP_JRC_PCT
        )
        alertas_hse: List[str] = []

        if is_ocean:
            aptitud_key, clase_key, restriccion_key, logistica_val, hse_prob = (
                "no_apto_exclusion", "clase_D_exclusion", "offshore_marino", 0, 0.99,
            )
            alertas_hse.append("Entorno marino abierto: requiere marco regulatorio offshore, batimetría y plan de contingencia ante derrames en mar.")
        elif is_water_body:
            aptitud_key, clase_key = "no_apto_exclusion", "clase_D_exclusion"
            restriccion_key = "offshore_marino" if env == EnvironmentType.CUERPO_AGUA_ABIERTO.value else "hidrologica_aluvional"
            logistica_val = 0 if not (is_linear and env == EnvironmentType.CAUCE_FLUVIAL_RIO.value) else 1
            hse_prob = 0.96
            alertas_hse.append("Cuerpo de agua permanente detectado: prohibido fundar pads/baterías onshore; ductos requieren cruce dirigido (HDD) y permisos hídricos.")
        elif env == EnvironmentType.AREA_URBANA.value:
            aptitud_key, clase_key, restriccion_key, logistica_val, hse_prob = (
                "no_apto_exclusion", "clase_D_exclusion", "ambiental_hse_urbana", 0, 0.99,
            )
            alertas_hse.append(f"Exclusión por proximidad/solapamiento con área urbana consolidada ({lc.urban_pct:.0f}% edificado WorldCover). Verificar distancias mínimas de seguridad normativa.")
        elif wetland_deep:
            aptitud_key = "no_apto_exclusion" if not is_linear else "condicionado_hse_ambiental"
            clase_key = "clase_D_exclusion" if not is_linear else "clase_C_compleja_hse"
            restriccion_key, logistica_val, hse_prob = "ambiental_hse_urbana", 0, 0.95
            alertas_hse.append("Humedal / ecosistema palustre de alta sensibilidad ambiental y muy baja capacidad portante.")
        elif is_steep:
            if not is_linear:
                aptitud_key, clase_key, logistica_val = "no_apto_exclusion", "clase_D_exclusion", 0
            else:
                aptitud_key, clase_key = "condicionado_hse_ambiental", "clase_C_compleja_hse"
                logistica_val = min(logistica_val, 1)
            restriccion_key = "topografica_geotecnica"
            obras_prob = max(obras_prob, 0.92)
            alertas_hse.append(f"Pendiente crítica ({geom.slope_pct}%, máx {geom.max_slope_pct}%): riesgo de deslizamiento, erosión severa y vuelco de equipos pesados.")
        elif env in SENSITIVE_HSE_ENVIRONMENTS:
            if aptitud_key in ("apto_locacion_estandar", "apto_con_obras_civiles"):
                aptitud_key = "condicionado_hse_ambiental"
            if clase_key in ("clase_A_optima", "clase_B_explanacion"):
                clase_key = "clase_C_compleja_hse"
            logistica_val = min(logistica_val, 1)
            hse_prob = max(hse_prob, 0.85)
            if env == EnvironmentType.ZONA_RIBERENA_FLUVIAL.value:
                restriccion_key = "hidrologica_aluvional"
                alertas_hse.append(f"Proximidad a cauce fluvial ({geo_state.water_distance_m or 0:.0f} m): mantener buffer HSE ≥100 m para locaciones/tanques y evaluar cruce HDD para ductos.")
            elif env == EnvironmentType.BORDE_COSTERO_MARINO.value:
                restriccion_key = "ambiental_hse_urbana"
                alertas_hse.append("Franja costera sensible: evaluar erosión de barranca/playa, protección anticorrosiva por aerosol salino y permisos litorales.")
            elif env == EnvironmentType.BOSQUE_MONTE.value:
                restriccion_key = "ambiental_hse_urbana"
                alertas_hse.append(f"Cobertura arbórea densa ({lc.tree_pct:.0f}%): verificar zonificación de Ley de Bosques Nativos (OTBN) antes de cualquier apertura de traza o locación.")
            else:
                restriccion_key = "ambiental_hse_urbana"
                alertas_hse.append("Ambiente de humedal/bañado: exige estudio hidrogeológico, impermeabilización reforzada y plan de contingencia ante ascenso freático.")
        elif geom.estimated_cut_fill_m3 >= MODERATE_CUT_FILL_M3 or geom.slope_pct >= MODERATE_SLOPE_PCT:
            if aptitud_key == "apto_locacion_estandar":
                aptitud_key = "apto_con_obras_civiles"
            if clase_key == "clase_A_optima":
                clase_key = "clase_B_explanacion"
            obras_prob = max(obras_prob, 0.80)

        if geom.estimated_water_table_depth_m <= SHALLOW_WATER_TABLE_M and not is_ocean and not is_water_body:
            alertas_hse.append(f"Napa freática somera estimada ({geom.estimated_water_table_depth_m} m): prever geomembrana/barrera impermeable y monitoreo freatimétrico.")

        if not alertas_hse:
            alertas_hse.append("Sin alertas críticas detectadas en screening satelital. Confirmar servidumbres, gasoductos/pozos existentes y línea de base ambiental en campo.")

        flags = {
            "is_ocean": is_ocean,
            "is_water_body": is_water_body,
            "is_steep": is_steep,
            "wetland_deep": wetland_deep,
        }
        return aptitud_key, clase_key, restriccion_key, logistica_val, obras_prob, hse_prob, alertas_hse, flags

    @staticmethod
    def _compute_scores(
        geo_state: GeospatialState,
        geohazard: GeoHazardProfile,
        zones_pct: Dict[str, float],
        aptitud_key: str,
        logistica_val: int,
        hse_prob: float,
        is_linear: bool,
        flags: Dict[str, bool],
    ) -> Tuple[int, int, str]:
        geom = geo_state.topography.geomorphology
        env = geo_state.environment_type
        optima_pct = zones_pct.get("plataforma_optima", 0.0)
        exclusion_pct = zones_pct.get("exclusion_critica", 0.0)

        if flags["is_ocean"] or env == EnvironmentType.CUERPO_AGUA_ABIERTO.value:
            final_score, hse_index = 0, 10
        elif env == EnvironmentType.AREA_URBANA.value:
            final_score, hse_index = 4, 5
        elif flags["is_water_body"]:
            final_score = 8 if (is_linear and env == EnvironmentType.CAUCE_FLUVIAL_RIO.value) else 2
            hse_index = 18
        elif flags["is_steep"] and not is_linear:
            final_score = max(8, min(26, int(round(28 - max(0.0, geom.slope_pct - 10.0) * 1.4))))
            hse_index = max(15, min(38, int(round(40 - geom.slope_pct * 0.8))))
        elif flags["wetland_deep"]:
            final_score = max(10, min(28, int(round(30 - geohazard.riesgo_geohidrologico_prob * 18))))
            hse_index = 22
        else:
            base_score = (
                92 if aptitud_key == "apto_locacion_estandar"
                else (72 if aptitud_key == "apto_con_obras_civiles" else (48 if aptitud_key == "condicionado_hse_ambiental" else 18))
            )
            penalty_haz = int(geohazard.riesgo_geohidrologico_prob * 26)
            penalty_cf = min(14, int(geom.estimated_cut_fill_m3 / 3500.0))
            penalty_excl = min(12, int(exclusion_pct * 0.25))
            bonus_opt = min(6, int(optima_pct * 0.08))
            bonus_log = logistica_val * 3
            final_score = max(10, min(97, base_score - penalty_haz - penalty_cf - penalty_excl + bonus_opt + bonus_log))
            hse_pen = 22 if hse_prob >= 0.8 else (10 if hse_prob >= 0.55 else 0)
            hse_index = max(20, min(96, int(round(final_score * 0.72 + (100 - geohazard.riesgo_geohidrologico_prob * 100) * 0.28 - hse_pen * 0.3))))

        color = "verde" if final_score >= 75 else ("amarillo" if final_score >= 35 else "rojo")
        return final_score, hse_index, color

    @staticmethod
    def _build_engineering_guidance(
        geo_state: GeospatialState,
        lc: LandCoverMetrics,
        zones_pct: Dict[str, float],
        aptitud_key: str,
        clase_label: str,
        restriccion_label: str,
        facility_lbl: str,
        final_score: int,
        is_linear: bool,
        flags: Dict[str, bool],
    ) -> Tuple[str, List[str], List[str]]:
        geom = geo_state.topography.geomorphology
        env = geo_state.environment_type
        optima_pct = zones_pct.get("plataforma_optima", 0.0)

        if flags["is_ocean"]:
            dictamen = (
                f"Coordenada OFFSHORE / MAR ABIERTO en {geo_state.hydrocarbon_basin} ({final_score}/100). "
                "Excluida de obra civil onshore; evaluar infraestructura marina especializada."
            )
            infra = ["Plataforma fija / semi-sumergible offshore", "FPSO / Buque de perforación", "Ducto submarino (offshore)"]
            recomms = [
                "Desplazar el análisis a tierra firme si se busca diseñar locaciones onshore.",
                "Para proyectos costa afuera se requiere campaña batimétrica multihaz, sísmica somera (sub-bottom profiler) y modelado meteooceánico.",
            ]
        elif env == EnvironmentType.AREA_URBANA.value:
            dictamen = (
                f"Emplazamiento NO APTO por solapamiento con ÁREA URBANA ({final_score}/100 · {geo_state.location_label}). "
                f"ESA WorldCover detecta {lc.urban_pct:.0f}% de tejido edificado impermeable."
            )
            infra = ["Excluido para Well Pads y Plantas", "Solo eventual cruce de ducto bajo norma urbana especial"]
            recomms = [
                "Reubicar el pad o facilidad fuera del ejido urbano respetando radios de seguridad y normativa municipal/provincial.",
                "En caso de gasoducto existente o proyectado, aplicar mayores espesores de pared (clase de trazado 3/4 ASME B31.8) y detección catódica/fugas.",
            ]
        elif flags["is_water_body"]:
            dictamen = (
                f"Sitio sobre CUERPO DE AGUA ACTIVO ({final_score}/100 · {geo_state.location_label}). "
                "No apto para locaciones ni baterías onshore; únicamente factible cruce especial de ductos."
            )
            infra = ["Cruce dirigido horizontal (HDD) para ductos", "Puente/alcantarilla mayor si se justifica camino"]
            recomms = [
                "Ejecutar estudio hidrológico de crecidas centenarias y cálculo de socavación antes de proyectar cualquier cruce.",
                "Evaluar HDD profundo bajo el lecho activo con plan de prevención de derrames de lodos bentoníticos.",
            ]
        elif flags["is_steep"]:
            dictamen = (
                f"{facility_lbl} con RESTRICCIÓN TOPOGRÁFICA CRÍTICA ({final_score}/100 · {geo_state.hydrocarbon_basin}). "
                f"Pendiente media {geom.slope_pct}% (máx {geom.max_slope_pct}%), corte/relleno est. {int(geom.estimated_cut_fill_m3):,} m³."
            )
            infra = (
                ["Ducto enterrado con anclajes de ladera", "Camino en cornisa con pendientes ≤10%", "Válvulas de seccionamiento por riesgo"]
                if is_linear
                else ["Reubicar Well Pad hacia meseta/replano cercano", "No viable para locación estándar 120×120 m"]
            )
            recomms = [
                "Realizar levantamiento LiDAR/dron y estudio geotécnico de estabilidad de taludes (factor de seguridad global/local).",
                "Incorporar banquetas, drenajes subsuperficiales, disipadores de energía y muros/gaviones en pie de terraplén.",
                "Reevaluar la posición del pad desplazándolo hacia zonas verdes (Plataforma Óptima ≤3%) del mapa.",
            ]
        elif aptitud_key == "apto_locacion_estandar":
            dictamen = (
                f"{facility_lbl} APTO EN PREFACTIBILIDAD ({final_score}/100 · {clase_label}). "
                f"{geo_state.hydrocarbon_basin}: terreno firme con {optima_pct:.1f}% de plataforma óptima, "
                f"pendiente {geom.slope_pct}% y corte/relleno estimado de {int(geom.estimated_cut_fill_m3):,} m³."
            )
            infra = ["Well Pad multipozo estándar (120×120 m)", "Batería / Planta de superficie", "Camino de acceso enripiado", "Traza de ducto convencional"]
            recomms = [
                "Validar cota final y movimiento de suelos con topografía GNSS RTK o fotogrametría con dron previo al proyecto ejecutivo.",
                "Ejecutar ensayos geotécnicos (SPT, granulometría y CBR) para dimensionar paquete estructural de explanación y acceso.",
                "Prever cunetas perimetrales y berma de contención con capacidad ≥110% del volumen de tanques/piletas.",
            ]
        elif aptitud_key == "apto_con_obras_civiles":
            dictamen = (
                f"{facility_lbl} APTO CON OBRAS CIVILES ({final_score}/100 · {clase_label}). "
                f"Pendiente {geom.slope_pct}% y volumen estimado de corte/relleno de {int(geom.estimated_cut_fill_m3):,} m³ "
                f"requieren nivelación compensada y manejo pluvial ({geo_state.hydrocarbon_basin})."
            )
            infra = ["Well Pad con terraplén compensado", "Ducto con zanjeo y protección erosiva", "Acceso con alcantarillas y cunetas"]
            recomms = [
                "Alinear el eje mayor del pad según las curvas de nivel para minimizar el volumen de corte/relleno y costos de movimiento de suelos.",
                "Evitar apoyar esquinas de la locación o piletas sobre vías de flujo D8 marcadas en el mapa; proyectar alcantarillas transversales.",
                "Diseñar obras de desvío aluvional aguas arriba y compactar rellenos en capas controladas con ensayo Proctor.",
            ]
        else:
            dictamen = (
                f"{facility_lbl} CONDICIONADO POR HSE / INGENIERÍA ESPECIAL ({final_score}/100 · {clase_label}). "
                f"Restricción dominante: {restriccion_label}. Exige estudios ambientales y mitigación geotécnica/hídrica previa."
            )
            infra = ["Ducto enterrado lastrado o HDD (según tramo)", "Locación desplazada fuera de franja sensible", "Estación con contención secundaria reforzada"]
            recomms = [
                "Respetar buffers ambientales e hídricos mínimos y gestionar permisos sectoriales/ambientales antes de movilizar equipos.",
                "Ejecutar estudio hidrogeológico y de crecidas para definir cota de seguridad de terraplén o profundidad de tapada del ducto.",
                "Implementar impermeable completo bajo pad, monitoreo freatimétrico y barreras de retención de sedimentos.",
            ]

        if not flags["is_ocean"] and env != EnvironmentType.AREA_URBANA.value and geom.ls_erosion_factor >= EROSION_LS_ALERT_THRESHOLD:
            recomms.append(
                f"Control erosivo (Factor LS={geom.ls_erosion_factor}): instalar cortacorrientes, mantas geotextiles y revegetación post-obra en el derecho de vía."
            )

        return dictamen, infra, recomms

    async def _run(
        self, geo_state: GeospatialState, geohazard: GeoHazardProfile
    ) -> Tuple[OilGasVerdict, Dict[str, Any]]:
        logger.info(f"[{self.name}] Evaluando prefactibilidad Oil & Gas para {geo_state.site_name}...")
        lc = LandCoverMetrics.from_breakdown(geo_state.land_cover_breakdown)
        zones_pct = {z.zone_id: z.percentage for z in geo_state.topography.terrain_zones}
        facility = geo_state.facility_type or "well_pad"
        facility_lbl = FACILITY_LABELS.get(facility, "Well Pad / Locación de Pozo")
        is_linear = facility in LINEAR_FACILITIES

        response = await gemini_decision_service.evaluate(
            self._build_decision_state(geo_state, geohazard, lc, zones_pct),
            self._build_questions(),
        )
        aptitud_probs = {
            k: round(v, 3) for k, v in response.choices["aptitud_emplazamiento"].probabilities.items()
        }
        (
            aptitud_key,
            clase_key,
            restriccion_key,
            logistica_val,
            obras_prob,
            hse_prob,
            alertas_hse,
            flags,
        ) = self._apply_hse_safeguards(
            geo_state,
            lc,
            str(response.choices["aptitud_emplazamiento"].choice),
            str(response.choices["clase_constructibilidad"].choice),
            str(response.choices["restriccion_dominante"].choice),
            max(0, min(2, int(round(response.scores["viabilidad_logistica"].score)))),
            round(response.probabilities["requiere_obras_civiles"].probability, 3),
            round(response.probabilities["requiere_estudio_hse"].probability, 3),
            is_linear,
        )

        final_score, hse_index, color = self._compute_scores(
            geo_state, geohazard, zones_pct, aptitud_key, logistica_val, hse_prob, is_linear, flags
        )
        aptitud_label = APTITUD_LABELS.get(aptitud_key, aptitud_key)
        clase_label = CLASE_LABELS.get(clase_key, clase_key)
        restriccion_label = RESTRICCION_LABELS.get(restriccion_key, restriccion_key)
        logistica_label = LOGISTICA_LABELS.get(logistica_val, "Moderada")

        dictamen, infra, recomms = self._build_engineering_guidance(
            geo_state, lc, zones_pct, aptitud_key, clase_label, restriccion_label,
            facility_lbl, final_score, is_linear, flags,
        )

        verdict = OilGasVerdict(
            aptitud_emplazamiento=aptitud_key,
            aptitud_emplazamiento_label=aptitud_label,
            aptitud_probabilities=aptitud_probs,
            clase_constructibilidad=clase_key,
            clase_constructibilidad_label=clase_label,
            restriccion_dominante=restriccion_key,
            restriccion_dominante_label=restriccion_label,
            indice_viabilidad_hse=hse_index,
            viabilidad_logistica_score=logistica_val,
            viabilidad_logistica_label=logistica_label,
            requiere_obras_civiles=obras_prob >= 0.5,
            requiere_obras_civiles_prob=obras_prob,
            requiere_estudio_hse=hse_prob >= 0.55,
            requiere_estudio_hse_prob=hse_prob,
            score_constructibilidad=final_score,
            color_semaforo=color,
            dictamen_ejecutivo=dictamen,
            recomendaciones_ingenieria=recomms,
            infraestructuras_viables=infra,
            alertas_hse=alertas_hse,
        )
        highlights = {
            "aptitud": verdict.aptitud_emplazamiento_label,
            "constructibilidad": verdict.clase_constructibilidad_label,
            "score": f"{verdict.score_constructibilidad}/100 (HSE {hse_index})",
            "semaforo": verdict.color_semaforo.upper(),
            "motor_decision": (
                f"Gemini ({response.model})"
                if not response.fallback_used
                else "Respaldo Calibrado"
            ),
        }
        return verdict, highlights
