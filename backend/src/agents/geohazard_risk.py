import time
import logging
from ..schemas import GeospatialState, GeoHazardProfile, AgentExecutionTrace
from ..services.gemini_decision import (
    ChoiceQuestion,
    ProbabilityQuestion,
    ScoreQuestion,
    gemini_decision_service,
)

logger = logging.getLogger(__name__)

SEVERIDAD_LABELS = {
    0: "Baja · Terreno estable y drenado",
    1: "Moderada · Requiere control pluvial/explanación",
    2: "Alta · Riesgo aluvional, talud o napa somera",
    3: "Crítica · Agua permanente, escarpa o exclusión urbana",
}

AMENAZA_LABELS = {
    "aluvion_socavacion_fluvial": "Aluvión / Socavación en cauces o cañadones",
    "anegamiento_napa_somera": "Anegamiento / Napa freática somera o baja portancia",
    "inestabilidad_talud_escarpa": "Inestabilidad de taludes / Erosión en barda o ladera",
    "dinamica_marina_costera": "Dinámica marina / Oleaje y erosión litoral",
    "estable_sin_amenaza_critica": "Superficie estable sin amenaza geohidrológica crítica",
}


def _lc_val(lc: dict, label_key: str, alt_key: str) -> float:
    return float(lc.get(label_key, lc.get(alt_key, 0.0)))


def _describe_hydrography(geo_state: GeospatialState) -> str:
    env_type = geo_state.environment_type
    lc = geo_state.land_cover_breakdown or {}
    wc_water = _lc_val(lc, "Cuerpo de Agua Permanente", "agua_permanente_pct")
    wc_wetland = _lc_val(lc, "Humedal / Bañado", "humedal_palustre_pct")
    wc_snow = _lc_val(lc, "Nieve / Hielo", "nieve_hielo_pct")
    dist_txt = (
        f"a {geo_state.water_distance_m:.0f} m"
        if geo_state.water_distance_m is not None
        else "en el entorno"
    )

    if env_type == "oceano_mar_abierto":
        return "Plataforma Marina / Mar Abierto permanente (Cota 0 msnm)"
    if env_type in ("cauce_fluvial_rio", "cuerpo_agua_abierto"):
        return f"Cauce fluvial o estuarino activo ({wc_water:.1f}% agua WorldCover, MNDWI {geo_state.sentinel2_mndwi:+.2f})"
    if env_type == "laguna_cuerpo_agua":
        return f"Espejo lacustre / laguna permanente ({wc_water:.1f}% agua, JRC {geo_state.jrc_occurrence_pct:.0f}%)"
    if env_type == "borde_costero_marino":
        return f"Línea de costa marina detectada {dist_txt} ({wc_water:.1f}% agua litoral)"
    if env_type == "zona_ribereña_fluvial":
        return f"Curso fluvial / río o arroyo detectado {dist_txt} ({wc_water:.1f}% agua superficial)"
    if env_type == "humedal_delta":
        return f"Humedal / Bañado activo ({wc_wetland:.1f}% palustre, {wc_water:.1f}% agua)"
    if wc_snow >= 20.0:
        return f"Cubierta nival / glaciar ({wc_snow:.1f}% WorldCover 70)"
    if wc_water >= 0.5 or geo_state.jrc_occurrence_pct >= 5.0:
        return f"Escorrentía o trazas hídricas menores ({wc_water:.1f}% agua, JRC {geo_state.jrc_occurrence_pct:.1f}%)"
    return "Sin cursos fluviales ni frentes costeros significativos en el radio analizado"


class GeoHazardAgent:
    """
    Agente 2: Evaluación de Riesgo Geohidrológico, Aluvional, Geotécnico y Costero.
    Evalúa socavación en cruces de ductos, crecidas en cañadones, estabilidad de taludes,
    napa freática somera y exposición marina con Gemini Decision.
    """

    def __init__(self):
        self.name = "GeoHazardAgent (Gemini Decision)"

    async def execute(
        self, geo_state: GeospatialState
    ) -> tuple[GeoHazardProfile, AgentExecutionTrace]:
        start_time = time.perf_counter()
        logger.info(
            f"[{self.name}] Evaluando amenazas geohidrológicas para {geo_state.site_name}..."
        )

        geom = geo_state.topography.geomorphology
        lc = geo_state.land_cover_breakdown or {}
        zones_summary = {
            z.zone_id: f"{z.percentage}% ({z.area_ha} ha)"
            for z in geo_state.topography.terrain_zones
        }

        decision_state = {
            "sitio": geo_state.site_name,
            "cuenca": geo_state.hydrocarbon_basin,
            "tipo_obra": geo_state.facility_type,
            "ubicacion": f"{geo_state.location_label} (Lat: {geo_state.lat}, Lon: {geo_state.lon})",
            "entorno_detectado": geo_state.environment_type,
            "cuerpo_agua_tipo": geo_state.water_body_type,
            "distancia_agua_m": geo_state.water_distance_m,
            "costa_detectada": geo_state.coast_detected,
            "rio_detectado": geo_state.river_detected,
            "urbano_detectado": geo_state.urban_detected,
            "cobertura_agua_pct": round(_lc_val(lc, "Cuerpo de Agua Permanente", "agua_permanente_pct"), 1),
            "cobertura_humedal_pct": round(_lc_val(lc, "Humedal / Bañado", "humedal_palustre_pct"), 1),
            "cobertura_urbana_pct": round(_lc_val(lc, "Área Urbana / Edificada", "urbano_edificado_pct"), 1),
            "cobertura_bosque_pct": round(_lc_val(lc, "Bosque / Arbolado", "bosque_arboreo_pct"), 1),
            "cobertura_suelo_desnudo_pct": round(_lc_val(lc, "Suelo Desnudo / Roca / Arena", "suelo_desnudo_roca_pct"), 1),
            "unidad_geomorfologica": geom.region_geomorphology,
            "sustrato_geotecnico": geom.geotechnical_substrate,
            "red_drenaje": geom.drainage_network_type,
            "cota_msnm": geo_state.elevation_m,
            "amplitud_relieve_m": geom.relief_amplitude_m,
            "pendiente_porcentaje": geom.slope_pct,
            "pendiente_maxima_pct": geom.max_slope_pct,
            "corte_relleno_m3": geom.estimated_cut_fill_m3,
            "factor_erosion_usle_ls": geom.ls_erosion_factor,
            "rugosidad_tri_m": geom.tri_rugosity_m,
            "indice_depresion_relativa_0_a_1": geo_state.relative_depression_score,
            "indice_humedad_topografica_twi": geom.twi_value,
            "profundidad_napa_m": geom.estimated_water_table_depth_m,
            "zonas_constructibilidad": zones_summary,
            "recurrencia_historica_agua_jrc_pct": geo_state.jrc_occurrence_pct,
            "estacionalidad_agua": geo_state.jrc_seasonality,
            "retrodispersion_radar_sar_db": geo_state.sar_backscatter_db,
            "ndbi_sentinel2": geo_state.sentinel2_ndbi,
            "swir_ratio_sentinel2": geo_state.sentinel2_swir_ratio,
        }

        questions = {
            "riesgo_geohidrologico_critico": ProbabilityQuestion(
                instructions=(
                    "Evaluando el entorno satelital real (DEM, pendiente, D8, proximidad a ríos/costas, "
                    "JRC, WorldCover, TWI y napa freática), ¿existe alta probabilidad de amenaza geohidrológica, "
                    "aluvional, socavación de ductos o inestabilidad geotécnica para esta obra Oil & Gas?"
                )
            ),
            "severidad_geotecnica": ScoreQuestion(
                instructions="¿Qué severidad geotécnica e hídrica presenta el emplazamiento?",
                criteria=[
                    "Baja: meseta o planicie firme y drenada, apta para explanación liviana",
                    "Moderada: pendiente media o drenaje estacional manejable con obras estándar",
                    "Alta: riesgo aluvional, talud pronunciado, ribera fluvial o napa somera",
                    "Crítica: cuerpo de agua permanente, escarpa ≥14%, humedal profundo o área urbana",
                ],
            ),
            "amenaza_dominante": ChoiceQuestion(
                instructions="¿Cuál es la amenaza física o geotécnica dominante para la infraestructura?",
                criteria={
                    "aluvion_socavacion_fluvial": "Crecidas repentinas en cañadones o socavación en cauces fluviales",
                    "anegamiento_napa_somera": "Anegamiento superficial, baja capacidad portante o napa freática somera",
                    "inestabilidad_talud_escarpa": "Pendiente fuerte, barda o deslizamiento/erosión en taludes y zanjas",
                    "dinamica_marina_costera": "Oleaje, mareas, corrosión salina o retroceso de acantilado costero",
                    "estable_sin_amenaza_critica": "Terreno estable sin amenaza geohidrológica severa",
                },
            ),
        }

        response = await gemini_decision_service.evaluate(decision_state, questions)

        noul_val = round(response.probabilities["riesgo_geohidrologico_critico"].probability, 3)
        score_val = max(0, min(3, int(round(response.scores["severidad_geotecnica"].score))))
        score_label = SEVERIDAD_LABELS.get(score_val, "Moderada")

        choice_obj = response.choices["amenaza_dominante"]
        choice_key = str(choice_obj.choice)
        choice_label = AMENAZA_LABELS.get(choice_key, choice_key)
        choice_probs = {k: round(v, 3) for k, v in choice_obj.probabilities.items()}
        confidence = round(float(choice_obj.confidence or 0.9), 3)

        env = geo_state.environment_type
        wc_water = _lc_val(lc, "Cuerpo de Agua Permanente", "agua_permanente_pct")
        wc_urban = _lc_val(lc, "Área Urbana / Edificada", "urbano_edificado_pct")
        wc_wetland = _lc_val(lc, "Humedal / Bañado", "humedal_palustre_pct")
        hidrografia = _describe_hydrography(geo_state)

        if env == "oceano_mar_abierto":
            noul_val = 0.99
            score_val = 3
            score_label = "Crítica · Plataforma Marina / Offshore (Cota 0 msnm)"
            choice_key = "dinamica_marina_costera"
            choice_label = AMENAZA_LABELS[choice_key]
            choice_probs = {"dinamica_marina_costera": 0.95, "aluvion_socavacion_fluvial": 0.02, "anegamiento_napa_somera": 0.01, "inestabilidad_talud_escarpa": 0.01, "estable_sin_amenaza_critica": 0.01}
            resumen = (
                f"Coordenada sobre aguas marinas abiertas ({geo_state.hydrocarbon_basin}). "
                "Requiere ingeniería offshore, batimetría y estudio meteooceánico; excluida de obra civil onshore."
            )
        elif env in ("cuerpo_agua_abierto", "cauce_fluvial_rio", "laguna_cuerpo_agua"):
            noul_val = max(noul_val, 0.95)
            score_val = 3
            score_label = "Crítica · Cauce o Espejo de Agua Permanente"
            choice_key = "dinamica_marina_costera" if env == "cuerpo_agua_abierto" else "aluvion_socavacion_fluvial"
            choice_label = AMENAZA_LABELS[choice_key]
            resumen = (
                f"Punto ubicado sobre cuerpo de agua activo ({wc_water:.1f}% WorldCover 80, JRC {geo_state.jrc_occurrence_pct:.0f}%). "
                "Riesgo severo de socavación e imposibilidad de fundar locaciones onshore."
            )
        elif env == "area_urbana":
            noul_val = max(noul_val, 0.72)
            score_val = 3
            score_label = "Crítica · Exclusión por Tejido Urbano Consolidado"
            resumen = (
                f"Zona urbana consolidada ({wc_urban:.0f}% superficie edificada). "
                "Restricción severa HSE, seguridad pública y servidumbres impiden locaciones convencionales."
            )
        elif env == "zona_ribereña_fluvial":
            score_val = max(2, score_val)
            choice_key = "aluvion_socavacion_fluvial"
            choice_label = AMENAZA_LABELS[choice_key]
            dist_m = f"{geo_state.water_distance_m:.0f} m" if geo_state.water_distance_m is not None else "<500 m"
            resumen = (
                f"Terraza ribereña próxima a cauce fluvial (a {dist_m}, JRC {geo_state.jrc_occurrence_pct:.0f}%). "
                f"Riesgo de crecidas/socavación estimado en {int(noul_val * 100)}%; prever buffer HSE o cruce dirigido (HDD)."
            )
        elif env == "humedal_delta":
            noul_val = max(noul_val, 0.70)
            score_val = max(2, score_val)
            choice_key = "anegamiento_napa_somera"
            choice_label = AMENAZA_LABELS[choice_key]
            resumen = (
                f"Humedal / planicie saturada ({wc_wetland:.1f}% palustre, napa est. {geom.estimated_water_table_depth_m} m). "
                "Baja capacidad portante para equipos pesados de perforación/fractura y alto riesgo ambiental."
            )
        elif env == "relieve_serrano_escarpado" or geom.slope_pct >= 10.0:
            noul_val = max(noul_val, 0.62)
            score_val = 3 if geom.slope_pct >= 14.0 else max(2, score_val)
            choice_key = "inestabilidad_talud_escarpa"
            choice_label = AMENAZA_LABELS[choice_key]
            resumen = (
                f"Relieve escarpado o de barda ({geom.slope_pct}% media, máx {geom.max_slope_pct}%, ΔH {geom.relief_amplitude_m} m, LS {geom.ls_erosion_factor}). "
                "Alta exigencia de corte/relleno, estabilización de taludes y control de escorrentía torrencial."
            )
        elif env == "borde_costero_marino":
            choice_key = "dinamica_marina_costera"
            choice_label = AMENAZA_LABELS[choice_key]
            resumen = (
                f"Emplazamiento en franja costera (pend. {geom.slope_pct}%, agua a {geo_state.water_distance_m or 0:.0f} m). "
                "Exposición a erosión litoral, aerosol salino (corrosión de acero) y restricciones ambientales."
            )
        elif noul_val >= 0.40:
            resumen = (
                f"Riesgo geohidrológico moderado-alto ({int(noul_val * 100)}%). Amenaza dominante: {choice_label.lower()} "
                f"(TWI {geom.twi_value}, pend. {geom.slope_pct}%, corte/relleno est. {int(geom.estimated_cut_fill_m3):,} m³)."
            )
        else:
            resumen = (
                f"Riesgo geohidrológico bajo ({int(noul_val * 100)}%). Terreno firme y drenaje favorable "
                f"(pend. {geom.slope_pct}%, napa est. {geom.estimated_water_table_depth_m} m, TWI {geom.twi_value})."
            )

        profile = GeoHazardProfile(
            riesgo_geohidrologico_prob=noul_val,
            severidad_geotecnica_score=score_val,
            severidad_geotecnica_label=score_label,
            amenaza_dominante=choice_key,
            amenaza_dominante_label=choice_label,
            amenaza_probabilities=choice_probs,
            confidence=confidence,
            resumen_geohidrologico=resumen,
            hidrografia_detectada=hidrografia,
        )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        trace = AgentExecutionTrace(
            agent_id="agent_2_geohazard",
            agent_name=self.name,
            status="completed",
            duration_ms=elapsed_ms,
            highlights={
                "hidrografia": hidrografia,
                "prob_amenaza": f"{int(profile.riesgo_geohidrologico_prob * 100)}%",
                "severidad": profile.severidad_geotecnica_label,
                "amenaza_dominante": profile.amenaza_dominante_label,
                "motor_decision": (
                    f"Gemini ({response.model})"
                    if not response.fallback_used
                    else "Respaldo Calibrado"
                ),
            },
        )

        return profile, trace
