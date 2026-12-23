import math
from typing import Any, Dict, List, Optional, Tuple

from ..domain.constants import EnvironmentType, LandCoverMetrics
from ..schemas import (
    ConcessionArea,
    ExplorationScreeningData,
    GeologicalAlterationIndices,
    NearbyWell,
    OffshoreSarSeepScreening,
    PublicEnergyContext,
    SarSeepObservation,
    TopographicAnalysisData,
)
from .energia_ar_adapter import get_basin_profile

_EXPLORATION_DISCLAIMER = (
    "Screening exploratorio INDIRECTO (datos superficiales y registros públicos). "
    "NO confirma presencia de hidrocarburos ni reservas comerciales; no sustituye sísmica 2D/3D, "
    "perfiles de pozo ni estudios geoquímicos de subsuelo."
)

_OFFSHORE_ENVIRONMENTS = frozenset(
    {
        EnvironmentType.OCEANO_MAR_ABIERTO.value,
        EnvironmentType.CUERPO_AGUA_ABIERTO.value,
        EnvironmentType.BORDE_COSTERO_MARINO.value,
    }
)
_DARK_SPOT_THRESHOLD_DB = -19.0


class ExplorationScreeningEngine:
    """
    Motor de screening exploratorio preliminar que combina:
    1. Contexto público oficial (Secretaría de Energía AR · pozos, concesiones y cuencas).
    2. Índices geológicos superficiales Sentinel-2 VNIR/SWIR + coherencia estructural DEM.
    3. Detección multi-temporal de manchas oscuras (oil seeps candidatos) en Sentinel-1 SAR offshore.
    """

    @staticmethod
    def _compute_structural_coherence(z_grid: List[List[float]], relief_amp: float) -> Tuple[float, str]:
        rows = len(z_grid)
        cols = len(z_grid[0]) if rows else 0
        if rows < 3 or cols < 3 or relief_amp < 2.0:
            return 0.05, "Baja · Relieve plano sin lineamientos marcados"

        sin_sum = 0.0
        cos_sum = 0.0
        weight_sum = 0.0
        for r in range(1, rows - 1):
            for c in range(1, cols - 1):
                gx = z_grid[r][c + 1] - z_grid[r][c - 1]
                gy = z_grid[r + 1][c] - z_grid[r - 1][c]
                mag = math.hypot(gx, gy)
                if mag < 1e-4:
                    continue
                # Duplicar el ángulo para coherencia axial (0..pi equivalente)
                theta2 = 2.0 * math.atan2(gy, gx)
                sin_sum += mag * math.sin(theta2)
                cos_sum += mag * math.cos(theta2)
                weight_sum += mag

        if weight_sum <= 1e-6:
            return 0.05, "Baja · Sin gradiente estructural coherente"

        coherence = round(max(0.0, min(1.0, math.hypot(sin_sum, cos_sum) / weight_sum)), 2)
        if relief_amp >= 40.0 and coherence >= 0.72:
            return coherence, "Alta · Lineamiento/escarpa direccional marcada en DEM"
        if relief_amp >= 15.0 and coherence >= 0.50:
            return coherence, "Moderada · Expresión morfoestructural parcial"
        return coherence, "Baja · Superficie sin lineamientos estructurales claros"

    def _evaluate_geological_indices(
        self,
        env_type: str,
        lc: LandCoverMetrics,
        stac_data: Dict[str, Any],
        topo_data: TopographicAnalysisData,
    ) -> GeologicalAlterationIndices:
        ndvi = float(stac_data.get("sentinel2_ndvi", 0.0))
        clay = round(float(stac_data.get("sentinel2_swir_ratio", 1.0)), 3)
        iron = round(float(stac_data.get("sentinel2_iron_oxide_ratio", 1.0)), 3)
        ferrous = round(float(stac_data.get("sentinel2_ferrous_ratio", 1.0)), 3)
        ndre = round(float(stac_data.get("sentinel2_ndre", 0.0)), 3)

        coh, struct_lbl = self._compute_structural_coherence(
            topo_data.elevation_grid, topo_data.geomorphology.relief_amplitude_m
        )

        is_water_or_urban = env_type in (
            EnvironmentType.OCEANO_MAR_ABIERTO.value,
            EnvironmentType.CUERPO_AGUA_ABIERTO.value,
            EnvironmentType.CAUCE_FLUVIAL_RIO.value,
            EnvironmentType.LAGUNA_CUERPO_AGUA.value,
            EnvironmentType.AREA_URBANA.value,
        )
        if is_water_or_urban or lc.snow_pct >= 20.0:
            validity = "no_aplicable"
            note = "Cobertura de agua, área urbana o nieve: índices minerales SWIR/VNIR no aplicables."
        elif ndvi >= 0.65 and lc.bare_pct < 25.0:
            validity = "parcial_vegetado"
            note = "Cobertura vegetal densa (NDVI alto): la señal de roca/suelo está enmascarada; vigilar estrés vegetal."
        elif ndvi >= 0.40 and lc.bare_pct < 30.0:
            validity = "parcial_vegetado"
            note = "Vegetación moderada: índices SWIR/VNIR con posibles interferencias orgánicas."
        else:
            validity = "valido"
            note = "Suelo expuesto / cobertura rala apta para screening espectral preliminar (no descarta falsos positivos litológicos)."

        if clay >= 1.40:
            clay_lbl = "Anomalía moderada-alta (arcillas / posible alteración)"
        elif clay >= 1.18:
            clay_lbl = "Leve (presencia moderada de arcillas/hidroxilos)"
        else:
            clay_lbl = "Normal (sin anomalía SWIR B11/B12 relevante)"

        if iron >= 1.85:
            iron_lbl = "Alto (óxidos férricos superficiales / red-beds)"
        elif iron <= 1.15 and validity == "valido":
            iron_lbl = "Bajo (posible blanqueamiento férrico / suelo claro)"
        else:
            iron_lbl = "Moderado (rango litológico habitual)"

        if ferrous >= 1.35:
            ferrous_lbl = "Elevado (componente ferroso / suelo árido-rocoso)"
        elif ferrous >= 1.0:
            ferrous_lbl = "Moderado"
        else:
            ferrous_lbl = "Bajo"

        if validity == "no_aplicable":
            veg_lbl = "No aplica en esta cobertura"
        elif ndvi >= 0.35 and ndre < ndvi * 0.45:
            veg_lbl = "Posible estrés clorofílico localizado (NDRE bajo vs NDVI)"
        elif ndvi < 0.15:
            veg_lbl = "Sin dosel vegetal significativo (ambiente árido/rocoso)"
        else:
            veg_lbl = "Vegetación sin señal anómala de estrés"

        return GeologicalAlterationIndices(
            spectral_validity=validity,
            validity_note=note,
            clay_alteration_b11_b12=clay,
            clay_label=clay_lbl,
            iron_oxide_b04_b02=iron,
            iron_oxide_label=iron_lbl,
            ferrous_mineral_b11_b08=ferrous,
            ferrous_label=ferrous_lbl,
            ndre_vegetation_stress=ndre,
            vegetation_stress_label=veg_lbl,
            structural_coherence=coh,
            structural_label=struct_lbl,
        )

    @staticmethod
    def _evaluate_offshore_sar_seeps(
        env_type: str,
        coast_detected: bool,
        water_pct: float,
        sar_series: List[Dict[str, Any]],
    ) -> OffshoreSarSeepScreening:
        applicable = env_type in _OFFSHORE_ENVIRONMENTS or (coast_detected and water_pct >= 30.0)
        if not applicable:
            return OffshoreSarSeepScreening(
                applicable=False,
                candidate_level="no_aplica_onshore",
                candidate_label="No aplica (Emplazamiento Onshore)",
                summary="La detección de manchas oscuras por amortiguamiento de olas (oil seeps) solo aplica sobre aguas marinas/offshore.",
            )

        observations: List[SarSeepObservation] = []
        for entry in sar_series:
            vv_raw = entry.get("vv_db")
            if vv_raw is None:
                continue
            vv_db = round(float(vv_raw), 1)
            observations.append(
                SarSeepObservation(
                    date=str(entry.get("date") or "s/f"),
                    item_id=str(entry.get("item_id") or ""),
                    vv_db=vv_db,
                    is_dark_spot=vv_db <= _DARK_SPOT_THRESHOLD_DB,
                )
            )

        scenes = len(observations)
        if scenes == 0:
            return OffshoreSarSeepScreening(
                applicable=True,
                candidate_level="sin_escenas",
                candidate_label="Sin escenas Sentinel-1 recientes",
                summary="No se obtuvieron observaciones multi-temporales de radar SAR VV para evaluar recurrencia.",
            )

        dark_count = sum(1 for o in observations if o.is_dark_spot)
        rec_pct = round((dark_count / scenes) * 100.0, 1)
        vv_vals = [o.vv_db for o in observations]
        mean_vv = round(sum(vv_vals) / scenes, 1)
        min_vv = round(min(vv_vals), 1)

        if dark_count >= 2 and rec_pct >= 50.0:
            level = "alto"
            label = "Indicio Recurrente (Alto · Validar con viento/AIS)"
        elif dark_count >= 2 or (dark_count == 1 and rec_pct >= 33.0):
            level = "moderado"
            label = "Indicio Moderado (Requiere más escenas)"
        elif dark_count == 1:
            level = "bajo"
            label = "Anomalía Aislada (Baja recurrencia)"
        else:
            level = "ninguno"
            label = "Sin anomalías oscuras recurrentes"

        summary = (
            f"{scenes} escena(s) Sentinel-1 VV analizada(s): {dark_count} con baja retrodispersión (≤{_DARK_SPOT_THRESHOLD_DB:.0f} dB, "
            f"recurrencia {rec_pct:.0f}%). Advertencia: zonas de viento calmo, lluvia o slicks biogénicos generan falsos positivos."
        )
        return OffshoreSarSeepScreening(
            applicable=True,
            candidate_level=level,
            candidate_label=label,
            scenes_analyzed=scenes,
            dark_spot_count=dark_count,
            recurrence_pct=rec_pct,
            mean_vv_db=mean_vv,
            min_vv_db=min_vv,
            summary=summary,
            observations=observations,
        )

    @staticmethod
    def _build_public_energy(basin: str, raw: Optional[Dict[str, Any]]) -> PublicEnergyContext:
        if not raw:
            profile = get_basin_profile(basin)
            return PublicEnergyContext(
                source_status="wfs_unavailable",
                source_label="Perfil de cuenca local (WFS no consultado)",
                official_basin=basin,
                source_rock=profile["source_rock"],
                typical_resource=profile["typical_resource"],
                target_formations=list(profile["target_formations"]),
            )
        wells = [NearbyWell(**w) for w in raw.get("nearby_wells") or []]
        concs = [ConcessionArea(**c) for c in raw.get("concessions") or []]
        return PublicEnergyContext(
            source_status=str(raw.get("source_status", "wfs_unavailable")),
            source_label=str(raw.get("source_label", "Secretaría de Energía AR")),
            official_basin=str(raw.get("official_basin", basin)),
            source_rock=str(raw.get("source_rock", "Sin perfil regional")),
            typical_resource=str(raw.get("typical_resource", "Sin clasificar")),
            target_formations=list(raw.get("target_formations") or []),
            nearby_wells_count=int(raw.get("nearby_wells_count", len(wells))),
            nearest_well_km=raw.get("nearest_well_km"),
            nearby_wells=wells,
            concessions=concs,
            portal_url=str(raw.get("portal_url", "https://datos.energia.gob.ar")),
            visor_url=str(raw.get("visor_url", "https://sig.energia.gob.ar/visor/visorsig.php")),
        )

    def build_screening(
        self,
        basin: str,
        stac_data: Dict[str, Any],
        topo_data: TopographicAnalysisData,
    ) -> ExplorationScreeningData:
        hydro_env = stac_data.get("hydro_env") or {}
        env_type = str(hydro_env.get("environment_type", EnvironmentType.TERRENO_CONTINENTAL.value))
        coast_detected = bool(hydro_env.get("coast_detected", False))
        lc = LandCoverMetrics.from_breakdown(stac_data.get("land_cover_breakdown"))

        public_energy = self._build_public_energy(basin, stac_data.get("public_energy_raw"))
        geo_indices = self._evaluate_geological_indices(env_type, lc, stac_data, topo_data)
        offshore_sar = self._evaluate_offshore_sar_seeps(
            env_type, coast_detected, lc.water_pct, list(stac_data.get("sar_series") or [])
        )

        if offshore_sar.applicable and offshore_sar.candidate_level == "alto":
            lvl, lbl = "offshore_sar_activo", "Indicio SAR Recurrente Offshore (Validar)"
        elif public_energy.nearby_wells_count >= 3 or (
            public_energy.nearest_well_km is not None and public_energy.nearest_well_km <= 5.0
        ):
            lvl, lbl = "indicio_contexto_alto", "Contexto Petrolero Alto (Pozos Oficiales Cercanos)"
        elif (
            "Fuera de" not in public_energy.official_basin
            or (geo_indices.spectral_validity == "valido" and geo_indices.clay_alteration_b11_b12 >= 1.40)
            or offshore_sar.candidate_level == "moderado"
        ):
            lvl, lbl = "indicio_moderado", "Contexto / Indicios Indirectos Moderados"
        else:
            lvl, lbl = "referencia_baja", "Referencia Exploratoria Baja / Sin Indicios Cercanos"

        return ExplorationScreeningData(
            disclaimer=_EXPLORATION_DISCLAIMER,
            screening_level=lvl,
            screening_label=lbl,
            public_energy=public_energy,
            geological_indices=geo_indices,
            offshore_sar=offshore_sar,
        )


exploration_engine = ExplorationScreeningEngine()
