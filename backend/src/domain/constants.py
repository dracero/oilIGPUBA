from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional


class EnvironmentType(str, Enum):
    OCEANO_MAR_ABIERTO = "oceano_mar_abierto"
    CUERPO_AGUA_ABIERTO = "cuerpo_agua_abierto"
    CAUCE_FLUVIAL_RIO = "cauce_fluvial_rio"
    LAGUNA_CUERPO_AGUA = "laguna_cuerpo_agua"
    AREA_URBANA = "area_urbana"
    BORDE_COSTERO_MARINO = "borde_costero_marino"
    HUMEDAL_DELTA = "humedal_delta"
    ZONA_RIBERENA_FLUVIAL = "zona_ribereña_fluvial"
    BOSQUE_MONTE = "bosque_monte"
    RELIEVE_SERRANO_ESCARPADO = "relieve_serrano_escarpado"
    TERRENO_CONTINENTAL = "terreno_continental"


class FacilityType(str, Enum):
    WELL_PAD = "well_pad"
    PIPELINE = "pipeline"
    ACCESS_ROAD = "access_road"
    SURFACE_FACILITY = "surface_facility"


WATER_BODY_ENVIRONMENTS: frozenset[str] = frozenset(
    {
        EnvironmentType.OCEANO_MAR_ABIERTO.value,
        EnvironmentType.CUERPO_AGUA_ABIERTO.value,
        EnvironmentType.CAUCE_FLUVIAL_RIO.value,
        EnvironmentType.LAGUNA_CUERPO_AGUA.value,
    }
)

SENSITIVE_HSE_ENVIRONMENTS: frozenset[str] = frozenset(
    {
        EnvironmentType.ZONA_RIBERENA_FLUVIAL.value,
        EnvironmentType.BORDE_COSTERO_MARINO.value,
        EnvironmentType.HUMEDAL_DELTA.value,
        EnvironmentType.BOSQUE_MONTE.value,
    }
)

LINEAR_FACILITIES: frozenset[str] = frozenset(
    {
        FacilityType.PIPELINE.value,
        FacilityType.ACCESS_ROAD.value,
    }
)

# Umbrales geotécnicos e HSE (constantes simbólicas)
STEEP_SLOPE_HAZARD_PCT: float = 10.0
STEEP_SLOPE_FEASIBILITY_PCT: float = 12.0
CRITICAL_SLOPE_PCT: float = 14.0
MODERATE_SLOPE_PCT: float = 4.0
MODERATE_CUT_FILL_M3: float = 12000.0
SHALLOW_WATER_TABLE_M: float = 1.8
EROSION_LS_ALERT_THRESHOLD: float = 1.2
WETLAND_DEEP_COVER_PCT: float = 45.0
WETLAND_DEEP_JRC_PCT: float = 40.0


def _lc_lookup(lc: Dict[str, float], label_key: str, alt_key: str) -> float:
    return float(lc.get(label_key, lc.get(alt_key, 0.0)))


@dataclass(frozen=True)
class LandCoverMetrics:
    """Objeto de valor inmutable para coberturas ESA WorldCover 10m."""

    water_pct: float = 0.0
    wetland_pct: float = 0.0
    urban_pct: float = 0.0
    tree_pct: float = 0.0
    bare_pct: float = 0.0
    snow_pct: float = 0.0

    @classmethod
    def from_breakdown(cls, lc: Optional[Dict[str, float]]) -> "LandCoverMetrics":
        data = lc or {}
        return cls(
            water_pct=_lc_lookup(data, "Cuerpo de Agua Permanente", "agua_permanente_pct"),
            wetland_pct=_lc_lookup(data, "Humedal / Bañado", "humedal_palustre_pct"),
            urban_pct=_lc_lookup(data, "Área Urbana / Edificada", "urbano_edificado_pct"),
            tree_pct=_lc_lookup(data, "Bosque / Arbolado", "bosque_arboreo_pct"),
            bare_pct=_lc_lookup(data, "Suelo Desnudo / Roca / Arena", "suelo_desnudo_roca_pct"),
            snow_pct=_lc_lookup(data, "Nieve / Hielo", "nieve_hielo_pct"),
        )
