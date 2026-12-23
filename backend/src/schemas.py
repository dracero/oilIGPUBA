from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    lat: float = Field(..., description="Latitud en grados decimales (ej: -38.3450)")
    lon: float = Field(..., description="Longitud en grados decimales (ej: -68.7850)")
    site_name: Optional[str] = Field(
        default="Emplazamiento Oil & Gas",
        description="Identificación del sitio, pad, traza de ducto o facilidad",
    )
    area_ha: Optional[float] = Field(
        default=25.0,
        description="Superficie aproximada del área de estudio en hectáreas",
    )
    facility_type: str = Field(
        default="well_pad",
        description="Tipo de obra: well_pad | pipeline | access_road | surface_facility",
    )


class PresetLocation(BaseModel):
    id: str
    name: str
    basin: str
    province: str
    lat: float
    lon: float
    description: str
    badge: str
    typology: str
    default_facility_type: str = "well_pad"


class TileLayerInfo(BaseModel):
    name: str
    collection: str
    title: str
    tile_url: str
    attribution: str
    colormap: Optional[str] = None


class ContourLine(BaseModel):
    elevation_m: float = Field(..., description="Cota de la curva de nivel en msnm")
    is_major: bool = Field(default=False, description="Indica si es curva maestra")
    polylines: List[List[List[float]]] = Field(..., description="Polilíneas [[lat, lon], ...]")


class FlowVector(BaseModel):
    lat: float
    lon: float
    target_lat: float
    target_lon: float
    azimuth_deg: float
    slope_pct: float
    flow_accumulation: int
    is_drainage_channel: bool = False


class ProfilePoint(BaseModel):
    distance_m: float
    lat: float
    lon: float
    elevation_m: float
    water_table_msnm: float
    water_table_depth_m: float
    slope_local_pct: float
    zone_id: str


class ElevationProfile(BaseModel):
    profile_id: str
    title: str
    total_distance_m: float
    min_elevation_m: float
    max_elevation_m: float
    relief_delta_m: float
    avg_slope_pct: float
    max_slope_pct: float
    points: List[ProfilePoint]


class TerrainZoneStat(BaseModel):
    zone_id: str
    zone_name: str
    percentage: float
    area_ha: float
    mean_elevation_m: float
    color_hex: str
    engineering_use: str


class GeomorphologyMetrics(BaseModel):
    region_geomorphology: str
    geotechnical_substrate: str
    drainage_network_type: str
    slope_pct: float
    max_slope_pct: float
    min_elevation_m: float
    max_elevation_m: float
    relief_amplitude_m: float
    contour_interval_m: float
    twi_value: float
    twi_label: str
    tpi_value_m: float
    tpi_label: str
    tri_rugosity_m: float
    aspect_deg: float
    aspect_cardinal: str
    ls_erosion_factor: float
    erosion_risk_label: str
    estimated_water_table_depth_m: float
    pad_footprint_m2: float = 14400.0
    estimated_cut_fill_m3: float = 0.0
    grading_complexity_label: str = "Bajo (<3.000 m³ · Nivelación liviana)"


class TopographicAnalysisData(BaseModel):
    grid_lats: List[float]
    grid_lons: List[float]
    elevation_grid: List[List[float]]
    zone_grid: List[List[str]]
    water_table_base_msnm: float
    geomorphology: GeomorphologyMetrics
    terrain_zones: List[TerrainZoneStat]
    contours: List[ContourLine]
    flow_vectors: List[FlowVector]
    elevation_profiles: List[ElevationProfile]
    geodesy: Dict[str, Any] = Field(
        default_factory=dict,
        description="Ficha geodésica oficial (POSGAR 2007, Gauss-Krüger, Geoide, UTM, WMM)",
    )


class NearbyWell(BaseModel):
    name: str
    operator: str = "Sin dato"
    basin: str = "Sin dato"
    field_name: str = "Sin dato"
    depth_m: Optional[float] = None
    well_type: str = "Sin dato"
    status: str = "Sin dato"
    resource_type: str = "Sin dato"
    distance_km: float
    lat: float
    lon: float


class ConcessionArea(BaseModel):
    name: str
    operator: str = "Sin dato"
    status: str = "Sin dato"
    basin: str = "Sin dato"


class PublicEnergyContext(BaseModel):
    source_status: str
    source_label: str
    official_basin: str
    source_rock: str = "Sin perfil regional"
    typical_resource: str = "Sin clasificar"
    target_formations: List[str] = Field(default_factory=list)
    nearby_wells_count: int = 0
    nearest_well_km: Optional[float] = None
    nearby_wells: List[NearbyWell] = Field(default_factory=list)
    concessions: List[ConcessionArea] = Field(default_factory=list)
    portal_url: str = "https://datos.energia.gob.ar"
    visor_url: str = "https://sig.energia.gob.ar/visor/visorsig.php"


class GeologicalAlterationIndices(BaseModel):
    spectral_validity: str
    validity_note: str
    clay_alteration_b11_b12: float
    clay_label: str
    iron_oxide_b04_b02: float
    iron_oxide_label: str
    ferrous_mineral_b11_b08: float
    ferrous_label: str
    ndre_vegetation_stress: float
    vegetation_stress_label: str
    structural_coherence: float
    structural_label: str


class SarSeepObservation(BaseModel):
    date: str
    item_id: str
    vv_db: float
    is_dark_spot: bool


class OffshoreSarSeepScreening(BaseModel):
    applicable: bool
    candidate_level: str
    candidate_label: str
    scenes_analyzed: int = 0
    dark_spot_count: int = 0
    recurrence_pct: float = 0.0
    mean_vv_db: Optional[float] = None
    min_vv_db: Optional[float] = None
    summary: str
    observations: List[SarSeepObservation] = Field(default_factory=list)


class ExplorationScreeningData(BaseModel):
    disclaimer: str
    screening_level: str
    screening_label: str
    public_energy: PublicEnergyContext
    geological_indices: GeologicalAlterationIndices
    offshore_sar: OffshoreSarSeepScreening


class GeospatialState(BaseModel):
    site_name: str
    facility_type: str = "well_pad"
    hydrocarbon_basin: str = "Sin cuenca asignada"
    lat: float
    lon: float
    area_ha: float = 25.0
    bbox: List[float]
    location_label: str = "Ubicación Satelital"
    environment_type: str = "terreno_continental"
    environment_label: str = "Terreno Continental"
    water_body_type: str = "ninguno"
    water_distance_m: Optional[float] = None
    coast_detected: bool = False
    river_detected: bool = False
    urban_detected: bool = False
    elevation_m: float
    slope_deg: float
    slope_pct: float = 0.1
    relative_depression_score: float  # 0.0 (alto/bien drenado) a 1.0 (depresión/agua)
    jrc_occurrence_pct: float  # 0 a 100%
    jrc_max_extent: bool
    jrc_seasonality: str
    sar_backscatter_db: float
    sentinel2_ndwi: float
    sentinel2_mndwi: float = 0.0
    sentinel2_ndvi: float = 0.0
    sentinel2_ndbi: float = 0.0
    sentinel2_swir_ratio: float = 1.0
    satellite_scene_date: Optional[str] = None
    land_cover_breakdown: Dict[str, float] = Field(default_factory=dict)
    water_mask_grid: List[List[int]] = Field(default_factory=list)
    data_source_mode: str = "planetary_computer_real"
    stac_items_found: Dict[str, str]
    tile_layers: List[TileLayerInfo]
    topography: TopographicAnalysisData
    exploration: Optional[ExplorationScreeningData] = None


class GeoHazardProfile(BaseModel):
    riesgo_geohidrologico_prob: float = Field(
        ..., description="Probabilidad Gemini Decision de amenaza geohidrológica/aluvional crítica"
    )
    severidad_geotecnica_score: int = Field(
        ..., description="Score 0 a 3 de severidad geotécnica/hídrica"
    )
    severidad_geotecnica_label: str
    amenaza_dominante: str
    amenaza_dominante_label: str
    amenaza_probabilities: Dict[str, float]
    confidence: float
    resumen_geohidrologico: str
    hidrografia_detectada: str = "Sin cursos ni espejos superficiales cercanos"


class OilGasVerdict(BaseModel):
    aptitud_emplazamiento: str
    aptitud_emplazamiento_label: str
    aptitud_probabilities: Dict[str, float]
    clase_constructibilidad: str = "clase_A_optima"
    clase_constructibilidad_label: str = "Clase A (Óptima · Explanación estándar)"
    restriccion_dominante: str = "sin_restriccion_critica"
    restriccion_dominante_label: str = "Sin restricciones críticas"
    indice_viabilidad_hse: int = 80
    viabilidad_logistica_score: int  # 0 a 2
    viabilidad_logistica_label: str
    requiere_obras_civiles: bool
    requiere_obras_civiles_prob: float
    requiere_estudio_hse: bool
    requiere_estudio_hse_prob: float
    score_constructibilidad: int  # 0 a 100
    color_semaforo: str  # "verde", "amarillo", "rojo"
    dictamen_ejecutivo: str
    recomendaciones_ingenieria: List[str]
    infraestructuras_viables: List[str]
    alertas_hse: List[str]


class AgentExecutionTrace(BaseModel):
    agent_id: str
    agent_name: str
    status: str
    duration_ms: float
    highlights: Dict[str, Any]


class MultiAgentAnalysisResult(BaseModel):
    request: AnalyzeRequest
    geospatial: GeospatialState
    geohazard: GeoHazardProfile
    verdict: OilGasVerdict
    traces: List[AgentExecutionTrace]
    execution_time_total_ms: float
