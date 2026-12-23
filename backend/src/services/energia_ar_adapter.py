import asyncio
import logging
import math
import re
import time
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import httpx

from ..config import (
    ENERGIA_WFS_BASINS_LAYER,
    ENERGIA_WFS_CONCESSIONS_LAYER,
    ENERGIA_WFS_TIMEOUT_SEC,
    ENERGIA_WFS_URL,
    ENERGIA_WFS_WELLS_LAYER,
)
from .hydro_analyzer import haversine_local_m

logger = logging.getLogger(__name__)

PORTAL_URL = "https://datos.energia.gob.ar"
VISOR_URL = "https://sig.energia.gob.ar/visor/visorsig.php"
_CAPABILITIES_TTL_SEC = 3600.0

ARGENTINA_BASIN_PROFILES: Dict[str, Dict[str, Any]] = {
    "Cuenca Neuquina (Vaca Muerta)": {
        "source_rock": "Fm. Vaca Muerta y Fm. Los Molles (shale marino)",
        "typical_resource": "No convencional (Shale/Tight) + Convencional",
        "target_formations": ["Vaca Muerta", "Los Molles", "Quintuco", "Sierras Blancas", "Lajas"],
    },
    "Cuenca del Golfo San Jorge": {
        "source_rock": "Fm. Pozo D-129 (lacustre)",
        "typical_resource": "Convencional maduro (petróleo pesado/medio) + gas",
        "target_formations": ["Bajo Barreal", "Comodoro Rivadavia", "Mina El Carmen", "Pozo D-129"],
    },
    "Cuenca Austral / Magallanes": {
        "source_rock": "Fm. Palermo Aike / Inoceramus Inferior",
        "typical_resource": "Gas/condensado convencional, offshore y Shale (Palermo Aike)",
        "target_formations": ["Springhill", "Magallanes", "Palermo Aike"],
    },
    "Cuenca Cuyana": {
        "source_rock": "Fm. Cacheuta (lacustre triásico)",
        "typical_resource": "Convencional (crudo parafínico)",
        "target_formations": ["Barrancas", "Río Blanco", "Potrerillos", "Cacheuta"],
    },
    "Cuenca del Noroeste (NOA)": {
        "source_rock": "Fm. Los Monos (devónico marino)",
        "typical_resource": "Gas/condensado de faja plegada y corrida",
        "target_formations": ["Huamampampa", "Icla", "Santa Rosa", "Los Monos"],
    },
    "Cuenca de Cañadón Asfalto": {
        "source_rock": "Fm. Cañadón Asfalto (lacustre jurásico)",
        "typical_resource": "Exploratoria / Frontera continental",
        "target_formations": ["Cañadón Asfalto", "Los Adobes", "Cerro Barcino"],
    },
    "Plataforma Continental / Offshore Argentino": {
        "source_rock": "Margen pasivo Atlántico Sur (Aptiano-Barremiano / Malvinas)",
        "typical_resource": "Exploración offshore (frontera marina / aguas profundas)",
        "target_formations": ["Secuencias Cretácico Inferior", "Areniscas Terciarias"],
    },
}

DEFAULT_BASIN_PROFILE: Dict[str, Any] = {
    "source_rock": "Sin perfil de cuenca productiva argentina asignado",
    "typical_resource": "Fuera de cuenca productiva principal / internacional",
    "target_formations": [],
}


def get_basin_profile(basin_name: str) -> Dict[str, Any]:
    return ARGENTINA_BASIN_PROFILES.get(basin_name, DEFAULT_BASIN_PROFILE)


def _is_within_argentina(lat: float, lon: float) -> bool:
    return -56.5 <= lat <= -21.0 and -74.0 <= lon <= -52.0


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def _pick_attr(props: Dict[str, Any], candidates: Tuple[str, ...], default: str = "Sin dato") -> str:
    lower_map = {str(k).lower(): v for k, v in props.items()}
    for key in candidates:
        val = lower_map.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return default


def _parse_float(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    s = str(raw).strip().replace(",", ".")
    if not s:
        return None
    try:
        val = float(s)
        return round(val, 1) if math.isfinite(val) and val > 0 else None
    except ValueError:
        return None


def _normalize_lon_lat(a: float, b: float) -> Optional[Tuple[float, float]]:
    if -58.0 <= b <= -20.0 and -76.0 <= a <= -50.0:
        return a, b  # (lon, lat)
    if -58.0 <= a <= -20.0 and -76.0 <= b <= -50.0:
        return b, a  # (lat, lon) -> (lon, lat)
    return None


def _bbox_for_radius_km(lat: float, lon: float, radius_km: float) -> Tuple[float, float, float, float]:
    d_lat = radius_km / 111.32
    d_lon = radius_km / (111.32 * max(0.2, math.cos(math.radians(lat))))
    return (
        round(lon - d_lon, 5),
        round(lat - d_lat, 5),
        round(lon + d_lon, 5),
        round(lat + d_lat, 5),
    )


def _match_capabilities_layers(xml_text: str) -> Dict[str, Optional[str]]:
    names: List[str] = []
    root = ET.fromstring(xml_text)
    for elem in root.iter():
        if _local_tag(elem.tag) == "FeatureType":
            for child in elem:
                if _local_tag(child.tag) == "Name" and child.text:
                    names.append(child.text.strip())

    def _find(patterns: Tuple[str, ...]) -> Optional[str]:
        for pat in patterns:
            for nm in names:
                if re.search(pat, nm, re.IGNORECASE):
                    return nm
        return None

    return {
        "wells": _find((r"pozos?_hidrocarb", r"\bpozos?\b", r"pozo")),
        "concessions": _find((r"concesion", r"permiso.*explor", r"areas?_hidrocarb", r"yacimient")),
        "basins": _find((r"cuencas?_sediment", r"\bcuencas?\b")),
    }


def _parse_wfs_geojson(payload: Dict[str, Any]) -> List[Tuple[Dict[str, Any], Optional[Tuple[float, float]]]]:
    out: List[Tuple[Dict[str, Any], Optional[Tuple[float, float]]]] = []
    for feat in payload.get("features") or []:
        props = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates")
        pt: Optional[Tuple[float, float]] = None
        if gtype == "Point" and isinstance(coords, list) and len(coords) >= 2:
            pt = _normalize_lon_lat(float(coords[0]), float(coords[1]))
        elif gtype == "MultiPoint" and isinstance(coords, list) and coords and len(coords[0]) >= 2:
            pt = _normalize_lon_lat(float(coords[0][0]), float(coords[0][1]))
        out.append((props, pt))
    return out


def _parse_wfs_gml(xml_text: str) -> List[Tuple[Dict[str, Any], Optional[Tuple[float, float]]]]:
    out: List[Tuple[Dict[str, Any], Optional[Tuple[float, float]]]] = []
    root = ET.fromstring(xml_text)
    for member in root.iter():
        if _local_tag(member.tag) not in ("featureMember", "member"):
            continue
        for feat_el in member:
            props: Dict[str, Any] = {}
            pt: Optional[Tuple[float, float]] = None
            for child in feat_el.iter():
                tag = _local_tag(child.tag)
                if tag in ("pos", "coordinates") and child.text and pt is None:
                    nums = re.split(r"[\s,]+", child.text.strip())
                    if len(nums) >= 2:
                        try:
                            pt = _normalize_lon_lat(float(nums[0]), float(nums[1]))
                        except ValueError:
                            pass
                elif len(list(child)) == 0 and child.text and child.text.strip():
                    props.setdefault(tag, child.text.strip())
            if props or pt is not None:
                out.append((props, pt))
    return out


class EnergiaArgentinaWfsAdapter:
    """
    Adapter OGC WFS para la Secretaría de Energía de la República Argentina.
    Consulta pozos históricos, concesiones/permisos y cuencas oficiales con caché de
    GetCapabilities y degradación elegante si el servicio estatal no responde.
    """

    def __init__(
        self,
        wfs_url: str = ENERGIA_WFS_URL,
        timeout_sec: float = ENERGIA_WFS_TIMEOUT_SEC,
        wells_layer: str = ENERGIA_WFS_WELLS_LAYER,
        concessions_layer: str = ENERGIA_WFS_CONCESSIONS_LAYER,
        basins_layer: str = ENERGIA_WFS_BASINS_LAYER,
    ):
        self.wfs_url = wfs_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self._override_layers = {
            "wells": wells_layer or None,
            "concessions": concessions_layer or None,
            "basins": basins_layer or None,
        }
        self._cached_layers: Dict[str, Optional[str]] = {}
        self._cache_ts: float = 0.0

    def _has_all_overrides(self) -> bool:
        return all(self._override_layers.values())

    async def _discover_layers(self, client: httpx.AsyncClient) -> Dict[str, Optional[str]]:
        if self._has_all_overrides():
            return dict(self._override_layers)

        now = time.monotonic()
        if self._cached_layers and (now - self._cache_ts) < _CAPABILITIES_TTL_SEC:
            return dict(self._cached_layers)

        discovered: Dict[str, Optional[str]] = {"wells": None, "concessions": None, "basins": None}
        params = {
            "service": "WFS",
            "version": "1.1.0",
            "request": "GetCapabilities",
        }
        resp = await client.get(self.wfs_url, params=params, timeout=self.timeout_sec)
        resp.raise_for_status()
        parsed = _match_capabilities_layers(resp.text)
        for key in ("wells", "concessions", "basins"):
            discovered[key] = self._override_layers[key] or parsed.get(key)

        self._cached_layers = discovered
        self._cache_ts = now
        return dict(discovered)

    async def _fetch_features(
        self,
        client: httpx.AsyncClient,
        layer_name: str,
        bbox: Tuple[float, float, float, float],
        max_features: int,
    ) -> List[Tuple[Dict[str, Any], Optional[Tuple[float, float]]]]:
        bbox_str = f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]},EPSG:4326"
        params = {
            "service": "WFS",
            "version": "1.1.0",
            "request": "GetFeature",
            "typeName": layer_name,
            "outputFormat": "application/json",
            "srsName": "EPSG:4326",
            "maxFeatures": str(max_features),
            "bbox": bbox_str,
        }
        resp = await client.get(self.wfs_url, params=params, timeout=self.timeout_sec)
        if resp.status_code == 200:
            ct = (resp.headers.get("content-type") or "").lower()
            txt = resp.text.lstrip()
            if "json" in ct or txt.startswith("{"):
                return _parse_wfs_geojson(resp.json())
            if txt.startswith("<"):
                return _parse_wfs_gml(resp.text)

        # Fallback sin outputFormat JSON (GML estándar WFS 1.1.0)
        gml_params = dict(params)
        gml_params.pop("outputFormat", None)
        resp_gml = await client.get(self.wfs_url, params=gml_params, timeout=self.timeout_sec)
        resp_gml.raise_for_status()
        return _parse_wfs_gml(resp_gml.text)

    @staticmethod
    def _normalize_wells(
        items: List[Tuple[Dict[str, Any], Optional[Tuple[float, float]]]],
        lat: float,
        lon: float,
        fallback_basin: str,
    ) -> List[Dict[str, Any]]:
        wells: List[Dict[str, Any]] = []
        for props, pt in items:
            if pt is None:
                continue
            w_lon, w_lat = pt
            dist_km = round(haversine_local_m(lat, lon, w_lat, w_lon) / 1000.0, 2)
            wells.append({
                "name": _pick_attr(props, ("sigla", "nombre", "pozo", "idpozo", "id_pozo"), "Pozo S/N"),
                "operator": _pick_attr(props, ("empresa", "operador", "operadora", "cia"), "Sin dato"),
                "basin": _pick_attr(props, ("cuenca",), fallback_basin),
                "field_name": _pick_attr(props, ("yacimiento", "area", "areayacimiento", "areapermisoconcesion"), "Sin dato"),
                "depth_m": _parse_float(
                    _pick_attr(props, ("profundidad", "prof_final", "proffinal", "profundidad_total", "prof_m"), "")
                ),
                "well_type": _pick_attr(props, ("tipo_pozo", "tipopozo", "clasificacion", "tipo"), "Sin dato"),
                "status": _pick_attr(props, ("tipo_estado", "estado", "tipoestado"), "Sin dato"),
                "resource_type": _pick_attr(props, ("tipo_de_recurso", "tipo_recurso", "tiporecurso", "recurso"), "Sin dato"),
                "distance_km": dist_km,
                "lat": round(w_lat, 5),
                "lon": round(w_lon, 5),
            })
        wells.sort(key=lambda w: w["distance_km"])
        return wells[:12]

    @staticmethod
    def _normalize_concessions(
        items: List[Tuple[Dict[str, Any], Optional[Tuple[float, float]]]],
        fallback_basin: str,
    ) -> List[Dict[str, Any]]:
        seen = set()
        concessions: List[Dict[str, Any]] = []
        for props, _pt in items:
            name = _pick_attr(props, ("area", "nombre", "concesion", "areapermisoconcesion", "permiso"), "")
            if not name or name in seen:
                continue
            seen.add(name)
            concessions.append({
                "name": name,
                "operator": _pick_attr(props, ("empresa", "operador", "operadora", "titular"), "Sin dato"),
                "status": _pick_attr(props, ("estado", "tipo_area", "clasificacion", "tipo"), "Vigente / Oficial"),
                "basin": _pick_attr(props, ("cuenca",), fallback_basin),
            })
        return concessions[:6]

    def _base_result(self, status: str, label: str, basin_name: str) -> Dict[str, Any]:
        profile = get_basin_profile(basin_name)
        return {
            "source_status": status,
            "source_label": label,
            "official_basin": basin_name,
            "source_rock": profile["source_rock"],
            "typical_resource": profile["typical_resource"],
            "target_formations": list(profile["target_formations"]),
            "nearby_wells_count": 0,
            "nearest_well_km": None,
            "nearby_wells": [],
            "concessions": [],
            "portal_url": PORTAL_URL,
            "visor_url": VISOR_URL,
        }

    async def query_nearby_context(
        self,
        client: httpx.AsyncClient,
        lat: float,
        lon: float,
        basin_name: str,
        radius_km: float = 15.0,
    ) -> Dict[str, Any]:
        if not _is_within_argentina(lat, lon):
            return self._base_result(
                "outside_argentina",
                "Fuera de cobertura de la Secretaría de Energía de Argentina",
                basin_name,
            )

        try:
            layers = await self._discover_layers(client)
        except Exception as exc:
            logger.info(f"[EnergiaAR WFS] GetCapabilities no disponible: {type(exc).__name__}")
            return self._base_result(
                "wfs_unavailable",
                "WFS Secretaría de Energía temporalmente inaccesible (perfil de cuenca local activo)",
                basin_name,
            )

        wells_layer = layers.get("wells")
        conc_layer = layers.get("concessions")
        basins_layer = layers.get("basins")
        if not any((wells_layer, conc_layer, basins_layer)):
            return self._base_result(
                "wfs_unavailable",
                "Sin capas de hidrocarburos descubiertas en WFS (perfil de cuenca local activo)",
                basin_name,
            )

        tasks: Dict[str, Any] = {}
        if wells_layer:
            tasks["wells"] = self._fetch_features(
                client, wells_layer, _bbox_for_radius_km(lat, lon, radius_km), 25
            )
        if conc_layer:
            tasks["concessions"] = self._fetch_features(
                client, conc_layer, _bbox_for_radius_km(lat, lon, 2.0), 8
            )
        if basins_layer:
            tasks["basins"] = self._fetch_features(
                client, basins_layer, _bbox_for_radius_km(lat, lon, 1.0), 3
            )

        keys = list(tasks.keys())
        results = await asyncio.gather(*[tasks[k] for k in keys], return_exceptions=True)
        fetched: Dict[str, List[Tuple[Dict[str, Any], Optional[Tuple[float, float]]]]] = {}
        any_ok = False
        for k, res in zip(keys, results):
            if isinstance(res, Exception):
                logger.info(f"[EnergiaAR WFS] Capa '{k}' falló: {type(res).__name__}")
                fetched[k] = []
            else:
                any_ok = True
                fetched[k] = res

        if not any_ok:
            return self._base_result(
                "wfs_unavailable",
                "Consulta WFS sin respuesta (perfil de cuenca local activo)",
                basin_name,
            )

        official_basin = basin_name
        if fetched.get("basins"):
            b_props = fetched["basins"][0][0]
            official_basin = _pick_attr(b_props, ("cuenca", "nombre", "descripcion"), basin_name)

        wells = self._normalize_wells(fetched.get("wells", []), lat, lon, official_basin)
        concessions = self._normalize_concessions(fetched.get("concessions", []), official_basin)
        result = self._base_result(
            "online_wfs",
            "Secretaría de Energía AR (WFS en vivo)",
            official_basin,
        )
        result["nearby_wells"] = wells
        result["nearby_wells_count"] = len(wells)
        result["nearest_well_km"] = wells[0]["distance_km"] if wells else None
        result["concessions"] = concessions
        return result


energia_ar_adapter = EnergiaArgentinaWfsAdapter()
