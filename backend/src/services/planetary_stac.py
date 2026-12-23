import asyncio
import logging
import math
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from ..config import PLANETARY_DATA_URL, PLANETARY_STAC_URL
from ..schemas import TileLayerInfo
from .energia_ar_adapter import energia_ar_adapter
from .geodesy_engine import detect_hydrocarbon_basin
from .hydro_analyzer import (
    analyze_hydro_and_environment,
    extract_water_components,
    grid_coords,
    haversine_local_m,
)
from .raster_adapter import TiTilerRasterAdapter, fill_dem_grid_17x17, parse_npy_grid

logger = logging.getLogger(__name__)
raster_adapter = TiTilerRasterAdapter(PLANETARY_DATA_URL)

WORLDCOVER_LABELS = {
    10: "Bosque / Arbolado",
    20: "Arbustal / Matorral",
    30: "Pastizal Natural",
    40: "Cultivo Agrícola",
    50: "Área Urbana / Edificada",
    60: "Suelo Desnudo / Roca / Arena",
    70: "Nieve / Hielo",
    80: "Cuerpo de Agua Permanente",
    90: "Humedal / Bañado",
    95: "Manglares",
    100: "Musgo / Líquenes",
}


def get_bbox(lat: float, lon: float, buffer_km: float = 1.0) -> List[float]:
    """Calcula bounding box [min_lon, min_lat, max_lon, max_lat] para un radio dado en km."""
    deg_lat = buffer_km / 111.0
    deg_lon = buffer_km / (111.0 * max(0.1, math.cos(math.radians(lat))))
    return [
        round(lon - deg_lon, 5),
        round(lat - deg_lat, 5),
        round(lon + deg_lon, 5),
        round(lat + deg_lat, 5),
    ]


_haversine_local_m = haversine_local_m


_parse_npy_grid = parse_npy_grid


async def _search_stac_items(
    client: httpx.AsyncClient,
    collection: str,
    bbox: List[float],
    limit: int = 4,
    extra_body: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Consulta STAC search para una colección y bounding box."""
    body: Dict[str, Any] = {
        "collections": [collection],
        "bbox": bbox,
        "limit": limit,
    }
    if extra_body:
        body.update(extra_body)
    try:
        res = await client.post(f"{PLANETARY_STAC_URL}/search", json=body)
        if res.status_code == 200:
            return res.json().get("features", [])
    except Exception as exc:
        logger.debug(f"STAC search warning ({collection}): {exc}")
    return []


def _select_latest_worldcover_features(features: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Conserva únicamente los tiles del año más reciente de ESA WorldCover evitando mezclar 2020/2021."""
    if not features:
        return []
    has_2021 = any("2021" in f.get("id", "") for f in features)
    filtered = [f for f in features if ("2021" in f.get("id", "")) == has_2021] if has_2021 else features
    seen_ids = set()
    unique: List[Dict[str, Any]] = []
    for f in filtered:
        fid = f.get("id", "")
        if fid and fid not in seen_ids:
            seen_ids.add(fid)
            unique.append(f)
    return unique[:4]


async def _fetch_merged_grid(
    client: httpx.AsyncClient,
    collection: str,
    features: List[Dict[str, Any]],
    asset: str,
    bbox: List[float],
    size_n: int,
    valid_fn: Callable[[float, int], bool],
) -> Tuple[List[List[Optional[float]]], List[List[bool]]]:
    """Delega la descarga y fusión multi-tile `.npy` a `TiTilerRasterAdapter`."""
    return await raster_adapter.fetch_merged_grid(
        client, collection, features, asset, bbox, size_n, valid_fn
    )


async def _fetch_worldcover_histogram(
    client: httpx.AsyncClient,
    wc_features: List[Dict[str, Any]],
    bbox: List[float],
) -> Dict[str, Any]:
    """Obtiene el conteo real de píxeles a 10m por categoría de ESA WorldCover en la parcela."""
    if not wc_features:
        return {"breakdown": {}, "raw_counts": {}, "total_pixels": 0, "masked_pixels": 0}

    poly = {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [bbox[0], bbox[1]],
                [bbox[2], bbox[1]],
                [bbox[2], bbox[3]],
                [bbox[0], bbox[3]],
                [bbox[0], bbox[1]],
            ]],
        },
        "properties": {},
    }

    urls = [
        f"{PLANETARY_DATA_URL}/item/statistics?collection=esa-worldcover&item={f['id']}&assets=map&categorical=true"
        for f in wc_features[:4]
    ]
    resps = await asyncio.gather(
        *[client.post(u, json=poly) for u in urls],
        return_exceptions=True,
    )

    raw_counts: Dict[int, int] = {}
    masked_total = 0
    for resp in resps:
        if isinstance(resp, Exception) or resp.status_code != 200:
            continue
        try:
            stats = resp.json().get("properties", {}).get("statistics", {})
            band = stats.get("map_b1") or next(iter(stats.values()), {})
            hist = band.get("histogram", [[], []])
            counts, values = hist[0], hist[1]
            for cnt, val in zip(counts, values):
                code = int(round(float(val)))
                if code > 0:
                    raw_counts[code] = raw_counts.get(code, 0) + int(cnt)
            masked_total += int(band.get("masked_pixels", 0))
        except Exception:
            continue

    total_valid = sum(raw_counts.values())
    if total_valid <= 0:
        return {"breakdown": {}, "raw_counts": {}, "total_pixels": 0, "masked_pixels": masked_total}

    breakdown: Dict[str, float] = {}
    for code, cnt in sorted(raw_counts.items(), key=lambda kv: kv[1], reverse=True):
        label = WORLDCOVER_LABELS.get(code, f"Clase {code}")
        breakdown[label] = round((cnt / total_valid) * 100.0, 1)

    return {
        "breakdown": breakdown,
        "raw_counts": raw_counts,
        "total_pixels": total_valid,
        "masked_pixels": masked_total,
    }


async def _fetch_point_values(
    client: httpx.AsyncClient,
    collection: str,
    features: List[Dict[str, Any]],
    assets: List[str],
    lon: float,
    lat: float,
) -> Optional[List[float]]:
    """Consulta el valor puntual exacto del píxel sobre un ítem de Planetary Computer."""
    if not features:
        return None
    asset_qs = "&".join(f"assets={a}" for a in assets)
    for f in features[:3]:
        url = f"{PLANETARY_DATA_URL}/item/point/{lon},{lat}?collection={collection}&item={f['id']}&{asset_qs}"
        try:
            res = await client.get(url)
            if res.status_code == 200:
                vals = res.json().get("values")
                if vals and len(vals) == len(assets):
                    return [float(v) for v in vals]
        except Exception:
            continue
    return None


async def _fetch_sentinel2_metrics(
    client: httpx.AsyncClient,
    lat: float,
    lon: float,
    bbox: List[float],
) -> Dict[str, Any]:
    """Consulta la escena Sentinel-2 L2A más reciente con baja nubosidad y calcula NDVI/NDWI/MNDWI reales."""
    feats = await _search_stac_items(
        client,
        "sentinel-2-l2a",
        bbox,
        limit=3,
        extra_body={
            "sortby": [{"field": "properties.datetime", "direction": "desc"}],
            "query": {"eo:cloud_cover": {"lt": 30}},
        },
    )
    if not feats:
        feats = await _search_stac_items(
            client,
            "sentinel-2-l2a",
            bbox,
            limit=2,
            extra_body={
                "sortby": [{"field": "properties.datetime", "direction": "desc"}],
                "query": {"eo:cloud_cover": {"lt": 75}},
            },
        )
    if not feats:
        return {
            "item_id": None,
            "date": None,
            "ndvi": 0.0,
            "ndwi": -0.25,
            "mndwi": -0.35,
            "ndbi": 0.0,
            "swir_ratio": 1.0,
            "iron_oxide_ratio": 1.0,
            "ferrous_ratio": 1.0,
            "ndre": 0.0,
            "is_bright_snow_or_cloud": False,
            "optical_water_signal": False,
        }

    feat = feats[0]
    fid = feat["id"]
    scene_date = (feat.get("properties", {}).get("datetime") or "")[:10] or None
    baseline_str = str(feat.get("properties", {}).get("s2:processing_baseline", "04.00"))
    try:
        baseline_num = float(baseline_str)
    except ValueError:
        baseline_num = 4.0

    vals = await _fetch_point_values(
        client, "sentinel-2-l2a", [feat], ["B02", "B03", "B04", "B05", "B08", "B11", "B12"], lon, lat
    )
    if not vals or len(vals) < 7 or all(v <= 0 or math.isnan(v) for v in vals):
        return {
            "item_id": fid,
            "date": scene_date,
            "ndvi": 0.0,
            "ndwi": -0.25,
            "mndwi": -0.35,
            "ndbi": 0.0,
            "swir_ratio": 1.0,
            "iron_oxide_ratio": 1.0,
            "ferrous_ratio": 1.0,
            "ndre": 0.0,
            "is_bright_snow_or_cloud": False,
            "optical_water_signal": False,
        }

    offset = 1000.0 if (baseline_num >= 4.0 and max(vals) > 1000.0 and min(vals) >= 700.0) else 0.0
    b2, b3, b4, b5, b8, b11, b12 = [max(1.0, v - offset) for v in vals]
    ndvi = round(max(-1.0, min(1.0, (b8 - b4) / (b8 + b4))), 3)
    ndwi = round(max(-1.0, min(1.0, (b3 - b8) / (b3 + b8))), 3)
    mndwi = round(max(-1.0, min(1.0, (b3 - b11) / (b3 + b11))), 3)
    ndbi = round(max(-1.0, min(1.0, (b11 - b8) / (b11 + b8))), 3)
    swir_ratio = round(max(0.2, min(5.0, b11 / max(1.0, b12))), 3)
    iron_oxide_ratio = round(max(0.1, min(6.0, b4 / max(1.0, b2))), 3)
    ferrous_ratio = round(max(0.1, min(6.0, b11 / max(1.0, b8))), 3)
    ndre = round(max(-1.0, min(1.0, (b8 - b5) / max(1.0, b8 + b5))), 3)
    # Nieve, glaciares y nubes comparten (B03-B11)/(B03+B11) alto (NDSI == MNDWI),
    # pero presentan reflectancia alta en verde (B03) y NIR (B08), a diferencia del agua líquida.
    is_bright_snow_or_cloud = bool((b3 >= 2200.0 or b8 >= 1600.0) and mndwi >= 0.15)
    optical_water_signal = bool(
        (not is_bright_snow_or_cloud)
        and mndwi >= 0.28
        and ndwi >= 0.0
        and b3 < 2200.0
        and b8 < 1600.0
    )
    return {
        "item_id": fid,
        "date": scene_date,
        "ndvi": ndvi,
        "ndwi": ndwi,
        "mndwi": mndwi,
        "ndbi": ndbi,
        "swir_ratio": swir_ratio,
        "iron_oxide_ratio": iron_oxide_ratio,
        "ferrous_ratio": ferrous_ratio,
        "ndre": ndre,
        "is_bright_snow_or_cloud": is_bright_snow_or_cloud,
        "optical_water_signal": optical_water_signal,
    }


async def _fetch_sentinel1_metrics(
    client: httpx.AsyncClient,
    lat: float,
    lon: float,
    bbox: List[float],
) -> Dict[str, Any]:
    """Consulta retrodispersión radar SAR multi-temporal de Sentinel-1 RTC (polarización VV en dB)."""
    feats = await _search_stac_items(
        client,
        "sentinel-1-rtc",
        bbox,
        limit=10,
        extra_body={"sortby": [{"field": "properties.datetime", "direction": "desc"}]},
    )
    if not feats:
        return {"item_id": None, "sar_db": -12.0, "sar_series": []}

    unique_by_date: List[Dict[str, Any]] = []
    seen_dates = set()
    for feat in feats:
        dt = (feat.get("properties", {}).get("datetime") or "")[:10] or feat["id"]
        if dt in seen_dates:
            continue
        seen_dates.add(dt)
        unique_by_date.append(feat)
        if len(unique_by_date) >= 6:
            break

    series_results = await asyncio.gather(
        *[_fetch_point_values(client, "sentinel-1-rtc", [f], ["vv"], lon, lat) for f in unique_by_date],
        return_exceptions=True,
    )
    sar_series: List[Dict[str, Any]] = []
    for feat, vals in zip(unique_by_date, series_results):
        if isinstance(vals, Exception) or not vals or vals[0] <= 0 or math.isnan(vals[0]):
            continue
        dt = (feat.get("properties", {}).get("datetime") or "")[:10] or "s/f"
        vv_db = round(max(-32.0, min(5.0, 10.0 * math.log10(max(1e-6, vals[0])))), 1)
        sar_series.append({"date": dt, "item_id": feat["id"], "vv_db": vv_db})

    latest_id = sar_series[0]["item_id"] if sar_series else unique_by_date[0]["id"]
    latest_db = sar_series[0]["vv_db"] if sar_series else -12.0
    return {"item_id": latest_id, "sar_db": latest_db, "sar_series": sar_series}


async def _reverse_geocode_nominatim(
    client: httpx.AsyncClient,
    lat: float,
    lon: float,
) -> Dict[str, Any]:
    """Obtiene ubicación real administrativa/toponímica desde OpenStreetMap Nominatim."""
    url = f"https://nominatim.openstreetmap.org/reverse?format=jsonv2&lat={lat}&lon={lon}&zoom=14&addressdetails=1"
    try:
        res = await client.get(url, headers={"User-Agent": "petroIGPUBA-OilGas/1.0 (geospatial-prefeasibility)"}, timeout=2.2)
        if res.status_code != 200:
            return {}
        data = res.json()
        if "error" in data:
            return {"error": data["error"]}
        addr = data.get("address", {}) or {}
        parts: List[str] = []
        for k in ("suburb", "village", "town", "city", "municipality", "county", "state_district", "state", "country"):
            v = addr.get(k)
            if v and v not in parts:
                parts.append(v)
        label = ", ".join(parts[:3]) if parts else (data.get("display_name") or "").split(",")[0]
        return {
            "label": label or f"{lat:.4f}, {lon:.4f}",
            "category": data.get("category", ""),
            "type": data.get("type", ""),
            "name": data.get("name", ""),
            "country": addr.get("country", ""),
            "state": addr.get("state", ""),
            "county": addr.get("county") or addr.get("state_district") or "",
        }
    except Exception:
        return {}


_extract_water_components = extract_water_components
_grid_coords = grid_coords
_fill_dem_grid_17x17 = fill_dem_grid_17x17
_analyze_hydro_and_environment = analyze_hydro_and_environment


async def query_planetary_stac(
    lat: float,
    lon: float,
    area_ha: float = 100.0,
) -> Dict[str, Any]:
    """
    Extrae datos geoespaciales REALES de Microsoft Planetary Computer y Nominatim:
    - Copernicus DEM 30m (grilla altimétrica 17x17 real fusionada multi-tile)
    - JRC Global Surface Water (recurrencia histórica 35+ años + estacionalidad real)
    - ESA WorldCover 10m (cobertura real de suelo + detección de agua, costas, ríos, humedales, ciudades)
    - Sentinel-2 L2A (escena reciente: NDVI, NDWI, MNDWI reales)
    - Sentinel-1 RTC (radar SAR VV real en dB)
    - Nominatim (ubicación geográfica real sin coordenadas hardcodeadas)
    """
    half_side_km = max(0.85, min(2.5, math.sqrt(max(20.0, area_ha) / 100.0) * 0.85))
    ctx_side_km = max(3.8, half_side_km * 3.0)
    bbox = get_bbox(lat, lon, buffer_km=half_side_km)
    ctx_bbox = get_bbox(lat, lon, buffer_km=ctx_side_km)

    stac_items: Dict[str, str] = {}
    tile_layers: List[TileLayerInfo] = []

    limits = httpx.Limits(max_connections=24, max_keepalive_connections=12)
    async with httpx.AsyncClient(timeout=12.0, limits=limits) as client:
        # Fase 1: Búsqueda STAC concurrente + geocodificación inversa real + Sentinel-2/1 + Secretaría de Energía AR
        basin_name = detect_hydrocarbon_basin(lat, lon)
        dem_task = _search_stac_items(client, "cop-dem-glo-30", ctx_bbox, limit=4)
        jrc_task = _search_stac_items(client, "jrc-gsw", ctx_bbox, limit=4)
        wc_task = _search_stac_items(client, "esa-worldcover", ctx_bbox, limit=6)
        s2_task = _fetch_sentinel2_metrics(client, lat, lon, bbox)
        s1_task = _fetch_sentinel1_metrics(client, lat, lon, bbox)
        nom_task = _reverse_geocode_nominatim(client, lat, lon)
        energia_task = energia_ar_adapter.query_nearby_context(client, lat, lon, basin_name)

        dem_feats, jrc_feats, wc_raw_feats, s2_metrics, s1_metrics, nom_info, public_energy_raw = await asyncio.gather(
            dem_task, jrc_task, wc_task, s2_task, s1_task, nom_task, energia_task
        )
        wc_feats = _select_latest_worldcover_features(wc_raw_feats)

        if dem_feats:
            stac_items["cop-dem-glo-30"] = dem_feats[0]["id"]
        if jrc_feats:
            stac_items["jrc-gsw"] = jrc_feats[0]["id"]
        if wc_feats:
            stac_items["esa-worldcover"] = wc_feats[0]["id"]
        if s2_metrics.get("item_id"):
            stac_items["sentinel-2-l2a"] = str(s2_metrics["item_id"])
        if s1_metrics.get("item_id"):
            stac_items["sentinel-1-rtc"] = str(s1_metrics["item_id"])

        # Fase 2: Descarga concurrente de grillas NPY reales e histogramas a 10m
        p_dem_task = _fetch_merged_grid(
            client, "cop-dem-glo-30", dem_feats, "data", bbox, 17,
            lambda v, m: m > 0 and not math.isnan(v) and -500.0 <= v <= 9000.0,
        )
        c_dem_task = _fetch_merged_grid(
            client, "cop-dem-glo-30", dem_feats, "data", ctx_bbox, 17,
            lambda v, m: m > 0 and not math.isnan(v) and -500.0 <= v <= 9000.0,
        )
        p_jrc_task = _fetch_merged_grid(
            client, "jrc-gsw", jrc_feats, "occurrence", bbox, 33,
            lambda v, m: m > 0 and not math.isnan(v) and 0.0 <= v <= 100.0,
        )
        p_wc_task = _fetch_merged_grid(
            client, "esa-worldcover", wc_feats, "map", bbox, 33,
            lambda v, m: m > 0 and v >= 10.0,
        )
        c_wc_task = _fetch_merged_grid(
            client, "esa-worldcover", wc_feats, "map", ctx_bbox, 33,
            lambda v, m: m > 0 and v >= 10.0,
        )
        wc_hist_task = _fetch_worldcover_histogram(client, wc_feats, bbox)
        jrc_pt_task = _fetch_point_values(
            client, "jrc-gsw", jrc_feats, ["occurrence", "seasonality"], lon, lat
        )
        wc_pt_task = _fetch_point_values(client, "esa-worldcover", wc_feats, ["map"], lon, lat)

        (
            (p_dem_raw, p_dem_mask),
            (c_dem_raw, c_dem_mask),
            (p_jrc_grid, _p_jrc_mask),
            (p_wc_grid, p_wc_mask),
            (c_wc_grid, c_wc_mask),
            wc_hist,
            jrc_pt,
            wc_pt,
        ) = await asyncio.gather(
            p_dem_task, c_dem_task, p_jrc_task, p_wc_task, c_wc_task, wc_hist_task, jrc_pt_task, wc_pt_task
        )

    # Extraer valores puntuales reales JRC y WorldCover
    jrc_center_occ = 0.0
    jrc_season_m = 0
    jrc_center_nodata = False
    if jrc_pt:
        if 0.0 <= jrc_pt[0] <= 100.0:
            jrc_center_occ = round(jrc_pt[0], 1)
        elif jrc_pt[0] >= 250.0:
            jrc_center_nodata = True
        if 0.0 <= jrc_pt[1] <= 12.0:
            jrc_season_m = int(round(jrc_pt[1]))

    center_wc_val: Optional[int] = None
    if wc_pt and wc_pt[0] >= 10.0:
        center_wc_val = int(round(wc_pt[0]))

    # Primero estimamos máscara preliminar 17x17 para rellenar DEM de agua marina nodata
    prelim_water_17 = [[0] * 17 for _ in range(17)]
    c_dem_valid_vals = [
        c_dem_raw[r][c] for r in range(17) for c in range(17) if c_dem_mask[r][c] and c_dem_raw[r][c] is not None
    ]
    near_sea_lvl = (not c_dem_valid_vals) or (min(c_dem_valid_vals) <= 3.0)
    for r17 in range(17):
        sr = min(32, int(round(r17 * 32 / 16.0)))
        for c17 in range(17):
            sc = min(32, int(round(c17 * 32 / 16.0)))
            wc_v = int(p_wc_grid[sr][sc]) if (p_wc_mask[sr][sc] and p_wc_grid[sr][sc] is not None) else None
            jrc_v = p_jrc_grid[sr][sc] if p_jrc_grid[sr][sc] is not None else 0.0
            if wc_v == 80 or (wc_v is None and near_sea_lvl) or jrc_v >= 45.0:
                prelim_water_17[r17][c17] = 2

    has_dem_items = len(dem_feats) > 0
    has_wc_items = len(wc_feats) > 0
    elevation_grid_17, dem_valid_count = _fill_dem_grid_17x17(
        p_dem_raw, p_dem_mask, prelim_water_17, has_dem_items
    )

    hydro_env = _analyze_hydro_and_environment(
        lat=lat,
        lon=lon,
        parcel_bbox=bbox,
        ctx_bbox=ctx_bbox,
        parcel_wc=p_wc_grid,
        parcel_wc_mask=p_wc_mask,
        parcel_jrc=p_jrc_grid,
        parcel_dem_17=elevation_grid_17,
        ctx_wc=c_wc_grid,
        ctx_wc_mask=c_wc_mask,
        ctx_dem=c_dem_raw,
        ctx_dem_mask=c_dem_mask,
        wc_hist=wc_hist,
        center_wc=center_wc_val,
        center_jrc=jrc_center_occ,
        jrc_seasonality_months=jrc_season_m,
        has_dem_items=has_dem_items,
        has_wc_items=has_wc_items,
        nominatim=nom_info,
        ndvi=float(s2_metrics.get("ndvi", 0.0)),
        mndwi=float(s2_metrics.get("mndwi", 0.0)),
        s2_optical_water=bool(s2_metrics.get("optical_water_signal", False)),
        s2_bright_snow_or_cloud=bool(s2_metrics.get("is_bright_snow_or_cloud", False)),
    )

    # Estadísticas JRC reales sobre la parcela (33x33)
    jrc_valid = [
        p_jrc_grid[r][c]
        for r in range(33)
        for c in range(33)
        if p_jrc_grid[r][c] is not None and 0.0 <= p_jrc_grid[r][c] <= 100.0
    ]
    jrc_mean = round(sum(jrc_valid) / len(jrc_valid), 1) if jrc_valid else 0.0
    jrc_max = round(max(jrc_valid), 1) if jrc_valid else 0.0
    jrc_wet_frac = sum(1 for v in jrc_valid if v >= 15.0) / max(1, len(jrc_valid))

    if hydro_env["is_open_ocean"] or jrc_center_nodata:
        jrc_occurrence_pct = 100.0 if (hydro_env["is_open_ocean"] or hydro_env["center_is_water"]) else round(max(jrc_center_occ, jrc_mean), 1)
    else:
        jrc_occurrence_pct = round(max(jrc_center_occ, jrc_mean * 0.8 + jrc_max * 0.2 if jrc_max > 0 else jrc_mean), 1)

    jrc_max_extent = bool(jrc_max >= 5.0 or jrc_center_occ >= 5.0 or hydro_env["effective_water_pct"] >= 0.5)
    if hydro_env["is_open_ocean"] and not nom_info.get("country"):
        seasonality = "mar abierto"
    elif jrc_season_m >= 9 or jrc_center_occ >= 70.0 or hydro_env["center_is_water"]:
        seasonality = "permanente"
    elif jrc_season_m >= 3 or jrc_occurrence_pct >= 20.0 or jrc_wet_frac >= 0.15:
        seasonality = "estacional"
    elif jrc_max >= 10.0 or hydro_env["wetland_pct"] >= 10.0:
        seasonality = "efímero"
    else:
        seasonality = "seco"

    center_elev = elevation_grid_17[8][8]
    z_all = [v for row in elevation_grid_17 for v in row]
    z_min_dem = min(z_all) if z_all else 0.0
    z_max_dem = max(z_all) if z_all else 50.0

    # Capas dinámicas STAC con rango DEM ajustado dinámicamente a la parcela
    if jrc_feats:
        tile_layers.append(
            TileLayerInfo(
                name="jrc_water_occurrence",
                collection="jrc-gsw",
                title="Recurrencia Histórica de Agua (JRC 35+ años)",
                tile_url=(
                    f"{PLANETARY_DATA_URL}/item/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}@1x"
                    f"?collection=jrc-gsw&item={jrc_feats[0]['id']}&assets=occurrence&colormap_name=jrc-occurrence&nodata=0&format=png"
                ),
                attribution="European Commission JRC / Planetary Computer",
                colormap="jrc-occurrence",
            )
        )
    if dem_feats:
        dem_min_scale = int(max(0, math.floor(z_min_dem - 5)))
        dem_max_scale = int(max(dem_min_scale + 25, math.ceil(z_max_dem + 15)))
        tile_layers.append(
            TileLayerInfo(
                name="copernicus_dem",
                collection="cop-dem-glo-30",
                title=f"Modelo Digital de Elevación (Copernicus DEM 30m · {dem_min_scale}–{dem_max_scale}m)",
                tile_url=(
                    f"{PLANETARY_DATA_URL}/item/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}@1x"
                    f"?collection=cop-dem-glo-30&item={dem_feats[0]['id']}&assets=data&colormap_name=terrain"
                    f"&rescale={dem_min_scale},{dem_max_scale}&format=png"
                ),
                attribution="Copernicus / Microsoft Planetary Computer",
                colormap="terrain",
            )
        )

    # Estimar depresión topográfica relativa real del lote (0 = alto/escarpado, 1 = depresión/agua)
    if hydro_env["is_open_ocean"] or hydro_env["center_is_water"]:
        rel_dep = 0.96
    elif hydro_env["is_wetland"]:
        rel_dep = round(min(0.95, 0.58 + hydro_env["wetland_pct"] * 0.004 + hydro_env["effective_water_pct"] * 0.004), 2)
    else:
        center_pos_norm = (center_elev - z_min_dem) / max(0.5, z_max_dem - z_min_dem)
        rel_dep = round(
            max(
                0.02,
                min(
                    0.95,
                    (1.0 - center_pos_norm) * 0.45
                    + (jrc_wet_frac * 0.40)
                    + (jrc_occurrence_pct / 100.0) * 0.35
                    + (0.12 if z_max_dem <= 6.0 and z_max_dem - z_min_dem <= 2.5 else 0.0),
                ),
            ),
            2,
        )

    location_label = nom_info.get("label") or f"Lat {lat:.4f}, Lon {lon:.4f}"
    if hydro_env["is_open_ocean"] and not nom_info.get("country"):
        location_label = "Aguas Oceánicas / Fuera de Costa"

    data_source_mode = "planetary_computer_real" if (dem_feats or wc_feats or jrc_feats) else "degraded_offline"

    lc_breakdown = dict(wc_hist.get("breakdown") or {})
    if not lc_breakdown and (hydro_env["is_open_ocean"] or hydro_env["effective_water_pct"] >= 95.0):
        lc_breakdown = {"Cuerpo de Agua Permanente": round(hydro_env["effective_water_pct"], 1)}

    return {
        "bbox": bbox,
        "half_side_km": half_side_km,
        "location_label": location_label,
        "nominatim": nom_info,
        "elevation_m": round(center_elev, 1),
        "elevation_grid_17": elevation_grid_17,
        "dem_valid_count": dem_valid_count,
        "relative_depression_score": rel_dep,
        "jrc_occurrence_pct": jrc_occurrence_pct,
        "jrc_max_extent": jrc_max_extent,
        "jrc_seasonality": seasonality,
        "jrc_seasonality_months": jrc_season_m,
        "sar_backscatter_db": float(s1_metrics.get("sar_db", -12.0)),
        "sar_series": list(s1_metrics.get("sar_series") or []),
        "sentinel2_ndwi": float(s2_metrics.get("ndwi", -0.2)),
        "sentinel2_mndwi": float(s2_metrics.get("mndwi", -0.3)),
        "sentinel2_ndvi": float(s2_metrics.get("ndvi", 0.0)),
        "sentinel2_ndbi": float(s2_metrics.get("ndbi", 0.0)),
        "sentinel2_swir_ratio": float(s2_metrics.get("swir_ratio", 1.0)),
        "sentinel2_iron_oxide_ratio": float(s2_metrics.get("iron_oxide_ratio", 1.0)),
        "sentinel2_ferrous_ratio": float(s2_metrics.get("ferrous_ratio", 1.0)),
        "sentinel2_ndre": float(s2_metrics.get("ndre", 0.0)),
        "satellite_scene_date": s2_metrics.get("date"),
        "public_energy_raw": public_energy_raw,
        "land_cover_breakdown": lc_breakdown,
        "hydro_env": hydro_env,
        "stac_items_found": stac_items,
        "tile_layers": tile_layers,
        "data_source_mode": data_source_mode,
    }
