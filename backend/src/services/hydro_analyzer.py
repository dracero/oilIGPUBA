import math
from typing import Any, Dict, List, Optional, Tuple

from ..domain.constants import EnvironmentType


def haversine_local_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distancia métrica rápida en superficie terrestre local."""
    mean_lat_rad = math.radians((lat1 + lat2) * 0.5)
    dy = (lat2 - lat1) * 111132.0
    dx = (lon2 - lon1) * 111320.0 * max(0.1, math.cos(mean_lat_rad))
    return math.hypot(dx, dy)


def grid_coords(bbox: List[float], size_n: int) -> Tuple[List[float], List[float]]:
    """Retorna lats (Sur->Norte) y lons (Oeste->Este) correspondientes a una grilla size_n x size_n."""
    min_lon, min_lat, max_lon, max_lat = bbox
    lats = [min_lat + (max_lat - min_lat) * (r + 0.5) / size_n for r in range(size_n)]
    lons = [min_lon + (max_lon - min_lon) * (c + 0.5) / size_n for c in range(size_n)]
    return lats, lons


def extract_water_components(water_bool: List[List[bool]]) -> List[Dict[str, Any]]:
    """Extrae componentes conexas de agua mediante BFS (8-vecindad) con métricas de forma y contacto a bordes."""
    rows = len(water_bool)
    cols = len(water_bool[0]) if rows else 0
    visited = [[False] * cols for _ in range(rows)]
    comps: List[Dict[str, Any]] = []
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    for r0 in range(rows):
        for c0 in range(cols):
            if not water_bool[r0][c0] or visited[r0][c0]:
                continue
            queue = [(r0, c0)]
            visited[r0][c0] = True
            cells = []
            touches = set()
            min_r, max_r, min_c, max_c = r0, r0, c0, c0
            while queue:
                r, c = queue.pop()
                cells.append((r, c))
                if r == 0:
                    touches.add("S")
                if r == rows - 1:
                    touches.add("N")
                if c == 0:
                    touches.add("W")
                if c == cols - 1:
                    touches.add("E")
                min_r, max_r = min(min_r, r), max(max_r, r)
                min_c, max_c = min(min_c, c), max(max_c, c)
                for dr, dc in offsets:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc] and water_bool[nr][nc]:
                        visited[nr][nc] = True
                        queue.append((nr, nc))

            span_r = max_r - min_r + 1
            span_c = max_c - min_c + 1
            bbox_fill = len(cells) / max(1, span_r * span_c)
            aspect = max(span_r, span_c) / max(1, min(span_r, span_c))
            comps.append({
                "cells": cells,
                "size": len(cells),
                "touches": touches,
                "aspect": aspect,
                "bbox_fill": bbox_fill,
            })

    comps.sort(key=lambda x: x["size"], reverse=True)
    return comps


class HydroEnvironmentAnalyzer:
    """
    Analiza geomorfología hídrica, costas marinas/estuarios, ríos/arroyos, lagunas,
    humedales, áreas urbanas y coberturas terrestres reales sin hardcodeo geográfico.
    """

    @staticmethod
    def _build_water_masks(
        parcel_wc: List[List[Optional[float]]],
        parcel_wc_mask: List[List[bool]],
        parcel_jrc: List[List[Optional[float]]],
        ctx_wc: List[List[Optional[float]]],
        ctx_wc_mask: List[List[bool]],
        ctx_dem: List[List[Optional[float]]],
        ctx_dem_mask: List[List[bool]],
        has_wc_items: bool,
    ) -> Dict[str, Any]:
        n_p, n_c, n_cd = len(parcel_wc), len(ctx_wc), len(ctx_dem)
        ctx_valid_dems = [
            ctx_dem[r][c]
            for r in range(n_cd)
            for c in range(len(ctx_dem[r]))
            if ctx_dem_mask[r][c] and ctx_dem[r][c] is not None
        ]
        ctx_min_dem = min(ctx_valid_dems) if ctx_valid_dems else 0.0
        ctx_max_dem = max(ctx_valid_dems) if ctx_valid_dems else 0.0
        sea_nodata_possible = (not has_wc_items) or (ctx_min_dem <= 2.5)

        p_water = [[False] * n_p for _ in range(n_p)]
        p_wetland = [[False] * n_p for _ in range(n_p)]
        for r in range(n_p):
            for c in range(n_p):
                wc_v = int(parcel_wc[r][c]) if (parcel_wc_mask[r][c] and parcel_wc[r][c] is not None) else None
                jrc_v = parcel_jrc[r][c] if parcel_jrc[r][c] is not None else 0.0
                if wc_v == 80 or (wc_v is None and sea_nodata_possible) or jrc_v >= 45.0:
                    p_water[r][c] = True
                elif wc_v in (90, 95) or jrc_v >= 15.0:
                    p_wetland[r][c] = True

        c_water = [[False] * n_c for _ in range(n_c)]
        c_land = [[False] * n_c for _ in range(n_c)]
        c_sea_level_water = 0
        for r in range(n_c):
            dr = min(n_cd - 1, int(round(r * (n_cd - 1) / max(1, n_c - 1)))) if n_cd > 0 else 0
            for c in range(n_c):
                dc = min(len(ctx_dem[dr]) - 1, int(round(c * (len(ctx_dem[dr]) - 1) / max(1, n_c - 1)))) if n_cd > 0 else 0
                wc_v = int(ctx_wc[r][c]) if (ctx_wc_mask[r][c] and ctx_wc[r][c] is not None) else None
                d_v = ctx_dem[dr][dc] if (n_cd > 0 and ctx_dem_mask[dr][dc] and ctx_dem[dr][dc] is not None) else 0.0
                if wc_v == 80 or (wc_v is None and sea_nodata_possible):
                    c_water[r][c] = True
                    if d_v <= 1.2:
                        c_sea_level_water += 1
                elif wc_v is not None:
                    c_land[r][c] = True

        total_p = max(1, n_p * n_p)
        total_c = max(1, n_c * n_c)
        return {
            "n_p": n_p,
            "n_c": n_c,
            "total_p": total_p,
            "total_c": total_c,
            "ctx_min_dem": ctx_min_dem,
            "ctx_max_dem": ctx_max_dem,
            "sea_nodata_possible": sea_nodata_possible,
            "p_water": p_water,
            "p_wetland": p_wetland,
            "c_water": c_water,
            "c_sea_level_water": c_sea_level_water,
            "p_water_ratio": sum(1 for r in range(n_p) for c in range(n_p) if p_water[r][c]) / total_p,
            "c_water_ratio": sum(1 for r in range(n_c) for c in range(n_c) if c_water[r][c]) / total_c,
            "c_land_ratio": sum(1 for r in range(n_c) for c in range(n_c) if c_land[r][c]) / total_c,
        }

    @staticmethod
    def _compute_land_cover_percentages(
        parcel_wc: List[List[Optional[float]]],
        parcel_wc_mask: List[List[bool]],
        wc_hist: Dict[str, Any],
        p_water_ratio: float,
    ) -> Dict[str, float]:
        n_p = len(parcel_wc)
        total_p = max(1, n_p * n_p)
        raw_counts: Dict[int, int] = wc_hist.get("raw_counts", {})
        total_px = wc_hist.get("total_pixels", 0)

        def _wc_pct(code: int) -> float:
            if total_px > 0:
                return round((raw_counts.get(code, 0) / total_px) * 100.0, 1)
            cnt = sum(
                1
                for r in range(n_p)
                for c in range(n_p)
                if parcel_wc_mask[r][c] and int(parcel_wc[r][c] or -1) == code
            )
            return round((cnt / total_p) * 100.0, 1)

        wc_water_pct = _wc_pct(80)
        return {
            "wc_water_pct": wc_water_pct,
            "effective_water_pct": max(wc_water_pct, round(p_water_ratio * 100.0, 1)),
            "wetland_pct": round(_wc_pct(90) + _wc_pct(95), 1),
            "cropland_pct": _wc_pct(40),
            "grassland_pct": _wc_pct(30),
            "shrub_pct": _wc_pct(20),
            "tree_pct": _wc_pct(10),
            "urban_pct": _wc_pct(50),
            "bare_pct": _wc_pct(60),
            "snow_pct": _wc_pct(70),
        }

    @staticmethod
    def _compute_dem_slope_stats(
        parcel_bbox: List[float], parcel_dem_17: List[List[float]]
    ) -> Dict[str, float]:
        flat = [v for row in parcel_dem_17 for v in row]
        parcel_min_dem = min(flat) if flat else 0.0
        parcel_max_dem = max(flat) if flat else 0.0
        center_dem = parcel_dem_17[len(parcel_dem_17) // 2][len(parcel_dem_17[0]) // 2]

        cell_step_m = haversine_local_m(
            parcel_bbox[1], parcel_bbox[0], parcel_bbox[3], parcel_bbox[0]
        ) / max(1, len(parcel_dem_17) - 1)
        d_n = len(parcel_dem_17)
        slope_samples = [
            math.hypot(
                (parcel_dem_17[r][c + 1] - parcel_dem_17[r][c - 1]) / (2.0 * max(1.0, cell_step_m)),
                (parcel_dem_17[r + 1][c] - parcel_dem_17[r - 1][c]) / (2.0 * max(1.0, cell_step_m)),
            )
            * 100.0
            for r in range(1, d_n - 1)
            for c in range(1, d_n - 1)
        ]
        return {
            "parcel_min_dem": parcel_min_dem,
            "parcel_max_dem": parcel_max_dem,
            "center_dem": center_dem,
            "mean_slope_pct_est": (sum(slope_samples) / len(slope_samples)) if slope_samples else 0.0,
            "relief_amp_est": parcel_max_dem - parcel_min_dem,
        }

    @staticmethod
    def _compute_center_water_and_distance(
        lat: float,
        lon: float,
        parcel_bbox: List[float],
        ctx_bbox: List[float],
        masks: Dict[str, Any],
        lc_pct: Dict[str, float],
        dem_stats: Dict[str, float],
        center_wc: Optional[int],
        center_jrc: float,
        s2_optical_water: bool,
        s2_bright_snow_or_cloud: bool,
    ) -> Tuple[bool, Optional[float]]:
        n_p, n_c = masks["n_p"], masks["n_c"]
        p_water, c_water = masks["p_water"], masks["c_water"]
        p_lats, p_lons = grid_coords(parcel_bbox, n_p)
        c_lats, c_lons = grid_coords(ctx_bbox, n_c)
        mean_slope = dem_stats["mean_slope_pct_est"]

        is_snow_or_ice = center_wc == 70 or lc_pct["snow_pct"] >= 8.0 or s2_bright_snow_or_cloud
        spectral_liquid_water = (
            s2_optical_water
            and (not is_snow_or_ice)
            and mean_slope < 5.0
            and (
                lc_pct["effective_water_pct"] >= 0.5
                or lc_pct["wetland_pct"] >= 5.0
                or center_jrc >= 10.0
                or mean_slope < 2.0
            )
        )
        center_is_water = (
            p_water[n_p // 2][n_p // 2]
            or center_wc == 80
            or center_jrc >= 55.0
            or spectral_liquid_water
            or (center_wc is None and masks["sea_nodata_possible"])
        )
        if center_is_water:
            return True, 0.0

        dists = [
            haversine_local_m(lat, lon, p_lats[r], p_lons[c])
            for r in range(n_p)
            for c in range(n_p)
            if p_water[r][c]
        ]
        if dists:
            return False, round(min(dists), 0)

        ctx_dists = [
            haversine_local_m(lat, lon, c_lats[r], c_lons[c])
            for r in range(n_c)
            for c in range(n_c)
            if c_water[r][c]
        ]
        if ctx_dists:
            return False, round(min(ctx_dists), 0)

        if lc_pct["wc_water_pct"] >= 0.15:
            return False, round(haversine_local_m(lat, lon, parcel_bbox[1], parcel_bbox[0]) * 0.45, 0)
        return False, None

    @staticmethod
    def _detect_water_features(
        masks: Dict[str, Any],
        lc_pct: Dict[str, float],
        dem_stats: Dict[str, float],
        center_is_water: bool,
        min_water_dist_m: Optional[float],
        has_dem_items: bool,
        has_wc_items: bool,
        nominatim: Dict[str, Any],
    ) -> Dict[str, bool]:
        c_comps = extract_water_components(masks["c_water"])
        p_comps = extract_water_components(masks["p_water"])
        largest_c = c_comps[0] if c_comps else None
        total_p, total_c = masks["total_p"], masks["total_c"]

        nom_type = (nominatim.get("type") or "").lower()
        nom_cat = (nominatim.get("category") or "").lower()
        has_any_geo = bool(nominatim.get("county") or nominatim.get("state") or nominatim.get("country"))

        is_open_ocean = (not has_dem_items and not has_wc_items) or (
            lc_pct["effective_water_pct"] >= 98.0
            and masks["c_water_ratio"] >= 0.98
            and masks["ctx_max_dem"] <= 1.2
            and not has_any_geo
        )
        large_sea_water = (
            largest_c is not None
            and (largest_c["size"] / total_c) >= 0.14
            and len(largest_c["touches"]) >= 1
            and (masks["c_sea_level_water"] / total_c) >= 0.12
            and masks["ctx_min_dem"] <= 1.0
        )
        coast_detected = (not is_open_ocean) and (
            (large_sea_water and masks["c_land_ratio"] >= 0.06)
            or nom_type in ("sea", "ocean", "bay", "strait", "beach", "coastline")
        )

        river_detected = False
        lake_detected = False
        if not is_open_ocean:
            for comp in p_comps:
                comp_ratio = comp["size"] / total_p
                is_linear = (
                    (len(comp["touches"]) >= 2 and comp_ratio < 0.72)
                    or (comp["aspect"] >= 2.2 and comp_ratio >= 0.01)
                    or (comp["bbox_fill"] < 0.42 and comp["size"] >= 4)
                )
                if is_linear and (not coast_detected or dem_stats["parcel_max_dem"] > 2.5):
                    river_detected = True
                    break

            if not river_detected and min_water_dist_m is not None and min_water_dist_m <= 1600:
                for comp in c_comps:
                    comp_ratio = comp["size"] / total_c
                    if (
                        len(comp["touches"]) >= 2
                        and comp_ratio < 0.35
                        and (not coast_detected or dem_stats["parcel_min_dem"] > 1.5)
                    ) or (lc_pct["wetland_pct"] >= 25.0 and lc_pct["wc_water_pct"] >= 2.5):
                        river_detected = True
                        break

            if (
                not river_detected
                and not coast_detected
                and 0.15 <= lc_pct["wc_water_pct"] <= 18.0
                and (dem_stats["parcel_min_dem"] > 1.5 or lc_pct["wetland_pct"] >= 15.0)
            ):
                river_detected = True

            if nom_type in ("river", "stream", "canal", "riverbank", "waterway") or nom_cat == "waterway":
                river_detected = True

            if (
                not river_detected
                and not coast_detected
                and (lc_pct["effective_water_pct"] >= 18.0 or (center_is_water and lc_pct["wc_water_pct"] >= 5.0))
            ):
                lake_detected = True

        return {
            "is_open_ocean": is_open_ocean,
            "coast_detected": coast_detected,
            "river_detected": river_detected,
            "lake_detected": lake_detected,
            "has_any_geo": has_any_geo,
        }

    @staticmethod
    def _classify_environment(
        features: Dict[str, bool],
        masks: Dict[str, Any],
        lc_pct: Dict[str, float],
        dem_stats: Dict[str, float],
        center_wc: Optional[int],
        center_is_water: bool,
        min_water_dist_m: Optional[float],
    ) -> Tuple[str, str, str, bool, bool, bool]:
        is_open_ocean = features["is_open_ocean"]
        coast_detected = features["coast_detected"]
        river_detected = features["river_detected"]
        lake_detected = features["lake_detected"]
        mean_slope = dem_stats["mean_slope_pct_est"]
        relief_amp = dem_stats["relief_amp_est"]

        is_urban = (not center_is_water) and (center_wc == 50 or lc_pct["urban_pct"] >= 38.0)
        is_mountain_steep = (not is_open_ocean and not center_is_water) and (
            mean_slope >= 7.5
            or (relief_amp >= 85.0 and mean_slope >= 4.5)
            or (dem_stats["center_dem"] >= 310.0 and mean_slope >= 4.8 and lc_pct["cropland_pct"] < 15.0)
        )
        is_wetland = (not is_open_ocean) and (
            center_wc in (90, 95)
            or lc_pct["wetland_pct"] >= 28.0
            or (lc_pct["wetland_pct"] + lc_pct["effective_water_pct"] >= 45.0 and lc_pct["cropland_pct"] < 20.0)
        )

        def _default_water_body() -> str:
            if coast_detected:
                return "mar_costero_estuario"
            if river_detected:
                return "rio_arroyo"
            return "laguna_embalse" if lake_detected else "ninguno"

        if is_open_ocean:
            return "oceano", EnvironmentType.OCEANO_MAR_ABIERTO.value, "Océano / Mar Abierto (Sin Suelo Terrestre)", is_urban, is_wetland, is_mountain_steep
        if center_is_water:
            if coast_detected or (lc_pct["effective_water_pct"] >= 95.0 and masks["ctx_max_dem"] <= 2.0 and features["has_any_geo"]):
                return "mar_costero_estuario", EnvironmentType.CUERPO_AGUA_ABIERTO.value, "Estuario / Río Ancho o Agua Costera Litoral", is_urban, is_wetland, is_mountain_steep
            if river_detected:
                return "rio_arroyo", EnvironmentType.CAUCE_FLUVIAL_RIO.value, "Cauce Fluvial Activo (Río o Arroyo Permanente)", is_urban, is_wetland, is_mountain_steep
            return "laguna_embalse", EnvironmentType.LAGUNA_CUERPO_AGUA.value, "Laguna o Espejo de Agua Continental", is_urban, is_wetland, is_mountain_steep
        if is_urban:
            return _default_water_body(), EnvironmentType.AREA_URBANA.value, f"Área Urbana / Periurbana Consolidada ({lc_pct['urban_pct']:.0f}% edificado)", is_urban, is_wetland, is_mountain_steep
        if coast_detected and (
            (min_water_dist_m is not None and min_water_dist_m <= 800)
            or lc_pct["effective_water_pct"] >= 8.0
            or lc_pct["bare_pct"] >= 12.0
        ):
            lbl = "Acantilado / Costa Marina" if mean_slope >= 3.5 or relief_amp >= 18.0 else "Zona Costera / Playa / Litoral Marino"
            return "mar_costero_estuario", EnvironmentType.BORDE_COSTERO_MARINO.value, lbl, is_urban, is_wetland, is_mountain_steep
        if is_wetland:
            wb = "humedal_banado" if not river_detected else "rio_arroyo"
            lbl = (
                "Humedal Fluvial / Delta con Cursos de Agua"
                if river_detected
                else ("Marisma / Humedal Costero" if coast_detected else "Humedal Herbáceo / Bañado")
            )
            return wb, EnvironmentType.HUMEDAL_DELTA.value, lbl, is_urban, is_wetland, is_mountain_steep
        if river_detected and (lc_pct["wc_water_pct"] >= 0.15 or (min_water_dist_m is not None and min_water_dist_m <= 1100)):
            return "rio_arroyo", EnvironmentType.ZONA_RIBERENA_FLUVIAL.value, f"Zona Ribereña / Próxima a Cauce Fluvial ({int(min_water_dist_m or 0)} m)", is_urban, is_wetland, is_mountain_steep
        if is_mountain_steep:
            lbl = (
                f"Alta Montaña / Cordón Glaciar y Nival Escarpado (Nieve {lc_pct['snow_pct']:.0f}% · Pend. {mean_slope:.1f}%)"
                if lc_pct["snow_pct"] >= 20.0
                else f"Macizo Serrano / Relieve Montañoso Escarpado (Pend. {mean_slope:.1f}%)"
            )
            return ("rio_arroyo" if river_detected else "ninguno"), EnvironmentType.RELIEVE_SERRANO_ESCARPADO.value, lbl, is_urban, is_wetland, is_mountain_steep
        if lc_pct["bare_pct"] >= 45.0 or lc_pct["snow_pct"] >= 30.0:
            lbl = f"Alta Montaña Nival / Glaciar Permanente ({lc_pct['snow_pct']:.0f}% nieve/hielo)" if lc_pct["snow_pct"] >= 30.0 else "Arenal / Médanos / Suelo Desnudo o Rocoso"
            return ("mar_costero_estuario" if coast_detected else "ninguno"), "suelo_desnudo_arenal_roca", lbl, is_urban, is_wetland, is_mountain_steep
        if lc_pct["tree_pct"] >= 55.0 and lc_pct["cropland_pct"] < 20.0:
            return ("rio_arroyo" if river_detected else "ninguno"), EnvironmentType.BOSQUE_MONTE.value, "Bosque / Monte Nativo o Forestación Densa", is_urban, is_wetland, is_mountain_steep

        if coast_detected:
            lbl = f"Terreno Continental en Franja Costera ({int(min_water_dist_m or 0)} m del borde litoral)"
        elif lake_detected:
            lbl = f"Terreno Continental Próximo a Laguna ({int(min_water_dist_m or 0)} m)"
        else:
            lbl = "Terreno Continental / Estepa o Llanura"
        return _default_water_body(), EnvironmentType.TERRENO_CONTINENTAL.value, lbl, is_urban, is_wetland, is_mountain_steep

    @staticmethod
    def _resample_water_mask_17x17(
        p_water: List[List[bool]], p_wetland: List[List[bool]]
    ) -> List[List[int]]:
        n_p = len(p_water)
        mask_17: List[List[int]] = []
        for r17 in range(17):
            sr = min(n_p - 1, int(round(r17 * (n_p - 1) / 16.0)))
            row_m: List[int] = []
            for c17 in range(17):
                sc = min(n_p - 1, int(round(c17 * (n_p - 1) / 16.0)))
                row_m.append(2 if p_water[sr][sc] else (1 if p_wetland[sr][sc] else 0))
            mask_17.append(row_m)
        return mask_17

    @staticmethod
    def _build_hydro_description(
        is_open_ocean: bool,
        water_body_type: str,
        center_is_water: bool,
        min_water_dist_m: Optional[float],
        c_water_ratio: float,
        wc_water_pct: float,
        wetland_pct: float,
        snow_pct: float,
        is_wetland: bool,
        jrc_seasonality_months: int,
    ) -> str:
        if is_open_ocean:
            return "Masa oceánica abierta (100% agua profunda a nivel del mar)."
        if water_body_type == "mar_costero_estuario":
            dist_txt = "sobre línea de agua costera" if center_is_water else f"a ~{int(min_water_dist_m or 0)} m del borde litoral"
            return f"Costa marítima / estuario detectado ({dist_txt}; {c_water_ratio*100:.0f}% del entorno de 4 km es agua a cota ≤1m)."
        if water_body_type == "rio_arroyo":
            dist_txt = "punto ubicado dentro del cauce" if center_is_water else f"cauce a ~{int(min_water_dist_m or 0)} m del centro"
            return f"Curso fluvial (río/arroyo) detectado ({dist_txt}; {wc_water_pct:.1f}% espejo de agua en parcela)."
        if water_body_type == "laguna_embalse":
            dist_txt = "sobre espejo lacustre" if center_is_water else f"laguna a ~{int(min_water_dist_m or 0)} m"
            return f"Cuerpo de agua continental cerrado / laguna ({dist_txt}; estacionalidad JRC {jrc_seasonality_months}/12 meses)."
        if is_wetland:
            return f"Planicie de humedal / bañado ({wetland_pct:.1f}% cobertura hidrófila ESA WorldCover 10m)."
        if snow_pct >= 20.0:
            return f"Sin espejo de agua líquido en el punto; cubierta nival/glaciar ({snow_pct:.1f}% ESA WorldCover 70) en ambiente de alta montaña."
        return "Sin cursos fluviales ni cuerpos de agua superficiales significativos dentro del radio inmediato."

    def analyze(
        self,
        lat: float,
        lon: float,
        parcel_bbox: List[float],
        ctx_bbox: List[float],
        parcel_wc: List[List[Optional[float]]],
        parcel_wc_mask: List[List[bool]],
        parcel_jrc: List[List[Optional[float]]],
        parcel_dem_17: List[List[float]],
        ctx_wc: List[List[Optional[float]]],
        ctx_wc_mask: List[List[bool]],
        ctx_dem: List[List[Optional[float]]],
        ctx_dem_mask: List[List[bool]],
        wc_hist: Dict[str, Any],
        center_wc: Optional[int],
        center_jrc: float,
        jrc_seasonality_months: int,
        has_dem_items: bool,
        has_wc_items: bool,
        nominatim: Dict[str, Any],
        ndvi: float,
        mndwi: float,
        s2_optical_water: bool = False,
        s2_bright_snow_or_cloud: bool = False,
    ) -> Dict[str, Any]:
        del ndvi, mndwi  # conservados en la firma por compatibilidad
        masks = self._build_water_masks(
            parcel_wc, parcel_wc_mask, parcel_jrc, ctx_wc, ctx_wc_mask, ctx_dem, ctx_dem_mask, has_wc_items
        )
        lc_pct = self._compute_land_cover_percentages(
            parcel_wc, parcel_wc_mask, wc_hist, masks["p_water_ratio"]
        )
        dem_stats = self._compute_dem_slope_stats(parcel_bbox, parcel_dem_17)
        center_is_water, min_water_dist_m = self._compute_center_water_and_distance(
            lat, lon, parcel_bbox, ctx_bbox, masks, lc_pct, dem_stats,
            center_wc, center_jrc, s2_optical_water, s2_bright_snow_or_cloud,
        )
        features = self._detect_water_features(
            masks, lc_pct, dem_stats, center_is_water, min_water_dist_m,
            has_dem_items, has_wc_items, nominatim,
        )
        water_body_type, env_type, env_label, is_urban, is_wetland, is_mountain_steep = (
            self._classify_environment(
                features, masks, lc_pct, dem_stats, center_wc, center_is_water, min_water_dist_m
            )
        )
        mask_17 = self._resample_water_mask_17x17(masks["p_water"], masks["p_wetland"])
        hydro_desc = self._build_hydro_description(
            features["is_open_ocean"], water_body_type, center_is_water, min_water_dist_m,
            masks["c_water_ratio"], lc_pct["wc_water_pct"], lc_pct["wetland_pct"],
            lc_pct["snow_pct"], is_wetland, jrc_seasonality_months,
        )

        return {
            "environment_type": env_type,
            "environment_label": env_label,
            "water_body_type": water_body_type,
            "water_distance_m": min_water_dist_m,
            "coast_detected": features["coast_detected"] or features["is_open_ocean"],
            "river_detected": features["river_detected"],
            "urban_detected": is_urban,
            "center_is_water": center_is_water,
            "is_open_ocean": features["is_open_ocean"],
            "is_wetland": is_wetland,
            "is_mountain_steep": is_mountain_steep,
            "effective_water_pct": round(lc_pct["effective_water_pct"], 1),
            "wc_water_pct": lc_pct["wc_water_pct"],
            "wetland_pct": lc_pct["wetland_pct"],
            "cropland_pct": lc_pct["cropland_pct"],
            "grassland_pct": lc_pct["grassland_pct"],
            "shrub_pct": lc_pct["shrub_pct"],
            "tree_pct": lc_pct["tree_pct"],
            "urban_pct": lc_pct["urban_pct"],
            "bare_pct": lc_pct["bare_pct"],
            "snow_pct": lc_pct["snow_pct"],
            "water_mask_grid": mask_17,
            "hidrografia_detectada": hydro_desc,
        }


hydro_analyzer = HydroEnvironmentAnalyzer()
analyze_hydro_and_environment = hydro_analyzer.analyze
