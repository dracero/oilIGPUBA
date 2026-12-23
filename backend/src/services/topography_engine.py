import math
from typing import List, Dict, Any, Tuple
from ..schemas import (
    ContourLine,
    FlowVector,
    ProfilePoint,
    ElevationProfile,
    TerrainZoneStat,
    GeomorphologyMetrics,
    TopographicAnalysisData,
)
from ..domain.constants import EnvironmentType, WATER_BODY_ENVIRONMENTS
from .geodesy_engine import compute_geodetic_summary

STANDARD_PAD_FOOTPRINT_M2 = 14400.0  # Well pad estándar 120 m x 120 m


def _cardinal_from_azimuth(deg: float, slope_pct: float) -> str:
    if slope_pct < 0.08:
        return "Plano horizontal (sin caída dominante)"
    dirs = [
        ("N (Exposición norte)", 0),
        ("NE", 45),
        ("E", 90),
        ("SE", 135),
        ("S (Exposición sur / menor secado)", 180),
        ("SO (Viento dominante patagónico)", 225),
        ("O (Barlovento oeste)", 270),
        ("NO", 315),
    ]
    idx = int(((deg + 22.5) % 360) // 45)
    return dirs[idx][0]


def _marching_squares_contours(
    lats: List[float],
    lons: List[float],
    z_grid: List[List[float]],
    interval: float,
) -> List[ContourLine]:
    """Extrae isolíneas (curvas de nivel) mediante interpolación lineal Marching Squares."""
    rows = len(lats)
    cols = len(lons)
    z_flat = [val for row in z_grid for val in row]
    z_min, z_max = min(z_flat), max(z_flat)

    span = max(0.4, z_max - z_min)
    if span / interval > 14:
        interval = round(span / 10.0, 1) or 0.5
    elif span / interval < 4:
        interval = max(0.1, round(span / 6.0, 2))

    start_level = math.ceil(z_min / interval) * interval
    levels: List[float] = []
    lvl = start_level
    while lvl < z_max:
        levels.append(round(lvl, 2))
        lvl += interval

    def interp(
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        v1: float,
        v2: float,
        target: float,
    ) -> Tuple[float, float]:
        if abs(v2 - v1) < 1e-6:
            return ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)
        t = max(0.0, min(1.0, (target - v1) / (v2 - v1)))
        return (
            round(p1[0] + t * (p2[0] - p1[0]), 6),
            round(p1[1] + t * (p2[1] - p1[1]), 6),
        )

    contours: List[ContourLine] = []

    for idx_lvl, level in enumerate(levels):
        segments: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        for r in range(rows - 1):
            for c in range(cols - 1):
                v_bl = z_grid[r][c]
                v_br = z_grid[r][c + 1]
                v_tr = z_grid[r + 1][c + 1]
                v_tl = z_grid[r + 1][c]

                p_bl = (lats[r], lons[c])
                p_br = (lats[r], lons[c + 1])
                p_tr = (lats[r + 1], lons[c + 1])
                p_tl = (lats[r + 1], lons[c])

                case_val = (
                    (1 if v_bl >= level else 0)
                    | (2 if v_br >= level else 0)
                    | (4 if v_tr >= level else 0)
                    | (8 if v_tl >= level else 0)
                )
                if case_val in (0, 15):
                    continue

                e_bottom = interp(p_bl, p_br, v_bl, v_br, level)
                e_right = interp(p_br, p_tr, v_br, v_tr, level)
                e_top = interp(p_tl, p_tr, v_tl, v_tr, level)
                e_left = interp(p_bl, p_tl, v_bl, v_tl, level)

                if case_val in (1, 14):
                    segments.append((e_left, e_bottom))
                elif case_val in (2, 13):
                    segments.append((e_bottom, e_right))
                elif case_val in (3, 12):
                    segments.append((e_left, e_right))
                elif case_val in (4, 11):
                    segments.append((e_top, e_right))
                elif case_val == 5:
                    segments.append((e_left, e_top))
                    segments.append((e_bottom, e_right))
                elif case_val in (6, 9):
                    segments.append((e_bottom, e_top))
                elif case_val in (7, 8):
                    segments.append((e_left, e_top))
                elif case_val == 10:
                    segments.append((e_left, e_bottom))
                    segments.append((e_top, e_right))

        polylines: List[List[List[float]]] = []
        used = [False] * len(segments)
        tol = 1e-4

        def pts_close(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
            return abs(a[0] - b[0]) < tol and abs(a[1] - b[1]) < tol

        for i in range(len(segments)):
            if used[i]:
                continue
            used[i] = True
            chain = [segments[i][0], segments[i][1]]
            extended = True
            while extended:
                extended = False
                for j in range(len(segments)):
                    if used[j]:
                        continue
                    s0, s1 = segments[j]
                    if pts_close(chain[-1], s0):
                        chain.append(s1)
                        used[j] = True
                        extended = True
                    elif pts_close(chain[-1], s1):
                        chain.append(s0)
                        used[j] = True
                        extended = True
                    elif pts_close(chain[0], s1):
                        chain.insert(0, s0)
                        used[j] = True
                        extended = True
                    elif pts_close(chain[0], s0):
                        chain.insert(0, s1)
                        used[j] = True
                        extended = True
            if len(chain) >= 2:
                polylines.append([[pt[0], pt[1]] for pt in chain])

        if polylines:
            contours.append(
                ContourLine(
                    elevation_m=level,
                    is_major=(idx_lvl % 2 == 0),
                    polylines=polylines,
                )
            )

    return contours


def _derive_contour_interval(relief_amp: float) -> float:
    if relief_amp < 2.5:
        return 0.25
    if relief_amp < 8.0:
        return 0.5
    if relief_amp < 25.0:
        return 2.0
    if relief_amp < 80.0:
        return 5.0
    if relief_amp < 250.0:
        return 15.0
    return 40.0


def _estimate_cut_fill(
    env_type: str,
    z_grid: List[List[float]],
    footprint_m2: float = STANDARD_PAD_FOOTPRINT_M2,
) -> Tuple[float, str]:
    """
    Estima el volumen balanceado de movimiento de suelos (corte/relleno en m³) para
    nivelar una locación estándar (120x120 m = 14.400 m²) en el centro de la grilla DEM.
    """
    if env_type in (
        "oceano_mar_abierto",
        "cuerpo_agua_abierto",
        "cauce_fluvial_rio",
        "laguna_cuerpo_agua",
    ):
        return 0.0, "No aplica (medio acuático / offshore)"

    n = len(z_grid)
    mid = n // 2
    r0, r1 = max(0, mid - 1), min(n - 1, mid + 1)
    c0, c1 = max(0, mid - 1), min(n - 1, mid + 1)
    patch = [z_grid[r][c] for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
    if not patch:
        return 0.0, "Bajo (<3.000 m³ · Nivelación liviana)"

    z_pad = sum(patch) / len(patch)
    mean_abs_dev = sum(abs(z - z_pad) for z in patch) / len(patch)
    # Volumen de corte (≈ relleno compensado) = 0.5 * Área * desviación media absoluta
    vol_m3 = round(0.5 * footprint_m2 * mean_abs_dev, 0)

    if vol_m3 < 3000.0:
        label = "Bajo (<3.000 m³ · Nivelación liviana)"
    elif vol_m3 < 12000.0:
        label = "Moderado (3.000–12.000 m³ · Explanación estándar)"
    elif vol_m3 < 35000.0:
        label = "Alto (12.000–35.000 m³ · Movimiento de suelos intensivo)"
    else:
        label = "Crítico (>35.000 m³ · Terreno muy quebrado / Inviable para pad estándar)"

    return vol_m3, label


def _derive_landscape_metadata(
    stac_data: Dict[str, Any],
    mean_slope_pct: float,
    relief_amp: float,
    z_max: float,
    z_mean: float,
    depression_score: float,
) -> Dict[str, Any]:
    """Deriva etiquetas geomorfológicas y sustrato geotécnico desde telemetría real."""
    hydro_env = stac_data.get("hydro_env") or {}
    env_type = str(hydro_env.get("environment_type", "terreno_continental"))
    water_dist_m = hydro_env.get("water_distance_m")
    urban_pct = float(hydro_env.get("urban_pct", 0.0))
    bare_pct = float(hydro_env.get("bare_pct", 0.0))
    snow_pct = float(hydro_env.get("snow_pct", 0.0))
    wetland_pct = float(hydro_env.get("wetland_pct", 0.0))
    tree_pct = float(hydro_env.get("tree_pct", 0.0))
    grassland_pct = float(hydro_env.get("grassland_pct", 0.0))
    center_is_water = bool(hydro_env.get("center_is_water", False))
    jrc_occ = float(stac_data.get("jrc_occurrence_pct", 0.0))

    contour_interval = _derive_contour_interval(relief_amp)

    if env_type == "oceano_mar_abierto":
        region = "Plataforma Continental / Aguas Abiertas (Cota 0 msnm)"
        substrate = "Lecho Marino / Sedimentos Offshore (Requiere batimetría y geotecnia marina)"
        drainage = "Dinámica Marina / Oleaje, Mareas y Corrientes"
        base_wt = 0.0
    elif env_type in ("cuerpo_agua_abierto", "cauce_fluvial_rio"):
        region = "Cauce Activo / Estuario o Corriente Fluvial"
        substrate = "Aluvión Subácueo No Consolidado (Baja capacidad portante / Riesgo socavación)"
        drainage = "Escurrimiento Encauzado Permanente"
        base_wt = 0.0
    elif env_type == "laguna_cuerpo_agua":
        region = "Cubeta Lacustre / Laguna o Salina Inundada"
        substrate = "Sedimentos Lacustres Finos Saturados (Sin soporte civil estándar)"
        drainage = "Cuenca Endorreica / Espejo Permanente"
        base_wt = 0.0
    elif env_type == "borde_costero_marino":
        if z_max >= 12.0 or mean_slope_pct >= 5.0:
            region = "Frente Costero con Acantilado / Barranca Litoral"
            substrate = "Areniscas y Sedimentos Litorales Expuestos (Riesgo retroceso de escarpa)"
        else:
            region = "Faja Costera Litoral / Cordón de Médanos y Playa"
            substrate = "Arenas Costeras Sueltas y Suelos Salinos (Alta permeabilidad / Erosión)"
        drainage = "Descarga Litoral Directa hacia Línea de Costa"
        base_wt = round(max(0.2, min(4.0, z_mean * 0.25)), 2) if not center_is_water else 0.0
    elif env_type == "area_urbana":
        region = f"Área Urbana Consolidada / Tejido Edificado ({urban_pct:.0f}% impermeable)"
        substrate = "Sustrato Antrópico / Infraestructura Urbana (Exclusión HSE)"
        drainage = "Red de Drenaje Pluvial Impermeable"
        base_wt = 0.0 if center_is_water else round(max(1.2, 2.0 + mean_slope_pct * 0.6), 2)
    elif env_type == "humedal_delta":
        region = f"Humedal / Bañado o Planicie Aluvial Inundable ({wetland_pct:.0f}% vegetación palustre)"
        substrate = "Suelos Hidromórficos / Arcillas Blandas Saturadas (Baja capacidad portante)"
        drainage = "Flujo Difuso / Retención Prolongada"
        base_wt = 0.15 if center_is_water else 0.45
    elif env_type == "zona_ribereña_fluvial":
        dist_txt = f"{water_dist_m:.0f} m" if water_dist_m is not None else "cercano"
        region = f"Planicie Aluvial / Terraza Ribereña Fluvial (cauce a {dist_txt})"
        substrate = "Sedimentos Aluviales Gravoso-Arenosos (Susceptible a socavación en crecidas)"
        drainage = "Convergente hacia Cauce Fluvial (Cañadón / Terraza de Desborde)"
        base_wt = round(max(0.45, min(2.8, 0.7 + relief_amp * 0.06)), 2)
    elif env_type == "relieve_serrano_escarpado":
        if snow_pct >= 20.0:
            region = f"Alta Montaña / Criósfera Nival ({z_mean:.0f} msnm · {snow_pct:.0f}% nieve/hielo)"
            substrate = "Basamento Rocoso Fracturado, Glaciares y Canchales Inestables"
        elif z_mean >= 900.0:
            region = f"Ambiente Montañoso / Relieve Elevado ({z_mean:.0f} msnm)"
            substrate = "Roca Aflorante y Regolito Somero (Excavación con escarificador/voladura)"
        else:
            region = f"Barda / Relieve Serrano Escarpado ({mean_slope_pct:.1f}% pend.)"
            substrate = "Afloramiento Rocoso / Barda Sedimentaria (Riesgo inestabilidad de taludes)"
        drainage = "Torrencial Dendrítico Encajonado / Cañadones Aluvionales"
        base_wt = round(min(25.0, max(4.5, relief_amp * 0.10)), 2)
    elif env_type == "suelo_desnudo_arenal_roca":
        if snow_pct >= 25.0:
            region = f"Ambiente Nival / Glaciar ({snow_pct:.0f}% nieve/hielo)"
            substrate = "Cubierta Nival y Hielo sobre Sustrato Rocoso"
        else:
            region = f"Meseta Árida / Suelo Desnudo, Ripio o Salar ({bare_pct:.0f}% sin vegetación)"
            substrate = "Sustrato Granular / Ripio-Arenal Compacto (Alta transitabilidad; evaluar salinidad)"
        drainage = "Infiltración Rápida o Escorrentía Aluvional Estacional"
        base_wt = round(max(2.0, 3.2 + mean_slope_pct * 0.7), 2)
    elif env_type == "bosque_monte":
        region = f"Ambiente Boscoso / Monte Nativo ({tree_pct:.0f}% cobertura arbórea)"
        substrate = "Suelo Forestal con Cobertura Arbórea (Restricción normativa Ley de Bosques)"
        drainage = "Interceptación por Dosel / Escurrimiento Retardado"
        base_wt = round(max(1.2, 1.8 + (1.0 - depression_score) * 2.5 + mean_slope_pct * 0.5), 2)
    else:
        if mean_slope_pct < 1.0 and depression_score >= 0.55:
            region = "Bajo / Cuenca Endorreica de Baja Pendiente"
        elif mean_slope_pct < 2.0:
            region = "Meseta / Planicie Continental de Pendiente Suave"
        elif mean_slope_pct < 5.0:
            region = "Planicie Ondulada / Lomadas y Cañadones Suaves"
        else:
            region = "Piedemonte / Laderas Moderadamente Inclinadas"

        if jrc_occ >= 15.0 or wetland_pct >= 10.0 or depression_score >= 0.65:
            substrate = "Suelos Finos Hidromórficos / Baja Capacidad Portante Estacional"
        elif bare_pct >= 20.0:
            substrate = f"Suelo Árido-Estepario Firme ({bare_pct:.0f}% suelo expuesto · apto terraplén)"
        else:
            substrate = f"Suelo Continental Firme ({grassland_pct:.0f}% estepa/pastizal · requiere ensayo SPT/CBR)"

        if mean_slope_pct >= 2.5:
            drainage = "Dendrítico Integrado / Buena Evacuación Pluvial"
        elif depression_score >= 0.55:
            drainage = "Desorganizado / Acumulación en Bajos"
        else:
            drainage = "Laminar Moderado / Drenaje Natural Favorable"

        base_wt = round(
            max(0.8, 1.8 + (1.0 - depression_score) * 4.2 + min(5.0, mean_slope_pct * 0.7)), 2
        )

    return {
        "region": region,
        "geotechnical_substrate": substrate,
        "drainage_network": drainage,
        "contour_interval_m": contour_interval,
        "base_water_table_m": base_wt,
    }


def _classify_constructibility_zones(
    env_type: str,
    z_grid: List[List[float]],
    water_mask: List[List[int]],
    inflow_count: List[List[int]],
    cell_dx_m: float,
    cell_dy_m: float,
) -> Tuple[List[List[str]], Dict[str, List[float]], List[Tuple[str, str, str, str]]]:
    """
    Segmenta la grilla 17x17 en 4 zonas de constructibilidad Oil & Gas:
      - plataforma_optima: baja pendiente, terreno firme y seco, fuera de cañadones
      - explanacion_moderada: pendiente media o transición que requiere corte/relleno
      - aluvional_drenaje: vía de escurrimiento D8, humedad/humedal o pendiente fuerte
      - exclusion_critica: cuerpo de agua, escarpa extrema, urbano o mar abierto
    """
    n = len(z_grid)
    zone_grid: List[List[str]] = []
    zone_buckets: Dict[str, List[float]] = {
        "plataforma_optima": [],
        "explanacion_moderada": [],
        "aluvional_drenaje": [],
        "exclusion_critica": [],
    }

    is_water_env = env_type in (
        "oceano_mar_abierto",
        "cuerpo_agua_abierto",
        "cauce_fluvial_rio",
        "laguna_cuerpo_agua",
    )

    for r in range(n):
        row_classes: List[str] = []
        r_prev, r_next = max(0, r - 1), min(n - 1, r + 1)
        for c in range(n):
            c_prev, c_next = max(0, c - 1), min(n - 1, c + 1)
            zv = z_grid[r][c]
            wm = water_mask[r][c] if r < len(water_mask) and c < len(water_mask[r]) else 0
            acc = inflow_count[r][c] if r < len(inflow_count) and c < len(inflow_count[r]) else 1

            dx = (c_next - c_prev) * cell_dx_m
            dy = (r_next - r_prev) * cell_dy_m
            dz_dx = (z_grid[r][c_next] - z_grid[r][c_prev]) / max(1.0, dx)
            dz_dy = (z_grid[r_next][c] - z_grid[r_prev][c]) / max(1.0, dy)
            local_slope_pct = math.hypot(dz_dx, dz_dy) * 100.0

            if is_water_env and wm == 2:
                zk = "exclusion_critica"
            elif wm == 2 or local_slope_pct >= 14.0 or (env_type == "area_urbana" and wm > 0):
                zk = "exclusion_critica"
            elif env_type == "oceano_mar_abierto":
                zk = "exclusion_critica"
            elif wm == 1 or acc >= 6 or local_slope_pct >= 8.0:
                zk = "aluvional_drenaje"
            elif local_slope_pct <= 3.0 and acc < 6:
                zk = "plataforma_optima"
            else:
                zk = "explanacion_moderada"

            row_classes.append(zk)
            zone_buckets[zk].append(zv)
        zone_grid.append(row_classes)

    if env_type == "oceano_mar_abierto":
        zone_meta = [
            ("plataforma_optima", "Tierra Emergida Marginal", "#10b981", "Bordes emergidos fuera del bloque marino principal."),
            ("explanacion_moderada", "Transición Litoral", "#f59e0b", "Zona somera de transición costa-mar."),
            ("aluvional_drenaje", "Rompiente / Aguas Someras", "#0284c7", "Área marina somera; requiere evaluación de oleaje y dragado."),
            ("exclusion_critica", "Mar Abierto / Bloque Offshore", "#ef4444", "Aguas abiertas (Cota 0 msnm). Inviable para obra civil onshore."),
        ]
    elif env_type in ("cuerpo_agua_abierto", "cauce_fluvial_rio", "laguna_cuerpo_agua"):
        zone_meta = [
            ("plataforma_optima", "Terraza Alta Firme", "#10b981", "Sector firme elevado apto para cabezal de cruce o empalme."),
            ("explanacion_moderada", "Margen / Albardón de Transición", "#f59e0b", "Requiere estabilización de márgenes y buffer HSE."),
            ("aluvional_drenaje", "Planicie de Inundación", "#38bdf8", "Sujeto a crecidas; solo ducto enterrado lastrado o cruce dirigido."),
            ("exclusion_critica", "Cauce Activo / Espejo Permanente", "#ef4444", "Exclusión para well pads y plantas; ducto solo por HDD."),
        ]
    elif env_type == "relieve_serrano_escarpado":
        zone_meta = [
            ("plataforma_optima", "Replano / Valle Basal", "#10b981", "Pequeños sectores planos relativos para acopio o estación de bombeo."),
            ("explanacion_moderada", "Ladera Moderada (Corte/Relleno)", "#f59e0b", "Requiere banquetas, terraplenes y drenajes transversales."),
            ("aluvional_drenaje", "Quebrada / Ladera Fuerte (8–14%)", "#38bdf8", "Escorrentía torrencial; estabilización geotécnica y gaviones."),
            ("exclusion_critica", "Escarpa / Barda Crítica (≥14%)", "#ef4444", "Inestable para pads y caminos pesados; riesgo de desprendimiento."),
        ]
    else:
        zone_meta = [
            ("plataforma_optima", "Plataforma Óptima (≤3%)", "#10b981", "Terreno firme y plano, ideal para well pad, planta o batería con mínimo movimiento de suelos."),
            ("explanacion_moderada", "Explanación Moderada (3–8%)", "#f59e0b", "Apta con balance de corte/relleno, compactación CBR y cunetas perimetrales."),
            ("aluvional_drenaje", "Cañadón / Aluvional (D8)", "#38bdf8", "Vía de escurrimiento concentrado o baja portancia; prever alcantarillas, defensas o relocalizar pad."),
            ("exclusion_critica", "Exclusión Crítica (Agua / Escarpa)", "#ef4444", "Cuerpo de agua, humedal profundo o talud ≥14%. Exclusión de obra civil estándar."),
        ]

    return zone_grid, zone_buckets, zone_meta


_NEIGHBORS_8 = [
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
]


def _resolve_dem_grid_and_coords(
    lat: float,
    lon: float,
    stac_data: Dict[str, Any],
    area_ha: float,
) -> Tuple[List[float], List[float], List[List[float]], int, float, float, float, float]:
    bbox = stac_data.get("bbox")
    z_grid_raw = stac_data.get("elevation_grid_17")
    grid_n = len(z_grid_raw) if isinstance(z_grid_raw, list) and z_grid_raw else 17

    if isinstance(bbox, list) and len(bbox) == 4:
        min_lon, min_lat, max_lon, max_lat = [float(x) for x in bbox]
    else:
        half_side_km = max(0.85, min(2.5, math.sqrt(max(20.0, area_ha) / 100.0) * 0.9))
        deg_lat = half_side_km / 111.32
        deg_lon = half_side_km / (111.32 * max(0.2, math.cos(math.radians(lat))))
        min_lon, min_lat, max_lon, max_lat = lon - deg_lon, lat - deg_lat, lon + deg_lon, lat + deg_lat

    lats = [round(min_lat + (max_lat - min_lat) * (r + 0.5) / grid_n, 6) for r in range(grid_n)]
    lons = [round(min_lon + (max_lon - min_lon) * (c + 0.5) / grid_n, 6) for c in range(grid_n)]

    if isinstance(z_grid_raw, list) and len(z_grid_raw) == grid_n and len(z_grid_raw[0]) == grid_n:
        z_grid = [[round(float(v), 2) for v in row] for row in z_grid_raw]
    else:
        elev = float(stac_data.get("elevation_m", 0.0))
        z_grid = [[round(elev, 2) for _ in range(grid_n)] for _ in range(grid_n)]

    cell_dy_m = max(10.0, ((max_lat - min_lat) / grid_n) * 111320.0)
    cell_dx_m = max(10.0, ((max_lon - min_lon) / grid_n) * 111320.0 * max(0.2, math.cos(math.radians(lat))))
    step_lat_deg = (max_lat - min_lat) / grid_n
    step_lon_deg = (max_lon - min_lon) / grid_n
    return lats, lons, z_grid, grid_n, cell_dx_m, cell_dy_m, step_lat_deg, step_lon_deg


def _compute_d8_inflow_accumulation(
    z_grid: List[List[float]], cell_dx_m: float, cell_dy_m: float
) -> List[List[int]]:
    grid_n = len(z_grid)
    inflow_count = [[1 for _ in range(grid_n)] for _ in range(grid_n)]
    cells_sorted = sorted(
        [(z_grid[r][c], r, c) for r in range(grid_n) for c in range(grid_n)],
        reverse=True,
    )
    for z_val, r, c in cells_sorted:
        best_drop = 0.0
        best_nr, best_nc = -1, -1
        for dr, dc in _NEIGHBORS_8:
            nr, nc = r + dr, c + dc
            if 0 <= nr < grid_n and 0 <= nc < grid_n:
                dist = math.hypot(dr * cell_dy_m, dc * cell_dx_m)
                drop = (z_val - z_grid[nr][nc]) / dist
                if drop > best_drop:
                    best_drop, best_nr, best_nc = drop, nr, nc
        if best_nr != -1:
            inflow_count[best_nr][best_nc] += inflow_count[r][c]
    return inflow_count


def _compute_surface_derivatives_and_flow(
    z_grid: List[List[float]],
    lats: List[float],
    lons: List[float],
    water_mask: List[List[int]],
    inflow_count: List[List[int]],
    cell_dx_m: float,
    cell_dy_m: float,
    step_lat_deg: float,
    step_lon_deg: float,
    z_min: float,
    relief_amp: float,
) -> Tuple[List[FlowVector], float, float, float, float, str]:
    grid_n = len(z_grid)
    flow_vectors: List[FlowVector] = []
    slopes_pct_list: List[float] = []
    tri_diffs: List[float] = []
    aspect_sin_sum = 0.0
    aspect_cos_sum = 0.0

    for r in range(1, grid_n - 1):
        for c in range(1, grid_n - 1):
            dz_dx = (z_grid[r][c + 1] - z_grid[r][c - 1]) / (2.0 * cell_dx_m)
            dz_dy = (z_grid[r + 1][c] - z_grid[r - 1][c]) / (2.0 * cell_dy_m)
            grad_mag = math.hypot(dz_dx, dz_dy)
            local_slope_pct = grad_mag * 100.0
            slopes_pct_list.append(local_slope_pct)

            nb_vals = [z_grid[r + dr][c + dc] for dr, dc in _NEIGHBORS_8]
            tri_diffs.append(math.sqrt(sum((z_grid[r][c] - nv) ** 2 for nv in nb_vals) / 8.0))

            if grad_mag > 1e-5:
                azimuth = (math.degrees(math.atan2(-dz_dx, -dz_dy)) + 360.0) % 360.0
                aspect_sin_sum += math.sin(math.radians(azimuth))
                aspect_cos_sum += math.cos(math.radians(azimuth))
            else:
                azimuth = 135.0

            if r % 2 == 1 and c % 2 == 1:
                wm = water_mask[r][c] if r < len(water_mask) and c < len(water_mask[r]) else 0
                if wm == 2 and local_slope_pct < 0.05:
                    continue
                ux = math.sin(math.radians(azimuth))
                uy = math.cos(math.radians(azimuth))
                dlat_arrow = step_lat_deg * 1.35 * uy * 0.85
                dlon_arrow = step_lon_deg * 1.35 * ux * 0.85
                acc_cells = inflow_count[r][c]
                is_conc = acc_cells >= 6 or (relief_amp > 0.2 and z_grid[r][c] < (z_min + relief_amp * 0.28))
                flow_vectors.append(
                    FlowVector(
                        lat=lats[r],
                        lon=lons[c],
                        target_lat=round(lats[r] + dlat_arrow, 6),
                        target_lon=round(lons[c] + dlon_arrow, 6),
                        azimuth_deg=round(azimuth, 1),
                        slope_pct=round(local_slope_pct, 2),
                        flow_accumulation=acc_cells,
                        is_drainage_channel=is_conc,
                    )
                )

    mean_slope_pct = round(sum(slopes_pct_list) / max(1, len(slopes_pct_list)), 2)
    max_slope_pct = round(max(slopes_pct_list) if slopes_pct_list else 0.0, 2)
    tri_mean = round(sum(tri_diffs) / max(1, len(tri_diffs)), 2)
    if abs(aspect_sin_sum) < 1e-9 and abs(aspect_cos_sum) < 1e-9:
        mean_aspect_deg = 0.0
    else:
        mean_aspect_deg = round((math.degrees(math.atan2(aspect_sin_sum, aspect_cos_sum)) + 360.0) % 360.0, 1)
    aspect_cardinal = _cardinal_from_azimuth(mean_aspect_deg, mean_slope_pct)
    return flow_vectors, mean_slope_pct, max_slope_pct, tri_mean, mean_aspect_deg, aspect_cardinal


def _compute_topographic_indices(
    env_type: str,
    center_z: float,
    center_acc: int,
    cell_dx_m: float,
    z_mean: float,
    relief_amp: float,
    mean_slope_pct: float,
    depression_score: float,
) -> Tuple[float, str, float, str, float, str]:
    tpi_val = round(center_z - z_mean, 2)
    tpi_norm = tpi_val / max(0.35, relief_amp * 0.5)
    is_water_body = env_type in WATER_BODY_ENVIRONMENTS
    is_steep_serrano = env_type == EnvironmentType.RELIEVE_SERRANO_ESCARPADO.value

    if is_water_body:
        tpi_label = "Superficie Hidrostática / Espejo Base"
    elif is_steep_serrano:
        tpi_label = (
            "Cresta / Barda superior (acceso crítico)" if tpi_norm > 0.25
            else ("Ladera escarpada / Riesgo de talud" if tpi_norm > -0.30 else "Cañadón / Quebrada colectora aluvional")
        )
    elif tpi_norm > 0.35:
        tpi_label = "Meseta / Loma convexa (favorable para pad)"
    elif tpi_norm > -0.25:
        tpi_label = "Plano de transición / Explanación estándar"
    elif tpi_norm > -0.65:
        tpi_label = "Sector bajo receptor de escorrentía"
    else:
        tpi_label = "Depresión / Bajo inundable (evitar pad)"

    real_slope_deg = math.degrees(math.atan(mean_slope_pct / 100.0))
    specific_catchment_m = max(30.0, center_acc * cell_dx_m * (1.0 + depression_score * 3.5))
    tan_beta = max(0.0004, math.tan(math.radians(max(0.02, real_slope_deg))))
    twi_val = round(math.log(specific_catchment_m / tan_beta), 2)

    if is_water_body:
        twi_label = "Medio acuático / Inundación permanente"
    elif twi_val >= 12.5:
        twi_label = "Crítico (>12.5) · Alta saturación / riesgo de anegamiento de pad"
    elif twi_val >= 10.0:
        twi_label = "Moderado-Alto (10–12.5) · Prever drenaje perimetral y alcantarillas"
    elif twi_val >= 8.0:
        twi_label = "Controlado (8–10) · Baja retención superficial"
    else:
        twi_label = "Bajo (<8.0) · Drenaje rápido (vigilar socavación en taludes)"

    m_exp = 0.5 if mean_slope_pct >= 3.0 else (0.4 if mean_slope_pct >= 1.0 else 0.25)
    theta_rad = math.atan(mean_slope_pct / 100.0)
    ls_factor = round(
        ((120.0 / 22.13) ** m_exp)
        * (65.41 * (math.sin(theta_rad) ** 2) + 4.56 * math.sin(theta_rad) + 0.065),
        2,
    )

    if is_water_body:
        erosion_label = "Dinámica Fluvial / Marina (riesgo de socavación en cruces)"
    elif env_type == EnvironmentType.AREA_URBANA.value:
        erosion_label = "Superficie Impermeable Urbana (escorrentía pluvial)"
    elif is_steep_serrano or ls_factor >= 2.5 or mean_slope_pct >= 7.0:
        erosion_label = "Crítico (Alta energía erosiva / inestabilidad de zanjas y taludes)"
    elif ls_factor >= 1.2 or mean_slope_pct >= 2.5:
        erosion_label = "Alto (Prever disipadores, gaviones y protección de ductos)"
    elif ls_factor >= 0.35 or mean_slope_pct >= 0.8:
        erosion_label = "Moderado (Mantenimiento de cunetas y alcantarillas)"
    else:
        erosion_label = "Bajo (Baja energía de arrastre; vigilar sedimentación)"

    return tpi_val, tpi_label, twi_val, twi_label, ls_factor, erosion_label


def _summarize_terrain_zones(
    zone_buckets: Dict[str, List[float]],
    zone_meta: List[Tuple[str, str, str, str]],
    grid_n: int,
    area_ha: float,
    z_mean: float,
) -> List[TerrainZoneStat]:
    total_cells = float(grid_n * grid_n)
    stats: List[TerrainZoneStat] = []
    for zk, zlabel, zcolor, zdesc in zone_meta:
        vals = zone_buckets[zk]
        pct = round((len(vals) / total_cells) * 100.0, 1)
        stats.append(
            TerrainZoneStat(
                zone_id=zk,
                zone_name=zlabel,
                percentage=pct,
                area_ha=round((pct / 100.0) * area_ha, 1),
                mean_elevation_m=(round(sum(vals) / len(vals), 2) if vals else z_mean),
                color_hex=zcolor,
                engineering_use=zdesc,
            )
        )
    return stats


def _build_profile_from_indices(
    profile_id: str,
    title: str,
    coords_rc: List[Tuple[int, int]],
    lat: float,
    lats: List[float],
    lons: List[float],
    z_grid: List[List[float]],
    zone_grid: List[List[str]],
    water_mask: List[List[int]],
    base_wt: float,
    water_table_base_msnm: float,
    z_mean: float,
) -> ElevationProfile:
    pts: List[ProfilePoint] = []
    cum_dist = 0.0
    prev_lat: float | None = None
    prev_lon: float | None = None
    prev_z: float | None = None
    max_local_s = 0.0

    for r, c in coords_rc:
        plat, plon, pz, pzone = lats[r], lons[c], z_grid[r][c], zone_grid[r][c]
        wm_pt = water_mask[r][c] if r < len(water_mask) and c < len(water_mask[r]) else 0
        if base_wt <= 0.0 or wm_pt == 2:
            wt_msnm, wt_depth = round(pz, 2), 0.0
        else:
            wt_msnm = round(water_table_base_msnm + (pz - z_mean) * 0.35, 2)
            wt_depth = round(max(0.0, pz - wt_msnm), 2)

        if prev_lat is not None and prev_lon is not None and prev_z is not None:
            d_m = math.hypot(
                (plat - prev_lat) * 111320.0,
                (plon - prev_lon) * 111320.0 * max(0.2, math.cos(math.radians(lat))),
            )
            cum_dist += d_m
            local_s = round(abs(pz - prev_z) / max(1.0, d_m) * 100.0, 2)
            max_local_s = max(max_local_s, local_s)
        else:
            local_s = 0.0

        pts.append(
            ProfilePoint(
                distance_m=round(cum_dist, 1),
                lat=plat,
                lon=plon,
                elevation_m=pz,
                water_table_msnm=wt_msnm,
                water_table_depth_m=wt_depth,
                slope_local_pct=local_s,
                zone_id=pzone,
            )
        )
        prev_lat, prev_lon, prev_z = plat, plon, pz

    p_elevs = [p.elevation_m for p in pts]
    p_min, p_max = min(p_elevs), max(p_elevs)
    return ElevationProfile(
        profile_id=profile_id,
        title=title,
        total_distance_m=round(cum_dist, 1),
        min_elevation_m=p_min,
        max_elevation_m=p_max,
        relief_delta_m=round(p_max - p_min, 2),
        avg_slope_pct=round(((p_max - p_min) / max(1.0, cum_dist)) * 100.0, 2),
        max_slope_pct=round(max_local_s, 2),
        points=pts,
    )


def _build_elevation_profiles(
    lat: float,
    lats: List[float],
    lons: List[float],
    z_grid: List[List[float]],
    zone_grid: List[List[str]],
    water_mask: List[List[int]],
    base_wt: float,
    water_table_base_msnm: float,
    z_mean: float,
) -> List[ElevationProfile]:
    grid_n = len(z_grid)
    mid = grid_n // 2
    specs = [
        ("north_south", "Corte Norte → Sur (N-S)", [(grid_n - 1 - i, mid) for i in range(grid_n)]),
        ("west_east", "Corte Oeste → Este (O-E)", [(mid, i) for i in range(grid_n)]),
        ("drainage_axis", "Eje Aluvional Diagonal (NO-SE)", [(grid_n - 1 - i, i) for i in range(grid_n)]),
    ]
    return [
        _build_profile_from_indices(
            pid, title, coords, lat, lats, lons, z_grid, zone_grid, water_mask,
            base_wt, water_table_base_msnm, z_mean,
        )
        for pid, title, coords in specs
    ]


def build_topographic_analysis(
    lat: float,
    lon: float,
    stac_data: Dict[str, Any],
    area_ha: float = 25.0,
) -> TopographicAnalysisData:
    """
    Construye el estudio topográfico, geotécnico, de escurrimiento D8,
    corte/relleno estimado y zonificación de constructibilidad Oil & Gas.
    """
    hydro_env = stac_data.get("hydro_env") or {}
    env_type = str(hydro_env.get("environment_type", EnvironmentType.TERRENO_CONTINENTAL.value))
    water_mask = hydro_env.get("water_mask_grid") or [[0 for _ in range(17)] for _ in range(17)]
    depression_score = float(stac_data.get("relative_depression_score", 0.25))

    lats, lons, z_grid, grid_n, cell_dx_m, cell_dy_m, step_lat_deg, step_lon_deg = (
        _resolve_dem_grid_and_coords(lat, lon, stac_data, area_ha)
    )
    z_flat = [v for row in z_grid for v in row]
    z_min, z_max = round(min(z_flat), 2), round(max(z_flat), 2)
    z_mean = round(sum(z_flat) / len(z_flat), 2)
    relief_amp = round(z_max - z_min, 2)

    inflow_count = _compute_d8_inflow_accumulation(z_grid, cell_dx_m, cell_dy_m)
    flow_vectors, mean_slope_pct, max_slope_pct, tri_mean, mean_aspect_deg, aspect_cardinal = (
        _compute_surface_derivatives_and_flow(
            z_grid, lats, lons, water_mask, inflow_count,
            cell_dx_m, cell_dy_m, step_lat_deg, step_lon_deg, z_min, relief_amp,
        )
    )

    reg_info = _derive_landscape_metadata(
        stac_data=stac_data,
        mean_slope_pct=mean_slope_pct,
        relief_amp=relief_amp,
        z_max=z_max,
        z_mean=z_mean,
        depression_score=depression_score,
    )
    base_wt = reg_info["base_water_table_m"]
    water_table_base_msnm = z_mean - base_wt
    contours = _marching_squares_contours(lats, lons, z_grid, interval=reg_info["contour_interval_m"])

    mid = grid_n // 2
    center_z = z_grid[mid][mid]
    tpi_val, tpi_label, twi_val, twi_label, ls_factor, erosion_label = _compute_topographic_indices(
        env_type, center_z, inflow_count[mid][mid], cell_dx_m,
        z_mean, relief_amp, mean_slope_pct, depression_score,
    )
    cut_fill_m3, grading_label = _estimate_cut_fill(env_type, z_grid, STANDARD_PAD_FOOTPRINT_M2)
    zone_grid, zone_buckets, zone_meta = _classify_constructibility_zones(
        env_type=env_type,
        z_grid=z_grid,
        water_mask=water_mask,
        inflow_count=inflow_count,
        cell_dx_m=cell_dx_m,
        cell_dy_m=cell_dy_m,
    )
    terrain_zones = _summarize_terrain_zones(zone_buckets, zone_meta, grid_n, area_ha, z_mean)
    profiles = _build_elevation_profiles(
        lat, lats, lons, z_grid, zone_grid, water_mask, base_wt, water_table_base_msnm, z_mean
    )

    est_wt_center = (
        0.0
        if (base_wt <= 0.0 or (water_mask[mid][mid] == 2))
        else round(max(0.15, base_wt + (center_z - z_mean) * 0.4), 2)
    )
    geomorphology = GeomorphologyMetrics(
        region_geomorphology=reg_info["region"],
        geotechnical_substrate=reg_info["geotechnical_substrate"],
        drainage_network_type=reg_info["drainage_network"],
        slope_pct=mean_slope_pct,
        max_slope_pct=max_slope_pct,
        min_elevation_m=z_min,
        max_elevation_m=z_max,
        relief_amplitude_m=relief_amp,
        contour_interval_m=reg_info["contour_interval_m"],
        twi_value=twi_val,
        twi_label=twi_label,
        tpi_value_m=tpi_val,
        tpi_label=tpi_label,
        tri_rugosity_m=tri_mean,
        aspect_deg=mean_aspect_deg,
        aspect_cardinal=aspect_cardinal,
        ls_erosion_factor=ls_factor,
        erosion_risk_label=erosion_label,
        estimated_water_table_depth_m=est_wt_center,
        pad_footprint_m2=STANDARD_PAD_FOOTPRINT_M2,
        estimated_cut_fill_m3=cut_fill_m3,
        grading_complexity_label=grading_label,
    )
    return TopographicAnalysisData(
        grid_lats=lats,
        grid_lons=lons,
        elevation_grid=z_grid,
        zone_grid=zone_grid,
        water_table_base_msnm=round(water_table_base_msnm, 2),
        geomorphology=geomorphology,
        terrain_zones=terrain_zones,
        contours=contours,
        flow_vectors=flow_vectors,
        elevation_profiles=profiles,
        geodesy=compute_geodetic_summary(lat, lon, elevation_m=center_z),
    )
