import math
from typing import Dict, Any, Tuple

# Constantes del Elipsoide WGS84 / GRS80 (usado en POSGAR 2007)
A_WGS84 = 6378137.0
F_WGS84 = 1.0 / 298.257223563
B_WGS84 = A_WGS84 * (1.0 - F_WGS84)
E2_WGS84 = 2.0 * F_WGS84 - F_WGS84 ** 2
E_PRIME2 = (A_WGS84 ** 2 - B_WGS84 ** 2) / (B_WGS84 ** 2)

# Fajas Oficiales Gauss-Krüger Argentina (POSGAR 2007 / EPSG:5343 a 5349)
MERIDIANOS_FAJAS = {
    1: -72.0,
    2: -69.0,
    3: -66.0,
    4: -63.0,
    5: -60.0,
    6: -57.0,
    7: -54.0,
}


def get_posgar_faja(lon: float) -> int:
    """Determina la faja Gauss-Krüger oficial de Argentina (1 a 7) para una longitud dada."""
    if lon < -70.5:
        return 1
    elif lon < -67.5:
        return 2
    elif lon < -64.5:
        return 3
    elif lon < -61.5:
        return 4
    elif lon < -58.5:
        return 5
    elif lon < -55.5:
        return 6
    else:
        return 7


def detect_hydrocarbon_basin(lat: float, lon: float) -> str:
    """
    Identificación aproximada por envolvente regional de las principales cuencas
    hidrocarburíferas de la República Argentina y plataforma continental.
    """
    # Plataforma Continental / Offshore Atlántico Sur (este de la costa aproximada)
    if -49.0 <= lat <= -36.0 and -60.5 <= lon <= -52.0:
        if lat <= -41.5 and lon <= -61.0:
            pass
        elif lon > -57.2 or (lat <= -40.0 and lon > -62.0):
            return "Plataforma Continental / Offshore Argentino"
    if -56.0 <= lat < -49.0 and -66.5 <= lon <= -55.0:
        return "Plataforma Continental / Offshore Argentino"

    # Cuenca del Noroeste (NOA: Salta, Jujuy, Tucumán norte, Formosa oeste)
    if -25.8 <= lat <= -21.8 and -66.5 <= lon <= -61.5:
        return "Cuenca del Noroeste (NOA)"

    # Cuenca Cuyana (Mendoza norte / San Juan sur)
    if -34.8 <= lat <= -31.5 and -70.2 <= lon <= -66.8:
        return "Cuenca Cuyana"

    # Cuenca Neuquina / Vaca Muerta (Neuquén, sur Mendoza, oeste La Pampa y Río Negro)
    if -41.2 <= lat <= -34.8 and -71.5 <= lon <= -66.0:
        return "Cuenca Neuquina (Vaca Muerta)"

    # Cuenca del Golfo San Jorge (Chubut sur, Santa Cruz norte)
    if -47.6 <= lat <= -44.2 and -71.2 <= lon <= -65.8:
        return "Cuenca del Golfo San Jorge"

    # Cuenca Austral / Magallanes (Santa Cruz sur, Tierra del Fuego)
    if -55.2 <= lat <= -49.2 and -72.8 <= lon <= -66.0:
        return "Cuenca Austral / Magallanes"

    # Cuenca de Cañadón Asfalto (Chubut centro)
    if -44.2 < lat <= -42.5 and -70.5 <= lon <= -66.5:
        return "Cuenca de Cañadón Asfalto"

    return "Área Fuera de Cuenca Productiva / Internacional"


def latlon_to_gauss_kruger_posgar(
    lat: float, lon: float, faja: int | None = None
) -> Tuple[float, float, int]:
    """Convierte Lat/Lon (WGS84) a Coordenadas Planas Gauss-Krüger (POSGAR 2007)."""
    if faja is None:
        faja = get_posgar_faja(lon)

    lon0 = MERIDIANOS_FAJAS.get(faja, -60.0)

    phi = math.radians(lat)
    lambda_rad = math.radians(lon)
    lambda0 = math.radians(lon0)
    d_lambda = lambda_rad - lambda0

    n = A_WGS84 / math.sqrt(1.0 - E2_WGS84 * (math.sin(phi) ** 2))
    t = math.tan(phi)
    t2 = t ** 2
    eta2 = E_PRIME2 * (math.cos(phi) ** 2)

    m0 = A_WGS84 * (
        (1.0 - E2_WGS84 / 4.0 - 3.0 * (E2_WGS84 ** 2) / 64.0 - 5.0 * (E2_WGS84 ** 3) / 256.0) * phi
        - (3.0 * E2_WGS84 / 8.0 + 3.0 * (E2_WGS84 ** 2) / 32.0 + 45.0 * (E2_WGS84 ** 3) / 1024.0) * math.sin(2.0 * phi)
        + (15.0 * (E2_WGS84 ** 2) / 256.0 + 45.0 * (E2_WGS84 ** 3) / 1024.0) * math.sin(4.0 * phi)
        - (35.0 * (E2_WGS84 ** 3) / 3072.0) * math.sin(6.0 * phi)
    )

    cos_phi = math.cos(phi)
    l = d_lambda * cos_phi
    l2 = l ** 2
    l3 = l ** 3
    l4 = l ** 4
    l5 = l ** 5
    l6 = l ** 6

    x_rel = m0 + n * t * (
        (l2 / 2.0)
        + ((5.0 - t2 + 9.0 * eta2 + 4.0 * (eta2 ** 2)) * l4 / 24.0)
        + ((61.0 - 58.0 * t2 + (t2 ** 2) + 270.0 * eta2 - 330.0 * t2 * eta2) * l6 / 720.0)
    )

    y_rel = n * (
        l
        + ((1.0 - t2 + eta2) * l3 / 6.0)
        + ((5.0 - 18.0 * t2 + (t2 ** 2) + 14.0 * eta2 - 58.0 * t2 * eta2) * l5 / 120.0)
    )

    x_ign = 10000000.0 + x_rel
    y_ign = (faja * 1000000.0) + 500000.0 + y_rel

    return round(x_ign, 2), round(y_ign, 2), faja


def latlon_to_utm(lat: float, lon: float) -> Tuple[float, float, int, str]:
    """Convierte Lat/Lon WGS84 a Coordenadas Planas UTM (hemisferio Norte y Sur)."""
    zone = max(1, min(60, int((lon + 180.0) / 6.0) + 1))
    band = "S" if lat < 0 else "N"
    lon0 = (zone - 1) * 6.0 - 180.0 + 3.0

    phi = math.radians(lat)
    lambda_rad = math.radians(lon)
    lambda0 = math.radians(lon0)
    d_lambda = lambda_rad - lambda0

    k0 = 0.9996
    n = A_WGS84 / math.sqrt(1.0 - E2_WGS84 * (math.sin(phi) ** 2))
    t = math.tan(phi)
    t2 = t ** 2
    eta2 = E_PRIME2 * (math.cos(phi) ** 2)

    m0 = A_WGS84 * (
        (1.0 - E2_WGS84 / 4.0 - 3.0 * (E2_WGS84 ** 2) / 64.0) * phi
        - (3.0 * E2_WGS84 / 8.0 + 3.0 * (E2_WGS84 ** 2) / 32.0) * math.sin(2.0 * phi)
        + (15.0 * (E2_WGS84 ** 2) / 256.0) * math.sin(4.0 * phi)
    )

    cos_phi = math.cos(phi)
    l = d_lambda * cos_phi
    l2 = l ** 2
    l4 = l ** 4

    x_rel = m0 + n * t * (l2 / 2.0 + (5.0 - t2 + 9.0 * eta2) * l4 / 24.0)
    y_rel = n * (l + (1.0 - t2 + eta2) * (l ** 3) / 6.0)

    x_utm = 10000000.0 + (x_rel * k0) if lat < 0 else x_rel * k0
    y_utm = 500000.0 + (y_rel * k0)

    return round(x_utm, 2), round(y_utm, 2), zone, band


def format_dms(deg_decimal: float, is_lat: bool) -> str:
    """Convierte grados decimales a formato sexagesimal (DMS) con dirección cardinal."""
    direction = ("S" if deg_decimal < 0 else "N") if is_lat else ("W" if deg_decimal < 0 else "E")
    val = abs(deg_decimal)
    d = int(val)
    m = int((val - d) * 60.0)
    s = round(((val - d) * 60.0 - m) * 60.0, 2)
    return f"{d}° {m:02d}' {s:05.2f}\" {direction}"


def estimate_geoid_undulation(lat: float, lon: float) -> float:
    """
    Aproximación analítica multi-cuenca de la ondulación geoidal N (GEOIDE-Ar 16 / EGM2008)
    en metros, calibrada sobre puntos de control de Argentina:
      - NOA (-22.5, -63.8) ≈ +33 m
      - Cuyo / Malargüe (-35.6, -69.2) ≈ +30 m
      - Neuquén / Vaca Muerta (-38.3, -68.8) ≈ +26 m
      - PBA (-36.0, -60.0) ≈ +17 m
      - Golfo San Jorge (-45.8, -67.6) ≈ +15 m
      - Cuenca Austral (-51.7, -69.5) ≈ +12 m
    """
    # Superficie regional suave centrada en (-38.0, -66.0) ajustada por mínimos cuadrados
    dlat = lat - (-38.0)
    dlon = lon - (-66.0)
    n_approx = (
        23.2
        + 0.62 * dlat
        - 0.72 * dlon
        - 0.006 * (dlat ** 2)
        + 0.45 * math.sin(math.radians(dlat * 6.0)) * math.cos(math.radians(dlon * 5.0))
    )
    # Acotar a rango físico razonable para Sudamérica / uso global orientativo
    return round(max(-105.0, min(85.0, n_approx)), 2)


def estimate_magnetic_declination(lat: float, lon: float) -> Tuple[float, str]:
    """
    Aproximación regional WMM-2025/2026 de la declinación magnética (Norte Geográfico vs.
    Norte Magnético) en las cuencas petroleras argentinas:
      - NOA (-22.5, -63.8) ≈ -11.5° W
      - PBA (-36.0, -60.0) ≈ -9.0° W
      - Neuquén / Vaca Muerta (-38.3, -68.8) ≈ +0.5° E
      - Golfo San Jorge (-45.8, -67.6) ≈ +4.5° E
      - Cuenca Austral (-51.7, -69.5) ≈ +9.0° E
    Retorna: (magnitud_en_grados, "E" | "W")
    """
    dlat = lat - (-38.0)
    dlon = lon - (-66.0)
    decl_signed = -1.8 - 0.50 * dlat - 0.85 * dlon - 0.008 * dlat * dlon
    decl_signed = max(-35.0, min(35.0, decl_signed))
    direction = "E" if decl_signed >= 0 else "W"
    return round(abs(decl_signed), 2), direction


def compute_meridian_convergence(lat: float, lon: float, faja: int) -> float:
    """Calcula la convergencia de meridianos gamma = d_lambda * sin(phi) en grados."""
    lon0 = MERIDIANOS_FAJAS.get(faja, -60.0)
    gamma_deg = (lon - lon0) * math.sin(math.radians(lat))
    return round(gamma_deg, 3)


def compute_geodetic_summary(lat: float, lon: float, elevation_m: float) -> Dict[str, Any]:
    """Genera la ficha geodésica integral para ingeniería de superficie Oil & Gas."""
    x_posgar, y_posgar, faja = latlon_to_gauss_kruger_posgar(lat, lon)
    epsg_posgar = 5342 + faja  # EPSG:5343 (Faja 1) a EPSG:5349 (Faja 7)
    x_utm, y_utm, utm_zone, utm_band = latlon_to_utm(lat, lon)
    epsg_utm = f"EPSG:{32600 + utm_zone}" if lat >= 0 else f"EPSG:{32700 + utm_zone}"

    geoid_n = estimate_geoid_undulation(lat, lon)
    h_ellipsoid = round(elevation_m + geoid_n, 2)
    mag_decl, mag_dir = estimate_magnetic_declination(lat, lon)
    convergence = compute_meridian_convergence(lat, lon, faja)
    basin = detect_hydrocarbon_basin(lat, lon)

    return {
        "datum_oficial": "POSGAR 2007 / WGS84 (Marco de Referencia Geodésico Nacional IGN)",
        "cuenca_hidrocarburifera": basin,
        "alcance_tecnico": (
            "Prefactibilidad matemática sobre elipsoide GRS80 y aproximación multi-cuenca de geoide/WMM. "
            "No reemplaza relevamientos LiDAR/dron, topografía GNSS RTK, ingeniería de detalle ni actos de mensura legal (Ley Nacional 26.209)."
        ),
        "lat_dms": format_dms(lat, is_lat=True),
        "lon_dms": format_dms(lon, is_lat=False),
        "lat_decimal": lat,
        "lon_decimal": lon,
        "gauss_kruger": {
            "faja": faja,
            "meridiano_central": MERIDIANOS_FAJAS.get(faja, -60.0),
            "coordenada_x_norte_m": x_posgar,
            "coordenada_y_este_m": y_posgar,
            "epsg_code": f"EPSG:{epsg_posgar}",
            "descripcion": f"POSGAR 2007 / Argentina Faja {faja} (EPSG:{epsg_posgar})",
        },
        "utm": {
            "zona": f"{utm_zone}{utm_band}",
            "coordenada_x_norte_m": x_utm,
            "coordenada_y_este_m": y_utm,
            "epsg_code": epsg_utm,
        },
        "altimetria_geodesica": {
            "cota_ortometrica_h_msnm": elevation_m,
            "ondulacion_geoidal_n_m": geoid_n,
            "altura_elipsoidal_h_m": h_ellipsoid,
            "modelo_geoide": "Aprox. Multi-Cuenca GEOIDE-Ar 16 / EGM2008",
            "descripcion": f"H = {elevation_m} msnm, N = {geoid_n:+} m → h = {h_ellipsoid} m (elipsoidal)",
        },
        "parametros_orientacion": {
            "declinacion_magnetica_deg": mag_decl,
            "declinacion_direccion": mag_dir,
            "declinacion_str": f"{mag_decl}° {mag_dir} (WMM aprox.)",
            "convergencia_meridianos_deg": convergence,
            "convergencia_str": f"{convergence:+.3f}°",
        },
    }
