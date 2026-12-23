# petroIGPUBA Satelital · Prefactibilidad Oil & Gas, Ductos, Geotecnia y HSE

Plataforma Full-Stack para **screening y prefactibilidad de superficie** en proyectos **Upstream y Midstream (Oil & Gas)** en Argentina y a escala global: locaciones multipozo (*well pads*), trazas de ductos (*pipelines*), caminos de acceso para equipos pesados y plantas de superficie / baterías.

## Capacidades Principales

- **Telemetría satelital real (Microsoft Planetary Computer STAC + OSM):**
  - Copernicus DEM GLO-30 (malla altimétrica local 17×17, curvas de nivel *Marching Squares*, vectores de escurrimiento D8).
  - JRC Global Surface Water (recurrencia histórica de agua >35 años).
  - ESA WorldCover 10m (cobertura real, cuerpos de agua, humedales, bosques, áreas urbanas).
  - Sentinel-2 L2A (`B02`, `B03`, `B04`, `B05`, `B08`, `B11`, `B12`: `NDVI`, `NDWI`, `MNDWI`, `NDBI`, **SWIR B11/B12**, **B04/B02**, **B11/B08** y `NDRE`).
  - Sentinel-1 RTC (retrodispersión radar SAR VV en dB y serie multi-temporal hasta 6 fechas).
- **Screening Exploratorio Preliminar (indicios indirectos, no confirma reservas):**
  - **Datos Públicos Oficiales (Secretaría de Energía de Argentina · WFS):** pozos históricos cercanos (15 km), concesiones/permisos, roca madre y formaciones objetivo por cuenca.
  - **Índices Geológicos Superficiales (VNIR/SWIR + DEM):** alteración de arcillas (`B11/B12`), óxidos de hierro/blanqueamiento (`B04/B02`), ferrosos (`B11/B08`), estrés vegetal (`NDRE`) y coherencia estructural direccional del DEM (con guardrail de validez espectral en agua/urbano/nieve/vegetación densa).
  - **Detección Multi-Temporal de *Oil Seeps* Offshore (Sentinel-1 SAR):** análisis de recurrencia de manchas oscuras (`≤ −19 dB`) en hasta 6 fechas recientes sobre áreas marinas/costeras.
- **Motor geotécnico y movimiento de suelos (*Cut & Fill*):**
  - Pendiente media/máxima, rugosidad (`TRI`), `TWI`, `TPI`, factor erosivo `USLE LS`, orientación (`Aspect`) y profundidad estimada de napa freática.
  - Estimación preliminar de **corte/relleno (`m³`)** para un pad estándar de `120 × 120 m` (`14.400 m²`).
  - Zonificación en 4 clases de constructibilidad: **Plataforma Óptima**, **Explanación Moderada**, **Cañadón / Aluvional** y **Exclusión Crítica**.
- **Motor geodésico nacional (POSGAR 2007 / UTM / WMM):**
  - Fajas Gauss-Krüger 1 a 7 (`EPSG:5343`–`5349`), UTM con soporte hemisferio Norte/Sur (`EPSG:326xx`/`327xx`), DMS, convergencia de meridianos.
  - Aproximaciones calibradas multi-cuenca de ondulación geoidal $N$ (GEOIDE-Ar 16 / EGM2008) y declinación magnética (WMM).
  - Detección automática de cuencas hidrocarburíferas argentinas (Neuquina / Vaca Muerta, Golfo San Jorge, Austral, Cuyana, NOA y Offshore).
- **Pipeline multiagente con Gemini Decision + Rotador de API Keys:**
  1. `GeoExtractorAgent` (STAC Real + DEM + WorldCover + SWIR + Cuenca)
  2. `GeoHazardAgent` (riesgo geohidrológico/aluvional, socavación, estabilidad de taludes, napa somera)
  3. `SiteFeasibilityAgent` (clase de constructibilidad A–D, alertas HSE, viabilidad logística, obras civiles y recomendaciones por tipo de obra)
- **Visor interactivo y exportación CAD/GIS:**
  - Selector de 8 presets en cuencas petroleras argentinas.
  - Herramienta **Trazar Ducto / Croquis** con perfil longitudinal multi-tramo real sobre el DEM.
  - Exportación a **DXF 3D (AutoCAD Civil 3D)** con capas `CURVAS_NIVEL` y `TRAZA_DUCTO_LOCACION`, **KML** (Google Earth) y **GeoJSON**.

## Servidor DEM (Copernicus GLO-30 · Microsoft Planetary Computer)

El proyecto **no levanta un servidor DEM local ni almacena rásteres en disco**. En su lugar, consulta en tiempo real el servicio público remoto de **Microsoft Planetary Computer**, compuesto por dos APIs complementarias:

- **Catálogo STAC (`PLANETARY_STAC_URL`):** `https://planetarycomputer.microsoft.com/api/stac/v1` — descubre qué escenas/cuadrángulos cubren la coordenada solicitada.
- **Servidor raster dinámico TiTiler (`PLANETARY_DATA_URL`):** `https://planetarycomputer.microsoft.com/api/data/v1` — recorta, remuestrea y renderiza al vuelo archivos *Cloud-Optimized GeoTIFF (COG)* alojados en la nube.

El modelo digital de elevación utilizado es **Copernicus DEM GLO-30** (`cop-dem-glo-30`), con resolución espacial aproximada de **~30 m** (1 segundo de arco) y referencia vertical **EGM2008**.

### Endpoints DEM consumidos (`backend/src/services/planetary_stac.py`)

1. **Búsqueda de cuadrángulos STAC** (hasta 4 ítems por consulta):
   ```http
   POST {PLANETARY_STAC_URL}/search
   {"collections": ["cop-dem-glo-30"], "bbox": [min_lon, min_lat, max_lon, max_lat], "limit": 4}
   ```
2. **Descarga de malla numérica `.npy` (17×17):**
   ```http
   GET {PLANETARY_DATA_URL}/item/bbox/{min_lon},{min_lat},{max_lon},{max_lat}/17x17.npy?collection=cop-dem-glo-30&item={ITEM_ID}&assets=data
   ```
3. **Teselas PNG para el visor Leaflet** (escala `terrain` ajustada dinámicamente al relieve local):
   ```http
   GET {PLANETARY_DATA_URL}/item/tiles/WebMercatorQuad/{z}/{x}/{y}@1x?collection=cop-dem-glo-30&item={ITEM_ID}&assets=data&colormap_name=terrain&rescale={min},{max}&format=png
   ```

### Flujo de procesamiento altimétrico en el backend

- **Doble ventana espacial en paralelo:** consulta simultáneamente la **parcela local** (`bbox`, semilado dinámico de `0.85 km` a `2.5 km` según `area_ha`, grilla `17×17`) y el **contexto regional** (`ctx_bbox`, semilado `max(3.8, half_side_km * 3.0)` km, grilla `17×17`).
- **Fusión multi-tile (`_fetch_merged_grid`):** si el área cae en el borde entre hojas 1°×1°, descarga en paralelo hasta 4 cuadrángulos `.npy` y los fusiona celda a celda aceptando solo cotas válidas en `[-500, 9000]` msnm.
- **Decodificador `.npy` puro (`_parse_npy_grid`):** interpreta archivos NumPy v1/v2 directamente con `struct.unpack` (sin `numpy` ni `gdal`) e invierte el orden vertical de filas (TiTiler entrega Norte → Sur; el motor usa Sur → Norte).
- **Relleno de huecos (`_fill_dem_grid_17x17`):** asigna `0.0 m` a píxeles `nodata` sobre agua marina o nivel del mar (`min_valid <= 6.0 m`), e interpola huecos terrestres puntuales mediante hasta 6 pasadas con la media de los 8 vecinos válidos.
- **Derivadas topográficas (`backend/src/services/topography_engine.py`):** a partir de la malla `17×17` calcula cota central, amplitud de relieve (`ΔH`), curvas de nivel *Marching Squares*, pendiente media/máxima, orientación (`Aspect`), rugosidad (`TRI`), posición topográfica (`TPI`), índice de humedad (`TWI`), factor erosivo `USLE LS`, vectores de escurrimiento `D8`, volumen preliminar *Cut & Fill* para un pad de `120 × 120 m` (`14.400 m²`) y perfiles longitudinales (`N-S`, `O-E`, `NO-SE` y traza libre de ducto).

### Colecciones y servicios geoespaciales consultados

| Servicio / Colección | Resolución / Fuente | Activos / Bandas | Uso en petroIGPUBA |
| --- | --- | --- | --- |
| `cop-dem-glo-30` | ~30 m (COG, EGM2008) | `data` (grilla `17×17` `.npy` + tiles PNG) | Altitud, pendientes, curvas de nivel, D8, *Cut & Fill* y perfiles |
| `esa-worldcover` | 10 m (v200 2021) | `map` (grilla `33×33` `.npy`, punto e histograma categórico) | Cobertura real (agua, humedales, bosque, urbano, suelo desnudo) |
| `jrc-gsw` | ~30 m (histórico >35 años) | `occurrence` (`33×33` `.npy` + tiles PNG), `seasonality` | Recurrencia histórica de agua y estacionalidad hídrica |
| `sentinel-2-l2a` | 10–20 m (óptico) | `B02`, `B03`, `B04`, `B05`, `B08`, `B11`, `B12` (punto) | `NDVI`, `NDWI`, `MNDWI`, `NDBI`, `SWIR B11/B12`, `B04/B02`, `B11/B08`, `NDRE` y detección agua/nieve |
| `sentinel-1-rtc` | Radar SAR (RTC) | `vv` (punto en dB, hasta 6 fechas) | Retrodispersión radar VV y detección multi-temporal de *oil seeps* offshore |
| Sec. de Energía AR (WFS) | OGC WFS (`sig.energia.gob.ar`) | Pozos, concesiones y cuencas (`GetFeature`) | Contexto petrolero oficial argentino (pozos cercanos y áreas) |
| Nominatim (OSM) | Vectorial / Toponimia | `reverse?format=jsonv2` (`timeout=2.2s`) | Nombre real de localidad/región y detección costa/tierra firme |

### Tolerancia a fallos y servidor propio

- El cliente HTTP de `planetary_stac.py` opera con `timeout=12.0s` y `max_connections=24` (`max_keepalive_connections=12`).
- Si una hoja o colección devuelve `503` (p. ej. `jrc-gsw` temporalmente saturado), el backend continúa con el resto de las capas disponibles; si no hay respuesta de `cop-dem-glo-30`, `esa-worldcover` ni `jrc-gsw`, marca `data_source_mode = "degraded_offline"`.
- Para apuntar a un servidor **STAC / TiTiler propio** (por ejemplo, sirviendo GeoTIFF locales o datos del IGN en Docker), basta con sobreescribir `PLANETARY_STAC_URL` y `PLANETARY_DATA_URL` en `.env`.

## Variables de Entorno (`.env`)

Definidas y leídas desde `backend/src/config.py`:

| Variable | Default | Descripción |
| --- | --- | --- |
| `PLANETARY_STAC_URL` | `https://planetarycomputer.microsoft.com/api/stac/v1` | URL base del catálogo STAC |
| `PLANETARY_DATA_URL` | `https://planetarycomputer.microsoft.com/api/data/v1` | URL base del servidor raster TiTiler (grillas `.npy` y tiles PNG) |
| `ENERGIA_WFS_URL` | `https://sig.energia.gob.ar/wfsenergia` | Endpoint WFS oficial de la Secretaría de Energía de Argentina |
| `ENERGIA_WFS_TIMEOUT_SEC` | `3.5` | Timeout en segundos para consultas WFS oficiales |
| `ENERGIA_WFS_WELLS_LAYER` | *(auto-descubierta)* | Override opcional del `typeName` de pozos WFS |
| `ENERGIA_WFS_CONCESSIONS_LAYER` | *(auto-descubierta)* | Override opcional del `typeName` de concesiones/áreas WFS |
| `ENERGIA_WFS_BASINS_LAYER` | *(auto-descubierta)* | Override opcional del `typeName` de cuencas WFS |
| `GEMINI_API_KEY` | *(requerida para inferencia remota)* | Una o varias claves Gemini/Google separadas por coma (`GEMINI_API_KEYS`, `GOOGLE_API_KEY` y `*_1`, `*_2` también soportadas) |
| `GEMINI_MODEL` | `gemini-3.6-flash` | Modelo principal de Gemini Decision |
| `GEMINI_FALLBACK_MODELS` | `gemini-2.5-flash,gemini-2.5-flash-lite` | Modelos de respaldo para failover rápido ante `503` o timeout |
| `GEMINI_TIMEOUT_SEC` | `4.5` | Timeout por intento contra la API de Gemini (segundos) |
| `GEMINI_MAX_ATTEMPTS` | `2` | Máximo de intentos por agente en cada evaluación |
| `PORT` | `8000` | Puerto del servidor FastAPI |
| `HOST` | `0.0.0.0` | Interfaz de escucha del servidor FastAPI |

## Alcance y Metrología

Copernicus DEM GLO-30 (referencia vertical EGM2008, error vertical LE90 ~2–4 m), muestreado en grilla `17×17`, y los mosaicos satelitales tienen escala de reconocimiento exploratorio (`1:25.000`–`1:50.000`). **petroIGPUBA es una herramienta de prefactibilidad y screening de gabinete**: no sustituye levantamientos LiDAR/dron, topografía GNSS RTK, estudios geotécnicos de campo ni actos de mensura legal (Ley Nacional 26.209).

## API REST

- `GET /` — Estado general del servicio
- `GET /api/health` — Salud del backend y pool de claves
- `GET /api/keys/status` — Telemetría del rotador de API keys
- `GET /api/presets` — 8 emplazamientos testigo de cuencas petroleras
- `POST /api/analyze` — Ejecuta el pipeline multiagente para `{ lat, lon, site_name, area_ha, facility_type }`

## Instalación y Ejecución

```bash
# Desde /run/media/dracero/DiscoMecanico/AIProjects/oilGas
npm run install:all
npm run dev
```

- **Backend FastAPI:** `http://localhost:8000` (docs en `/docs`)
- **Frontend Astro:** `http://localhost:4321`
