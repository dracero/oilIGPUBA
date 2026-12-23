import ast
import asyncio
import struct
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx


class TiTilerRasterAdapter:
    """
    Adapter para consumo de grillas numéricas `.npy` desde un servidor raster TiTiler
    (Microsoft Planetary Computer o compatible) sin depender de NumPy ni GDAL.
    """

    def __init__(self, data_url: str):
        self.data_url = data_url.rstrip("/")

    @staticmethod
    def parse_npy_grid(raw: bytes) -> Tuple[List[List[float]], Optional[List[List[int]]]]:
        """
        Decodifica un archivo NumPy (.npy v1/v2) retornado por Planetary Computer TiTiler.
        Reorienta las filas verticalmente para devolver el orden Sur -> Norte (fila 0 = min_lat).
        """
        if len(raw) < 12 or raw[:6] != b"\x93NUMPY":
            raise ValueError("Payload NPY inválido")

        ver_major = raw[6]
        if ver_major == 1:
            hlen = struct.unpack("<H", raw[8:10])[0]
            hdr_start = 10
        else:
            hlen = struct.unpack("<I", raw[8:12])[0]
            hdr_start = 12

        offset = hdr_start + hlen
        header_meta = ast.literal_eval(raw[hdr_start:offset].decode("latin1").strip())
        shape = tuple(int(x) for x in header_meta["shape"])
        descr = str(header_meta["descr"])

        if "f4" in descr:
            fmt_char, esize = "f", 4
        elif "f8" in descr:
            fmt_char, esize = "d", 8
        elif "i2" in descr:
            fmt_char, esize = "h", 2
        elif "u2" in descr:
            fmt_char, esize = "H", 2
        else:
            fmt_char, esize = "B", 1

        endian = ">" if descr.startswith(">") else "<"
        bands = shape[0] if len(shape) == 3 else 1
        rows, cols = (shape[1], shape[2]) if len(shape) == 3 else (shape[0], shape[1])
        total = bands * rows * cols
        vals = struct.unpack(f"{endian}{total}{fmt_char}", raw[offset : offset + total * esize])

        plane_size = rows * cols
        band0 = [[float(vals[r * cols + c]) for c in range(cols)] for r in range(rows)]
        band1 = (
            [[int(vals[plane_size + r * cols + c]) for c in range(cols)] for r in range(rows)]
            if bands > 1
            else None
        )

        return list(reversed(band0)), (list(reversed(band1)) if band1 is not None else None)

    async def fetch_merged_grid(
        self,
        client: httpx.AsyncClient,
        collection: str,
        features: List[Dict[str, Any]],
        asset: str,
        bbox: List[float],
        size_n: int,
        valid_fn: Callable[[float, int], bool],
    ) -> Tuple[List[List[Optional[float]]], List[List[bool]]]:
        """
        Descarga en paralelo los `.npy` de todos los tiles que cruzan `bbox` y los fusiona
        celda a celda preservando los valores válidos en fronteras de cuadrángulos.
        """
        grid: List[List[Optional[float]]] = [[None] * size_n for _ in range(size_n)]
        mask_ok: List[List[bool]] = [[False] * size_n for _ in range(size_n)]
        if not features:
            return grid, mask_ok

        urls = [
            (
                f"{self.data_url}/item/bbox/{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}"
                f"/{size_n}x{size_n}.npy?collection={collection}&item={f['id']}&assets={asset}"
            )
            for f in features[:4]
        ]
        responses = await asyncio.gather(*[client.get(u) for u in urls], return_exceptions=True)

        for resp in responses:
            if isinstance(resp, Exception) or resp.status_code != 200:
                continue
            try:
                vals, bmask = self.parse_npy_grid(resp.content)
            except Exception:
                continue

            for r in range(min(size_n, len(vals))):
                for c in range(min(size_n, len(vals[r]))):
                    if mask_ok[r][c]:
                        continue
                    v = vals[r][c]
                    m = bmask[r][c] if bmask is not None else 255
                    if valid_fn(v, m):
                        grid[r][c] = v
                        mask_ok[r][c] = True

        return grid, mask_ok

    @staticmethod
    def fill_dem_grid_17x17(
        dem_vals: List[List[Optional[float]]],
        dem_mask: List[List[bool]],
        water_mask_17: List[List[int]],
        has_dem_items: bool,
    ) -> Tuple[List[List[float]], int]:
        """
        Construye la grilla float 17x17 sin huecos a partir de Copernicus DEM real:
        - Nodata sobre agua marina / nivel del mar (min_valid <= 6 m) -> 0.0 m.
        - Huecos terrestres puntuales -> media iterativa de 8 vecinos válidos.
        """
        n = len(dem_vals)
        valid_vals = [
            dem_vals[r][c]
            for r in range(n)
            for c in range(n)
            if dem_mask[r][c] and dem_vals[r][c] is not None
        ]
        if not has_dem_items or not valid_vals:
            return [[0.0] * n for _ in range(n)], 0

        min_valid = min(valid_vals)
        out: List[List[Optional[float]]] = [
            [dem_vals[r][c] if dem_mask[r][c] else None for c in range(n)]
            for r in range(n)
        ]

        if min_valid <= 6.0:
            for r in range(n):
                for c in range(n):
                    if out[r][c] is None and water_mask_17[r][c] == 2:
                        out[r][c] = 0.0

        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        for _ in range(6):
            missing = False
            next_out = [row[:] for row in out]
            for r in range(n):
                for c in range(n):
                    if out[r][c] is not None:
                        continue
                    missing = True
                    nbs = [
                        out[r + dr][c + dc]
                        for dr, dc in offsets
                        if 0 <= r + dr < n and 0 <= c + dc < n and out[r + dr][c + dc] is not None
                    ]
                    if nbs:
                        next_out[r][c] = sum(nbs) / len(nbs)
            out = next_out
            if not missing:
                break

        fallback_z = max(0.0, min_valid) if min_valid > 6.0 else 0.0
        final_grid = [
            [round(float(out[r][c] if out[r][c] is not None else fallback_z), 2) for c in range(n)]
            for r in range(n)
        ]
        return final_grid, len(valid_vals)


parse_npy_grid = TiTilerRasterAdapter.parse_npy_grid
fill_dem_grid_17x17 = TiTilerRasterAdapter.fill_dem_grid_17x17
