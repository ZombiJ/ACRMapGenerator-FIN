"""Maanmittauslaitos colour orthophoto (Finland, 50 cm) via the NLS WCS, with the user's API key (sources/mml.py).

Used as ground colour for the stage (export/ground_bake.py), fetched tile by tile around the route
(process/imagery.py). The WCS gives at most ORTHO_MAX_M of ground per request, so a larger tile is put together from
pieces. No map background: the app's map would have to carry the key in its tile URLs. Without the key the provider
does not cover the stage, and the imagery comes from the next one that does (Sentinel-2). Licence: CC BY 4.0.
"""

from __future__ import annotations

import io
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import requests

from ...core.area import Area
from ...core.registry import SourceInfo, register
from .. import mml

COVERAGE = "ortokuva_vari"
NATIVE_RES = 0.5  # m
TRIES = 3


def pieces(bbox: tuple[float, float, float, float], most: float = mml.ORTHO_MAX_M) -> list[tuple[float, ...]]:
    """The bbox cut into an even grid of boxes no wider or taller than `most` m."""
    minx, miny, maxx, maxy = bbox
    nx, ny = max(1, math.ceil((maxx - minx) / most)), max(1, math.ceil((maxy - miny) / most))
    xs, ys = np.linspace(minx, maxx, nx + 1), np.linspace(miny, maxy, ny + 1)
    return [(xs[i], ys[j], xs[i + 1], ys[j + 1]) for j in range(ny) for i in range(nx)]


class FinlandMmlOrtho:
    info = SourceInfo(
        id="fi_mml_orto",
        kind="imagery",
        title="Maanmittauslaitos orthophoto (Finland, 50 cm)",
        coverage="Finland, with the NLS API key (Settings)",
        licence=mml.LICENCE,
        attribution=mml.ATTRIBUTION,
        url=mml.PAGE,
        country="FI",
        envelope=mml.ENVELOPE,
        crs=mml.CRS,
        res=NATIVE_RES,
    )

    def covers(self, area: Area) -> bool:
        return self.info.covers(area) and mml.api_key() is not None

    def fetch(self, area: Area, out_dir: Path) -> Path:
        raise NotImplementedError("imagery is fetched per tile around the route: see process/imagery.py")

    def fetch_jpeg(self, bbox: tuple[float, float, float, float], px: int, crs: str | None = None) -> bytes:
        """JPEG of an ETRS-TM35FIN bbox (minx, miny, maxx, maxy) at px x px, north up."""
        import rasterio
        from PIL import Image
        from rasterio.enums import Resampling
        from rasterio.transform import from_bounds
        from rasterio.warp import reproject

        if (crs or mml.CRS) != mml.CRS:
            raise ValueError(f"the NLS orthophoto is asked for in {mml.CRS} here, not {crs}")
        res = (bbox[2] - bbox[0]) / px
        scale = min(1.0, NATIVE_RES / res)  # never finer than the photo; a coarser tier asks for fewer pixels
        dst = np.zeros((3, px, px), np.uint8)
        dst_transform = from_bounds(*bbox, px, px)
        pad = 2 * max(res, NATIVE_RES)  # a little past each piece's edge, so no seam is left between pieces
        with tempfile.TemporaryDirectory(prefix="acrmg_orto_") as tmp:
            for k, p in enumerate(pieces(bbox)):
                ask = (p[0] - pad, p[1] - pad, p[2] + pad, p[3] + pad)
                tif = self._get(ask, Path(tmp) / f"{k}.tif", scale)
                with rasterio.open(tif) as src:
                    band = src.read([1, 2, 3])
                    # pure black reads as "no data" to the warp: lift it a step so dark shade stays
                    band[:, band.max(axis=0) == 0] = 1
                    reproject(
                        band, dst, src_transform=src.transform, src_crs=src.crs, dst_transform=dst_transform,
                        dst_crs=mml.CRS, resampling=Resampling.bilinear, src_nodata=0, dst_nodata=0,
                        init_dest_nodata=False,
                    )  # fmt: skip
        buf = io.BytesIO()
        Image.fromarray(np.moveaxis(dst, 0, -1)).save(buf, format="JPEG", quality=90)
        return buf.getvalue()

    def _get(self, bbox: tuple[float, ...], out: Path, scale: float) -> Path:
        err: Exception | None = None
        for attempt in range(TRIES):
            try:
                return mml.wcs_tiff(COVERAGE, bbox, out, scale)
            except (requests.ConnectionError, requests.Timeout) as e:
                err = e
            except requests.HTTPError as e:
                if e.response is not None and e.response.status_code < 500:
                    raise
                err = e
            time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"the NLS orthophoto failed after {TRIES} tries: {err!r}")


register(FinlandMmlOrtho())
