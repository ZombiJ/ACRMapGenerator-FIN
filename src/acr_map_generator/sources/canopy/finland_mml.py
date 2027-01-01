"""Canopy height of Finland (1 m) measured from the NLS's open 0.5 p laser scanning: its surface (the highest point of each
cell, any class but noise: tree tops, roofs) minus the NLS's 2 m elevation model (the ground), as Wales's DSM - DTM.

The 0.5 p point cloud is too thin to tell trees apart in the points themselves (process/scenery.thin), but a height map
from it is measured, not estimated: process/tree_heights.py takes a country's canopy before the worldwide satellite
estimate, finds a tree at each peak and tells the roofs from the trees with that estimate beside it. Also the canopy
step's trees over the road (process/canopy.py).

With the API key (sources/mml.py). The surface is made once per 3 x 3 km sheet and kept beside the sheet's file
(<project>/_cache/lidar/mml_05/<sheet>_dsm1m.tif): about one point a square metre leaves a third of the 1 m cells without
a point, so an empty cell takes the highest of its eight neighbours (a crown's gap is filled, open ground keeps its
ground's height); a cell with none around stays empty. Where a sheet has no laser data yet, no canopy there.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from ...core import warp
from ...core.area import Area
from ...core.registry import SourceInfo, register
from .. import mml

RES = 1.0  # m: the surface's cells
NOISE = (7, 18)


def surface_grid(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, x0: float, y1: float, n: int, res: float = RES
) -> np.ndarray:
    """The highest point of each cell of an n x n grid from (x0, y1) (north-west corner); an empty cell the highest of
    its eight neighbours; NODATA where none has a point."""
    from scipy import ndimage

    col = np.floor((x - x0) / res).astype(np.int64)
    row = np.floor((y1 - y) / res).astype(np.int64)
    k = (col >= 0) & (col < n) & (row >= 0) & (row < n)
    top = np.full(n * n, -np.inf)
    np.maximum.at(top, row[k] * n + col[k], z[k])
    top = top.reshape(n, n)
    empty = ~np.isfinite(top)
    if empty.any():
        around = ndimage.maximum_filter(top, size=3, mode="constant", cval=-np.inf)
        top = np.where(empty, around, top)
    return np.where(np.isfinite(top), top, warp.NODATA).astype(np.float32)


def sheet_surface(name: str, lidar: Path) -> Path | None:
    """A sheet's surface at RES m, made from its 0.5 p file once (again when the file changes); None: no data there."""
    import rasterio
    from rasterio.transform import from_origin

    from ...core import laz

    f = mml.laser_05(name, lidar)
    if f is None:
        return None
    out = lidar / f"{name}_dsm1m.tif"
    if out.exists() and out.stat().st_mtime >= f.stat().st_mtime:
        return out
    x0, y0, x1, y1 = mml.box(name)
    p = laz.read(f)
    ok = ~np.isin(p.classification, NOISE)
    n = int(round((x1 - x0) / RES))
    grid = surface_grid(np.asarray(p.x)[ok], np.asarray(p.y)[ok], np.asarray(p.z)[ok], x0, y1, n)
    tmp = out.with_suffix(".part.tif")
    with rasterio.open(
        tmp, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs=mml.CRS,
        transform=from_origin(x0, y1, RES, RES), nodata=warp.NODATA, compress="deflate", tiled=True,
    ) as dst:  # fmt: skip
        dst.write(grid, 1)
    tmp.replace(out)
    return out


class FinlandCanopy:
    info = SourceInfo(
        id="fi_mml_chm",
        kind="canopy",
        title="Maanmittauslaitos canopy height (0.5 p laser surface - 2 m elevation model, 1 m)",
        coverage="Finland, with the NLS API key (Settings)",
        licence=mml.LICENCE,
        attribution=mml.ATTRIBUTION,
        url=mml.PAGE,
        country="FI",
        envelope=mml.ENVELOPE,
        crs=mml.CRS,
        res=RES,
    )

    def covers(self, area: Area) -> bool:
        return self.info.covers(area) and mml.api_key() is not None

    def fetch(self, area: Area, out_dir: Path) -> Path:
        raise NotImplementedError("canopy is fetched along the route only: process/canopy.py")

    def fetch_bbox(
        self, bbox: tuple[float, float, float, float], res: float, out: Path, crs: str, quiet: bool = True
    ) -> Path:
        from ..terrain.finland_mml import FinlandMml

        if crs != mml.CRS:
            raise ValueError(f"the NLS canopy is made in {mml.CRS} here, not {crs}")
        lidar = mml.project_cache(out) / "lidar" / "mml_05"
        sheets = [s for name in mml.sheets_over(bbox) if (s := sheet_surface(name, lidar)) is not None]
        if not sheets:
            raise warp.NoData(f"no 0.5 p laser data at the NLS over {bbox}")
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            dsm = warp.write_grid(sheets, bbox, res, crs, Path(tmp) / "dsm.tif")
            dtm = FinlandMml().fetch_bbox(bbox, res, Path(tmp) / "dtm.tif", crs, laser=False)
            return warp.difference(dsm, dtm, out)


register(FinlandCanopy())
