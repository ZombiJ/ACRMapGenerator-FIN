"""Maanmittauslaitos (Finland): the terrain made from the laser scanning's ground points, filled with the 2 m model.

The NLS publishes no model finer than 2 m, but its point clouds hold the ground: where a stage's fine corridor is asked
for (finer than 2 m), each sheet's ground points (classes 2 and 8) are triangulated into a grid once, kept in the
project's cache (<project>/_cache/terrain/mml/), and the corridor is read from those grids, so the road, its ditches, the
crests and the jumps are in the terrain as the laser saw them:
- the 5 p files the user bought (at least 5 points/m², 1 x 1 km), in <project>/_cache/lidar/mml_5p/: a 0.5 m grid;
- else the open 0.5 p point cloud (about 0.5-1 points/m², 3 x 3 km sheets), downloaded with the user's API key: a 1 m grid.
Cells farther than FAR m from a ground point (water, a dense spruce stand with no return) and sheets without data take
the 2 m model (WCS), which is also all of a coarser grid (the stage's base terrain, the vista).

Without an API key the provider covers a stage only where 5 p files are in its folder; the rest of Finland then takes
the worldwide model. Shared parts: sources/mml.py.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

from ...core import warp
from ...core.area import Area
from ...core.registry import SourceInfo, register
from .. import mml

FINE_05 = 1.0  # m: the grid of the 0.5 p points (about a point per m² on the ground in the open)
FINE_5P = 0.5  # m: of the 5 p points
FAR = 6.0  # m from the nearest ground point beyond which a cell is left to the 2 m model
CHUNK = 500.0  # m: the ground is triangulated this much at a time
MARGIN = 25.0  # m of points taken around a chunk, so its edges are triangulated as inside
GROUND = (2, 8)


def _bbox_3067(bbox: tuple[float, float, float, float], crs: str) -> tuple[float, float, float, float]:
    return bbox if crs == mml.CRS else transform_bounds(crs, mml.CRS, *bbox, densify_pts=21)


def ground_grid(x: np.ndarray, y: np.ndarray, z: np.ndarray, bbox: tuple[float, float, float, float], res: float):
    """The ground heights on a grid over bbox (ETRS-TM35FIN) at res m from ground points: each cell's points averaged,
    the cells between triangulated (linear), NODATA farther than FAR m from a point. float32 (rows from the north)."""
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import cKDTree

    x0, y0, x1, y1 = bbox
    w, h = round((x1 - x0) / res), round((y1 - y0) / res)
    grid = np.full((h, w), warp.NODATA, np.float32)
    # the cell means first: the points thinned to one a cell, where most cells of a dense file hold several
    col = np.floor((x - x0) / res).astype(np.int64)
    row = np.floor((y1 - y) / res).astype(np.int64)
    k = (col >= -MARGIN / res) & (col < w + MARGIN / res) & (row >= -MARGIN / res) & (row < h + MARGIN / res)
    col, row, z = col[k], row[k], z[k]
    if not len(z):
        return grid
    pad = int(math.ceil(MARGIN / res))
    wide = w + 2 * pad
    idx = (row + pad) * wide + (col + pad)
    uniq, inv = np.unique(idx, return_inverse=True)
    zs = np.bincount(inv, z.astype(np.float64)) / np.bincount(inv)
    pr, pc = uniq // wide - pad, uniq % wide - pad
    px, py = x0 + (pc + 0.5) * res, y1 - (pr + 0.5) * res
    n = int(math.ceil(CHUNK / res))

    def chunk(r0: int, c0: int) -> None:
        r1, c1 = min(r0 + n, h), min(c0 + n, w)
        near = (pr >= r0 - pad) & (pr < r1 + pad) & (pc >= c0 - pad) & (pc < c1 + pad)
        if near.sum() < 3:
            return
        xs, ys, vs = px[near], py[near], zs[near]
        cx, cy = np.meshgrid(x0 + (np.arange(c0, c1) + 0.5) * res, y1 - (np.arange(r0, r1) + 0.5) * res)
        try:
            f = LinearNDInterpolator(np.column_stack([xs, ys]), vs)
        except Exception:  # noqa: BLE001 - collinear points (a thin strip): the 2 m model there
            return
        v = f(cx, cy)
        d, _ = cKDTree(np.column_stack([xs, ys])).query(
            np.column_stack([cx.ravel(), cy.ravel()]), k=1, distance_upper_bound=FAR + res
        )
        v[(d.reshape(v.shape) > FAR) | ~np.isfinite(v)] = warp.NODATA
        grid[r0:r1, c0:c1] = v.astype(np.float32)  # chunks do not overlap: each thread its own cells

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 1))) as pool:
        list(pool.map(lambda rc: chunk(*rc), [(r0, c0) for r0 in range(0, h, n) for c0 in range(0, w, n)]))
    return grid


def _write_grid(out: Path, grid: np.ndarray, bbox, res: float) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    profile = {
        "driver": "GTiff", "width": grid.shape[1], "height": grid.shape[0], "count": 1, "dtype": "float32",
        "crs": mml.CRS, "transform": from_origin(bbox[0], bbox[3], res, res), "nodata": warp.NODATA,
        "compress": "deflate", "predictor": 3, "tiled": True,
    }  # fmt: skip
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(grid, 1)
    tmp.replace(out)
    return out


def ground_points(laz_file: Path, cache: Path) -> np.ndarray:
    """A file's ground points (classes 2 and 8) as x, y, z rows (float64, ETRS-TM35FIN), read from the LAZ once and kept
    in the cache beside it (again when the file changes): a corridor tile then reads them in a fraction of a second."""
    from ...core import laz

    st = laz_file.stat()
    tag = hashlib.sha1(f"{laz_file.name}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:10]
    out = cache / f"{laz_file.stem}_ground_{tag}.npz"
    if out.exists():
        with np.load(out) as z:
            return np.column_stack([z["x"] + z["x0"], z["y"] + z["y0"], z["z"].astype(np.float64)])
    for old in cache.glob(f"{laz_file.stem}_ground_*.npz"):
        old.unlink(missing_ok=True)
    p = laz.read(laz_file)
    g = np.isin(p.classification, GROUND)
    x, y, z = p.x[g], p.y[g], p.z[g]
    x0, y0 = (math.floor(v.min()) if len(v) else 0.0 for v in (x, y))
    cache.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.npz")
    np.savez(tmp, x=(x - x0).astype(np.float32), y=(y - y0).astype(np.float32), z=z.astype(np.float32), x0=x0, y0=y0)
    tmp.replace(out)
    return np.column_stack([x, y, z])


def _inside(pts: np.ndarray, b, pad: float = 0.0) -> np.ndarray:
    return (pts[:, 0] >= b[0] - pad) & (pts[:, 0] < b[2] + pad) & (pts[:, 1] >= b[1] - pad) & (pts[:, 1] < b[3] + pad)


def _five_p_over(bbox3067, there: Path | None) -> list[Path]:
    from ...core import laz

    out = []
    for f in mml.five_p_files(there):
        try:
            b = laz.bounds(f)
        except (OSError, ValueError):
            continue
        if b[0] < bbox3067[2] and bbox3067[0] < b[2] and b[1] < bbox3067[3] and bbox3067[1] < b[3]:
            out.append(f)
    return out


def covered(sheet_box, asked, boxes, step: float = 100.0) -> bool:
    """Whether the boxes hold all of sheet_box that lies in `asked` (checked on a step m lattice)."""
    x0, y0 = max(sheet_box[0], asked[0]), max(sheet_box[1], asked[1])
    x1, y1 = min(sheet_box[2], asked[2]), min(sheet_box[3], asked[3])
    if x0 >= x1 or y0 >= y1:
        return True
    if not boxes:
        return False
    gx, gy = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
    gx, gy = gx.ravel(), gy.ravel()
    inside = np.zeros(len(gx), bool)
    for bx0, by0, bx1, by1 in boxes:
        inside |= (gx >= bx0) & (gx <= bx1) & (gy >= by0) & (gy <= by1)
    return bool(inside.all())


class FinlandMml:
    info = SourceInfo(
        id="fi_mml_lidar",
        kind="terrain",
        title="Maanmittauslaitos laser scanning ground + 2 m elevation model (Finland)",
        res=FINE_05,
        coverage="Finland, with the NLS API key (Settings) or the 5 p files in the project's _cache/lidar/mml_5p/",
        licence=mml.LICENCE,
        attribution=mml.ATTRIBUTION,
        url=mml.PAGE,
        country="FI",
        envelope=mml.ENVELOPE,
    )
    fine_profile = True  # the road's height kept as the laser has it (process/centreline.profile_params)

    def covers(self, area: Area) -> bool:
        if not self.info.covers(area):
            return False
        return mml.api_key() is not None or bool(self.state(area))

    def state(self, area: Area) -> list[str]:
        """The 5 p files a stage there is built from: one added makes its steps out of date (pipeline)."""
        return [f.name for f in _five_p_over(_bbox_3067(area.projected_bbox(), area.crs), area.root)]

    def res_at(self, area: Area) -> float:
        """The cell size of the ground grid at a stage: 0.5 m where the 5 p files are (process/corridor.coarse_note)."""
        return FINE_5P if self.state(area) else FINE_05

    def fetch(self, area: Area, out_dir: Path) -> Path:
        out = out_dir / f"{self.info.id}.tif"
        # the stage's whole area from the 2 m model: the laser's ground only where the corridor step asks (its
        # points are downloaded per 3 km sheet, and the area can hold a hundred of them)
        return self.fetch_bbox(area.projected_bbox(), area.resolution, out, area.crs, quiet=False, laser=False)

    def gives_footprints(self, area: Area) -> bool:
        """Whether footprints() has the buildings' outlines for a stage: with the key (process/footprints.source)."""
        return mml.api_key() is not None and area.crs == mml.CRS

    def footprints(self, bbox: tuple[float, float, float, float], crs: str, there: Path | None) -> list[dict]:
        """The buildings' outlines over a bbox in `crs` (process/footprints.py): the topographic database's, with the
        key; none without it."""
        if mml.api_key() is None or crs != mml.CRS:
            return []
        return mml.buildings(bbox, there)

    def fetch_bbox(
        self,
        bbox: tuple[float, float, float, float],
        res: float,
        out: Path,
        crs: str,
        quiet: bool = True,
        laser: bool = True,
    ) -> Path:
        b = _bbox_3067(bbox, crs)
        cache = mml.project_cache(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            sources: list[Path] = []
            if laser and res < 2.0 and (g := self._laser_grid(b, cache, out, Path(tmp) / "laser.tif", quiet)):
                sources.append(g)
            if mml.api_key():
                sources += self._dem_tiles(b, res, cache / "terrain" / "mml" / "dem")
            if not sources:
                from .copernicus_dem import CopernicusDem

                return CopernicusDem().fetch_bbox(bbox, res, out, crs)
            try:
                warp.write_grid(sources, bbox, res, crs, out)
            except warp.NoData:
                return warp.write_empty(out, bbox, res, crs)
            with rasterio.open(out) as src:
                a = src.read(1)
            if (a == warp.NODATA).any():  # beyond Finland's data (the sea, across a border)
                from .copernicus_dem import CopernicusDem

                fill = Path(tmp) / "fill.tif"
                try:
                    CopernicusDem().fetch_bbox(bbox, res, fill, crs)
                    with rasterio.open(fill) as src:
                        a = np.where(a == warp.NODATA, src.read(1), a)
                    warp._write(out, a.astype(np.float32), bbox, res, crs)
                except Exception:  # noqa: BLE001 - the sea has nothing either: left empty
                    pass
        return out

    def _laser_grid(self, b, cache: Path, out: Path, grid_file: Path, quiet: bool) -> Path | None:
        """The ground grid over b from the laser points, into grid_file: the 5 p files' points where they lie, the 0.5
        p sheets' elsewhere (where the key is set). None: no ground point there."""
        from ...core import laz

        points_dir = cache / "terrain" / "mml"
        parts = []
        five = _five_p_over(b, out)
        five_boxes = [laz.bounds(f) for f in five]
        for f in five:
            pts = ground_points(f, points_dir)
            parts.append(pts[_inside(pts, b, MARGIN)])
        if mml.api_key():
            lidar = cache / "lidar" / "mml_05"
            for name in mml.sheets_over((b[0] - MARGIN, b[1] - MARGIN, b[2] + MARGIN, b[3] + MARGIN)):
                if covered(mml.box(name), b, five_boxes):
                    continue  # the 5 p files hold all of it that is asked for
                f = mml.laser_05(name, lidar)
                if f is None:
                    if not quiet:
                        print(f"  {name}: no 0.5 p laser data at the NLS yet; the 2 m model there")
                    continue
                pts = ground_points(f, points_dir)
                keep = _inside(pts, b, MARGIN)
                for fb in five_boxes:  # the 5 p points there instead
                    keep &= ~_inside(pts, fb)
                parts.append(pts[keep])
        pts = np.concatenate(parts) if parts else np.empty((0, 3))
        if len(pts) < 3:
            return None
        res = FINE_5P if five else FINE_05
        gb = (math.floor(b[0] / res) * res, math.floor(b[1] / res) * res, math.ceil(b[2] / res) * res,
              math.ceil(b[3] / res) * res)  # fmt: skip
        return _write_grid(grid_file, ground_grid(pts[:, 0], pts[:, 1], pts[:, 2], gb, res), gb, res)

    def _dem_tiles(self, b, res: float, folder: Path) -> list[Path]:
        """The 2 m model over b in DEM_MAX_M squares (kept), at the coarsest of its steps no coarser than res."""
        step = max(s for s in mml.DEM_STEPS if s <= max(res, 2))
        scale = 2 / step
        size = mml.DEM_MAX_M
        out = []
        for i in range(int(b[0] // size), int((b[2] - 1e-6) // size) + 1):
            for j in range(int(b[1] // size), int((b[3] - 1e-6) // size) + 1):
                f = folder / f"dem2m_{step}m_{i}_{j}.tif"
                if not f.exists():
                    try:
                        mml.wcs_tiff("korkeusmalli_2m", (i * size, j * size, (i + 1) * size, (j + 1) * size), f, scale)
                    except RuntimeError as e:
                        if "refused" in str(e):
                            raise
                        continue  # beyond the model (the sea): others fill
                out.append(f)
        return out


register(FinlandMml())
