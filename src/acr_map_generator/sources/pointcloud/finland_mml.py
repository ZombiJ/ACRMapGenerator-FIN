"""Maanmittauslaitos (Finland) classified laser scanning point clouds, read along the road (process/pointcloud.py).

Two providers, the denser first (select() takes the first that covers a stage):
- fi_mml_5p: the 5 p files (at least 5 points/m², 1 x 1 km, LAZ 1.2 / 1.4) the user bought from the NLS and put in
  <project>/_cache/lidar/mml_5p/ (they are not in the open services). Dense enough for the trees and buildings too.
  Where the files leave a gap and the API key is set, the 0.5 p sheets fill it.
- fi_mml_05: the open 0.5 p point cloud (0.5-1 points/m², 3 x 3 km sheets, the newest scanning), downloaded whole with
  the user's API key into <project>/_cache/lidar/mml_05/ (70-100 MB a sheet), once.
The files have no spatial index (not COPC): core/laz.py reads them. Shared parts: sources/mml.py; the terrain made
from the same ground points: sources/terrain/finland_mml.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ...core import laz
from ...core.area import Area
from ...core.copc import Points
from ...core.registry import SourceInfo, register
from .. import mml
from ..terrain.finland_mml import covered

SHEET_05 = "mml05:"  # a tile's url: this and the sheet's name (downloaded when read)


def _near(box: tuple[float, float, float, float], pts: np.ndarray, band: float) -> bool:
    dx = np.maximum(np.maximum(box[0] - pts[:, 0], pts[:, 0] - box[2]), 0)
    dy = np.maximum(np.maximum(box[1] - pts[:, 1], pts[:, 1] - box[3]), 0)
    return bool((np.hypot(dx, dy) <= band).any())


def _five_p(bbox: tuple[float, float, float, float], there: Path | None) -> list[tuple[Path, tuple]]:
    out = []
    for f in mml.five_p_files(there):
        try:
            b = laz.bounds(f)
        except (OSError, ValueError):
            continue
        if b[0] < bbox[2] and bbox[0] < b[2] and b[1] < bbox[3] and bbox[1] < b[3]:
            out.append((f, b))
    return out


def _sheets_05(bbox, boxes: list[tuple]) -> list[dict]:
    """The 0.5 p sheets over bbox that the boxes (of 5 p files) do not hold."""
    if mml.api_key() is None:
        return []
    return [{"name": n, "url": SHEET_05 + n} for n in mml.sheets_over(bbox) if not covered(mml.box(n), bbox, boxes)]


class _MmlPoints:
    info: SourceInfo

    def fetch(self, area: Area, out_dir: Path) -> Path:
        raise NotImplementedError("the point cloud is read along the road only: process/pointcloud.py")

    def read_near(self, tile_url: str, pts: np.ndarray, band: float, cache: Path) -> tuple[Points, dict]:
        cost = {"chunks": 1, "requests": 0, "bytes": 0, "cached": 1}
        if tile_url.startswith(SHEET_05):
            name = tile_url[len(SHEET_05) :]
            if not _near(mml.box(name), pts, band):
                return Points.concat([]), {**cost, "chunks": 0, "cached": 0}
            folder = cache / "mml_05"
            had = (folder / f"{name}.laz").exists()
            f = mml.laser_05(name, folder)
            if f is None:
                return Points.concat([]), {**cost, "chunks": 0, "cached": 0}
            if not had:
                cost.update(requests=1, bytes=f.stat().st_size, cached=0)
        else:
            f = Path(tile_url)
            if not _near(laz.bounds(f), pts, band):
                return Points.concat([]), {**cost, "chunks": 0, "cached": 0}
        return laz.near_kept(f, pts, band, cache / "near"), cost

    def download(self, tile_url: str, pts: np.ndarray, band: float, cache: Path) -> bool:
        """A 0.5 p sheet into the cache when pts come within band m of it (process/pointcloud.fetch_for_scenery)."""
        if not tile_url.startswith(SHEET_05):
            return False
        name = tile_url[len(SHEET_05) :]
        folder = cache / "mml_05"
        if (folder / f"{name}.laz").exists() or not _near(mml.box(name), pts, band):
            return False
        return mml.laser_05(name, folder) is not None


class FinlandFiveP(_MmlPoints):
    info = SourceInfo(
        id="fi_mml_5p",
        kind="pointcloud",
        title="Maanmittauslaitos laser scanning 5 p (Finland, the user's files, LAZ per 1 km block)",
        coverage="Finland, where its files are in the project's _cache/lidar/mml_5p/",
        licence=mml.LICENCE,
        attribution=mml.ATTRIBUTION,
        url="https://www.maanmittauslaitos.fi/en/maps-and-spatial-data/datasets-and-interfaces/product-descriptions/laser-scanning-data-5-p",
        country="FI",
        by_hand=True,
        envelope=mml.ENVELOPE,
        crs=mml.CRS,
        density=5.0,  # at least, as stated
        # the scenery's default (4) kept: not yet measured along a road in a 5 p file (#207: Estonia's 4 stated came
        # out 3.7 on a road, and it took its own 3)
        min_density=4.0,
        # classes: not stated here (no 5 p file read yet), so checked on the points at build
    )

    def covers(self, area: Area) -> bool:
        return self.info.covers(area) and bool(self.state(area))

    def state(self, area: Area) -> list[str]:
        return [f.name for f, _ in _five_p(area.projected_bbox(), area.root)]

    def whole_files(self, area: Area) -> list[Path]:
        return [f for f, _ in _five_p(area.projected_bbox(), area.root)]

    def tiles(self, bbox: tuple[float, float, float, float], cache: Path) -> list[dict]:
        five = _five_p(bbox, cache)
        return [{"name": f.name, "url": str(f)} for f, _ in five] + _sheets_05(bbox, [b for _, b in five])


class FinlandHalfP(_MmlPoints):
    info = SourceInfo(
        id="fi_mml_05",
        kind="pointcloud",
        title="Maanmittauslaitos laser scanning 0.5 p (Finland, LAZ per 3 km sheet, the NLS API key)",
        coverage="Finland where scanned since 2020, with the NLS API key (Settings)",
        licence=mml.LICENCE,
        attribution=mml.ATTRIBUTION,
        url="https://www.maanmittauslaitos.fi/en/maps-and-spatial-data/datasets-and-interfaces/product-descriptions/laser-scanning-data-05-p",
        country="FI",
        envelope=mml.ENVELOPE,
        crs=mml.CRS,
        density=0.5,  # as stated; 1.1 in the sheet N4133H1 (0.35 of it ground)
        # too thin for trees and buildings from the points (the default 4 kept): the scenery takes the canopy and
        # tree height sources there
        min_density=4.0,
        classes=(2, 3, 4, 5),  # in N4133H1: 1 (382 points), 2, 3, 4, 5; no buildings (6)
    )

    def covers(self, area: Area) -> bool:
        return self.info.covers(area) and mml.api_key() is not None

    def whole_files(self, area: Area) -> list[Path]:
        """The 0.5 p sheets over the stage already downloaded into its project's cache (by the terrain and canopy steps):
        process/tree_cover.py reads them where the land use map may be a wood. Nothing is downloaded for it."""
        folder = mml.project_cache(area.root) / "lidar" / "mml_05"
        return [f for name in mml.sheets_over(area.projected_bbox()) if (f := folder / f"{name}.laz").exists()]

    def tiles(self, bbox: tuple[float, float, float, float], cache: Path) -> list[dict]:
        return _sheets_05(bbox, [])


register(FinlandFiveP())
register(FinlandHalfP())
