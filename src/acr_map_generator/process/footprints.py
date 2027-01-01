"""Buildings from a country's mapped outlines, for a point cloud that has no building class or is too thin to find them
in ([scenery]). Finland today: the topographic database's outlines (sources/mml.buildings), through the terrain
provider's footprints() (the key's, like the terrain).

Where the buildings stand and how they are shaped is the map's: each outline on a CELL m grid, the cells inside it cut
into oriented rectangles as a found footprint is (process/scenery.rectangles). How high is the point cloud's where it
has points on the roof (MIN_POINTS or more inside the outline: the median of their heights above the ground, kept within
FLOORS_SPAN of what the floors give where the map states them); else, and where that height is not a building's
(H_RANGE), the map's number of floors (FLOOR_M a floor and ROOF_M for the roof; UNKNOWN_H where the map states none).
The median, not the top: the 0.5 p cloud has no building class (its roofs are mostly class 5) and trees over a roof
reach far above it. Measured beside a Finnish stage (N4133H3, 2027-01-01): a one-floor house of 160 m² under trees had
its points' median 3.4 m above the ground and their 90th percentile 14 m; an open one of 65 m², 3.3 and 3.7 m. The ground is the stage's terrain under the outline (its 10th
percentile, as found buildings have).

Used by both steps that write the buildings: process/scenery.py (a point cloud dense enough for trees) and
process/tree_heights.py (the trees from a map of heights, the point cloud too thin).
"""

from __future__ import annotations

import numpy as np

from ..core import registry
from ..core.stage import Stage, pointcloud_cache

CELL = 0.5  # m
FLOOR_M = 3.0
ROOF_M = 1.5
UNKNOWN_H = 4.0  # m: an outline without floors is mostly a shed, a sauna or a barn
MIN_POINTS = 4
H_RANGE = (2.0, 30.0)  # m
FLOORS_SPAN = (-2.0, 3.0)  # m about the floors' height a measured one is kept within
MIN_AREA = 8.0  # m²: smaller outlines (a shelter, a pump house) are left out
NOISE = (7, 18)


def source(stage: Stage):
    """The provider whose outlines the stage's buildings come from, or None."""
    area = getattr(stage, "area", None)
    if area is None:
        return None
    try:
        p = registry.select("terrain", area)
    except (LookupError, ValueError):
        return None
    here = getattr(p, "gives_footprints", None)
    return p if here is not None and here(area) else None


def estimate(floors) -> float:
    """A building's height from its number of floors (None: not stated)."""
    return FLOOR_M * floors + ROOF_M if floors else UNKNOWN_H


def cells_in(ring: np.ndarray, cell: float = CELL) -> np.ndarray:
    """The centres of the cell-grid squares inside a ring (n, 2)."""
    from matplotlib.path import Path as MplPath

    lo, hi = ring.min(0), ring.max(0)
    xs = np.arange(np.floor(lo[0] / cell), np.ceil(hi[0] / cell)) * cell + cell / 2
    ys = np.arange(np.floor(lo[1] / cell), np.ceil(hi[1] / cell)) * cell + cell / 2
    if not len(xs) or not len(ys):
        return np.zeros((0, 2))
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    return pts[MplPath(ring).contains_points(pts)]


def _near(rings: list[np.ndarray], line: np.ndarray, reach: float) -> list[int]:
    from scipy.spatial import cKDTree

    from .imagery import densify

    tree = cKDTree(densify(line, 2.0))
    return [k for k, r in enumerate(rings) if float(tree.query(r)[0].min()) <= reach]


def _points(stage: Stage, line: np.ndarray, band: float, bbox) -> tuple[np.ndarray, np.ndarray] | None:
    """The point cloud's points near the line (noise left out): (xy, z), or None without a point cloud."""
    try:
        pc = registry.select("pointcloud", stage.area)
    except (LookupError, ValueError):
        return None
    cache = pointcloud_cache(stage.area)
    xy, z = [], []
    for f in pc.tiles(bbox, cache):
        p, _ = pc.read_near(f["url"], line, band, cache)
        if not len(p.x):
            continue
        ok = ~np.isin(p.classification, NOISE)
        xy.append(np.column_stack([p.x[ok], p.y[ok]]))
        z.append(np.asarray(p.z[ok], float))
    if not xy:
        return np.zeros((0, 2)), np.zeros(0)
    return np.vstack(xy), np.concatenate(z)


def buildings_for(stage: Stage, line: np.ndarray, reach: float, ground_at=None) -> dict | None:
    """The buildings within `reach` m of the line from the mapped outlines, in process/scenery.py's form; None where no
    provider gives outlines. {"buildings": [...], "outlines", "measured", "estimated", "source"}. ground_at: (E, N)
    -> heights (default: the stage's terrain)."""
    from scipy.spatial import cKDTree

    from .scenery import rectangles

    src = source(stage)
    if src is None:
        return None
    area = stage.area
    lo, hi = line.min(0) - reach, line.max(0) + reach
    bbox = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
    outlines = src.footprints(bbox, area.crs, area.root)
    near = [outlines[k] for k in _near([o["ring"] for o in outlines], line, reach)]
    out = {"buildings": [], "outlines": len(near), "measured": 0, "estimated": 0, "source": src.info.id}
    if not near:
        return out
    if ground_at is None:
        from ..core.raster import load_terrain

        ground_at = load_terrain(area).sample
    pts = _points(stage, line, reach + 10.0, bbox)
    tree = cKDTree(pts[0]) if pts is not None and len(pts[1]) else None
    for o in near:
        ring = o["ring"]
        cells = cells_in(ring)
        if len(cells) * CELL * CELL < MIN_AREA:
            continue
        g = ground_at(cells[:, 0], cells[:, 1])
        g = g[np.isfinite(g)]
        if not len(g):
            continue
        ground = float(np.percentile(g, 10))
        h = None
        if tree is not None:
            from matplotlib.path import Path as MplPath

            c = ring.mean(0)
            idx = tree.query_ball_point(c, float(np.hypot(*(ring - c).T).max()))
            if len(idx) >= MIN_POINTS:
                idx = np.asarray(idx)
                inside = idx[MplPath(ring).contains_points(pts[0][idx])]
                if len(inside) >= MIN_POINTS:
                    h = float(np.median(pts[1][inside])) - ground
                    if o.get("floors"):
                        e = estimate(o["floors"])
                        h = min(max(h, e + FLOORS_SPAN[0]), e + FLOORS_SPAN[1])
                    if not H_RANGE[0] <= h <= H_RANGE[1]:
                        h = None
        out["measured" if h is not None else "estimated"] += 1
        h = estimate(o.get("floors")) if h is None else h
        for c, length, width, ang in rectangles(cells, CELL):
            out["buildings"].append({"x": float(c[0]), "y": float(c[1]), "length": round(length, 2),
                                     "width": round(width, 2), "angle": round(ang, 5), "height": round(h, 2),
                                     "ground": round(ground, 2), "area_m2": round(len(cells) * CELL * CELL, 1)})  # fmt: skip
    return out
