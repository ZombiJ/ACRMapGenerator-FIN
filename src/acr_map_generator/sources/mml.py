"""Maanmittauslaitos (National Land Survey of Finland, NLS): what the Finnish providers share.

- The user's API key (free, made in the NLS's OmaTili): kept in the app data folder, on Windows encrypted for the Windows
  user (as core/account.py keeps a login); the environment variable MML_API_KEY takes its place (tests, the command line).
  Sent as HTTP Basic (the key as the user, no password), never in a URL, so it is in no log.
- The TM35 map sheets (ETRS-TM35FIN, EPSG:3067) the laser scanning data comes in: sheet() names the 1:5 000 sheet (3 x 3
  km) at a point, box() gives a sheet's square.
- The file service (OGC API Processes): a job per sheet, its file downloaded into the project's cache.
- The WCS (orthophotos and elevation models): a GeoTIFF of a box.
- The topographic database's building outlines (OGC API Features): buildings().
- The folder for the 5 p laser scanning files bought from the NLS (not in the open services): <project>/_cache/lidar/mml_5p/.

Data licence: CC BY 4.0, Maanmittauslaitos. Pages:
https://www.maanmittauslaitos.fi/paikkatiedon-tiedostopalvelu/tekninen-kuvaus
https://www.maanmittauslaitos.fi/ortokuvien-ja-korkeusmallien-kyselypalvelu/tekninen-kuvaus
https://www.maanmittauslaitos.fi/rajapinnat/api-avaimen-ohje
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import requests

from ..core import paths
from ..core.registry import USER_AGENT

CRS = "EPSG:3067"  # ETRS-TM35FIN
ENVELOPE = (19.0, 59.4, 31.7, 70.2)  # WGS84; the border itself: core/borders.geojson "FI"
LICENCE = "CC BY 4.0"
ATTRIBUTION = "© Maanmittauslaitos (CC BY 4.0)"
PAGE = "https://www.maanmittauslaitos.fi/en/maps-and-spatial-data/datasets-and-interfaces/product-descriptions"
KEY_PAGE = "https://www.maanmittauslaitos.fi/rajapinnat/api-avaimen-ohje"
KEY_VARIABLE = "MML_API_KEY"
PROCESSES = "https://avoin-paikkatieto.maanmittauslaitos.fi/tiedostopalvelu/ogcproc/v1"
WCS = "https://avoin-karttakuva.maanmittauslaitos.fi/ortokuvat-ja-korkeusmallit/wcs/v2"
FEATURES = "https://avoin-paikkatieto.maanmittauslaitos.fi/maastotiedot/features/v1"  # the topographic database
CRS_URI = "http://www.opengis.net/def/crs/EPSG/0/3067"
BUILDINGS_CELL = 1000.0  # m: the squares the building outlines are fetched and kept in
BUILDINGS_DAYS = 180
LASER_05 = "laserkeilausaineisto_05_karttalehti"  # the 0.5 p point cloud per 3 x 3 km sheet, the newest
TIMEOUT = (15, 120)
JOB_WAIT = 900  # s a job may take
POLL = 3.0  # s between the job's states
FIVE_P = "mml_5p"  # the 5 p files' folder, in <project>/_cache/lidar/

# --- the key ---

_KEY = re.compile(r"[A-Za-z0-9._~-]{8,200}")


def _key_path() -> Path:
    return paths.app_data_dir() / "mml.key"


def api_key() -> str | None:
    """The key: the environment's, else the one kept; None without one."""
    k = (os.environ.get(KEY_VARIABLE) or "").strip()
    if k:
        return k if _KEY.fullmatch(k) else None
    try:
        data = _key_path().read_bytes()
        if sys.platform == "win32":
            from ..core.account import _dpapi

            data = _dpapi(data, "CryptUnprotectData")
        k = data.decode("utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return k if _KEY.fullmatch(k) else None


def set_api_key(key: str | None) -> bool:
    """Keep the key (None or "": forget it); whether one is kept now. ValueError: not a key's characters."""
    key = (key or "").strip()
    path = _key_path()
    if not key:
        path.unlink(missing_ok=True)
        return False
    if not _KEY.fullmatch(key):
        raise ValueError("an NLS API key has letters, digits and - . _ ~ only")
    data = key.encode("utf-8")
    if sys.platform == "win32":
        from ..core.account import _dpapi

        data = _dpapi(data, "CryptProtectData")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(data)
    os.replace(part, path)
    return True


def key_state() -> dict:
    """For Settings: {"set", "from_environment", "page"}; the key itself never leaves this module."""
    env = bool((os.environ.get(KEY_VARIABLE) or "").strip())
    return {"set": api_key() is not None, "from_environment": env, "page": KEY_PAGE}


class NoKey(RuntimeError):
    """The NLS's open services need the user's API key (Settings)."""

    def __init__(self) -> None:
        super().__init__(
            f"the NLS (Maanmittauslaitos) API key is not set: Settings, or {KEY_VARIABLE}; get one free: {KEY_PAGE}"
        )


def _session() -> requests.Session:
    k = api_key()
    if not k:
        raise NoKey()
    s = requests.Session()
    s.auth = (k, "")
    s.headers["User-Agent"] = USER_AGENT
    return s


# --- the map sheets (TM35 karttalehtijako) ---
# A 1:200 000 sheet is 192 km east-west and 96 km north-south: a letter for its row (from the south, A-Ö without I and O;
# K starts at 6 570 km north) and a digit for its column (from the west; column 5 starts at 500 km east, the central
# meridian 27° E). Each level halves it: 1:100 000, 1:50 000 in quarters numbered 1 south-west, 2 north-west, 3
# south-east, 4 north-east; 1:25 000 (24 x 12 km) in eight 6 x 6 km sheets (1:10 000) lettered A-H, column by column
# from the west, the southern one first; those again in quarters, 1-4, the 1:5 000 sheets of 3 x 3 km. Checked on a
# file's header: N4133H1 is 398-401 km east, 6864-6867 km north; and on NLS's example: Helsinki is on L413.

ROWS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
ROW_K = 6_570_000.0  # m north where the K row starts
ROW_M, COL_M = 96_000.0, 192_000.0
COL5 = 500_000.0
SHEET_M = 3000.0  # a 1:5 000 sheet
_NAME = re.compile(r"([A-HJ-NP-Z])(\d)([1-4])([1-4])([1-4])([A-H])([1-4])")


def _quarter(dx: float, dy: float, half_x: float, half_y: float) -> tuple[int, float, float]:
    qx, qy = int(dx >= half_x), int(dy >= half_y)
    return 1 + qy + 2 * qx, dx - qx * half_x, dy - qy * half_y


def sheet(x: float, y: float) -> str:
    """The 1:5 000 sheet with the ETRS-TM35FIN point on it, e.g. "N4133H1"."""
    r = int((y - ROW_K) // ROW_M) + ROWS.index("K")
    c = int((x - COL5) // COL_M) + 5
    if not (0 <= r < len(ROWS)) or not (0 <= c <= 9):
        raise ValueError(f"({x:.0f}, {y:.0f}) is outside the TM35 map sheets")
    dx = x - (COL5 + (c - 5) * COL_M)
    dy = y - (ROW_K + (r - ROWS.index("K")) * ROW_M)
    q1, dx, dy = _quarter(dx, dy, 96_000, 48_000)
    q2, dx, dy = _quarter(dx, dy, 48_000, 24_000)
    q3, dx, dy = _quarter(dx, dy, 24_000, 12_000)
    col, row = int(dx // 6000), int(dy // 6000)
    letter = "ABCDEFGH"[2 * col + row]
    q5, _, _ = _quarter(dx - col * 6000, dy - row * 6000, 3000, 3000)
    return f"{ROWS[r]}{c}{q1}{q2}{q3}{letter}{q5}"


def box(name: str) -> tuple[float, float, float, float]:
    """A 1:5 000 sheet's square (min x, min y, max x, max y) in ETRS-TM35FIN."""
    m = _NAME.fullmatch(name.upper())
    if not m:
        raise ValueError(f"not a 1:5 000 sheet of the TM35 division: {name!r}")
    x = COL5 + (int(m[2]) - 5) * COL_M
    y = ROW_K + (ROWS.index(m[1]) - ROWS.index("K")) * ROW_M
    for q, (hx, hy) in zip((m[3], m[4], m[5]), ((96_000, 48_000), (48_000, 24_000), (24_000, 12_000))):
        q = int(q) - 1
        x += (q // 2) * hx
        y += (q % 2) * hy
    i = "ABCDEFGH".index(m[6])
    x += (i // 2) * 6000
    y += (i % 2) * 6000
    q = int(m[7]) - 1
    x += (q // 2) * 3000
    y += (q % 2) * 3000
    return x, y, x + SHEET_M, y + SHEET_M


def sheets_over(bbox: tuple[float, float, float, float]) -> list[str]:
    """The 1:5 000 sheets over an ETRS-TM35FIN bbox."""
    out = []
    ox, oy = COL5 % SHEET_M, ROW_K % SHEET_M  # the sheets' lattice: 2 km east of the multiples of 3 km
    x0, y0, x1, y1 = bbox
    i0, i1 = int((x0 - ox) // SHEET_M), int((x1 - ox - 1e-6) // SHEET_M)
    j0, j1 = int((y0 - oy) // SHEET_M), int((y1 - oy - 1e-6) // SHEET_M)
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            try:
                out.append(sheet(ox + (i + 0.5) * SHEET_M, oy + (j + 0.5) * SHEET_M))
            except ValueError:
                pass
    return out


# --- folders ---


def project_cache(there: Path | None) -> Path:
    """<project>/_cache of the project a path is in; the app's cache elsewhere (a view)."""
    from .cnig import project_of

    project = project_of(there)
    return project / "_cache" if project else paths.cache_dir() / "mml"


def five_p_folder(there: Path | None) -> Path:
    return project_cache(there) / "lidar" / FIVE_P


def five_p_files(there: Path | None) -> list[Path]:
    """The 5 p files the user put in the project's folder (LAZ or LAS), by name."""
    d = five_p_folder(there)
    if not d.is_dir():
        return []
    return sorted(f for f in d.iterdir() if f.is_file() and f.suffix.lower() in (".laz", ".las"))


# --- the file service (OGC API Processes) ---

_missing_lock = threading.Lock()
MISSING_DAYS = 30  # a sheet without data is asked again after this


def _missing(folder: Path) -> dict[str, float]:
    f = folder / "missing.json"
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _mark_missing(folder: Path, name: str) -> None:
    with _missing_lock:
        m = _missing(folder)
        m[name] = time.time()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "missing.json").write_text(json.dumps(m, indent=1), encoding="utf-8")


def known_missing(folder: Path, name: str) -> bool:
    t = _missing(folder).get(name)
    return t is not None and time.time() - t < MISSING_DAYS * 86400


def files_of(results) -> list[dict]:
    """The files in a job's results, wherever the document has them: [{"path", "sheet", "length"}]."""
    out = []

    def walk(v):
        if isinstance(v, dict):
            p = v.get("path")
            if isinstance(p, str) and p.startswith("http"):
                out.append({"path": p, "sheet": v.get("mapSheetNumber"), "length": v.get("length")})
            for w in v.values():
                walk(w)
        elif isinstance(v, list):
            for w in v:
                walk(w)

    walk(results)
    return out


def run_job(process: str, inputs: dict, session: requests.Session | None = None) -> list[dict]:
    """A process run on the file service, waited for: its files. RuntimeError: the job failed."""
    s = session or _session()
    r = s.post(f"{PROCESSES}/processes/{process}/execution", json={"id": process, "inputs": inputs}, timeout=TIMEOUT)
    if r.status_code in (401, 403):
        raise RuntimeError("the NLS refused the API key (401/403): check it in Settings")
    r.raise_for_status()
    job = r.json()
    job_id = job.get("jobID") or job.get("id")
    if not job_id:
        raise RuntimeError(f"the NLS file service answered no job: {str(job)[:200]}")
    end = time.monotonic() + JOB_WAIT
    while job.get("status") not in ("successful", "failed", "dismissed"):
        if time.monotonic() > end:
            raise RuntimeError(f"the NLS job {job_id} took more than {JOB_WAIT} s")
        time.sleep(POLL)
        r = s.get(f"{PROCESSES}/jobs/{job_id}", timeout=TIMEOUT)
        r.raise_for_status()
        job = r.json()
    if job["status"] != "successful":
        raise RuntimeError(f"the NLS job {job_id} {job['status']}: {job.get('message', '')}")
    r = s.get(f"{PROCESSES}/jobs/{job_id}/results", timeout=TIMEOUT)
    r.raise_for_status()
    return files_of(r.json())


def _download(s: requests.Session, url: str, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    with s.get(url, stream=True, timeout=(15, 900)) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    os.replace(tmp, out)
    return out


def laser_05(name: str, folder: Path) -> Path | None:
    """The 0.5 p point cloud of a 1:5 000 sheet in folder/<name>.laz, downloaded once; None where the NLS has none
    (not scanned yet), remembered for MISSING_DAYS."""
    out = folder / f"{name}.laz"
    if out.exists():
        return out
    if known_missing(folder, name):
        return None
    s = _session()
    try:
        files = run_job(LASER_05, {"mapSheetInput": [name], "fileFormatInput": "LAZ", "dataSetInput": "Uusin"}, s)
    except RuntimeError as e:
        if "refused" in str(e):
            raise
        files = []
    laz_files = [f for f in files if f["path"].lower().endswith((".laz", ".las"))]
    if not laz_files:
        _mark_missing(folder, name)
        return None
    _download(s, laz_files[0]["path"], out)
    _check_sheet(out, name)
    return out


def _check_sheet(f: Path, name: str) -> None:
    """The file's points are on the sheet its name says (the sheet arithmetic checked on every download)."""
    from ..core import laz

    x0, y0, x1, y1 = laz.bounds(f)
    b = box(name)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if not (b[0] - 50 <= cx <= b[2] + 50 and b[1] - 50 <= cy <= b[3] + 50):
        f.unlink(missing_ok=True)
        raise RuntimeError(
            f"the NLS file for {name} lies at ({cx:.0f}, {cy:.0f}), not on {b}: the sheet division is off"
        )


# --- the WCS ---

DEM_STEPS = (2, 4, 8, 16, 32, 64, 128, 256, 512)  # m the 2 m model is served at
DEM_MAX_M = 10_000.0  # m a request covers at most
ORTHO_MAX_M = 2_000.0


def buildings(bbox: tuple[float, float, float, float], there: Path | None) -> list[dict]:
    """The buildings of the topographic database (Maastotietokanta, collection "rakennus") whose outlines reach into an
    ETRS-TM35FIN bbox: [{"id", "ring" (n, 2) array, "floors" (None: not stated)}]. Fetched per BUILDINGS_CELL m square
    and kept in <project>/_cache/mtk/ (the database changes slowly: a square is asked again after BUILDINGS_DAYS)."""
    import numpy as np

    folder = project_cache(there) / "mtk"
    c = BUILDINGS_CELL
    i0, i1 = int(bbox[0] // c), int(bbox[2] // c)
    j0, j1 = int(bbox[1] // c), int(bbox[3] // c)
    found: dict[int, dict] = {}
    s = None
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            f = folder / f"rakennus_{i}_{j}.json"
            try:
                fresh = time.time() - f.stat().st_mtime < BUILDINGS_DAYS * 86400
            except OSError:
                fresh = False
            if fresh:
                rows = json.loads(f.read_text(encoding="utf-8"))
            else:
                s = s or _session()
                rows = _buildings_square(s, (i * c, j * c, (i + 1) * c, (j + 1) * c))
                folder.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix(".part")
                tmp.write_text(json.dumps(rows), encoding="utf-8")
                os.replace(tmp, f)
            for r in rows:
                found[r["id"]] = r
    out = []
    for r in found.values():
        ring = np.asarray(r["ring"], float)
        if (
            ring[:, 0].max() >= bbox[0]
            and ring[:, 0].min() <= bbox[2]
            and ring[:, 1].max() >= bbox[1]
            and (ring[:, 1].min() <= bbox[3])
        ):
            out.append({"id": r["id"], "ring": ring, "floors": r["floors"]})
    return out


def _buildings_square(s: requests.Session, bbox: tuple[float, float, float, float]) -> list[dict]:
    """One square's buildings from the OGC API Features, every page: [{"id", "ring", "floors"}] (outer rings only)."""
    url = f"{FEATURES}/collections/rakennus/items"
    params: dict | None = {
        "bbox": ",".join(f"{v:.0f}" for v in bbox), "bbox-crs": CRS_URI, "crs": CRS_URI, "limit": 1000, "f": "json",
    }  # fmt: skip
    rows = []
    for _ in range(100):  # pages
        r = s.get(url, params=params, timeout=TIMEOUT)
        if r.status_code in (401, 403):
            raise RuntimeError("the NLS refused the API key (401/403): check it in Settings")
        r.raise_for_status()
        page = r.json()
        for ft in page.get("features", []):
            g, p = ft.get("geometry") or {}, ft.get("properties") or {}
            polys = [g["coordinates"]] if g.get("type") == "Polygon" else g.get("coordinates", [])
            for k, poly in enumerate(polys if g.get("type") in ("Polygon", "MultiPolygon") else []):
                if poly and len(poly[0]) >= 4:
                    rows.append({"id": f"{p.get('mtk_id', ft.get('id'))}.{k}",
                                 "ring": [[round(x, 2), round(y, 2)] for x, y, *_ in poly[0]],
                                 "floors": p.get("kerrosluku") or None})  # fmt: skip
        nxt = next((ln.get("href") for ln in page.get("links", []) if ln.get("rel") == "next"), None)
        if not nxt:
            return rows
        url, params = nxt, None
    raise RuntimeError(f"the NLS building outlines over {bbox} ran past 100 pages")


def wcs_tiff(coverage: str, bbox: tuple[float, float, float, float], out: Path, scale: float = 1.0) -> Path:
    """A GeoTIFF of an ETRS-TM35FIN bbox of the coverage (korkeusmalli_2m, ortokuva_vari, ...), its native cells
    divided by `scale` (0.5: twice as coarse)."""
    s = _session()
    params = [
        ("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"), ("CoverageID", coverage),
        ("SUBSET", f"E({bbox[0]:.2f},{bbox[2]:.2f})"), ("SUBSET", f"N({bbox[1]:.2f},{bbox[3]:.2f})"),
        ("format", "image/tiff"), ("geotiff:compression", "LZW"),
    ]  # fmt: skip
    if scale != 1.0:
        params.append(("SCALEFACTOR", f"{scale:g}"))
    r = s.get(WCS, params=params, timeout=(15, 300))
    if r.status_code in (401, 403):
        raise RuntimeError("the NLS refused the API key (401/403): check it in Settings")
    r.raise_for_status()
    if not r.content.startswith((b"II*\x00", b"MM\x00*")):
        raise RuntimeError(f"the NLS WCS gave no GeoTIFF for {coverage}: {r.text[:200]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    tmp.write_bytes(r.content)
    os.replace(tmp, out)
    return out
