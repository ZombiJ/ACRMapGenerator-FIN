"""Maastotietokanta (MTK), the NLS's topographic database: fields, meadows, bogs, yards of Finland as polygons.

The NLS's OGC API Features (maastotiedot/features/v1), one collection per sort of land, asked in EPSG:3067 with the
user's API key (sources/mml.py, as the building outlines). `kohdeluokka` says which sort it is (CLASSES; the names from
the NLS's description of the database, Maastotietokohteet). Water, roads and buildings are not asked for.

Unlike Estonia's ETAK the areas leave gaps: forest is not drawn as an area in the MTK but is its unclassified background
("luokittelematon tausta"), with turvekangas and clear land that is no bog. So each square also gets one outline over
all of it (REST) that is of no class but may be a wood: where the point cloud has trees standing close together there it
is "forest" (process/tree_cover.py), elsewhere the ground as drawn without a map. An area of the map lies over it.

A built-up area (taajaan rakennettu alue) is a whole village, gardens and woods in it: "yard" unless the trees say wood,
under the fields and parks inside it (level). Bogs, parks and open forest land may be woods too (unsure).

Licence: CC BY 4.0, Maanmittauslaitos.
"""

from __future__ import annotations

from ...core.land_cover import FIELD
from ...core.registry import SourceInfo, register
from .. import mml
from .outlines import Box, LandUseMap, Layer

REST = "rest"  # the layer of the outline over the whole square (no server asks for it)
# collection -> kohdeluokka -> the class (core/land_cover.py); "": known, no class of its own (the ground as drawn)
CLASSES: dict[str, dict[str, str]] = {
    "maatalousmaa": {"32611": FIELD, "32612": "meadow"},  # pelto; puutarha
    "niitty": {"32800": "meadow"},
    "suo": dict.fromkeys(("35411", "35412", "35421", "35422"), "wetland"),  # easy / hard to cross, open / wooded
    "soistuma": {"35300": "wetland"},
    "kaislikko": {"38100": "wetland"},  # reeds
    "maatuvavesialue": {"38300": "wetland"},
    "muuavoinalue": {"39110": "", "39120": "scrub", "39130": "meadow"},  # open forest land; heath; shore left by water
    "puisto": {"32900": "meadow"},
    "urheilujavirkistysalue": {"33100": "meadow"},
    "hautausmaa": {"32200": "yard"},
    "varastoalue": {"38900": "yard"},
    "kaatopaikka": {"32300": "yard"},
    "autoliikennealue": {"32421": "yard"},
    "taajaanrakennettualue": {"40200": "yard"},
    "kallioalue": {"34100": ""},  # bare rock: no trees there, whatever the point cloud
    "louhos": {"32500": ""},  # quarry
    "maaaineksenottoalue": {"32111": "", "32112": "", "32113": ""},  # gravel, sand, peat pits
}
# may be a wood all the same: the point cloud decides
UNSURE = {
    "suo": frozenset(("35412", "35422")),
    "soistuma": frozenset(("35300",)),
    "muuavoinalue": frozenset(("39110",)),
    "puisto": frozenset(("32900",)),
    "taajaanrakennettualue": frozenset(("40200",)),
}
UNDER = ("taajaanrakennettualue",)  # level 0, the rest level 1: what lies inside a village on top of it
PAGES = 200  # of 1000 objects each, at most, one collection over one square


class MtkFeatures:
    """The MTK's OGC API Features as an outlines.Service: every page (its `next` link), in EPSG:3067, the key sent."""

    crs = mml.CRS

    def read(self, layer: Layer, box: Box) -> list[dict]:
        return [
            {
                "id": f"{layer.name}.{p.get('mtk_id') or f.get('id')}",
                "layer": layer.name,
                "type": "" if p.get("kohdeluokka") is None else str(p["kohdeluokka"]),
                "geometry": _flat(f["geometry"]),
            }
            for f in self._pages(layer, box, 1000, PAGES)
            if f.get("geometry")
            for p in [f.get("properties") or {}]
        ]

    def probe(self, layer: Layer, box: Box, timeout: float) -> None:
        self._pages(layer, box, 1, 1, timeout)

    def _pages(self, layer: Layer, box: Box, limit: int, most: int, timeout=mml.TIMEOUT) -> list[dict]:
        s = mml._session()
        url = f"{mml.FEATURES}/collections/{layer.typename}/items"
        params: dict | None = {
            "bbox": ",".join(f"{v:.1f}" for v in box), "bbox-crs": mml.CRS_URI, "crs": mml.CRS_URI,
            "limit": limit, "f": "json",
        }  # fmt: skip
        out: list[dict] = []
        for _ in range(most):
            r = s.get(url, params=params, timeout=timeout)
            if r.status_code in (401, 403):
                raise RuntimeError("the NLS refused the API key (401/403): check it in Settings")
            r.raise_for_status()
            page = r.json()
            out += page["features"]
            nxt = next((ln.get("href") for ln in page.get("links", ()) if ln.get("rel") == "next"), None)
            if not nxt or most == 1:
                return out
            url, params = nxt, None
        raise RuntimeError(f"the NLS {layer.typename} over {box} ran past {most} pages")


def _flat(g: dict) -> dict:
    """The geometry without its heights (x, y only)."""

    def xy(c):
        return [xy(v) for v in c] if c and isinstance(c[0], list) else c[:2]

    return {"type": g["type"], "coordinates": xy(g["coordinates"])}


class FinlandMtk(LandUseMap):
    info = SourceInfo(
        id="fi_mml_mtk",
        kind="landuse",
        title="Maastotietokanta (NLS topographic database, Finland)",
        coverage="Finland, with the NLS API key (Settings)",
        licence=mml.LICENCE,
        attribution="Maastotietokanta {date}, " + mml.ATTRIBUTION,
        url="https://www.maanmittauslaitos.fi/en/maps-and-spatial-data/datasets-and-interfaces/product-descriptions/topographic-database",
        country="FI",
        envelope=mml.ENVELOPE,
        crs=mml.CRS,
    )
    square = 2000.0  # m: villages and field patterns, a few hundred outlines a square at most
    layers = tuple(
        Layer(
            name,
            "mtk_id",
            "kohdeluokka",
            classes,
            level=0 if name in UNDER else 1,
            unsure=UNSURE.get(name, frozenset()),
            service=MtkFeatures(),
        )  # fmt: skip
        for name, classes in CLASSES.items()
    )

    @property
    def params(self) -> dict:
        return super().params | {"rest": True}

    def covers(self, area) -> bool:
        return self.info.covers(area) and mml.api_key() is not None

    def features(self, bbox: Box, crs: str) -> list[dict]:
        x0, y0, x1, y1 = bbox
        ring = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
        rest = {
            "id": f"{REST}.{x0:.0f}_{y0:.0f}",
            "layer": REST,
            "type": "",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        }
        return [rest, *super().features(bbox, crs)]

    def classify(self, feature: dict) -> str | None:
        return "" if feature["layer"] == REST else super().classify(feature)

    def level(self, feature: dict) -> int:
        return -1 if feature["layer"] == REST else super().level(feature)

    def may_be_wood(self, feature: dict) -> bool:
        return feature["layer"] == REST or super().may_be_wood(feature)


register(FinlandMtk())
