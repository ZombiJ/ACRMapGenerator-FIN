"""Finland (Maanmittauslaitos): the map sheets, the API key, the ground grid from laser points, the providers, and the
road profile that keeps a jump (sources/mml.py, sources/terrain/finland_mml.py, sources/pointcloud/finland_mml.py)."""

from __future__ import annotations

import numpy as np
import pytest

from acr_map_generator.core import registry, warp
from acr_map_generator.process.centreline import DIP_MIN, _bridge_profile
from acr_map_generator.sources import mml
from acr_map_generator.sources.terrain import finland_mml as fm


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("ACRMG_HOME", str(tmp_path))
    monkeypatch.delenv(mml.KEY_VARIABLE, raising=False)
    return tmp_path


# --- the sheets ---


def test_a_real_file_s_sheet():
    # N4133H1.laz from the NLS: its header says 398000-400999.99 east, 6864000-6866999.99 north
    assert mml.sheet(399500, 6865500) == "N4133H1"
    assert mml.box("N4133H1") == (398000.0, 6864000.0, 401000.0, 6867000.0)


def test_the_nls_example_helsinki_is_on_l413():
    assert mml.sheet(385000, 6672000).startswith("L413")


def test_every_sheet_s_box_holds_the_points_named_on_it():
    rng = np.random.default_rng(1)
    for x, y in zip(rng.uniform(80_000, 740_000, 300), rng.uniform(6_620_000, 7_770_000, 300)):
        name = mml.sheet(x, y)
        x0, y0, x1, y1 = mml.box(name)
        assert x0 <= x < x1 and y0 <= y < y1
        assert x1 - x0 == 3000 and y1 - y0 == 3000
        assert mml.sheet((x0 + x1) / 2, (y0 + y1) / 2) == name


def test_the_sheets_over_a_box():
    got = mml.sheets_over((398500, 6864500, 401500, 6865500))
    assert set(got) == {mml.sheet(399500, 6865000), mml.sheet(402500, 6865000)}
    assert "N4133H1" in got


def test_not_a_sheet():
    with pytest.raises(ValueError):
        mml.box("N4133I1")


# --- the key ---


def test_the_key_is_kept_and_forgotten(home):
    assert mml.api_key() is None and not mml.key_state()["set"]
    assert mml.set_api_key(" abcd-1234-efgh ")
    assert mml.api_key() == "abcd-1234-efgh"
    assert b"abcd" not in mml._key_path().read_bytes() or not __import__("sys").platform == "win32"
    assert mml.key_state() == {"set": True, "from_environment": False, "page": mml.KEY_PAGE}
    assert not mml.set_api_key("")
    assert mml.api_key() is None


def test_the_environment_s_key_comes_first(home, monkeypatch):
    mml.set_api_key("kept-key-1234")
    monkeypatch.setenv(mml.KEY_VARIABLE, "env-key-5678")
    assert mml.api_key() == "env-key-5678"
    assert mml.key_state()["from_environment"]


def test_a_key_with_other_characters_is_refused(home):
    with pytest.raises(ValueError):
        mml.set_api_key("abc def ghi")


def test_no_key_no_request(home):
    with pytest.raises(mml.NoKey):
        mml._session()


# --- the file service's answers ---


def test_the_files_of_a_job_s_results():
    results = {
        "jobDescription": {"inputs": {"mapSheetInput": ["N4133H1"]}},
        "results": [
            {
                "path": "https://avoin-paikkatieto.maanmittauslaitos.fi/tiedostopalvelu/dl/v1/abc/N4133H1.laz",
                "format": "LAZ",
                "length": "70000000",
                "mapSheetNumber": "N4133H1",
            }
        ],
        "zipPath": "not a file entry",
    }
    assert mml.files_of(results) == [
        {
            "path": "https://avoin-paikkatieto.maanmittauslaitos.fi/tiedostopalvelu/dl/v1/abc/N4133H1.laz",
            "sheet": "N4133H1",
            "length": "70000000",
        }
    ]


def test_a_sheet_without_data_is_remembered(tmp_path):
    assert not mml.known_missing(tmp_path, "N4133H1")
    mml._mark_missing(tmp_path, "N4133H1")
    assert mml.known_missing(tmp_path, "N4133H1")


# --- the ground grid ---


def _jump_points(density: float, seed: int = 0):
    """Ground points over 100 x 60 m: a 2 % grade, and 20 m along a 1.2 m high crest 10 m long (a jump)."""
    rng = np.random.default_rng(seed)
    n = int(100 * 60 * density)
    x = rng.uniform(0, 100, n)
    y = rng.uniform(0, 60, n)
    return x, y, _jump_z(x)


def _jump_z(x):
    return 100 + 0.02 * x + 1.2 * np.clip(1 - np.abs(x - 50) / 5, 0, None)


def test_the_ground_grid_keeps_a_jump_from_half_a_point_a_square_metre():
    x, y, z = _jump_points(0.5)
    g = fm.ground_grid(x, y, z, (0, 0, 100, 60), 1.0)
    assert g.shape == (60, 100)
    inner = g[10:50, 10:90]
    assert (inner != warp.NODATA).all()
    cx = np.arange(10, 90) + 0.5
    err = np.abs(inner - _jump_z(cx)[None, :])
    assert np.median(err) < 0.05
    assert inner[:, 40:60].max() > 100 + 0.02 * 50 + 1.0  # the crest is there, not smoothed away


def test_the_ground_grid_leaves_a_gap_to_the_2_m_model():
    x, y, z = _jump_points(0.5)
    keep = ~((x > 30) & (x < 70) & (y > 20) & (y < 40))  # a 40 x 20 m hole: no ground seen (water, spruce)
    g = fm.ground_grid(x[keep], y[keep], z[keep], (0, 0, 100, 60), 1.0)
    assert (g[28:32, 48:52] == warp.NODATA).all()  # its middle, farther than FAR from a point
    assert (g[5:15, 5:15] != warp.NODATA).all()


def test_the_5p_boxes_cover_a_sheet():
    sheet = (0, 0, 3000, 3000)
    assert fm.covered(sheet, sheet, [(0, 0, 3000, 3000)])
    assert not fm.covered(sheet, sheet, [(0, 0, 3000, 2000)])
    assert fm.covered(sheet, (0, 0, 3000, 1500), [(0, 0, 3000, 2000)])  # all of it that is asked for
    assert not fm.covered(sheet, sheet, [])


# --- the providers ---


def test_the_providers_are_registered_in_finland():
    assert registry.country_at(25.0, 62.0) == "FI"
    assert registry.get("terrain", "fi_mml_lidar").fine_profile
    assert [p.info.id for p in registry.providers("pointcloud") if p.info.country == "FI"] == ["fi_mml_5p", "fi_mml_05"]


def test_no_key_no_files_the_worldwide_terrain(home, tmp_path):
    from acr_map_generator.core.area import Area

    area = Area(
        name="t", title="t", west=25.0, south=61.9, east=25.05, north=61.93, crs=mml.CRS, resolution=1.0, root=tmp_path
    )
    assert not registry.get("terrain", "fi_mml_lidar").covers(area)
    assert not registry.get("pointcloud", "fi_mml_05").covers(area)
    assert not registry.get("pointcloud", "fi_mml_5p").covers(area)
    assert registry.select("terrain", area).info.id != "fi_mml_lidar"


def test_with_a_key_the_nls(home, tmp_path, monkeypatch):
    from acr_map_generator.core.area import Area

    monkeypatch.setenv(mml.KEY_VARIABLE, "test-key-1234")
    area = Area(
        name="t", title="t", west=25.0, south=61.9, east=25.05, north=61.93, crs=mml.CRS, resolution=1.0, root=tmp_path
    )
    assert registry.select("terrain", area).info.id == "fi_mml_lidar"
    assert registry.select("pointcloud", area).info.id == "fi_mml_05"


def test_a_5p_file_comes_before_the_0_5p_sheets(home, tmp_path, monkeypatch):
    from acr_map_generator.sources.pointcloud import finland_mml as pc

    monkeypatch.setenv(mml.KEY_VARIABLE, "test-key-1234")
    f = tmp_path / "V3133A3_1.laz"
    f.write_bytes(b"")
    monkeypatch.setattr(mml, "five_p_files", lambda there: [f])
    monkeypatch.setattr(pc.laz, "bounds", lambda p: (398000.0, 6864000.0, 401000.0, 6867000.0))
    tiles = registry.get("pointcloud", "fi_mml_5p").tiles((398500, 6864500, 401500, 6865500), tmp_path)
    urls = [t["url"] for t in tiles]
    assert urls[0] == str(f)
    assert pc.SHEET_05 + "N4133H1" not in urls  # held by the 5 p file
    assert pc.SHEET_05 + mml.sheet(402500, 6865000) in urls  # the gap east of it


# --- the orthophoto ---


def test_the_orthophoto_with_a_key_sentinel_without(home, tmp_path, monkeypatch):
    from acr_map_generator.core.area import Area

    area = Area(
        name="t", title="t", west=25.0, south=61.9, east=25.05, north=61.93, crs=mml.CRS, resolution=1.0, root=tmp_path
    )
    assert registry.select("imagery", area).info.id == "sentinel2"
    monkeypatch.setenv(mml.KEY_VARIABLE, "test-key-1234")
    assert registry.select("imagery", area).info.id == "fi_mml_orto"


def test_a_large_tile_is_asked_for_in_pieces():
    from acr_map_generator.sources.imagery.finland_mml import pieces

    got = pieces((0.0, 0.0, 2048.0, 512.0))
    assert len(got) == 2
    assert all(p[2] - p[0] <= mml.ORTHO_MAX_M and p[3] - p[1] <= mml.ORTHO_MAX_M for p in got)
    assert got[0][0] == 0.0 and got[-1][2] == 2048.0 and got[0][2] == got[1][0]
    assert pieces((0.0, 0.0, 256.0, 256.0)) == [(0.0, 0.0, 256.0, 256.0)]


def test_the_pieces_make_one_picture_without_a_seam(monkeypatch):
    import io

    import rasterio
    from PIL import Image
    from rasterio.transform import from_origin

    from acr_map_generator.sources.imagery import finland_mml as fo

    asked = []

    def fake_wcs(coverage, bbox, out, scale=1.0):  # a photo whose colour is the easting, at the cell size asked
        asked.append((coverage, bbox, scale))
        res = fo.NATIVE_RES / scale
        w, h = round((bbox[2] - bbox[0]) / res), round((bbox[3] - bbox[1]) / res)
        e = bbox[0] + (np.arange(w) + 0.5) * res
        band = np.broadcast_to((20 + (e - 398000) / 2048 * 200).astype(np.uint8), (h, w))
        with rasterio.open(
            out, "w", driver="GTiff", width=w, height=h, count=3, dtype="uint8", crs=mml.CRS,
            transform=from_origin(bbox[0], bbox[3], res, res),
        ) as dst:  # fmt: skip
            dst.write(np.stack([band] * 3))
        return out

    monkeypatch.setattr(fo.mml, "wcs_tiff", fake_wcs)
    bbox = (398000.0, 6864000.0, 400048.0, 6866048.0)  # the 1 m tier's 2048 m tile
    img = np.asarray(Image.open(io.BytesIO(fo.FinlandMmlOrtho().fetch_jpeg(bbox, 2048, mml.CRS))))
    assert img.shape == (2048, 2048, 3)
    assert len(asked) == 4 and all(a[0] == fo.COVERAGE and a[2] == 0.5 for a in asked)  # 1 m: half the photo's cells
    row = img[1000, :, 0].astype(int)
    assert (row > 5).all()  # no empty strip where two pieces meet
    assert np.abs(np.diff(row)).max() <= 3  # and no jump in colour there
    with pytest.raises(ValueError):
        fo.FinlandMmlOrtho().fetch_jpeg(bbox, 256, "EPSG:2154")


# --- the road's profile ---


def test_a_jump_is_kept_where_the_terrain_keeps_the_road_s_shape():
    s = np.arange(0, 200, 2.0)
    z = 100 + 0.02 * s
    z[(s >= 98) & (s <= 102)] += 1.0  # a short crest, steeper than MAX_GRADE on both sides: a jump's lip
    zf, spans = _bridge_profile(s, z)
    assert len(spans) == 1  # as before: taken for a structure and flattened
    zf, spans = _bridge_profile(s, z, dips_only=True)
    assert spans == [] and np.array_equal(zf, z)


def test_a_bridge_s_gap_is_still_bridged_where_only_dips_are():
    s = np.arange(0, 200, 2.0)
    z = 100 + 0.03 * s
    z[(s > 90) & (s < 110)] -= 8.0
    zf, spans = _bridge_profile(s, z, dips_only=True)
    assert len(spans) == 1 and spans[0]["depth_m"] > DIP_MIN
    assert np.abs(np.diff(zf) / np.diff(s)).max() < 0.1


# --- the buildings' outlines ---


class _FakeResponse:
    def __init__(self, doc):
        self.doc, self.status_code = doc, 200

    def raise_for_status(self):
        pass

    def json(self):
        return self.doc


class _FakeSession:
    """Two pages of the topographic database's buildings: a house with floors, then a shed without."""

    def __init__(self):
        self.asked = []

    def get(self, url, params=None, timeout=None):
        self.asked.append((url, params))
        sq = [[10.0, 10.0], [20.0, 10.0], [20.0, 18.0], [10.0, 18.0], [10.0, 10.0]]
        if params is not None:
            ft = {"geometry": {"type": "Polygon", "coordinates": [sq]}, "properties": {"mtk_id": 1, "kerrosluku": 2}}
            return _FakeResponse({"features": [ft], "links": [{"rel": "next", "href": "https://next.page/2"}]})
        shed = [[[30.0, 30.0], [34.0, 30.0], [34.0, 33.0], [30.0, 30.0]]]
        ft = {"geometry": {"type": "MultiPolygon", "coordinates": [shed]}, "properties": {"mtk_id": 2}}
        return _FakeResponse({"features": [ft], "links": []})


def test_the_outlines_are_read_page_by_page():
    s = _FakeSession()
    rows = mml._buildings_square(s, (0, 0, 1000, 1000))
    assert [r["id"] for r in rows] == ["1.0", "2.0"]
    assert rows[0]["floors"] == 2 and rows[1]["floors"] is None
    assert s.asked[0][1]["bbox-crs"] == mml.CRS_URI and s.asked[1] == ("https://next.page/2", None)


def test_the_outlines_are_kept_per_square(home, monkeypatch):
    s = _FakeSession()
    monkeypatch.setattr(mml, "_session", lambda: s)
    first = mml.buildings((5.0, 5.0, 25.0, 25.0), None)
    assert [b["id"] for b in first] == ["1.0"]  # the shed is outside the box
    n = len(s.asked)
    again = mml.buildings((5.0, 5.0, 40.0, 40.0), None)
    assert len(s.asked) == n  # from the kept square
    assert sorted(b["id"] for b in again) == ["1.0", "2.0"]


def test_a_building_s_height_from_its_roof_else_its_floors(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from acr_map_generator.process import footprints as fp

    house = np.array([[0.0, 20.0], [10.0, 20.0], [10.0, 28.0], [0.0, 28.0], [0.0, 20.0]])
    barn = np.array([[40.0, 20.0], [52.0, 20.0], [52.0, 30.0], [40.0, 30.0], [40.0, 20.0]])
    hut = np.array([[70.0, 20.0], [72.0, 20.0], [72.0, 22.0], [70.0, 22.0], [70.0, 20.0]])  # 4 m²: left out
    provider = SimpleNamespace(
        info=SimpleNamespace(id="fake"),
        footprints=lambda bbox, crs, there: [
            {"id": "h", "ring": house, "floors": 1}, {"id": "b", "ring": barn, "floors": 2},
            {"id": "t", "ring": hut, "floors": None},
        ],
    )  # fmt: skip
    monkeypatch.setattr(fp, "source", lambda stage: provider)
    rng = np.random.default_rng(3)
    xy = np.column_stack([rng.uniform(0.5, 9.5, 40), rng.uniform(20.5, 27.5, 40)])  # roof points on the house only
    monkeypatch.setattr(fp, "_points", lambda *a: (xy, np.full(40, 106.2)))
    stage = SimpleNamespace(area=SimpleNamespace(crs=mml.CRS, root=tmp_path))
    line = np.array([[0.0, 0.0], [100.0, 0.0]])
    got = fp.buildings_for(stage, line, 60.0, ground_at=lambda x, y: np.full(len(x), 100.0))
    assert got["outlines"] == 3 and got["measured"] == 1 and got["estimated"] == 1
    by_x = sorted(got["buildings"], key=lambda b: b["x"])
    assert [round(b["height"], 1) for b in by_x] == [6.2, fp.estimate(2)]
    house_b = by_x[0]
    assert abs(house_b["x"] - 5) < 0.3 and abs(house_b["y"] - 24) < 0.3
    assert abs(house_b["length"] - 10) < 0.6 and abs(house_b["width"] - 8) < 0.6 and house_b["ground"] == 100.0


def test_a_thin_point_cloud_leaves_the_trees_to_the_map_of_heights(home, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from acr_map_generator.core.area import Area
    from acr_map_generator.process import scenery, tree_heights

    monkeypatch.setenv(mml.KEY_VARIABLE, "test-key-1234")
    area = Area(
        name="t", title="t", west=25.0, south=61.9, east=25.05, north=61.93, crs=mml.CRS, resolution=1.0, root=tmp_path
    )
    assert scenery.thin(registry.get("pointcloud", "fi_mml_05").info)
    assert not scenery.thin(registry.get("pointcloud", "fi_mml_5p").info)
    stage = SimpleNamespace(area=area)
    assert tree_heights.source(stage) is not None  # the 0.5 p: too thin for trees
    from acr_map_generator.process import footprints

    assert footprints.source(stage).info.id == "fi_mml_lidar"
    monkeypatch.delenv(mml.KEY_VARIABLE)
    assert footprints.source(stage) is None


def test_trees_over_a_roof_do_not_raise_the_house(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from acr_map_generator.process import footprints as fp

    house = np.array([[0.0, 20.0], [16.0, 20.0], [16.0, 30.0], [0.0, 30.0], [0.0, 20.0]])
    provider = SimpleNamespace(info=SimpleNamespace(id="fake"),
                               footprints=lambda *a: [{"id": "h", "ring": house, "floors": 1}])  # fmt: skip
    monkeypatch.setattr(fp, "source", lambda stage: provider)
    rng = np.random.default_rng(5)
    xy = np.column_stack([rng.uniform(0.5, 15.5, 100), rng.uniform(20.5, 29.5, 100)])
    z = np.where(np.arange(100) < 40, 114.0, 103.5)  # 40 % of the points on the trees over it, 14 m up
    monkeypatch.setattr(fp, "_points", lambda *a: (xy, z))
    stage = SimpleNamespace(area=SimpleNamespace(crs=mml.CRS, root=tmp_path))
    got = fp.buildings_for(
        stage, np.array([[0.0, 0.0], [100.0, 0.0]]), 60.0, ground_at=lambda x, y: np.full(len(x), 100.0)
    )
    assert [b["height"] for b in got["buildings"]] == [3.5]


# --- the canopy height ---


def test_the_surface_fills_a_crown_s_gaps_and_leaves_no_point_empty():
    from acr_map_generator.sources.canopy.finland_mml import surface_grid

    # a 20 m crown at 10 x 10, one point every 1.4 m (about half a point a square metre), and nothing in the far corner
    g = np.arange(0.2, 8.0, 1.4)
    x, y = np.meshgrid(g, g)
    z = np.full(x.shape, 120.0)
    grid = surface_grid(x.ravel(), y.ravel(), z.ravel(), 0.0, 10.0, 10)
    crown = grid[2:10, 0:8]  # rows from the north: y 0-8
    assert (crown == 120.0).all()
    assert grid[0, 9] == warp.NODATA


def test_the_canopy_with_a_key(home, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from acr_map_generator.core.area import Area
    from acr_map_generator.process import tree_heights

    area = Area(
        name="t", title="t", west=25.0, south=61.9, east=25.05, north=61.93, crs=mml.CRS, resolution=1.0, root=tmp_path
    )
    assert not registry.get("canopy", "fi_mml_chm").covers(area)
    monkeypatch.setenv(mml.KEY_VARIABLE, "test-key-1234")
    assert registry.select("canopy", area).info.id == "fi_mml_chm"
    assert tree_heights.source(SimpleNamespace(area=area)).info.id == "fi_mml_chm"  # measured, before the estimate


# --- a new stage's roadside ---


def test_a_new_finnish_stage_gets_deeper_earth_ditches_and_stays_off_until_placed():
    import tomllib

    from acr_map_generator import native_terrain_texturing as ng
    from acr_map_generator.core import stage as stage_mod

    template = stage_mod.TEMPLATE.read_text(encoding="utf-8")
    fi = ng.start_text(template, "FI")
    assert stage_mod.read_advanced(fi)["roadside"]["ditch_finish"] == "earth"
    rs = tomllib.loads(fi)["roadside"]
    assert stage_mod.RoadsideConfig(**rs).ditch_depth_m == 0.3
    assert stage_mod.RoadsideConfig(**rs).enabled is False  # as a file without [roadside]: nothing built yet
    assert not any(v for k, v in stage_mod.read_look(fi).items() if k in stage_mod.ROADSIDE_TOGGLES)
    # placing the roadside later turns it on as before, the lining kept
    placed = tomllib.loads(stage_mod.set_roadside_runs(fi, None))["roadside"]
    assert placed["enabled"] is True and placed["ditch_finish"] == "earth" and placed["ditch_depth_m"] == 0.3
    for country in ("ES", "FR", None):  # elsewhere nothing changes: concrete, no table written
        other = ng.start_text(template, country)
        assert "roadside" not in tomllib.loads(other)
        assert stage_mod.read_advanced(other)["roadside"]["ditch_finish"] == "concrete"
        assert stage_mod.RoadsideConfig().ditch_depth_m == 0.12


def test_new_finnish_stage_gets_the_boreal_ground():
    """A new stage in Finland starts with the boreal style: Wales' grass, soil and verge, lichened rock, and a forest
    floor of moss and grass (moss and needles under conifers); a bog keeps the moss alone. Other countries keep theirs."""
    import tomllib

    from acr_map_generator import native_terrain_texturing as ng
    from acr_map_generator.core import stage as stage_mod

    template = stage_mod.TEMPLATE.read_text(encoding="utf-8")
    cfg = tomllib.loads(ng.start_text(template, "FI"))["native_ground"]
    assert ng.style_of(ng.NativeGroundConfig(**cfg).model_dump()) == "boreal" == ng.style_for("FI")
    assert ng.nearest_style(ng.NativeGroundConfig(**cfg).model_dump()) == "boreal"
    floor = ng.land_cover_textures("boreal")["forest"][0]
    assert [t.rsplit("/", 1)[1] for t in floor] == ["T_MossyGround_00_BC", "T_LowGrass_00_BC"]
    conifer = ng.land_cover_textures("boreal")["forest_conifer"][0]
    assert [t.rsplit("/", 1)[1] for t in conifer] == ["T_MossyGround_00_BC", "T_Pine_Needles_B"]
    assert ng.land_cover_textures("boreal")["wetland"] == ng.LAND_COVER["wetland"]
    value = ng.builder_value(cfg)
    assert "class_forest=" + "|".join(floor) in value and "class_rock=" in value and "Lichen" in value
    # the builder has a colour for each of them (its [ground_look.*]), as for every texture of a style
    assert set(floor) | set(conifer) <= ng.TEXTURES
    for country in ("GB", "SE", None):
        assert ng.style_for(country) == "wales"
    assert ng.land_cover_textures("wales")["forest"] == ng.LAND_COVER["forest"]


# --- the land use map (Maastotietokanta) ---


class _MtkSession:
    """One page of fields (3D coordinates, as the MTK gives them), then one of a wooded bog, per collection."""

    def __init__(self):
        self.asked = []

    def get(self, url, params=None, timeout=None):
        self.asked.append((url, params))
        ring = [[0.0, 0.0, 5.0], [100.0, 0.0, 5.0], [100.0, 50.0, 5.0], [0.0, 50.0, 5.0], [0.0, 0.0, 5.0]]
        if params is not None:
            ft = {
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {"mtk_id": 7, "kohdeluokka": 32611},
            }
            return _FakeResponse({"features": [ft], "links": [{"rel": "next", "href": "https://next.page/2"}]})
        ft = {"geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": {"mtk_id": 8, "kohdeluokka": 35412}}
        return _FakeResponse({"features": [ft], "links": []})


def test_the_mtk_land_use_is_read_page_by_page_flat(home, monkeypatch):
    from acr_map_generator.sources.landuse import finland_mtk as mtk

    s = _MtkSession()
    monkeypatch.setattr(mml, "_session", lambda: s)
    layer = next(x for x in mtk.FinlandMtk.layers if x.name == "maatalousmaa")
    rows = mtk.MtkFeatures().read(layer, (0.0, 0.0, 2000.0, 2000.0))
    assert [r["type"] for r in rows] == ["32611", "35412"]
    assert rows[0]["id"] == "maatalousmaa.7" and rows[0]["geometry"]["coordinates"][0][1] == [100.0, 0.0]
    assert s.asked[0][1]["bbox-crs"] == mml.CRS_URI and s.asked[1] == ("https://next.page/2", None)
    assert "/collections/maatalousmaa/items" in s.asked[0][0]


def test_the_mtk_needs_the_key(home, tmp_path, monkeypatch):
    from acr_map_generator.core.area import Area
    from acr_map_generator.sources.landuse import finland_mtk as mtk

    area = Area(
        name="t", title="t", west=25.0, south=61.9, east=25.05, north=61.93, crs=mml.CRS, resolution=1.0, root=tmp_path
    )
    assert not mtk.FinlandMtk().covers(area)
    monkeypatch.setenv(mml.KEY_VARIABLE, "test-key-1234")
    assert mtk.FinlandMtk().covers(area)
    assert registry.select("landuse", area).info.id == "fi_mml_mtk"


def test_the_gaps_are_forest_where_the_trees_stand_close():
    """MTK leaves the forest out: the square's rest outline is wood where the point cloud says so, a field never."""
    from acr_map_generator.core.land_cover import CLASSES
    from acr_map_generator.process import ground_classes as gc
    from acr_map_generator.sources.landuse import finland_mtk as mtk

    p = mtk.FinlandMtk()
    field = [[0.0, 0.0], [256.0, 0.0], [256.0, 100.0], [0.0, 100.0], [0.0, 0.0]]
    rock = [[0.0, 200.0], [256.0, 200.0], [256.0, 256.0], [0.0, 256.0], [0.0, 200.0]]
    rest = {"id": "rest.0_0", "layer": mtk.REST, "type": "", "geometry": {"type": "Polygon", "coordinates": [[
        [0.0, 0.0], [256.0, 0.0], [256.0, 256.0], [0.0, 256.0], [0.0, 0.0]]]}}  # fmt: skip
    feats = [
        rest,
        {"id": "f", "layer": "maatalousmaa", "type": "32611", "geometry": {"type": "Polygon", "coordinates": [field]}},
        {"id": "r", "layer": "kallioalue", "type": "34100", "geometry": {"type": "Polygon", "coordinates": [rock]}},
    ]
    shapes = []
    for f in feats:
        name = p.classify(f)
        shapes.append({**f, "class": "crop" if name == "field" else name, "level": p.level(f),
                       "bounds": gc._bounds(f["geometry"]), "may_be_wood": p.may_be_wood(f)})  # fmt: skip
    wood = np.ones((128, 128), bool)  # trees close together everywhere
    a = gc._tile(shapes, 0, 0, wood)  # north up: row 0 is y 256
    assert CLASSES[a[-1, 10]] == "crop"  # the field stays a field under the trees
    assert CLASSES[a[128, 10]] == "forest"  # the gap between: wood
    assert CLASSES[a[10, 10]] == ""  # bare rock: no wood
    assert CLASSES[gc._tile(shapes, 0, 0, np.zeros((128, 128), bool))[128, 10]] == ""  # no trees: as drawn


def test_the_half_p_sheets_on_the_disk_feed_the_woods(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from acr_map_generator.sources.pointcloud import finland_mml as pf

    folder = tmp_path / "lidar" / "mml_05"
    folder.mkdir(parents=True)
    (folder / "N4133H1.laz").write_bytes(b"")
    monkeypatch.setattr(mml, "project_cache", lambda there: tmp_path)
    area = SimpleNamespace(root=tmp_path, projected_bbox=lambda: (398500.0, 6864500.0, 402000.0, 6866000.0))
    assert [f.name for f in pf.FinlandHalfP().whole_files(area)] == ["N4133H1.laz"]  # N4133H3 not downloaded
