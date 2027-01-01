"""Aerial imagery (orthophoto) providers, highest resolution first: national aerial imagery (IGN in France, the
countries of aerials.AERIALS, the NLS in Finland with the user's key), then Sentinel-2 (10 m, anywhere) where none
serves."""

from . import aerials, finland_mml, ign_bdortho, sentinel2  # noqa: F401
