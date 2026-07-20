#!/usr/bin/env python3
"""
Esporta i layer di mappa nel formato REALE del gioco Subway Builder e (opzionale)
installa la citta' custom in %APPDATA%/metro-maker4/cities/data/<CODE>/.

Formato verificato sui dati reali del gioco (es. citta' ATL/BER):
    cities/data/<CODE>/
        config.json                  (name, code, thumbnailBbox, description,
                                       population, initialViewState, creator, version)
        buildings_index.json.gz      (formato OTTIMIZZATO: cs, bbox, grid, cells[], buildings[{b,f,p}], stats)
        demand_data.json.gz          (points/pops)
        roads.geojson.gz             (LineString + roadClass/structure/name)
        runways_taxiways.geojson.gz  (Polygon aeroportuali)
        .railyard_asset              (marker vuoto)

Note importanti sul formato edifici (ricavate dai dati reali):
    - buildings_index.json.gz e' JSON gzippato in formato OTTIMIZZATO
    - foundationDepth ("f") e' un intero POSITIVO (profondita' in metri)
    - polygon ("p") e' un Polygon a 3 livelli [[[lon,lat],...]] (anelli chiusi),
      NON MultiPolygon: il collision detector del gioco itera gli anelli.

Input:
    data-processed/osm-enriched/roads_enriched.parquet
    data-processed/osm-enriched/buildings_enriched.parquet
    data-processed/osm-layers/airports.parquet
    data-export/SOF/demand_data.json.gz   (dallo Step 10)
    config/city-model.json
    config/subway_builder_city.json

Output:
    data-export/SOF/{buildings_index.json.gz, roads.geojson.gz,
                     runways_taxiways.geojson.gz, config.json}

Esecuzione:
    python scripts/10b_export_game_assets.py
    python scripts/10b_export_game_assets.py --install     # copia in cities/data/SOF
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
from shapely.geometry import mapping

LOGGER = logging.getLogger("step10b")


def load_config(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    ge = data.get("game_export", {})
    return {"buildings_index": ge.get("buildings_index", {}), "roads": ge.get("roads", {})}


def _truthy(value: Any) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    return str(value).strip().lower() not in {"", "no", "false", "0"}


def round_ring(ring: list, nd: int) -> list:
    return [[round(float(x), nd), round(float(y), nd)] for x, y in ring]


# --------------------------------------------------------------------------- #
# Roads
# --------------------------------------------------------------------------- #
def export_roads(roads: gpd.GeoDataFrame, cfg: dict, out_path: Path) -> int:
    class_map = cfg["roads"].get("road_class_map", {})
    nd = int(cfg["roads"].get("coord_decimals", 6))
    roads = roads.to_crs(4326)
    feats = []
    for row in roads.itertuples(index=False):
        geom = row.geometry
        if geom is None or geom.is_empty or geom.geom_type != "LineString":
            continue
        structure = "tunnel" if _truthy(getattr(row, "tunnel", None)) else \
                    "bridge" if _truthy(getattr(row, "bridge", None)) else "normal"
        name = getattr(row, "name", None)
        name = "" if name is None or (isinstance(name, float) and math.isnan(name)) else str(name)
        feats.append({
            "type": "Feature",
            "geometry": {"type": "LineString",
                         "coordinates": round_ring(list(geom.coords), nd)},
            "properties": {
                "roadClass": class_map.get(str(getattr(row, "road_class", "")), "minor"),
                "structure": structure, "name": name,
            },
        })
    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection", "features": feats}, fh, ensure_ascii=False)
    LOGGER.info("roads.geojson.gz: %d feature", len(feats))
    return len(feats)


# --------------------------------------------------------------------------- #
# Buildings index (formato ottimizzato, come i dati reali del gioco)
# --------------------------------------------------------------------------- #
def foundation_depth(height_m: float, cfg: dict) -> int:
    divisor = float(cfg.get("foundation_height_divisor", 6.0))
    cap = int(cfg.get("foundation_max_m", 35))
    h = 0.0 if height_m is None or not math.isfinite(height_m) or height_m < 0 else float(height_m)
    return int(min(round(h / divisor), cap))


def polygon_first(geom) -> list:
    """Restituisce le coordinate Polygon (3 livelli) del primo poligono."""
    gj = mapping(geom)
    if gj["type"] == "Polygon":
        return gj["coordinates"]
    if gj["type"] == "MultiPolygon":
        # scegli il poligono con l'anello esterno piu' lungo
        polys = gj["coordinates"]
        return max(polys, key=lambda p: len(p[0]))
    return []


def export_buildings_index(buildings: gpd.GeoDataFrame, cfg: dict, out_path: Path) -> dict:
    bcfg = cfg["buildings_index"]
    nd = int(bcfg.get("coord_decimals", 6))
    cell_size = float(bcfg.get("cell_size_deg", 0.0009))
    buildings = buildings.to_crs(4326).reset_index(drop=True)

    minlon, minlat, maxlon, maxlat = (float(v) for v in buildings.total_bounds)
    mid_lat = (minlat + maxlat) / 2.0
    cell_size_lon = cell_size / max(math.cos(math.radians(mid_lat)), 1e-6)
    cols = max(1, math.ceil((maxlon - minlon) / cell_size_lon))
    rows = max(1, math.ceil((maxlat - minlat) / cell_size))

    height = (pd.to_numeric(buildings.get("estimated_height_m"), errors="coerce")
              if "estimated_height_m" in buildings.columns else pd.Series(dtype=float))

    blist: list[dict[str, Any]] = []
    cells: dict[tuple, list[int]] = {}
    max_depth = 0

    for i, geom in enumerate(buildings.geometry.values):
        if geom is None or geom.is_empty:
            continue
        poly = polygon_first(geom)
        if not poly:
            continue
        bminlon, bminlat, bmaxlon, bmaxlat = geom.bounds
        f = foundation_depth(height.iloc[i] if len(height) else None, bcfg)
        max_depth = max(max_depth, f)
        bid = len(blist)
        blist.append({
            "b": [round(bminlon, nd), round(bminlat, nd), round(bmaxlon, nd), round(bmaxlat, nd)],
            "f": f,
            "p": [round_ring(ring, nd) for ring in poly],
        })
        c0 = int((bminlon - minlon) / cell_size_lon); c1 = int((bmaxlon - minlon) / cell_size_lon)
        r0 = int((bminlat - minlat) / cell_size); r1 = int((bmaxlat - minlat) / cell_size)
        for c in range(c0, c1 + 1):
            for r in range(r0, r1 + 1):
                cells.setdefault((c, r), []).append(bid)

    cells_arr = [[c, r, *ids] for (c, r), ids in cells.items()]
    index = {
        "cs": cell_size,
        "bbox": [round(minlon, nd), round(minlat, nd), round(maxlon, nd), round(maxlat, nd)],
        "grid": [cols, rows],
        "cells": cells_arr,
        "buildings": blist,
        "stats": {"count": len(blist), "maxDepth": max_depth},
    }
    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False)
    LOGGER.info("buildings_index.json.gz: %d edifici, %d celle, maxDepth %d",
                len(blist), len(cells_arr), max_depth)
    return {"buildings": len(blist), "cells": len(cells_arr),
            "cols": cols, "rows": rows, "maxDepth": max_depth,
            "bbox": index["bbox"]}


# --------------------------------------------------------------------------- #
# Runways / taxiways
# --------------------------------------------------------------------------- #
def export_runways(airports: gpd.GeoDataFrame, out_path: Path) -> int:
    keep = {"runway", "taxiway", "apron", "helipad"}
    feats = []
    if airports is not None and "aeroway" in airports.columns:
        a = airports.to_crs(4326)
        a = a[a.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
              & a["aeroway"].isin(keep)]
        for row in a.itertuples(index=False):
            gj = mapping(row.geometry)
            feats.append({
                "type": "Feature",
                "geometry": gj,
                "properties": {"aeroway": str(getattr(row, "aeroway", "") or "")},
            })
    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection", "features": feats}, fh, ensure_ascii=False)
    LOGGER.info("runways_taxiways.geojson.gz: %d feature", len(feats))
    return len(feats)


# --------------------------------------------------------------------------- #
# config.json
# --------------------------------------------------------------------------- #
def write_city_config(city_cfg_path: Path, bbox: list, population: int, out_path: Path) -> dict:
    base = json.loads(city_cfg_path.read_text(encoding="utf-8")) if city_cfg_path.exists() else {}
    cfg = {
        "name": base.get("name", "Sofia"),
        "code": str(base.get("code", "SOF")).upper(),
        "thumbnailBbox": bbox,
        "description": base.get("description", "Sofia, Bulgaria"),
        "population": int(population),
        "initialViewState": base.get("initialViewState", {
            "zoom": 12.3, "latitude": 42.6977, "longitude": 23.3219, "bearing": 0}),
        "creator": base.get("mod", {}).get("author", "Sofia Mod Project"),
        "version": base.get("mod", {}).get("version", "1.0.0"),
    }
    out_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=4), encoding="utf-8")
    LOGGER.info("config.json: %s (pop %d)", cfg["name"], cfg["population"])
    return cfg


def demand_population(demand_gz: Path) -> int:
    if not demand_gz.exists():
        return 0
    with gzip.open(demand_gz, "rt", encoding="utf-8") as fh:
        d = json.load(fh)
    return int(sum(int(p.get("residents", 0)) for p in d.get("points", [])))


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roads", type=Path,
                        default=Path("data-processed/osm-enriched/roads_enriched.parquet"))
    parser.add_argument("--buildings", type=Path,
                        default=Path("data-processed/osm-enriched/buildings_enriched.parquet"))
    parser.add_argument("--airports", type=Path,
                        default=Path("data-processed/osm-layers/airports.parquet"))
    parser.add_argument("--demand", type=Path,
                        default=Path("data-export/SOF/demand_data.json.gz"))
    parser.add_argument("--config", type=Path, default=Path("config/city-model.json"))
    parser.add_argument("--city-config", type=Path,
                        default=Path("config/subway_builder_city.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data-export/SOF"))
    parser.add_argument("--city-code", default="SOF")
    parser.add_argument("--install", action="store_true",
                        help="Copia in %%APPDATA%%/metro-maker4/cities/data/<CODE>/")
    parser.add_argument("--cities-dir", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)

    n_roads = export_roads(gpd.read_parquet(args.roads), cfg,
                           args.output_dir / "roads.geojson.gz")
    binfo = export_buildings_index(gpd.read_parquet(args.buildings), cfg,
                                   args.output_dir / "buildings_index.json.gz")
    airports = gpd.read_parquet(args.airports) if args.airports.exists() else None
    n_run = export_runways(airports, args.output_dir / "runways_taxiways.geojson.gz")
    pop = demand_population(args.demand)
    city_cfg = write_city_config(args.city_config, binfo["bbox"], pop,
                                 args.output_dir / "config.json")

    meta = {
        "status": "completed",
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": (datetime.now(timezone.utc) - started).total_seconds(),
        "roads_features": n_roads, "buildings_index": binfo,
        "runways_features": n_run, "population": pop,
    }
    (args.output_dir / "game-assets-metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    LOGGER.info("=" * 60)
    LOGGER.info("Export completato: %d strade, %d edifici, %d runway.",
                n_roads, binfo["buildings"], n_run)

    if args.install:
        cities_dir = args.cities_dir
        if cities_dir is None:
            appdata = os.environ.get("APPDATA")
            if not appdata:
                raise RuntimeError("APPDATA non disponibile, usa --cities-dir.")
            cities_dir = Path(appdata) / "metro-maker4" / "cities" / "data"
        dest = cities_dir / args.city_code.upper()
        dest.mkdir(parents=True, exist_ok=True)
        for fname in ["buildings_index.json.gz", "demand_data.json.gz",
                      "roads.geojson.gz", "runways_taxiways.geojson.gz", "config.json"]:
            src = (args.demand if fname == "demand_data.json.gz"
                   else args.output_dir / fname)
            if src.exists():
                shutil.copy2(src, dest / fname)
        (dest / ".railyard_asset").write_text("", encoding="utf-8")
        LOGGER.info("Citta' installata in: %s", dest)
        LOGGER.info("Riavvia Subway Builder: 'Sofia' dovrebbe comparire tra le citta'.")


if __name__ == "__main__":
    main()
