#!/usr/bin/env python3
"""
STEP 08.5, disaggrega le zone censuarie da 1 km in una griglia adattiva.

Regole predefinite:
    popolazione < 500       -> 1000 m
    popolazione 500..1999   -> 500 m
    popolazione >= 2000     -> 250 m

La popolazione e le fasce demografiche di ciascuna cella madre sono conservate
esattamente e ripartite tra le sottocelle in base alla superficie residenziale
degli edifici OSM. Le sottocelle prive di edifici vengono eliminate, salvo il
caso in cui siano necessarie per conservare una zona censuaria senza edifici.
I connettori stradali vengono ricalcolati sulle nuove zone.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, box

LOGGER = logging.getLogger("step08_5")
DEMOGRAPHIC_FIELDS = ["population", "pop_male", "pop_female", "age_lt15", "age_15_64", "age_ge65"]


def largest_remainder(weights: np.ndarray, total: int) -> np.ndarray:
    if total <= 0 or len(weights) == 0:
        return np.zeros(len(weights), dtype=np.int64)
    weights = np.asarray(weights, dtype=float)
    if weights.sum() <= 0:
        weights = np.ones(len(weights), dtype=float)
    exact = weights / weights.sum() * total
    base = np.floor(exact).astype(np.int64)
    rem = int(total - base.sum())
    if rem > 0:
        base[np.argsort(-(exact - base), kind="stable")[:rem]] += 1
    return base


def load_config(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    adaptive = data.get("adaptive_grid", {})
    zones = data.get("zones", {})
    crs = data.get("crs", {})
    return {
        "geo": crs.get("geographic", "EPSG:4326"),
        "metric": crs.get("metric", "EPSG:32634"),
        "grid_crs": adaptive.get("grid_crs", crs.get("census", "EPSG:3035")),
        "low_population_threshold": int(adaptive.get("low_population_threshold", 500)),
        "high_population_threshold": int(adaptive.get("high_population_threshold", 2000)),
        "medium_resolution_m": int(adaptive.get("medium_resolution_m", 500)),
        "high_resolution_m": int(adaptive.get("high_resolution_m", 250)),
        "base_resolution_m": int(adaptive.get("base_resolution_m", 1000)),
        "residential_share": data.get("population", {}).get("residential_share", {}),
        "connectors_per_zone": int(zones.get("connectors_per_zone", 3)),
        "max_connector_dist_m": float(zones.get("max_connector_dist_m", 1500)),
        "connector_speed_kmh": float(zones.get("connector_speed_kmh", 20)),
        "restrict_to_component": zones.get("restrict_to_component", 0),
    }


def resolution_for(population: int, cfg: dict[str, Any]) -> int:
    if population < cfg["low_population_threshold"]:
        return cfg["base_resolution_m"]
    if population < cfg["high_population_threshold"]:
        return cfg["medium_resolution_m"]
    return cfg["high_resolution_m"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--zones", type=Path, default=Path("data-processed/zones/zones.parquet"))
    p.add_argument("--buildings", type=Path, default=Path("data-processed/osm-enriched/buildings_enriched.parquet"))
    p.add_argument("--nodes", type=Path, default=Path("data-processed/road-graph/road_nodes.parquet"))
    p.add_argument("--config", type=Path, default=Path("config/city-model.json"))
    p.add_argument("--output-dir", type=Path, default=Path("data-processed/zones-adaptive"))
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)

    zones = gpd.read_parquet(args.zones).to_crs(cfg["grid_crs"]).reset_index(drop=True)
    buildings = gpd.read_parquet(args.buildings).to_crs(cfg["grid_crs"]).reset_index(drop=True)
    nodes = gpd.read_parquet(args.nodes)
    if cfg["restrict_to_component"] is not None and "component" in nodes.columns:
        nodes = nodes[nodes["component"] == cfg["restrict_to_component"]].reset_index(drop=True)

    res_map = cfg["residential_share"]
    res_default = float(res_map.get("_default", 0.7))
    buildings["res_share"] = buildings.get("building_category", pd.Series("other", index=buildings.index)).map(res_map).fillna(res_default).astype(float)
    buildings["res_weight"] = buildings.get("floor_area_m2", pd.Series(0.0, index=buildings.index)).clip(lower=0).astype(float) * buildings["res_share"]
    bpts = buildings[["res_weight", "geometry"]].copy()
    bpts["geometry"] = bpts.geometry.representative_point()

    # Assegna una sola volta gli edifici alle celle madri.
    joined_parent = gpd.sjoin(bpts, zones[["zone_id", "geometry"]], how="left", predicate="within")
    joined_parent = joined_parent[~joined_parent.index.duplicated(keep="first")]
    bpts["parent_zone_id"] = joined_parent["zone_id"].values

    rows: list[dict[str, Any]] = []
    resolution_counts: dict[int, int] = {}
    for ordinal, parent in zones.iterrows():
        parent_id = int(parent["zone_id"])
        pop = int(parent.get("population", 0))
        res = resolution_for(pop, cfg)
        resolution_counts[res] = resolution_counts.get(res, 0) + 1
        geom = parent.geometry

        if res >= cfg["base_resolution_m"]:
            pieces = [geom]
        else:
            minx, miny, maxx, maxy = geom.bounds
            x0 = np.floor(minx / res) * res
            y0 = np.floor(miny / res) * res
            pieces = []
            for x in np.arange(x0, maxx, res):
                for y in np.arange(y0, maxy, res):
                    cell = box(float(x), float(y), float(x + res), float(y + res))
                    inter = cell.intersection(geom)
                    if not inter.is_empty and inter.area > 1.0:
                        pieces.append(inter)

        local_b = bpts[bpts["parent_zone_id"] == parent_id]
        piece_weights = np.zeros(len(pieces), dtype=float)
        piece_buildings = np.zeros(len(pieces), dtype=np.int64)
        if len(local_b):
            for bi, brow in local_b.iterrows():
                pt = brow.geometry
                found = False
                for pi, pg in enumerate(pieces):
                    if pg.covers(pt):
                        piece_weights[pi] += float(brow["res_weight"])
                        piece_buildings[pi] += 1
                        found = True
                        break
                if not found:
                    # robust fallback verso la sottocella più vicina
                    distances = np.array([pg.distance(pt) for pg in pieces])
                    pi = int(np.argmin(distances))
                    piece_weights[pi] += float(brow["res_weight"])
                    piece_buildings[pi] += 1

        # Conserva solo sottocelle con edifici. Se la cella madre non ha edifici,
        # conserva la sottocella che contiene il punto rappresentativo.
        keep = piece_buildings > 0
        if not keep.any():
            rp = geom.representative_point()
            idx = next((i for i, pg in enumerate(pieces) if pg.covers(rp)), 0)
            keep[idx] = True
        pieces = [pg for i, pg in enumerate(pieces) if keep[i]]
        piece_weights = piece_weights[keep]
        piece_buildings = piece_buildings[keep]

        # Se esistono edifici ma nessun peso residenziale, usa il numero di edifici.
        alloc_weights = piece_weights.copy()
        if alloc_weights.sum() <= 0:
            alloc_weights = piece_buildings.astype(float)
        if alloc_weights.sum() <= 0:
            alloc_weights = np.ones(len(pieces), dtype=float)

        allocations = {
            field: largest_remainder(alloc_weights, int(parent.get(field, 0)))
            for field in DEMOGRAPHIC_FIELDS
        }
        for pi, pg in enumerate(pieces):
            rec: dict[str, Any] = {
                "parent_zone_id": parent_id,
                "parent_grd_id": parent.get("grd_id"),
                "resolution_m": res,
                "subcell_index": pi,
                "n_buildings_seed": int(piece_buildings[pi]),
                "residential_weight_seed": float(piece_weights[pi]),
                "geometry": pg,
            }
            for field in DEMOGRAPHIC_FIELDS:
                rec[field] = int(allocations[field][pi])
            rows.append(rec)

    adaptive = gpd.GeoDataFrame(rows, geometry="geometry", crs=cfg["grid_crs"]).reset_index(drop=True)
    adaptive.insert(0, "zone_id", np.arange(len(adaptive), dtype=np.int64))
    adaptive["grd_id"] = adaptive.apply(lambda r: f"{r.parent_grd_id}_R{int(r.resolution_m)}_{int(r.subcell_index):02d}", axis=1)
    adaptive["area_m2"] = adaptive.geometry.area.round(1)

    centroids_metric = adaptive.to_crs(cfg["metric"]).geometry.centroid
    centroids_ll = gpd.GeoSeries(centroids_metric, crs=cfg["metric"]).to_crs(cfg["geo"])
    adaptive["centroid_lon"] = centroids_ll.x.values
    adaptive["centroid_lat"] = centroids_ll.y.values

    nodes_m = nodes.to_crs(cfg["metric"])
    nx = nodes_m.geometry.x.to_numpy()
    ny = nodes_m.geometry.y.to_numpy()
    node_ids = nodes["node_id"].to_numpy()
    node_lon = nodes["lon"].to_numpy()
    node_lat = nodes["lat"].to_numpy()
    cx = centroids_metric.x.to_numpy()
    cy = centroids_metric.y.to_numpy()

    connector_rows: list[dict[str, Any]] = []
    primary_node = np.empty(len(adaptive), dtype=np.int64)
    primary_dist = np.empty(len(adaptive), dtype=float)
    k = cfg["connectors_per_zone"]
    for zi in range(len(adaptive)):
        d = np.hypot(nx - cx[zi], ny - cy[zi])
        kk = min(k, len(d))
        nearest = np.argpartition(d, kk - 1)[:kk]
        nearest = nearest[np.argsort(d[nearest])]
        primary_node[zi] = int(node_ids[nearest[0]])
        primary_dist[zi] = float(d[nearest[0]])
        for rank, idx in enumerate(nearest):
            dist = float(d[idx])
            if rank > 0 and dist > cfg["max_connector_dist_m"]:
                continue
            connector_rows.append({
                "zone_id": zi,
                "node_id": int(node_ids[idx]),
                "rank": rank,
                "dist_m": round(dist, 2),
                "time_s": round(dist / (cfg["connector_speed_kmh"] / 3.6), 2),
                "geometry": LineString([(adaptive["centroid_lon"].iloc[zi], adaptive["centroid_lat"].iloc[zi]), (node_lon[idx], node_lat[idx])]),
            })

    adaptive["connector_node_id"] = primary_node
    adaptive["connector_dist_m"] = np.round(primary_dist, 2)
    adaptive = adaptive.to_crs(cfg["geo"])
    connectors = gpd.GeoDataFrame(connector_rows, geometry="geometry", crs=cfg["geo"])
    connectors.insert(0, "connector_id", np.arange(len(connectors), dtype=np.int64))

    zpath = args.output_dir / "zones.parquet"
    cpath = args.output_dir / "zone_connectors.parquet"
    adaptive.to_parquet(zpath, index=False)
    connectors.to_parquet(cpath, index=False)

    checks = {}
    for field in DEMOGRAPHIC_FIELDS:
        checks[field] = {
            "original": int(zones[field].sum()),
            "adaptive": int(adaptive[field].sum()),
            "difference": int(adaptive[field].sum() - zones[field].sum()),
        }
    metadata = {
        "status": "completed",
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "parent_zones": int(len(zones)),
        "adaptive_zones": int(len(adaptive)),
        "zones_with_population": int((adaptive["population"] > 0).sum()),
        "resolution_parent_counts": {str(k): int(v) for k, v in sorted(resolution_counts.items())},
        "adaptive_zone_counts": {str(int(k)): int(v) for k, v in adaptive["resolution_m"].value_counts().sort_index().items()},
        "demographic_conservation": checks,
        "mean_connector_dist_m": round(float(adaptive["connector_dist_m"].mean()), 1),
        "max_connector_dist_m": round(float(adaptive["connector_dist_m"].max()), 1),
        "outputs": {"zones": str(zpath.resolve()), "connectors": str(cpath.resolve())},
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("STEP 08.5 completato: %d celle madri -> %d zone adattive.", len(zones), len(adaptive))
    LOGGER.info("Popolazione conservata: %d.", int(adaptive["population"].sum()))


if __name__ == "__main__":
    main()
