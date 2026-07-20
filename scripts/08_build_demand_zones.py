#!/usr/bin/env python3
"""
STEP 08, costruisce le zone di domanda dalle celle censuarie e le collega
alla rete stradale.

Base:
    celle censuarie originali (griglia INSPIRE 1 km, Grid Sofia 2022)

Per ogni zona:
    - eredita popolazione e fasce d'eta dal censimento
    - viene collegata alla rete stradale con 1..k "connettori" verso i nodi
      routabili piu vicini (componente principale del grafo)

Input:
    data-inputs/census/Grid Sofia 2022.zip
    data-inputs/osm/sofia-boundary.geojson
    data-processed/road-graph/road_nodes.parquet
    config/city-model.json

Output:
    data-processed/zones/zones.parquet
    data-processed/zones/zone_connectors.parquet
    data-processed/zones/metadata.json

Dipendenze:
    pip install geopandas shapely pyarrow pandas numpy

Esecuzione:
    python scripts/08_build_demand_zones.py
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
from shapely.geometry import LineString

LOGGER = logging.getLogger("step08")

DEFAULT_ZONES = {
    "connectors_per_zone": 3,
    "max_connector_dist_m": 1500,
    "connector_speed_kmh": 20,
    "restrict_to_component": 0,
    "keep_empty_zones": True,
    "clip_to_boundary": True,
}

# Colonne censuarie -> nomi leggibili
CENSUS_FIELDS = {
    "T": "population",
    "M": "pop_male",
    "F": "pop_female",
    "Y_LT15": "age_lt15",
    "Y15_64": "age_15_64",
    "Y_GE65": "age_ge65",
}


def load_config(path: Path) -> dict[str, Any]:
    cfg = {"zones": dict(DEFAULT_ZONES), "metric_crs": "EPSG:32634",
           "geographic_crs": "EPSG:4326"}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        cfg["zones"].update(data.get("zones", {}))
        crs = data.get("crs", {})
        cfg["metric_crs"] = crs.get("metric", cfg["metric_crs"])
        cfg["geographic_crs"] = crs.get("geographic", cfg["geographic_crs"])
        LOGGER.info("Config caricata da %s", path)
    else:
        LOGGER.warning("Config %s non trovata, uso i default.", path)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--census", type=Path,
                        default=Path("data-inputs/census/Grid Sofia 2022.zip"))
    parser.add_argument("--boundary", type=Path,
                        default=Path("data-inputs/osm/sofia-boundary.geojson"))
    parser.add_argument("--nodes", type=Path,
                        default=Path("data-processed/road-graph/road_nodes.parquet"))
    parser.add_argument("--config", type=Path, default=Path("config/city-model.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data-processed/zones"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config)
    zcfg = cfg["zones"]
    metric = cfg["metric_crs"]
    geo = cfg["geographic_crs"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)

    # --- Celle censuarie ----------------------------------------------------
    census = gpd.read_file(f"zip://{args.census}").to_crs(geo)
    LOGGER.info("Celle censuarie lette: %d.", len(census))

    if zcfg["clip_to_boundary"] and args.boundary.exists():
        boundary = gpd.read_file(args.boundary).to_crs(geo).union_all()
        mask = census.geometry.intersects(boundary)
        census = census[mask].reset_index(drop=True)
        LOGGER.info("Celle che intersecano il confine: %d.", len(census))

    if not zcfg["keep_empty_zones"] and "T" in census.columns:
        census = census[census["T"] > 0].reset_index(drop=True)
        LOGGER.info("Celle con popolazione > 0: %d.", len(census))

    # --- Attributi zona -----------------------------------------------------
    census_m = census.to_crs(metric)
    zones = gpd.GeoDataFrame(geometry=census.geometry.values, crs=geo)
    zones.insert(0, "zone_id", range(len(zones)))
    zones["grd_id"] = census["GRD_ID"].values if "GRD_ID" in census.columns else None
    for src, dst in CENSUS_FIELDS.items():
        zones[dst] = (pd.to_numeric(census[src], errors="coerce").fillna(0).astype(int)
                      if src in census.columns else 0)
    zones["area_m2"] = census_m.geometry.area.round(1)

    # Centroidi calcolati in CRS metrico (corretti), lon/lat ottenuti riproiettando
    centroids_m = census_m.geometry.centroid
    cx = centroids_m.x.to_numpy()
    cy = centroids_m.y.to_numpy()
    centroids_ll = centroids_m.to_crs(geo)
    zones["centroid_lon"] = centroids_ll.x.values
    zones["centroid_lat"] = centroids_ll.y.values

    # --- Nodi routabili -----------------------------------------------------
    nodes = gpd.read_parquet(args.nodes)
    restrict = zcfg["restrict_to_component"]
    if restrict is not None and "component" in nodes.columns:
        nodes = nodes[nodes["component"] == restrict].reset_index(drop=True)
    LOGGER.info("Nodi candidati per i connettori (componente %s): %d.",
                restrict, len(nodes))
    nodes_m = nodes.to_crs(metric)
    nx_coords = nodes_m.geometry.x.to_numpy()
    ny_coords = nodes_m.geometry.y.to_numpy()
    node_ids = nodes["node_id"].to_numpy()
    node_lon = nodes["lon"].to_numpy()
    node_lat = nodes["lat"].to_numpy()

    # --- Connettori: k nodi piu vicini per zona -----------------------------
    k = int(zcfg["connectors_per_zone"])
    max_dist = float(zcfg["max_connector_dist_m"])
    speed = float(zcfg["connector_speed_kmh"])
    LOGGER.info("Calcolo dei connettori (k=%d, max %.0f m).", k, max_dist)

    connector_rows: list[dict[str, Any]] = []
    primary_node = np.empty(len(zones), dtype=object)
    primary_dist = np.empty(len(zones), dtype=float)

    for zi in range(len(zones)):
        d = np.hypot(nx_coords - cx[zi], ny_coords - cy[zi])
        kk = min(k, len(d))
        nearest = np.argpartition(d, kk - 1)[:kk]
        nearest = nearest[np.argsort(d[nearest])]
        primary_node[zi] = int(node_ids[nearest[0]])
        primary_dist[zi] = float(d[nearest[0]])
        for rank, idx in enumerate(nearest):
            dist = float(d[idx])
            # oltre il nodo piu vicino, tieni solo quelli entro max_dist
            if rank > 0 and dist > max_dist:
                continue
            connector_rows.append({
                "zone_id": int(zones["zone_id"].iloc[zi]),
                "node_id": int(node_ids[idx]),
                "rank": rank,
                "dist_m": round(dist, 2),
                "time_s": round(dist / (speed / 3.6), 2),
                "geometry": LineString([
                    (zones["centroid_lon"].iloc[zi], zones["centroid_lat"].iloc[zi]),
                    (node_lon[idx], node_lat[idx]),
                ]),
            })

    zones["connector_node_id"] = primary_node.astype("int64")
    zones["connector_dist_m"] = np.round(primary_dist, 2)

    connectors = gpd.GeoDataFrame(connector_rows, geometry="geometry", crs=geo)
    connectors.insert(0, "connector_id", range(len(connectors)))

    # --- Output -------------------------------------------------------------
    zones_path = args.output_dir / "zones.parquet"
    conn_path = args.output_dir / "zone_connectors.parquet"
    zones.to_parquet(zones_path, index=False)
    connectors.to_parquet(conn_path, index=False)

    finished = datetime.now(timezone.utc)
    far = int((zones["connector_dist_m"] > max_dist).sum())
    metadata = {
        "status": "completed",
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "duration_seconds": (finished - started).total_seconds(),
        "zones": int(len(zones)),
        "zones_with_population": int((zones["population"] > 0).sum()),
        "total_population": int(zones["population"].sum()),
        "connectors": int(len(connectors)),
        "connectors_per_zone": k,
        "mean_connector_dist_m": round(float(zones["connector_dist_m"].mean()), 1),
        "max_connector_dist_m": round(float(zones["connector_dist_m"].max()), 1),
        "zones_beyond_max_dist": far,
        "outputs": {
            "zones": str(zones_path.resolve()),
            "connectors": str(conn_path.resolve()),
        },
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    LOGGER.info("=" * 60)
    LOGGER.info("STEP 08 completato: %d zone, popolazione %d, %d connettori.",
                len(zones), metadata["total_population"], len(connectors))
    LOGGER.info("Distanza connettore: media %.0f m, max %.0f m, %d zone oltre %.0f m.",
                metadata["mean_connector_dist_m"], metadata["max_connector_dist_m"],
                far, max_dist)
    LOGGER.info("Output: %s", args.output_dir)


if __name__ == "__main__":
    main()
