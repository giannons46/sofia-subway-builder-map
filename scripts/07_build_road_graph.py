#!/usr/bin/env python3
"""
STEP 07, costruisce il grafo stradale dai layer stradali arricchiti.

Operazioni:
    - snap: aggancia i vertici vicini a una tolleranza (in metri) -> nodi condivisi
    - segmentazione: spezza ogni linea nei nodi (estremi + vertici condivisi)
    - componenti: identifica le componenti (debolmente) connesse
    - tempi di percorrenza: length_m / velocita
    - capacita: eredita capacity_index dall'arricchimento
    - direzionalita: sensi unici (oneway, rotatorie) -> grafo orientato

Input:
    data-processed/osm-enriched/roads_enriched.parquet
    config/city-model.json

Output:
    data-processed/road-graph/road_nodes.parquet
    data-processed/road-graph/road_edges.parquet
    data-processed/road-graph/road_graph.graphml
    data-processed/road-graph/road_graph.pkl.gz
    data-processed/road-graph/metadata.json

Dipendenze:
    pip install geopandas shapely pyarrow pandas numpy networkx

Esecuzione:
    python scripts/07_build_road_graph.py
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
import pickle
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point

LOGGER = logging.getLogger("step07")

DEFAULT_NETWORK = {
    "snap_tolerance_m": 2.0,
    "roundabout_oneway": True,
    "min_speed_kmh_for_time": 5,
    "max_speed_kmh_for_time": 140,
    "default_speed_kmh": 30,
    "min_giant_component_edge_fraction": 0.80,
}


def load_network_config(path: Path) -> dict[str, Any]:
    cfg = dict(DEFAULT_NETWORK)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        cfg.update(data.get("network", {}))
        crs = data.get("crs", {})
        cfg["metric_crs"] = crs.get("metric", "EPSG:32634")
        LOGGER.info("Config caricata da %s", path)
    else:
        cfg["metric_crs"] = "EPSG:32634"
        LOGGER.warning("Config %s non trovata, uso i default.", path)
    return cfg


def effective_speed(speed: float, cfg: dict) -> float:
    if speed is None or not math.isfinite(speed) or speed <= 0:
        speed = cfg["default_speed_kmh"]
    return float(min(max(speed, cfg["min_speed_kmh_for_time"]),
                     cfg["max_speed_kmh_for_time"]))


def build_graph(roads: gpd.GeoDataFrame, cfg: dict) -> tuple[
        gpd.GeoDataFrame, gpd.GeoDataFrame, nx.MultiDiGraph]:
    tol = float(cfg["snap_tolerance_m"])
    roundabout_oneway = bool(cfg["roundabout_oneway"])

    roads = roads.reset_index(drop=True)
    metric = roads.to_crs(cfg["metric_crs"])
    geom_ll = roads.geometry.values
    geom_m = metric.geometry.values

    def snap_key(x: float, y: float) -> tuple[int, int]:
        return (int(round(x / tol)), int(round(y / tol)))

    # --- Pass 1: chiavi snappate per linea, conteggio occorrenze, estremi ----
    LOGGER.info("Snap dei vertici (tolleranza %.1f m) e indicizzazione nodi.", tol)
    keys_per_line: list[list[tuple[int, int]]] = []
    occ: Counter = Counter()
    endpoint_keys: set[tuple[int, int]] = set()
    key_lonlat: dict[tuple[int, int], tuple[float, float]] = {}

    for i in range(len(roads)):
        coords_m = list(geom_m[i].coords)
        coords_ll = list(geom_ll[i].coords)
        keys = [snap_key(x, y) for x, y in coords_m]
        keys_per_line.append(keys)
        for k, (lon, lat) in zip(keys, coords_ll):
            occ[k] += 1
            key_lonlat.setdefault(k, (lon, lat))
        endpoint_keys.add(keys[0])
        endpoint_keys.add(keys[-1])

    # Un vertice e' un nodo se e' un estremo oppure e' condiviso (>=2 occorrenze)
    node_keys = {k for k, c in occ.items() if c >= 2} | endpoint_keys
    key_to_id = {k: idx for idx, k in enumerate(sorted(node_keys))}
    LOGGER.info("Nodi identificati: %d (da %d vertici totali).",
                len(node_keys), sum(occ.values()))

    # --- Pass 2: segmentazione nei nodi -------------------------------------
    LOGGER.info("Segmentazione delle linee nei nodi.")
    edge_rows: list[dict[str, Any]] = []
    for i in range(len(roads)):
        keys = keys_per_line[i]
        coords_m = list(geom_m[i].coords)
        coords_ll = list(geom_ll[i].coords)
        split_idx = [j for j, k in enumerate(keys) if k in node_keys]
        if split_idx[0] != 0:
            split_idx.insert(0, 0)
        if split_idx[-1] != len(keys) - 1:
            split_idx.append(len(keys) - 1)

        row = roads.iloc[i]
        speed = float(row.get("speed_kmh")) if pd.notna(row.get("speed_kmh")) else None
        eff_speed = effective_speed(speed, cfg)
        oneway = bool(row.get("oneway_bool", False))
        junction = str(row.get("junction") or "").lower()
        if roundabout_oneway and junction in {"roundabout", "circular"}:
            oneway = True

        for a, b in zip(split_idx, split_idx[1:]):
            ku, kv = keys[a], keys[b]
            if ku == kv:
                continue
            seg_m = coords_m[a:b + 1]
            length = float(sum(
                math.dist(seg_m[j], seg_m[j + 1]) for j in range(len(seg_m) - 1)
            ))
            if length <= 0:
                continue
            seg_ll = coords_ll[a:b + 1]
            time_s = length / (eff_speed / 3.6)
            edge_rows.append({
                "u": key_to_id[ku],
                "v": key_to_id[kv],
                "length_m": round(length, 2),
                "road_class": row.get("road_class"),
                "speed_kmh": round(float(speed) if speed else eff_speed, 1),
                "time_s": round(time_s, 2),
                "capacity_index": float(row.get("capacity_index"))
                if pd.notna(row.get("capacity_index")) else None,
                "lanes_numeric": float(row.get("lanes_numeric"))
                if pd.notna(row.get("lanes_numeric")) else None,
                "oneway": oneway,
                "name": row.get("name"),
                "osm_id": row.get("osm_id"),
                "geometry": LineString(seg_ll),
            })

    edges = gpd.GeoDataFrame(edge_rows, geometry="geometry", crs=roads.crs)
    edges.insert(0, "edge_id", range(len(edges)))
    LOGGER.info("Segmenti (archi non orientati): %d.", len(edges))

    # --- Nodi ---------------------------------------------------------------
    node_rows = [{
        "node_id": key_to_id[k],
        "lon": key_lonlat[k][0],
        "lat": key_lonlat[k][1],
        "geometry": Point(key_lonlat[k]),
    } for k in node_keys]
    nodes = gpd.GeoDataFrame(node_rows, geometry="geometry", crs=roads.crs)
    nodes = nodes.sort_values("node_id").reset_index(drop=True)

    # --- Grafo orientato (direzionalita) ------------------------------------
    LOGGER.info("Costruzione del grafo orientato (MultiDiGraph).")
    graph = nx.MultiDiGraph()
    for _, nd in nodes.iterrows():
        graph.add_node(int(nd["node_id"]), x=float(nd["lon"]), y=float(nd["lat"]))
    for _, e in edges.iterrows():
        attrs = dict(
            edge_id=int(e["edge_id"]),
            length_m=float(e["length_m"]),
            speed_kmh=float(e["speed_kmh"]),
            time_s=float(e["time_s"]),
            road_class=str(e["road_class"]),
            capacity_index=float(e["capacity_index"]) if e["capacity_index"] is not None
            and pd.notna(e["capacity_index"]) else 0.0,
            oneway=bool(e["oneway"]),
        )
        u, v = int(e["u"]), int(e["v"])
        graph.add_edge(u, v, **attrs, reversed=False)
        if not e["oneway"]:
            graph.add_edge(v, u, **attrs, reversed=True)

    # --- Componenti (debolmente connesse) -----------------------------------
    LOGGER.info("Calcolo componenti connesse.")
    comps = sorted(nx.weakly_connected_components(graph), key=len, reverse=True)
    node_component = {}
    for rank, comp in enumerate(comps):
        for n in comp:
            node_component[n] = rank
    nx.set_node_attributes(graph, node_component, "component")

    nodes["component"] = nodes["node_id"].map(node_component).astype("Int64")
    degree = dict(nx.Graph(graph).degree())
    nodes["degree"] = nodes["node_id"].map(degree).fillna(0).astype(int)
    edges["component"] = edges["u"].map(node_component).astype("Int64")

    return nodes, edges, graph


def write_graphml(graph: nx.MultiDiGraph, path: Path) -> None:
    # graphml non ammette None: normalizza gli attributi
    clean = nx.MultiDiGraph()
    for n, data in graph.nodes(data=True):
        clean.add_node(n, **{k: (v if v is not None else 0) for k, v in data.items()})
    for u, v, data in graph.edges(data=True):
        clean.add_edge(u, v, **{k: (v2 if v2 is not None else 0)
                                for k, v2 in data.items()})
    nx.write_graphml(clean, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roads", type=Path,
                        default=Path("data-processed/osm-enriched/roads_enriched.parquet"))
    parser.add_argument("--config", type=Path, default=Path("config/city-model.json"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("data-processed/road-graph"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_network_config(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    started = datetime.now(timezone.utc)
    roads = gpd.read_parquet(args.roads)
    LOGGER.info("Strade in ingresso: %d.", len(roads))

    nodes, edges, graph = build_graph(roads, cfg)

    # Statistiche componenti
    comp_sizes_edges = edges["component"].value_counts().sort_index()
    giant_edges = int(comp_sizes_edges.iloc[0]) if len(comp_sizes_edges) else 0
    giant_frac = giant_edges / len(edges) if len(edges) else 0.0
    LOGGER.info("Componente principale: %d/%d archi (%.2f%%), %d componenti totali.",
                giant_edges, len(edges), giant_frac * 100,
                nodes["component"].nunique())
    if giant_frac < cfg["min_giant_component_edge_fraction"]:
        LOGGER.warning("Componente principale sotto la soglia (%.0f%%).",
                       cfg["min_giant_component_edge_fraction"] * 100)

    # Output
    nodes_path = args.output_dir / "road_nodes.parquet"
    edges_path = args.output_dir / "road_edges.parquet"
    graphml_path = args.output_dir / "road_graph.graphml"
    pkl_path = args.output_dir / "road_graph.pkl.gz"

    nodes.to_parquet(nodes_path, index=False)
    edges.to_parquet(edges_path, index=False)
    LOGGER.info("Scrittura graphml.")
    write_graphml(graph, graphml_path)
    LOGGER.info("Scrittura pickle compresso.")
    with gzip.open(pkl_path, "wb") as fh:
        pickle.dump(graph, fh, protocol=pickle.HIGHEST_PROTOCOL)

    finished = datetime.now(timezone.utc)
    metadata = {
        "status": "completed",
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "duration_seconds": (finished - started).total_seconds(),
        "snap_tolerance_m": cfg["snap_tolerance_m"],
        "input_roads": int(len(roads)),
        "nodes": int(len(nodes)),
        "edges_undirected": int(len(edges)),
        "directed_edges": int(graph.number_of_edges()),
        "components": int(nodes["component"].nunique()),
        "giant_component_edge_fraction": round(giant_frac, 4),
        "total_network_km": round(float(edges["length_m"].sum()) / 1000, 1),
        "outputs": {
            "nodes": str(nodes_path.resolve()),
            "edges": str(edges_path.resolve()),
            "graphml": str(graphml_path.resolve()),
            "pickle": str(pkl_path.resolve()),
        },
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    LOGGER.info("=" * 60)
    LOGGER.info("STEP 07 completato: %d nodi, %d archi (%d orientati), %.1f km.",
                len(nodes), len(edges), graph.number_of_edges(),
                metadata["total_network_km"])
    LOGGER.info("Output: %s", args.output_dir)


if __name__ == "__main__":
    main()
