#!/usr/bin/env python3
"""
STEP 09, stima popolazione, famiglie, posti di lavoro, studenti e attrattivita.

Metodo:
    - Popolazione: la popolazione di ogni zona (cella censuaria) viene distribuita
      sugli edifici in base a floor_area_m2 * fattore_residenziale(categoria).
      La conservazione per zona e' garantita col metodo del resto maggiore.
    - Famiglie: popolazione / household_size.
    - Lavori: floor_area_m2 / (m2 per addetto). La categoria di impiego di un
      edificio e' raffinata dai POI in esso contenuti (un edificio "other" con
      POI ufficio usa la densita' di lavoro degli uffici).
    - Studenti: edifici/POI education, floor_area / sqm_per_student.
    - Attrattivita' (destinazione): lavori + peso attrazione dei POI per zona.

Input:
    data-processed/osm-enriched/buildings_enriched.parquet
    data-processed/osm-enriched/pois_enriched.parquet
    data-processed/zones/zones.parquet
    config/city-model.json

Output:
    data-processed/demand/buildings_demand.parquet
    data-processed/demand/zones_demand.parquet
    data-processed/demand/metadata.json

Esecuzione:
    python scripts/09_estimate_population_jobs.py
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

LOGGER = logging.getLogger("step09")


def load_config(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not path.exists():
        LOGGER.warning("Config %s non trovata: alcune stime useranno i default.", path)
    crs = data.get("crs", {})
    return {
        "metric_crs": crs.get("metric", "EPSG:32634"),
        "geographic_crs": crs.get("geographic", "EPSG:4326"),
        "population": data.get("population", {}),
        "jobs": data.get("jobs", {}),
    }


def largest_remainder(weights: np.ndarray, total: int) -> np.ndarray:
    """Distribuisce un intero 'total' proporzionalmente ai pesi, conservando la somma."""
    if total <= 0 or len(weights) == 0:
        return np.zeros(len(weights), dtype=np.int64)
    wsum = weights.sum()
    if wsum <= 0:
        # nessun peso: distribuzione uniforme
        weights = np.ones(len(weights))
        wsum = float(len(weights))
    exact = weights / wsum * total
    base = np.floor(exact).astype(np.int64)
    remainder = int(total - base.sum())
    if remainder > 0:
        order = np.argsort(-(exact - base))[:remainder]
        base[order] += 1
    return base


def refine_employment_category(buildings: gpd.GeoDataFrame, pois: gpd.GeoDataFrame,
                               cfg: dict) -> pd.Series:
    """Categoria di impiego per edificio, raffinata dai POI contenuti."""
    workplace = set(cfg["jobs"].get("workplace_poi_categories", []))
    emp = buildings["building_category"].astype(str).copy()
    if pois is None or not len(pois) or "poi_category" not in pois.columns:
        return emp

    poly = buildings[["geometry"]].copy()
    pts = pois[pois["poi_category"].isin(workplace)][["poi_category", "geometry"]].copy()
    if not len(pts):
        return emp
    pts["geometry"] = pts.geometry.representative_point()
    joined = gpd.sjoin(pts, poly, how="inner", predicate="within")
    if not len(joined):
        return emp
    # categoria POI dominante per edificio
    dominant = (joined.groupby(["index_right", "poi_category"]).size()
                .reset_index(name="n")
                .sort_values(["index_right", "n"], ascending=[True, False])
                .drop_duplicates("index_right")
                .set_index("index_right")["poi_category"])
    emp.loc[dominant.index] = dominant.values
    LOGGER.info("Categoria di impiego raffinata da POI per %d edifici.", len(dominant))
    return emp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--buildings", type=Path,
                        default=Path("data-processed/osm-enriched/buildings_enriched.parquet"))
    parser.add_argument("--pois", type=Path,
                        default=Path("data-processed/osm-enriched/pois_enriched.parquet"))
    parser.add_argument("--zones", type=Path,
                        default=Path("data-processed/zones/zones.parquet"))
    parser.add_argument("--config", type=Path, default=Path("config/city-model.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data-processed/demand"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config)
    geo = cfg["geographic_crs"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)

    pcfg = cfg["population"]
    jcfg = cfg["jobs"]
    hh_size = float(pcfg.get("household_size", 2.3))
    res_share_map = pcfg.get("residential_share", {})
    res_default = float(res_share_map.get("_default", 0.7))
    sqm_per_job = jcfg.get("sqm_per_job", {})
    sqm_per_student = float(jcfg.get("sqm_per_student", 12))
    min_floor = float(jcfg.get("job_min_floor_area_m2", 30))
    student_cats = set(jcfg.get("student_categories", ["education"]))
    poi_coef = float(jcfg.get("poi_attraction_coef", 1.0))

    buildings = gpd.read_parquet(args.buildings).to_crs(geo).reset_index(drop=True)
    zones = gpd.read_parquet(args.zones).to_crs(geo)
    pois = gpd.read_parquet(args.pois).to_crs(geo) if args.pois.exists() else None
    LOGGER.info("Edifici: %d, zone: %d, POI: %s.",
                len(buildings), len(zones),
                len(pois) if pois is not None else "n/d")

    # --- Assegna edifici alle zone (rep point within cella) -----------------
    b_pts = buildings[["geometry"]].copy()
    b_pts["geometry"] = b_pts.geometry.representative_point()
    zj = gpd.sjoin(b_pts, zones[["zone_id", "geometry"]], how="left", predicate="within")
    zj = zj[~zj.index.duplicated(keep="first")]
    buildings["zone_id"] = zj["zone_id"].values
    in_zone = buildings["zone_id"].notna()
    LOGGER.info("Edifici assegnati a una zona: %d / %d.", int(in_zone.sum()), len(buildings))

    # --- Quota residenziale vs quota impiego (dalla categoria originale) -----
    # La superficie di un edificio e' divisa fra abitazioni e posti di lavoro:
    # questo evita di contare gli stessi m2 sia come case sia come impiego.
    buildings["res_share"] = (buildings["building_category"].map(res_share_map)
                              .fillna(res_default).astype(float))
    floor = buildings["floor_area_m2"].clip(lower=0)
    buildings["res_weight"] = floor * buildings["res_share"]
    buildings["employment_floor_m2"] = floor * (1.0 - buildings["res_share"])
    buildings["population"] = 0

    zone_pop = zones.set_index("zone_id")["population"].to_dict()
    pop_series = np.zeros(len(buildings), dtype=np.int64)
    unallocated = 0
    # groupby sul frame completo: le posizioni restituite sono allineate a
    # pop_series; le righe con zone_id nullo sono escluse automaticamente.
    idx_by_zone = buildings.groupby("zone_id").indices
    for zid, idx in idx_by_zone.items():
        total = int(zone_pop.get(zid, 0))
        if total <= 0:
            continue
        w = buildings["res_weight"].values[idx]
        if w.sum() <= 0:
            # nessun edificio residenziale: usa tutti gli edifici della zona
            w = buildings["floor_area_m2"].values[idx].clip(min=1)
        alloc = largest_remainder(w, total)
        pop_series[idx] = alloc
    # popolazione delle zone senza edifici
    zones_with_buildings = set(idx_by_zone.keys())
    for zid, total in zone_pop.items():
        if total > 0 and zid not in zones_with_buildings:
            unallocated += int(total)
    buildings["population"] = pop_series
    buildings["households"] = np.round(buildings["population"] / hh_size).astype(int)

    # --- Categoria di impiego raffinata dai POI + lavori --------------------
    buildings["employment_category"] = refine_employment_category(buildings, pois, cfg)

    def job_density(cat: str) -> float:
        return float(sqm_per_job.get(str(cat), sqm_per_job.get("other", 200)))

    dens = buildings["employment_category"].map(job_density).astype(float)
    emp_floor = buildings["employment_floor_m2"]
    raw_jobs = emp_floor / dens
    jobs = np.floor(raw_jobs + 0.5).astype(np.int64)
    # quota di impiego troppo piccola -> 0 lavori
    jobs[emp_floor.values < min_floor] = 0
    buildings["jobs"] = jobs

    # --- Studenti (dalla quota di impiego degli edifici scolastici) ---------
    is_student = buildings["employment_category"].isin(student_cats)
    students = np.where(
        is_student,
        np.floor(emp_floor / sqm_per_student + 0.5),
        0,
    ).astype(np.int64)
    buildings["students"] = students

    # --- Attrazione POI per zona -------------------------------------------
    poi_attraction = pd.Series(0.0, index=zones["zone_id"].values)
    if pois is not None and "attraction_weight" in pois.columns:
        p_pts = pois[["attraction_weight", "geometry"]].copy()
        p_pts["geometry"] = p_pts.geometry.representative_point()
        pj = gpd.sjoin(p_pts, zones[["zone_id", "geometry"]], how="inner", predicate="within")
        poi_attraction = pj.groupby("zone_id")["attraction_weight"].sum()

    # --- Aggregazione per zona ---------------------------------------------
    agg = (buildings[in_zone].groupby("zone_id")
           .agg(population_alloc=("population", "sum"),
                households=("households", "sum"),
                jobs=("jobs", "sum"),
                students=("students", "sum"),
                n_buildings=("population", "size"))
           .reset_index())
    zones_demand = zones.merge(agg, on="zone_id", how="left")
    for col in ["population_alloc", "households", "jobs", "students", "n_buildings"]:
        zones_demand[col] = zones_demand[col].fillna(0).astype(int)
    zones_demand["poi_attraction"] = (zones_demand["zone_id"].map(poi_attraction)
                                      .fillna(0.0).round(2))
    zones_demand["attractiveness"] = (zones_demand["jobs"]
                                     + poi_coef * zones_demand["poi_attraction"]).round(2)

    # --- Output -------------------------------------------------------------
    keep_b = ["osm_id", "building_category", "employment_category", "area_m2",
              "floor_area_m2", "levels", "zone_id", "population", "households",
              "jobs", "students", "geometry"]
    keep_b = [c for c in keep_b if c in buildings.columns]
    b_out = buildings[keep_b].copy()
    b_out["zone_id"] = b_out["zone_id"].astype("Int64")

    b_path = args.output_dir / "buildings_demand.parquet"
    z_path = args.output_dir / "zones_demand.parquet"
    b_out.to_parquet(b_path, index=False)
    zones_demand.to_parquet(z_path, index=False)

    finished = datetime.now(timezone.utc)
    metadata = {
        "status": "completed",
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "duration_seconds": (finished - started).total_seconds(),
        "buildings": int(len(buildings)),
        "buildings_in_zone": int(in_zone.sum()),
        "zones": int(len(zones_demand)),
        "census_population": int(zones["population"].sum()),
        "allocated_population": int(buildings["population"].sum()),
        "unallocated_population": int(unallocated),
        "total_households": int(buildings["households"].sum()),
        "total_jobs": int(buildings["jobs"].sum()),
        "total_students": int(buildings["students"].sum()),
        "jobs_per_capita": round(float(buildings["jobs"].sum())
                                 / max(int(buildings["population"].sum()), 1), 3),
        "buildings_with_jobs": int((buildings["jobs"] > 0).sum()),
        "buildings_with_population": int((buildings["population"] > 0).sum()),
        "outputs": {"buildings": str(b_path.resolve()), "zones": str(z_path.resolve())},
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    LOGGER.info("=" * 60)
    LOGGER.info("STEP 09 completato.")
    LOGGER.info("Popolazione: censita %d, allocata %d, non allocata %d.",
                metadata["census_population"], metadata["allocated_population"],
                metadata["unallocated_population"])
    LOGGER.info("Famiglie %d | Lavori %d (%.2f per abitante) | Studenti %d.",
                metadata["total_households"], metadata["total_jobs"],
                metadata["jobs_per_capita"], metadata["total_students"])
    LOGGER.info("Output: %s", args.output_dir)


if __name__ == "__main__":
    main()
