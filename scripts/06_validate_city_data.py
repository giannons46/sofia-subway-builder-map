#!/usr/bin/env python3
"""
STEP 06, valida i layer OSM arricchiti prima di costruire grafo, zone e domanda.

Controlli:
    - geometrie (validità, vuote, nulle, CRS)
    - duplicati (osm_id, geometria)
    - copertura (dentro il confine, celle censuarie popolate coperte da edifici)
    - colonne richieste e range di valori
    - bilanciamento delle categorie (intercetta bug come "una categoria al 99%")
    - report HTML + mappe PNG

Input:
    data-processed/osm-enriched/*_enriched.parquet
    data-inputs/census/Grid Sofia 2022.zip
    data-inputs/osm/sofia-boundary.geojson
    config/city-model.json

Output:
    reports/city-validation.json
    reports/city-validation.html
    reports/validation-maps/*.png

Dipendenze:
    pip install geopandas shapely pyarrow pandas numpy matplotlib

Esecuzione:
    python scripts/06_validate_city_data.py
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

LOGGER = logging.getLogger("step06")

PASS = "pass"
WARN = "warn"
FAIL = "fail"
SEVERITY_ORDER = {PASS: 0, WARN: 1, FAIL: 2}

LAYERS = ["buildings", "roads", "railways", "transit", "pois"]


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
DEFAULT_CONFIG: dict[str, Any] = {
    "crs": {"geographic": "EPSG:4326", "metric": "EPSG:32634", "census": "EPSG:3035"},
    "validation": {
        "min_features": {
            "buildings": 50000, "roads": 20000, "railways": 500,
            "transit": 500, "pois": 5000,
        },
        "required_columns": {
            "buildings": ["geometry", "area_m2", "building_category", "levels",
                          "floor_area_m2", "demand_weight"],
            "roads": ["geometry", "length_m", "road_class", "speed_kmh",
                      "lanes_numeric", "oneway_bool", "capacity_index"],
            "railways": ["geometry", "rail_category"],
            "transit": ["geometry", "transit_category"],
            "pois": ["geometry", "poi_category"],
        },
        "geometry": {
            "max_invalid_fraction": 0.0,
            "max_empty_fraction": 0.0,
            "max_null_fraction": 0.0,
        },
        "duplicates": {
            "max_osm_id_duplicate_fraction": 0.01,
            "max_geometry_duplicate_fraction": 0.01,
        },
        "category_balance": {
            "neutral_categories": ["other", "unknown", "none", ""],
            "max_single_category_fraction": 0.90,
            "fields": {
                "buildings": "building_category",
                "pois": "poi_category",
                "railways": "rail_category",
            },
        },
        "value_ranges": {
            "roads.speed_kmh": [5, 140],
            "roads.lanes_numeric": [1, 12],
            "buildings.levels": [1, 80],
            "buildings.area_m2": [1, 500000],
        },
        "coverage": {
            "census_populated_min_building_coverage": 0.90,
            "boundary_min_feature_fraction_inside": 0.98,
        },
        "expected_categories": {
            "buildings": ["residential", "office", "retail", "industrial"],
            "railways": ["metro", "tram_or_light_rail", "heavy_rail"],
            "transit": ["metro_entrance", "tram_stop", "bus_stop"],
        },
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: Path) -> dict[str, Any]:
    if path.exists():
        user = json.loads(path.read_text(encoding="utf-8"))
        LOGGER.info("Config caricata da %s", path)
        return deep_merge(DEFAULT_CONFIG, user)
    LOGGER.warning("Config %s non trovata, uso i default incorporati.", path)
    return DEFAULT_CONFIG


# --------------------------------------------------------------------------- #
# Raccolta risultati
# --------------------------------------------------------------------------- #
class Report:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def add(self, check_id: str, layer: str, severity: str,
            message: str, metrics: dict[str, Any] | None = None) -> None:
        self.checks.append({
            "id": check_id,
            "layer": layer,
            "severity": severity,
            "message": message,
            "metrics": metrics or {},
        })
        log = {PASS: LOGGER.info, WARN: LOGGER.warning, FAIL: LOGGER.error}[severity]
        log("[%s/%s] %s", layer, check_id, message)

    def overall(self) -> str:
        if any(c["severity"] == FAIL for c in self.checks):
            return FAIL
        if any(c["severity"] == WARN for c in self.checks):
            return WARN
        return PASS

    def counts(self) -> dict[str, int]:
        out = {PASS: 0, WARN: 0, FAIL: 0}
        for c in self.checks:
            out[c["severity"]] += 1
        return out


# --------------------------------------------------------------------------- #
# Controlli
# --------------------------------------------------------------------------- #
def check_layer(name: str, gdf: gpd.GeoDataFrame, cfg: dict, report: Report) -> None:
    v = cfg["validation"]
    n = len(gdf)

    # 1. Numero minimo di feature
    min_feat = v["min_features"].get(name, 0)
    if n < min_feat:
        report.add("feature_count", name, FAIL,
                   f"Solo {n} feature (attese >= {min_feat}).",
                   {"features": n, "min_expected": min_feat})
    else:
        report.add("feature_count", name, PASS,
                   f"{n} feature (>= {min_feat}).", {"features": n})

    # 2. Colonne richieste
    required = v["required_columns"].get(name, [])
    missing = [c for c in required if c not in gdf.columns]
    if missing:
        report.add("required_columns", name, FAIL,
                   f"Colonne mancanti: {missing}.", {"missing": missing})
    else:
        report.add("required_columns", name, PASS,
                   "Tutte le colonne richieste presenti.", {})

    # 3. CRS
    expected_crs = cfg["crs"]["geographic"]
    actual = None if gdf.crs is None else gdf.crs.to_string()
    ok_crs = gdf.crs is not None and gdf.crs.to_epsg() == 4326
    report.add("crs", name, PASS if ok_crs else FAIL,
               f"CRS = {actual} (atteso {expected_crs}).", {"crs": actual})

    # 4. Geometrie
    geom = gdf.geometry
    null_g = int(geom.isna().sum())
    non_null = geom[~geom.isna()]
    empty_g = int(non_null.is_empty.sum())
    invalid_g = int((~non_null.is_valid).sum())
    gcfg = v["geometry"]
    for label, count, key in [
        ("nulle", null_g, "max_null_fraction"),
        ("vuote", empty_g, "max_empty_fraction"),
        ("invalide", invalid_g, "max_invalid_fraction"),
    ]:
        frac = count / n if n else 0.0
        sev = FAIL if frac > gcfg[key] else PASS
        report.add(f"geometry_{label}", name, sev,
                   f"Geometrie {label}: {count} ({frac:.3%}).",
                   {"count": count, "fraction": round(frac, 6)})

    # 5. Duplicati osm_id
    dcfg = v["duplicates"]
    if "osm_id" in gdf.columns:
        dup = int(gdf["osm_id"].duplicated(keep=False).sum())
        frac = dup / n if n else 0.0
        sev = WARN if frac > dcfg["max_osm_id_duplicate_fraction"] else PASS
        report.add("duplicate_osm_id", name, sev,
                   f"osm_id duplicati: {dup} righe ({frac:.3%}).",
                   {"count": dup, "fraction": round(frac, 6)})

    # 6. Duplicati di geometria (hash WKB)
    try:
        wkb = non_null.geometry.to_wkb()
        dup_geom = int(pd.Series(wkb).duplicated(keep=False).sum())
        frac = dup_geom / n if n else 0.0
        sev = WARN if frac > dcfg["max_geometry_duplicate_fraction"] else PASS
        report.add("duplicate_geometry", name, sev,
                   f"Geometrie duplicate: {dup_geom} ({frac:.3%}).",
                   {"count": dup_geom, "fraction": round(frac, 6)})
    except Exception as exc:  # noqa: BLE001
        report.add("duplicate_geometry", name, WARN,
                   f"Impossibile calcolare duplicati geometria: {exc}", {})

    # 7. Range di valori
    for full_key, (lo, hi) in v["value_ranges"].items():
        layer_key, col = full_key.split(".", 1)
        if layer_key != name or col not in gdf.columns:
            continue
        s = pd.to_numeric(gdf[col], errors="coerce")
        out_of_range = int(((s < lo) | (s > hi)).sum())
        frac = out_of_range / n if n else 0.0
        sev = WARN if out_of_range > 0 else PASS
        report.add(f"range_{col}", name, sev,
                   f"{col} fuori range [{lo},{hi}]: {out_of_range} ({frac:.2%}). "
                   f"min={_fmt(s.min())} max={_fmt(s.max())}.",
                   {"out_of_range": out_of_range, "min": _num(s.min()),
                    "max": _num(s.max())})

    # 8. Bilanciamento categorie
    cbal = v["category_balance"]
    cat_field = cbal["fields"].get(name)
    if cat_field and cat_field in gdf.columns:
        neutral = {str(x).lower() for x in cbal["neutral_categories"]}
        counts = gdf[cat_field].astype(str).str.lower().value_counts()
        report.add(f"category_distribution_{cat_field}", name, PASS,
                   f"Distribuzione {cat_field}: "
                   + ", ".join(f"{k}={vv}" for k, vv in counts.head(12).items()),
                   {"distribution": {str(k): int(vv) for k, vv in counts.items()}})
        non_neutral = counts[~counts.index.isin(neutral)]
        if len(non_neutral):
            top_cat = non_neutral.index[0]
            top_frac = non_neutral.iloc[0] / n if n else 0.0
            if top_frac > cbal["max_single_category_fraction"]:
                report.add("category_balance", name, FAIL,
                           f"La categoria '{top_cat}' copre il {top_frac:.1%} "
                           f"(> {cbal['max_single_category_fraction']:.0%}): "
                           "possibile bug di classificazione.",
                           {"category": str(top_cat), "fraction": round(top_frac, 4)})
            else:
                report.add("category_balance", name, PASS,
                           f"Categoria non-neutra dominante '{top_cat}' al "
                           f"{top_frac:.1%} (entro soglia).",
                           {"category": str(top_cat), "fraction": round(top_frac, 4)})

    # 9. Categorie attese presenti
    expected = v["expected_categories"].get(name)
    if expected and cat_field and cat_field in gdf.columns:
        present = set(gdf[cat_field].astype(str).unique())
        missing_cats = [c for c in expected if c not in present]
        sev = WARN if missing_cats else PASS
        report.add("expected_categories", name, sev,
                   ("Categorie attese assenti: " + str(missing_cats)) if missing_cats
                   else "Tutte le categorie attese presenti.",
                   {"missing": missing_cats})


def check_boundary(name: str, gdf: gpd.GeoDataFrame, boundary: gpd.GeoDataFrame,
                   cfg: dict, report: Report) -> None:
    thr = cfg["validation"]["coverage"]["boundary_min_feature_fraction_inside"]
    poly = boundary.to_crs(4326).union_all()
    # Usa i rappresentative_point per robustezza (dentro la geometria)
    reps = gdf.geometry.representative_point()
    inside = int(reps.within(poly.buffer(0.005)).sum())  # ~500 m di tolleranza
    frac = inside / len(gdf) if len(gdf) else 0.0
    sev = WARN if frac < thr else PASS
    report.add("boundary_coverage", name, sev,
               f"Feature dentro il confine (tolleranza ~500 m): {inside}/{len(gdf)} "
               f"({frac:.2%}).", {"inside": inside, "fraction": round(frac, 4)})


def check_census_coverage(buildings: gpd.GeoDataFrame, census: gpd.GeoDataFrame,
                          cfg: dict, report: Report) -> gpd.GeoDataFrame:
    thr = cfg["validation"]["coverage"]["census_populated_min_building_coverage"]
    census4326 = census.to_crs(4326)
    pop_col = "T" if "T" in census.columns else None
    b_pts = buildings.copy()
    b_pts["geometry"] = b_pts.geometry.representative_point()
    joined = gpd.sjoin(b_pts[["geometry"]], census4326.reset_index()[["index", "geometry"]],
                       how="left", predicate="within")
    counts = joined.groupby("index").size()
    census4326 = census4326.copy()
    census4326["n_buildings"] = census4326.index.map(counts).fillna(0).astype(int)

    if pop_col:
        populated = census4326[census4326[pop_col] > 0]
        covered = int((populated["n_buildings"] > 0).sum())
        total = len(populated)
        frac = covered / total if total else 0.0
        sev = WARN if frac < thr else PASS
        report.add("census_building_coverage", "census", sev,
                   f"Celle censuarie popolate con >=1 edificio: {covered}/{total} "
                   f"({frac:.2%}).", {"covered": covered, "total": total,
                                       "fraction": round(frac, 4)})
        empty_pop = populated[populated["n_buildings"] == 0]
        if len(empty_pop):
            report.add("census_empty_populated", "census", WARN,
                       f"{len(empty_pop)} celle popolate senza edifici OSM "
                       "(possibile lacuna di copertura).",
                       {"cells": int(len(empty_pop)),
                        "population": int(empty_pop[pop_col].sum())})
    return census4326


# --------------------------------------------------------------------------- #
# Mappe
# --------------------------------------------------------------------------- #
def generate_maps(layers: dict[str, gpd.GeoDataFrame], boundary: gpd.GeoDataFrame,
                  census4326: gpd.GeoDataFrame, maps_dir: Path) -> dict[str, Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    maps_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    bpoly = boundary.to_crs(4326)

    # Mappa 1: copertura censuaria + confine + strade
    try:
        fig, ax = plt.subplots(figsize=(9, 9))
        census4326.plot(ax=ax, column="T", cmap="YlOrRd", scheme=None,
                        linewidth=0.2, edgecolor="#cccccc", legend=True,
                        legend_kwds={"label": "Popolazione (T)", "shrink": 0.5})
        if "roads" in layers:
            layers["roads"].plot(ax=ax, color="#3366aa", linewidth=0.15, alpha=0.5)
        bpoly.boundary.plot(ax=ax, color="black", linewidth=1.2)
        ax.set_title("Copertura: popolazione censuaria + rete stradale + confine")
        ax.set_axis_off()
        p = maps_dir / "coverage.png"
        fig.tight_layout(); fig.savefig(p, dpi=110); plt.close(fig)
        out["coverage"] = p
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Mappa copertura fallita: %s", exc)

    # Mappa 2: trasporto su ferro + fermate
    try:
        fig, ax = plt.subplots(figsize=(9, 9))
        bpoly.boundary.plot(ax=ax, color="#dddddd", linewidth=1.0)
        rw = layers.get("railways")
        if rw is not None and "rail_category" in rw.columns:
            colors = {"metro": "#d62728", "tram_or_light_rail": "#2ca02c",
                      "heavy_rail": "#1f77b4", "rail_service": "#7f7f7f",
                      "monorail": "#9467bd", "inactive": "#cccccc", "other": "#bbbbbb"}
            for cat, sub in rw.groupby("rail_category"):
                sub.plot(ax=ax, color=colors.get(str(cat), "#999999"),
                         linewidth=1.0, label=str(cat))
        tr = layers.get("transit")
        if tr is not None and "transit_category" in tr.columns:
            pts = tr[tr.geometry.geom_type == "Point"]
            key = pts["transit_category"].isin(["metro_entrance", "tram_stop", "rail_station"])
            pts[key].plot(ax=ax, markersize=6, color="black", alpha=0.6)
        ax.legend(fontsize=7, loc="upper right")
        ax.set_title("Trasporto su ferro (per categoria) + fermate chiave")
        ax.set_axis_off()
        p = maps_dir / "transit.png"
        fig.tight_layout(); fig.savefig(p, dpi=110); plt.close(fig)
        out["transit"] = p
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Mappa trasporto fallita: %s", exc)

    # Mappa 3: edifici per categoria (campione centroidi)
    try:
        b = layers.get("buildings")
        if b is not None and "building_category" in b.columns:
            fig, ax = plt.subplots(figsize=(9, 9))
            bpoly.boundary.plot(ax=ax, color="#dddddd", linewidth=1.0)
            sample = b.sample(min(len(b), 15000), random_state=1).copy()
            sample["geometry"] = sample.geometry.representative_point()
            sample.plot(ax=ax, column="building_category", markersize=2,
                        legend=True, legend_kwds={"fontsize": 7, "loc": "upper right"},
                        cmap="tab10")
            ax.set_title("Edifici per categoria (campione 15k centroidi)")
            ax.set_axis_off()
            p = maps_dir / "buildings.png"
            fig.tight_layout(); fig.savefig(p, dpi=110); plt.close(fig)
            out["buildings"] = p
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Mappa edifici fallita: %s", exc)

    return out


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
def _img_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def write_html(report: Report, meta: dict, maps: dict[str, Path],
               out_path: Path) -> None:
    overall = report.overall()
    counts = report.counts()
    badge = {PASS: "#2e7d32", WARN: "#f9a825", FAIL: "#c62828"}
    sev_label = {PASS: "PASS", WARN: "WARN", FAIL: "FAIL"}

    rows = []
    for c in sorted(report.checks, key=lambda x: (-SEVERITY_ORDER[x["severity"]], x["layer"])):
        rows.append(
            f"<tr class='{c['severity']}'>"
            f"<td><span class='dot' style='background:{badge[c['severity']]}'></span>"
            f"{sev_label[c['severity']]}</td>"
            f"<td>{html.escape(c['layer'])}</td>"
            f"<td>{html.escape(c['id'])}</td>"
            f"<td>{html.escape(c['message'])}</td></tr>"
        )

    imgs = []
    titles = {"coverage": "Copertura", "transit": "Trasporto su ferro",
              "buildings": "Edifici per categoria"}
    for key, path in maps.items():
        imgs.append(
            f"<figure><figcaption>{html.escape(titles.get(key, key))}</figcaption>"
            f"<img src='data:image/png;base64,{_img_b64(path)}'/></figure>"
        )

    doc = f"""<!doctype html><html lang="it"><head><meta charset="utf-8">
<title>Validazione dati citta - {html.escape(meta.get('city',''))}</title>
<style>
 body{{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:0;background:#f5f6f8;color:#1a1a1a}}
 header{{background:#1f2933;color:#fff;padding:24px 32px}}
 h1{{margin:0 0 6px;font-size:22px}}
 .status{{display:inline-block;padding:4px 14px;border-radius:14px;color:#fff;font-weight:600}}
 main{{padding:24px 32px;max-width:1200px;margin:0 auto}}
 .summary{{display:flex;gap:16px;margin:16px 0}}
 .card{{background:#fff;border-radius:10px;padding:14px 20px;box-shadow:0 1px 3px rgba(0,0,0,.1)}}
 .card b{{font-size:24px;display:block}}
 table{{width:100%;border-collapse:collapse;background:#fff;border-radius:10px;overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,.1)}}
 th,td{{text-align:left;padding:9px 12px;font-size:13px;border-bottom:1px solid #eee;vertical-align:top}}
 th{{background:#eef1f4}}
 tr.fail{{background:#fdecea}} tr.warn{{background:#fff8e1}}
 .dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}}
 figure{{margin:0 0 24px}} figcaption{{font-weight:600;margin-bottom:6px}}
 img{{max-width:100%;border-radius:10px;box-shadow:0 1px 4px rgba(0,0,0,.15)}}
 .maps{{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-top:24px}}
</style></head><body>
<header>
 <h1>Validazione dati citta &middot; {html.escape(meta.get('city',''))}</h1>
 <div>Step 06 &middot; {html.escape(meta.get('generated_utc',''))}</div>
 <p><span class="status" style="background:{badge[overall]}">{sev_label[overall]}</span></p>
</header>
<main>
 <div class="summary">
  <div class="card"><b>{counts[PASS]}</b>pass</div>
  <div class="card"><b>{counts[WARN]}</b>warn</div>
  <div class="card"><b>{counts[FAIL]}</b>fail</div>
 </div>
 <h2>Controlli</h2>
 <table><thead><tr><th>Esito</th><th>Layer</th><th>Controllo</th><th>Dettaglio</th></tr></thead>
 <tbody>{''.join(rows)}</tbody></table>
 <h2>Mappe</h2>
 <div class="maps">{''.join(imgs)}</div>
</main></body></html>"""
    out_path.write_text(doc, encoding="utf-8")


# --------------------------------------------------------------------------- #
# Utilità
# --------------------------------------------------------------------------- #
def _num(x: Any) -> float | None:
    try:
        if x is None or pd.isna(x):
            return None
        return float(x)
    except Exception:  # noqa: BLE001
        return None


def _fmt(x: Any) -> str:
    n = _num(x)
    return "n/d" if n is None else f"{n:.3g}"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--enriched-dir", type=Path, default=Path("data-processed/osm-enriched"))
    p.add_argument("--census", type=Path, default=Path("data-inputs/census/Grid Sofia 2022.zip"))
    p.add_argument("--boundary", type=Path, default=Path("data-inputs/osm/sofia-boundary.geojson"))
    p.add_argument("--config", type=Path, default=Path("config/city-model.json"))
    p.add_argument("--output-dir", type=Path, default=Path("reports"))
    p.add_argument("--no-maps", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report = Report()
    layers: dict[str, gpd.GeoDataFrame] = {}

    for name in LAYERS:
        path = args.enriched_dir / f"{name}_enriched.parquet"
        if not path.exists():
            report.add("layer_present", name, FAIL,
                       f"File mancante: {path}", {"path": str(path)})
            continue
        gdf = gpd.read_parquet(path)
        layers[name] = gdf
        check_layer(name, gdf, cfg, report)

    # Confine
    boundary = None
    if args.boundary.exists():
        boundary = gpd.read_file(args.boundary)
        for name, gdf in layers.items():
            try:
                check_boundary(name, gdf, boundary, cfg, report)
            except Exception as exc:  # noqa: BLE001
                report.add("boundary_coverage", name, WARN,
                           f"Controllo confine fallito: {exc}", {})
    else:
        report.add("boundary_present", "boundary", WARN,
                   f"Confine non trovato: {args.boundary}", {})

    # Copertura censuaria
    census4326 = None
    if args.census.exists() and "buildings" in layers:
        census = gpd.read_file(f"zip://{args.census}")
        try:
            census4326 = check_census_coverage(layers["buildings"], census, cfg, report)
        except Exception as exc:  # noqa: BLE001
            report.add("census_building_coverage", "census", WARN,
                       f"Controllo copertura censuaria fallito: {exc}", {})
    else:
        report.add("census_present", "census", WARN,
                   "Censuario o edifici non disponibili per il controllo copertura.", {})

    # Mappe
    maps: dict[str, Path] = {}
    if not args.no_maps and boundary is not None and census4326 is not None:
        maps = generate_maps(layers, boundary, census4326,
                             args.output_dir / "validation-maps")

    meta = {
        "city": cfg.get("meta", {}).get("city", "Sofia"),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "overall": report.overall(),
        "counts": report.counts(),
    }

    # Output JSON
    json_path = args.output_dir / "city-validation.json"
    json_path.write_text(json.dumps({
        "meta": meta,
        "checks": report.checks,
        "maps": {k: str(v) for k, v in maps.items()},
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # Output HTML
    html_path = args.output_dir / "city-validation.html"
    write_html(report, meta, maps, html_path)

    LOGGER.info("=" * 60)
    LOGGER.info("Esito complessivo: %s (%s)", report.overall().upper(), report.counts())
    LOGGER.info("JSON:   %s", json_path)
    LOGGER.info("HTML:   %s", html_path)
    if maps:
        LOGGER.info("Mappe:  %s", args.output_dir / "validation-maps")

    if report.overall() == FAIL:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
