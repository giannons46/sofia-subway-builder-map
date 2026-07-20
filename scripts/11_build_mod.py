#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any

DEFAULT_CITY_CONFIG = {
    "name": "Sofia",
    "code": "SOF",
    "description": "Build and operate a metro network for Sofia, Bulgaria",
    "population": 0,
    "initialViewState": {
        "zoom": 12.3,
        "latitude": 42.6977,
        "longitude": 23.3219,
        "bearing": 0,
    },
    "minZoom": 9,
    "tileMaxZoom": 15,
    "mod": {
        "id": "sofia-city",
        "name": "Sofia City",
        "version": "0.1.0",
        "author": "Sofia Mod Project",
        "description": "Custom Sofia city for Subway Builder",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Assembla la mod Sofia per Subway Builder.")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--config", type=Path, default=Path("config/subway_builder_city.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data-export/mod-build"))
    parser.add_argument("--demand", type=Path, default=Path("data-export/SOF/demand_data.json.gz"))
    parser.add_argument("--roads", type=Path, default=Path("data-export/SOF/roads.geojson.gz"))
    parser.add_argument("--buildings-index", type=Path, default=Path("data-export/SOF/buildings-index.bin.gz"))
    parser.add_argument("--runways", type=Path, default=Path("data-export/SOF/runways_taxiways.geojson.gz"))
    parser.add_argument("--tiles-url", default="http://127.0.0.1:8080/SOF/{z}/{x}/{y}.mvt")
    parser.add_argument("--foundation-tiles-url", default="http://127.0.0.1:8080/SOF/{z}/{x}/{y}.mvt")
    parser.add_argument("--map-image-url", default="")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--mods-dir", type=Path, default=None)
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def resolve(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(DEFAULT_CITY_CONFIG, indent=2, ensure_ascii=False), encoding="utf-8")
        logging.info("Creato file di configurazione: %s", path)
        return dict(DEFAULT_CITY_CONFIG)
    return deep_merge(DEFAULT_CITY_CONFIG, json.loads(path.read_text(encoding="utf-8")))


def inspect_demand(path: Path) -> dict[str, int]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        demand = json.load(stream)
    points = demand.get("points")
    pops = demand.get("pops")
    if not isinstance(points, list) or not isinstance(pops, list):
        raise ValueError("Il demand deve contenere le liste points e pops.")

    point_ids: set[str] = set()
    population = 0
    jobs = 0
    for point in points:
        point_id = point.get("id")
        if not isinstance(point_id, str) or not point_id or point_id in point_ids:
            raise ValueError(f"Demand point non valido o duplicato: {point_id}")
        point_ids.add(point_id)
        location = point.get("location")
        if not isinstance(location, list) or len(location) != 2:
            raise ValueError(f"Coordinate non valide per {point_id}.")
        population += int(point.get("residents", 0))
        jobs += int(point.get("jobs", 0))

    pop_ids: set[str] = set()
    assigned = 0
    for pop in pops:
        pop_id = pop.get("id")
        if not isinstance(pop_id, str) or not pop_id or pop_id in pop_ids:
            raise ValueError(f"Gruppo pendolari non valido o duplicato: {pop_id}")
        pop_ids.add(pop_id)
        if pop.get("residenceId") not in point_ids or pop.get("jobId") not in point_ids:
            raise ValueError(f"Riferimento point inesistente nel gruppo {pop_id}.")
        size = int(pop.get("size", 0))
        if size <= 0:
            raise ValueError(f"Dimensione non valida per {pop_id}.")
        assigned += size

    return {
        "points": len(points),
        "pops": len(pops),
        "population": population,
        "jobs": jobs,
        "assigned_commuters": assigned,
    }


def validate_geojson_gzip(path: Path, line_only: bool = False) -> int:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    if data.get("type") != "FeatureCollection" or not isinstance(data.get("features"), list):
        raise ValueError(f"{path.name} non è una FeatureCollection valida.")
    if line_only:
        allowed = {"LineString", "MultiLineString"}
        invalid = [f.get("geometry", {}).get("type") for f in data["features"] if f.get("geometry", {}).get("type") not in allowed]
        if invalid:
            raise ValueError(f"{path.name} contiene geometrie non lineari: {invalid[:5]}")
    return len(data["features"])


def validate_binary_gzip(path: Path) -> int:
    total = 0
    with gzip.open(path, "rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            total += len(block)
    if total == 0:
        raise ValueError(f"{path.name} è vuoto.")
    return total


def generate_index_js(config: dict[str, Any], present: dict[str, bool], tiles_url: str, foundation_tiles_url: str, map_image_url: str) -> str:
    code = str(config["code"]).upper()
    city = {
        "name": config["name"],
        "code": code,
        "description": config.get("description", ""),
        "population": int(config.get("population", 0)),
        "initialViewState": config["initialViewState"],
        "minZoom": config.get("minZoom", 9),
    }
    if map_image_url:
        city["mapImageUrl"] = map_image_url

    files: dict[str, str] = {}
    if present["buildings"]:
        files["buildingsIndex"] = f"/data/{code}/buildings-index.bin.gz"
    if present["demand"]:
        files["demandData"] = f"/data/{code}/demand_data.json.gz"
    if present["roads"]:
        files["roads"] = f"/data/{code}/roads.geojson.gz"
    if present["runways"]:
        files["runwaysTaxiways"] = f"/data/{code}/runways_taxiways.geojson.gz"

    return f'''(() => {{
    const api = window.SubwayBuilderAPI;
    if (!api) {{
        console.error("[Sofia Mod] SubwayBuilderAPI non disponibile.");
        return;
    }}

    const city = {json.dumps(city, indent=4, ensure_ascii=False)};
    api.registerCity(city);

    api.map.setTileURLOverride({{
        cityCode: {json.dumps(code)},
        tilesUrl: {json.dumps(tiles_url)},
        foundationTilesUrl: {json.dumps(foundation_tiles_url)},
        maxZoom: {int(config.get("tileMaxZoom", 15))}
    }});

    api.cities.setCityDataFiles({json.dumps(code)}, {json.dumps(files, indent=8, ensure_ascii=False)});
    api.map.setDefaultLayerVisibility({json.dumps(code)}, {{
        buildingFoundations: {str(present["buildings"]).lower()},
        oceanFoundations: false,
        trackElevations: true
    }});

    console.log("[Sofia Mod] Città registrata", city.code);
}})();
'''


def determine_mods_dir(explicit: Path | None) -> Path:
    if explicit:
        return explicit.expanduser().resolve()
    appdata = os.environ.get("APPDATA")
    if not appdata:
        raise RuntimeError("APPDATA non disponibile, usa --mods-dir.")
    return Path(appdata) / "metro-maker4" / "mods"


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    root = args.project_root.resolve()
    config = load_config(resolve(root, args.config))
    config["code"] = str(config["code"]).upper()

    mod_id = str(config["mod"]["id"])
    build_dir = resolve(root, args.output_dir) / mod_id
    city_dir = build_dir / "data" / config["code"]
    if args.clean and build_dir.exists():
        shutil.rmtree(build_dir)
    city_dir.mkdir(parents=True, exist_ok=True)

    inputs = {
        "demand": resolve(root, args.demand),
        "roads": resolve(root, args.roads),
        "buildings": resolve(root, args.buildings_index),
        "runways": resolve(root, args.runways),
    }
    present = {name: path.exists() for name, path in inputs.items()}
    required = {"demand", "roads", "buildings"}
    missing = sorted(name for name in required if not present[name])
    report: dict[str, Any] = {"files": {}, "missing_required": missing}

    if present["demand"]:
        report["files"]["demand"] = inspect_demand(inputs["demand"])
        if int(config.get("population", 0)) <= 0:
            config["population"] = report["files"]["demand"]["population"]
    if present["roads"]:
        report["files"]["roads"] = {"features": validate_geojson_gzip(inputs["roads"], line_only=True)}
    if present["buildings"]:
        report["files"]["buildings"] = {"uncompressed_bytes": validate_binary_gzip(inputs["buildings"])}
    if present["runways"]:
        report["files"]["runways"] = {"features": validate_geojson_gzip(inputs["runways"])}

    if missing and not args.allow_incomplete:
        details = "\n".join(f"  {name}: {inputs[name]}" for name in missing)
        raise RuntimeError(f"Build interrotta, mancano file obbligatori:\n{details}\nUsa --allow-incomplete solo per creare lo scaffold.")

    names = {
        "demand": "demand_data.json.gz",
        "roads": "roads.geojson.gz",
        "buildings": "buildings-index.bin.gz",
        "runways": "runways_taxiways.geojson.gz",
    }
    for name, source in inputs.items():
        if present[name]:
            shutil.copy2(source, city_dir / names[name])

    manifest = {
        "id": mod_id,
        "name": config["mod"]["name"],
        "version": config["mod"]["version"],
        "author": config["mod"]["author"],
        "description": config["mod"]["description"],
        "main": "index.js",
    }
    (build_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (build_dir / "index.js").write_text(generate_index_js(config, present, args.tiles_url, args.foundation_tiles_url, args.map_image_url), encoding="utf-8")

    report.update({
        "mod_id": mod_id,
        "city_code": config["code"],
        "build_dir": str(build_dir),
        "complete": not missing,
        "population": int(config.get("population", 0)),
    })
    (build_dir / "build-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logging.info("Build creata in: %s", build_dir)

    if args.install:
        if missing:
            raise RuntimeError("Installazione annullata, la build è incompleta.")
        install_dir = determine_mods_dir(args.mods_dir) / mod_id
        install_dir.parent.mkdir(parents=True, exist_ok=True)
        if install_dir.exists():
            shutil.rmtree(install_dir)
        shutil.copytree(build_dir, install_dir)
        logging.info("Mod installata in: %s", install_dir)

    if missing:
        logging.warning("Scaffold incompleto, mancano: %s", ", ".join(missing))
    else:
        logging.info("La mod è completa e pronta per Subway Builder.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logging.error("%s", exc)
        sys.exit(1)
