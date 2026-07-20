#!/usr/bin/env python3
"""
STEP 05, arricchisce i layer OSM per l'uso nella mod di Subway Builder.

Input:
    data-processed/osm-layers/buildings.parquet
    data-processed/osm-layers/roads.parquet
    data-processed/osm-layers/railways.parquet
    data-processed/osm-layers/transit.parquet
    data-processed/osm-layers/pois.parquet

Output:
    data-processed/osm-enriched/buildings_enriched.parquet
    data-processed/osm-enriched/roads_enriched.parquet
    data-processed/osm-enriched/railways_enriched.parquet
    data-processed/osm-enriched/transit_enriched.parquet
    data-processed/osm-enriched/pois_enriched.parquet
    data-processed/osm-enriched/metadata.json

Dipendenze:
    pip install geopandas shapely pyarrow pandas numpy

Esecuzione:
    python scripts/05_enrich_osm_layers.py

Rigenerazione:
    python scripts/05_enrich_osm_layers.py --overwrite
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd


METRIC_CRS = "EPSG:32634"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data-processed/osm-layers"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data-processed/osm-enriched"),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def to_number(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = str(value).strip().lower().replace(",", ".")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group()) if match else None


def parse_maxspeed(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().lower()
    number = to_number(text)
    if number is None:
        return None
    if "mph" in text:
        return number * 1.609344
    return number


def parse_lanes(value: Any) -> float | None:
    number = to_number(value)
    if number is None or number <= 0:
        return None
    return number


def normalize_yes_no(value: Any) -> bool:
    if value is None or pd.isna(value):
        return False
    return str(value).strip().lower() in {"yes", "true", "1", "-1"}


def building_category(row: pd.Series) -> str:
    building = str(row.get("building") or "").lower()
    amenity = str(row.get("amenity") or "").lower()
    shop = str(row.get("shop") or "").lower()
    tourism = str(row.get("tourism") or "").lower()

    if amenity in {"school", "college", "university", "kindergarten"}:
        return "education"
    if amenity in {"hospital", "clinic", "doctors", "dentist", "pharmacy"}:
        return "healthcare"
    if shop:
        return "retail"
    if tourism in {"hotel", "hostel", "guest_house", "motel"}:
        return "hospitality"
    if building in {"office", "commercial"}:
        return "office"
    if building in {"industrial", "warehouse", "manufacture"}:
        return "industrial"
    if building in {
        "apartments", "residential", "house", "detached", "semidetached_house",
        "terrace", "dormitory"
    }:
        return "residential"
    if building in {"garage", "garages", "parking"}:
        return "parking"
    if building in {"church", "cathedral", "chapel", "mosque", "synagogue", "temple"}:
        return "religious"
    return "other"


def default_levels(category: str, area_m2: float) -> float:
    if category == "residential":
        if area_m2 >= 2500:
            return 8.0
        if area_m2 >= 900:
            return 5.0
        return 2.0
    if category == "office":
        return 5.0
    if category == "industrial":
        return 1.0
    if category in {"education", "healthcare"}:
        return 3.0
    if category in {"retail", "hospitality"}:
        return 2.0
    return 1.0


def road_class(highway: Any) -> str:
    value = str(highway or "").lower()
    if value in {"motorway", "motorway_link"}:
        return "motorway"
    if value in {"trunk", "trunk_link", "primary", "primary_link"}:
        return "arterial"
    if value in {"secondary", "secondary_link", "tertiary", "tertiary_link"}:
        return "collector"
    if value in {"residential", "living_street"}:
        return "local"
    if value == "service":
        return "service"
    return "other"


def default_speed(highway: Any) -> float:
    value = str(highway or "").lower()
    return {
        "motorway": 120,
        "motorway_link": 60,
        "trunk": 90,
        "trunk_link": 50,
        "primary": 70,
        "primary_link": 50,
        "secondary": 60,
        "secondary_link": 40,
        "tertiary": 50,
        "tertiary_link": 40,
        "residential": 30,
        "living_street": 20,
        "service": 20,
        "unclassified": 40,
    }.get(value, 30)


def default_lanes(highway: Any) -> float:
    value = str(highway or "").lower()
    if value in {"motorway", "trunk"}:
        return 4.0
    if value in {"primary", "secondary"}:
        return 2.0
    return 1.0


def railway_category(value: Any, service: Any) -> str:
    railway = str(value or "").lower()
    service_value = str(service or "").lower()

    if railway == "subway":
        return "metro"
    if railway in {"tram", "light_rail"}:
        return "tram_or_light_rail"
    if railway in {"rail", "narrow_gauge"}:
        if service_value in {"yard", "siding", "spur"}:
            return "rail_service"
        return "heavy_rail"
    if railway == "monorail":
        return "monorail"
    if railway in {"disused", "abandoned", "construction"}:
        return "inactive"
    return "other"


def transit_category(row: pd.Series) -> str:
    railway = str(row.get("railway") or "").lower()
    public_transport = str(row.get("public_transport") or "").lower()
    highway = str(row.get("highway") or "").lower()

    if railway == "subway_entrance":
        return "metro_entrance"
    if railway in {"station", "halt"}:
        return "rail_station"
    if railway == "tram_stop":
        return "tram_stop"
    if highway == "bus_stop":
        return "bus_stop"
    if public_transport == "platform":
        return "platform"
    if public_transport in {"station", "stop_position"}:
        return public_transport
    return "other"


def poi_category(row: pd.Series) -> str:
    amenity = str(row.get("amenity") or "").lower()
    shop = str(row.get("shop") or "").lower()
    tourism = str(row.get("tourism") or "").lower()
    leisure = str(row.get("leisure") or "").lower()
    office = str(row.get("office") or "").lower()
    healthcare = str(row.get("healthcare") or "").lower()

    if amenity in {"school", "college", "university", "kindergarten", "library"}:
        return "education"
    if amenity in {"hospital", "clinic", "doctors", "dentist", "pharmacy"} or healthcare:
        return "healthcare"
    if amenity in {"restaurant", "cafe", "fast_food", "bar", "pub", "food_court"}:
        return "food"
    if amenity in {"bank", "atm", "post_office", "bureau_de_change"}:
        return "services"
    if amenity in {"theatre", "cinema", "arts_centre", "community_centre"}:
        return "culture"
    if amenity in {"bus_station", "ferry_terminal", "parking", "taxi"}:
        return "transport"
    if shop:
        return "retail"
    if tourism:
        return "tourism"
    if leisure:
        return "leisure"
    if office:
        return "office"
    return "other"


def enrich_buildings(source: Path) -> gpd.GeoDataFrame:
    gdf = gpd.read_parquet(source)
    metric = gdf.to_crs(METRIC_CRS)

    gdf["area_m2"] = metric.geometry.area.round(2)
    gdf["perimeter_m"] = metric.geometry.length.round(2)
    gdf["building_category"] = gdf.apply(building_category, axis=1)

    levels = gdf.get("building_levels", pd.Series(index=gdf.index, dtype=object)).map(to_number)
    height = gdf.get("height", pd.Series(index=gdf.index, dtype=object)).map(to_number)

    inferred_from_height = height / 3.2
    gdf["levels"] = levels.fillna(inferred_from_height)
    missing = gdf["levels"].isna()
    gdf.loc[missing, "levels"] = gdf.loc[missing].apply(
        lambda row: default_levels(row["building_category"], row["area_m2"]),
        axis=1,
    )

    gdf["levels"] = gdf["levels"].clip(lower=1, upper=80).round(1)
    gdf["estimated_height_m"] = height.fillna(gdf["levels"] * 3.2).round(2)
    gdf["floor_area_m2"] = (gdf["area_m2"] * gdf["levels"]).round(2)

    category_weight = {
        "residential": 1.0,
        "office": 1.3,
        "retail": 1.5,
        "education": 1.2,
        "healthcare": 1.4,
        "hospitality": 1.2,
        "industrial": 0.7,
        "parking": 0.2,
        "religious": 0.5,
        "other": 0.6,
    }
    gdf["demand_weight"] = (
        gdf["building_category"].map(category_weight).fillna(0.6)
        * np.sqrt(gdf["floor_area_m2"].clip(lower=1))
    ).round(4)
    return gdf


def enrich_roads(source: Path) -> gpd.GeoDataFrame:
    gdf = gpd.read_parquet(source)
    metric = gdf.to_crs(METRIC_CRS)

    gdf["length_m"] = metric.geometry.length.round(2)
    gdf["road_class"] = gdf["highway"].map(road_class)

    speed = gdf.get("maxspeed", pd.Series(index=gdf.index, dtype=object)).map(parse_maxspeed)
    gdf["speed_kmh"] = speed.fillna(gdf["highway"].map(default_speed)).round(1)

    lanes = gdf.get("lanes", pd.Series(index=gdf.index, dtype=object)).map(parse_lanes)
    gdf["lanes_numeric"] = lanes.fillna(gdf["highway"].map(default_lanes)).round(1)

    gdf["oneway_bool"] = gdf.get(
        "oneway", pd.Series(index=gdf.index, dtype=object)
    ).map(normalize_yes_no)

    class_weight = {
        "motorway": 5.0,
        "arterial": 4.0,
        "collector": 3.0,
        "local": 2.0,
        "service": 1.0,
        "other": 1.0,
    }
    gdf["capacity_index"] = (
        gdf["road_class"].map(class_weight).fillna(1.0)
        * gdf["lanes_numeric"]
        * gdf["speed_kmh"]
    ).round(2)
    return gdf


def enrich_railways(source: Path) -> gpd.GeoDataFrame:
    gdf = gpd.read_parquet(source)
    metric = gdf.to_crs(METRIC_CRS)
    gdf["length_m"] = metric.geometry.length.round(2)
    gdf["rail_category"] = gdf.apply(
        lambda row: railway_category(row.get("railway"), row.get("service")),
        axis=1,
    )
    gdf["is_active"] = ~gdf["rail_category"].eq("inactive")
    gdf["is_urban_transit"] = gdf["rail_category"].isin(
        {"metro", "tram_or_light_rail", "monorail"}
    )
    return gdf


def enrich_transit(source: Path) -> gpd.GeoDataFrame:
    gdf = gpd.read_parquet(source)
    gdf["transit_category"] = gdf.apply(transit_category, axis=1)
    gdf["has_name"] = gdf.get(
        "name", pd.Series(index=gdf.index, dtype=object)
    ).notna()
    return gdf


def enrich_pois(source: Path) -> gpd.GeoDataFrame:
    gdf = gpd.read_parquet(source)
    gdf["poi_category"] = gdf.apply(poi_category, axis=1)

    weights = {
        "education": 1.4,
        "healthcare": 1.6,
        "food": 1.0,
        "services": 1.1,
        "culture": 1.2,
        "transport": 1.5,
        "retail": 1.1,
        "tourism": 1.3,
        "leisure": 1.0,
        "office": 1.2,
        "other": 0.5,
    }
    gdf["attraction_weight"] = (
        gdf["poi_category"].map(weights).fillna(0.5)
    ).astype(float)
    return gdf


def write_layer(
    name: str,
    gdf: gpd.GeoDataFrame,
    output_dir: Path,
    overwrite: bool,
) -> dict[str, Any]:
    output = output_dir / f"{name}_enriched.parquet"
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"Output già esistente: {output}. Usa --overwrite."
        )

    gdf.to_parquet(output, index=False)
    return {
        "file": str(output.resolve()),
        "features": int(len(gdf)),
        "size_bytes": output.stat().st_size,
        "geometry_types": (
            gdf.geometry.geom_type.value_counts().to_dict()
            if not gdf.empty else {}
        ),
        "bounds_epsg4326": (
            [float(value) for value in gdf.total_bounds]
            if not gdf.empty else None
        ),
    }


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    processors = {
        "buildings": enrich_buildings,
        "roads": enrich_roads,
        "railways": enrich_railways,
        "transit": enrich_transit,
        "pois": enrich_pois,
    }

    started = datetime.now(timezone.utc)
    metadata: dict[str, Any] = {
        "status": "completed",
        "started_utc": started.isoformat(),
        "metric_crs": METRIC_CRS,
        "layers": {},
        "sources": {},
    }

    for layer, processor in processors.items():
        source = args.input_dir / f"{layer}.parquet"
        if not source.exists():
            logging.warning("[%s] Input non trovato, salto: %s", layer, source)
            continue

        logging.info("[%s] Arricchimento in corso.", layer)
        enriched = processor(source)
        metadata["layers"][layer] = write_layer(
            layer,
            enriched,
            args.output_dir,
            args.overwrite,
        )
        metadata["sources"][layer] = {
            "file": str(source.resolve()),
            "size_bytes": source.stat().st_size,
            "sha256": file_sha256(source),
        }
        logging.info("[%s] %d elementi completati.", layer, len(enriched))

    finished = datetime.now(timezone.utc)
    metadata["finished_utc"] = finished.isoformat()
    metadata["duration_seconds"] = (finished - started).total_seconds()

    metadata_path = args.output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logging.info("STEP 05 completato.")
    logging.info("Output: %s", args.output_dir)
    logging.info("Metadata: %s", metadata_path)


if __name__ == "__main__":
    main()
