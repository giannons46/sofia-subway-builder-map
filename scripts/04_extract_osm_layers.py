#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import geopandas as gpd
import osmium
from shapely import wkb
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

ALL_LAYERS = ("buildings", "roads", "railways", "transit", "airports", "water", "landuse", "pois")
DRIVABLE_HIGHWAYS = {
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
    "residential", "living_street", "service",
}
TRANSIT_RAILWAY_VALUES = {"station", "halt", "tram_stop", "subway_entrance", "platform"}
POI_KEYS = {"amenity", "shop", "tourism", "leisure", "office", "craft", "healthcare"}
COMMON_TAGS = {
    "name", "name:en", "ref", "operator", "brand", "website", "phone", "email",
    "opening_hours", "addr:housenumber", "addr:street", "addr:city", "wheelchair",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Estrae layer OSM dal PBF locale di Sofia")
    p.add_argument("--input-pbf", type=Path, default=Path("data-inputs/osm/sofia.osm.pbf"))
    p.add_argument("--output-dir", type=Path, default=Path("data-processed/osm-layers"))
    p.add_argument("--report", type=Path, default=Path("reports/osm-layers-report.json"))
    p.add_argument("--layers", nargs="+", choices=ALL_LAYERS, default=list(ALL_LAYERS))
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no-geojson", action="store_true")
    p.add_argument("--include-service-roads", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def tag_dict(tags: osmium.osm.TagList) -> dict[str, str]:
    return {tag.k: tag.v for tag in tags}


def selected_properties(tags: dict[str, str], extra: Iterable[str]) -> dict[str, Any]:
    keys = COMMON_TAGS.union(extra)
    return {key.replace(":", "_"): tags.get(key) for key in sorted(keys)}


def truthy_tag(value: str | None) -> bool:
    return bool(value and value.lower() not in {"no", "false", "0"})


def is_transit(tags: dict[str, str]) -> bool:
    return "public_transport" in tags or tags.get("railway") in TRANSIT_RAILWAY_VALUES or tags.get("highway") == "bus_stop"


def is_airport(tags: dict[str, str]) -> bool:
    return "aeroway" in tags or tags.get("amenity") == "airport"


def is_water(tags: dict[str, str]) -> bool:
    return (
        tags.get("natural") == "water"
        or tags.get("waterway") in {"riverbank", "dock", "canal", "river", "stream", "drain", "ditch"}
        or tags.get("landuse") in {"reservoir", "basin"}
        or "water" in tags
    )


def is_poi(tags: dict[str, str]) -> bool:
    return any(key in tags for key in POI_KEYS)


class LayerHandler(osmium.SimpleHandler):
    def __init__(self, selected_layers: set[str], include_service_roads: bool):
        super().__init__()
        self.selected_layers = selected_layers
        self.highways = set(DRIVABLE_HIGHWAYS)
        if not include_service_roads:
            self.highways.discard("service")
        self.rows = {layer: [] for layer in selected_layers}
        self.errors = Counter()
        self.factory = osmium.geom.WKBFactory()

    def append(self, layer: str, osm_type: str, osm_id: int, tags: dict[str, str], geometry: BaseGeometry, extra_keys: Iterable[str]) -> None:
        if layer not in self.selected_layers or geometry is None or geometry.is_empty:
            return
        self.rows[layer].append({
            "osm_type": osm_type,
            "osm_id": int(osm_id),
            **selected_properties(tags, extra_keys),
            "geometry": geometry,
        })

    def point_geometry(self, node: osmium.osm.Node) -> BaseGeometry | None:
        try:
            if not node.location.valid():
                return None
            return Point(node.location.lon, node.location.lat)
        except Exception:
            self.errors["invalid_node_geometry"] += 1
            return None

    def line_geometry(self, way: osmium.osm.Way) -> BaseGeometry | None:
        try:
            return wkb.loads(self.factory.create_linestring(way), hex=True)
        except Exception:
            self.errors["invalid_way_geometry"] += 1
            return None

    def area_geometry(self, area: osmium.osm.Area) -> BaseGeometry | None:
        try:
            return wkb.loads(self.factory.create_multipolygon(area), hex=True)
        except Exception:
            self.errors["invalid_area_geometry"] += 1
            return None

    def node(self, node: osmium.osm.Node) -> None:
        tags = tag_dict(node.tags)
        if not tags:
            return
        transit, airport, poi = is_transit(tags), is_airport(tags), is_poi(tags)
        if not (("transit" in self.selected_layers and transit) or ("airports" in self.selected_layers and airport) or ("pois" in self.selected_layers and poi)):
            return
        geom = self.point_geometry(node)
        if geom is None:
            return
        if transit:
            self.append("transit", "node", node.id, tags, geom, {"public_transport", "railway", "highway", "network", "route"})
        if airport:
            self.append("airports", "node", node.id, tags, geom, {"aeroway", "iata", "icao", "ele", "amenity"})
        if poi:
            self.append("pois", "node", node.id, tags, geom, POI_KEYS)

    def way(self, way: osmium.osm.Way) -> None:
        tags = tag_dict(way.tags)
        if not tags:
            return
        highway, railway, waterway = tags.get("highway"), tags.get("railway"), tags.get("waterway")
        needs_line = (
            ("roads" in self.selected_layers and highway in self.highways)
            or ("railways" in self.selected_layers and truthy_tag(railway))
            or ("water" in self.selected_layers and waterway in {"river", "stream", "canal", "drain", "ditch"})
        )
        if not needs_line:
            return
        geom = self.line_geometry(way)
        if geom is None:
            return
        if highway in self.highways:
            self.append("roads", "way", way.id, tags, geom, {"highway", "maxspeed", "lanes", "oneway", "junction", "bridge", "tunnel", "surface", "access", "service", "bus", "psv", "bicycle", "foot"})
        if truthy_tag(railway):
            self.append("railways", "way", way.id, tags, geom, {"railway", "usage", "service", "tracks", "gauge", "electrified", "voltage", "frequency", "bridge", "tunnel", "layer"})
        if waterway in {"river", "stream", "canal", "drain", "ditch"}:
            self.append("water", "way", way.id, tags, geom, {"waterway", "natural", "water", "intermittent", "tunnel"})

    def area(self, area: osmium.osm.Area) -> None:
        tags = tag_dict(area.tags)
        if not tags:
            return
        building = truthy_tag(tags.get("building"))
        landuse = truthy_tag(tags.get("landuse"))
        water, transit, airport, poi = is_water(tags), is_transit(tags), is_airport(tags), is_poi(tags)
        wanted = (
            ("buildings" in self.selected_layers and building)
            or ("landuse" in self.selected_layers and landuse)
            or ("water" in self.selected_layers and water)
            or ("transit" in self.selected_layers and transit)
            or ("airports" in self.selected_layers and airport)
            or ("pois" in self.selected_layers and poi)
        )
        if not wanted:
            return
        geom = self.area_geometry(area)
        if geom is None:
            return
        osm_type = "way_area" if area.from_way() else "relation_area"
        osm_id = area.orig_id()
        if building:
            self.append("buildings", osm_type, osm_id, tags, geom, {"building", "building:levels", "building:min_level", "height", "min_height", "roof:shape", "roof:levels", "amenity", "shop", "tourism"})
        if landuse:
            self.append("landuse", osm_type, osm_id, tags, geom, {"landuse", "natural", "leisure", "place"})
        if water:
            self.append("water", osm_type, osm_id, tags, geom, {"natural", "water", "waterway", "landuse", "intermittent"})
        if transit:
            self.append("transit", osm_type, osm_id, tags, geom, {"public_transport", "railway", "highway", "network", "route"})
        if airport:
            self.append("airports", osm_type, osm_id, tags, geom, {"aeroway", "iata", "icao", "ele", "amenity"})
        if poi:
            self.append("pois", osm_type, osm_id, tags, geom, POI_KEYS)


def save_geojson_gz(gdf: gpd.GeoDataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, "wt", encoding="utf-8") as stream:
        stream.write(gdf.to_json(drop_id=True, ensure_ascii=False))


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    input_pbf = args.input_pbf.resolve()
    if not input_pbf.exists():
        raise FileNotFoundError(f"PBF non trovato: {input_pbf}")
    selected_layers = set(args.layers)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    existing = [args.output_dir / f"{layer}.parquet" for layer in selected_layers if (args.output_dir / f"{layer}.parquet").exists()]
    if existing and not args.overwrite:
        raise FileExistsError("Esistono già alcuni output. Usa --overwrite oppure --layers.\n" + "\n".join(f"  {p}" for p in sorted(existing)))

    started = datetime.now(timezone.utc)
    logging.info("PBF locale: %s", input_pbf)
    logging.info("Layer richiesti: %s", ", ".join(sorted(selected_layers)))
    handler = LayerHandler(selected_layers, args.include_service_roads)
    handler.apply_file(str(input_pbf), locations=True, idx="flex_mem")

    layer_report: dict[str, Any] = {}
    for layer in args.layers:
        gdf = gpd.GeoDataFrame(handler.rows[layer], geometry="geometry", crs="EPSG:4326")
        if not gdf.empty:
            gdf = gdf.drop_duplicates(subset=["osm_type", "osm_id", "geometry"], keep="first").reset_index(drop=True)
        parquet_path = args.output_dir / f"{layer}.parquet"
        gdf.to_parquet(parquet_path, index=False)
        geojson_path = args.output_dir / f"{layer}.geojson.gz"
        if not args.no_geojson:
            save_geojson_gz(gdf, geojson_path)
        layer_report[layer] = {
            "features": int(len(gdf)),
            "parquet": str(parquet_path.resolve()),
            "parquet_size_bytes": parquet_path.stat().st_size,
            "geojson_gz": str(geojson_path.resolve()) if not args.no_geojson else None,
            "geojson_gz_size_bytes": geojson_path.stat().st_size if not args.no_geojson and geojson_path.exists() else None,
            "geometry_types": gdf.geometry.geom_type.value_counts().to_dict() if not gdf.empty else {},
        }
        logging.info("[%s] %d elementi", layer, len(gdf))

    finished = datetime.now(timezone.utc)
    save_json(args.report, {
        "status": "completed",
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "duration_seconds": (finished - started).total_seconds(),
        "input_pbf": str(input_pbf),
        "input_size_bytes": input_pbf.stat().st_size,
        "output_dir": str(args.output_dir.resolve()),
        "selected_layers": args.layers,
        "include_service_roads": args.include_service_roads,
        "errors": dict(handler.errors),
        "layers": layer_report,
    })
    logging.info("STEP 04 completato.")
    logging.info("Output: %s", args.output_dir)
    logging.info("Report: %s", args.report)


if __name__ == "__main__":
    main()
