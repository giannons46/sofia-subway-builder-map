#!/usr/bin/env python3
"""
STEP 03, prepara l'estratto OSM locale di Sofia.

Flusso:
    1. trova automaticamente lo ZIP censuario;
    2. trova il file .osm.pbf scaricato da BBBike;
    3. unisce le geometrie censuarie;
    4. esporta il confine in GeoJSON EPSG:4326;
    5. ritaglia il PBF con osmium;
    6. verifica l'output e crea un report JSON.

Dipendenze Python:
    pip install geopandas shapely pyogrio

Dipendenza esterna:
    osmium-tool deve essere installato e disponibile nel PATH.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
from shapely.geometry import mapping


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--census-zip", type=Path, default=None)
    parser.add_argument("--input-pbf", type=Path, default=None)
    parser.add_argument(
        "--output-pbf",
        type=Path,
        default=Path("data-inputs/osm/sofia.osm.pbf"),
    )
    parser.add_argument(
        "--boundary-output",
        type=Path,
        default=Path("data-inputs/osm/sofia-boundary.geojson"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/osm-prepare-report.json"),
    )
    parser.add_argument("--buffer-meters", type=float, default=50.0)
    parser.add_argument(
        "--strategy",
        choices=["simple", "complete_ways", "smart"],
        default="complete_ways",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp.replace(path)


def discover_census_zip(explicit: Path | None) -> Path:
    if explicit is not None:
        if explicit.exists():
            return explicit.resolve()
        raise FileNotFoundError(f"ZIP censuario non trovato: {explicit}")

    roots = [Path("data-inputs/census"), Path("data-inputs"), Path(".")]
    candidates: list[Path] = []

    for root in roots:
        if root.exists():
            candidates.extend(path for path in root.glob("*.zip") if path.is_file())

    if not candidates:
        for root in roots:
            if root.exists():
                candidates.extend(path for path in root.rglob("*.zip") if path.is_file())

    if not candidates:
        raise FileNotFoundError(
            "Nessuno ZIP censuario trovato. Copialo in data-inputs/census "
            "oppure usa --census-zip."
        )

    keywords = ("grid", "census", "population", "popolazione", "sofia")

    def score(path: Path) -> tuple[int, int, str]:
        name = path.name.lower()
        keyword_score = sum(word in name for word in keywords)
        census_folder = int("census" in {part.lower() for part in path.parts})
        return keyword_score + census_folder, -len(path.parts), str(path).lower()

    unique = sorted({path.resolve() for path in candidates}, key=score, reverse=True)
    best = unique[0]
    top_score = score(best)[0]
    tied = [path for path in unique if score(path)[0] == top_score]

    if len(tied) > 1:
        options = "\n".join(f"  {path}" for path in tied[:10])
        raise RuntimeError(
            "Sono stati trovati più ZIP plausibili. Specifica quello corretto "
            "con --census-zip:\n" + options
        )

    return best


def discover_input_pbf(explicit: Path | None, output_pbf: Path) -> Path:
    if explicit is not None:
        if explicit.exists():
            return explicit.resolve()
        raise FileNotFoundError(f"PBF non trovato: {explicit}")

    roots = [Path("data-inputs/osm"), Path("data-inputs"), Path(".")]
    candidates: list[Path] = []

    for root in roots:
        if root.exists():
            candidates.extend(
                path for path in root.glob("*.osm.pbf") if path.is_file()
            )

    output_resolved = output_pbf.resolve()
    candidates = [
        path.resolve() for path in candidates if path.resolve() != output_resolved
    ]

    if not candidates:
        raise FileNotFoundError(
            "Nessun file .osm.pbf di origine trovato. Scarica l'estratto BBBike "
            "e copialo in data-inputs/osm, oppure usa --input-pbf."
        )

    preferred = [
        path for path in candidates
        if any(word in path.name.lower() for word in ("bbbike", "sofia", "extract"))
    ]
    pool = preferred or candidates
    pool.sort(key=lambda path: path.stat().st_size, reverse=True)
    return pool[0]


def find_osmium() -> str:
    executable = shutil.which("osmium")
    if executable:
        return executable

    common_paths = [
        Path(r"C:\Program Files\Osmium\bin\osmium.exe"),
        Path(r"C:\Program Files\osmium-tool\osmium.exe"),
        Path(r"C:\osmium\osmium.exe"),
    ]
    for path in common_paths:
        if path.exists():
            return str(path)

    raise FileNotFoundError(
        "Comando 'osmium' non trovato. Installa osmium-tool e assicurati "
        "che osmium.exe sia disponibile nel PATH."
    )


def load_boundary(zip_path: Path, buffer_meters: float) -> gpd.GeoDataFrame:
    census = gpd.read_file(f"zip://{zip_path}")
    if census.empty:
        raise ValueError("Il layer censuario è vuoto.")
    if census.crs is None:
        raise ValueError("Il layer censuario non ha un CRS.")

    census = census[census.geometry.notna() & ~census.geometry.is_empty].copy()
    if census.empty:
        raise ValueError("Il layer censuario non contiene geometrie valide.")

    metric = census.to_crs(3857)
    geometry = metric.geometry.union_all()
    if buffer_meters:
        geometry = geometry.buffer(buffer_meters)

    boundary = gpd.GeoDataFrame(
        {"name": ["sofia_boundary"]},
        geometry=[geometry],
        crs=3857,
    ).to_crs(4326)
    boundary.geometry = boundary.geometry.make_valid()
    return boundary


def write_boundary(boundary: gpd.GeoDataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    geometry = boundary.geometry.iloc[0]
    feature_collection = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "sofia_boundary"},
                "geometry": mapping(geometry),
            }
        ],
    }
    output_path.write_text(
        json.dumps(feature_collection, ensure_ascii=False),
        encoding="utf-8",
    )


def run_osmium(
    osmium: str,
    input_pbf: Path,
    boundary_path: Path,
    output_pbf: Path,
    strategy: str,
    overwrite: bool,
) -> list[str]:
    output_pbf.parent.mkdir(parents=True, exist_ok=True)

    if output_pbf.exists() and not overwrite:
        raise FileExistsError(
            f"L'output esiste già: {output_pbf}. Usa --overwrite per rigenerarlo."
        )

    command = [
        osmium,
        "extract",
        "--polygon",
        str(boundary_path.resolve()),
        "--strategy",
        strategy,
        "--output",
        str(output_pbf.resolve()),
    ]
    if overwrite:
        command.append("--overwrite")
    command.append(str(input_pbf.resolve()))

    logging.info("Avvio ritaglio locale con osmium.")
    logging.info(
        "Comando: %s",
        subprocess.list2cmdline(command),
    )

    # Su Windows il pacchetto Conda di osmium-tool può interpretare
    # erroneamente il nome osmium.EXE come primo argomento quando viene
    # avviato direttamente da subprocess. Passare dal command processor
    # di Windows riproduce invece l'esecuzione corretta del terminale.
    if os.name == "nt":
        # Il pacchetto Conda per Windows funziona correttamente quando viene
        # richiamato dal prompt come "osmium", ma può interpretare il proprio
        # nome come argomento se avviato tramite il percorso completo.
        windows_command = ["osmium", *command[1:]]
        logging.info(
            "Comando Windows effettivo: %s",
            subprocess.list2cmdline(windows_command),
        )
        completed = subprocess.run(
            subprocess.list2cmdline(windows_command),
            check=False,
            text=True,
            capture_output=True,
            shell=True,
        )
    else:
        completed = subprocess.run(
            command,
            check=False,
            text=True,
            capture_output=True,
        )

    if completed.stdout.strip():
        logging.info(completed.stdout.strip())
    if completed.stderr.strip():
        logging.info(completed.stderr.strip())
    if completed.returncode != 0:
        raise RuntimeError(
            f"osmium extract è terminato con codice {completed.returncode}."
        )
    return command


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    started = datetime.now(timezone.utc)

    census_zip = discover_census_zip(args.census_zip)
    input_pbf = discover_input_pbf(args.input_pbf, args.output_pbf)
    osmium = find_osmium()

    logging.info("ZIP censuario: %s", census_zip)
    logging.info("PBF sorgente: %s", input_pbf)
    logging.info("Osmium: %s", osmium)

    boundary = load_boundary(census_zip, args.buffer_meters)
    write_boundary(boundary, args.boundary_output)
    bounds = list(boundary.total_bounds)

    command = run_osmium(
        osmium=osmium,
        input_pbf=input_pbf,
        boundary_path=args.boundary_output,
        output_pbf=args.output_pbf,
        strategy=args.strategy,
        overwrite=args.overwrite,
    )

    if not args.output_pbf.exists() or args.output_pbf.stat().st_size == 0:
        raise RuntimeError("Il PBF di output non è stato creato correttamente.")

    finished = datetime.now(timezone.utc)
    report = {
        "status": "completed",
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "duration_seconds": (finished - started).total_seconds(),
        "census_zip": str(census_zip),
        "input_pbf": str(input_pbf),
        "input_size_bytes": input_pbf.stat().st_size,
        "boundary_geojson": str(args.boundary_output.resolve()),
        "boundary_bounds_epsg4326": bounds,
        "buffer_meters": args.buffer_meters,
        "strategy": args.strategy,
        "output_pbf": str(args.output_pbf.resolve()),
        "output_size_bytes": args.output_pbf.stat().st_size,
        "osmium_executable": osmium,
        "command": command,
    }
    save_json(args.report, report)

    logging.info("STEP 03 completato.")
    logging.info("Output: %s", args.output_pbf)
    logging.info(
        "Dimensione output: %.2f MB",
        args.output_pbf.stat().st_size / (1024 * 1024),
    )
    logging.info("Report: %s", args.report)


if __name__ == "__main__":
    main()
