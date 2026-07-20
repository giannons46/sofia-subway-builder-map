# Attribution and data sources

## OpenStreetMap

Geographic features, including roads, buildings, land use, points of interest, rail infrastructure, and airport geometries, are derived from OpenStreetMap data.

OpenStreetMap data is © OpenStreetMap contributors and is available under the Open Data Commons Open Database License, ODbL 1.0.

The pipeline has used Sofia extracts stored locally as `sofia.osm.pbf` and `sofia-bbbike.osm.pbf`. These large source files are not redistributed in this repository.

## Population grid

The population workflow uses the local source archive named `Grid Sofia 2022.zip`. Before public publication, the repository owner should add the precise publisher, dataset title, source URL, and reuse terms for this file.

The stable release intentionally does not redistribute the original census archive.

## Named destinations

Coordinates and classifications for named universities, hospitals, airport, shopping centres, stadiums, and arenas were matched from the geographic source data used by the pipeline and configured in `config/special-demand.json`.

## Subway Builder and Railyard

Subway Builder and Railyard are separate projects. This map is a community-created asset and is not presented as an official product of their developers.
