# Methodology

## Geographic data

OpenStreetMap features are processed into roads, buildings, railways, land use, water, transit, airport geometry, and points of interest. The pipeline derives generalized feature categories, building heights, road speeds, and attraction weights.

## Adaptive demand grid

Official population totals are supplied on the original 1 km census grid. Each source cell is assigned one of three resolutions:

* below 500 residents, 1 km
* from 500 to 1,999 residents, 500 m
* at least 2,000 residents, 250 m

Empty subdivisions are removed. Population is allocated within each source cell using residential building capacity, while preserving the source cell total. Employment is allocated using building floor area, land use, points of interest, and configurable employment coefficients.

## Work trips

The work matrix is generated on the adaptive zones using road based travel costs and iterative proportional fitting. Origin and destination margins are preserved, and the integer output remains consistent with the population and job totals.

## Non work and special demand

Separate student and other urban categories represent residents who are not modeled as workers. Special demand reallocates a controlled share toward named universities, hospitals, airport, shopping centres, and entertainment venues. It does not add population.

## Short trip calibration

A fine grid naturally creates more short zone to zone movements. The final model uses a 10 percent local student share and a 28 percent local other urban share. Nonlocal destinations below 800 metres are excluded for these categories, and destinations between 800 and 1,200 metres receive a weight of 0.35. Work and special demand totals remain unchanged.

## Rendering and building index

The map uses native PMTiles layers for buildings and parks. The binary building index aligns typed array sections to the required boundaries, preventing invalid typed array length warnings.
