# Changelog

## 1.0.0, stable release

* Promoted the tested 0.10.2 demand model to stable status.
* Added an adaptive 1 km, 500 m, and 250 m demand grid.
* Rebuilt population, employment, road connectors, travel times, and origin destination flows on the adaptive zones.
* Preserved 1,229,754 residents and 552,705 jobs.
* Reduced excessive short walking trips through calibrated local shares and distance penalties.
* Retained special demand for major real world destinations.
* Confirmed buildings, parks, airport assets, saving, loading, and simulation during gameplay testing.

## 0.10.2

* Reduced local student and other urban travel shares.
* Excluded nonlocal trips shorter than 800 metres.
* Applied a reduced weight to trips between 800 and 1,200 metres.

## 0.10.1

* Rebuilt the native origin destination model on the adaptive grid.

## 0.10.0

* Introduced the experimental adaptive demand grid.

## 0.4.8

* Fixed binary building index alignment.

## 0.4.7

* Added special demand through reallocation of existing trips.

## 0.4.6

* Added work, student, and other urban demand categories.

## 0.4.3

* Introduced the native Railyard PMTiles schema for buildings and parks.
