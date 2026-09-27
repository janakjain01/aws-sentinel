# Real-data validation status

## What has now been run

AWS Sentinel has been executed against real NOAA Integrated Surface Database (ISD-Lite)
observations. The run is represented by `data/real.db` and `data/real_metrics.json`.

The recorded run contains:

- **20 stations**
- **157,646 hourly observations**
- **18.38% missing observations**
- real-data rule firings for missing data, stuck values, steps, neighbour disagreement,
  drift, noise, climatology and physical consistency
- neighbour-distance statistics comparing nearby and farther stations

This validates that the ingestion and screening pipeline can consume real station
observations. It does **not** provide labelled fault-detection accuracy, because the NOAA
archive used here does not provide maintenance/fault labels.

## Important interpretation

The real-data run is **NOAA validation, not IMD validation**. The project has not yet been
connected to IMD's live AWS network and therefore must not claim that the model has been
validated on IMD observations.

The ISD loader also applies two dataset-specific adaptations:

1. ISD pressure is sea-level pressure, so the synthetic station-pressure-vs-elevation
   constraint is not treated as equivalent on this dataset.
2. Relative humidity is reconstructed from temperature and dew point, whereas the synthetic
   build derives dew point from temperature and humidity.

## Reproducing the run

```bash
python scripts/ingest_isd.py --history isd-history.csv --dir isd/2023 --year 2023
python scripts/screen_real.py
```

The real-data database is kept separate from `data/aws.db` so that real observations never
contaminate the synthetic evaluation dataset.

## What remains for real-world validation

- Run the same pipeline on an approved IMD data feed or historical IMD archive.
- Obtain maintenance/fault records for a subset of stations.
- Match those records to sensor observations and measure precision, recall and detection
  delay against labelled events.
- Re-run the maintenance-projection component against actual maintenance dates.
