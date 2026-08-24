# PYROSCOPE — Project Context (CLAUDE.md)

## What this is
PYROSCOPE: space-based industrial activity monitoring and incident alerting.
Team: Ethos Engineers. Smart India Hackathon 2026. Internal round demo.

Detects and classifies thermal anomalies from satellite data, distinguishes
routine industrial heat signatures (gas flares, brick kilns, smelters) from
genuine industrial accidents, and dispatches alerts to an analyst queue.

## Demo constraints — READ FIRST
- This is a PROTOTYPE for an internal hackathon round, built in ONE NIGHT.
- Primary deliverable: SCREENSHOTS for a PowerPoint. The UI must look
  finished and populated on every screen. An empty state is a failed screenshot.
- It must run offline on a laptop with no API keys and no network at demo time.
  Any live data must be cached to disk on first run and replayed thereafter.
- Judges will NOT inspect the database. They will look at the map, the alert
  feed, and the engine outputs. Prioritise accordingly.

## Production architecture (documented on the slide, NOT all built tonight)
Backend/ingestion : Python, GeoPandas, Rasterio, Uber H3
Database          : PostgreSQL + PostGIS (spatial), TimescaleDB (time-series)
ML                : LightGBM, PyTorch (EfficientNet on Sentinel-2), Snorkel
Serving/UI        : FastAPI (REST + WebSockets), pg_tileserv, GeoServer (WMS/WFS),
                    React + MapLibre GL JS + deck.gl

## Demo-night substitutions (deliberate, must be documented in README)
- PostGIS/TimescaleDB -> GeoPackage/SQLite + Parquet, SAME schema and query shapes.
  Keep all spatial SQL in one module so it can swap to PostGIS unchanged.
- GeoServer/pg_tileserv -> GeoJSON served directly by FastAPI.
- PyTorch EfficientNet -> keep the interface, ship a LightGBM classifier trained
  on tabular features. Stub the CNN branch behind the same function signature.
- Snorkel weak supervision -> deterministic labelling functions, same output shape.
These are honest simplifications, not fabrications. Say so in the README.

## The five-stage pipeline (from the slide — implement in this order)
1. Ingestion & context fusion : NASA FIRMS (NRT) + OSM infrastructure tags
                                + Sentinel-2 (SWIR) + Sentinel-5P (gases)
2. Geospatial storage core    : spatial indexing + time-series tables
3. Analytical core, 3 engines :
   - Engine A REGISTRY   : ST-DBSCAN spatial clustering -> known-site registry
   - Engine B CLASSIFIER : LightGBM (+ S2 CNN branch) -> accident vs routine
   - Engine C ANOMALY    : MAD z-score per site -> deviation from baseline
4. Serving layer              : FastAPI REST + WebSocket live feed
5. Decision GIS dashboard     : MapLibre map + deck.gl overlay + live alert feed

## Decision logic (from the slide flowchart — implement EXACTLY)
New FIRMS hotspot ingested
  -> Is it within 375 m of a known site?          (375 m = VIIRS pixel footprint)
     YES -> inherit site class (flare / mine / kiln)
          -> Engine C: compute site z-score (MAD)
          -> z-score >= 5.0 OR centroid drift?
             YES -> Engine B: classified as industrial accident?
                    YES -> ALERT DISPATCH (analyst queue + push)
                    NO  -> NORMAL LOGGING (audit trail recorded)
             NO  -> NORMAL LOGGING
     NO  -> Engine A: ST-DBSCAN spatial cluster
          -> detections >= minPts?
             YES -> add to site registry, learn baseline z-score
             NO  -> Engine B classify -> accident? -> ALERT : NORMAL LOGGING

Thresholds are demo-tunable but default: radius 375 m, z >= 5.0, minPts 5.

## Non-negotiables
- Every alert must show WHY it fired: which engine, which threshold, what value.
  Explainability is the differentiator over a plain heat map.
- Every record carries an audit trail entry. NTRO-style traceability.
- No fabricated accuracy figures anywhere in UI or README. Report only metrics
  actually computed from the demo dataset, and label the dataset as synthetic
  or replayed wherever it is shown.
