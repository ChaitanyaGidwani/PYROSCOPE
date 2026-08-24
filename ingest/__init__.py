"""Stage 1 — Ingestion & context fusion.

Source adapters for NASA FIRMS (NRT hotspots), OSM infrastructure tags,
Sentinel-2 (SWIR) and Sentinel-5P (trace gases).

Contract for every adapter in this package: fetch once, cache to ``data/``,
replay from disk thereafter. The demo runs offline with no API keys, so a
missing network must degrade to the cached replay, never to an exception.

Not implemented yet — see scripts/generate_demo_data.py for the replayable
synthetic dataset that stands in for these sources tonight.
"""
