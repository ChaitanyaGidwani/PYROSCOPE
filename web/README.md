# web/ — Stage 5, Decision GIS dashboard

MapLibre GL JS + deck.gl overlay + live alert feed.

Not built yet; wired up in a later prompt. The map reads GeoJSON straight from
the FastAPI app in `api/` and subscribes to the WebSocket alert feed.
