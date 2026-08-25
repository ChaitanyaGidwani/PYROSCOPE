# PYROSCOPE

**Space-based industrial activity monitoring and incident alerting.**
Team Ethos Engineers · Smart India Hackathon 2026 · internal round prototype.

PYROSCOPE ingests satellite thermal-anomaly data over an industrial corridor,
learns what *routine* looks like for every individual site, and raises an alert
only when a site departs from its own baseline in a way that looks like an
accident. The hard problem is not finding heat — a plain heat map does that.
The hard problem is that a gas flare burning at 15 MW every night for a decade
and a smelter breach are both "hot", and only one of them is an emergency.

Every alert PYROSCOPE raises carries its reasoning: which engine fired, which
threshold was crossed, what the observed value was, and what the site's
baseline was. That explainability is the point of the system.

> **Status:** dataset, analytical core and serving layer complete. The
> dashboard is not built yet. See [Status](#status).

---

## The five-stage pipeline

| # | Stage | What it does |
|---|-------|--------------|
| 1 | **Ingestion & context fusion** | NASA FIRMS (NRT hotspots) joined to OSM infrastructure tags, Sentinel-2 (SWIR) and Sentinel-5P (trace gases). A raw detection becomes a detection *in context*: on a known flare, in a quarry, or nowhere in particular. |
| 2 | **Geospatial storage core** | Spatial index over sites and detections, plus per-site time-series tables that hold the rolling baselines the anomaly engine reads. |
| 3 | **Analytical core — three engines** | **A · REGISTRY**: ST-DBSCAN clustering discovers sites nobody registered. **B · CLASSIFIER**: LightGBM (+ Sentinel-2 CNN branch) separates accident from routine. **C · ANOMALY**: MAD z-score per site measures departure from that site's own learned baseline. |
| 4 | **Serving layer** | FastAPI REST + a WebSocket live feed, serving GeoJSON straight to the map. |
| 5 | **Decision GIS dashboard** | MapLibre GL JS base map, deck.gl overlays, and a live alert feed with the evidence attached to every row. |

### Decision logic

```
New FIRMS hotspot ingested
└─ Within 375 m of a known site?          (375 m = VIIRS pixel footprint)
   ├─ YES → inherit site class (flare / mine / kiln / smelter)
   │        └─ Engine C: site MAD z-score
   │           ├─ z ≥ 5.0 OR centroid drift?
   │           │  └─ Engine B: industrial accident?
   │           │     ├─ YES → ALERT DISPATCH  (analyst queue + push)
   │           │     └─ NO  → NORMAL LOGGING  (audit trail recorded)
   │           └─ NO → NORMAL LOGGING
   └─ NO  → Engine A: ST-DBSCAN spatial cluster
            ├─ detections ≥ minPts → add to site registry, learn baseline
            └─ else → Engine B classify → accident ? ALERT : NORMAL LOGGING
```

Defaults: **radius 375 m**, **z ≥ 5.0**, **minPts 5**. All three are tunable.

---

## Quick start

The demo runs **fully offline**. No API keys, no network.

```bash
make demo       # the whole thing: builds what is missing, serves, opens the browser
make preflight  # is this laptop ready to demo offline? (checks, with fixes)
```

`make demo` works on a fresh clone. `data/` and `web/dist/` are gitignored, so
it regenerates the dataset, trains Engine B and builds the dashboard when they
are absent — about 10 seconds — then waits for the API to report ready before
opening the browser.

Individual steps, if you want them:

```bash
make ensure     # build only what is missing (dataset, model, bundle)
make data       # regenerate the synthetic dataset (~2 s, reproducible)
make train      # train Engine B, print held-out metrics
make replay     # run the pipeline, write the audit trail and alert queue
make api        # serve the API + dashboard on :8000
make test       # full test suite (73 tests)
make verify     # rebuild from a clean data/ directory, then validate
make screenshots # recapture the seven 1920x1080 deck images (API must be up)
```

On macOS, LightGBM's wheel links against the OpenMP runtime, which Apple does
not ship: `brew install libomp` once, or Engine B will fail to import.

`make data` needs only `numpy` and `pandas` (plus `pyarrow` for the optional
Parquet copy) — deliberately, so the dataset can be rebuilt on a bare laptop
with no geospatial stack. `make setup` installs the full dependency set for the
stages that come later.

---

## Demo substitutions

**Read this section before judging the architecture.** PYROSCOPE was built in
one night for an internal round. The production design on the slide is not what
runs on the demo laptop. Every deviation is listed here. These are deliberate
simplifications chosen to preserve the *shape* of the production system, not
claims about what is implemented.

### Architectural substitutions

| Production | Demo night | Why it is a fair substitute |
|---|---|---|
| PostgreSQL + PostGIS (spatial) | GeoPackage / SQLite | Same schema and same query shapes. All spatial SQL is confined to a single module so it can be repointed at PostGIS without touching the engines. |
| TimescaleDB (time-series) | Parquet | Same table layout for per-site baselines; hypertable partitioning is the thing being skipped, not the data model. |
| GeoServer / pg_tileserv (WMS/WFS/vector tiles) | GeoJSON served directly by FastAPI | The dataset is small enough that tiling buys nothing at this scale. The client contract stays "fetch features, render features". |
| PyTorch EfficientNet on Sentinel-2 chips | LightGBM on tabular features | The CNN branch is stubbed behind the same function signature, so swapping the real model in is a one-file change. The demo classifier is real and trained, it is simply tabular. |
| Snorkel weak supervision | Deterministic labelling functions | Same output shape (per-detection weak labels). The generative label model is skipped; the labelling functions themselves are the part that encodes the domain knowledge. |

### Data substitutions

The demo does not talk to NASA FIRMS, Sentinel-2, Sentinel-5P or OSM. It
replays a **synthetic dataset** built by `scripts/generate_demo_data.py`. The
data is *physically plausible* — real VIIRS overpass geometry, real I-4 band
saturation behaviour, monsoon cloud attenuation, brick-kiln seasonality — but
it is **not observed data and must never be presented as such**. Every file
carries a `data_source: SYNTHETIC` marker, and so does every UI surface that
displays it.

Three generation choices are worth naming explicitly, because they make the
demo easier than reality:

1. **Incident detections at I1 and I4 bypass cloud attenuation.** Justified by
   the physics (a 140 MW blowout is an order of magnitude above the detection
   floor and punches through thin cloud), but it does mean those two incidents
   are guaranteed observable.
2. **Sentinel-2 scenes near incident dates are drawn from a clearer cloud
   distribution.** Without this, the monsoon would cloud-mask most of them and
   the S2 branch would have nothing to show. Breaks in monsoon cloud are real;
   biasing toward them is a demo affordance.
3. **The synthetic sites use real geography but are not real facilities.**
   Names and coordinates are plausible for the Jharkhand/Odisha belt. They are
   invented.

### On accuracy figures

There are none in this README, and there will be none in the UI. Any metric
quoted anywhere must be one computed from this dataset, labelled as measured on
synthetic replayed data. `data/ground_truth.csv` and
`data/incidents_truth.json` are held out for exactly that purpose and are never
fed to the engines — `tests/test_demo_data.py` asserts that the ground-truth
columns do not leak into the detection feed.

---

## The demo dataset

90 days (**2026-05-27 → 2026-08-24**) over the Jharkhand/Odisha mining-and-steel
belt, bounding box **85.0–86.5 °E, 22.0–23.2 °N**. Fixed seed, byte-reproducible.

### Files

| File | Contents |
|---|---|
| `firms_detections.csv` / `.parquet` | ~4,300 FIRMS-style VIIRS detections. `id, lat, lon, acq_datetime, frp_mw, brightness_ti4, brightness_ti5, confidence, satellite, scan, track, daynight` |
| `osm_sites.geojson` | 18 known sites, OSM-style tags (`man_made=flare`, `landuse=quarry`, `industrial=brickyard`, `industrial=smelter`), points and polygons |
| `s5p_so2.csv` | Daily SO₂ total column (mol/m²) on a 0.1° grid, with `qa_value` and cloud fraction |
| `s2_swir_index.csv` | Per-site Sentinel-2 SWIR indices (NBR, NHI) on the 5-day revisit grid, with cloud masking |
| `ground_truth.csv` | Per-detection provenance. **Held out** — not an engine input |
| `incidents_truth.json` | The four incidents: onset, baseline, peak, signature, expected engine path |
| `dataset_manifest.json` | Seed, window, counts, SHA-256 per file. Reproducibility + audit trail |

### The 18 registered sites

| Class | Count | Behaviour |
|---|---|---|
| Gas flare | 6 | Near-continuous, stable 8–20 MW, low variance |
| Brick kiln | 5 | Strongly seasonal (shut for the monsoon) and diurnal (night-firing), 3–9 MW, clustered across multiple stacks |
| Open-cast mine | 4 | Intermittent blasting, irregular, heavy-tailed FRP, scattered across a large pit |
| Steel / smelter | 3 | High and steady, 25–60 MW |

Plus scattered agricultural burning as background: low FRP, transient, no
persistence — the false-positive source a naive heat map would drown in.

### The four injected incidents

Each has a different detectable *shape*, so each engine gets a chance to earn
its place.

| ID | Incident | Site | Onset (UTC) | Signature | Path through the flowchart |
|---|---|---|---|---|---|
| **I1** | Flare blowout | FL03 (known) | 2026-07-07 | FRP steps 12 → 140 MW in one overpass at a low-variance flare, then decays | Known site → **Engine C** (MAD z ≈ 79) → Engine B → ALERT |
| **I2** | Mine fire | *unregistered* | 2026-07-24 | Persistent coal-seam fire where no site exists; front spreads 180 → 700 m, FRP climbs 6 → 18 MW, still burning at window end | No site within 375 m → **Engine A** ST-DBSCAN → new registry entry → Engine B → ALERT |
| **I3** | Kiln collapse | BK02 (known) | 2026-06-14 | Stack collapse smothers combustion (5.8 → ~1.8 MW for 3 days), then the fire migrates **620 m** to the coal stock and spikes to 55 MW | Known site → **Engine C** centroid drift (620 m > 375 m) *and* z-score → Engine B → ALERT |
| **I4** | Smelter breach | ST01 (known) | 2026-08-18 | FRP 46 → 124 MW at a *high-baseline* site, with a co-located Sentinel-5P SO₂ enhancement peaking the next day (≈58× regional background) | Known site → **Engine C** + SO₂ co-signal → Engine B → ALERT |

I4 is deliberately the hardest: a smelter already runs hot, so its MAD z-score
(≈14) is far lower than the flare blowout's. Recognising it leans on the SO₂
co-signal — which is the argument for multi-sensor fusion over a single feed.

---

## The analytical core

```
engines/
├── geo.py         haversine, convex hull, point-in-polygon (PostGIS stand-in)
├── registry.py    Engine A — ST-DBSCAN + the site registry
├── anomaly.py     Engine C — MAD z-score + centroid drift
├── classifier.py  Engine B — LightGBM + the shared feature builder
└── router.py      the flowchart, branch for branch
```

The router is a **streaming replay**: detections are processed in acquisition
order, and the engines only ever see the past. Sites appear mid-stream as
Engine A finds them; baselines warm up as observations accumulate. Engine C
withholds a verdict entirely until a site has 12 observations rather than
reporting a fabricated "normal".

Two design decisions are load-bearing:

- **Anomalous detections are withheld from the baseline they were judged
  against.** Without this, a multi-day event silently rewrites its own
  baseline and the z-score decays back under threshold while the site is
  still burning.
- **Site association uses extent, not a pin.** A VIIRS pixel landing anywhere
  on a 2 km quarry belongs to that quarry, so the 375 m radius is measured
  against the OSM footprint *and* the convex hull of everything already
  attributed to the site. This is what lets I3's fire migrate 620 m and still
  be recognised as BK02 drifting, rather than as a brand-new site.

### Engine B — measured performance

Evaluated by **leave-one-incident-out cross-validation**: each fold's model saw
zero detections from the held-out incident, and routine detections were split
into four contiguous time blocks, so every one of the 4,334 detections has an
out-of-fold prediction. Thresholds were chosen on each fold's own training rows.
All 4,169 detections are covered.

| | precision | recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Out-of-fold, pooled | **0.714** | **0.448** | **0.551** | **0.876** |

```
                   predicted routine   predicted accident
actual routine                  3919                   38
actual accident                  117                   95
```

Recall on each incident, with that incident entirely unseen during training:

| Incident | | Recall |
|---|---|---|
| I1 flare blowout | 19/21 | **0.90** |
| I2 mine fire | 63/135 | **0.47** |
| I3 kiln collapse | 13/31 | **0.42** |
| I4 smelter breach | 0/25 | **0.00** |

**I4 is missed completely, and that is a real finding, not a bug.** A smelter
already runs at 46 MW, so its FRP ratio during the breach (max 2.71) sits below
the 99th percentile of routine activity (2.68). The only thing separating it is
the Sentinel-5P SO₂ column — and with exactly one SO₂-bearing incident in the
dataset, a fold that holds it out has nothing to learn the co-signal from. The
honest reading: this evaluation shows Engine B generalises to unseen events
that look like a *step change in FRP*, and does not yet generalise to events
that need multi-sensor fusion. More incident diversity, not more tuning, is
what would fix it.

A plain temporal split was tried first and discarded: with only four events it
puts entire incident *shapes* in the test set (I2 and I4 both), leaving the
model trained on two examples of one pattern. It scored precision 0.936 /
recall 0.312 — a number that looks respectable and means nothing.

### System-level replay

The system is more than Engine B, and its behaviour on the full 90 days:

| | |
|---|---|
| Detections processed | 4,169 |
| ALERT | 128 |
| REGISTRY_ADD | 1 |
| NORMAL_LOG | 4,040 |
| **False alerts on 3,957 routine detections** | **0** |
| Incidents detected | 4 of 4 |
| Mean time to alert, from onset | 200.5 min (n=4) |
| Mean time to alert, from first detection | 0.0 min — every incident flagged on its first detection |

Zero false alerts is the number that matters. Routine open-cast blasting in
this dataset reaches 75 MW against a mine median of 11 MW — the same FRP band
as a genuine incident at a quieter site. Nothing about the number itself says
"accident"; only the comparison against that site's own history does. An
absolute FRP threshold would fire on mines every week.

The two time-to-alert figures are worth separating. Every incident was flagged
on the *first detection that saw it*, so the system adds no processing latency
of its own. The 200 minute mean from onset is satellite revisit — the wait for
a polar orbiter to fly over — which is a property of the constellation, not of
anything in this repo.

I2 is worth following through the flowchart, because it exercises the whole
system: the fire ignites 28 km from any known site, Engine A clusters five
detections within 375 m / 48 h and registers **DSC01**, provisionally
classified `flare` — with six detections over 48 h a new fire genuinely is
indistinguishable from an unmapped flare stack. As the record fills out the
labelling functions are re-run and the class is revised to `emergent_fire`.
Subsequent detections now take the *known-site* branch, and Engine C alerts on
centroid drift as the fire front spreads. It is still burning at the end of the
window, so it sits at the top of the alert queue.

### Explainability

Every alert carries exact **TreeSHAP** contributions (LightGBM
`pred_contrib=True`), not global gain importances — an analyst needs to know
why *this* alert fired. Every detection, alerted or not, writes an audit record
to `data/audit_trail.jsonl` with the path it took, the engines called, the
thresholds applied, the values observed, and a plain-English reason:

```
Z-score 47.3 exceeded threshold 5.0 at site FL03 (flare); classifier returned
accident with probability 1.00 driven by frp_ratio, swir_nhi_delta, frp_delta.

Centroid drift 463 m exceeded threshold 375 m at site BK02 (kiln); classifier
returned accident with probability 1.00 driven by frp_ratio, frp_mw, frp_delta.

No known site within 375 m (nearest is FL03 at 27965 m); Engine A clustered 5
detections within 375 m and 48 h (minPts 5) and registered new site DSC01
classified flare; baseline learned from 5 detections, median FRP 6.6 MW.
```

### Caveats on these numbers

- Measured on synthetic replayed data. Nothing here transfers to real FIRMS.
- Four incidents means each fold's estimate rests on a single event.
- The Sentinel-2 and Sentinel-5P layers were generated from the same ground
  truth as the labels, so `swir_nhi_delta` and `so2_anomaly_flag` are more
  predictive here than they would be on real imagery. Their high feature
  importance is optimistic by construction.
- The model shipped in `data/engine_b_model.txt` is trained on all four
  incidents. The out-of-fold figures describe the CV models, not that one, and
  `tests/test_router.py` verifies wiring rather than generalisation.

---

## The serving layer

```bash
make api        # http://127.0.0.1:8000/docs
make routes     # print the route table without starting a server
```

| | Route | |
|---|---|---|
| `GET` | `/api/sites` | registry as GeoJSON — OSM footprints plus Engine A's learned hulls |
| `GET` | `/api/detections` | detections as GeoJSON; `?from=&to=&bbox=&limit=` |
| `GET` | `/api/alerts` | alert queue, newest first, each with its full audit |
| `GET` | `/api/alerts/{id}` | full audit trail and engine reasoning |
| `POST` | `/api/alerts/{id}/ack` | analyst acknowledges — the one mutating endpoint |
| `GET` | `/api/stats` | KPI tiles |
| `GET` | `/api/bookmarks` | named demo jump points |
| `GET` | `/api/spatial/sql` | the SQL executed, and the PostGIS it ports to |
| `WS` | `/ws/live` | replay stream; `?speed=&seek=&bookmark=` |

The app runs one full router replay at boot (~4 s). That is what guarantees
every endpoint returns populated data the moment the server is up — an empty
panel is a failed screenshot, so no endpoint is allowed to depend on the
presenter having clicked something first.

`GET /api/alerts/{id}` resolves **any** detection id, not only alerting ones.
"Why was this *not* flagged?" is as important a question as the alerts
themselves, and the audit trail answers both from the same record.

### The live replay

`/ws/live` gives each connection its own registry, feature builder and router,
so the stream genuinely re-runs Engines A/B/C — sites get discovered on screen,
baselines warm up on screen. It is not a recording.

Seeking is the part that took care. Jumping to an incident cannot simply skip
ahead: Engine C withholds any verdict until a site has 12 observations, so a
router dropped cold at an onset emits nothing but "baseline warming up". A seek
therefore **fast-forwards** — it pushes every earlier detection through the
router silently, then starts emitting. Landing on the flare blowout replays
2,486 detections in about two seconds, and the socket reports progress while it
does.

Bookmarks land three sim-hours *before* onset, so the presenter sees the site
behaving normally first:

```
ws://127.0.0.1:8000/ws/live?bookmark=flare-blowout&speed=500

  hello    speed=500 window=2026-05-27..2026-08-24 bookmarks=5
  seeking  -> 2026-07-07T16:52:00Z, fast-forwarding 2486 detections
  seeked   replayed=2486 sites_known=18
  ALERT    2026-07-07T19:58:00Z  FL03  FRP=113.1 MW  z=56.8  p=1.00
           Z-score 56.8 exceeded threshold 5.0 at site FL03 (flare); classifier
           returned accident with probability 1.00 driven by swir_nhi_delta,
           frp_ratio, frp_delta.
```

Bookmarks: `window-start`, `flare-blowout`, `mine-fire`, `kiln-collapse`,
`smelter-breach`. Each carries the incident's `site_id` and `centroid` so the
client can zoom and highlight — necessary, because incidents overlap: jumping
to `smelter-breach` shows the still-burning mine fire alerting in the same
overpass as ST01. That is what a real analyst queue looks like, but the map
needs to make clear which one the presenter jumped for.

Presenter controls over the same socket: `{"action":"pause"}`, `"resume"`,
`"stop"`, and `{"action":"speed","value":2000}`.

**One honesty note on timing.** `speed` is a true multiplier on simulated time,
but `max_gap_s` caps how long the stream will sit idle between two detections —
without it, a 500× replay of a quiet night is a 43-second wait on stage. When
the cap bites, the stream emits a `clock` message carrying the interval it
skipped. The affordance is in the protocol rather than hidden behind it.

### Spatial portability

Every spatial query lives in `api/spatial.py`, assembled from one template plus
a backend-specific predicate:

```
sqlite   lon BETWEEN :min_lon AND :max_lon AND lat BETWEEN :min_lat AND :max_lat
postgis  geom && ST_MakeEnvelope(:min_lon, :min_lat, :max_lon, :max_lat, 4326)
```

The SELECT list, ordering and LIMIT are the same string for both. Porting means
flipping `BACKEND` and swapping the driver. `GET /api/spatial/sql` returns both
renderings and both DDLs so the claim is inspectable rather than asserted.

What is genuinely given up tonight: a GiST index, geodesic `ST_DWithin` on
geography, and server-side geometry assembly. Over a 1.5° × 1.2° study area
that costs nothing; at national scale it would, which is why the production
target is PostGIS.

---

## Repo layout

```
pyroscope/
├── data/        generated + cached data (gitignored except .gitkeep)
├── ingest/      stage 1 — source adapters (FIRMS, OSM, S2, S5P)
├── engines/     stage 3 — Engine A registry, B classifier, C anomaly, router
├── api/         stage 4 — FastAPI REST + WebSocket, spatial layer
├── web/         stage 5 — MapLibre + deck.gl dashboard
├── scripts/     one-shot generators
└── tests/
```

Every ingest adapter follows one contract: **fetch once, cache to `data/`,
replay from disk thereafter.** A missing network degrades to the cached replay,
never to an exception — the demo has no network.

## Status

- [x] Repo skeleton
- [x] Synthetic demo dataset + contract tests
- [x] Stage 3 — Engines A, B, C and the decision router
- [x] Stage 4 — FastAPI serving layer (REST + WebSocket replay)
- [ ] Stage 1 — ingestion & context fusion (replay stands in)
- [ ] Stage 2 — geospatial storage core (SQLite + in-memory registry stand in)
- [ ] Stage 5 — MapLibre dashboard
