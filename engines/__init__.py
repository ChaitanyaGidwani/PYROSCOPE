"""Stage 3 — Analytical core. Three engines, per the slide.

Engine A  REGISTRY    ST-DBSCAN spatial clustering -> known-site registry
Engine B  CLASSIFIER  LightGBM (+ stubbed S2 CNN branch) -> accident vs routine
Engine C  ANOMALY     MAD z-score per site -> deviation from learned baseline

Every engine returns, alongside its verdict, the evidence for that verdict:
which threshold was tested, the observed value, and the margin. The UI shows
that evidence verbatim. Explainability is the differentiator here.

Not implemented yet.
"""
