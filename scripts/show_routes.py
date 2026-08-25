#!/usr/bin/env python3
"""Print the API route table without starting a server."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.main import app  # noqa: E402


def main() -> int:
    rows = []
    for r in app.routes:
        path = getattr(r, "path", None)
        if not path or path.startswith(("/openapi", "/docs", "/redoc")):
            continue
        endpoint = getattr(r, "endpoint", None)
        if endpoint is None:                  # StaticFiles mounts have no endpoint
            rows.append(("MOUNT", path, "static files"))
            continue
        methods = getattr(r, "methods", None)
        verb = "WS" if methods is None else ",".join(sorted(methods - {"HEAD"}))
        doc = (getattr(r, "summary", None)
               or (endpoint.__doc__ or "").strip().split("\n")[0]
               or "")
        rows.append((verb, path, doc))

    w_v = max(len(r[0]) for r in rows)
    w_p = max(len(r[1]) for r in rows)
    print("PYROSCOPE API — %d routes" % len(rows))
    print("-" * (w_v + w_p + 50))
    for verb, path, doc in rows:
        print("%-*s  %-*s  %s" % (w_v, verb, w_p, path, doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
