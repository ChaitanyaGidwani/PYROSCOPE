#!/usr/bin/env python3
"""Open the dashboard once the API reports ready.

`make demo` used to open the browser after a fixed sleep, which lands on the
loading screen: boot runs a full 90-day replay through the engines and takes
several seconds. This polls /api/health instead, so the first thing anyone
sees is a populated console.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
url = f"http://127.0.0.1:{port}"

for _ in range(240):                       # up to ~2 minutes
    try:
        with urllib.request.urlopen(f"{url}/api/health", timeout=2) as r:
            if json.load(r).get("ready"):
                opener = {"darwin": "open", "linux": "xdg-open"}.get(sys.platform)
                if opener:
                    subprocess.run([opener, f"{url}/app"], check=False)
                else:
                    print(f"Open {url}/app")
                sys.exit(0)
    except Exception:
        pass
    time.sleep(0.5)

print(f"API did not become ready; open {url}/app manually once it does.",
      file=sys.stderr)
