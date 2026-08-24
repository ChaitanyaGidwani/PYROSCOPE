#!/usr/bin/env python3
"""Capture the seven deck-ready screenshots from the running dashboard.

Requires:
  - The API server on :8000  (`make api`)
  - The built bundle served at /app  (`make web-build`)
  - Playwright + Chromium already installed

Usage:
  python3 scripts/capture_screenshots.py          # headless
  python3 scripts/capture_screenshots.py --headed  # watch it happen
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright, Page, expect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
ARCH = ROOT / "docs" / "architecture.html"
BASE = "http://127.0.0.1:8000/app"
WIDTH, HEIGHT = 1920, 1080


def wait_for_map(page: Page, timeout_s: float = 20) -> None:
    """Wait until MapLibre has rendered and deck.gl layers have settled."""
    # Wait for the maplibregl-canvas to be present and visible
    page.wait_for_selector("canvas.maplibregl-canvas", state="visible",
                           timeout=timeout_s * 1000)
    # Give deck.gl layers and CSS animations time to settle
    time.sleep(3.5)


def wait_for_data(page: Page) -> None:
    """Wait until the KPI strip is populated (proves the API responded)."""
    # The .kpi-val element should contain a digit, not a dash
    page.wait_for_function(
        """() => {
            const vals = document.querySelectorAll('.kpi-val');
            if (vals.length < 4) return false;
            return [...vals].every(v => /\\d/.test(v.textContent));
        }""",
        timeout=30000,
    )


def wait_for_chart(page: Page, timeout_s: float = 8) -> None:
    """Wait for SVG chart content to render inside the detail panel."""
    page.wait_for_selector(".detail svg circle", state="visible",
                           timeout=timeout_s * 1000)
    time.sleep(1.5)


def shot(page: Page, name: str) -> Path:
    """Take a full-page screenshot and report it."""
    path = OUT / name
    page.screenshot(path=str(path), full_page=False)
    size_kb = path.stat().st_size / 1024
    print(f"  ✓ {name:30s} {size_kb:7.0f} KB")
    return path


def capture_all(headed: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Capturing {WIDTH}×{HEIGHT} screenshots to {OUT}/\n")

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=not headed,
            args=["--disable-gpu", "--no-sandbox"],
        )
        ctx = browser.new_context(
            viewport={"width": WIDTH, "height": HEIGHT},
            device_scale_factor=1,
        )
        page = ctx.new_page()

        # ----------------------------------------------------------
        # 01 — Overview
        # ----------------------------------------------------------
        print("01  Full dashboard overview")
        page.goto(BASE, wait_until="networkidle", timeout=40000)
        wait_for_data(page)
        wait_for_map(page)
        # Make sure detections layer and alerts layer are visible
        time.sleep(2)
        shot(page, "01-overview.png")

        # ----------------------------------------------------------
        # 02 — Alert detail panel
        # ----------------------------------------------------------
        print("02  Alert detail (first critical/high alert)")
        # Click the first Investigate button in the rail
        investigate_btns = page.locator(".ac-actions .btn.ghost")
        if investigate_btns.count() > 0:
            investigate_btns.first.click()
            time.sleep(0.5)
            page.wait_for_selector(".detail", state="visible", timeout=8000)
            wait_for_chart(page)
            time.sleep(1)
            shot(page, "02-alert-detail.png")
            # Close detail panel
            page.locator(".detail-head .btn:has-text('Close')").click()
            time.sleep(0.8)
        else:
            print("  ⚠ No investigate buttons found, using overview")
            shot(page, "02-alert-detail.png")

        # ----------------------------------------------------------
        # 03 — Flare blowout (bookmark I1)
        # ----------------------------------------------------------
        print("03  Flare blowout — seeking to I1")
        # Click the "Flare blowout" bookmark button
        bm_btn = page.locator(".bm-btn:has-text('Flare blowout')")
        if bm_btn.count() > 0:
            bm_btn.click()
            # Wait for seeking to complete and stream to start
            time.sleep(8)
            # Wait for new alerts to potentially appear
            time.sleep(4)
            shot(page, "03-flare-blowout.png")
            # Pause the replay
            page.locator(".icon-btn").first.click()
            time.sleep(0.5)
        else:
            print("  ⚠ Flare blowout bookmark not found")
            shot(page, "03-flare-blowout.png")

        # ----------------------------------------------------------
        # 04 — Registry / site polygons
        # ----------------------------------------------------------
        print("04  Engine A clusters + site polygons")
        # Turn on the hexagon (3-D density) layer for visual impact,
        # make sure site registry is visible
        hex_toggle = page.locator(".toggle-row:has-text('3-D density')")
        if hex_toggle.count() > 0:
            # Check if it's off and toggle it on
            hex_switch = hex_toggle.locator(".switch")
            if not ("on" in (hex_switch.get_attribute("class") or "")):
                hex_toggle.click()
                time.sleep(2)  # wait for pitch animation
        # Turn off alerts layer to focus on registry
        alert_toggle = page.locator(".toggle-row:has-text('Active alerts')")
        if alert_toggle.count() > 0:
            alert_switch = alert_toggle.locator(".switch")
            if "on" in (alert_switch.get_attribute("class") or ""):
                alert_toggle.click()
                time.sleep(0.5)
        time.sleep(2)
        shot(page, "04-registry.png")

        # Restore layers: hex off, alerts on
        if hex_toggle.count() > 0:
            hex_toggle.click()
            time.sleep(1.5)
        if alert_toggle.count() > 0:
            alert_toggle.click()
            time.sleep(0.5)

        # ----------------------------------------------------------
        # 05 — FRP time series close-up
        # ----------------------------------------------------------
        print("05  FRP time series with MAD band")
        # Open an alert's detail panel to show the FRP chart
        investigate_btns = page.locator(".ac-actions .btn.ghost")
        if investigate_btns.count() > 0:
            investigate_btns.first.click()
            time.sleep(0.5)
            page.wait_for_selector(".detail", state="visible", timeout=8000)
            wait_for_chart(page)
            time.sleep(1)
            shot(page, "05-timeseries.png")
            page.locator(".detail-head .btn:has-text('Close')").click()
            time.sleep(0.8)
        else:
            print("  ⚠ No alerts to investigate for timeseries")
            shot(page, "05-timeseries.png")

        # ----------------------------------------------------------
        # 06 — Classifier feature importance
        # ----------------------------------------------------------
        print("06  Classifier / feature importance")
        # Open detail panel and scroll to the classifier attribution card
        investigate_btns = page.locator(".ac-actions .btn.ghost")
        if investigate_btns.count() > 0:
            investigate_btns.first.click()
            time.sleep(0.5)
            page.wait_for_selector(".detail", state="visible", timeout=8000)
            wait_for_chart(page)
            # Scroll down to the classifier attribution card
            classifier_card = page.locator(".card:has-text('Classifier attribution')")
            if classifier_card.count() > 0:
                classifier_card.scroll_into_view_if_needed()
                time.sleep(1)
            shot(page, "06-classifier.png")
            page.locator(".detail-head .btn:has-text('Close')").click()
            time.sleep(0.8)
        else:
            print("  ⚠ No alerts for classifier screenshot")
            shot(page, "06-classifier.png")

        # ----------------------------------------------------------
        # 07 — Architecture diagram
        # ----------------------------------------------------------
        print("07  Architecture diagram")
        if ARCH.exists():
            page.goto(f"file://{ARCH}", wait_until="networkidle", timeout=15000)
            time.sleep(1.5)
            shot(page, "07-architecture.png")
        else:
            print(f"  ⚠ {ARCH} not found, skipping")

        # ----------------------------------------------------------
        browser.close()

    print(f"\nDone. {len(list(OUT.glob('*.png')))} screenshots in {OUT}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Capture deck screenshots")
    parser.add_argument("--headed", action="store_true",
                        help="Run Chromium in headed mode (visible window)")
    args = parser.parse_args()
    capture_all(headed=args.headed)
