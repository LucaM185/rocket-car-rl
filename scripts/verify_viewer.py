#!/usr/bin/env python3
"""Serve viewer/dist locally and capture 4 verification screenshots via Playwright."""

from __future__ import annotations

import functools
import http.server
import os
import socketserver
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "viewer" / "dist"
OUT_DIR = ROOT / "viewer" / "screenshots"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass


def start_server(directory: Path) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(QuietHandler, directory=str(directory))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


SHOTS = [
    {
        "name": "stage.png",
        "url": "?replay=demo_stage&frame=46&cars=50&play=0&debug=0",
        "cam": [-24.5, 13.8, -22.5],
        "target": [0.0, 1.4, 15.0],
    },
    {
        "name": "car_closeup.png",
        "url": "?replay=demo_closeup&frame=20&cars=1&play=0&debug=1",
        "cam": [-3.9, 1.55, 1.7],
        "target": [0.85, 0.55, 6.2],
    },
    {
        "name": "ceiling_suction.png",
        "url": "?replay=demo_ceiling&frame=40&cars=1&play=0&debug=1",
        "cam": [5.4, 5.15, 21.8],
        "target": [0.0, 7.22, 26.2],
    },
    {
        "name": "curved_track.png",
        "url": "?replay=demo_curved&frame=34&cars=1&play=0&debug=1",
        "cam": [15.8, 7.6, 44.0],
        "target": [0.0, 3.8, 54.5],
    },
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    httpd, port = start_server(DIST_DIR)
    errors: list[str] = []

    try:
        with sync_playwright() as p:
            launch_kwargs: dict = {
                "headless": True,
                "args": [
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-unsafe-swiftshader",
                    "--ignore-gpu-blocklist",
                    "--disable-dev-shm-usage",
                ],
            }
            cached_shell = sorted(
                Path.home().glob("Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-mac/headless_shell")
            )
            if cached_shell:
                launch_kwargs["executable_path"] = str(cached_shell[-1])
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
            page.on("pageerror", lambda err: errors.append(f"PAGEERROR: {err}"))
            page.on(
                "console",
                lambda msg: errors.append(f"CONSOLE {msg.type}: {msg.text}")
                if msg.type == "error"
                else None,
            )

            for shot in SHOTS:
                url = f"http://127.0.0.1:{port}/index.html{shot['url']}"
                print(f"[verify] Capturing {shot['name']} -> {url}")
                page.goto(url, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_function("() => window.__viewerReady === true || !!window.__viewerError", timeout=30000)
                err = page.evaluate("() => window.__viewerError")
                if err:
                    raise RuntimeError(f"Viewer error on {shot['name']}: {err}")

                cam = shot["cam"]
                tgt = shot["target"]
                page.evaluate(f"() => {{ window.__setCamera({cam}, {tgt}); }}")
                # Let several frames settle for crisp bloom/particles
                time.sleep(0.35)
                page.evaluate("() => window.__renderOnce()")
                time.sleep(0.15)
                out_path = OUT_DIR / shot["name"]
                page.screenshot(path=str(out_path))
                print(f"[verify] Saved {out_path} ({out_path.stat().st_size:,} bytes)")

            browser.close()
    finally:
        httpd.shutdown()

    if errors:
        print("[verify] Errors detected:")
        for e in errors:
            print(" ", e)
        raise SystemExit(1)
    print("[verify] All 4 screenshots captured with zero console/page errors.")


if __name__ == "__main__":
    main()
