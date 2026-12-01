"""Prend un screenshot de la webapp avec Playwright."""
import subprocess, time, sys, os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent.parent / "docs"
OUT.mkdir(parents=True, exist_ok=True)

# Lancer uvicorn
server = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "webapp.app:app", "--host", "0.0.0.0", "--port", "8000"],
    cwd=str(Path(__file__).resolve().parent.parent),
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
time.sleep(6)

try:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.on("console", lambda msg: print("  [JS]", msg.text))
        page.on("pageerror", lambda err: print("  [JS ERROR]", err))
        page.goto("http://localhost:8000", wait_until="networkidle")
        time.sleep(5)
        path = OUT / "webapp_screenshot.png"
        page.screenshot(path=str(path), full_page=True)
        print(f"Screenshot sauvegarde : {path}")
        browser.close()
finally:
    server.terminate()
    server.wait()