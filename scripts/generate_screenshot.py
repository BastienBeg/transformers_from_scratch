"""Vérifie la démo dans Chromium et renouvelle la capture du README."""

import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def wait_until_ready(url, server):
    deadline = monotonic() + 30
    while monotonic() < deadline and server.poll() is None:
        try:
            with urlopen(url, timeout=1):
                return
        except URLError:
            sleep(.2)
    raise RuntimeError("La démo n’a pas démarré.")


def check_page(browser, url, viewport, screenshot=None):
    page = browser.new_page(viewport=viewport, reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        page.goto(url)
        expect(page.locator("#model-select option").first).to_have_text("Modèle Démo")
        expect(page.locator("#model-indicator")).to_contain_text("98,75")
        expect(page.locator("#arch-params")).to_contain_text("254")
        expect(page.locator("#attention-status")).to_contain_text("quarante-six")
        expr = page.get_by_role("textbox", name="Opération à calculer")
        result = page.locator("#prediction-result")
        page.get_by_role("button", name="Calculer").click()
        expect(result).to_have_text("quarante-six")
        page.get_by_role("button", name="Essayer avec une réponse").click()
        expect(result).to_contain_text("La réponse proposée concorde")
        expr.fill("onze plus trente-cinq égale quarante-sept")
        expr.press("Enter")
        expect(result).to_contain_text("La réponse proposée diffère")
        expect(result).to_contain_text("quarante-six")
        expr.fill("11 plus 35 égale")
        expr.press("Enter")
        expect(result).to_contain_text("écrits en lettres")
        page.get_by_role("button", name="cent moins un égale", exact=True).first.click()
        expect(result).to_have_text("quatre-vingt-dix-neuf")

        layer = page.get_by_label("Couche", exact=True)
        head = page.get_by_label("Tête", exact=True)
        page.locator("#arch-svg [data-layer]").first.click()
        expect(layer).to_be_enabled()
        layer.select_option("2")
        head.select_option("3")
        attn = page.get_by_role("textbox", name="Opération à visualiser")
        attn.fill("trois cent soixante-dix-neuf plus quatre cent quatre-vingt-dix-neuf égale")
        attn.press("Enter")
        expect(page.locator("#attention-status")).to_contain_text("Prédiction")
        expect(page.locator("#canvas-flow")).to_be_visible()
        assert page.locator("#canvas-flow").evaluate("(canvas) => canvas.width > 440")
        assert page.locator("#canvas-flow").evaluate(
            "(canvas) => canvas.parentElement.scrollWidth > canvas.parentElement.clientWidth"
        )
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        attn.fill("texte invalide")
        attn.press("Enter")
        expect(page.locator("#attention-status")).to_contain_text("« égale »")
        expect(page.locator("#canvas-flow")).to_be_hidden()

        if screenshot:
            page.reload()
            expect(page.locator("#model-select option").first).to_have_text("Modèle Démo")
            expect(page.locator("#attention-status")).to_contain_text("quarante-six")
            page.get_by_role("button", name="Calculer").click()
            expect(result).to_have_text("quarante-six")
            page.screenshot(path=screenshot, full_page=True, animations="disabled")
        assert not errors, errors
    finally:
        page.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="URL d’une démo déjà démarrée")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    server = None
    try:
        url = args.url
        if not url:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            url = f"http://127.0.0.1:{port}"
            server = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "webapp.app:app", "--port", str(port), "--log-level", "warning"],
                cwd=ROOT, env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
            )
            wait_until_ready(url, server)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            screenshot = None if args.check_only else ROOT / "docs" / "webapp_screenshot.png"
            check_page(browser, url, {"width": 1280, "height": 900}, screenshot)
            check_page(browser, url, {"width": 390, "height": 844})
        print("Parcours web validés à 1280 px et 390 px.")
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=10)


if __name__ == "__main__":
    main()
