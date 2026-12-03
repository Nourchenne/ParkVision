"""Génère docs/architecture.svg et docs/architecture.png à partir de docs/architecture.mmd.

    python docs/render_architecture.py

Mermaid (version figée ci-dessous) est chargé depuis jsDelivr et exécuté par un navigateur sans fenêtre
(Edge ou Chrome, déjà installé sur la plupart des postes) : aucun paquet à installer. Un navigateur peut
être indiqué avec la variable BROWSER_BIN. Le texte du schéma reste la source de vérité : on modifie
architecture.mmd puis on relance ce script.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DOCS = Path(__file__).resolve().parent
SOURCE = DOCS / "architecture.mmd"
MERMAID = "https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.min.js"
CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]

PAGE = """<!doctype html><meta charset="utf-8"><body style="margin:0;background:#fff"><div id="out"></div>
<script src="{mermaid}"></script>
<script>
mermaid.initialize({{startOnLoad: false, theme: "default", flowchart: {{htmlLabels: false, curve: "basis"}},
                    themeVariables: {{fontFamily: "Segoe UI, Arial, sans-serif", fontSize: "15px"}}}});
mermaid.render("architecture", {source}).then(function (result) {{
  document.getElementById("out").innerHTML = result.svg;
  document.title = "rendered";
}});
</script>
"""


def find_browser() -> str:
    for candidate in [os.environ.get("BROWSER_BIN", ""), *CANDIDATES]:
        if candidate and Path(candidate).is_file():
            return candidate
    found = shutil.which("msedge") or shutil.which("chrome") or shutil.which("chromium")
    if found:
        return found
    sys.exit("Aucun navigateur Edge ou Chrome trouvé : indiquez-le avec BROWSER_BIN.")


def headless(browser: str, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run([browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", *arguments],
                          capture_output=True, text=True, timeout=180, check=False)


def main() -> None:
    import json

    browser = find_browser()
    with tempfile.TemporaryDirectory() as folder:
        page = Path(folder) / "architecture.html"
        page.write_text(PAGE.format(mermaid=MERMAID, source=json.dumps(SOURCE.read_text(encoding="utf-8"))),
                        encoding="utf-8")
        uri = page.as_uri()
        dom = headless(browser, "--virtual-time-budget=30000", "--dump-dom", uri).stdout
        match = re.search(r"<svg.*?</svg>", dom, flags=re.DOTALL)
        if not match or "Syntax error" in match.group(0):
            sys.exit("Mermaid n'a pas produit de schéma (erreur de syntaxe, ou réseau indisponible).")
        svg = match.group(0)
        (DOCS / "architecture.svg").write_text(svg + "\n", encoding="utf-8", newline="\n")
        view = re.search(r'viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ([\d.]+)"', svg)
        width, height = (int(float(view.group(1))) + 1, int(float(view.group(2))) + 1) if view else (1600, 900)
        shot = DOCS / "architecture.png"
        headless(browser, f"--window-size={width},{height}", "--force-device-scale-factor=2",
                 "--virtual-time-budget=30000", f"--screenshot={shot}", uri)
    print(f"architecture.svg et architecture.png écrits dans {DOCS} ({width} x {height})")


if __name__ == "__main__":
    main()
