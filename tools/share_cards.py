"""Draw the link-preview images (1200x630) shown when a page of the site is shared.

Writes web/assets/share/<page>.png. Run again only when the design or the wording changes.

Needs Playwright (pip install playwright, then playwright install chromium, or pass
--channel msedge to use an installed Edge). Run from the repository root:
    python tools/share_cards.py
"""
import argparse
import html
from pathlib import Path

from playwright.sync_api import sync_playwright

WEB = Path("web")
OUT = WEB / "assets" / "share"
ASSETS = (WEB / "assets").resolve().as_uri()

PAGES = {
    "home": ("Rate 5+.", "Get 10.", "25.9 million ratings · runs in your browser<br>your ratings stay on your device", "grid"),
    "for-you": ("Your", "ten.", "ten picks for your ratings<br>each with the film of yours it is closest to", "grid"),
    "method": ("How the", "picks work.", "matrix factorisation · an EASE shortlist<br>tested on held-out ratings", "matrix"),
}

CSS = """
@font-face { font-family: "Archivo"; src: url("ASSETS/fonts/archivo-latin.woff2") format("woff2"); font-weight: 100 900; font-stretch: 62% 125%; }
@font-face { font-family: "JetBrains Mono"; src: url("ASSETS/fonts/jbmono-latin.woff2") format("woff2"); font-weight: 100 800; }
* { box-sizing: border-box; margin: 0; padding: 0; }
.card { width: 1200px; height: 630px; position: relative; overflow: hidden; background: #080808; color: #f2f2f0; padding: 56px 64px; }
.card::after { content: ""; position: absolute; inset: 0; background: url("ASSETS/grain.png"); opacity: .5; mix-blend-mode: overlay; }
.top { display: flex; justify-content: space-between; font: 500 20px/1 "JetBrains Mono"; letter-spacing: .08em; text-transform: uppercase; color: #8a8a87; }
.top b { color: #ff5a44; font-weight: 500; }
h1 { font-family: "Archivo"; font-weight: 900; font-stretch: 75%; font-size: 168px; line-height: .84; text-transform: uppercase;
     letter-spacing: -.02em; margin-top: 64px; white-space: nowrap; display: inline-block; }
h1 em { font-style: normal; color: #ff5a44; }
.lede { position: absolute; left: 64px; bottom: 56px; font: 400 22px/1.5 "JetBrains Mono"; color: #a6a6a3; }
.grid { position: absolute; right: 64px; top: 150px; display: grid; grid-template-columns: repeat(5, 54px); gap: 10px; }
.grid i { height: 78px; border-radius: 6px; background: #181818; display: block; position: relative; }
.grid i::after { content: ""; position: absolute; left: 8px; right: 8px; bottom: 8px; height: 4px; background: #3a3a3a; border-radius: 2px; }
.matrix { position: absolute; right: 64px; top: 150px; display: grid; grid-template-columns: repeat(8, 30px); gap: 8px; }
.matrix i { display: block; height: 30px; border-radius: 4px; background: #181818; }
.matrix i.on { background: #ff5a44; }
""".replace("ASSETS", ASSETS)

FIT = """
for (const el of document.querySelectorAll("h1")) {
  const deco = el.parentElement.querySelector(".grid, .matrix");
  const max = (deco ? deco.offsetLeft - 40 : el.parentElement.clientWidth - 64) - 64;
  let size = parseFloat(getComputedStyle(el).fontSize);
  while (el.getBoundingClientRect().width > max && size > 60) { size -= 4; el.style.fontSize = size + "px"; }
}
"""


def card(key, line1, line2, lede, deco):
    e = html.escape
    extra = ('<div class="grid">' + "<i></i>" * 10 + "</div>" if deco == "grid"
             else "<div class=\"matrix\">" + "".join("<i class=\"on\"></i>" if (n * 7) % 11 == 0 else "<i></i>" for n in range(48)) + "</div>")
    return (f'<div class="card" id="{key}"><div class="top"><span><b>●</b> Movie recommender</span><span>movies.vasilisgerontatis.com</span></div>'
            f'<h1>{e(line1)}<br><em>{e(line2)}</em></h1>{extra}<p class="lede">{lede}</p></div>')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", help="browser channel, e.g. msedge (default: Playwright's Chromium)")
    args = parser.parse_args()
    doc = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>"
           f"{''.join(card(k, *v) for k, v in PAGES.items())}</body></html>")
    OUT.mkdir(parents=True, exist_ok=True)
    page_file = OUT / "_cards.html"
    page_file.write_text(doc, encoding="utf-8")
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel=args.channel) if args.channel else p.chromium.launch()
            page = browser.new_page(viewport={"width": 1200, "height": 630})
            page.goto(page_file.resolve().as_uri())
            page.evaluate("document.fonts.ready.then(() => document.fonts.size)")
            page.wait_for_timeout(300)
            page.evaluate(FIT)
            for key in PAGES:
                page.locator(f"#{key}").screenshot(path=str(OUT / f"{key}.png"))
            browser.close()
    finally:
        page_file.unlink(missing_ok=True)
    print(f"{len(PAGES)} cards written to {OUT}")


if __name__ == "__main__":
    main()
