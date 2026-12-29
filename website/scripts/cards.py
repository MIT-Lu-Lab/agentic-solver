"""Draws the pictures that chat programs and social networks show next to a link: static/cards/*.png, one for each page.

    python3 scripts/cards.py          needs Firefox; run it again after a change of a headline, a color or a drawing
"""
import json, re, subprocess, tempfile
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FONTS = "https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@700&family=Barlow:wght@600&display=block"
STYLE = """
* { margin: 0; box-sizing: border-box; }
html { background: #fff; }
body { width: 1200px; height: 630px; padding: 56px 64px; overflow: hidden; color: #141414; background: var(--sign); font: 600 30px/1.25 Barlow, Arial, sans-serif; display: grid; grid-template: 1fr auto / 1fr; }
h1 { font: 700 86px/.98 "Barlow Condensed", "Arial Narrow", Arial, sans-serif; letter-spacing: -.01em; text-wrap: balance; }
.page { grid-template: auto 1fr auto / 652px 1fr; column-gap: 20px; }
.page p { margin-top: 22px; }
.page p:last-of-type { grid-row: 3; }
.page svg { grid-area: 1 / 2 / 4 / 3; align-self: center; width: 100%; }
.home h1 { font-size: 118px; max-width: 1000px; }
.home p { position: absolute; left: 64px; bottom: 262px; }
.tiles { display: grid; grid-template-columns: repeat(6, 1fr); margin: 0 -64px -56px; }
.tiles div { background: var(--sign); padding: 34px 20px 30px; }
.tiles svg { display: block; width: 100%; }
"""


def drawing(p):
    return (ROOT / "art" / f"{p['id']}.svg").read_text()


def main():
    problems = json.loads((ROOT / "problems.json").read_text())
    tiles = "".join(f'<div style="--sign:{p["color"]}">{drawing(p)}</div>' for p in problems if "label" not in p)
    cards = {"index": f'<body class="home" style="--sign:#fff"><h1>What if every problem had its own solver?</h1><p>Agentic Solver, MIT Lu Lab</p><div class="tiles">{tiles}</div>'}
    for p in problems:
        headline = re.sub(r"\w+-\w+", r"<nobr>\g<0></nobr>", escape(p["headline"]))  # no line break at a hyphen
        under = p["label"].replace("GO ", "Grid Optimization Competition, ") if "label" in p else p["title"] if p["title"] not in p["headline"] else ""
        cards[p["id"]] = f'<body class="page" style="--sign:{p["color"]}"><h1>{headline}</h1><p>{escape(under)}</p><p>Agentic Solver, MIT Lu Lab</p>{drawing(p)}'
    out = ROOT / "static" / "cards"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        page = Path(d) / "card.html"
        for name, body in cards.items():
            page.write_text(f'<!DOCTYPE html><meta charset="utf-8"><link rel="stylesheet" href="{FONTS}"><style>{STYLE}</style>{body}')
            subprocess.run(["firefox", "--headless", "--no-remote", "--profile", d, "--window-size=1200,630", "--screenshot", str(out / f"{name}.png"), page.as_uri()], check=True, capture_output=True)
            print("wrote", out / f"{name}.png")


main()
