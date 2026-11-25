"""Build docs/recon_pipeline.html from template.html, with every figure inlined so the page is one file.

    python3 docs/src/recon_pipeline/build.py [--draft]

--draft allows unfilled ⟦…⟧ placeholders (for previewing before all numbers are known).
Figures come from fig/; the comparison renders are made by make_figures.py.
"""
import base64
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE.parent.parent / "recon_pipeline.html"
TYPES = {".jpg": "image/jpeg", ".png": "image/png", ".svg": "image/svg+xml"}


def inline(match: re.Match) -> str:
    path = HERE / match.group(1)
    data = base64.b64encode(path.read_bytes()).decode()
    return f'src="data:{TYPES[path.suffix]};base64,{data}"'


def main() -> None:
    html = (HERE / "template.html").read_text(encoding="utf-8")
    left = re.findall(r"⟦[^⟧]*⟧", html)
    if left and "--draft" not in sys.argv:
        raise SystemExit(f"unfilled placeholders: {', '.join(sorted(set(left)))}")
    html = re.sub(r'src="(fig/[^"]+)"', inline, html)
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
