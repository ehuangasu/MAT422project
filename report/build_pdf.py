"""Build report/final-report.html (and a PDF, if a Chromium browser is found).

    pip install markdown
    python report/build_pdf.py

The Markdown file is the source of truth. Math is typeset by MathJax, which
the HTML page loads from a CDN, so an internet connection is needed when the
PDF is printed.
"""
import html
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
SRC = HERE / "final-report.md"
HTML = HERE / "final-report.html"
PDF = HERE / "final-report.pdf"

CSS = """
@page { size: Letter; margin: 1in; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 11pt; line-height: 1.25;
       max-width: 6.5in; margin: 0 auto; color: #111; }
h1 { font-size: 18pt; line-height: 1.2; margin: 0 0 8pt; }
h2 { font-size: 14pt; margin: 18pt 0 6pt; }
h3 { font-size: 12pt; margin: 14pt 0 4pt; }
h4 { font-size: 11pt; margin: 10pt 0 3pt; font-style: italic; }
p { margin: 0 0 7pt; text-align: justify; }
table { border-collapse: collapse; margin: 6pt 0 10pt; font-size: 9pt; width: 100%; }
th, td { border: 1px solid #999; padding: 2pt 4pt; vertical-align: top; }
th { background: #eee; }
img { max-width: 100%; display: block; margin: 6pt auto 2pt; }
pre { background: #f5f5f5; padding: 6pt; font-size: 8.5pt; white-space: pre-wrap; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 9pt; }
hr { border: 0; border-top: 1px solid #bbb; margin: 12pt 0; }
h2, h3, h4 { break-after: avoid; }
table, img, pre { break-inside: avoid; }
ul { margin: 0 0 7pt 18pt; padding: 0; }
"""

MATHJAX = """
<script>
window.MathJax = { tex: { inlineMath: [['\\\\(', '\\\\)']], displayMath: [['\\\\[', '\\\\]']] },
                   startup: { typeset: true } };
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>
"""


def main():
    text = SRC.read_text(encoding="utf-8")
    stash = []

    def keep(tex, display):
        stash.append((tex.strip(), display))
        return f"@@MATH{len(stash) - 1}@@"

    text = re.sub(r"```math\n(.*?)\n```", lambda m: "\n\n" + keep(m.group(1), True) + "\n\n", text, flags=re.S)
    parts = re.split(r"(```.*?```)", text, flags=re.S)  # leave other code fences alone
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"\$([^$\n]+)\$", lambda m: keep(m.group(1), False), parts[i])
    body = markdown.markdown("".join(parts), extensions=["tables", "fenced_code", "sane_lists"])

    def restore(m):
        tex, display = stash[int(m.group(1))]
        tex = html.escape(tex, quote=False)
        return f"\\[{tex}\\]" if display else f"\\({tex}\\)"

    body = re.sub(r"@@MATH(\d+)@@", restore, body)
    HTML.write_text(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<title>How Much Does Zero-Handling Matter?</title>"
        f"<style>{CSS}</style>{MATHJAX}</head><body>{body}</body></html>",
        encoding="utf-8",
    )
    print(f"wrote {HTML.name} ({len(stash)} formulas)")

    candidates = [
        shutil.which("msedge"), shutil.which("chrome"), shutil.which("chromium"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    browser = next((c for c in candidates if c and Path(c).exists()), None)
    if not browser:
        print("no Chromium browser found; open the HTML file and print it to PDF")
        return
    # A separate profile directory is required: without it a headless launch
    # hands off to any browser window that is already open and prints nothing.
    profile = tempfile.mkdtemp(prefix="report-pdf-")
    PDF.unlink(missing_ok=True)
    cmd = [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
           f"--user-data-dir={profile}", "--virtual-time-budget=30000",
           f"--print-to-pdf={PDF}", HTML.as_uri()]
    subprocess.run(cmd, check=False, capture_output=True, timeout=180)
    # The launcher can return before the page has been printed, so wait for
    # the file to appear and stop growing before cleaning up.
    last = -1
    for _ in range(120):
        size = PDF.stat().st_size if PDF.exists() else -1
        if size > 0 and size == last:
            break
        last = size
        time.sleep(1)
    shutil.rmtree(profile, ignore_errors=True)
    if PDF.exists():
        print(f"wrote {PDF.name} ({PDF.stat().st_size / 1024:.0f} KB)")
    else:
        print("PDF was not produced; open the HTML file and print it to PDF")
        sys.exit(1)


if __name__ == "__main__":
    main()
