"""Results audit: find numbers typed by hand in the paper's prose.

Every result in main.tex should come from a macro in numbers.tex (written by
`python -m bn.cli analyze`), so the paper cannot drift from the data. This
script lists digits in main.tex that are not inside a macro, a citation, a
reference, a LaTeX length or an allow-listed setup constant.
Exit code 1 if anything suspicious is found.
"""

import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper" / "main.tex"
# Setup constants that are design choices, not results.
ALLOW = {"126", "2", "3", "5", "20", "60", "10^4", "10^8", "95", "2{,}000", "1", "0.5", "15", "50", "150",
         "0050", "00878", "2330", "2026", "4", "0.92", "0.72", "10^{-d}", "1906", "2017", "216,000",  # worked example of the tolerance rule
         "21", "63", "100", "80", "40", "30", "191.59",  # lags, index name, examples, audit sample sizes
         "0.93", "0.40", "0.56", "50"}  # layout widths, colour mix
SKIP = re.compile(
    r"\\(?:cite[pt]?|ref|cref|Cref|label|url|href|input|includegraphics|texttt|begin|end|usepackage|documentclass)"
    r"(?:\[[^\]]*\])?\{[^}]*\}|%.*$|\$[^$]*\$|\\[a-zA-Z]+|cdb2afc|[A-Za-z]+\d+[A-Za-z0-9]*",
    re.MULTILINE,
)


def main() -> int:
    text = PAPER.read_text(encoding="utf-8")
    body = text[text.index(r"\begin{document}"):]
    found = []
    for lineno, line in enumerate(body.splitlines(), start=text[: text.index(r"\begin{document}")].count("\n") + 1):
        cleaned = SKIP.sub(" ", line)
        for m in re.finditer(r"\d[\d{},.]*(?:\\%|%)?", cleaned):
            num = m.group(0).rstrip(".,").replace("\\%", "").replace("%", "")
            if num and num not in ALLOW and not re.fullmatch(r"\d", num):
                found.append((lineno, num, line.strip()[:90]))
    for lineno, num, ctx in found:
        print(f"main.tex:{lineno}: hand-typed number {num!r}: {ctx}")
    print(f"{len(found)} hand-typed number(s) outside macros")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
