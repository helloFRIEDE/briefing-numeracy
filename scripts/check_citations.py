"""Citation check: every \\cite key exists in refs.bib, every bib entry is cited,
and every entry has a venue/year plus a DOI, URL or arXiv id to verify it by."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "paper"


def main() -> int:
    tex = (ROOT / "main.tex").read_text(encoding="utf-8")
    bib = (ROOT / "refs.bib").read_text(encoding="utf-8")
    cited = {k.strip() for group in re.findall(r"\\cite[pt]?\{([^}]*)\}", tex) for k in group.split(",")}
    entries = dict(re.findall(r"@\w+\{([^,]+),(.*?)\n\}", bib, re.S))
    problems = []
    problems += [f"cited but not in refs.bib: {k}" for k in sorted(cited - set(entries))]
    problems += [f"in refs.bib but never cited: {k}" for k in sorted(set(entries) - cited)]
    for k, body in entries.items():
        if not re.search(r"\byear\s*=", body):
            problems.append(f"{k}: no year")
        if not re.search(r"\b(booktitle|journal|howpublished)\s*=", body):
            problems.append(f"{k}: no venue")
        if not re.search(r"\b(doi|url|howpublished)\s*=|arXiv:\d|pages\s*=", body):
            problems.append(f"{k}: nothing to verify it by (doi / url / arXiv id / pages)")
    for p in problems:
        print(p)
    print(f"{len(cited)} cited keys, {len(entries)} bib entries, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
