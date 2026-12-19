---
name: citation-check
description: Check the briefing-numeracy paper's references - every cited key exists, every bib entry is cited, and each entry has a venue, year and something to verify it by. Use before submitting or after adding references.
---

# Citation check

## Steps

1. Run `python scripts/check_citations.py` and fix every problem it lists.
2. For each entry, verify it against its source page (DOI, arXiv abstract page or proceedings page): title, authors in order, venue, year. Fetch the page; do not rely on memory. Correct `paper/refs.bib` where it differs.
3. For each sentence in `paper/main.tex` that cites a paper, check the cited paper actually supports the sentence (e.g. that it studies quantities in summaries if the sentence says so). Quote the sentence and say what you found.
4. Report the entries changed and any sentence whose citation does not support it.
