---
name: paper-results-audit
description: Audit the briefing-numeracy paper for numbers that are typed by hand instead of generated from the data, and check that each claim in the results prose agrees with results/summary.json. Use before submitting or after editing paper/main.tex.
---

# Results audit

## Steps

1. Run `python scripts/audit_paper_numbers.py`. It lists every digit in `paper/main.tex` outside a generated macro, a citation or a reference. Each hit must be either
   - replaced by a macro from `paper/numbers.tex` (add the macro in `src/bn/analyze.py::write_numbers`, then rerun `python -m bn.cli analyze`), or
   - a design constant (126 trading days, 2,000 bootstrap resamples, ...), which goes on the script's allow-list with a comment.
2. Read the Results and Discussion prose against `results/summary.json`. For every comparative word ("halves", "most", "rarely", "significant"), check it holds for the numbers and confidence intervals, and that a "significant" claim has a paired-test p-value below 0.05 in `summary.json["tests"]`.
3. Report: the hand-typed numbers found, any sentence the data does not support (quote it, give the number that contradicts it), and the fix.
