---
name: regenerate-results
description: Regenerate every table, figure and number in the briefing-numeracy paper from the cached model outputs and recompile the PDF. Use after changing the checker, the analysis, or the cached outputs, or when asked to reproduce the paper.
---

# Regenerate the paper's results

Everything in the paper is derived from `results/raw_outputs.jsonl` (cached LLM briefings) and `data/portfolios.json` (seeded portfolios). No API key is needed.

## Steps

1. From the repository root, with the environment from the README installed:
   ```bash
   python -m bn.cli validate     # error-injection test -> results/validation.json
   python -m bn.cli analyze      # tables, figure, paper/numbers.tex, results/summary.json
   ```
   Run `validate` before `analyze`: `analyze` copies the validation numbers into `paper/numbers.tex`.
2. Compile: `cd paper && latexmk -pdf main.tex`.
3. Run `python scripts/audit_paper_numbers.py` (see the `paper-results-audit` skill) and fix any hand-typed number.
4. Report what changed: compare the printed per-condition error rates with the previous `results/summary.json` (`git diff results/summary.json`). Say which numbers moved and by how much; do not describe the paper as unchanged unless the diff is empty.

## Do not

- Re-run `python -m bn.cli run` unless asked: it calls the paid API. It only appends missing calls, so it never overwrites cached outputs.
- Edit `paper/numbers.tex`, `paper/tables/*` or `paper/figures/*` by hand; they are generated.
