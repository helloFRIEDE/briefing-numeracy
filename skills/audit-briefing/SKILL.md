---
name: audit-briefing
description: Check the numbers in an LLM-written portfolio briefing against ground truth with the briefing-numeracy checker. Use when asked whether a briefing's figures are right, to explain why a claim was flagged, or to inspect a cached briefing by key (e.g. "p03|raw|0").
---

# Audit one briefing

## Steps

1. A cached briefing: `python -m bn.cli check "p03|raw|0"`.
   Any other text about one of the seeded portfolios: save it to a file and run
   `python -m bn.cli check --case p03 --file briefing.md`. Add `--json` for structured output.
2. Read the verdicts. Each numeric claim is labelled:
   - `supported`: matches a true figure of the holding(s) the sentence is about;
   - `misattributed`: the value belongs to a different holding;
   - `sign_error`: right magnitude, wrong direction word ("上漲" for a loss);
   - `unsupported`: matches no true figure.
3. For each non-supported claim, look at the `fact` column and at the portfolio's true figures
   (`python -c "from pathlib import Path; from bn import portfolios, truth; c={x.case_id:x for x in portfolios.load(Path('data/portfolios.json'))}['p03']; [print(f) for f in truth.facts(c)]"`)
   and say in one line what the briefing got wrong, e.g. "NVDA 1-week return stated +5.8%, true -2.1%".
4. If a flagged claim is actually correct (a legitimate derived figure the checker does not know, such as the difference of two returns), say so explicitly: that is a checker false positive, and it belongs in `results/audit_labels.csv` with label `ok`.

## Limits to state when relevant

The checker reads Arabic numerals only (not 一成, 三分之一), and a correct number placed in the wrong sentence about the same holding (e.g. a 1-month value called "1 week") is not detected.
