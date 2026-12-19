# Compute, Then Narrate? Numerical hallucination in LLM portfolio briefings

Code, data and cached model outputs for the HW3 mini-thesis. It measures how often an LLM states wrong numbers when it writes a weekly holdings briefing for [ETF Watch](https://github.com/helloFRIEDE/etf-watch) (HW2), under three inputs:

| Condition | What the model gets |
|---|---|
| `raw` | holdings + 126 daily closes per instrument; it must compute every figure |
| `computed` | ETF Watch's precomputed summary (returns, weights, drawdown, trend) |
| `partial` | the precomputed summary without returns / trend / drawdown, while the instruction still asks for them |

A deterministic checker extracts every Arabic-numeral claim from a briefing and matches it against ground truth computed from the same data.

## Reproduce the paper (offline, no API key)

All numbers, tables and the figure are regenerated from the cached outputs in `results/raw_outputs.jsonl`.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"            # installs ETF Watch pinned to commit cdb2afc

python -m bn.cli validate          # checker error-injection test -> results/validation.json
python -m bn.cli analyze           # -> paper/numbers.tex, paper/tables/, paper/figures/, results/summary.json
cd paper && latexmk -pdf main.tex  # -> paper/main.pdf
```

`pytest` runs the unit tests (no network).

## Re-run the model calls (needs Azure OpenAI or OpenAI)

```bash
python -m bn.cli generate          # data/portfolios.json (seed 20261218, 30 cases); already committed
python -m bn.cli run               # 30 cases x 3 conditions x 2 repeats = 180 calls
```

Credentials are read from `.env` in this folder, or else from `../etf-watch/.env`, with ETF Watch's variable names (`AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION=v1`, or `OPENAI_API_KEY`). `run` only makes calls missing from the cache, so it can be interrupted and resumed. Model outputs are not deterministic: a new run gives different briefings; the cached file is the one the paper reports.

## Seeds

| What | Seed |
|---|---|
| portfolios and price paths | 20261218 (`generate --seed`) |
| bootstrap and permutation tests | 0 (`analyze.main`) |
| error injection | 7 (`validate --seed`) |
| audit sample | 11 (`analyze.audit_sample`) |

## Layout

```
src/bn/portfolios.py  seeded synthetic portfolios; a PriceProvider for ETF Watch
src/bn/truth.py       ground-truth facts, computed with ETF Watch's own functions
src/bn/contexts.py    the three input conditions
src/bn/checker.py     numeric claim extraction and matching
src/bn/runner.py      resumable, cached LLM calls
src/bn/analyze.py     metrics, bootstrap CIs, paired tests, tables, figure, LaTeX macros
src/bn/validate.py    error-injection validation of the checker
data/                 portfolios.json
results/              raw_outputs.jsonl (cached briefings), claims.csv, summary.json, validation.json,
                      audit_sample.csv / audit_labels.csv (manual audit)
paper/                main.tex, refs.bib, arxiv.sty, generated tables/figures/numbers.tex
skills/               agent skills wrapping the pipeline (bonus)
scripts/              results audit and citation check used by the skills
AI_USAGE.md           how AI was used in this project
```

## Agent skills (bonus)

`skills/` packages the pipeline as four skills an agent can invoke (each is a `SKILL.md` with steps):

| Skill | What it does |
|---|---|
| `regenerate-results` | rebuild every number, table and figure from the cache and recompile the PDF |
| `audit-briefing` | run the checker on one briefing and explain each flagged number |
| `paper-results-audit` | find hand-typed numbers in the paper and prose the data does not support |
| `citation-check` | check every reference exists, is cited and is verifiable |

To use them with Claude Code, copy or symlink the folders into `.claude/skills/`.
