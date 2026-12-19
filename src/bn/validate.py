"""Checker validation by error injection.

Take real briefings, pick numbers the checker marked as supported, replace each
with a wrong value of a known size, and see whether the checker now flags it.
This measures recall on errors with a known ground truth; manual auditing of a
sample (analyze.audit_sample) measures precision.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from etfwatch.symbols import display_code

from . import checker, portfolios, truth
from .analyze import load_records

SIZES = {"Small": (0.05, 0.15), "Medium": (0.15, 0.5), "Large": (0.5, 1.5)}


def _format_like(original: str, value: float) -> str:
    """Write `value` with the same sign style, thousands separators and decimals as `original`."""
    s = original.strip()
    sign = s[0] if s[0] in "+-" else ""
    body = s.lstrip("+-")
    decimals = len(body.split(".")[1]) if "." in body else 0
    text = f"{abs(value):,.{decimals}f}" if "," in body else f"{abs(value):.{decimals}f}"
    if sign == "+" or (sign == "-" and value >= 0):
        return ("+" if value >= 0 else "-") + text
    return ("-" + text) if value < 0 else text


def perturb_value(rng: np.random.Generator, value: float, size: str) -> float:
    lo, hi = SIZES[size]
    factor = 1 + rng.uniform(lo, hi) * rng.choice([-1, 1])
    return value * factor


def main(root: Path, seed: int = 7, per_briefing: int = 2) -> dict:
    rng = np.random.default_rng(seed)
    cases = {c.case_id: c for c in portfolios.load(root / "data" / "portfolios.json")}
    records = [r for r in load_records(root / "results" / "raw_outputs.jsonl") if r["condition"] == "computed"]
    fact_cache: dict[str, list] = {}
    n = detected = 0
    by_size = {k: [0, 0] for k in SIZES}
    untouched = untouched_changed = 0
    for rec in sorted(records, key=lambda r: r["key"]):
        case = cases[rec["case_id"]]
        facts = fact_cache.setdefault(case.case_id, truth.facts(case))
        codes = [display_code(h["symbol"]) for h in case.holdings]
        base = checker.check(rec["text"], facts, codes)
        ok = [i for i, c in enumerate(base.claims) if c.status == "supported" and abs(c.value) >= 0.1]
        if not ok:
            continue
        for i in rng.choice(ok, size=min(per_briefing, len(ok)), replace=False):
            claim = base.claims[int(i)]
            size = str(rng.choice(list(SIZES)))
            shown = float(claim.text.replace(",", "").lstrip("+"))
            new_text = _format_like(claim.text, perturb_value(rng, shown, size))
            if new_text == claim.text:
                continue
            new_line = claim.line.replace(claim.text, new_text, 1)
            text = rec["text"].translate(checker._FULLWIDTH).replace(claim.line, new_line, 1)
            after = checker.check(text, facts, codes)
            hits = [c for c in after.claims if c.line == new_line.strip() and c.text == new_text]
            if not hits:
                continue
            n += 1
            by_size[size][0] += 1
            if hits[0].status != "supported":
                detected += 1
                by_size[size][1] += 1
            # every other claim should keep its label
            others_before = [c.status for c in base.claims if c.line != claim.line]
            others_after = [c.status for c in after.claims if c.line != new_line.strip()]
            untouched += len(others_before)
            untouched_changed += sum(a != b for a, b in zip(others_before, others_after))
    result = {
        "seed": seed,
        "n_perturbed": n,
        "recall": detected / n if n else 0.0,
        "recall_by_size": {k: (v[1] / v[0] if v[0] else 0.0) for k, v in by_size.items()},
        "n_by_size": {k: v[0] for k, v in by_size.items()},
        "size_ranges": {k: list(v) for k, v in SIZES.items()},
        "false_alarm": untouched_changed / untouched if untouched else 0.0,
    }
    (root / "results" / "validation.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    return result
