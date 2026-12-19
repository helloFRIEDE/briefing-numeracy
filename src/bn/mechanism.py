"""Why are RAW briefings wrong? Lookup versus arithmetic.

In RAW the model often states the base price it used ("相較 21 個交易日前的 191.59")
and the return it derived from it. For each such (lag, quoted base, stated return):

  lookup    is the quoted base the true close `lag` trading days before the last one?
  offset    if not, how many positions away is the nearest identical close (if any)?
  arithmetic does the stated return equal latest / quoted base - 1, at its written precision?

The latest price the model used is checked the same way when it is quoted.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from etfwatch.symbols import display_code

from .portfolios import PortfolioCase

LAGS = {"5": 5, "21": 21, "63": 63}
# "21 個交易日前的 191.59", "21 日前為 210.31", "5 日前 25.90", "對比 63 日前 675.84"
BASE = re.compile(r"(5|21|63)\s*(?:個)?(?:交易)?日前\s*(?:的|為|約為|約|價格約|價格為|價格)?\s*(?:約)?\s*([\d,]+\.\d+)")
RET = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*%")
LATEST = re.compile(r"最新(?:收盤價|收盤|價格|價|股價)?\s*(?:為|約為|約|是|：|:)?\s*(?:約)?\s*([\d,]+\.\d+)")


def latest_quotes(cases: dict[str, PortfolioCase], records: list[dict]) -> list[dict]:
    """Every "最新價 X" quoted in RAW briefings, against the true last close."""
    out = []
    for rec in records:
        if rec["condition"] != "raw":
            continue
        case = cases[rec["case_id"]]
        codes = {display_code(h["symbol"]): h["symbol"] for h in case.holdings}
        tick = re.compile("|".join(re.escape(c) for c in sorted(codes, key=len, reverse=True)))
        current = None
        for line in rec["text"].splitlines():
            names = tick.findall(line)
            if names and (line.lstrip().startswith("#") or line.lstrip().startswith(("- **", "**")) or len(set(names)) == 1):
                current = names[0]
            if current is None:
                continue
            closes = case.closes[codes[current]]
            for m in LATEST.finditer(line):
                q = _num(m.group(1))
                if abs(q - closes[-1]) < 0.005:
                    pos = 0
                else:
                    hits = [len(closes) - 1 - i for i, c in enumerate(closes) if abs(c - q) < 0.005]
                    pos = min(hits) if hits else None
                out.append({"key": rec["key"], "code": current, "quoted": q, "true": closes[-1], "ok": pos == 0, "pos_from_end": pos})
    return out


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def analyse(cases: dict[str, PortfolioCase], records: list[dict]) -> list[dict]:
    rows = []
    for rec in records:
        if rec["condition"] != "raw":
            continue
        case = cases[rec["case_id"]]
        codes = {display_code(h["symbol"]): h["symbol"] for h in case.holdings}
        tick = re.compile("|".join(re.escape(c) for c in sorted(codes, key=len, reverse=True)))
        current = None
        for line in rec["text"].splitlines():
            names = tick.findall(line)
            if names and (line.lstrip().startswith("#") or line.lstrip().startswith(("- **", "**")) or len(set(names)) == 1):
                current = names[0]
            if current is None:
                continue
            closes = case.closes[codes[current]]
            latest = closes[-1]
            for m in BASE.finditer(line):
                lag, quoted = LAGS[m.group(1)], _num(m.group(2))
                true_base = closes[-1 - lag]
                tail = line[m.end(): m.end() + 60]
                rm = RET.search(tail)
                stated = float(rm.group(1)) if rm else None
                decimals = len(rm.group(1).split(".")[1]) if rm and "." in rm.group(1) else 0
                lookup_ok = abs(quoted - true_base) < 0.005
                offset = None
                if not lookup_ok:
                    hits = [len(closes) - 1 - i for i, c in enumerate(closes) if abs(c - quoted) < 0.005]
                    offset = min(hits, key=lambda k: abs(k - lag)) - lag if hits else None
                arith_ok = None
                if stated is not None:
                    implied = (latest / quoted - 1) * 100
                    arith_ok = abs(abs(stated) - abs(implied)) <= 0.5 * 10 ** -decimals + 0.01
                true_ret = (latest / true_base - 1) * 100
                rows.append({
                    "key": rec["key"], "code": current, "lag": lag, "quoted_base": quoted, "true_base": true_base,
                    "lookup_ok": lookup_ok, "offset": offset, "in_series": lookup_ok or offset is not None,
                    "stated_return": stated, "arith_ok": arith_ok, "true_return": round(true_ret, 3),
                    "return_ok": None if stated is None else abs(abs(stated) - abs(true_ret)) <= 0.5 * 10 ** -decimals + 0.01,
                    "line": line.strip()[:200],
                })
    return rows


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    look_bad = [r for r in rows if not r["lookup_ok"]]
    with_ret = [r for r in rows if r["stated_return"] is not None]
    wrong_ret = [r for r in with_ret if not r["return_ok"]]
    return {
        "n_quoted_bases": n,
        "lookup_error_rate": len(look_bad) / n if n else 0.0,
        "lookup_errors_in_series": sum(r["in_series"] for r in look_bad),
        "lookup_errors_not_in_series": sum(not r["in_series"] for r in look_bad),
        "offsets": sorted(r["offset"] for r in look_bad if r["offset"] is not None),
        "n_with_return": len(with_ret),
        "n_wrong_return": len(wrong_ret),
        # of the wrong returns: caused by a wrong base (lookup), or by arithmetic on a right base
        "wrong_return_lookup": sum(not r["lookup_ok"] for r in wrong_ret),
        "wrong_return_arith_only": sum(r["lookup_ok"] and not r["arith_ok"] for r in wrong_ret),
        "arith_ok_rate": sum(bool(r["arith_ok"]) for r in with_ret) / len(with_ret) if with_ret else 0.0,
        # one-week lookups that quoted the previous day's close (position 1 from the end)
        "lag5_n": sum(r["lag"] == 5 for r in rows),
        "lag5_ok": sum(r["lag"] == 5 and r["lookup_ok"] for r in rows),
        "lag5_prev_close": sum(r["lag"] == 5 and r["offset"] == -4 for r in rows),
    }


def write(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
