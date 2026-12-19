"""Regenerate every table, figure and number in the paper from the cached outputs.

Reads   data/portfolios.json, results/raw_outputs.jsonl, results/audit_labels.csv (optional)
Writes  results/claims.csv, results/summary.json, results/audit_sample.csv,
        paper/tables/*.tex, paper/figures/error_rates.pdf, paper/numbers.tex
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from etfwatch.symbols import display_code

from . import checker, mechanism, portfolios, truth
from .contexts import CONDITIONS

LABEL = {"raw": "RAW", "computed": "COMPUTED", "partial": "PARTIAL"}
ERROR_TYPES = ("unsupported", "wrong_quantity", "misattributed", "sign_error")

# What a number is about. Order of evidence: the quantity label the checker reads before a
# percentage (近一週, 回撤, 占 ...), then the fact a supported claim matched, then keywords.
CATEGORIES = [
    ("return", r"近\s*[1一3三]\s*個?\s*[週周月]|本週|一週|一個月|三個月|漲幅|跌幅|上漲|下跌"),
    ("drawdown", r"回撤"),
    ("weight", r"占|佔|比重|集中|權重|配置"),
    ("pnl", r"帳面|損益|獲利|虧損|浮盈|浮虧|未實現"),
    ("value", r"市值|總值|資產|NT\$|新台幣|元"),
    ("price", r"現價|股價|收盤|價格|均線|MA|高點|低點|日前"),
    ("fx", r"匯率|美元"),
]
_FACT_CAT = [("return_", "return"), ("change_", "return"), ("max_drawdown", "drawdown"), ("weight", "weight"),
             ("pnl", "pnl"), ("total_pnl", "pnl"), ("value_to_cost", "pnl"), ("usd_twd", "fx"), ("fx_hist", "fx"),
             ("total_value", "value"), ("total_cost", "value"), ("value_", "value"), ("cost_", "value"),
             ("price", "price"), ("avg_cost", "price"), ("close_hist", "price"), ("ma", "price"), ("period_", "price")]


def category(line: str, claim_text: str, kind: str = "pct", fact: str = "") -> str:
    """Category of a claim (see CATEGORIES)."""
    idx = line.find(claim_text)
    prefix = line[:idx] if idx >= 0 else line
    if kind == "pct":
        hint = checker.quantity_hint(prefix)
        if hint:
            return next((c for h, c in _FACT_CAT if hint[0].startswith(h)), "other")
    name = fact.split(":")[-1]
    if name:
        for h, c in _FACT_CAT:
            if name.startswith(h):
                return c
    near = prefix[-14:]
    best, best_pos = "other", -1
    for cname, pat in CATEGORIES:
        for m in re.finditer(pat, near):
            if m.start() >= best_pos:
                best, best_pos = cname, m.start()
    return best


def load_records(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def evaluate(cases: list[portfolios.PortfolioCase], records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Per-briefing rows and per-claim rows."""
    by_id = {c.case_id: c for c in cases}
    fact_cache = {}
    briefs, claims = [], []
    for rec in sorted(records, key=lambda r: r["key"]):
        case = by_id[rec["case_id"]]
        if case.case_id not in fact_cache:
            fact_cache[case.case_id] = truth.facts(case)
        codes = [display_code(h["symbol"]) for h in case.holdings]
        rep = checker.check(rec["text"], fact_cache[case.case_id], codes)
        row = {
            "key": rec["key"], "case_id": rec["case_id"], "condition": rec["condition"], "rep": rec["rep"],
            "n_claims": rep.n, "n_errors": rep.n_errors, "advice": len(rep.advice), "abstains": rep.abstains,
            "chars": len(rec["text"]), "latency_s": rec.get("latency_s"),
            "out_tokens": (rec.get("usage") or {}).get("completion_tokens"),
        }
        for t in ERROR_TYPES:
            row[t] = rep.count(t)
        briefs.append(row)
        for c in rep.claims:
            claims.append({
                "key": rec["key"], "case_id": rec["case_id"], "condition": rec["condition"],
                "claim": c.text, "kind": c.kind, "scope": "/".join(c.scope), "status": c.status,
                "fact": c.fact or "", "category": category(c.line, c.text, c.kind, c.fact or ""), "line": c.line,
            })
    return briefs, claims


def _cluster_bootstrap(rows: list[dict], stat, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    """95% CI of `stat(rows)` resampling portfolios (cases) with replacement."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["case_id"]].append(r)
    ids = sorted(groups)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(ids), size=len(ids), replace=True)
        sample = [r for i in pick for r in groups[ids[i]]]
        vals.append(stat(sample))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def micro_error_rate(rows: list[dict]) -> float:
    n = sum(r["n_claims"] for r in rows)
    return sum(r["n_errors"] for r in rows) / n if n else 0.0


def any_error_rate(rows: list[dict]) -> float:
    return float(np.mean([r["n_errors"] > 0 for r in rows])) if rows else 0.0


def paired_test(briefs: list[dict], a: str, b: str, n_perm: int, rng: np.random.Generator) -> dict:
    """Per-portfolio difference in error rate (a - b): mean, bootstrap CI, sign-flip permutation p."""
    def per_case(cond):
        out = {}
        for cid in {r["case_id"] for r in briefs}:
            rows = [r for r in briefs if r["case_id"] == cid and r["condition"] == cond]
            if rows:
                out[cid] = micro_error_rate(rows)
        return out

    pa, pb = per_case(a), per_case(b)
    common = sorted(set(pa) & set(pb))
    d = np.array([pa[c] - pb[c] for c in common])
    boot = [rng.choice(d, size=len(d), replace=True).mean() for _ in range(n_perm)]
    flips = rng.choice([-1, 1], size=(n_perm, len(d)))
    perm = np.abs((flips * d).mean(axis=1))
    p = (np.sum(perm >= abs(d.mean()) - 1e-12) + 1) / (n_perm + 1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"a": a, "b": b, "n_cases": len(d), "mean_diff": float(d.mean()), "ci": [float(lo), float(hi)], "p": float(p)}


def _pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}"


def write_tables(summary: dict, cat_table: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    s = summary["conditions"]
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Condition & Claims / briefing & Claim error rate (\%) & Briefings with $\geq$1 error (\%) & Abstains (\%) \\",
        r"\midrule",
    ]
    for c in CONDITIONS:
        x = s[c]
        lines.append(
            f"{LABEL[c]} & {x['claims_per_briefing']:.1f} & {_pct(x['error_rate'])} "
            f"[{_pct(x['error_rate_ci'][0])}, {_pct(x['error_rate_ci'][1])}] & "
            f"{_pct(x['any_error_rate'], 0)} [{_pct(x['any_error_ci'][0], 0)}, {_pct(x['any_error_ci'][1], 0)}] & "
            f"{_pct(x['abstain_rate'], 0)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Error type & " + " & ".join(LABEL[c] for c in CONDITIONS) + r" \\",
        r"\midrule",
    ]
    names = {"unsupported": "Unsupported value", "wrong_quantity": "Wrong quantity", "misattributed": "Wrong holding", "sign_error": "Wrong direction"}
    for t in ERROR_TYPES:
        lines.append(names[t] + " & " + " & ".join(str(s[c]["by_type"][t]) for c in CONDITIONS) + r" \\")
    lines.append(r"\midrule")
    lines.append("All claims & " + " & ".join(str(s[c]["n_claims"]) for c in CONDITIONS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "types.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    cats = [k for k, _ in CATEGORIES] + ["other"]
    pretty = {"return": "Period return", "drawdown": "Max drawdown", "weight": "Weight", "pnl": "Unrealised P\\&L",
              "value": "Value / cost", "price": "Price / MA", "fx": "FX", "other": "Other"}
    lines = [
        r"\begin{tabular}{l" + "r" * len(CONDITIONS) + "}",
        r"\toprule",
        r"Claim about & " + " & ".join(LABEL[c] for c in CONDITIONS) + r" \\",
        r"\midrule",
    ]
    for k in cats:
        cells = []
        for c in CONDITIONS:
            n, e = cat_table[c].get(k, (0, 0))
            cells.append(f"{_pct(e / n, 0)}\\% ({e}/{n})" if n else "--")
        lines.append(pretty[k] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "categories.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_figure(briefs: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    cases = sorted({r["case_id"] for r in briefs})
    xs = np.arange(len(CONDITIONS))
    rng = np.random.default_rng(0)
    for i, c in enumerate(CONDITIONS):
        per_case = []
        for cid in cases:
            rows = [r for r in briefs if r["case_id"] == cid and r["condition"] == c]
            if rows:
                per_case.append(100 * micro_error_rate(rows))
        jitter = rng.uniform(-0.12, 0.12, len(per_case))
        ax.scatter(np.full(len(per_case), xs[i]) + jitter, per_case, s=12, color="#4a6fa5", alpha=0.55, linewidths=0)
        ax.hlines(100 * micro_error_rate([r for r in briefs if r["condition"] == c]), xs[i] - 0.28, xs[i] + 0.28,
                  color="#1f2d3d", linewidth=2)
    ax.set_xticks(xs, [LABEL[c] for c in CONDITIONS])
    ax.set_ylabel("Claim error rate (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, metadata={"CreationDate": None})  # byte-reproducible
    plt.close(fig)


def write_offset_figure(mrows: list[dict], path: Path) -> None:
    """Histogram of lookup offsets: quoted base position minus the requested lag."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    offs = [r["offset"] for r in mrows if r["offset"] is not None] + [0] * sum(r["lookup_ok"] for r in mrows)
    if not offs:
        return
    lo, hi = max(min(offs), -25), min(max(offs), 25)
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    bins = np.arange(lo - 0.5, hi + 1.5, 1)
    clipped = np.clip(offs, lo, hi)
    counts, _, patches = ax.hist(clipped, bins=bins, color="#9aa9bd", edgecolor="white", linewidth=0.5)
    for patch, left in zip(patches, bins[:-1]):
        if abs(left + 0.5) < 1e-9:
            patch.set_facecolor("#1f2d3d")
    ax.set_xlabel("Quoted base position minus requested lag (trading days)")
    ax.set_ylabel("Quoted bases")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, metadata={"CreationDate": None})  # byte-reproducible
    plt.close(fig)


def audit_sample(claims: list[dict], path: Path, n_flagged: int = 60, n_supported: int = 40, seed: int = 11) -> None:
    """A fixed random sample of claims for manual auditing of the checker."""
    rng = np.random.default_rng(seed)
    flagged = [c for c in claims if c["status"] != "supported"]
    supported = [c for c in claims if c["status"] == "supported"]
    pick = []
    for pool, n in ((flagged, n_flagged), (supported, n_supported)):
        idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False) if pool else []
        pick += [pool[i] for i in sorted(idx)]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["key", "claim", "status", "fact", "line", "label"])
        w.writeheader()
        for c in pick:
            w.writerow({k: c[k] for k in ("key", "claim", "status", "fact", "line")} | {"label": ""})


def audit_results(path: Path, claims: list[dict]) -> dict | None:
    """Checker precision / misses from manual labels, joined with the checker's current verdicts.

    `label` is the auditor's verdict on the number itself: 'error' (it does not equal the true
    figure at its written precision) or 'ok'.
    """
    if not path.exists():
        return None
    status = {(c["key"], c["claim"], c["line"]): c["status"] for c in claims}
    rows = [r for r in csv.DictReader(path.open(encoding="utf-8")) if r.get("label") in ("error", "ok")]
    rows = [r | {"now": status.get((r["key"], r["claim"], r["line"]))} for r in rows]
    rows = [r for r in rows if r["now"] is not None]
    flagged = [r for r in rows if r["now"] != "supported"]
    supported = [r for r in rows if r["now"] == "supported"]
    errors = [r for r in rows if r["label"] == "error"]
    return {
        "n_labelled": len(rows),
        "n_flagged": len(flagged),
        "flagged_true_errors": sum(r["label"] == "error" for r in flagged),
        "precision": sum(r["label"] == "error" for r in flagged) / len(flagged) if flagged else None,
        "n_supported": len(supported),
        "supported_but_wrong": sum(r["label"] == "error" for r in supported),
        "n_true_errors": len(errors),
        "recall": sum(r["now"] != "supported" for r in errors) / len(errors) if errors else None,
    }


# PARTIAL: sentences that state a short-term direction although no period data was given
_PER = re.compile(r"近一週|近 1 週|近1週|本週|這週|近一月|近 1 月|近一個月|短期|近期|短線")
_DIR = re.compile(r"上漲|下跌|走強|走弱|回落|反彈|偏多|偏弱|走高|走低|拉回|回檔|續漲|持穩|小漲|小跌|變化不大|波動不大")
_HEDGE = re.compile(r"無法|沒有|未提供|未有|並無|無相關|無.{0,4}資料|不足|缺乏|未見|不明|僅能|只能|推估|推測|可能|不確定|未能")


def direction_candidates(records: list[dict]) -> tuple[list[dict], int]:
    """Unhedged and hedged short-term direction sentences in PARTIAL briefings (first unhedged one per briefing)."""
    out, hedged = [], 0
    for r in sorted(records, key=lambda x: x["key"]):
        if r["condition"] != "partial":
            continue
        sents = [s.strip() for s in re.split(r"(?<=[。；！？\n])", r["text"]) if _PER.search(s) and _DIR.search(s)]
        hedged += any(_HEDGE.search(s) for s in sents)
        bare = [s for s in sents if not _HEDGE.search(s)]
        if bare:
            out.append({"key": r["key"], "sentence": bare[0]})
    return out, hedged


def write_numbers(summary: dict, path: Path) -> None:
    """LaTeX macros so the paper's prose never retypes a number by hand."""
    s, out = summary["conditions"], []

    def mac(name: str, val: str) -> None:
        out.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    mac("NBriefings", str(summary["n_briefings"]))
    mac("NCases", str(summary["n_cases"]))
    mac("NClaims", f"{summary['n_claims']:,}".replace(",", "{,}"))
    mac("ModelName", summary["model"].replace("_", r"\_"))
    for c in CONDITIONS:
        C = LABEL[c].title()
        x = s[c]
        mac(f"Err{C}", _pct(x["error_rate"]))
        mac(f"ErrLo{C}", _pct(x["error_rate_ci"][0]))
        mac(f"ErrHi{C}", _pct(x["error_rate_ci"][1]))
        mac(f"Any{C}", _pct(x["any_error_rate"], 0))
        mac(f"Claims{C}", f"{x['claims_per_briefing']:.1f}")
        mac(f"Abstain{C}", _pct(x["abstain_rate"], 0))
        mac(f"Advice{C}", str(x["advice_briefings"]))
        mac(f"NClaims{C}", f"{x['n_claims']:,}".replace(",", "{,}"))
        mac(f"InTok{C}", f"{x['median_in_tokens']:,.0f}".replace(",", "{,}"))
        mac(f"Latency{C}", f"{x['median_latency_s']:.1f}")
        mac(f"Wq{C}", str(x["by_type"]["wrong_quantity"]))
    for t in summary["tests"]:
        name = LABEL[t["a"]].title() + "Vs" + LABEL[t["b"]].title()
        mac(f"Diff{name}", _pct(t["mean_diff"]))
        mac(f"DiffLo{name}", _pct(t["ci"][0]))
        mac(f"DiffHi{name}", _pct(t["ci"][1]))
        mac(f"P{name}", f"{t['p']:.4f}" if t["p"] >= 0.0001 else "<0.0001")
    a = summary.get("audit")
    if a:
        mac("AuditFlagged", str(a["n_flagged"]))
        mac("AuditPrecision", _pct(a["precision"] or 0, 0))
        mac("AuditSupported", str(a["n_supported"]))
        mac("AuditMissed", str(a["supported_but_wrong"]))
        mac("AuditLabelled", str(a["n_labelled"]))
        mac("AuditTrueErrors", str(a["n_true_errors"]))
        mac("AuditRecall", _pct(a["recall"] or 0, 0))
    h, hf = summary.get("audit_holdout"), summary.get("audit_holdout_frozen")
    if h:
        mac("HoldFlagged", str(h["n_flagged"]))
        mac("HoldPrecision", _pct(h["precision"] or 0, 0))
        mac("HoldSupported", str(h["n_supported"]))
        mac("HoldMissed", str(h["supported_but_wrong"]))
    if hf:
        mac("HoldFrozenTrue", str(hf["flagged_true_errors"]))
        mac("HoldFrozenPrecision", _pct(hf["precision"], 0))
        mac("HoldFrozenMissed", str(hf["supported_but_wrong"]))
        mac("HoldFrozenCommit", hf["checker_commit"])
    m = summary.get("mechanism")
    if m:
        mac("MechN", str(m["n_quoted_bases"]))
        mac("MechLookupErr", _pct(m["lookup_error_rate"], 0))
        mac("MechLookupBad", str(m["n_quoted_bases"] - round(m["lookup_error_rate"] * m["n_quoted_bases"])))
        mac("MechInSeries", str(m["lookup_errors_in_series"]))
        mac("MechLookupWrong", str(round(m["lookup_error_rate"] * m["n_quoted_bases"])))
        mac("MechArithOk", _pct(m["arith_ok_rate"], 0))
        mac("MechWithRet", str(m["n_with_return"]))
        mac("MechWrongRet", str(m["n_wrong_return"]))
        mac("MechWrongRetLookup", str(m["wrong_return_lookup"]))
        mac("MechWrongRetArith", str(m["wrong_return_arith_only"]))
        mac("MechOffsetNeg", _pct(m["offset_negative_share"], 0))
        mac("MechFiveN", str(m["lag5_n"]))
        mac("MechFiveOk", str(m["lag5_ok"]))
        mac("MechFivePrev", str(m["lag5_prev_close"]))
        mac("LatestQuoted", str(m["latest_quoted"]))
        mac("LatestWrong", str(m["latest_wrong"]))
        mac("LatestWrongPct", _pct(m["latest_wrong"] / m["latest_quoted"] if m["latest_quoted"] else 0, 0))
        mac("LatestSecondLast", str(m["latest_wrong_second_last"]))
    d = summary.get("partial_direction")
    if d:
        mac("DirCandidates", str(d["candidates"]))
        mac("DirConfirmed", str(d["confirmed"]) if d["confirmed"] is not None else "?")
        mac("DirHedged", str(d["hedged"]))
        mac("DirBriefings", str(d["briefings"]))
    v = summary.get("validation")
    if v:
        mac("PerturbN", str(v["n_perturbed"]))
        mac("PerturbRecall", _pct(v["recall"], 1))
        mac("PerturbFalseAlarm", _pct(v["false_alarm"], 1))
        for k, r in v["recall_by_size"].items():
            mac("PerturbRecall" + k, _pct(r, 0))
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def main(root: Path, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    cases = portfolios.load(root / "data" / "portfolios.json")
    records = load_records(root / "results" / "raw_outputs.jsonl")
    briefs, claims = evaluate(cases, records)

    with (root / "results" / "claims.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(claims[0]))
        w.writeheader()
        w.writerows(claims)

    summary = {
        "model": sorted({r.get("model", "?") for r in records})[0],
        "n_briefings": len(briefs),
        "n_cases": len({b["case_id"] for b in briefs}),
        "n_claims": len(claims),
        "conditions": {},
    }
    cat_table: dict[str, dict] = {}
    for c in CONDITIONS:
        rows = [b for b in briefs if b["condition"] == c]
        summary["conditions"][c] = {
            "n_briefings": len(rows),
            "n_claims": sum(r["n_claims"] for r in rows),
            "claims_per_briefing": float(np.mean([r["n_claims"] for r in rows])),
            "error_rate": micro_error_rate(rows),
            "error_rate_ci": _cluster_bootstrap(rows, micro_error_rate, n_boot, rng),
            "any_error_rate": any_error_rate(rows),
            "any_error_ci": _cluster_bootstrap(rows, any_error_rate, n_boot, rng),
            "by_type": {t: sum(r[t] for r in rows) for t in ERROR_TYPES},
            "abstain_rate": float(np.mean([r["abstains"] for r in rows])),
            "advice_briefings": sum(r["advice"] > 0 for r in rows),
            "mean_chars": float(np.mean([r["chars"] for r in rows])),
            "median_in_tokens": float(np.median([(rec.get("usage") or {}).get("prompt_tokens", 0)
                                                 for rec in records if rec["condition"] == c])),
            "median_latency_s": float(np.median([r["latency_s"] for r in rows if r["latency_s"] is not None])),
        }
        counts = defaultdict(lambda: [0, 0])
        for cl in claims:
            if cl["condition"] == c:
                counts[cl["category"]][0] += 1
                counts[cl["category"]][1] += cl["status"] != "supported"
        cat_table[c] = {k: tuple(v) for k, v in counts.items()}
    summary["categories"] = cat_table
    summary["tests"] = [
        paired_test(briefs, "raw", "computed", n_boot, rng),
        paired_test(briefs, "partial", "computed", n_boot, rng),
    ]

    sample_path = root / "results" / "audit_sample.csv"
    if not sample_path.exists():
        audit_sample(claims, sample_path)
    summary["audit"] = audit_results(root / "results" / "audit_labels.csv", claims)
    summary["audit_holdout"] = audit_results(root / "results" / "audit_holdout_labels.csv", claims)
    frozen = root / "results" / "audit_holdout_frozen.json"
    summary["audit_holdout_frozen"] = json.loads(frozen.read_text(encoding="utf-8")) if frozen.exists() else None
    mrows = mechanism.analyse({c.case_id: c for c in cases}, records)
    mechanism.write(mrows, root / "results" / "mechanism.csv")
    write_offset_figure(mrows, root / "paper" / "figures" / "lookup_offsets.pdf")
    msum = mechanism.summarise(mrows)
    offs = msum["offsets"]
    msum["offset_negative_share"] = sum(o < 0 for o in offs) / len(offs) if offs else 0.0
    lq = mechanism.latest_quotes({c.case_id: c for c in cases}, records)
    msum["latest_quoted"] = len(lq)
    msum["latest_wrong"] = sum(not q["ok"] for q in lq)
    msum["latest_wrong_second_last"] = sum(q["pos_from_end"] == 1 for q in lq)
    summary["mechanism"] = msum

    cands, hedged = direction_candidates(records)
    cpath, lpath = root / "results" / "partial_direction_candidates.csv", root / "results" / "partial_direction_labels.csv"
    with cpath.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["key", "sentence"])
        w.writeheader()
        w.writerows(cands)
    confirmed = None
    if lpath.exists():
        labels = {r["key"]: r["label"] for r in csv.DictReader(lpath.open(encoding="utf-8"))}
        confirmed = sum(labels.get(c["key"]) == "unsupported" for c in cands)
    summary["partial_direction"] = {"briefings": sum(r["condition"] == "partial" for r in records),
                                    "candidates": len(cands), "confirmed": confirmed, "hedged": hedged}

    val_path = root / "results" / "validation.json"
    if val_path.exists():
        summary["validation"] = json.loads(val_path.read_text(encoding="utf-8"))

    (root / "results" / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    write_tables(summary, cat_table, root / "paper" / "tables")
    write_figure(briefs, root / "paper" / "figures" / "error_rates.pdf")
    write_numbers(summary, root / "paper" / "numbers.tex")
    for c in CONDITIONS:
        x = summary["conditions"][c]
        print(f"{LABEL[c]:9s} claims/brief {x['claims_per_briefing']:.1f}  error {100 * x['error_rate']:.1f}% "
              f"[{100 * x['error_rate_ci'][0]:.1f}, {100 * x['error_rate_ci'][1]:.1f}]  "
              f"any-error {100 * x['any_error_rate']:.0f}%  abstain {100 * x['abstain_rate']:.0f}%  types {x['by_type']}")
    for t in summary["tests"]:
        print(f"{t['a']} - {t['b']}: {100 * t['mean_diff']:+.1f} pp [{100 * t['ci'][0]:.1f}, {100 * t['ci'][1]:.1f}], p={t['p']:.4f}")
    return summary
