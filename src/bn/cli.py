"""Command line entry point.

  python -m bn.cli generate     # data/portfolios.json (seeded)
  python -m bn.cli run          # LLM calls -> results/raw_outputs.jsonl (needs an API key)
  python -m bn.cli analyze      # every table / figure / number in the paper (offline)
  python -m bn.cli validate     # checker validation: perturbation test (offline)
  python -m bn.cli check KEY    # show the checker's verdict on one cached briefing, e.g. "p03|raw|0"
  python -m bn.cli check --case p03 --file briefing.md   # check any text against a portfolio
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "portfolios.json"
RAW = ROOT / "results" / "raw_outputs.jsonl"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="bn")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--cases", type=int, default=30)
    g.add_argument("--seed", type=int, default=20261218)
    r = sub.add_parser("run")
    r.add_argument("--repeats", type=int, default=2)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--limit", type=int, default=None, help="only the first N cases (smoke test)")
    r.add_argument("--env", type=Path, default=None, help=".env with AZURE_OPENAI_* or OPENAI_API_KEY")
    r.add_argument("--out", type=Path, default=RAW)
    sub.add_parser("analyze")
    v = sub.add_parser("validate")
    v.add_argument("--seed", type=int, default=7)
    c = sub.add_parser("check")
    c.add_argument("key", nargs="?", help="cached briefing key, e.g. p03|raw|0")
    c.add_argument("--case", help="portfolio id, with --file")
    c.add_argument("--file", type=Path, help="briefing text to check")
    c.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    from . import portfolios

    if args.cmd == "generate":
        cases = portfolios.generate(args.cases, args.seed)
        portfolios.save(cases, DATA)
        print(f"wrote {len(cases)} cases to {DATA.relative_to(ROOT)}")
    elif args.cmd == "run":
        from .runner import azure_completer, env_file_default, run

        cases = portfolios.load(DATA)[: args.limit]
        env = args.env or env_file_default(ROOT)
        print(f"using credentials from {env or 'environment variables'}")
        run(cases, args.out, azure_completer(env), repeats=args.repeats, workers=args.workers)
    elif args.cmd == "analyze":
        from .analyze import main as analyze_main

        analyze_main(ROOT)
    elif args.cmd == "validate":
        from .validate import main as validate_main

        validate_main(ROOT, seed=args.seed)
    elif args.cmd == "check":
        _check(args, portfolios)


def _check(args, portfolios) -> None:
    import json

    from etfwatch.symbols import display_code

    from . import checker, truth
    from .analyze import load_records

    cases = {c.case_id: c for c in portfolios.load(DATA)}
    if args.key:
        rec = next((r for r in load_records(RAW) if r["key"] == args.key), None)
        if rec is None:
            raise SystemExit(f"no cached briefing {args.key!r}")
        case, text = cases[rec["case_id"]], rec["text"]
    elif args.case and args.file:
        case, text = cases[args.case], args.file.read_text(encoding="utf-8")
    else:
        raise SystemExit("give a cached KEY, or --case and --file")
    rep = checker.check(text, truth.facts(case), [display_code(h["symbol"]) for h in case.holdings])
    rows = [{"claim": c.text, "kind": c.kind, "scope": list(c.scope), "status": c.status, "fact": c.fact, "line": c.line}
            for c in rep.claims]
    if args.json:
        print(json.dumps({"claims": rows, "advice": rep.advice, "abstains": rep.abstains}, ensure_ascii=False, indent=1))
        return
    for r in rows:
        mark = "ok " if r["status"] == "supported" else "ERR"
        print(f"{mark} {r['status']:13s} {r['claim']:>12s}  {'/'.join(r['scope']) or '-':8s} {r['fact'] or ''}")
    print(f"{rep.n} claims, {rep.n_errors} not supported; advice: {rep.advice or 'none'}; abstains: {rep.abstains}")


if __name__ == "__main__":
    main()
