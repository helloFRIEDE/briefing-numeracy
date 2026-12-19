"""Command line entry point.

  python -m bn.cli generate     # data/portfolios.json (seeded)
  python -m bn.cli run          # LLM calls -> results/raw_outputs.jsonl (needs an API key)
  python -m bn.cli analyze      # every table / figure / number in the paper (offline)
  python -m bn.cli validate     # checker validation: perturbation test (offline)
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


if __name__ == "__main__":
    main()
