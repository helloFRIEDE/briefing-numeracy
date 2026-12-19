"""Collect briefings from the LLM and append them to a JSONL cache.

The cache makes the expensive step resumable (re-running skips finished
calls) and makes every number in the paper regenerable offline from
`results/raw_outputs.jsonl`, without an API key.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from .contexts import CONDITIONS, build_messages
from .portfolios import PortfolioCase

# A completion function takes (system, user) and returns
# {"text": str, "model": str, "usage": dict | None}.
Completer = Callable[[str, str], dict]


def key(case_id: str, condition: str, rep: int) -> str:
    return f"{case_id}|{condition}|{rep}"


def prompt_hash(system: str, user: str) -> str:
    return hashlib.sha256((system + "\x00" + user).encode("utf-8")).hexdigest()[:16]


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            done.add(json.loads(line)["key"])
    return done


def azure_completer(env_file: Path | None = None) -> Completer:
    """Use ETF Watch's own LLM configuration (Azure OpenAI or OpenAI) from a .env file."""
    from dotenv import load_dotenv
    from etfwatch.llm import default_llm

    if env_file is not None:
        load_dotenv(env_file, override=False)
    llm = default_llm()
    if llm is None or not hasattr(llm, "_client"):
        raise SystemExit("No LLM configured: set AZURE_OPENAI_* or OPENAI_API_KEY (see README).")

    def complete(system: str, user: str) -> dict:
        resp = llm._client.chat.completions.create(
            model=llm.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        usage = resp.usage.model_dump() if getattr(resp, "usage", None) else None
        return {"text": (resp.choices[0].message.content or "").strip(), "model": resp.model or llm.model, "usage": usage}

    return complete


def run(
    cases: list[PortfolioCase],
    out_path: Path,
    complete: Completer,
    repeats: int = 2,
    conditions: tuple[str, ...] = CONDITIONS,
    workers: int = 6,
    retries: int = 4,
    log: Callable[[str], None] = print,
) -> int:
    """Run every (case, condition, repeat) not already in the cache. Returns calls made."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out_path)
    jobs = [(c, cond, r) for c in cases for cond in conditions for r in range(repeats) if key(c.case_id, cond, r) not in done]
    log(f"{len(done)} cached, {len(jobs)} to run")
    lock = threading.Lock()

    def one(case: PortfolioCase, cond: str, rep: int) -> dict:
        system, user = build_messages(case, cond)
        for attempt in range(retries):
            try:
                t0 = time.time()
                res = complete(system, user)
                if not res["text"]:
                    raise RuntimeError("empty completion")
                return {
                    "key": key(case.case_id, cond, rep),
                    "case_id": case.case_id,
                    "condition": cond,
                    "rep": rep,
                    "prompt_sha": prompt_hash(system, user),
                    "latency_s": round(time.time() - t0, 2),
                    **res,
                }
            except Exception as exc:  # network, rate limit, transient server errors
                wait = 5 * 2**attempt
                log(f"  {case.case_id}/{cond}/{rep} failed ({type(exc).__name__}: {str(exc)[:120]}); retry in {wait}s")
                time.sleep(wait)
        raise RuntimeError(f"{case.case_id}/{cond}/{rep} failed {retries} times")

    made = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, *j) for j in jobs]
        for fut in as_completed(futures):
            try:
                rec = fut.result()
            except RuntimeError as exc:
                log(f"  giving up: {exc}")
                continue
            with lock, out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            made += 1
            if made % 10 == 0 or made == len(jobs):
                log(f"  {made}/{len(jobs)} done")
    return made


def env_file_default(repo_root: Path) -> Path | None:
    """Prefer this repo's .env, else the sibling etf-watch checkout's .env."""
    for p in (repo_root / ".env", repo_root.parent / "etf-watch" / ".env"):
        if p.exists():
            return p
    return None if os.getenv("AZURE_OPENAI_ENDPOINT") or os.getenv("OPENAI_API_KEY") else None
