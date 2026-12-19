"""Seeded synthetic portfolios and price paths.

Every price is rounded to the precision a user would see (2 decimals for
stocks, 3 for the USD/TWD rate) *before* anything is computed from it, so the
raw data shown to the model in the RAW condition is exactly the data the
ground truth is computed from.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

AS_OF = "2026-12-18"
N_DAYS = 126  # ~6 months of trading days, what ETF Watch requests ("6mo")
FX_SYMBOL = "TWD=X"

# (symbol, currency, starting price, annual drift, annual volatility)
POOL = [
    ("0050.TW", "TWD", 180.0, 0.10, 0.18),
    ("0056.TW", "TWD", 38.0, 0.05, 0.12),
    ("00878.TW", "TWD", 22.0, 0.05, 0.11),
    ("006208.TW", "TWD", 105.0, 0.10, 0.18),
    ("2330.TW", "TWD", 1050.0, 0.15, 0.30),
    ("NVDA", "USD", 140.0, 0.25, 0.50),
    ("VOO", "USD", 520.0, 0.09, 0.16),
    ("QQQ", "USD", 480.0, 0.12, 0.22),
    ("AAPL", "USD", 230.0, 0.08, 0.26),
    ("TSM", "USD", 190.0, 0.15, 0.35),
]


@dataclass
class PortfolioCase:
    case_id: str
    holdings: list[dict]  # {"symbol", "shares", "avg_cost"}
    dates: list[str]
    closes: dict[str, list[float]]  # symbol -> N_DAYS closes (incl. FX_SYMBOL when needed)


def _path(rng: np.random.Generator, start: float, mu: float, sigma: float, n: int, nd: int) -> list[float]:
    dt = 1 / 252
    regime = rng.normal(0.0, 1.0)  # some cases trend down, some up
    steps = rng.normal((mu + 0.25 * sigma * regime - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt), n)
    start = start * float(np.exp(rng.normal(0, 0.15)))
    prices = start * np.exp(np.cumsum(steps))
    return [round(float(p), nd) for p in prices]


def generate(n_cases: int = 30, seed: int = 20261218) -> list[PortfolioCase]:
    rng = np.random.default_rng(seed)
    dates = [d.date().isoformat() for d in pd.bdate_range(end=AS_OF, periods=N_DAYS)]
    cases = []
    for i in range(n_cases):
        k = int(rng.integers(2, 6))  # 2-5 holdings
        picks = rng.choice(len(POOL), size=k, replace=False)
        closes: dict[str, list[float]] = {}
        holdings = []
        for j in sorted(picks):
            sym, cur, p0, mu, sigma = POOL[j]
            closes[sym] = _path(rng, p0, mu, sigma, N_DAYS, 2)
            buy_idx = int(rng.integers(0, N_DAYS - 10))
            avg_cost = round(closes[sym][buy_idx] * float(rng.uniform(0.85, 1.15)), 2)
            if cur == "TWD":
                shares = float(rng.choice([1000, 2000, 3000, 500, 1945, 250, 120]))
                if sym == "2330.TW":
                    shares = float(rng.choice([10, 50, 100, 300]))
            else:
                shares = float(rng.choice([0.5, 1, 2.25, 3, 5, 10, 12.5]))
            holdings.append({"symbol": sym, "shares": shares, "avg_cost": avg_cost})
        if any(POOL[j][1] == "USD" for j in picks):
            closes[FX_SYMBOL] = _path(rng, 31.5, 0.0, 0.05, N_DAYS, 3)
        cases.append(PortfolioCase(f"p{i:02d}", holdings, dates, closes))
    return cases


def save(cases: list[PortfolioCase], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(c) for c in cases], ensure_ascii=False, indent=1), encoding="utf-8")


def load(path: Path) -> list[PortfolioCase]:
    return [PortfolioCase(**d) for d in json.loads(path.read_text(encoding="utf-8"))]


class CaseProvider:
    """etfwatch PriceProvider backed by one synthetic case (no network)."""

    def __init__(self, case: PortfolioCase) -> None:
        idx = pd.to_datetime(case.dates)
        self._series = {s: pd.Series(v, index=idx) for s, v in case.closes.items()}

    def history(self, symbol: str, period: str = "6mo") -> pd.Series:
        from etfwatch.market import MarketDataError

        if symbol not in self._series:
            raise MarketDataError(f"no data for {symbol}")
        return self._series[symbol]
