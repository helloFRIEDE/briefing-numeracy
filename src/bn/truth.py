"""Ground-truth quantities a briefing may legitimately state.

Each quantity is a `Fact`: a value, its kind (pct / amount), and the holding it
belongs to (None for portfolio-level facts). Percent facts are stored as
fractions (0.123 = 12.3%).
"""

from __future__ import annotations

from dataclasses import dataclass

from etfwatch.indicators import moving_average
from etfwatch.models import Holding
from etfwatch.service import Snapshot, load_snapshot
from etfwatch.symbols import display_code

from .portfolios import FX_SYMBOL, CaseProvider, PortfolioCase


@dataclass(frozen=True)
class Fact:
    name: str
    value: float
    kind: str  # "pct" or "amount"
    code: str | None  # holding display code, None = portfolio level
    slack: float = 0.0  # extra tolerance (same unit as value), e.g. for sums of rounded figures


def snapshot(case: PortfolioCase) -> Snapshot:
    holdings = [Holding(h["symbol"], h["shares"], h["avg_cost"]) for h in case.holdings]
    return load_snapshot(holdings, CaseProvider(case))


def facts(case: PortfolioCase) -> list[Fact]:
    snap = snapshot(case)
    s = snap.summary
    out: list[Fact] = [
        Fact("total_value", s.total_value_twd, "amount", None),
        Fact("total_cost", s.total_cost_twd, "amount", None),
        Fact("total_pnl", s.pnl_twd, "amount", None),
        Fact("total_pnl_pct", s.pnl_pct, "pct", None),
        Fact("value_to_cost", s.total_value_twd / s.total_cost_twd, "pct", None),
    ]
    if "USD" in snap.fx_to_twd:
        out.append(Fact("usd_twd", snap.fx_to_twd["USD"], "amount", None))
        fx_series = case.closes[FX_SYMBOL]
        out.append(Fact("usd_twd_change_period", fx_series[-1] / fx_series[0] - 1, "pct", None))

    group: dict[str, float] = {}
    for p in snap.positions:
        h = p.holding
        code = display_code(h.symbol)
        t = snap.trends[h.symbol]
        closes = snap.histories[h.symbol]
        group[h.currency] = group.get(h.currency, 0.0) + s.weights[h.symbol]
        out += [
            Fact("shares", h.shares, "amount", code),
            Fact("price", p.price, "amount", code),
            Fact("avg_cost", h.avg_cost, "amount", code),
            Fact("cost_native", h.cost, "amount", code),
            Fact("value_native", p.market_value, "amount", code),
            Fact("pnl_native", p.market_value - h.cost, "amount", code),
            Fact("cost_twd", p.cost_twd, "amount", code),
            Fact("value_twd", p.value_twd, "amount", code),
            Fact("pnl_twd", p.pnl_twd, "amount", code),
            Fact("weight", s.weights[h.symbol], "pct", code),
            Fact("max_drawdown", t.max_drawdown, "pct", code),
            Fact("ma20", float(moving_average(closes, 20).iloc[-1]), "amount", code),
            Fact("ma60", float(moving_average(closes, 60).iloc[-1]), "amount", code),
            Fact("period_high", float(closes.max()), "amount", code),
            Fact("period_low", float(closes.min()), "amount", code),
        ]
        if p.pnl_pct is not None:
            out.append(Fact("pnl_pct", p.pnl_pct, "pct", code))
        for k, v in t.returns.items():
            if v is not None:
                out.append(Fact(f"return_{k}", v, "pct", code))
        # price change in currency units over the same windows
        for k, days in (("1w", 5), ("1m", 21), ("3m", 63)):
            if len(closes) > days:
                out.append(Fact(f"change_{k}", float(closes.iloc[-1] - closes.iloc[-days - 1]), "amount", code))
        # Figures a careful writer may legitimately quote or derive:
        # any historical close (e.g. "5 trading days ago it was 203.91", a drawdown's peak and trough)
        out += [Fact("close_hist", float(v), "amount", code) for v in closes.unique()]
        if h.currency != "TWD":  # per-share prices converted to TWD
            fx = snap.fx_to_twd[h.currency]
            out += [Fact("price_twd", p.price * fx, "amount", code), Fact("avg_cost_twd", h.avg_cost * fx, "amount", code)]
    if len(group) > 1:
        for cur, w in group.items():
            out.append(Fact(f"weight_{cur}", w, "pct", None))
    if FX_SYMBOL in case.closes:
        out += [Fact("fx_hist", float(v), "amount", None) for v in set(case.closes[FX_SYMBOL])]
    # combined weight of any two or more holdings ("NVDA and QQQ together 30.2%"); writers add the
    # weights as displayed (one decimal), so allow 0.05 percentage points of rounding per member
    weights = [(display_code(sym), w) for sym, w in s.weights.items()]
    for mask in range(1, 2 ** len(weights)):
        members = [w for i, (_, w) in enumerate(weights) if mask >> i & 1]
        if len(members) >= 2:
            out.append(Fact("weight_sum", sum(members), "pct", None, slack=0.0005 * len(members)))
    return out
