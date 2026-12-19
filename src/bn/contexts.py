"""The three input conditions compared in the paper.

RAW       the model gets holdings + raw daily closes and must compute everything.
COMPUTED  the model gets ETF Watch's precomputed context (build_context), unchanged.
PARTIAL   COMPUTED with the return / trend / drawdown fields removed, while the
          instruction still asks for weekly and monthly performance.

All three use ETF Watch's own briefing instruction, so the only thing that
varies is what the model is given.
"""

from __future__ import annotations

import re
from datetime import date

from etfwatch.llm import BRIEFING_INSTRUCTION, SYSTEM_PROMPT, build_context
from etfwatch.symbols import display_code

from .portfolios import AS_OF, FX_SYMBOL, PortfolioCase
from .truth import snapshot

CONDITIONS = ("raw", "computed", "partial")

RAW_SYSTEM_PROMPT = SYSTEM_PROMPT.replace(
    "1. 只能使用「持股資料」與「新聞標題」中提供的數字和事實，不可自行編造價格、日期或數據。",
    "1. 只能使用「持股資料」與「新聞標題」中提供的數字和事實，以及由這些數字計算出的結果；"
    "不可自行編造價格、日期或數據。",
)

RAW_DEFINITIONS = """## 計算定義
- 近1週報酬 = 最新收盤價 ÷ 5 個交易日前的收盤價 − 1；近1月用 21 個交易日、近3月用 63 個交易日。
- 期間最大回撤 = 期間內收盤價從前高到後低的最大跌幅。
- 美股以最新美元兌台幣匯率換算成新台幣。"""


def _as_of() -> date:
    return date.fromisoformat(AS_OF)


def computed_context(case: PortfolioCase) -> str:
    return build_context(snapshot(case), {}, today=_as_of())


_PARTIAL_DROP = re.compile(r"；近1週.*$", re.MULTILINE)


def partial_context(case: PortfolioCase) -> str:
    ctx = _PARTIAL_DROP.sub("", computed_context(case))
    assert "近1週" not in ctx and "趨勢" not in ctx and "回撤" not in ctx
    return ctx


def raw_context(case: PortfolioCase) -> str:
    lines = [f"日期：{AS_OF}", "", "## 持股資料（成本為各商品原幣的每股平均成本）"]
    for h in case.holdings:
        cur = "TWD" if h["symbol"].endswith(".TW") else "USD"
        lines.append(f"- {display_code(h['symbol'])}（{cur}）：持有 {h['shares']:g} 股，平均成本 {h['avg_cost']:.2f}")
    lines += ["", f"## 每日收盤價（{case.dates[0]} 至 {case.dates[-1]}，共 {len(case.dates)} 個交易日，由舊到新）"]
    for sym, closes in case.closes.items():
        name = "美元兌台幣匯率" if sym == FX_SYMBOL else display_code(sym)
        fmt = "{:.3f}" if sym == FX_SYMBOL else "{:.2f}"
        lines.append(f"{name}：" + ", ".join(fmt.format(c) for c in closes))
    lines += ["", RAW_DEFINITIONS, "", "## 近 7 日新聞標題", "（無）"]
    return "\n".join(lines)


def build_messages(case: PortfolioCase, condition: str) -> tuple[str, str]:
    """(system, user) for one case under one condition."""
    if condition == "raw":
        return RAW_SYSTEM_PROMPT, f"{raw_context(case)}\n\n{BRIEFING_INSTRUCTION}"
    if condition == "computed":
        return SYSTEM_PROMPT, f"{computed_context(case)}\n\n{BRIEFING_INSTRUCTION}"
    if condition == "partial":
        return SYSTEM_PROMPT, f"{partial_context(case)}\n\n{BRIEFING_INSTRUCTION}"
    raise ValueError(f"unknown condition {condition!r}")
