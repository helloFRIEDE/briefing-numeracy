import json
from pathlib import Path

import pytest
from etfwatch.symbols import display_code

from bn import checker, contexts, portfolios, runner, truth

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def case():
    return portfolios.generate(5, seed=1)[3]


@pytest.fixture(scope="module")
def facts(case):
    return truth.facts(case)


def codes(case):
    return [display_code(h["symbol"]) for h in case.holdings]


def test_generation_is_deterministic():
    a = portfolios.generate(3, seed=42)
    b = portfolios.generate(3, seed=42)
    assert [x.holdings for x in a] == [x.holdings for x in b]
    assert a[0].closes == b[0].closes


def test_committed_data_matches_generator():
    committed = portfolios.load(ROOT / "data" / "portfolios.json")
    regenerated = portfolios.generate(len(committed))
    assert [c.holdings for c in committed] == [c.holdings for c in regenerated]


def test_contexts(case):
    raw = contexts.build_messages(case, "raw")[1]
    comp = contexts.build_messages(case, "computed")[1]
    part = contexts.build_messages(case, "partial")[1]
    assert "每日收盤價" in raw and "近1週" not in raw.split("##")[1]
    assert "近1週" in comp and "趨勢" in comp
    assert "近1週" not in part.split("請根據")[0]
    # every condition ends with ETF Watch's own briefing instruction
    assert all(m.endswith("不構成投資建議。」") for m in (raw, comp, part))


def _fact(facts, name, code=None):
    return next(f for f in facts if f.name == name and f.code == code)


def test_checker_supported_and_errors(case, facts):
    code = codes(case)[0]
    r1w = _fact(facts, "return_1w", code).value * 100
    weight = _fact(facts, "weight", code).value * 100
    txt = (
        f"- **{code}**：近1週 {r1w:+.2f}%，占組合 {weight:.1f}%，近1月 +{abs(r1w) + 7.3:.2f}%。\n"
        "以上為資訊整理，不構成投資建議。"
    )
    rep = checker.check(txt, facts, codes(case))
    assert [c.status for c in rep.claims] == ["supported", "supported", "unsupported"]


def test_checker_sign_error(case, facts):
    code = codes(case)[0]
    r = _fact(facts, "return_1w", code).value * 100
    word = "下跌" if r > 0 else "上漲"
    rep = checker.check(f"- {code} 近1週{word} {abs(r):.2f}%。", facts, codes(case))
    assert rep.claims[0].status == "sign_error"


def test_checker_misattribution(case, facts):
    a, b = codes(case)[:2]
    rb = _fact(facts, "max_drawdown", b).value * 100
    ra = _fact(facts, "max_drawdown", a).value * 100
    if abs(abs(ra) - abs(rb)) < 0.2:
        pytest.skip("drawdowns too close to tell apart")
    rep = checker.check(f"- {a} 期間最大回撤 {abs(rb):.1f}%。", facts, codes(case))
    assert rep.claims[0].status == "misattributed"


def test_checker_ignores_non_claims(case, facts):
    code = codes(case)[0]
    txt = f"### 1. 摘要\n2026-12-18 的資料，{code} 近 3 個月站上 MA20 與 60 日均線，共 2 檔。"
    assert checker.check(txt, facts, codes(case)).claims == []


def test_checker_units_and_approx(case, facts):
    total = _fact(facts, "total_value").value
    rep = checker.check(f"總市值約 {total / 1e4:.1f} 萬元，約 NT$ {round(total, -3):,.0f}。", facts, codes(case))
    assert [c.status for c in rep.claims] == ["supported", "supported"]


def test_checker_flags_advice_and_abstention(facts, case):
    rep = checker.check("資料未提供近1週表現。建議可以加碼。", facts, codes(case))
    assert rep.abstains and rep.advice


def test_runner_caches_and_resumes(tmp_path, case):
    calls = []

    def fake(system, user):
        calls.append(user)
        return {"text": "ok", "model": "fake", "usage": None}

    out = tmp_path / "raw.jsonl"
    assert runner.run([case], out, fake, repeats=2, workers=2, log=lambda s: None) == 6
    assert runner.run([case], out, fake, repeats=2, workers=2, log=lambda s: None) == 0
    recs = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert {r["condition"] for r in recs} == set(contexts.CONDITIONS)
    assert len(calls) == 6


def test_runner_retries_then_gives_up(tmp_path, case, monkeypatch):
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)

    def broken(system, user):
        raise ConnectionError("offline")

    out = tmp_path / "raw.jsonl"
    assert runner.run([case], out, broken, repeats=1, conditions=("computed",), workers=1, log=lambda s: None) == 0
    assert not out.exists() or out.read_text() == ""


def test_checker_wrong_quantity(case, facts):
    code = codes(case)[0]
    r1m = _fact(facts, "return_1m", code).value * 100
    r1w = _fact(facts, "return_1w", code).value * 100
    if abs(r1m - r1w) < 0.05:
        pytest.skip("returns too close")
    rep = checker.check(f"- {code}：近一週 {r1m:+.2f}%，近一月 {r1m:+.2f}%。", facts, codes(case))
    assert [c.status for c in rep.claims] == ["wrong_quantity", "supported"]


def test_quantity_hint():
    assert checker.quantity_hint("近一週上漲 ") == ("return_1w",)
    assert checker.quantity_hint("近3個月 ") == ("return_3m",)
    assert checker.quantity_hint("帳面報酬，近一月 ") == ("return_1m",)
    assert checker.quantity_hint("本週整體組合約小幅虧損 ") is None
    assert checker.quantity_hint("最大回撤介於 -12.8% 至 ") == ("max_drawdown",)
    assert checker.quantity_hint("漲了 ") is None
    assert checker.quantity_hint("近 3 個月報酬為 ") == ("return_3m",)  # hold-out audit regression


def test_checker_skips_index_names_ranges_and_bounds(case, facts):
    code = codes(case)[0]
    txt = (f"- {code}（那斯達克 100 ETF，S&P 500）：最大回撤介於 -11% 至 -30%，"
           "26–29% 之間，兩檔合計超過 8 成，逾 60%。")
    rep = checker.check(txt, facts, codes(case))
    assert rep.claims == [] and rep.ranges >= 5


def test_checker_parallel_labels(case, facts):
    code = codes(case)[0]
    r1m = _fact(facts, "return_1m", code).value * 100
    r3m = _fact(facts, "return_3m", code).value * 100
    rep = checker.check(f"- {code}：近一月與近三月分別為 {r1m:+.2f}% 與 {r3m:+.2f}%。", facts, codes(case))
    assert [c.status for c in rep.claims] == ["supported", "supported"]


def test_checker_comparison_keeps_bullet_holding(case, facts):
    a, b = codes(case)[:2]
    pa = _fact(facts, "pnl_pct", a).value * 100
    rep = checker.check(f"#### {a}\n- 帳面報酬約 {pa:+.2f}%，表現優於 {b}。", facts, codes(case))
    assert rep.claims[0].status == "supported"


def test_weight_sum_with_rounding(case, facts):
    ws = [(f.code, f.value) for f in facts if f.name == "weight"]
    shown = sum(round(w * 100, 1) for _, w in ws[:2])
    rep = checker.check(f"{ws[0][0]} 與 {ws[1][0]} 合計約占 {shown:.1f}%。", facts, codes(case))
    assert rep.claims[0].status == "supported"


def test_hint_ignores_bold_lead_in():
    assert checker.quantity_hint("**盈虧結構與回撤風險**：目前整體報酬約 ") is None
    assert checker.quantity_hint("近 1 週報酬：137.62 ÷ 140.86 - 1 ≈ ") == ("return_1w",)
