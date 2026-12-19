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
