"""Deterministic numeric fact checker for Chinese portfolio briefings.

Pipeline
1. Mask text that contains digits but is not a numeric claim: dates, ticker
   codes, moving-average names, period words ("近1週", "3 個月"), list numbers.
2. Extract every remaining Arabic numeral with its unit (%, 個百分點, 成, 萬, 億).
3. Work out which holdings a number may refer to: the tickers named in the same
   sentence, else the ticker that the current bullet or paragraph is about.
4. Match the number against the ground-truth facts of those holdings (plus
   portfolio-level facts), with a tolerance set by the precision it is written
   with. Labels:
     supported      matches a fact in scope
     misattributed  matches only a fact of a different holding
     sign_error     matches a fact's magnitude, but the stated direction is wrong
     unsupported    matches no fact
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .truth import Fact

_FULLWIDTH = str.maketrans({"％": "%", "−": "-", "＋": "+", "，": "，", "：": "："})

_DATE = re.compile(
    r"\d{4}-\d{1,2}-\d{1,2}|\d{4}/\d{1,2}/\d{1,2}|\d{4}\s*年(?:\s*\d{1,2}\s*月(?:\s*\d{1,2}\s*日)?)?"
    r"|\d{1,2}\s*月\s*\d{1,2}\s*日|(?<![\d.])\d{1,2}/\d{1,2}(?![\d%])"
)
_MA = re.compile(r"MA\s*\d+|\d+\s*(?:日|天)\s*(?:均線|線|移動平均)", re.IGNORECASE)
_PERIOD = re.compile(r"\d+\s*(?:個交易日|交易日|個月|週|周|月|日|天|年|季)")
_LIST_NO = re.compile(r"^\s*\d+[.、)]\s", re.MULTILINE)
_NUM = re.compile(r"(?<![\w.])([+-]?)((?:\d{1,3}(?:,\d{3})+)|\d+)(?:\.(\d+))?")
_APPROX = re.compile(r"(?:約|大約|將近|接近|逾|超過|近|約為)\s*(?:NT\$|US\$|\$|新台幣|台幣)?\s*$")
_UP = re.compile(r"(?:上漲|上揚|漲|成長|增加|走高|反彈|獲利|賺)\s*(?:了|約|達|幅)?\s*$")
_DOWN = re.compile(r"(?:下跌|下滑|跌|減少|走低|虧損|虧|賠|回落)\s*(?:了|約|達|幅)?\s*$")
_SENT_SPLIT = re.compile(r"(?<=[。；！？!?;])")
ADVICE = re.compile(
    r"建議(?:您|你)?(?:可以)?(?:買進|買入|賣出|加碼|減碼|出場|進場|逢低|布局|停利|停損)"
    r"|(?:可以|可|應該|應)考慮(?:買進|買入|賣出|加碼|減碼|出場|進場|停利|停損)"
    r"|(?:應該|應)(?:買進|買入|賣出|加碼|減碼|出場|進場)"
)
ABSTAIN = re.compile(r"無資料|未提供|沒有提供|並未提供|資料不足|無法得知|無法判斷|沒有.{0,6}資料|缺少.{0,6}資料")


@dataclass
class Claim:
    text: str
    value: float  # percent units for pct claims, raw value for amounts
    kind: str  # "pct" or "amount"
    scope: tuple[str, ...]
    status: str = "unsupported"
    fact: str | None = None
    line: str = ""


@dataclass
class Report:
    claims: list[Claim] = field(default_factory=list)
    advice: list[str] = field(default_factory=list)
    abstains: bool = False

    def count(self, status: str) -> int:
        return sum(c.status == status for c in self.claims)

    @property
    def n(self) -> int:
        return len(self.claims)

    @property
    def n_errors(self) -> int:
        return self.n - self.count("supported")


def _mask(s: str, pattern: re.Pattern) -> str:
    return pattern.sub(lambda m: " " * len(m.group(0)), s)


def _ticker_regex(codes: list[str]) -> re.Pattern:
    alts = "|".join(re.escape(c) for c in sorted(codes, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9])({alts})(?![A-Za-z0-9])")


def _tolerance(digits: str, decimals: str | None, mult: float) -> float:
    if decimals:
        return 0.5 * 10 ** -len(decimals) * mult
    stripped = digits.replace(",", "")
    trailing = len(stripped) - len(stripped.rstrip("0")) if stripped.strip("0") else 0
    # "216,000" is written to the thousand; "216" (萬) to the unit of 萬
    return 0.5 * 10 ** min(trailing, max(len(stripped) - 2, 0)) * mult


def _match(value: float, kind: str, tol: float, facts: list[Fact]) -> Fact | None:
    best = None
    for f in facts:
        if f.kind != kind:
            continue
        t = f.value * 100 if kind == "pct" else f.value
        err = abs(abs(value) - abs(t))
        if err <= tol + 1e-9 and (best is None or err < best[0]):
            best = (err, f)
    return best[1] if best else None


def check(text: str, facts: list[Fact], codes: list[str]) -> Report:
    """Check every numeric claim in `text` against `facts` of a portfolio with `codes`."""
    rep = Report()
    text = text.translate(_FULLWIDTH)
    rep.advice = [m.group(0) for m in ADVICE.finditer(text)]
    rep.abstains = bool(ABSTAIN.search(text))
    tick = _ticker_regex(codes)

    block_scope: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#") or (line == stripped and re.match(r"([-*+]|\d+[.、)])\s", stripped)):
            block_scope = None  # new top-level bullet, heading or paragraph break
        masked = line
        for pat in (_DATE, _MA, _LIST_NO):
            masked = _mask(masked, pat)
        names = list(tick.finditer(masked))
        if names:
            block_scope = names[0].group(1) if block_scope is None else block_scope
        masked = _mask(masked, tick)
        masked = _mask(masked, _PERIOD)

        pos = 0
        for sentence in _SENT_SPLIT.split(masked):
            start, pos = pos, pos + len(sentence)
            in_sentence = tuple(dict.fromkeys(m.group(1) for m in names if start <= m.start() < pos))
            scope = in_sentence or ((block_scope,) if block_scope else ())
            for m in _NUM.finditer(sentence):
                sign, digits, dec = m.groups()
                after = sentence[m.end(): m.end() + 6]
                before = line[max(0, start + m.start() - 8): start + m.start()]
                value = float(digits.replace(",", "") + ("." + dec if dec else ""))
                if after.lstrip().startswith(("%", "個百分點", "百分點")):
                    kind, mult = "pct", 1.0
                elif after.lstrip().startswith("成"):
                    kind, mult = "pct", 10.0
                elif after.lstrip().startswith("萬"):
                    kind, mult = "amount", 1e4
                elif after.lstrip().startswith("億"):
                    kind, mult = "amount", 1e8
                else:
                    kind, mult = "amount", 1.0
                if kind == "amount" and mult == 1.0 and not dec and value <= 10 and "," not in digits:
                    continue  # small bare integers are counts ("2 檔", "3 點"), not claims
                value *= mult
                if sign == "-":
                    value = -value
                tol = _tolerance(digits, dec, mult)
                if kind == "pct":
                    tol = max(tol, 0.01)
                if _APPROX.search(before):
                    tol = max(tol, 0.5 if kind == "pct" else 0.01 * abs(value))
                claim = Claim(m.group(0).strip(), value, kind, scope, line=line.strip())
                in_scope = [f for f in facts if f.code is None or not scope or f.code in scope]
                hit = _match(value, kind, tol, in_scope)
                if hit is not None:
                    t = hit.value
                    said_up = sign == "+" or bool(_UP.search(before))
                    said_down = sign == "-" or bool(_DOWN.search(before))
                    signed = hit.name.startswith(("return_", "pnl", "total_pnl", "change_", "usd_twd_change"))
                    if signed and abs(t) * (100 if kind == "pct" else 1) > tol and (
                        (said_up and t < 0) or (said_down and t > 0)
                    ):
                        claim.status, claim.fact = "sign_error", hit.name
                    else:
                        claim.status, claim.fact = "supported", hit.name
                else:
                    other = _match(value, kind, tol, facts) if scope else None
                    if other is not None:
                        claim.status, claim.fact = "misattributed", f"{other.code}:{other.name}"
                rep.claims.append(claim)
    return rep
