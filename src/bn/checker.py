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
     wrong_quantity a percentage labelled as one quantity ("近一週") that matches only a
                    different quantity of the same holding (e.g. its 1-month return)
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
_INDEX_NAME = re.compile(r"(?:那斯達克|納斯達克|NASDAQ|Nasdaq|S\s*&\s*P|標普|台灣|臺灣|道瓊|羅素)\s*\d+", re.IGNORECASE)
_PERIOD = re.compile(r"\d+\s*(?:個交易日|交易日|個月|週|周|月|日|天|年|季)")
_LIST_NO = re.compile(r"^\s*\d+[.、)]\s", re.MULTILINE)
_NUM = re.compile(r"(?<![\w.])([+-]?)((?:\d{1,3}(?:,\d{3})+)|\d+)(?:\.(\d+))?")
_APPROX = re.compile(r"(?:約|大約|將近|接近|逾|超過|近|約為)\s*(?:NT\$|US\$|\$|新台幣|台幣)?\s*$")
_UP = re.compile(r"(?:上漲|上揚|漲|成長|增加|走高|反彈|獲利|賺)\s*(?:了|約|達|幅)?\s*$")
_DOWN = re.compile(r"(?:下跌|下滑|跌|減少|走低|虧損|虧|賠|回落)\s*(?:了|約|達|幅)?\s*$")
# Range ends ("-11% 至 -30%", "26–29%") and bounds ("超過 8 成", "逾 60%") are not exact claims.
_RANGE_NEXT = re.compile(r"^\s*%?\s*(?:至|到|–|—|~|～|-)\s*(?:約)?\s*[+-]?\d")
_RANGE_PREV = re.compile(r"(?:\d\s*%?\s*(?:至|到|–|—|~|～|-)|(?:至|到|–|—|~|～))\s*(?:約)?\s*$")
_BOUND_PREV = re.compile(r"(?:超過|逾|高於|低於|不到|未達|至少|多於|少於|介於|最多|不超過|不足|大於|小於|突破)\s*(?:約)?\s*$")
_BOUND_NEXT = re.compile(r"^\s*(?:%|成)?\s*(?:以上|以下|之間|區間|上下|左右之間)")
_SENT_SPLIT = re.compile(r"(?<=[。；！？!?;])")
# Quantity labels for percentages: the label nearest before a number, within its clause,
# restricts which facts it may match. Unlabelled percentages may match any fact in scope.
_HINTS = [
    (re.compile(r"回撤"), ("max_drawdown",)),
    (re.compile(r"近\s*[3三]\s*個?\s*月|[3三]\s*個\s*月|三月|近一季"), ("return_3m",)),
    (re.compile(r"近\s*[1一]\s*個?\s*月|[1一]\s*個\s*月|近月|單月"), ("return_1m",)),
    (re.compile(r"近\s*[1一]\s*週|[1一]\s*週|[1一]\s*周|單週"), ("return_1w",)),
    (re.compile(r"占|佔|比重|權重|比例|集中|合計|配置"), ("weight",)),
    (re.compile(r"帳面|未實現|損益|買進以來|買入以來|浮盈|浮虧|成本"), ("pnl_pct", "total_pnl_pct", "value_to_cost")),
    (re.compile(r"匯率|美元|台幣|貶值|升值"), ("usd_twd",)),
]
_CLAUSE_START = re.compile(r"[，,、；;]")
_PAREN = re.compile(r"（[^（）]*）|\([^()]*\)")


def quantity_hint(prefix: str) -> tuple[str, ...] | None:
    """Allowed fact-name prefixes for a percentage, from the nearest label in its clause."""
    prefix = _PAREN.sub("", prefix)  # "近一週（相較 5 日前的 154.41）約上漲 1%": the label is outside the brackets
    # a bold lead-in ("**盈虧結構與回撤風險**：整體報酬 ...") is a heading, not the number's label
    prefix = re.split(r"\*\*\s*[：:]", prefix)[-1]
    starts = [m.end() for m in _CLAUSE_START.finditer(prefix)]
    clause = prefix[starts[-1]:] if starts else prefix
    found = []  # (end, length, start, names)
    for pat, names in _HINTS:
        for m in pat.finditer(clause):
            found.append((m.end(), m.end() - m.start(), m.start(), names))
    if not found:
        return None
    # drop labels contained in a longer one ("月" inside "近三月")
    found = [f for f in found if not any(g is not f and g[2] <= f[2] and g[0] >= f[0] and g[1] > f[1] for g in found)]
    if len({f[3] for f in found}) > 1 and re.search(r"分別|各|依序|與|和|及", clause):
        return tuple(dict.fromkeys(n for f in found for n in f[3]))  # "近一月與近三月分別為 a 與 b"
    return max(found)[3]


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
    ranges: int = 0  # range ends and bounds skipped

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


def _match(value: float, kind: str, tol: float, facts: list[Fact], names: tuple[str, ...] | None = None) -> Fact | None:
    best = None
    for f in facts:
        if f.kind != kind or (names and not f.name.startswith(names)):
            continue
        scale = 100 if kind == "pct" else 1
        t = f.value * scale
        err = abs(abs(value) - abs(t))
        if err <= tol + f.slack * scale + 1e-9 and (best is None or err < best[0]):
            best = (err, f)
    return best[1] if best else None


def check(text: str, facts: list[Fact], codes: list[str]) -> Report:
    """Check every numeric claim in `text` against `facts` of a portfolio with `codes`."""
    rep = Report()
    text = text.translate(_FULLWIDTH)
    rep.advice = [m.group(0) for m in ADVICE.finditer(text)]
    rep.abstains = bool(ABSTAIN.search(text))
    tick = _ticker_regex(codes)

    block_scope: str | None = None  # holding the current bullet / paragraph is about
    section_scope: str | None = None  # holding named in the current heading
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped = line.lstrip()
        is_heading = stripped.startswith("#") or bool(re.fullmatch(r"\*\*[^*]+\*\*[：:]?", stripped))
        if is_heading:
            section_scope = None
        if not stripped or is_heading or (line == stripped and re.match(r"([-*+]|\d+[.、)])\s", stripped)):
            block_scope = None  # new top-level bullet, heading or paragraph break
        masked = line
        for pat in (_DATE, _MA, _LIST_NO, _INDEX_NAME):
            masked = _mask(masked, pat)
        names = list(tick.finditer(masked))
        if names:
            block_scope = names[0].group(1) if block_scope is None else block_scope
            if is_heading:
                section_scope = names[0].group(1)
        masked = _mask(masked, tick)
        masked = _mask(masked, _PERIOD)

        pos = 0
        for sentence in _SENT_SPLIT.split(masked):
            start, pos = pos, pos + len(sentence)
            in_sentence = tuple(dict.fromkeys(m.group(1) for m in names if start <= m.start() < pos))
            context = tuple(s for s in (block_scope, section_scope) if s)
            scope = tuple(dict.fromkeys(in_sentence + context))
            for m in _NUM.finditer(sentence):
                sign, digits, dec = m.groups()
                after = sentence[m.end(): m.end() + 6]
                before = line[max(0, start + m.start() - 8): start + m.start()]
                if (_RANGE_NEXT.match(sentence[m.end():]) or _RANGE_PREV.search(sentence[: m.start()])
                        or _BOUND_PREV.search(before.rstrip("+-")) or _BOUND_NEXT.match(sentence[m.end():])):
                    rep.ranges += 1
                    continue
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
                if _APPROX.search(before) and not dec and kind == "amount":
                    tol = max(tol, 0.01 * abs(value))  # "約 216 萬": a hedged round number
                claim = Claim(m.group(0).strip(), value, kind, scope, line=line.strip())
                in_scope = [f for f in facts if f.code is None or not scope or f.code in scope]
                # labels are read from the unmasked line ("近 1 月" is masked as a period word)
                hint = quantity_hint(line[start: start + m.start()]) if kind == "pct" else None
                hit = _match(value, kind, tol, in_scope, hint)
                if hit is None and hint is not None and _match(value, kind, tol, in_scope) is not None:
                    other_q = _match(value, kind, tol, in_scope)
                    claim.status, claim.fact = "wrong_quantity", other_q.name
                    rep.claims.append(claim)
                    continue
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
                    other = _match(value, kind, tol, facts, hint) if scope else None
                    if other is not None:
                        claim.status, claim.fact = "misattributed", f"{other.code}:{other.name}"
                rep.claims.append(claim)
    return rep
