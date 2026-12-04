"""Hämtar priser direkt från prognosmarknader (Kalshi, Polymarket, Manifold) för en fråga.

Agentens tillägg 4 dec 2026. En billig modell föreslår sökord, koden söker på de tre sajternas
öppna gränssnitt, och samma modell väljer ut de marknader som faktiskt gäller frågan. Resultatet
läggs som ett eget avsnitt i underlaget. Hittas inget, eller går något fel, returneras None.
"""

import asyncio
import json
import logging
import re
from datetime import datetime, timezone

import requests

logger = logging.getLogger(__name__)

_UA = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json",
}
_TIMEOUT = 12
_MAX_CANDIDATES = 70
_MAX_KEPT = 14

QUERY_PROMPT = """You help find prediction markets related to a forecasting question.
Write up to three short search queries (2 to 5 words each, plain keywords, no dates unless essential)
that would find markets on Kalshi, Polymarket or Manifold about the same event or quantity.
Answer with a JSON list of strings and nothing else.

Question:
{question_text}
"""

FILTER_PROMPT = """Today is {today}. Below is a forecasting question and a numbered list of prediction markets found by keyword search.
Pick the markets that give real evidence about this question: the same event or the same quantity, over a
period that overlaps the question's. For a ladder of thresholds on the same quantity, keep the rungs nearest
the question's own threshold or likely outcome (at most six). Drop markets that are only loosely related,
already settled, or about a different period.

Answer with one JSON object and nothing else: {{"keep": [numbers], "note": "one sentence on how the kept markets differ from the question, or empty"}}
If none qualify, answer {{"keep": [], "note": ""}}.

Question:
{question_text}

Resolution criteria:
{resolution_criteria}

Markets:
{markets}
"""


def _get(url: str, params: dict) -> object:
    r = requests.get(url, params=params, headers=_UA, timeout=_TIMEOUT)
    r.raise_for_status()
    return r.json()


def _money(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "?"
    if v >= 1e6:
        return f"{v / 1e6:.1f}M"
    if v >= 1e3:
        return f"{v / 1e3:.0f}k"
    return f"{v:.0f}"


def _day(text) -> str:
    return str(text)[:10] if text else "?"


def _kalshi(query: str) -> list[dict]:
    data = _get("https://api.elections.kalshi.com/v1/search/series", {"query": query, "page_size": 5})
    out = []
    for ev in (data.get("current_page") or [])[:5]:
        title = " – ".join(x for x in (ev.get("event_title") or ev.get("series_title"), ev.get("event_subtitle")) if x)
        for m in (ev.get("markets") or [])[:14]:
            bid, ask, last = m.get("yes_bid"), m.get("yes_ask"), m.get("last_price")
            if isinstance(bid, (int, float)) and isinstance(ask, (int, float)) and bid > 0 and 0 < ask <= 100:
                prob, how = (bid + ask) / 200, f"bid {bid}c / ask {ask}c"
            elif isinstance(last, (int, float)) and last > 0:
                prob, how = last / 100, f"last trade {last}c"
            else:
                continue
            out.append({
                "site": "Kalshi (real money)",
                "title": title,
                "detail": m.get("yes_subtitle") or m.get("ticker") or "",
                "prob": prob,
                "extra": f"{how}, event volume ${_money(ev.get('total_volume'))}, closes {_day(m.get('close_ts'))}",
                "url": f"https://kalshi.com/markets/{str(ev.get('series_ticker', '')).lower()}",
                "key": m.get("ticker"),
            })
    return out


def _polymarket(query: str) -> list[dict]:
    data = _get("https://gamma-api.polymarket.com/public-search", {"q": query, "limit_per_type": 6})
    out = []
    for ev in (data.get("events") or [])[:6]:
        if ev.get("closed") or not ev.get("active", True):
            continue
        for m in (ev.get("markets") or [])[:12]:
            if m.get("closed") or m.get("active") is False:
                continue
            try:
                outcomes = json.loads(m.get("outcomes") or "[]")
                prices = [float(p) for p in json.loads(m.get("outcomePrices") or "[]")]
            except (ValueError, TypeError):
                continue
            if len(outcomes) != len(prices) or not prices:
                continue
            if [str(o).lower() for o in outcomes] == ["yes", "no"]:
                prob, detail = prices[0], m.get("groupItemTitle") or ""
            else:
                best = max(range(len(prices)), key=lambda i: prices[i])
                prob, detail = prices[best], f"{m.get('groupItemTitle') or ''} outcome '{outcomes[best]}'".strip()
            out.append({
                "site": "Polymarket (real money)",
                "title": m.get("question") or ev.get("title") or "",
                "detail": detail,
                "prob": prob,
                "extra": f"market volume ${_money(m.get('volume'))}, ends {_day(m.get('endDate') or ev.get('endDate'))}",
                "url": f"https://polymarket.com/event/{ev.get('slug', '')}",
                "key": m.get("id"),
            })
    return out


def _manifold(query: str) -> list[dict]:
    data = _get("https://api.manifold.markets/v0/search-markets", {"term": query, "limit": 6, "filter": "open", "sort": "score"})
    out = []
    multi_fetched = 0
    for m in data if isinstance(data, list) else []:
        bettors = m.get("uniqueBettorCount") or 0
        if bettors < 5:
            continue
        closes = _day(datetime.fromtimestamp(m["closeTime"] / 1000, tz=timezone.utc).isoformat()) if m.get("closeTime") else "?"
        base = {"site": "Manifold (play money)", "title": m.get("question") or "", "url": m.get("url") or "", "extra": f"{bettors} traders, closes {closes}"}
        if m.get("outcomeType") == "BINARY" and isinstance(m.get("probability"), (int, float)):
            out.append({**base, "detail": "", "prob": float(m["probability"]), "key": m.get("id")})
        elif m.get("outcomeType") == "MULTIPLE_CHOICE" and multi_fetched < 2:
            multi_fetched += 1
            try:
                full = _get(f"https://api.manifold.markets/v0/market/{m['id']}", {})
            except Exception:
                continue
            answers = sorted(full.get("answers") or [], key=lambda a: -(a.get("probability") or 0))[:8]
            for a in answers:
                if isinstance(a.get("probability"), (int, float)):
                    out.append({**base, "detail": str(a.get("text") or ""), "prob": float(a["probability"]), "key": f"{m.get('id')}:{a.get('id')}"})
    return out


def _search_all(queries: list[str]) -> list[dict]:
    found, seen = [], set()
    for q in queries:
        for fn in (_kalshi, _polymarket, _manifold):
            try:
                rows = fn(q)
            except Exception as e:
                logger.info(f"Prediction market search {fn.__name__} failed for '{q}': {type(e).__name__}: {str(e)[:120]}")
                continue
            for r in rows:
                k = (r["site"], r.get("key"))
                if k in seen:
                    continue
                seen.add(k)
                found.append(r)
    return found[:_MAX_CANDIDATES]


def _json_from(text: str, opener: str, closer: str):
    m = re.search(re.escape(opener) + r".*" + re.escape(closer), text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _line(c: dict) -> str:
    detail = f" — {c['detail']}" if c.get("detail") else ""
    return f"[{c['site']}] {c['title']}{detail}: {c['prob'] * 100:.0f}% ({c['extra']})"


async def market_prices(question, llm) -> str | None:
    """Returnerar ett textavsnitt med relevanta marknadspriser, eller None."""
    queries = _json_from(await llm.invoke(QUERY_PROMPT.format(question_text=question.question_text)), "[", "]")
    if not isinstance(queries, list):
        return None
    queries = [str(q).strip() for q in queries if str(q).strip()][:3]
    if not queries:
        return None
    candidates = await asyncio.to_thread(_search_all, queries)
    logger.info(f"Prediction markets for {question.page_url}: queries {queries}, {len(candidates)} candidates")
    if not candidates:
        return None
    listing = "\n".join(f"{i + 1}. {_line(c)}" for i, c in enumerate(candidates))
    choice = _json_from(
        await llm.invoke(
            FILTER_PROMPT.format(
                today=datetime.now(timezone.utc).date().isoformat(),
                question_text=question.question_text,
                resolution_criteria=question.resolution_criteria or "",
                markets=listing,
            )
        ),
        "{",
        "}",
    )
    if not isinstance(choice, dict) or not isinstance(choice.get("keep"), list):
        return None
    kept = [candidates[i - 1] for i in choice["keep"] if isinstance(i, int) and 1 <= i <= len(candidates)][:_MAX_KEPT]
    if not kept:
        return None
    lines = [f"- {_line(c)} {c['url']}" for c in kept]
    note = str(choice.get("note") or "").strip()
    text = "Prices fetched directly from the markets' own data a moment ago:\n" + "\n".join(lines)
    if note:
        text += f"\nHow they differ from this question: {note}"
    text += (
        "\nReal-money markets with meaningful volume are strong evidence; play-money markets with few traders are weak. "
        "Check each market's exact terms and dates against this question before leaning on it."
    )
    return text
