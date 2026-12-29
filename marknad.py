"""Statistisk baslinje för frågor som avgörs av en marknadsserie (kurs, index, ränta, krypto).

Agentens tillägg 4 dec 2026. En billig modell läser frågan och säger vilken serie och vilket
fönster det gäller; resten räknas i kod ur dagliga historiska kurser (bootstrap av de senaste
250 dagarnas dagsrörelser, utan drift, skalad mot den senaste månadens svängning). Resultatet
läggs som ett eget avsnitt i underlaget till prognosmodellerna. Går något fel returneras None
och boten fortsätter som vanligt.

Datakällor som fungerar utan nyckel: Nasdaq (amerikanska aktier, börshandlade fonder och
Nasdaq-index), amerikanska finansdepartementet (statsräntor) och CoinGecko (krypto).
"""

import asyncio
import csv
import io
import json
import logging
import re
from datetime import date, datetime, timedelta, timezone

import numpy as np
import requests

logger = logging.getLogger(__name__)

_UA = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json, text/csv, */*",
}
_TIMEOUT = 15
_PATHS = 20000
_LOOKBACK = 250
_MAX_HORIZON_DAYS = 130
_PCTS = [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99]
_TREASURY_TENORS = ["1 Mo", "2 Mo", "3 Mo", "4 Mo", "6 Mo", "1 Yr", "2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr", "20 Yr", "30 Yr"]

SPEC_PROMPT = """You map a forecasting question to public daily market data. Today is {today} (UTC).

Decide whether the question resolves on the value of ONE market series, or on the return of one
series, or on the difference between the returns of TWO series, over a stated period. Typical cases:
a stock, ETF, index, commodity, exchange rate, crypto price or government bond yield on a date; the
highest or lowest value in a window; how much one asset's return exceeds another's.

Available data sources (use exactly these source names):
- "nasdaq_stock": US-listed stocks. symbol = ticker, e.g. "NVDA".
- "nasdaq_etf": US-listed ETFs. symbol = ticker, e.g. "SPY", "QQQ", "GLD", "USO", "BNO", "HYG", "TLT", "FXE".
- "nasdaq_index": only "NDX" (Nasdaq-100) and "COMP" (Nasdaq Composite).
- "treasury": US Treasury par yield curve, in percent. symbol = one of {tenors}.
- "coingecko": crypto in USD. symbol = CoinGecko coin id, e.g. "bitcoin", "ethereum", "monero".
- "cboe": only symbol "VIX" (the CBOE Volatility Index, with daily highs and lows).

If the exact series is not available but a liquid US ETF tracks the same underlying closely (S&P 500
or its futures -> SPY, Nasdaq-100 futures -> QQQ, gold or gold futures -> GLD, WTI crude -> USO,
Brent -> BNO), use the ETF and set "is_proxy": true. A proxy is only useful for percentage moves.
If nothing fits (credit spreads, foreign stocks, FX without an ETF, economic statistics, anything
that is not a daily traded price or yield), answer {{"applicable": false}}.

Answer with ONE JSON object and nothing else:
{{
  "applicable": true,
  "kind": "level" | "return" | "relative_return" | "max" | "min",
  "series": [{{"source": "...", "symbol": "...", "label": "plain name", "is_proxy": false}}],
  "window_start": "YYYY-MM-DD or null",
  "target_date": "YYYY-MM-DD",
  "intraday": false,
  "threshold": null,
  "threshold_direction": null
}}

Meaning of the fields:
- "level": the value of the series at the close of target_date.
- "return": percent change of the series from the last close BEFORE window_start to the close of target_date.
- "relative_return": return of series[0] minus return of series[1] over that same window, in percentage points. Give two series.
- "max" / "min": highest / lowest value from window_start through target_date. Set "intraday": true if the question counts intraday highs or lows rather than closes.
- "window_start": first day of the measurement period for return, relative_return, max and min; null for level.
- "threshold" and "threshold_direction" ("above" or "below"): only for yes/no questions that ask whether the quantity will be above or below a number. Use the same units as the quantity (price units for level/max/min, percent for return, percentage points for relative_return). "At or above" counts as "above", "at or below" as "below".

Question:
{question_text}

Resolution criteria:
{resolution_criteria}

Fine print:
{fine_print}
"""


# ----------------------------------------------------------------------------- data

def _num(text) -> float | None:
    try:
        v = float(str(text).replace("$", "").replace(",", "").strip())
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def _fetch_yahoo(symbol: str) -> list[tuple[date, float, float, float]]:
    # Fallback for stocks and ETFs: api.nasdaq.com times out from some networks (GitHub runners, Dec 2026).
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol.upper()}"
    r = requests.get(url, params={"range": "2y", "interval": "1d"}, headers=_UA, timeout=_TIMEOUT)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    out = []
    for t, c, h, l in zip(res["timestamp"], q["close"], q["high"], q["low"]):
        if c is None or c <= 0:
            continue
        out.append((datetime.fromtimestamp(t, timezone.utc).date(), float(c), float(h or c), float(l or c)))
    return sorted(out)


def _fetch_nasdaq(symbol: str, assetclass: str) -> list[tuple[date, float, float, float]]:
    try:
        return _fetch_nasdaq_direct(symbol, assetclass)
    except Exception:
        if assetclass not in ("stocks", "etf"):
            raise
        rows = _fetch_yahoo(symbol)
        if not rows:
            raise
        return rows


def _fetch_nasdaq_direct(symbol: str, assetclass: str) -> list[tuple[date, float, float, float]]:
    today = datetime.now(timezone.utc).date()
    url = f"https://api.nasdaq.com/api/quote/{symbol.upper()}/historical"
    params = {"assetclass": assetclass, "fromdate": (today - timedelta(days=560)).isoformat(), "todate": today.isoformat(), "limit": 600}
    r = requests.get(url, params=params, headers=_UA, timeout=_TIMEOUT)
    r.raise_for_status()
    rows = (((r.json().get("data") or {}).get("tradesTable") or {}).get("rows")) or []
    out = []
    for row in rows:
        c = _num(row.get("close"))
        if c is None:
            continue
        d = datetime.strptime(row["date"], "%m/%d/%Y").date()
        out.append((d, c, _num(row.get("high")) or c, _num(row.get("low")) or c))
    return sorted(out)


def _fetch_treasury(tenor: str) -> list[tuple[date, float, float, float]]:
    if tenor not in _TREASURY_TENORS:
        raise ValueError(f"unknown treasury tenor {tenor}")
    year = datetime.now(timezone.utc).year
    out = []
    for y in (year - 1, year):
        url = f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{y}/all"
        r = requests.get(url, params={"type": "daily_treasury_yield_curve", "field_tdr_date_value": str(y), "page": "", "_format": "csv"}, headers=_UA, timeout=_TIMEOUT)
        r.raise_for_status()
        for row in csv.DictReader(io.StringIO(r.text)):
            v = _num(row.get(tenor))
            if v is None:
                continue
            out.append((datetime.strptime(row["Date"], "%m/%d/%Y").date(), v, v, v))
    return sorted(out)


def _fetch_coingecko(coin: str) -> list[tuple[date, float, float, float]]:
    url = f"https://api.coingecko.com/api/v3/coins/{coin.lower()}/market_chart"
    r = requests.get(url, params={"vs_currency": "usd", "days": 365, "interval": "daily"}, headers=_UA, timeout=_TIMEOUT)
    r.raise_for_status()
    prices = r.json()["prices"]
    out = {}
    for ts, p in prices[:-1]:
        # punkten kl. 00.00 UTC dag D är stängningen för dag D-1
        d = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).date() - timedelta(days=1)
        out[d] = float(p)
    ts, p = prices[-1]
    out[datetime.fromtimestamp(ts / 1000, tz=timezone.utc).date()] = float(p)  # dagens pris hittills
    return [(d, v, v, v) for d, v in sorted(out.items())]


def _fetch_vix() -> list[tuple[date, float, float, float]]:
    r = requests.get("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv", headers=_UA, timeout=_TIMEOUT)
    r.raise_for_status()
    out = []
    for row in list(csv.DictReader(io.StringIO(r.text)))[-420:]:
        c = _num(row.get("CLOSE"))
        if c is None:
            continue
        out.append((datetime.strptime(row["DATE"], "%m/%d/%Y").date(), c, _num(row.get("HIGH")) or c, _num(row.get("LOW")) or c))
    return sorted(out)


def _fetch(series: dict) -> list[tuple[date, float, float, float]]:
    source, symbol = series["source"], str(series["symbol"]).strip()
    if source == "nasdaq_stock":
        return _fetch_nasdaq(symbol, "stocks")
    if source == "nasdaq_etf":
        return _fetch_nasdaq(symbol, "etf")
    if source == "nasdaq_index":
        return _fetch_nasdaq(symbol, "index")
    if source == "treasury":
        return _fetch_treasury(symbol)
    if source == "coingecko":
        return _fetch_coingecko(symbol)
    if source == "cboe":
        if symbol.upper().lstrip("^") != "VIX":
            raise ValueError("cboe source only has VIX")
        return _fetch_vix()
    raise ValueError(f"unknown source {source}")


# ----------------------------------------------------------------------------- simulation

def _future_days(last: date, target: date, every_day: bool) -> list[date]:
    days, d = [], last + timedelta(days=1)
    while d <= target:
        if every_day or d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def _simulate(histories: list[list[tuple[date, float, float, float]]], additive: bool, target: date, every_day: bool, rng: np.random.Generator):
    """Ger (datum, close[serie][väg, dag], high, low) där dagarna är historik följd av simulerade dagar."""
    common = sorted(set.intersection(*[set(d for d, *_ in h) for h in histories]))
    if len(common) < 120:
        raise ValueError("too little overlapping history")
    by_date = [{d: (c, hi, lo) for d, c, hi, lo in h} for h in histories]
    close = np.array([[by_date[i][d][0] for d in common] for i in range(len(histories))])
    high = np.array([[by_date[i][d][1] for d in common] for i in range(len(histories))])
    low = np.array([[by_date[i][d][2] for d in common] for i in range(len(histories))])
    future = _future_days(common[-1], target, every_day)
    if len(future) > _MAX_HORIZON_DAYS:
        raise ValueError("horizon too long")
    prev = close[:, :-1]
    if additive:
        rc, rh, rl = close[:, 1:] - prev, high[:, 1:] - prev, low[:, 1:] - prev
    else:
        rc, rh, rl = np.log(close[:, 1:] / prev), np.log(high[:, 1:] / prev), np.log(low[:, 1:] / prev)
    rc, rh, rl = rc[:, -_LOOKBACK:], rh[:, -_LOOKBACK:], rl[:, -_LOOKBACK:]
    # Enstaka händelsedagar (rapportchock, uppköp) kapas vid sex robusta standardavvikelser, så att
    # en dag för länge sedan inte återkommer i var tionde simulerad bana.
    mad_sd = 1.4826 * np.median(np.abs(rc - np.median(rc, axis=1, keepdims=True)), axis=1, keepdims=True)
    cap = 6 * np.maximum(mad_sd, 1e-9)
    rc, rh, rl = np.clip(rc, -cap, cap), np.clip(rh, -cap, cap), np.clip(rl, -cap, cap)
    mean = rc.mean(axis=1, keepdims=True)
    rc, rh, rl = rc - mean, rh - mean, rl - mean
    # Aktuell svängning: medel av ett robust mått och det vanliga över den senaste månaden,
    # vägt lika mot hela årets. Skalan hålls inom 0,7–1,6.
    full_var = rc.var(axis=1, keepdims=True)
    recent = rc[:, -21:]
    recent_sd = 0.5 * 1.4826 * np.median(np.abs(recent), axis=1, keepdims=True) + 0.5 * np.sqrt((recent ** 2).mean(axis=1, keepdims=True))
    scale = np.clip(np.sqrt(0.5 * recent_sd ** 2 + 0.5 * full_var) / np.sqrt(full_var), 0.7, 1.6)
    rc, rh, rl = rc * scale, rh * scale, rl * scale
    n = len(future)
    k = len(histories)
    sim_c = np.empty((k, _PATHS, n))
    sim_h = np.empty((k, _PATHS, n))
    sim_l = np.empty((k, _PATHS, n))
    if n:
        idx = rng.integers(0, rc.shape[1], size=(_PATHS, n))
        for i in range(k):
            steps = rc[i][idx]
            cum = np.cumsum(steps, axis=1)
            before = np.concatenate([np.zeros((_PATHS, 1)), cum[:, :-1]], axis=1)
            if additive:
                sim_c[i] = close[i, -1] + cum
                sim_h[i] = close[i, -1] + before + rh[i][idx]
                sim_l[i] = close[i, -1] + before + rl[i][idx]
            else:
                sim_c[i] = close[i, -1] * np.exp(cum)
                sim_h[i] = close[i, -1] * np.exp(before + rh[i][idx])
                sim_l[i] = close[i, -1] * np.exp(before + rl[i][idx])
    daily_sd = np.sqrt((rc ** 2).mean(axis=1))
    return common, future, close, high, low, sim_c, sim_h, sim_l, daily_sd


def _fmt(v: float) -> str:
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 100:
        return f"{v:.1f}"
    if a >= 1:
        return f"{v:.3f}"
    return f"{v:.4g}"


def _compute(spec: dict, bounds: tuple[float, float] | None) -> str | None:
    kind = spec["kind"]
    series = spec["series"]
    if kind == "relative_return" and len(series) != 2:
        return None
    if kind != "relative_return":
        series = series[:1]
    target = date.fromisoformat(spec["target_date"])
    start = date.fromisoformat(spec["window_start"]) if spec.get("window_start") else None
    if kind in ("return", "relative_return", "max", "min") and start is None:
        return None
    additive = all(s["source"] == "treasury" for s in series)
    every_day = all(s["source"] == "coingecko" for s in series)
    proxy = any(s.get("is_proxy") for s in series)
    histories = [_fetch(s) for s in series]
    rng = np.random.default_rng()
    dates, future, close, high, low, sim_c, sim_h, sim_l, daily_sd = _simulate(histories, additive, target, every_day, rng)
    last = dates[-1]
    n = len(future)

    def end_values(i: int) -> np.ndarray:
        if n:
            return sim_c[i][:, -1]
        past = [j for j, d in enumerate(dates) if d <= target]
        return np.full(_PATHS, close[i, past[-1]])

    def base_values(i: int) -> np.ndarray:
        past = [j for j, d in enumerate(dates) if d < start]
        if not past:
            raise ValueError("window starts before available history")
        if start > last and n:
            before = [j for j, d in enumerate(future) if d < start]
            if before:
                return sim_c[i][:, before[-1]]
        return np.full(_PATHS, close[i, past[-1]])

    unit = ""
    if kind == "level":
        if proxy:
            values = (end_values(0) / close[0, -1] - 1) * 100
            what = f"percent change of {series[0]['label']} from its last close to the close of {target}"
            unit = "%"
        else:
            values = end_values(0)
            what = f"{series[0]['label']} at the close of {target}"
    elif kind == "return":
        b = base_values(0)
        values = (end_values(0) - b) if additive else (end_values(0) / b - 1) * 100
        what = f"change of {series[0]['label']} from the last close before {start} to the close of {target}"
        unit = " points" if additive else "%"
    elif kind == "relative_return":
        r0 = (end_values(0) / base_values(0) - 1) * 100
        r1 = (end_values(1) / base_values(1) - 1) * 100
        values = r0 - r1
        what = f"return of {series[0]['label']} minus return of {series[1]['label']}, from the last close before {start} to the close of {target}, in percentage points"
        unit = " pp"
    else:
        use_hi = kind == "max"
        hist_src = (high if use_hi else low) if spec.get("intraday") else close
        sim_src = (sim_h if use_hi else sim_l) if spec.get("intraday") else sim_c
        in_window = [j for j, d in enumerate(dates) if start <= d <= target]
        realized = None
        if in_window:
            realized = hist_src[0, in_window].max() if use_hi else hist_src[0, in_window].min()
        fut = [j for j, d in enumerate(future) if d >= start]
        if fut:
            values = sim_src[0][:, fut].max(axis=1) if use_hi else sim_src[0][:, fut].min(axis=1)
            if realized is not None:
                values = np.maximum(values, realized) if use_hi else np.minimum(values, realized)
        elif realized is not None:
            values = np.full(_PATHS, realized)
        else:
            return None
        if proxy:
            return None
        what = f"{'highest' if use_hi else 'lowest'} {'intraday value' if spec.get('intraday') else 'close'} of {series[0]['label']} from {start} through {target}"

    if bounds and not proxy and kind in ("level", "max", "min"):
        lo, hi = bounds
        span = hi - lo
        med = float(np.median(values))
        if span > 0 and not (lo - 2 * span <= med <= hi + 2 * span):
            logger.warning(f"Statistical baseline dropped: median {med} far outside question range {lo}..{hi}")
            return None

    lines = [f"Quantity: {what}."]
    for i, s in enumerate(series):
        tag = " (ETF used as a stand-in for the underlying; only its percentage moves are meaningful)" if s.get("is_proxy") else ""
        sd = f"{daily_sd[i]:.3f} points" if additive else f"{daily_sd[i] * 100:.2f}%"
        lines.append(f"Data: {s['label']} [{s['source']}:{s['symbol']}]{tag}. Last value {_fmt(close[i, -1])} on {last}. Typical daily move used: {sd}.")
    if start and start <= last and kind in ("return", "relative_return"):
        parts = []
        for i, s in enumerate(series):
            past = [j for j, d in enumerate(dates) if d < start]
            b = close[i, past[-1]]
            chg = (close[i, -1] - b) if additive else (close[i, -1] / b - 1) * 100
            parts.append(f"{s['label']} {chg:+.2f}{' points' if additive else '%'} (base {_fmt(b)} on {dates[past[-1]]})")
        lines.append("Realized so far in the window: " + "; ".join(parts) + ".")
    if n == 0:
        lines.append(f"The target date is already in the data: the value is {_fmt(float(values[0]))}{unit}.")
    else:
        q = np.percentile(values, _PCTS)
        lines.append(f"Trading days still to come: {n} ({future[0]} to {future[-1]}).")
        lines.append("Percentiles of the quantity: " + ", ".join(f"{p}%: {_fmt(float(v))}{unit}" for p, v in zip(_PCTS, q)) + ".")
    thr, direction = spec.get("threshold"), spec.get("threshold_direction")
    if isinstance(thr, (int, float)) and direction in ("above", "below") and not (proxy and kind == "level"):
        p = float((values >= thr).mean() if direction == "above" else (values <= thr).mean())
        p = min(max(p, 0.005), 0.995) if n else p
        lines.append(f"Probability that the quantity is {direction} {thr}: {p * 100:.1f}%.")
    lines.append(
        "How this was made: 20,000 simulated paths that resample the last 250 daily moves of the series, with no trend, "
        "scaled toward the last month's volatility. It knows nothing about scheduled events or news after the last value. "
        "Treat it as the starting distribution: check that the series and dates match the resolution criteria, shift it for "
        "any price move since the last value shown, and widen or move it only for specific information."
    )
    return "\n".join(lines)


# ----------------------------------------------------------------------------- entry point

def _parse_spec(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        spec = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(spec, dict) or not spec.get("applicable"):
        return None
    if spec.get("kind") not in ("level", "return", "relative_return", "max", "min"):
        return None
    if not isinstance(spec.get("series"), list) or not spec["series"] or not spec.get("target_date"):
        return None
    for s in spec["series"]:
        if not isinstance(s, dict) or not s.get("source") or not s.get("symbol"):
            return None
        s.setdefault("label", str(s["symbol"]))
    return spec


async def statistical_baseline(question, llm) -> str | None:
    """Returnerar ett textavsnitt med en räknad fördelning, eller None om frågan inte passar."""
    prompt = SPEC_PROMPT.format(
        today=datetime.now(timezone.utc).date().isoformat(),
        tenors=", ".join(f'"{t}"' for t in _TREASURY_TENORS),
        question_text=question.question_text,
        resolution_criteria=question.resolution_criteria or "",
        fine_print=question.fine_print or "",
    )
    spec = _parse_spec(await llm.invoke(prompt))
    if spec is None:
        return None
    bounds = None
    lo, hi = getattr(question, "lower_bound", None), getattr(question, "upper_bound", None)
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
        bounds = (float(lo), float(hi))
    logger.info(f"Statistical baseline spec for {question.page_url}: {json.dumps(spec)}")
    return await asyncio.to_thread(_compute, spec, bounds)
