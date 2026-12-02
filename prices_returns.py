"""Download daily prices (Yahoo Finance via yfinance) and compute post-earnings returns.

Event timing (all times US Eastern):
  * Call at/after 16:00 (after the close): base = close on the call date,
    day 0 = next trading day.
  * Call before 16:00 (pre-market or intraday; the press release is out before
    the open for these companies): base = previous trading day's close,
    day 0 = call date.
  * Call time unknown: treated as after-close if the call date is a trading day
    and flagged in the output (`timing_assumed`).

Returns (adjusted close, so dividends do not create fake drops):
  ret_1d  = P(day0) / P(base) - 1          (the earnings reaction day)
  ret_5d  = P(day0 + 4) / P(base) - 1      (reaction plus 4 more sessions)
  ar_1d, ar_5d = stock return minus SPY return over the same window
                 (market-adjusted, beta assumed 1).

Usage: python prices_returns.py
"""
import json
from pathlib import Path

import pandas as pd

from config import COMPANIES, MARKET_TICKER

ROOT = Path(__file__).parent
TDIR = ROOT / "data" / "transcripts"
PDIR = ROOT / "data" / "prices"
PDIR.mkdir(parents=True, exist_ok=True)


def load_prices(tickers, start, end):
    cache = PDIR / "adj_close.csv"
    if cache.exists():
        px = pd.read_csv(cache, index_col=0, parse_dates=True)
        if set(tickers) <= set(px.columns) and px.index.min() <= pd.Timestamp(start) \
                and px.index.max() >= pd.Timestamp(end) - pd.Timedelta(days=5):
            return px
    import yfinance as yf
    df = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False)
    px = df["Adj Close"].dropna(how="all")
    px.to_csv(cache)
    df["Close"].dropna(how="all").to_csv(PDIR / "close.csv")
    return px


def event_returns(px, ticker, call_date, call_time_et):
    days = px.index
    d = pd.Timestamp(call_date)
    assumed = call_time_et is None
    after_close = assumed or call_time_et >= "16:00"
    if after_close:
        base_i = days.searchsorted(d, side="right") - 1   # last trading day <= call date
        if days[base_i] != d and not assumed:
            pass  # call on a non-trading day: base is prior close, still fine
    else:
        base_i = days.searchsorted(d, side="left") - 1    # last trading day < call date
    d0 = base_i + 1
    if d0 + 4 >= len(days):
        return None
    s, m = px[ticker], px[MARKET_TICKER]
    r = lambda ser, a, b: ser.iloc[b] / ser.iloc[a] - 1
    out = {
        "base_date": str(days[base_i].date()), "day0": str(days[d0].date()), "day5": str(days[d0 + 4].date()),
        "ret_1d": r(s, base_i, d0), "ret_5d": r(s, base_i, d0 + 4),
        "mkt_1d": r(m, base_i, d0), "mkt_5d": r(m, base_i, d0 + 4),
        "timing": "after_close" if after_close else "before_close", "timing_assumed": assumed,
    }
    out["ar_1d"] = out["ret_1d"] - out["mkt_1d"]
    out["ar_5d"] = out["ret_5d"] - out["mkt_5d"]
    return out


def main():
    metas = [json.loads(p.read_text()) for p in TDIR.glob("*.json")]
    metas = [m for m in metas if m.get("call_date")]
    dates = pd.to_datetime([m["call_date"] for m in metas])
    start = (dates.min() - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
    end = (dates.max() + pd.Timedelta(days=20)).strftime("%Y-%m-%d")
    px = load_prices(list(COMPANIES) + [MARKET_TICKER], start, end)
    rows = []
    for m in metas:
        er = event_returns(px, m["ticker"], m["call_date"], m.get("call_time_et"))
        if er is None:
            print(f"  not enough post-event data yet: {m['ticker']} {m['label']}")
            continue
        rows.append({"ticker": m["ticker"], "label": m["label"], "call_date": m["call_date"],
                     "call_time_et": m.get("call_time_et"), **er})
    df = pd.DataFrame(rows).sort_values(["ticker", "call_date"])
    df.to_csv(ROOT / "data" / "event_returns.csv", index=False)
    print(df[["ticker", "label", "call_date", "timing", "ret_1d", "ar_1d", "ar_5d"]].to_string(index=False))


if __name__ == "__main__":
    main()
