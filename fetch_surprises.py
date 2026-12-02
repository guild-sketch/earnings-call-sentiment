"""Consensus vs. reported EPS for each scored call (Yahoo Finance via yfinance).

Writes data/eps_surprise.csv with one row per call:
  eps_est, eps_act, surprise_pct (Yahoo's (act - est) / |est|), surprise_px (act - est) / pre-call price.

The price-scaled surprise is the standard control in the earnings-announcement literature
(it avoids blow-ups when the estimate is near zero); surprise_pct is kept for reference.

Usage: python fetch_surprises.py
"""
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).parent
ev = pd.read_csv(ROOT / "data" / "event_returns.csv", parse_dates=["call_date", "base_date"])
# Only the scored calls.
scored = pd.read_csv(ROOT / "output" / "scored_dataset.csv", usecols=["ticker", "label"])
ev = ev.merge(scored, on=["ticker", "label"])

rows = []
for t, g in ev.groupby("ticker"):
    tk = yf.Ticker(t)
    ed = tk.get_earnings_dates(limit=16).dropna(subset=["Reported EPS"])
    ed.index = ed.index.tz_localize(None).normalize()
    px = tk.history(start="2025-11-01", end="2026-12-01", auto_adjust=False)["Close"]
    px.index = px.index.tz_localize(None).normalize()
    for _, r in g.iterrows():
        gap = (ed.index - r.call_date).days
        hit = ed[(gap >= -3) & (gap <= 3)]
        if hit.empty:
            print(f"no EPS match for {t} {r.label} ({r.call_date.date()})")
            continue
        e = hit.iloc[0]
        base_px = px[px.index <= r.base_date].iloc[-1]
        rows.append({
            "ticker": t, "label": r.label, "call_date": r.call_date.date(),
            "eps_date": hit.index[0].date(), "eps_est": e["EPS Estimate"], "eps_act": e["Reported EPS"],
            "surprise_pct": e["Surprise(%)"],
            "surprise_px": (e["Reported EPS"] - e["EPS Estimate"]) / base_px,
            "base_price": round(float(base_px), 4),
        })

out = pd.DataFrame(rows).sort_values(["ticker", "call_date"])
out.to_csv(ROOT / "data" / "eps_surprise.csv", index=False)
print(out.to_string(index=False))
print(f"\n{len(out)} of {len(ev)} calls matched")
