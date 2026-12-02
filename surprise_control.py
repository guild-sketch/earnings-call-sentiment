"""Does call tone add information beyond the earnings surprise?

Re-estimates the within-company tone regression with the EPS surprise as a control.
Needs data/eps_surprise.csv (python fetch_surprises.py) and the scored data.

Surprise = (reported EPS - consensus) / pre-call share price, winsorized at 5/95 because a few
Yahoo "reported" figures are GAAP numbers with one-off gains (AMZN Q2-2026, XOM Q1-2026).
A second version uses the within-company rank of the surprise, which no outlier can drive.

Permutation p-values use Freedman-Lane: residualize tone and returns on the surprise (and company
dummies), then shuffle the tone residuals within each company 10,000 times.

Writes output/surprise_control.csv and output/surprise_summary.json.
Usage: python surprise_control.py
"""
import json

import numpy as np
import pandas as pd

from analyze import OUT, ROOT, coef_row, fit, load, perm_p

ONEOFFS = {("AMZN", "Q2-2026"), ("XOM", "Q1-2026")}


def winsor(s, lo=0.05, hi=0.95):
    return s.clip(s.quantile(lo), s.quantile(hi))


def resid(df, y, controls):
    return fit(df, f"{y} ~ {controls} + C(ticker)").resid


def run():
    df = load().merge(pd.read_csv(ROOT / "data" / "eps_surprise.csv")[["ticker", "label", "surprise_px", "surprise_pct"]],
                      on=["ticker", "label"], how="inner")
    df["surp"] = winsor(df["surprise_px"]) * 1e4          # basis points of share price
    df["surp_rank"] = df.groupby("ticker")["surprise_px"].rank(pct=True)
    rows = []

    def add(name, d, formula, var, y, controls=None):
        res = fit(d, formula)
        r = coef_row(name, res, var)
        r["y"] = y
        if controls is not None:
            dd = d.copy()
            dd["_x"], dd["_y"] = resid(dd, var, controls), resid(dd, y, controls)
            r["perm_p"] = perm_p(dd, "_x", "_y")
        elif "C(ticker)" in formula and var == "sentiment":
            r["perm_p"] = perm_p(d, var, y)
        rows.append(r)
        return res

    for y in ["ar_1d", "ar_5d"]:
        add("tone only (baseline)", df, f"{y} ~ sentiment + C(ticker)", "sentiment", y)
        add("surprise only", df, f"{y} ~ surp + C(ticker)", "surp", y)
        add("tone, controlling for surprise", df, f"{y} ~ sentiment + surp + C(ticker)", "sentiment", y, "surp")
        add("tone, controlling for surprise rank", df, f"{y} ~ sentiment + surp_rank + C(ticker)", "sentiment", y, "surp_rank")
        add("tone, controlling for surprise and guidance", df, f"{y} ~ sentiment + surp + guidance_num + C(ticker)",
            "sentiment", y, "surp + guidance_num")
        clean = df[[(t, l) not in ONEOFFS for t, l in zip(df.ticker, df.label)]]
        add("tone, controlling for surprise, one-off EPS calls dropped", clean,
            f"{y} ~ sentiment + surp + C(ticker)", "sentiment", y, "surp")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "surprise_control.csv", index=False)

    # How much do tone and surprise move together, and how much does tone add to R^2?
    link = fit(df, "sentiment ~ surp + C(ticker)")
    r2_s = fit(df, "ar_1d ~ surp + C(ticker)").rsquared
    r2_both = fit(df, "ar_1d ~ surp + sentiment + C(ticker)").rsquared
    r2_fe = fit(df, "ar_1d ~ C(ticker)").rsquared
    summ = {
        "n": len(df),
        "sentiment_on_surprise_coef_per_bp": link.params["surp"], "sentiment_on_surprise_p": link.pvalues["surp"],
        "within_r_sentiment_surprise": float(np.corrcoef(df["sentiment_w"], df["surp"] - df.groupby("ticker")["surp"].transform("mean"))[0, 1]),
        "r2_fe_only": r2_fe, "r2_fe_surprise": r2_s, "r2_fe_surprise_tone": r2_both,
        "partial_r2_tone_given_surprise": (r2_both - r2_s) / (1 - r2_s),
        "share_beat": float((df["surprise_px"] > 0).mean()),
    }
    json.dump(summ, open(OUT / "surprise_summary.json", "w"), indent=1)
    df[["ticker", "label", "surprise_px", "surprise_pct", "surp", "surp_rank"]].to_csv(OUT / "surprise_by_call.csv", index=False)
    return out, summ


if __name__ == "__main__":
    out, summ = run()
    pd.set_option("display.width", 200)
    print(out[["y", "model", "n", "coef", "ci_lo", "ci_hi", "p", "perm_p", "r2"]].round(4).to_string(index=False))
    print(json.dumps(summ, indent=1))
