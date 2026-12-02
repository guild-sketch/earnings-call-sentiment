"""Merge scores with returns, run the regressions, and draw the charts.

Tests (each on ar_1d and ar_5d, market-adjusted):
  1. Pooled OLS:  AR ~ sentiment, standard errors clustered by company.
  2. Within-company: sentiment and AR demeaned by company, so the test is
     "was this call more nervous than this company's usual tone?"  Firms have
     very different baseline tones (a bank CFO vs. an AI hyperscaler), so this
     is the cleaner test.
  3. Multivariate: AR ~ sentiment + Q&A defensiveness + hedge density + guidance.
     With n<=40 this is descriptive only; it will be badly underpowered.
  4. Spearman rank correlations and a nervous-vs-confident tercile split.

Usage: python analyze.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
GUIDE = {"raised": 1, "reaffirmed": 0, "not_provided": 0, "lowered": -1, "withdrawn": -1}

INK, MUTED, GRID = "#1f2933", "#7b8794", "#e4e7eb"
BLUE, RED, GREY = "#2f6fdf", "#d64545", "#9aa5b1"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "figure.dpi": 150})


def tone(tb, key):
    if not isinstance(tb, dict):
        return np.nan
    for k, v in tb.items():
        if key in k.lower():
            return float(v)
    return np.nan


def load():
    recs = []
    tmeta = {p.stem: json.loads(p.read_text()) for p in (ROOT / "data" / "transcripts").glob("*.json")}
    for p in (ROOT / "data" / "scores").glob("*.json"):
        if p.name.endswith(".raw.json"):
            continue
        r = json.loads(p.read_text())
        s = r["scores"]
        stem = f"{r['ticker']}_{r['label']}"
        words = tmeta.get(stem, {}).get("words", np.nan)
        recs.append({
            "ticker": r["ticker"], "label": r["label"], "call_date": r["call_date"],
            "sentiment": float(s["overall_sentiment_score"]),
            "defensiveness": float(s["q_and_a_defensiveness_score"]),
            "pct_positive": tone(s.get("tone_breakdown"), "pos"),
            "pct_cautious": tone(s.get("tone_breakdown"), "caut"),
            "hedge_llm": s.get("hedge_word_count"),
            "hedge_code": r["hedge_word_count_code"],
            "hedge_per_10k": r["hedge_word_count_code"] / words * 1e4 if words else np.nan,
            "guidance": s.get("guidance_direction"), "guidance_num": GUIDE.get(s.get("guidance_direction"), 0),
            "capex_tone": s.get("capex_tone"), "specificity": s.get("forward_looking_specificity"),
            "narrative_shift": s.get("biggest_narrative_shift_vs_prior_quarter"),
            "words": words, "validation_problems": "; ".join(r.get("validation_problems", [])),
        })
    sc = pd.DataFrame(recs)
    ret = pd.read_csv(ROOT / "data" / "event_returns.csv")
    df = sc.merge(ret, on=["ticker", "label", "call_date"], how="inner")
    for c in ["sentiment", "ar_1d", "ar_5d", "defensiveness", "hedge_per_10k"]:
        df[c + "_w"] = df[c] - df.groupby("ticker")[c].transform("mean")
    return df.sort_values(["ticker", "call_date"])


def fit(df, formula):
    # HC1 robust SEs.  Clustering by company is not used: 10 clusters is too few for
    # cluster-robust SEs to be reliable (they come out too small).
    return smf.ols(formula, data=df).fit(cov_type="HC1")


def perm_p(df, x, y, n_perm=10000, seed=7):
    """Permutation p-value for the within-company slope: shuffle x within each company.
    Exact-ish at small n and makes no normality assumption."""
    rng = np.random.default_rng(seed)
    xd = (df[x] - df.groupby("ticker")[x].transform("mean")).to_numpy()
    yd = (df[y] - df.groupby("ticker")[y].transform("mean")).to_numpy()
    groups = [np.flatnonzero(df["ticker"].to_numpy() == t) for t in df["ticker"].unique()]
    obs = abs(xd @ yd)
    hits = 0
    for _ in range(n_perm):
        xp = xd.copy()
        for g in groups:
            xp[g] = rng.permutation(xp[g])
        hits += abs(xp @ yd) >= obs
    return (hits + 1) / (n_perm + 1)


def coef_row(name, res, var):
    ci = res.conf_int().loc[var]
    return {"model": name, "n": int(res.nobs), "coef": res.params[var], "se": res.bse[var],
            "p": res.pvalues[var], "ci_lo": ci[0], "ci_hi": ci[1], "r2": res.rsquared}


def min_detectable_r(n, alpha=0.05, power=0.8):
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(np.tanh(z / np.sqrt(n - 3)))


def main():
    df = load()
    df.to_csv(OUT / "scored_dataset.csv", index=False)
    n = len(df)
    rows = []
    for y in ["ar_1d", "ar_5d"]:
        rows.append(coef_row(f"{y} ~ sentiment (pooled)", fit(df, f"{y} ~ sentiment"), "sentiment"))
        fe = fit(df, f"{y} ~ sentiment + C(ticker)")
        r = coef_row(f"{y} ~ sentiment (company fixed effects)", fe, "sentiment")
        r["perm_p"] = perm_p(df, "sentiment", y)
        rows.append(r)
        rows.append(coef_row(f"{y} ~ defensiveness (company FE)", fit(df, f"{y} ~ defensiveness + C(ticker)"), "defensiveness"))
        rows.append(coef_row(f"{y} ~ hedge density (company FE)", fit(df, f"{y} ~ hedge_per_10k + C(ticker)"), "hedge_per_10k"))
        multi = fit(df, f"{y} ~ sentiment + defensiveness + hedge_per_10k + guidance_num")
        for v in ["sentiment", "defensiveness", "hedge_per_10k", "guidance_num"]:
            rows.append(coef_row(f"{y} multivariate: {v}", multi, v))
    reg = pd.DataFrame(rows)
    reg.to_csv(OUT / "regressions.csv", index=False)

    corr = []
    for x in ["sentiment", "defensiveness", "hedge_per_10k", "pct_cautious", "guidance_num"]:
        for y in ["ar_1d", "ar_5d"]:
            r, p = stats.spearmanr(df[x], df[y], nan_policy="omit")
            rw, pw = stats.spearmanr(df[x + "_w"] if x + "_w" in df else df[x], df[y + "_w"], nan_policy="omit")
            corr.append({"x": x, "y": y, "spearman": r, "p": p, "spearman_within": rw, "p_within": pw})
    corr = pd.DataFrame(corr)
    corr.to_csv(OUT / "correlations.csv", index=False)

    df["tercile"] = pd.qcut(df["sentiment_w"].rank(method="first"), 3, labels=["Most nervous", "Middle", "Most confident"])
    terc = df.groupby("tercile", observed=True).agg(n=("ar_1d", "size"), mean_ar_1d=("ar_1d", "mean"),
                                                     mean_ar_5d=("ar_5d", "mean"),
                                                     pct_negative_1d=("ar_1d", lambda s: (s < 0).mean()))
    terc.to_csv(OUT / "terciles.csv")
    lo, hi = df[df.tercile == "Most nervous"].ar_1d, df[df.tercile == "Most confident"].ar_1d
    t_stat, t_p = stats.ttest_ind(hi, lo, equal_var=False)

    summary = {"n_calls": n, "n_companies": df.ticker.nunique(),
               "min_detectable_spearman_80pct_power": round(min_detectable_r(n), 3),
               "confident_minus_nervous_ar_1d": float(hi.mean() - lo.mean()),
               "welch_t": float(t_stat), "welch_p": float(t_p),
               "sentiment_sd_between_company": float(df.groupby("ticker").sentiment.mean().std()),
               "sentiment_sd_within_company": float(df.sentiment_w.std()),
               "hedge_llm_vs_code_spearman": float(stats.spearmanr(df.hedge_llm, df.hedge_code, nan_policy="omit")[0])}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    charts(df, reg)
    print(reg.round(4).to_string(index=False))
    print(corr.round(3).to_string(index=False))
    print(terc.round(4))
    print(json.dumps(summary, indent=2))


def scatter(ax, x, y, labels, title, xl):
    ax.axhline(0, color=GREY, lw=0.8)
    ax.scatter(x, y * 100, s=28, color=BLUE, alpha=0.85, edgecolor="white", lw=0.5)
    if len(x) > 2 and np.nanstd(x) > 0:
        b, a = np.polyfit(x, y * 100, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, a + b * xs, color=INK, lw=1.4)
    for xi, yi, l in zip(x, y * 100, labels):
        if abs(yi) > np.nanpercentile(np.abs(y * 100), 85):
            ax.annotate(l, (xi, yi), fontsize=7, color=MUTED, xytext=(3, 3), textcoords="offset points")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xl)
    ax.set_ylabel("Market-adjusted return, %")


def charts(df, reg):
    labels = df.ticker + " " + pd.to_datetime(df.call_date).dt.strftime("%b %y")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    scatter(axes[0], df.sentiment, df.ar_1d, labels, "Sentiment vs. 1-day reaction (pooled)", "Sentiment score (0-10)")
    scatter(axes[1], df.sentiment_w, df.ar_1d_w, labels, "Same, vs. each company's own average", "Sentiment minus company mean")
    fig.tight_layout(); fig.savefig(OUT / "fig1_sentiment_vs_return.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    scatter(axes[0], df.defensiveness_w, df.ar_1d_w, labels, "Q&A defensiveness vs. 1-day reaction", "Defensiveness minus company mean")
    scatter(axes[1], df.hedge_per_10k_w, df.ar_1d_w, labels, "Hedge-word density vs. 1-day reaction", "Hedge words per 10k, minus company mean")
    fig.tight_layout(); fig.savefig(OUT / "fig2_defensiveness_hedges.png"); plt.close(fig)

    t = df.groupby("tercile", observed=True)[["ar_1d", "ar_5d"]].mean() * 100
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(t)); w = 0.36
    ax.bar(x - w / 2, t.ar_1d, w, color=BLUE, label="1 day")
    ax.bar(x + w / 2, t.ar_5d, w, color=GREY, label="5 days")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, t.index); ax.set_ylabel("Mean market-adjusted return, %")
    ax.set_title("Return by tone tercile (within-company)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False); ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(OUT / "fig3_terciles.png"); plt.close(fig)

    # Column = reporting season, so a missing transcript leaves a gap instead of shifting the row.
    season = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
    names = ["Dec-Feb", "Mar-May", "Jun-Aug", "Sep-Nov"]
    pv = df.assign(q=pd.to_datetime(df.call_date).dt.month.map(season)).pivot(index="ticker", columns="q", values="sentiment")
    pv = pv.reindex(columns=range(4))
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    im = ax.imshow(pv.values, cmap="RdYlBu", vmin=3, vmax=8, aspect="auto")
    ax.set_xticks(range(pv.shape[1]), names); ax.set_yticks(range(len(pv)), pv.index)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8, color=INK)
    ax.grid(False); ax.set_title("Sentiment score by company and reporting season (blank = transcript missing)", loc="left", fontsize=11, color=INK)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(OUT / "fig4_sentiment_heatmap.png"); plt.close(fig)


if __name__ == "__main__":
    main()


def robustness():
    """Checks run after the first real-data pass (2026-12-02).

    * post_cutoff: the scoring model's training data runs to about mid-2026, so for
      calls before then it may 'know' how the stock reacted. Calls from July 2026
      on are outside that window and are the clean out-of-sample subset.
    * leave_one_company_out: does one company drive the result?
    * winsorized: clip AR at the 5th/95th percentile to blunt NKE/MSFT/AMZN outliers.
    """
    df = load()
    rows = []
    def run(name, d, y="ar_1d"):
        if d.ticker.nunique() < 2 or len(d) < 6:
            return
        fe = fit(d, f"{y} ~ sentiment + C(ticker)")
        r = coef_row(name, fe, "sentiment")
        r["perm_p"] = perm_p(d, "sentiment", y, n_perm=5000)
        r["y"] = y
        rows.append(r)
    for y in ["ar_1d", "ar_5d"]:
        run("all calls", df, y)
        post = df[df.call_date >= "2026-07-01"]
        run("post-cutoff calls only (Jul-Nov 2026)", post[post.groupby("ticker").ticker.transform("size") >= 2], y)
        pre = df[df.call_date < "2026-07-01"]
        run("pre-cutoff calls only (Jan-Jun 2026)", pre[pre.groupby("ticker").ticker.transform("size") >= 2], y)
        w = df.copy()
        lo, hi = w[y].quantile([0.05, 0.95])
        w[y] = w[y].clip(lo, hi)
        run("winsorized 5/95", w, y)
        for t in sorted(df.ticker.unique()):
            run(f"drop {t}", df[df.ticker != t], y)
        g = df.copy()
        run_ctrl = fit(g, f"{y} ~ sentiment + guidance_num + C(ticker)")
        r = coef_row("controls for guidance direction", run_ctrl, "sentiment"); r["y"] = y; rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "robustness.csv", index=False)
    return out


if __name__ == "__main__" and "--robustness" in __import__("sys").argv:
    print(robustness().round(4).to_string(index=False))
