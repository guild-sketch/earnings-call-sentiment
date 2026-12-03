"""Build the static dashboard from the pipeline outputs.

    python site/build_site.py

Reads output/*.csv, output/scored_calls_full.json and data/transcript_manifest.json,
and writes site/index.html (a single self-contained page: data is inlined, no backend).
Only short cautious-phrase quotes are published; full transcripts stay out of the site.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

OUT = ROOT / "output"
# Public address of the deployed site, used for share-card links. Override with SITE_URL=...
import os
SITE_URL = os.environ.get("SITE_URL", "https://guild-sketch.github.io/earnings-call-sentiment").rstrip("/")
AUTHOR = "Stryder Bateman"
TITLE = "Does a nervous earnings call sink the stock? | Stryder Bateman"
DESC = ("An LLM scores 34 earnings calls for how confident or nervous management sounds, "
        "then tests the scores against next-day stock moves vs. the S&amp;P 500.")
SITE = ROOT / "site"


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        v = float(x)
        return None if np.isnan(v) else v
    except (TypeError, ValueError):
        return None


def build():
    full = {(c["ticker"], c["label"]): c for c in json.load(open(OUT / "scored_calls_full.json"))}
    rows = read_csv(OUT / "scored_dataset.csv")
    manifest = {(m["ticker"], m["label"]): m for m in json.load(open(ROOT / "data" / "transcript_manifest.json"))}

    # Four call slots per company, in config (chronological) order.
    slots = {}
    for (t, lab) in config.TRANSCRIPTS:
        slots.setdefault(t, []).append(lab)

    calls = []
    for r in rows:
        key = (r["ticker"], r["label"])
        s = full[key]["scores"]
        m = manifest.get(key, {})
        calls.append({
            "t": r["ticker"], "label": r["label"], "date": r["call_date"],
            "slot": slots[r["ticker"]].index(r["label"]),
            "time": r["call_time_et"], "timing": r["timing"],
            "day0": r["day0"], "day5": r["day5"],
            "sent": num(r["sentiment"]), "def": num(r["defensiveness"]),
            "pos": num(r["pct_positive"]), "caut": num(r["pct_cautious"]),
            "neu": s["tone_breakdown"]["neutral"],
            "hedge": int(float(r["hedge_code"])), "hedge10k": num(r["hedge_per_10k"]),
            "hedgeWords": {k: v for k, v in full[key]["hedge_word_breakdown_code"].items() if v},
            "guid": r["guidance"], "capex": r["capex_tone"], "spec": r["specificity"],
            "shift": r["narrative_shift"], "words": int(float(r["words"])),
            "qaWords": m.get("qa_words"),
            "ret1": num(r["ret_1d"]), "ret5": num(r["ret_5d"]),
            "mkt1": num(r["mkt_1d"]), "mkt5": num(r["mkt_5d"]),
            "ar1": num(r["ar_1d"]), "ar5": num(r["ar_5d"]),
            "quotes": [{"q": q["quote"], "who": q.get("speaker")} for q in s["top_three_cautious_phrases"]],
            "url": m.get("url"),
            "priorCtx": full[key].get("had_prior_quarter"),
        })

    # Within-company demeaned values (what the fixed-effects test uses).
    by_t = {}
    for c in calls:
        by_t.setdefault(c["t"], []).append(c)
    for t, cs in by_t.items():
        for k in ("sent", "ar1", "ar5"):
            mu = float(np.mean([c[k] for c in cs]))
            for c in cs:
                c[k + "W"] = c[k] - mu

    # Terciles exactly as analyze.py: qcut on the rank (method="first") of within-company sentiment.
    import pandas as pd
    sw = pd.Series([float(r["sentiment_w"]) for r in rows])
    terc_lab = pd.qcut(sw.rank(method="first"), 3, labels=[0, 1, 2])
    for c, tl in zip(calls, terc_lab):
        c["terc"] = int(tl)
        assert abs(c["sentW"] - float(rows[calls.index(c)]["sentiment_w"])) < 1e-9

    missing = [{"t": t, "label": lab, "slot": slots[t].index(lab)}
               for (t, lab) in config.TRANSCRIPTS if (t, lab) not in full]

    regs = {r["model"]: r for r in read_csv(OUT / "regressions.csv")}
    def reg(name):
        r = regs[name]
        return {k: num(r[k]) for k in ("n", "coef", "se", "p", "ci_lo", "ci_hi", "r2", "perm_p")}

    # Pooled OLS intercepts for the scatter's fitted line.
    x = np.array([c["sent"] for c in calls])
    fits = {}
    for h in ("1", "5"):
        y = np.array([c["ar" + h] for c in calls])
        b, a = np.polyfit(x, y, 1)
        fits["pooled" + h] = {"slope": b, "intercept": a}
        fits["within" + h] = {"slope": reg(f"ar_{h}d ~ sentiment (company fixed effects)")["coef"], "intercept": 0.0}

    terc = [{"name": r["tercile"], "n": int(r["n"]), "ar1": num(r["mean_ar_1d"]), "ar5": num(r["mean_ar_5d"]),
             "neg": num(r["pct_negative_1d"])} for r in read_csv(OUT / "terciles.csv")]
    corr = [{"x": r["x"], "y": r["y"], "rho": num(r["spearman"]), "p": num(r["p"]),
             "rhoW": num(r["spearman_within"]), "pW": num(r["p_within"])} for r in read_csv(OUT / "correlations.csv")]
    rob = [{"model": r["model"], "y": r["y"], "n": int(r["n"]), "coef": num(r["coef"]), "lo": num(r["ci_lo"]),
            "hi": num(r["ci_hi"]), "p": num(r["p"]), "perm": num(r["perm_p"])} for r in read_csv(OUT / "robustness.csv")]
    summary = json.load(open(OUT / "summary.json"))
    surp_rows = [{"model": r["model"], "y": r["y"], "n": int(r["n"]), "coef": num(r["coef"]), "lo": num(r["ci_lo"]),
                  "hi": num(r["ci_hi"]), "p": num(r["p"]), "perm": num(r["perm_p"])} for r in read_csv(OUT / "surprise_control.csv")]
    surp_summary = json.load(open(OUT / "surprise_summary.json"))
    eps = {(r["ticker"], r["label"]): r for r in read_csv(ROOT / "data" / "eps_surprise.csv")}
    for c in calls:
        e = eps.get((c["t"], c["label"]))
        if e:
            c["epsEst"], c["epsAct"], c["epsSurp"] = num(e["eps_est"]), num(e["eps_act"]), num(e["surprise_pct"])

    data = {
        "companies": {t: {"name": v["name"], "sector": v["sector"]} for t, v in config.COMPANIES.items()},
        "slots": slots,
        "calls": calls, "missing": missing, "fits": fits,
        "regs": {
            "fe1": reg("ar_1d ~ sentiment (company fixed effects)"),
            "fe5": reg("ar_5d ~ sentiment (company fixed effects)"),
            "pool1": reg("ar_1d ~ sentiment (pooled)"),
            "pool5": reg("ar_5d ~ sentiment (pooled)"),
            "def1": reg("ar_1d ~ defensiveness (company FE)"),
            "hedge1": reg("ar_1d ~ hedge density (company FE)"),
        },
        "terciles": terc, "corr": corr, "robust": rob, "summary": summary,
        "surprise": surp_rows, "surpSummary": surp_summary,
        "hedgeWords": config.HEDGE_WORDS,
    }
    return data


def main():
    data = build()
    blob = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    body = (SITE / "app.html").read_text().replace("/*__DATA__*/null", blob)
    (SITE / "artifact.html").write_text(body)  # fragment used for the private preview
    head = (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
        f"<meta name=\"description\" content=\"{DESC}\">\n"
        f"<meta name=\"author\" content=\"{AUTHOR}\">\n"
        "<meta name=\"theme-color\" content=\"#0c100e\">\n"
        f"<link rel=\"canonical\" href=\"{SITE_URL}/\">\n"
        "<meta property=\"og:type\" content=\"website\">\n"
        f"<meta property=\"og:title\" content=\"{TITLE}\">\n"
        f"<meta property=\"og:description\" content=\"{DESC}\">\n"
        f"<meta property=\"og:url\" content=\"{SITE_URL}/\">\n"
        f"<meta property=\"og:image\" content=\"{SITE_URL}/og.png\">\n"
        "<meta property=\"og:image:width\" content=\"1200\">\n<meta property=\"og:image:height\" content=\"630\">\n"
        "<meta name=\"twitter:card\" content=\"summary_large_image\">\n"
        f"<meta name=\"twitter:title\" content=\"{TITLE}\">\n"
        f"<meta name=\"twitter:description\" content=\"{DESC}\">\n"
        f"<meta name=\"twitter:image\" content=\"{SITE_URL}/og.png\">\n"
        "</head>\n<body>\n"
    )
    # Move the page's own <title>, meta and font links into <head> for the standalone site.
    cut = body.index("<style>")
    head_extra = body[:cut].replace("<title>Earnings Call Tone</title>", f"<title>Earnings Call Tone \u00b7 {AUTHOR}</title>")
    head = head.replace("</head>", head_extra + "</head>")
    (SITE / "index.html").write_text(head + body[cut:] + "\n</body>\n</html>\n")
    print(f"wrote site/index.html ({len(blob)/1024:.0f} KB of data, {len(data['calls'])} calls)")


if __name__ == "__main__":
    main()
