"""Render docs/case_study.pdf (one page, US Letter) from the pipeline outputs.

    python docs/build_case_study.py      # needs Node + Playwright for the PDF step
"""
import json, subprocess, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT, DOCS = ROOT / "output", ROOT / "docs"
SITE_URL = "guild-sketch.github.io/earnings-call-sentiment"

df = pd.read_csv(OUT / "scored_dataset.csv")
reg = pd.read_csv(OUT / "regressions.csv").set_index("model")
sc = pd.read_csv(OUT / "surprise_control.csv")
terc = pd.read_csv(OUT / "terciles.csv").set_index("tercile")
summ = json.load(open(OUT / "summary.json"))
ss = json.load(open(OUT / "surprise_summary.json"))
rob = pd.read_csv(OUT / "robustness.csv")

fe1 = reg.loc["ar_1d ~ sentiment (company fixed effects)"]
fe5 = reg.loc["ar_5d ~ sentiment (company fixed effects)"]
ctl = sc[(sc.y == "ar_1d") & (sc.model == "tone, controlling for surprise")].iloc[0]
so = sc[(sc.y == "ar_1d") & (sc.model == "surprise only")].iloc[0]
tn, tc = terc.loc["Most nervous"], terc.loc["Most confident"]
loo = rob[(rob.y == "ar_1d") & rob.model.str.startswith("drop")]

pc = lambda x, d=1: f"{x*100:+.1f}%".replace("-", "−")
ppf = lambda x: f"{x*100:+.1f} pp".replace("-", "−")
pv = lambda p: "< 0.01" if p < 0.01 else f"{p:.2f}"

# Chart: next-day excess return per call, ordered by within-company tone.
d = df.sort_values("sentiment_w", kind="mergesort").reset_index(drop=True)
W, H, mid = 700, 118, 60
mx = d.ar_1d.abs().max()
bw = W / len(d)
bars = "".join(
    f'<rect x="{i*bw+bw*.18:.1f}" y="{(mid - abs(v)/mx*52) if v >= 0 else mid:.1f}" width="{bw*.64:.1f}" '
    f'height="{max(1.5, abs(v)/mx*52):.1f}" fill="{"#1a9e6a" if v >= 0 else "#d9553f"}"/>'
    for i, v in enumerate(d.ar_1d))
n0 = int(tn.n); n1 = n0 + int(terc.loc["Middle"].n)
band = f'<rect x="{n0*bw:.1f}" y="0" width="{(n1-n0)*bw:.1f}" height="{H}" fill="#eef1ef"/>'
labels = "".join(f'<text x="{x:.1f}" y="10" text-anchor="middle">{t}</text>' for x, t in [
    (n0*bw/2, f"most nervous · avg {pc(tn.mean_ar_1d)}"), ((n0+n1)*bw/2, "middle"),
    ((n1+len(d))*bw/2, f"most confident · avg {pc(tc.mean_ar_1d)}")])
svg = (f'<svg viewBox="0 -4 {W} {H+4}" width="100%">{band}<line x1="0" x2="{W}" y1="{mid}" y2="{mid}" stroke="#9aa59f"/>'
       f'{bars}{labels}</svg>')

html = f"""<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&family=JetBrains+Mono:wght@500;700&display=swap">
<style>
@page {{ size: Letter; margin: 0.4in 0.5in; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font: 9pt/1.4 "IBM Plex Sans", sans-serif; color: #17201b; }}
.mono, h1, h2, .tag {{ font-family: "JetBrains Mono", monospace; }}
header {{ display: flex; justify-content: space-between; align-items: baseline; border-bottom: 2px solid #17201b; padding-bottom: 6px; }}
.tag {{ background: #17201b; color: #ffc857; padding: 1px 7px; font-weight: 700; font-size: 9pt; }}
.meta {{ font: 8pt "JetBrains Mono", monospace; color: #5b6b62; }}
h1 {{ font-size: 18pt; line-height: 1.15; margin: 10px 0 3px; }} h1 b {{ color: #1a9e6a; }}
.sub {{ color: #44524a; font-size: 10pt; margin: 0 0 10px; }}
h2 {{ font-size: 9pt; text-transform: uppercase; letter-spacing: .06em; color: #1a9e6a; margin: 9px 0 3px; }}
.grid {{ display: grid; grid-template-columns: minmax(0,1fr) minmax(0,1fr); gap: 0 24px; }}
p {{ margin: 0 0 6px; }} ul {{ margin: 0; padding-left: 15px; }} li {{ margin-bottom: 2px; }}
.kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin: 8px 0 4px; }}
.kpi {{ border: 1px solid #cfd8d2; padding: 7px 9px; }}
.kpi b {{ display: block; font: 700 15pt/1.1 "JetBrains Mono", monospace; }}
.kpi span {{ font-size: 7.8pt; color: #4a5a51; line-height: 1.3; display: block; margin-top: 3px; }}
.neg {{ color: #d9553f; }} .pos {{ color: #1a9e6a; }}
table {{ width: 100%; border-collapse: collapse; font-size: 8.4pt; }}
td, th {{ padding: 3px 0; border-bottom: 1px dotted #cfd8d2; text-align: left; }} td.r, th.r {{ text-align: right; font-family: "JetBrains Mono", monospace; }}
th {{ font-weight: 600; color: #4a5a51; font-size: 7.8pt; }}
.chart {{ border: 1px solid #cfd8d2; padding: 6px 8px 2px; margin-top: 6px; }}
.chart svg text {{ font: 7.5pt "JetBrains Mono", monospace; fill: #4a5a51; }}
.cap {{ font-size: 7.6pt; color: #5b6b62; margin-top: 2px; }}
footer {{ margin-top: 10px; border-top: 1px solid #cfd8d2; padding-top: 5px; font: 7.6pt "JetBrains Mono", monospace; color: #5b6b62; display: flex; justify-content: space-between; }}
</style></head><body>
<header><span class="tag">Stryder Bateman</span><span class="meta">case study · earnings-call-tone · December 2026</span></header>
<h1>Does a nervous earnings call <b>sink the stock?</b></h1>
<p class="sub">An LLM pipeline that scores management tone on earnings calls and tests it against the market's reaction.</p>

<div class="kpis">
 <div class="kpi"><b class="neg">{pc(tn.mean_ar_1d)}</b><span>avg next-day excess return, most nervous third ({round(tn.pct_negative_1d*tn.n)} of {int(tn.n)} fell)</span></div>
 <div class="kpi"><b>{ppf(fe1.coef)}</b><span>next-day return per sentiment point, within company (permutation p {pv(fe1.perm_p)})</span></div>
 <div class="kpi"><b>{ppf(ctl.coef)}</b><span>same slope after controlling for the EPS surprise (permutation p = {pv(ctl.perm_p)})</span></div>
 <div class="kpi"><b>{summ['n_calls']}</b><span>calls scored across 10 large caps in different sectors, Dec 2025 to Nov 2026</span></div>
</div>

<div class="grid">
<div>
<h2>// Problem</h2>
<p>Every quarter, buy-side analysts listen to earnings calls and judge whether management sounds confident or worried. It is slow, subjective and hard to scale. This project asks whether that judgment can be automated, and whether it carries information about the stock's reaction.</p>
<h2>// Approach</h2>
<ul>
<li><b>Data:</b> last four calls for AAPL, MSFT, AMZN, JPM, JNJ, XOM, KO, WMT, CAT and NKE (34 of 40 transcripts available). Daily prices from Yahoo Finance.</li>
<li><b>Scoring:</b> Claude scores each transcript with a fixed buy-side analyst prompt: sentiment 0–10, tone mix, Q&amp;A defensiveness, guidance direction and the most cautious quotes. Outputs are validated, hedge words recounted in code, and quotes checked against the text. Scorers never see returns.</li>
<li><b>Reaction:</b> stock return minus the S&amp;P 500 (SPY) on the first session after the call, and over five sessions.</li>
<li><b>Tests:</b> regression with company fixed effects (is a call more nervous than <i>that company's</i> norm?), a 10,000-shuffle permutation test, leave-one-company-out checks, and an EPS-surprise control using consensus vs. reported EPS.</li>
</ul>
</div>
<div>
<h2>// Results</h2>
<table>
<tr><th>Test (next-day excess return)</th><th class="r">Slope</th><th class="r">p</th></tr>
<tr><td>Tone, within company (headline)</td><td class="r">{ppf(fe1.coef)}</td><td class="r">{pv(fe1.perm_p)}</td></tr>
<tr><td>+ EPS-surprise control</td><td class="r">{ppf(ctl.coef)}</td><td class="r">{pv(ctl.perm_p)}</td></tr>
<tr><td>EPS surprise alone</td><td class="r">n.s.</td><td class="r">{so.p:.2f}</td></tr>
<tr><td>Tone, 5-day window</td><td class="r">{ppf(fe5.coef)}</td><td class="r">{pv(fe5.perm_p)}</td></tr>
<tr><td>Drop any one company (range)</td><td class="r">+{loo.coef.min()*100:.1f} to +{loo.coef.max()*100:.1f}</td><td class="r">&lt; 0.05</td></tr>
</table>
<p style="margin-top:6px">Calls that sound more nervous than the company's norm are followed by weaker next-day reactions. Tone and the EPS surprise are nearly uncorrelated (r = {ss['within_r_sentiment_surprise']:.2f}), so tone is not just a proxy for the beat: it explains about {round(ss['partial_r2_tone_given_surprise']*100)}% of the next-day variation the surprise leaves unexplained. The effect does not keep growing after day one, so it reads the call rather than offering a trade.</p>
</div>
</div>

<div class="chart">{svg}<div class="cap">Each bar is one call, ordered from most nervous to most confident relative to the company's norm. Bar height: next-day return minus the S&amp;P 500.</div></div>

<div class="grid">
<div>
<h2>// Limits</h2>
<ul>
<li>34 calls: the smallest reliably detectable correlation is about {summ['min_detectable_spearman_80pct_power']:.2f}. A promising first result, not a trading signal.</li>
<li>About 20 specifications were run. The headline holds under a permutation test and at both horizons, but chance can't be ruled out.</li>
<li>EPS is a blunt summary of the news ({round(ss['share_beat']*ss['n'])} of {ss['n']} calls beat); revenue and guidance surprises are not yet controlled for.</li>
</ul>
</div>
<div>
<h2>// Next steps</h2>
<ul>
<li>Scale to several hundred calls via the scoring API so the test has real power.</li>
<li>Add revenue and guidance surprises; score prepared remarks and Q&amp;A separately.</li>
<li>Track tone changes quarter over quarter as a separate signal.</li>
</ul>
<h2>// Stack</h2>
<p class="mono" style="font-size:8pt">Python · pandas · statsmodels · Claude API · yfinance · static HTML/SVG dashboard</p>
</div>
</div>
<footer><span>Live dashboard: {SITE_URL}</span><span>Code and data: github.com/guild-sketch/earnings-call-sentiment</span></footer>
</body></html>"""
(DOCS / "case_study.html").write_text(html)
js = f"""const {{ chromium }} = require('playwright');
(async () => {{ const b = await chromium.launch(); const p = await b.newPage();
await p.goto('file://{DOCS / "case_study.html"}'); await p.waitForTimeout(1500);
await p.pdf({{ path: '{DOCS / "case_study.pdf"}', format: 'Letter', printBackground: true, preferCSSPageSize: true }});
await b.close(); }})();"""
(DOCS / "_pdf.js").write_text(js)
subprocess.run(["node", str(DOCS / "_pdf.js")], check=True)
(DOCS / "_pdf.js").unlink()
print("wrote docs/case_study.pdf")
