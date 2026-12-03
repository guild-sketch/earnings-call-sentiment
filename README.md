# Earnings Call Tone

By **Stryder Bateman**

**Does a nervous-sounding earnings call precede a falling share price?**

This project scores earnings call transcripts for management tone with a language model, then tests
those scores against the stock's reaction relative to the S&P 500. It automates a judgment that
buy-side analysts make by hand every quarter.

**Live dashboard:** https://guild-sketch.github.io/earnings-call-sentiment/

![Share card](site/og.png)

![Sentiment vs. next-day return](output/fig1_sentiment_vs_return.png)

## Result

34 calls from 10 large-cap US companies (Dec 2025 to Nov 2026).

| Test | Estimate | p-value |
|---|---|---|
| Next-day return per sentiment point, within company | +5.2 pp (95% CI +1.5 to +9.0) | 0.007 robust SE, < 0.01 permutation |
| Same, controlling for the EPS surprise | +5.0 pp (95% CI +1.4 to +8.7) | 0.007 robust SE, 0.01 permutation |
| EPS surprise alone (within company) | not significant | 0.14 |
| Same, 5-day window | +6.1 pp | 0.05 permutation |
| Most nervous third of calls (relative to company norm) | -4.2% avg next-day excess return, 11 of 12 fell | |
| Most confident third | +0.8%, 3 of 11 fell | |
| Drift over the following 4 trading days | none | 0.61 |

A call that sounds more nervous than that company's usual tone is followed by a weaker next-day
reaction, and the effect holds when each company is dropped in turn
(`output/robustness.csv`). It does not keep growing after the reaction day.

**Is tone just a proxy for the earnings beat?** No, at least not for the EPS beat. Within each company,
tone and the EPS surprise are almost uncorrelated (r = 0.06), and adding the surprise as a control
barely moves the tone slope (+5.2 to +5.0 pp). It survives a rank-based surprise measure, an added
guidance control and dropping two calls with one-off GAAP items (`output/surprise_control.csv`).

### How far to trust it

* **Small sample.** With 34 calls the smallest reliably detectable correlation is about 0.47, much
  larger than effects in published research. Treat this as a working pipeline and a promising
  first result, not as evidence of a tradable signal.
* **EPS is not all the news.** The result survives an EPS-surprise control, but 28 of 34 calls beat
  consensus, so EPS is a blunt summary of the quarter. Revenue, margin and guidance surprises are not
  controlled for beyond the model's guidance label, and Yahoo's reported EPS mixes in GAAP one-offs
  for a few calls (AMZN Q2-2026, XOM Q1-2026; results hold without them).
* **Many tests.** About 20 specifications were run. The headline survives a within-company
  permutation test and has the same sign at 1 and 5 days, but chance cannot be ruled out.
* **Model knowledge.** On the 12 calls after the scoring model's training data ends, the slope is
  similar (+7.0 pp) but not significant on its own (permutation p = 0.15).
* **Missing calls.** 6 of the 40 targeted transcripts were not available from the source and are
  reported as missing rather than substituted.

## How it works

1. **Transcripts** (`fetch_transcripts.py`): the last four calls for AAPL, MSFT, AMZN, JPM, JNJ, XOM,
   KO, WMT, CAT and NKE from The Motley Fool's free transcripts. The real call date and time are
   parsed from each transcript header, and Fool's editorial summary sections are stripped.
2. **Scoring** (`score.py`): each transcript is scored with a fixed buy-side analyst prompt
   (kept private; supply your own in `scoring_prompt.txt`). Fields: sentiment 0 to 10, tone mix, hedge
   words, guidance direction, capex tone, Q&A defensiveness, the three most cautious quotes,
   forward-looking specificity and the biggest narrative shift vs. the prior quarter. Outputs are
   validated (enums, tone sums), hedge words are recounted in code, and quotes are checked against
   the transcript text. Scorers never see returns.
3. **Returns** (`prices_returns.py`): Yahoo Finance adjusted closes. After-close calls react on the
   next session, pre-market calls on the call day. Excess return = stock minus SPY (beta of 1).
4. **Analysis** (`analyze.py`): pooled OLS and company fixed effects with HC1 robust errors, a
   10,000-shuffle within-company permutation test, Spearman correlations, tercile split, and a
   robustness table (leave-one-company-out, winsorized, pre/post model cutoff, guidance control).
5. **Earnings-surprise control** (`fetch_surprises.py`, `surprise_control.py`): consensus and reported
   EPS from Yahoo Finance, surprise scaled by the pre-call share price and winsorized, added to the
   fixed-effects regression. Permutation p-values use the Freedman-Lane method.

## Run it

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...       # optional; without it, prompts are exported for manual scoring
# the scoring prompt is not included: put your own in scoring_prompt.txt (same output fields)
./run_all.sh
python analyze.py --robustness
python fetch_surprises.py && python surprise_control.py
python site/build_site.py          # rebuilds the dashboard from output/
```

Full transcript text is not committed (it belongs to the source); `fetch_transcripts.py` downloads
it locally. The repository includes transcript metadata and URLs, every model score, the event
returns and all analysis outputs.

## Repository layout

```
config.py              universe, transcript URLs, prompt loader
fetch_transcripts.py   download and clean transcripts
score.py               LLM scoring, validation, hedge recount, quote check
prices_returns.py      event windows and market-adjusted returns
analyze.py             regressions, permutation tests, charts
fetch_surprises.py     consensus vs. reported EPS per call
surprise_control.py    tone regression with an earnings-surprise control
data/scores/           raw and validated model output per call
data/event_returns.csv
output/                scored_dataset.csv, regressions, robustness, charts
site/                  static dashboard (index.html is self-contained; deploy this folder)
```

## Next steps

* Scale to several hundred calls so the test has real power.
* Add revenue and guidance surprises, not just EPS.
* Score prepared remarks and Q&A separately; unscripted answers may carry more signal.

## Sources

Transcripts: The Motley Fool. Prices: Yahoo Finance via `yfinance`. Scoring: Claude (Anthropic).
Short quotes are reproduced for commentary and analysis; follow the per-call links for full text.

MIT licensed.
