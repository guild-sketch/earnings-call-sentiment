#!/usr/bin/env bash
# Full pipeline. Needs network access to www.fool.com and Yahoo Finance.
set -euo pipefail
cd "$(dirname "$0")"
pip install -q requests beautifulsoup4 yfinance pandas numpy scipy statsmodels matplotlib anthropic
python fetch_transcripts.py
python prices_returns.py
if [ -n "${ANTHROPIC_API_KEY:-}" ]; then
  python score.py
else
  python score.py --export
  echo "No ANTHROPIC_API_KEY: prompts written to data/prompts/. Score them, save each as"
  echo "data/scores/<stem>.raw.json, then run: python score.py --finalize-manual && python analyze.py"
  exit 0
fi
python analyze.py
