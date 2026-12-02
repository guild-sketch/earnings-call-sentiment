"""Universe, transcript sources, and the verbatim scoring prompt.

Companies: 10 large-cap US names, one or two per sector, so results are not
just "big tech in 2026".  Quarters: the four most recent reported calls as of
Dec 2026 (fiscal labels differ by company; we key on the call date).

Transcript source: The Motley Fool's free public transcripts (fool.com).
URLs below were located by web search on 2026-12-02.  A value of None means the
URL was not found by search; fetch_transcripts.py tries to discover it from
fool.com's transcript listing pages.
"""

COMPANIES = {
    "AAPL": {"name": "Apple", "sector": "Tech hardware", "fool_slug": "apple"},
    "MSFT": {"name": "Microsoft", "sector": "Software", "fool_slug": "microsoft"},
    "AMZN": {"name": "Amazon", "sector": "E-commerce / cloud", "fool_slug": "amazon"},
    "JPM":  {"name": "JPMorgan Chase", "sector": "Banks", "fool_slug": "jpmorgan"},
    "JNJ":  {"name": "Johnson & Johnson", "sector": "Healthcare", "fool_slug": "johnson"},
    "XOM":  {"name": "ExxonMobil", "sector": "Energy", "fool_slug": "exxon"},
    "KO":   {"name": "Coca-Cola", "sector": "Consumer staples", "fool_slug": "coca-cola"},
    "WMT":  {"name": "Walmart", "sector": "Retail", "fool_slug": "walmart"},
    "CAT":  {"name": "Caterpillar", "sector": "Industrials", "fool_slug": "caterpillar"},
    "NKE":  {"name": "Nike", "sector": "Consumer discretionary", "fool_slug": "nike"},
}

MARKET_TICKER = "SPY"

# (ticker, fiscal label) -> fool.com URL.  The URL date is the PUBLISH date,
# which can lag the call by days; the true call date is parsed from the page.
F = "https://www.fool.com/earnings/call-transcripts/"
TRANSCRIPTS = {
    ("AAPL", "FQ1-2026"): F + "2026/01/29/apple-aapl-q1-2026-earnings-call-transcript/",
    ("AAPL", "FQ2-2026"): F + "2026/04/30/apple-aapl-q2-2026-earnings-call-transcript/",
    ("AAPL", "FQ3-2026"): F + "2026/08/07/apple-aapl-q3-2026-earnings-call-transcript/",
    ("AAPL", "FQ4-2026"): F + "2026/11/02/apple-aapl-q4-2026-earnings-call-transcript/",

    ("MSFT", "FQ2-2026"): F + "2026/01/28/microsoft-msft-q2-2026-earnings-call-transcript/",
    ("MSFT", "FQ3-2026"): F + "2026/04/29/microsoft-msft-q3-2026-earnings-transcript/",
    ("MSFT", "FQ4-2026"): F + "2026/08/07/microsoft-msft-q4-2026-earnings-call-transcript/",
    ("MSFT", "FQ1-2027"): F + "2026/10/29/microsoft-msft-q1-2027-earnings-call-transcript/",

    ("AMZN", "Q4-2025"): F + "2026/02/05/amazon-amzn-q4-2025-earnings-call-transcript/",
    ("AMZN", "Q1-2026"): F + "2026/04/29/amazon-amzn-q1-2026-earnings-call-transcript/",
    ("AMZN", "Q2-2026"): F + "2026/08/07/amazon-amzn-q2-2026-earnings-call-transcript/",
    ("AMZN", "Q3-2026"): F + "2026/10/30/amazon-amzn-q3-2026-earnings-call-transcript/",

    ("JPM", "Q4-2025"): F + "2026/01/15/j-p-morgan-chase-jpm-q4-2025-earnings-call-transcript/",
    ("JPM", "Q1-2026"): F + "2026/04/21/jpmorgan-jpm-q1-2026-earnings-call-transcript/",
    ("JPM", "Q2-2026"): F + "2026/07/22/jpmorgan-chase-jpm-q2-2026-earnings-call-transcript/",
    ("JPM", "Q3-2026"): F + "2026/10/13/jpmorgan-chase-jpm-q3-2026-earnings-call-transcript/",

    ("JNJ", "Q4-2025"): F + "2026/01/21/johnson-johnson-jnj-earnings-call-transcript/",
    ("JNJ", "Q1-2026"): None,
    ("JNJ", "Q2-2026"): None,
    ("JNJ", "Q3-2026"): F + "2026/10/13/jj-jnj-q3-2026-earnings-call-transcript/",

    ("XOM", "Q4-2025"): F + "2026/01/30/exxon-mobil-xom-q4-2025-earnings-call-transcript/",
    ("XOM", "Q1-2026"): F + "2026/05/01/exxonmobil-xom-q1-2026-earnings-transcript/",
    ("XOM", "Q2-2026"): None,
    ("XOM", "Q3-2026"): F + "2026/10/30/exxonmobil-xom-q3-2026-earnings-call-transcript/",

    ("KO", "Q4-2025"): F + "2026/02/10/coca-cola-ko-q4-2025-earnings-call-transcript/",
    ("KO", "Q1-2026"): F + "2026/04/28/coca-cola-ko-q1-2026-earnings-transcript/",
    ("KO", "Q2-2026"): None,
    ("KO", "Q3-2026"): F + "2026/10/27/coca-cola-ko-q3-2026-earnings-call-transcript/",

    ("WMT", "FQ4-2026"): F + "2026/02/19/walmart-wmt-q4-2026-earnings-call-transcript/",
    ("WMT", "FQ1-2027"): F + "2026/05/21/walmart-wmt-q1-2027-earnings-transcript/",
    ("WMT", "FQ2-2027"): F + "2026/08/27/walmart-wmt-q2-2027-earnings-call-transcript/",
    ("WMT", "FQ3-2027"): F + "2026/11/19/walmart-wmt-q3-2027-earnings-call-transcript/",

    ("CAT", "Q4-2025"): F + "2026/01/29/caterpillar-cat-q4-2025-earnings-call-transcript/",
    ("CAT", "Q1-2026"): F + "2026/04/30/caterpillar-cat-q1-2026-earnings-transcript/",
    ("CAT", "Q2-2026"): F + "2026/08/11/caterpillar-cat-q2-2026-earnings-call-transcript/",
    ("CAT", "Q3-2026"): F + "2026/10/29/caterpillar-cat-q3-2026-earnings-call-transcript/",

    ("NKE", "FQ2-2026"): None,
    ("NKE", "FQ3-2026"): F + "2026/04/01/nike-nke-q3-2026-earnings-call-transcript/",
    ("NKE", "FQ4-2026"): None,
    ("NKE", "FQ1-2027"): F + "2026/10/02/nike-nke-q1-2027-earnings-call-transcript/",
}

# Approximate call months, used only to discover missing URLs.
DISCOVERY_HINTS = {
    ("JNJ", "Q1-2026"): ("2026-04", "q1-2026"),
    ("JNJ", "Q2-2026"): ("2026-07", "q2-2026"),
    ("XOM", "Q2-2026"): ("2026-08", "q2-2026"),
    ("KO", "Q2-2026"):  ("2026-07", "q2-2026"),
    ("NKE", "FQ2-2026"): ("2025-12", "q2-2026"),
    ("NKE", "FQ4-2026"): ("2026-06", "q4-2026"),
}

HEDGE_WORDS = ["challenging", "headwinds", "softness", "uncertainty", "cautious",
               "normalization", "elongated", "mixed", "choppy", "transitory"]

# The analyst scoring prompt is kept private and is not in this repository.
# Put it in scoring_prompt.txt (git-ignored) or the SCORING_PROMPT environment variable.
# It must ask for JSON with the fields validated in score.py (see ENUMS below and README.md).
import os as _os
from pathlib import Path as _Path

_PROMPT_FILE = _Path(__file__).parent / "scoring_prompt.txt"
SCORING_PROMPT = _os.environ.get("SCORING_PROMPT") or (
    _PROMPT_FILE.read_text().strip() if _PROMPT_FILE.exists() else None)

ENUMS = {
    "guidance_direction": {"raised", "reaffirmed", "lowered", "withdrawn", "not_provided"},
    "capex_tone": {"accelerating", "maintained", "decelerating", "paused"},
    "forward_looking_specificity": {"quantitative_guidance", "qualitative_only", "refused_to_guide"},
}
