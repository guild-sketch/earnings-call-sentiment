"""Download fool.com transcripts, extract clean text, call date/time, and Q&A split.

Output per call:
  data/transcripts/{TICKER}_{LABEL}.txt   full transcript text
  data/transcripts/{TICKER}_{LABEL}.json  metadata (url, call_date, call_time_et, word counts)

Usage: python fetch_transcripts.py [--force]
"""
import json, re, sys, time
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from config import TRANSCRIPTS, DISCOVERY_HINTS, COMPANIES

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "transcripts"
OUT.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (research script; earnings-sentiment)"}
LISTING = "https://www.fool.com/earnings-call-transcripts/page/{n}/"


def get(url, tries=4):
    for i in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=30)
            if r.status_code == 200:
                return r.text
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"failed to fetch {url}")


def discover(missing, max_pages=60):
    """Scan fool.com listing pages for transcript links matching ticker + quarter."""
    found = {}
    for n in range(1, max_pages + 1):
        html = get(LISTING.format(n=n))
        if not html:
            break
        links = set(re.findall(r'href="(/earnings/call-transcripts/\d{4}/\d{2}/\d{2}/[^"]+)"', html))
        for key, (month, qslug) in DISCOVERY_HINTS.items():
            if key not in missing or key in found:
                continue
            tic = key[0].lower()
            for l in links:
                if f"-{tic}-" in l and qslug in l:
                    found[key] = "https://www.fool.com" + l
        oldest = sorted(re.findall(r"/earnings/call-transcripts/(\d{4}/\d{2})/", html))
        if len(found) == len(missing) or (oldest and oldest[0].replace("/", "-") < "2025-11"):
            break
        time.sleep(1)
    return found


DATE_RX = re.compile(
    r"(?:DATE|Date)\s*[:\n]?\s*(?:(?:Mon|Tue|Tues|Wed|Thu|Thur|Thurs|Fri|Sat|Sun)[a-z]*\.?,?\s+)?"
    r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.? \d{1,2}, \d{4})"
    r"(?:,?(?: at)? (\d{1,2}(?::\d{2})? ?[ap]\.?m\.?) ?(ET|EST|EDT|PT|PST|PDT|CT|CST|CDT)?)?",
    re.I,
)


def parse_date(s):
    s = s.replace("Sept", "Sep").replace(".", "")
    for fmt in ("%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    return None


def to_et_24h(t, tz):
    """'5:30 pm' + tz -> 'HH:MM' Eastern."""
    if not t:
        return None
    t = t.lower().replace(".", "").replace(" ", "")
    m = re.match(r"(\d{1,2})(?::(\d{2}))?([ap])m", t)
    if not m:
        return None
    h, mi = int(m.group(1)) % 12, int(m.group(2) or 0)
    if m.group(3) == "p":
        h += 12
    shift = {"P": 3, "C": 1}.get((tz or "E")[0].upper(), 0)
    return f"{h + shift:02d}:{mi:02d}"


def extract(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "aside", "form"]):
        tag.decompose()
    body = (soup.select_one("div.article-body") or soup.select_one("div#article-body")
            or soup.select_one("article") or soup.body)
    paras = [p.get_text(" ", strip=True) for p in body.find_all(["p", "h2", "h3", "li"])]
    text = "\n".join(p for p in paras if p)
    # Trim boilerplate after the transcript ends.
    for end in ("Should you invest", "Should you buy stock in", "This article is a transcript"):
        i = text.find(end)
        if i > 2000:
            text = text[:i]
    m = DATE_RX.search(text)
    call_date = parse_date(m.group(1)) if m else None
    call_time = to_et_24h(m.group(2), m.group(3)) if m else None
    # Keep only the call itself: drop the Fool-written takeaways/risks/summary/glossary,
    # which are editorial and would contaminate tone scores.
    k = text.find("Full Conference Call Transcript")
    if k >= 0:
        text = text[k + len("Full Conference Call Transcript"):].lstrip()
    # Q&A starts at the first operator Q&A cue.
    qa = re.search(r"(question-and-answer|questions? and answers?|Q&A session|first question)", text, re.I)
    qa_start = qa.start() if qa else None
    return text, call_date, call_time, qa_start


def main(force=False):
    urls = dict(TRANSCRIPTS)
    missing = [k for k, v in urls.items() if v is None]
    if missing and "--discover" in sys.argv:
        print(f"Discovering {len(missing)} missing URLs from fool.com listings...")
        urls.update(discover(set(missing)))
    report = []
    for (tic, label), url in sorted(urls.items()):
        stem = f"{tic}_{label}"
        meta_path = OUT / f"{stem}.json"
        if meta_path.exists() and not force:
            report.append(json.loads(meta_path.read_text()))
            continue
        if not url:
            print(f"  MISSING  {stem}: no URL found")
            report.append({"ticker": tic, "label": label, "status": "missing_url"})
            continue
        html = get(url)
        if not html:
            print(f"  404      {stem}: {url}")
            report.append({"ticker": tic, "label": label, "url": url, "status": "404"})
            continue
        text, call_date, call_time, qa_start = extract(html)
        words = len(text.split())
        url_date = re.search(r"/(\d{4})/(\d{2})/(\d{2})/", url).groups()
        meta = {
            "ticker": tic, "label": label, "company": COMPANIES[tic]["name"], "url": url,
            "call_date": str(call_date) if call_date else None,
            "call_time_et": call_time,
            "url_publish_date": "-".join(url_date),
            "words": words,
            "qa_words": len(text[qa_start:].split()) if qa_start else 0,
            "has_qa": qa_start is not None,
            "status": "ok" if words > 2500 and call_date else "check",
        }
        (OUT / f"{stem}.txt").write_text(text)
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"  {meta['status']:8} {stem}: {words} words, call {call_date} {call_time} ET, Q&A={meta['has_qa']}")
        report.append(meta)
        time.sleep(1.5)
    # Newer fool.com pages omit the call time. Pre- vs post-close is all the return
    # windows need, and each company here keeps a fixed slot, so borrow the time
    # from the same company's other calls in the set and flag it.
    for r in report:
        if r.get("call_date") and not r.get("call_time_et"):
            known = sorted({x["call_time_et"] for x in report
                            if x.get("ticker") == r["ticker"] and x.get("call_time_et")})
            if len(known) >= 1:
                same_side = len({t >= "16:00" for t in known}) == 1
                r["call_time_et"] = known[0] if same_side else None
                r["call_time_source"] = "company_schedule" if same_side else "unknown"
                (OUT / f"{r['ticker']}_{r['label']}.json").write_text(json.dumps(r, indent=2))
    (ROOT / "data" / "transcript_manifest.json").write_text(json.dumps(report, indent=2))
    ok = sum(1 for r in report if r.get("status") == "ok")
    print(f"\n{ok}/{len(report)} transcripts OK. Rows marked 'check' need a manual look.")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
