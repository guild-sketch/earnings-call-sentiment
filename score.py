"""Score each transcript with the analyst prompt in config.py (verbatim, as the system prompt).

The transcript goes in the user message.  The prior quarter's transcript, when we
have it, is appended under a clearly labelled header so the model can answer
biggest_narrative_shift_vs_prior_quarter from evidence instead of guessing.

Also computes a deterministic hedge-word count in code (LLM counting is unreliable),
stored next to the model's count.

Usage:
  ANTHROPIC_API_KEY=... python score.py [--model claude-sonnet-5-5] [--force]
  python score.py --export     # writes prompts to data/prompts/ for scoring elsewhere
"""
import json, os, re, sys, time
from pathlib import Path

from config import SCORING_PROMPT, HEDGE_WORDS, ENUMS

if not SCORING_PROMPT:
    sys.exit("No scoring prompt found. Create scoring_prompt.txt or set SCORING_PROMPT (see README).")

ROOT = Path(__file__).parent
TDIR = ROOT / "data" / "transcripts"
SDIR = ROOT / "data" / "scores"
SDIR.mkdir(parents=True, exist_ok=True)
DEFAULT_MODEL = "claude-sonnet-5-5"


def hedge_counts(text):
    t = text.lower()
    per = {w: len(re.findall(rf"\b{w}\b", t)) for w in HEDGE_WORDS}
    return sum(per.values()), per


def ordered_calls():
    metas = [json.loads(p.read_text()) for p in TDIR.glob("*.json")]
    metas = [m for m in metas if m.get("status") in ("ok", "check") and m.get("call_date")]
    metas.sort(key=lambda m: (m["ticker"], m["call_date"]))
    prior = {}
    for i, m in enumerate(metas):
        prev = metas[i - 1] if i and metas[i - 1]["ticker"] == m["ticker"] else None
        prior[(m["ticker"], m["label"])] = prev
    return metas, prior


def build_user_message(m, prev):
    cur = (TDIR / f"{m['ticker']}_{m['label']}.txt").read_text()
    msg = f"EARNINGS CALL TRANSCRIPT: {m['company']} ({m['ticker']}), {m['label']}, call date {m['call_date']}\n\n{cur}"
    if prev:
        p = (TDIR / f"{prev['ticker']}_{prev['label']}.txt").read_text()
        msg += (f"\n\n=====\nPRIOR QUARTER TRANSCRIPT (context ONLY for biggest_narrative_shift_vs_prior_quarter; "
                f"score every other field from the transcript above): {prev['label']}, call date {prev['call_date']}\n\n{p}")
    else:
        msg += ("\n\n=====\nNo prior-quarter transcript supplied; infer the narrative shift only from "
                "comparisons management makes to the prior quarter within this call.")
    return msg


def validate(d):
    problems = []
    for k in ["overall_sentiment_score", "tone_breakdown", "hedge_word_count", "guidance_direction",
              "capex_tone", "q_and_a_defensiveness_score", "top_three_cautious_phrases",
              "forward_looking_specificity", "biggest_narrative_shift_vs_prior_quarter"]:
        if k not in d:
            problems.append(f"missing {k}")
    for k, allowed in ENUMS.items():
        if k in d and d[k] not in allowed:
            problems.append(f"{k}={d[k]!r} not in enum")
    tb = d.get("tone_breakdown") or {}
    vals = [v for v in tb.values() if isinstance(v, (int, float))] if isinstance(tb, dict) else []
    if vals and abs(sum(vals) - 100) > 1.5:
        problems.append(f"tone_breakdown sums to {sum(vals)}")
    return problems


def parse_json(s):
    s = s.strip()
    s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
    return json.loads(s[s.find("{"): s.rfind("}") + 1])


def score_api(model, force):
    import anthropic
    client = anthropic.Anthropic()
    metas, prior = ordered_calls()
    for m in metas:
        stem = f"{m['ticker']}_{m['label']}"
        out = SDIR / f"{stem}.json"
        if out.exists() and not force:
            continue
        msg = build_user_message(m, prior[(m["ticker"], m["label"])])
        for attempt in range(3):
            r = client.messages.create(model=model, max_tokens=2000, temperature=0,
                                       system=SCORING_PROMPT,
                                       messages=[{"role": "user", "content": msg}])
            raw = r.content[0].text
            try:
                d = parse_json(raw)
                break
            except Exception:
                time.sleep(2)
        else:
            print(f"  FAILED {stem}: unparseable output")
            continue
        total, per = hedge_counts((TDIR / f"{stem}.txt").read_text())
        rec = {"ticker": m["ticker"], "label": m["label"], "call_date": m["call_date"],
               "model": model, "had_prior_quarter": prior[(m["ticker"], m["label"])] is not None,
               "scores": d, "validation_problems": validate(d),
               "hedge_word_count_code": total, "hedge_word_breakdown_code": per}
        out.write_text(json.dumps(rec, indent=2))
        print(f"  scored {stem}: sentiment={d.get('overall_sentiment_score')} problems={rec['validation_problems']}")


def export():
    pdir = ROOT / "data" / "prompts"
    pdir.mkdir(exist_ok=True)
    metas, prior = ordered_calls()
    for m in metas:
        stem = f"{m['ticker']}_{m['label']}"
        (pdir / f"{stem}.txt").write_text("SYSTEM:\n" + SCORING_PROMPT + "\n\nUSER:\n" +
                                          build_user_message(m, prior[(m["ticker"], m["label"])]))
    print(f"wrote {len(metas)} prompts to {pdir}")


def quote_check(d, text):
    """Share of top_three_cautious_phrases whose core quote appears verbatim in the transcript."""
    norm = lambda x: re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", x.lower()))
    t = norm(text)
    found, total = 0, 0
    for q in d.get("top_three_cautious_phrases") or []:
        s = q.get("quote") or q.get("exact_quote") or q.get("text") or next(
            (v for v in q.values() if isinstance(v, str) and len(v) > 40), "") if isinstance(q, dict) else str(q)
        s = norm(s)
        if not s:
            continue
        total += 1
        # accept if any 8-word window of the quote is in the transcript (allows "..." trims)
        w = s.split()
        found += any(" ".join(w[i:i + 8]) in t for i in range(max(1, len(w) - 7)))
    return found, total


def finalize_manual():
    """Add code hedge counts + validation to score files written by hand/agents ({stem}.raw.json)."""
    metas, prior = ordered_calls()
    for m in metas:
        stem = f"{m['ticker']}_{m['label']}"
        raw = SDIR / f"{stem}.raw.json"
        if not raw.exists():
            continue
        d = parse_json(raw.read_text())
        text = (TDIR / f"{stem}.txt").read_text()
        total, per = hedge_counts(text)
        qf, qt = quote_check(d, text)
        rec = {"ticker": m["ticker"], "label": m["label"], "call_date": m["call_date"],
               "model": "claude (in-session subagent, blind to returns)", "quotes_verified": f"{qf}/{qt}", "had_prior_quarter": prior[(m["ticker"], m["label"])] is not None,
               "scores": d, "validation_problems": validate(d),
               "hedge_word_count_code": total, "hedge_word_breakdown_code": per}
        (SDIR / f"{stem}.json").write_text(json.dumps(rec, indent=2))
    print("finalized manual scores")


if __name__ == "__main__":
    a = sys.argv
    if "--export" in a:
        export()
    elif "--finalize-manual" in a:
        finalize_manual()
    else:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("ANTHROPIC_API_KEY not set. Use --export, or score via agents and run --finalize-manual.")
        model = a[a.index("--model") + 1] if "--model" in a else DEFAULT_MODEL
        score_api(model, "--force" in a)
