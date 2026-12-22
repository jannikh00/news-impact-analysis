"""Prompt, output validation and the parallel run loop shared by llm_classifier.py and rag_classifier.py.

The two classifiers send the *same* system prompt and the *same* target block;
RAG only adds a context block. Generation settings come from
common/llm_client.GENERATION for both. So any difference between them is due
to the retrieved headlines.

Leakage rules enforced here
- The true IIS of the target is never part of a prompt (``build_target_block``
  only receives company, ticker and headlines).
- No absolute dates are shown: the target has no date, context headlines are
  shown as "N days earlier". This limits look-ahead bias from the LLM's own
  pretraining (it might remember how a stock moved on a given 2018 day).
- The base rates quoted in the prompt come from the **training** events only.

Output contract: one JSON object {"impact_score": <int -3..3>, "reason": "<= 25 words"}.
Validation: integer (or integral number / "+2"-style string) in -3..3. If the
first reply is invalid (no JSON, out of range, empty because the reasoning used
up the token budget), one corrective follow-up call is made. If that is invalid
too, the **fallback rule** predicts 0 (the neutral, most frequent class). Every
retry and fallback is counted and stored per event.
"""

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from common import llm_client
from common.config import IIS_CLASSES

COMPANY_NAMES = {
    "KR": "Kroger", "GILD": "Gilead Sciences", "VTRS": "Mylan (ticker MYL until 2020; today Viatris, VTRS)",
    "MDT": "Medtronic", "HD": "Home Depot", "FDX": "FedEx", "FCX": "Freeport-McMoRan",
    "WDC": "Western Digital", "AVGO": "Broadcom", "CSX": "CSX Corporation",
}
FALLBACK_SCORE = 0

SYSTEM_PROMPT = """You are an equity analyst. You estimate how a company's stock reacts to the news published about it on one trading day.

The reaction is measured by the Information Impact Score (IIS), defined as follows. A market model (stock return = alpha + beta x S&P 500 return, fitted on trading days t-139 .. t-20) gives the return the stock would have earned anyway. The abnormal return is the part it does not explain. The cumulative abnormal return (CAR) sums the abnormal returns of the news day and the next two trading days. The CAR is then standardized against the same company's own history of three-day abnormal returns (Z = (CAR - mean) / std), so a move counts as large relative to how much this particular stock normally moves. Z is binned into the IIS:

  -3  extremely negative   Z <= -3
  -2  strongly negative    -3 < Z <= -2
  -1  moderately negative  -2 < Z <= -1
   0  neutral / normal     -1 < Z < 1
  +1  moderately positive  1 <= Z < 2
  +2  strongly positive    2 <= Z < 3
  +3  extremely positive   Z >= 3

{base_rates}

Judge direction (good or bad news for this company's shareholders, relative to expectations) and magnitude (how surprising and material the news is). Routine coverage, opinion pieces, lists and general market commentary usually lead to 0.

Answer with exactly one JSON object and nothing else:
{{"impact_score": <one integer from -3 to 3>, "reason": "<at most 25 words>"}}"""


def base_rate_text(train_iis):
    """Share of each IIS among the training events (the only label information the prompt contains)."""
    counts = pd.Series(train_iis).value_counts(normalize=True).reindex(IIS_CLASSES, fill_value=0)
    parts = ", ".join(f"{c:+d}: {100 * p:.1f}%" for c, p in counts.items())
    return ("For calibration: in historical news days of these companies the scores were distributed as "
            f"{parts}. Most news days are neutral.")


def system_prompt(train_iis):
    return SYSTEM_PROMPT.format(base_rates=base_rate_text(train_iis))


def build_target_block(symbol, headlines):
    name = COMPANY_NAMES.get(symbol, symbol)
    lines = "\n".join(f"{i}. {h}" for i, h in enumerate(headlines, 1))
    return f"Company: {name} (ticker {symbol})\nHeadlines about the company on the news day:\n{lines}"


def parse_score(reply):
    """Validated integer score from a reply, or None."""
    obj = llm_client.extract_json(reply)
    if not isinstance(obj, dict) or "impact_score" not in obj:
        return None, None
    v = obj["impact_score"]
    try:
        f = float(str(v).replace("+", "").strip())
    except ValueError:
        return None, None
    if not f.is_integer() or int(f) not in IIS_CLASSES:
        return None, None
    return int(f), str(obj.get("reason", ""))[:300]


CORRECTION = ("Your previous answer was not a valid JSON object with an integer impact_score from -3 to 3. "
              'Reply with only {"impact_score": <integer -3..3>, "reason": "<at most 25 words>"}.')


def classify_one(sample_id, messages):
    """Ask, validate, retry once with a correction, else fall back. Returns a result dict."""
    t0 = time.time()
    r1 = llm_client.chat(messages)
    score, reason = parse_score(r1["content"])
    status, calls, usage = "ok", [r1], [r1.get("usage", {})]
    if score is None:
        follow = messages + [{"role": "assistant", "content": r1["content"] or "(empty)"},
                             {"role": "user", "content": CORRECTION}]
        r2 = llm_client.chat(follow)
        calls.append(r2)
        usage.append(r2.get("usage", {}))
        score, reason = parse_score(r2["content"])
        status = "ok_after_retry" if score is not None else "fallback"
    if score is None:
        score, reason = FALLBACK_SCORE, "fallback rule: no valid answer after one retry"
    return {"sample_id": sample_id, "pred": score, "reason": reason, "status": status,
            "llm_calls": len(calls), "cached": all(c["cached"] for c in calls),
            "finish_reason": calls[-1].get("finish_reason"),
            "completion_tokens": sum((u or {}).get("completion_tokens") or 0 for u in usage),
            "prompt_tokens": sum((u or {}).get("prompt_tokens") or 0 for u in usage),
            "seconds": round(time.time() - t0, 2)}


def run_all(jobs, workers=8, label="llm", progress_every=100):
    """jobs: list of (sample_id, messages). Runs them in parallel; returns a DataFrame in job order."""
    results, done, t0 = {}, 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(classify_one, sid, msgs): sid for sid, msgs in jobs}
        for fut in as_completed(futures):
            res = fut.result()
            results[res["sample_id"]] = res
            done += 1
            if done % progress_every == 0 or done == len(jobs):
                st = llm_client.stats()
                print(f"  [{label}] {done:>5}/{len(jobs)} classified  ({time.time() - t0:6.0f} s, "
                      f"api calls {st['api_calls']}, cache hits {st['cache_hits']}, retries {st['retries']})",
                      flush=True)
    return pd.DataFrame([results[sid] for sid, _ in jobs])


def run_summary(df, extra=None):
    """Counts for the report: statuses, fallbacks, calls and tokens."""
    s = llm_client.settings()
    return {
        "generation_settings": {k: v for k, v in s.items() if k != "base_url"},
        "endpoint": s["base_url"],
        "events": int(len(df)),
        "status_counts": {k: int(v) for k, v in df["status"].value_counts().items()},
        "fallback_count": int(df["status"].eq("fallback").sum()),
        "retry_count": int(df["status"].eq("ok_after_retry").sum()),
        "llm_calls_total": int(df["llm_calls"].sum()),
        "finish_reasons": {str(k): int(v) for k, v in df["finish_reason"].value_counts().items()},
        "completion_tokens_total": int(df["completion_tokens"].sum()),
        "prompt_tokens_total": int(df["prompt_tokens"].sum()),
        "mean_completion_tokens": float(np.round(df["completion_tokens"].mean(), 1)),
        "client_stats_this_run": llm_client.stats(),
        **(extra or {}),
    }
