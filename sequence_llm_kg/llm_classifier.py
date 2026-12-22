"""LLM-only classification of financial news market impact with gpt-oss (Nautilus).

For every test event (company-day; the same 1,981 events as all other models):
1. Give the LLM the event's headlines, with the company name and ticker.
2. The system prompt explains the Information Impact Score: market model,
   3-day CAR, company-specific z-score, and the seven bins -3 .. +3 with their
   thresholds (wording from the pipeline's event-study definition), plus the training base rates.
3. Ask for a prediction as JSON {"impact_score": int, "reason": str}. The true
   score is never shown (nor any other label, nor the date).
4. Record exactly one valid category per event: invalid output -> one
   corrective retry -> fallback rule (predict 0); every case is counted.

Generation settings (identical for RAG, GraphRAG and the vector-RAG QA
baseline): common/llm_client.GENERATION - temperature 0, top_p 1, max_tokens
2048, reasoning_effort "low", model from NRP_LLM_MODEL. Responses are cached,
so re-running costs no calls.

Usage:
    python llm_classifier.py               # all 1,981 test events
    python llm_classifier.py --limit 5     # dry run on the first 5 test events (not saved as results)
    python llm_classifier.py --workers 8   # parallel requests (default 8)
"""

import argparse
import json

import pandas as pd

from common.config import METRICS_DIR, PRED_DIR, ensure_dirs
from common.data import load_events
from common.llm_classify import build_target_block, run_all, run_summary, system_prompt
from common.llm_client import settings
from common.metrics import print_summary, save_results

MODEL_NAME = "llm_only"
USER_INSTRUCTION = "Predict the Information Impact Score of this news day for the company's stock."


def build_messages(event, sys_prompt):
    user = f"{build_target_block(event['symbol'], event['headlines'])}\n\n{USER_INSTRUCTION}"
    return [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user}]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=None, help="dry run on the first N test events")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    ensure_dirs()

    events = load_events()
    train_iis = events.loc[events["split"].eq("train"), "IIS"]
    test = events[events["split"].eq("test")].reset_index(drop=True)
    if args.limit:
        test = test.head(args.limit)
    sys_prompt = system_prompt(train_iis)
    s = settings()
    print(f"gpt-oss endpoint {s['base_url']} | model {s['model']} | temperature {s['temperature']} | "
          f"top_p {s['top_p']} | max_tokens {s['max_tokens']} | reasoning_effort {s['reasoning_effort']}")
    print(f"Classifying {len(test):,} test events (LLM only, no retrieval) ...")

    jobs = [(e["sample_id"], build_messages(e, sys_prompt)) for _, e in test.iterrows()]
    print("\n--- example prompt (first test event) ---")
    print("[system]\n" + jobs[0][1][0]["content"])
    print("[user]\n" + jobs[0][1][1]["content"])
    print("--- end of example prompt ---\n")

    res = run_all(jobs, workers=args.workers, label=MODEL_NAME)
    out = test.merge(res, on="sample_id", how="left", validate="one_to_one")
    assert out["pred"].notna().all() and out["pred"].between(-3, 3).all()

    print("\nSample predictions:")
    for _, r in out.head(8).iterrows():
        print(f"  {r['sample_id']:<14} true {r['IIS']:+d}  pred {int(r['pred']):+d}  [{r['status']}]  "
              f"{r['raw_text'][:70]!r}  -> {r['reason'][:70]}")

    summary = run_summary(res)
    if args.limit:
        print(f"\nDry run only ({len(test)} events) - results not saved.")
        print(json.dumps({k: summary[k] for k in ["status_counts", "llm_calls_total", "mean_completion_tokens"]}))
        return

    m = save_results(MODEL_NAME, test, out["pred"].astype(int).to_numpy(), "LLM only (gpt-oss)", summary,
                     pred_columns={"reason": out["reason"], "status": out["status"],
                                   "completion_tokens": out["completion_tokens"]})
    (METRICS_DIR / f"{MODEL_NAME}_run.json").write_text(json.dumps(summary, indent=2))
    (PRED_DIR / f"{MODEL_NAME}_system_prompt.txt").write_text(sys_prompt)
    print_summary("LLM only (gpt-oss, no retrieval)", m,
                  note=f"  valid on first try {summary['status_counts'].get('ok', 0)}, after one retry "
                       f"{summary['retry_count']}, fallback rule (-> 0) {summary['fallback_count']}")


if __name__ == "__main__":
    main()
