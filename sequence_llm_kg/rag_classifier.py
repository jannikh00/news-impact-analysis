"""RAG classification: gpt-oss + retrieved earlier headlines (FAISS vector store).

Same 1,981 test events, same labels, same system prompt, same target block and
same generation settings as llm_classifier.py; the only addition is a block of
retrieved earlier headlines. Steps:
1. Prepare the retrieval corpus: all 44,076 top-10 headlines (2009-2020), one
   headline per chunk, in date order, no labels (common/data.py, common/retrieval.py).
2. Embed them with sentence-transformers/all-MiniLM-L6-v2 and store them in a
   FAISS IndexFlatIP (exact cosine search) - built once, cached.
3. Use each target headline of the event as a query.
4. Retrieve the top K = 5 relevant earlier headlines: date filter inside FAISS
   (only headlines published strictly before the event's first headline date),
   exact and near copies of the target removed, near-duplicates among results
   removed, cosine >= 0.50, ranked by similarity. Any of the ten companies.
5. Give the target headlines + retrieved headlines (company and "N days
   earlier"; never their impact scores) to the LLM.
6. Ask for the target's impact score (JSON, validated; retry; fallback 0).
7. Record the prediction.

Hard requirements, checked in code for every event and logged:
- nothing published on or after the target's (first) headline date is retrieved
- the target headlines and copies of them are never retrieved; no duplicates
- retrieved headlines carry no label; prompts are built without any label
- "no context" cases (no earlier headline above the threshold) are counted;
  they are classified with the target alone plus the note that no relevant
  earlier headline was found.
Plus a self-check: FAISS results equal a brute-force numpy cosine search for 25 random targets.

Usage:
    python rag_classifier.py               # all 1,981 test events
    python rag_classifier.py --limit 5     # dry run, not saved
"""

import argparse
import json

import numpy as np
import pandas as pd

from common.config import METRICS_DIR, PRED_DIR, SEED, ensure_dirs
from common.data import load_events
from common.llm_classify import build_target_block, run_all, run_summary, system_prompt
from common.llm_client import settings
from common.metrics import print_summary, save_results
from common.retrieval import (EMBED_MODEL, K, NEAR_COPY, SIM_THRESHOLD, HeadlineRetriever, embed_texts,
                              normalize)

MODEL_NAME = "rag"
USER_INSTRUCTION = "Predict the Information Impact Score of this news day for the company's stock."
CONTEXT_INTRO = ("Earlier related headlines retrieved from the news archive (all published before this news day; "
                 "they may concern other companies; background only):")
NO_CONTEXT = "Earlier related headlines: none found (no sufficiently similar earlier headline in the archive)."


def days_between(earlier, later):
    return (pd.Timestamp(later) - pd.Timestamp(earlier)).days


def build_messages(event, context, sys_prompt):
    target = build_target_block(event["symbol"], event["headlines"])
    if context:
        lines = "\n".join(f"{i}. [{c['symbol']}, {days_between(c['pub_date'], event['first_pub_date'])} days earlier] "
                          f"{c['headline']}" for i, c in enumerate(context, 1))
        ctx = f"{CONTEXT_INTRO}\n{lines}"
    else:
        ctx = NO_CONTEXT
    user = f"{target}\n\n{ctx}\n\n{USER_INSTRUCTION}"
    return [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user}]


def brute_force_check(R, test, Q, offs, n=25):
    """Exact FAISS top-k similarities equal numpy brute force over the allowed (earlier) range."""
    X = R.index.reconstruct_n(0, R.index.ntotal)
    rng = np.random.default_rng(SEED)
    worst = 0.0
    for j in rng.choice(len(test), n, replace=False):
        e, q = test.iloc[j], Q[offs[j]:offs[j + 1]]
        nb = R.n_before(e["first_pub_date"])
        D, I = R.index.search(q, 10, params=R.faiss.SearchParameters(sel=R.faiss.IDSelectorRange(0, nb)))
        ref = -np.sort(-(q @ X[:nb].T), axis=1)[:, :10]
        worst = max(worst, float(np.abs(D - ref).max()))
        assert (I < nb).all()
    return n, worst


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=None)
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

    # 1-2. corpus + vector store
    R = HeadlineRetriever()
    print(f"Retrieval: {EMBED_MODEL} | FAISS exact cosine | K = {K} | relevance threshold {SIM_THRESHOLD} | "
          f"near-copy cutoff {NEAR_COPY} | date filter: published before the event's first headline date")

    # 3. queries = every target headline (embedded in one batch)
    flat = [h for hs in test["headlines"] for h in hs]
    Q = embed_texts(flat, verbose=True)
    offs = np.cumsum([0] + test["n_headlines"].tolist())

    # 4. retrieve + leakage checks
    contexts, diags = [], []
    for j, e in test.iterrows():
        rows, d = R.retrieve(e["headlines"], e["first_pub_date"], query_vectors=Q[offs[j]:offs[j + 1]])
        contexts.append(rows)
        diags.append(d)
    D = pd.DataFrame(diags)
    retrieved = [(e, c) for (_, e), ctx in zip(test.iterrows(), contexts) for c in ctx]
    n_ret = len(retrieved)
    later = sum(c["pub_date"] >= e["first_pub_date"] for e, c in retrieved)
    on_or_after_event = sum(c["pub_date"] >= e["event_date"].strftime("%Y-%m-%d") for e, c in retrieved)
    copies = sum(normalize(c["headline"]) in {normalize(h) for h in e["headlines"]} for e, c in retrieved)
    dupes = sum(len(ctx) - len({normalize(c["headline"]) for c in ctx}) for ctx in contexts)
    labels = sum(any(k in c for k in ("IIS", "CAR", "label")) for _, c in retrieved)
    assert later == on_or_after_event == copies == dupes == labels == 0
    n_bf, worst = brute_force_check(R, test, Q, offs, n=min(25, len(test)))
    cases = D["case"].value_counts().to_dict()
    print("\nLeakage and retrieval checks:")
    print(f"  retrieved headlines in total ............................ {n_ret:,} for {len(test):,} events")
    print(f"  published on/after the target's first headline date ...... {later}  (OK)")
    print(f"  published on/after the event date ........................ {on_or_after_event}  (OK)")
    print(f"  identical to a target headline ........................... {copies}  (OK)")
    print(f"  duplicates within one context ............................ {dupes}  (OK)")
    print(f"  label fields attached to retrieved headlines ............. {labels}  (OK)")
    print(f"  removed before ranking: exact copies of target {int(D['removed_exact_copy_of_target'].sum()):,}, "
          f"near copies (cos >= {NEAR_COPY}) {int(D['removed_near_copy_of_target'].sum()):,}, "
          f"near-duplicates {int(D['removed_near_duplicate'].sum()):,}, below threshold "
          f"{int(D['removed_below_threshold'].sum()):,}")
    print(f"  FAISS vs brute-force cosine on {n_bf} random targets: max |diff| = {worst:.2e}  (OK)")
    print(f"  context cases: {cases}")
    no_ctx = int((D["returned"] == 0).sum())
    print(f"  -> {no_ctx} events without relevant earlier headlines: classified from the target alone with the note "
          f"'none found'")

    # 5-7. LLM
    jobs = [(e["sample_id"], build_messages(e, ctx, sys_prompt)) for (_, e), ctx in zip(test.iterrows(), contexts)]
    ex = next(i for i, c in enumerate(contexts) if len(c) == K)
    print("\n--- example RAG prompt (user message; the system prompt is identical to llm_classifier.py) ---")
    print(jobs[ex][1][1]["content"])
    print("--- end of example prompt ---\n")
    res = run_all(jobs, workers=args.workers, label=MODEL_NAME)
    out = test.merge(res, on="sample_id", how="left", validate="one_to_one")
    assert out["pred"].between(-3, 3).all()

    print("\nSample predictions:")
    for _, r in out.head(6).iterrows():
        print(f"  {r['sample_id']:<14} true {r['IIS']:+d}  pred {int(r['pred']):+d}  {r['raw_text'][:60]!r} -> "
              f"{r['reason'][:70]}")

    summary = run_summary(res, {
        "retrieval": {"embedding_model": EMBED_MODEL, "vector_store": "FAISS IndexFlatIP (exact cosine)",
                      "corpus_headlines": int(R.index.ntotal), "chunking": "one headline = one chunk, no overlap",
                      "k": K, "similarity_threshold": SIM_THRESHOLD, "near_copy_cutoff": NEAR_COPY,
                      "date_rule": "pub_date < first publication date of the target event's headlines"},
        "leakage_checks": {"retrieved_total": n_ret, "on_or_after_target_date": later, "copies_of_target": copies,
                           "duplicates": dupes, "label_fields": labels,
                           "faiss_vs_bruteforce_max_abs_diff": worst},
        "removed_before_ranking": {k: int(D[k].sum()) for k in D.columns if k.startswith("removed")},
        "context_cases": {k: int(v) for k, v in cases.items()},
        "no_context_events": no_ctx,
        "no_context_handling": "classified from the target headlines alone; the prompt states that no relevant "
                               "earlier headline was found (otherwise identical to the RAG prompt)",
        "mean_retrieved_per_event": round(float(D["returned"].mean()), 3),
    })
    if args.limit:
        print(f"\nDry run only ({len(test)} events) - results not saved.")
        return

    pred_cols = {"reason": out["reason"], "status": out["status"], "n_context": D["returned"].values,
                 "top_similarity": [c[0]["similarity"] if c else np.nan for c in contexts],
                 "context_same_company": [sum(x["symbol"] == s for x in c) for c, s in zip(contexts, test["symbol"])],
                 "context_case": D["case"].values}
    m = save_results(MODEL_NAME, test, out["pred"].astype(int).to_numpy(), "RAG (gpt-oss + FAISS)", summary,
                     pred_columns=pred_cols)
    (METRICS_DIR / f"{MODEL_NAME}_run.json").write_text(json.dumps(summary, indent=2))
    with open(PRED_DIR / "rag_retrievals.jsonl", "w") as f:
        for (_, e), ctx, d in zip(test.iterrows(), contexts, diags):
            f.write(json.dumps({"sample_id": e["sample_id"], "symbol": e["symbol"],
                                "first_pub_date": e["first_pub_date"], "headlines": e["headlines"],
                                "retrieved": ctx, "diagnostics": d}) + "\n")
    print_summary("RAG (gpt-oss + top-5 earlier headlines from FAISS)", m,
                  note=f"  valid on first try {summary['status_counts'].get('ok', 0)}, after one retry "
                       f"{summary['retry_count']}, fallback rule (-> 0) {summary['fallback_count']}; "
                       f"events without context {no_ctx}")


if __name__ == "__main__":
    main()
