"""Side-by-side evaluation of GraphRAG and conventional vector RAG on the three questions.

Reads outputs/qa_runs/{graphrag,vectorrag,vectorrag_diverse}_q{1,2,3}.json and scores them against a
gold standard written from the 20 articles and the KG (GOLD below):
- retrieval: event recall (share of the answer's events - e.g. the five partnerships of Q1 - for which
  at least one reporting article was retrieved) and article precision (share of retrieved articles
  that report one of those events);
- answer: key-fact coverage (regular expressions for every required fact), plus manual notes
  on errors the regexes cannot see (MANUAL_NOTES);
- explainability: explicit graph path shown, citations present and all cited ids retrieved.

Writes outputs/metrics/qa_comparison.csv, outputs/metrics/qa_comparison.md and
outputs/figures/qa_fact_coverage.png.

Usage:  python qa_compare.py
"""

import json
import re

import numpy as np
import pandas as pd

from common.config import FIG_DIR, METRICS_DIR, QA_DIR
from common.metrics import _plt

GOLD = {
    # events needed for the answer -> the articles reporting them (kg/kg_facts.py)
    1: {"events": {"E08": {"A10"}, "E09": {"A11"}, "E12": {"A13"}, "E16": {"A16"}, "E18": {"A18"}},
        "facts": {"Pfizer": r"Pfizer", "Sangamo": r"Sangamo", "NCI": r"National Cancer Institute|\bNCI\b",
                  "Gadeta": r"Gadeta", "HiFiBiO": r"HiFiBiO"},
        "wrong": {"acquired firms listed as partners": r"Cell Design Labs|Astellas|Juno"}},
    2: {"events": {"E05": {"A06", "A07"}, "E15": {"A15"}, "E17": {"A17"}},
        "facts": {"FDA": r"FDA|Food and Drug", "FDA date 2017-10-18": r"2017-10-18|October 18,? 2017|Oct\.? 18,? 2017",
                  "CHMP": r"CHMP|Committee for Medicinal", "CHMP date 2018-06-29": r"2018-06-29|June 29,? 2018",
                  "European Commission": r"European Commission", "EC date 2018-08-27": r"2018-08-27|August 27,? 2018",
                  "cites A06": r"A06", "cites A15": r"A15", "cites A17": r"A17"},
        "wrong": {"PRIME support called a decision": r"PRIME"}},
    3: {"events": {"E05": {"A06", "A07"}, "E01": {"A01", "A02", "A03"}},
        "facts": {"developer Kite": r"\bKite\b", "acquirer Gilead": r"acqui\w*[^.]{0,60}Gilead|Gilead[^.]{0,60}acqui",
                  "approval IIS 0": r"IIS[^.;]{0,12}[+]?0\b", "approval CAR +0.25%": r"0\.25",
                  "acquisition IIS +3": r"IIS[^.;]{0,12}\+3", "acquisition CAR +9.47%": r"9\.47"},
        "wrong": {"says acquisition came after the approval": r"later acquired|subsequently acquired"}},
}
MANUAL_NOTES = {
    ("GraphRAG", 1): "Complete and correct; the answer text has no inline [A..] tags, but the sources field lists all "
                     "five partnership articles, each linked to its PartnershipEvent node.",
    ("GraphRAG", 2): "Complete: three regulators with dates and the four reporting articles, read from the "
                     "RegulatoryDecision events.",
    ("GraphRAG", 3): "Complete and correct; the printed path shows every hop from the article to the developer, the "
                     "acquirer and both market impacts.",
    ("vector RAG", 1): "Failure: all five chunks come from A01/A06 (generic 'Kite team' text); no partnership article "
                       "retrieved, so the LLM correctly says the context has no partners.",
    ("vector RAG", 2): "Partial: only the FDA approval (A06 dominates the top-5); it presents the EU PRIME support "
                       "designation as a regulatory decision and misses the CHMP opinion and the EC authorization.",
    ("vector RAG", 3): "Partial: developer and approval-day impact correct; the acquisition article was not retrieved, "
                       "so the acquirer and the acquisition impact are missing (the LLM says so).",
    ("vector RAG (diverse)", 1): "Partial: 3 of 5 partners (misses Pfizer and Gadeta).",
    ("vector RAG (diverse)", 2): "Partial: FDA only; the CHMP (A15) and EC (A17) articles were not among the top-5.",
    ("vector RAG (diverse)", 3): "All facts present, but it says Kite was 'later' acquired - the deal (Aug 2017) came "
                                 "before the approval (Oct 2017); the chain is not shown.",
}
SYSTEMS = [("graphrag", "GraphRAG"), ("vectorrag", "vector RAG"), ("vectorrag_diverse", "vector RAG (diverse)")]


def load(prefix, qid):
    p = QA_DIR / f"{prefix}_q{qid}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    rows = []
    for prefix, sysname in SYSTEMS:
        for qid, gold in GOLD.items():
            r = load(prefix, qid)
            if r is None:
                continue
            retrieved = ({a["article_id"] for a in r["supporting_articles"]} if prefix == "graphrag"
                         else set(r["retrieved_articles"]))
            text = r["answer"] + " " + " ".join(r.get("cited_sources", []))
            hits = {k: bool(re.search(p, text, re.IGNORECASE if not k.startswith("cites") else 0))
                    for k, p in gold["facts"].items()}
            wrong = [k for k, p in gold["wrong"].items() if re.search(p, r["answer"])]
            rows.append({
                "question": qid, "type": r["question_type"], "system": sysname,
                "retrieved_articles": " ".join(sorted(retrieved)),
                "event_recall": round(sum(bool(retrieved & a) for a in gold["events"].values())
                                      / len(gold["events"]), 3),
                "article_precision": round(len(retrieved & set().union(*gold["events"].values()))
                                           / max(len(retrieved), 1), 3),
                "facts_found": sum(hits.values()), "facts_total": len(hits),
                "fact_coverage": round(sum(hits.values()) / len(hits), 3),
                "missing_facts": "; ".join(k for k, v in hits.items() if not v),
                "wrong_claims": "; ".join(wrong),
                "path_shown": bool(r.get("paths")), "cited": " ".join(r.get("cited_sources", [])),
                "citations_valid": r.get("cited_subset_of_context"),
                "answer": r["answer"], "manual_note": MANUAL_NOTES.get((sysname, qid), ""),
            })
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "qa_comparison.csv", index=False)

    md = ["| Q | type | system | retrieved articles | event recall | article precision | key facts | wrong claims | path shown |",
          "|---|---|---|---|---:|---:|---:|---|---|"]
    for _, r in df.iterrows():
        md.append(f"| {r['question']} | {r['type']} | {r['system']} | {r['retrieved_articles']} | {r['event_recall']:.2f} "
                  f"| {r['article_precision']:.2f} | {r['facts_found']}/{r['facts_total']} | {r['wrong_claims'] or '-'} | "
                  f"{'yes' if r['path_shown'] else 'no'} |")
    (METRICS_DIR / "qa_comparison.md").write_text("\n".join(md) + "\n")

    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width, x = 0.25, np.arange(3)
    for i, (_, sysname) in enumerate(SYSTEMS):
        vals = [df.loc[(df["system"] == sysname) & (df["question"] == q), "fact_coverage"].squeeze() for q in (1, 2, 3)]
        bars = ax.bar(x + (i - 1) * width, [100 * v for v in vals], width, label=sysname)
        ax.bar_label(bars, fmt="%.0f%%")
    ax.set_xticks(x, ["Q1 direct\n(partners of Kite)", "Q2 event / multi-entity\n(Yescarta regulators)",
                      "Q3 multi-hop\n(article -> developer -> acquirer -> impact)"])
    ax.set_ylim(0, 125)
    ax.set_ylabel("Required facts in the answer (%)")
    ax.set_title("GraphRAG vs vector RAG: answer completeness")
    ax.legend(loc="upper center", ncol=3)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "qa_fact_coverage.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(df[["question", "system", "retrieved_articles", "event_recall", "article_precision", "facts_found",
              "facts_total", "wrong_claims", "path_shown"]].to_string(index=False))
    for _, r in df.iterrows():
        print(f"\nQ{r['question']} {r['system']}: missing [{r['missing_facts'] or '-'}] | {r['manual_note']}")


if __name__ == "__main__":
    main()
