"""Step 1 - LLM-assisted extraction of candidate triples from the 20 selected articles (gpt-oss).

For every article the LLM gets the ontology vocabulary (kg/ontology.py) and the
article text (headline + press release, or headline only) and returns
candidate (subject, relation, object) triples with a short evidence quote. The
same client and generation settings as the classifiers are used; responses are cached.

These are *candidates*: they go into kg/validation_sample.csv, are checked by
hand against the source text (kg/validate_triples.py prepares the sheet), and
only supported facts are used in the knowledge graph (kg/kg_facts.py).

The prompt uses EXTRACTION_SCHEMA, the ontology vocabulary as it was when the
extraction was run (version 1). Validation then led to two refinements of
kg/ontology.py (an Organization superclass so that research institutes such as
the NCI are not forced into Company, and partOf for event steps). The frozen
text keeps the extraction reproducible: the prompts are byte-identical to the
original run, so re-running returns the same cached gpt-oss responses and the
same 252 candidates that were validated. (Building the prompt from the current
ontology would change it and produce a different, unvalidated candidate set.)

Output: kg/llm_extracted_triples.csv
Usage:  python kg/extract_triples.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import llm_client  # noqa: E402
from common.config import KG_DIR  # noqa: E402

# Ontology vocabulary used for the extraction (= kg.ontology.schema_summary() of ontology version 1).
EXTRACTION_SCHEMA = """Classes: Company, FinancialNews, ProductOrService, Event, MarketImpact, Publisher, Regulator, ClinicalTrial, Disease, AcquisitionEvent (subclass of Event), RegulatoryDecision (subclass of Event), ClinicalTrialResult (subclass of Event), PartnershipEvent (subclass of Event), AnalystAction (subclass of Event), MarketReaction (subclass of Event)
Relations (subject class -relation-> object class):
  Company -develops-> ProductOrService: The company develops, owns or markets the product.
  FinancialNews -reports-> Event: The news item reports the event.
  Event -involves-> Company: A company taking part in the event.
  AcquisitionEvent -acquirer-> Company: The buying company.
  AcquisitionEvent -acquiredCompany-> Company: The company (or its assets) being bought.
  PartnershipEvent -partner-> Company: A party to the partnership.
  Event -relatesTo-> ProductOrService: The product the event is about.
  FinancialNews|Event -isAssociatedWith-> MarketImpact: The news item or event is associated with this market impact.
  MarketImpact -impactOn-> Company: The company whose stock reaction is measured.
  Company -subsidiaryOf-> Company: The company is owned by the other company.
  Company -partnersWith-> Company: The two companies collaborate.
  ProductOrService -competesWith-> ProductOrService: The two products compete.
  FinancialNews -publishedBy-> Publisher: Outlet or author of the news item.
  RegulatoryDecision -decidedBy-> Regulator: The regulator that took the decision.
  ClinicalTrialResult -concernsTrial-> ClinicalTrial: The trial whose results are reported.
  ProductOrService -studiedIn-> ClinicalTrial: The product is evaluated in the trial.
  ProductOrService -indicatedFor-> Disease: The disease the product treats or targets."""

MAX_CHARS = 6000  # keep the prompt bounded; releases put the news first and boilerplate last

PROMPT = """Extract facts from the financial news article below as triples that fit this ontology.

{schema}

Rules:
- Only facts stated in the article text. No outside knowledge, no guesses.
- Use the entity names as written in the article (e.g. "Kite", "Yescarta", "U.S. Food and Drug Administration").
- For events, use a short descriptive name (e.g. "Gilead acquisition of Kite") and type it with the most
  specific Event subclass.
- Give at most 15 triples, most important first. Each needs a short evidence quote copied from the article.

Answer with one JSON object only:
{{"triples": [{{"subject": "...", "subject_type": "...", "relation": "...", "object": "...", "object_type": "...", "evidence": "..."}}]}}

Article {aid} (published {date}):
{text}"""


def main():
    arts = pd.read_csv(KG_DIR / "selected_articles.csv")
    rows, stats = [], {"ok": 0, "retry": 0, "failed": 0}
    for _, a in arts.iterrows():
        text = (KG_DIR / "articles" / f"{a['article_id']}.txt").read_text(encoding="utf-8")[:MAX_CHARS]
        msgs = [{"role": "user", "content": PROMPT.format(schema=EXTRACTION_SCHEMA, aid=a["article_id"],
                                                          date=a["pub_date"], text=text)}]
        r = llm_client.chat(msgs)
        obj = llm_client.extract_json(r["content"])
        if not (isinstance(obj, dict) and isinstance(obj.get("triples"), list)):
            r = llm_client.chat(msgs + [{"role": "assistant", "content": r["content"] or "(empty)"},
                                        {"role": "user", "content": "Reply with the JSON object only."}])
            obj = llm_client.extract_json(r["content"])
            stats["retry"] += 1
        triples = obj.get("triples", []) if isinstance(obj, dict) else []
        stats["ok" if triples else "failed"] += 1
        for i, t in enumerate(triples, 1):
            rows.append({"article_id": a["article_id"], "n": i, **{k: str(t.get(k, "")).strip() for k in
                         ["subject", "subject_type", "relation", "object", "object_type", "evidence"]}})
        print(f"{a['article_id']}: {len(triples):>2} candidate triples  ({'cached' if r['cached'] else 'api'})")
    df = pd.DataFrame(rows)
    df.insert(0, "triple_id", [f"T{i:03d}" for i in range(1, len(df) + 1)])
    df.to_csv(KG_DIR / "llm_extracted_triples.csv", index=False)
    print(f"\n{len(df)} candidate triples from {len(arts)} articles; {stats}")
    print(df["relation"].value_counts().to_string())


if __name__ == "__main__":
    main()
