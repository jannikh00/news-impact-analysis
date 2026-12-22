"""Step 2 - validation of the LLM-extracted triples (kg/llm_extracted_triples.csv).

Two layers
1. Automatic checks for every candidate triple
   - evidence_found: every fragment (split at "...") of the LLM's evidence quote occurs in the
     article text (whitespace, quotes and hyphen variants normalized). A quote that is not in the
     text means the LLM invented it.
   - schema_ok: the relation exists in the ontology, and the subject / object types match its
     domain / range (Event subclasses count as Event).
2. AI-assisted review of every candidate against the article text (2026-12-06), stored
   in REVIEW below: verdict Y = supported, P = partially supported (true, but wrong type,
   direction or granularity, or off-schema), N = not supported (invented, wrong, or not stated
   in this article), with an error type and a note. Rules cover the systematic cases; explicit
   entries cover the rest.
3. Human check: a stratified random sample of 40 triples (2 per article, seed 42) is marked
   ``human_sample = Y``; the human verdict goes into ``human_confirm``. Rebuilding the sheet keeps
   the human_confirm entries that are already in kg/validation_sample.csv.

Output: kg/validation_sample.csv (all 252 candidates with all layers) and printed counts.
Usage:  python kg/validate_triples.py
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import KG_DIR, SEED  # noqa: E402
from kg.ontology import EVENT_SUBCLASSES, OBJECT_PROPERTIES  # noqa: E402

HUMAN_SAMPLE_PER_ARTICLE = 2

# Manual verdicts that differ from the rule-based default (default: Y if evidence found and schema ok).
# (verdict, error_type, note)
REVIEW = {
    "T007": ("P", "wrong_class", "29% deal premium is stated, but it is a deal term, not the observed market impact"),
    "T008": ("P", "wrong_class", "same as T007"),
    "T011": ("P", "type_error", "an FDA priority review is a regulatory status, not a clinical trial"),
    "T014": ("N", "wrong_relation", "Gilead acquires Kite; the text describes an acquisition, not a partnership"),
    "T028": ("P", "wrong_class", "Juno's 17% jump is stated (headline), but it is a market reaction of another "
                                  "company, not the event-study market impact of the GILD event"),
    "T029": ("P", "wrong_class", "same as T028"),
    "T031": ("N", "not_in_article", "true (see A01), but A04 is headline-only and does not state it; quote invented"),
    "T032": ("N", "not_in_article", "same as T031"),
    "T033": ("N", "not_in_article", "same as T031"),
    "T034": ("N", "not_in_article", "same as T031"),
    "T037": ("P", "fabricated_evidence", "the headline does refer to the Kite deal, but the quoted sentence is invented"),
    "T041": ("P", "fabricated_evidence", "an upgrade of Gilead is in the headline; 'Morgan Stanley' and the quote are "
                                         "invented"),
    "T044": ("N", "fabricated_evidence", "invented quote; acquisition, not partnership"),
    "T050": ("Y", "", "the release is about the acquisition's HSR clearance"),
    "T056": ("N", "temporal_error", "on 2017-09-26 the tender offer was still 'expected to close' - Kite was not yet "
                                    "a subsidiary when this article was published"),
    "T063": ("Y", "", "Gilead's CEO is quoted on the approval; Gilead is involved"),
    "T069": ("N", "wrong_relation", "acquisition / parent company, not a partnership"),
    "T070": ("P", "too_generic", "'CAR T therapy' is a technology class, not a product"),
    "T071": ("N", "unsupported_inference", "the text does not say CAR T competes with chemotherapy"),
    "T077": ("P", "too_generic", "'cancer' instead of the specific indication"),
    "T078": ("P", "imprecise", "'Gilead's Yescarta' supports ownership; the developer is Kite (modelled as Kite "
                               "develops Yescarta + Kite subsidiaryOf Gilead)"),
    "T089": ("P", "unsupported_inference", "the text names prostate cancer and hepatocellular carcinoma; 'solid tumors' "
                                           "is the LLM's generalization"),
    "T090": ("N", "fabricated_evidence", "the text does not link Throttle to hematological malignancies"),
    "T091": ("Y", "", "'The company's lead pre-clinical candidate targets multiple myeloma'"),
    "T092": ("N", "fabricated_evidence", "the release states Kite held ~12.2% of Cell Design Labs' shares, but no "
                                         "partnership; the quoted sentence is invented"),
    "T093": ("N", "wrong_relation", "Gilead acquires Cell Design Labs; not a partnership"),
    "T096": ("Y", "", "trial-result event (generic name)"),
    "T126": ("P", "too_generic", "generic product class"),
    "T129": ("P", "too_generic", "generic product class"),
    "T130": ("P", "too_generic", "generic product class"),
    "T135": ("P", "imprecise", "Kite bought facilities from Astellas, not the company Astellas"),
    "T137": ("Y", "", "Astellas is a party (seller) of the facility deal"),
    "T141": ("P", "too_generic", "'cancer' instead of the specific indication"),
    "T142": ("P", "type_error", "the NCI is a government research institute, not a company; the CRADA collaboration "
                                "itself is stated"),
    "T144": ("Y", "", "facility lease event, typed with the generic Event class"),
    "T146": ("Y", "", "'purchased a new building in Santa Monica from Astellas'"),
    "T147": ("Y", "", "same"),
    "T148": ("Y", "", "Maryland lease is stated"),
    "T158": ("P", "type_error", "trial analysis typed as ClinicalTrial instead of ClinicalTrialResult; Kite (a Gilead "
                                "company) presents it"),
    "T161": ("P", "off_schema", "true, but 'developedBy' is not an ontology relation (inverse of develops)"),
    "T162": ("P", "off_schema", "same as T161"),
    "T188": ("N", "wrong_fact", "the TCR technology is Gadeta's; Kite only has an option to acquire Gadeta"),
    "T196": ("N", "wrong_fact", "Gadeta is not a Gilead subsidiary (Kite holds an option to acquire it)"),
    "T197": ("P", "too_generic", "generic product class"),
    "T198": ("N", "unsupported_inference", "the platform is based on research from UMC Utrecht; no partnership stated"),
    "T218": ("Y", "", "TCR engineered T cell therapies are stated as Kite's use of the platform"),
    "T222": ("P", "too_generic", "'cancer' instead of the specific indication"),
    "T224": ("N", "entity_error", "Gilead cannot be a subsidiary of itself (should be Kite subsidiaryOf Gilead)"),
    "T236": ("P", "off_schema", "true (presented at ASH), but 'presentedAt' is not an ontology relation"),
    "T237": ("P", "off_schema", "true (published in The Lancet Oncology), but off-schema and Lancet is a journal"),
    "T241": ("P", "indirect", "Gilead is involved only as Kite's parent ('Kite, a Gilead Company')"),
    "T250": ("P", "wrong_relation", "Phase 2 start is stated, but isAssociatedWith links to MarketImpact only"),
    # quotes abridged/paraphrased by the LLM (e.g. "the FDA" for "the U.S. Food and Drug Administration (FDA)",
    # "(Nasdaq: GILD)" dropped) - the fact itself is stated in the release, so supported:
    "T062": ("Y", "", "fact stated; quote abridged"),
    "T064": ("Y", "", "fact stated; quote abridged"),
    "T065": ("Y", "", "indication stated ('relapsed or refractory large B-cell lymphoma'); quote abridged"),
    "T083": ("Y", "", "fact stated; quote omits '(Nasdaq: GILD)'"),
    "T086": ("Y", "", "'its cell therapy subsidiary Kite' (Dec 2017, after the acquisition closed)"),
    "T087": ("Y", "", "fact stated; quote abridged"),
    "T088": ("Y", "", "fact stated; quote abridged"),
    "T166": ("Y", "", "ZUMA-1 analyses are reported; quote abridged"),
    "T199": ("Y", "", "TEGs are Gadeta's products covered by the collaboration; quote abridged"),
    "T247": ("P", "type_or_direction_error", "inverted: KTE-X19 studiedIn ZUMA-3"),
}
TYPE_ALIASES = {"Product or Service": "ProductOrService", "Product": "ProductOrService", "News": "FinancialNews"}


def norm(s):
    s = str(s).replace("‑", "-").replace("–", "-").replace("—", "-").replace(" ", " ")
    s = s.replace("’", "'").replace("“", '"').replace("”", '"').replace("…", "...")
    return re.sub(r"\s+", " ", s).strip().lower()


def alnum(s):
    """Lowercase letters and digits only, single-spaced: tolerant to punctuation, symbols (TM, (R)) and spacing."""
    return re.sub(r"[^a-z0-9]+", " ", norm(s)).strip()


def evidence_found(evidence, text):
    """Every fragment (>= 12 chars) of the quote, split at '...', occurs in the article text."""
    t = alnum(text)
    frags = [alnum(f) for f in re.split(r"\.\.\.|\[\.\.\.\]", norm(evidence))]
    frags = [f for f in frags if len(f) >= 12]
    return bool(frags) and all(f in t for f in frags)


def type_ok(given, expected):
    given = TYPE_ALIASES.get(given, given)
    if expected is None:  # isAssociatedWith domain: FinancialNews or Event
        return given in {"FinancialNews", "Event", *EVENT_SUBCLASSES}
    if expected == "Event":
        return given in {"Event", *EVENT_SUBCLASSES}
    if expected == "Organization":
        return given in {"Organization", "Company", "Regulator", "ResearchInstitution"}
    return given == expected


def auto_verdict(row):
    """Rule-based default verdict for the systematic error types."""
    rel = row["relation"]
    if rel in {"isAssociatedWith", "impactOn"} or "MarketImpact" in (row["subject_type"], row["object_type"]):
        return "N", "invented_market_impact", ("the article text contains no IIS / CAR; market impact comes from the "
                                               "event-study data, not from the text")
    if rel not in OBJECT_PROPERTIES:
        return "P", "off_schema", "relation not in the ontology"
    if not row["evidence_found"]:
        return "N", "fabricated_evidence", "the evidence quote does not occur in the article text"
    if not row["schema_ok"]:
        return "P", "type_or_direction_error", "subject/object types do not match the relation's domain/range"
    if "Unknown" in row["object"]:
        return "N", "unsupported_entity", "placeholder entity"
    return "Y", "", ""


def main():
    df = pd.read_csv(KG_DIR / "llm_extracted_triples.csv").fillna("")
    texts = {a: (KG_DIR / "articles" / f"{a}.txt").read_text(encoding="utf-8") for a in df["article_id"].unique()}
    arts = pd.read_csv(KG_DIR / "selected_articles.csv").set_index("article_id")
    df["text_source"] = df["article_id"].map(arts["text_source"])
    df["evidence_found"] = [evidence_found(e, texts[a]) for e, a in zip(df["evidence"], df["article_id"])]
    df["schema_ok"] = [r in OBJECT_PROPERTIES and type_ok(st, OBJECT_PROPERTIES[r][0]) and
                       type_ok(ot, OBJECT_PROPERTIES[r][1])
                       for r, st, ot in zip(df["relation"], df["subject_type"], df["object_type"])]
    verdicts = [REVIEW.get(tid) or auto_verdict(row) for tid, (_, row) in zip(df["triple_id"], df.iterrows())]
    df["review_verdict"], df["error_type"], df["review_note"] = zip(*verdicts)

    rng = np.random.default_rng(SEED)
    sample = []
    for _, g in df.groupby("article_id"):
        sample += list(rng.choice(g["triple_id"], min(HUMAN_SAMPLE_PER_ARTICLE, len(g)), replace=False))
    df["human_sample"] = np.where(df["triple_id"].isin(sample), "Y", "")
    df["human_confirm"] = ""   # filled by hand for the human sample; kept across rebuilds
    sheet = KG_DIR / "validation_sample.csv"
    if sheet.exists():
        old = pd.read_csv(sheet, dtype=str).fillna("")
        if "human_confirm" in old.columns:
            df["human_confirm"] = df["triple_id"].map(old.set_index("triple_id")["human_confirm"]).fillna("")
    cols = ["triple_id", "article_id", "text_source", "subject", "subject_type", "relation", "object", "object_type",
            "evidence", "evidence_found", "schema_ok", "review_verdict", "error_type", "review_note", "human_sample",
            "human_confirm"]
    df[cols].to_csv(KG_DIR / "validation_sample.csv", index=False)

    n = len(df)
    print(f"{n} LLM-extracted candidate triples from {df['article_id'].nunique()} articles")
    print(f"  evidence quote found in the article text: {df['evidence_found'].sum()} ({100 * df['evidence_found'].mean():.1f}%)")
    print(f"  relation and types fit the ontology:      {df['schema_ok'].sum()} ({100 * df['schema_ok'].mean():.1f}%)")
    vc = df["review_verdict"].value_counts()
    for v, label in [("Y", "supported"), ("P", "partially supported"), ("N", "not supported")]:
        print(f"  verdict {v} ({label}): {vc.get(v, 0)} ({100 * vc.get(v, 0) / n:.1f}%)")
    print("\nError types (P and N):")
    print(df.loc[df["review_verdict"].ne("Y"), "error_type"].value_counts().to_string())
    by_src = df.groupby("text_source")["review_verdict"].value_counts(normalize=True).unstack(fill_value=0).round(3)
    print("\nVerdict share by article text source:\n" + by_src.to_string())
    print(f"\nHuman sample: {len(sample)} triples (2 per article), column human_confirm")
    hs = df[df["human_sample"].eq("Y") & df["human_confirm"].ne("")]
    if len(hs):
        agree = int((hs["human_confirm"] == hs["review_verdict"]).sum())
        print(f"  confirmed: {len(hs)}; human verdict equals review verdict: {agree} of {len(hs)}")
        print(pd.crosstab(hs["review_verdict"], hs["human_confirm"], rownames=["review"], colnames=["human"]).to_string())
    return df


if __name__ == "__main__":
    main()
