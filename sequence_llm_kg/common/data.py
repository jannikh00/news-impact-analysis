"""Shared top-10 dataset and split for every model (built once, loaded everywhere).

Sample unit: the pipeline's **company-day event**. All
headlines about one company that map to the same trading day form one sample
with one Information Impact Score (IIS, -3 .. +3), exactly as in the pipeline.

What this module does
1. Finds the ten companies with the most headlines in news.csv (pipeline helper
   ``top_companies_by_count``; ties alphabetical).
2. Re-maps every top-10 headline to its event date with the pipeline's rules
   (``utils.map_to_event_date``: after-close / weekend / holiday news moves to
   the next trading day) and the pipeline's bundling (calendar-day bundles, then one
   event per symbol and trading day). Unlike the pipeline's events.csv, which keeps only
   the cleaned text, the raw headlines, URLs, publishers and publication dates
   are kept, because the LLM and RAG classifiers need the original wording.
3. Match check (news must be matched to the right company and market-impact
   observation):
   - every rebuilt event joins to exactly one pipeline event, and cleaning its raw
     headlines reproduces the pipeline's text character for character;
   - every split event joins to exactly one row of
     historical_impacts_values.csv on (symbol, date) with the same IIS;
   - no duplicate (symbol, event_date) keys, no sample without a label;
   - every top-10 headline is accounted for: in a split event, or excluded
     with its pipeline reason.
4. Reuses the pipeline's partitions unchanged: inner_train -> train,
   validation -> val, test -> test. Pipeline exclusions stay excluded.

Outputs (data files are git-ignored; summaries are small and committed)
    data/top10_events.parquet      sample_id, symbol, event_date, text (cleaned), raw_text,
                                   n_headlines, headlines (list), urls, publishers, pub_dates,
                                   first_pub_date, IIS, CAR, split
    data/top10_headlines.parquet   every top-10 headline 2009-2020 in date order (RAG corpus; no labels)
    outputs/metrics/data_summary.json, data_class_distribution.csv, data_examples.csv

Usage:
    python -m common.data          (from sequence_llm_kg/; or: python common/data.py)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import (PIPELINE_DATA_DIR, PIPELINE_OUT_DIR, PARTITION_TO_SPLIT, EVENTS_FILE, HEADLINES_FILE,
                           IIS_CLASSES, METRICS_DIR, SPLITS, ensure_dirs)
from utils import TEXT_SEPARATOR, clean_text, map_to_event_date, top_companies_by_count, trading_days

N_COMPANIES = 10
LIST_COLUMNS = ["headlines", "urls", "publishers", "pub_dates"]


# --- building -------------------------------------------------------------------------------------

def load_news():
    return pd.read_csv(PIPELINE_DATA_DIR / "news.csv", dtype={"symbol": str},
                       usecols=["date", "symbol", "headline", "URL", "publisher"])


def map_headlines(news, symbols):
    """Top-10 headlines with pipeline event dates; same row order and bundling as pipeline/2_sampling_vectorize.build_events."""
    impacts_dates = pd.read_csv(PIPELINE_DATA_DIR / "historical_impacts_values.csv", usecols=["date"])["date"]
    days = trading_days(impacts_dates.min(), impacts_dates.max())

    news = news[news["symbol"].isin(symbols)].reset_index(drop=True)
    mapped = map_to_event_date(news["date"], days)
    news = news.assign(event_date=mapped["event_date"], local_date=mapped["local_date"])
    news["text"] = [clean_text(h, s) for h, s in zip(news["headline"], news["symbol"])]
    news["dropped_reason"] = np.where(news["event_date"].isna(), "beyond_calendar",
                                      np.where(news["text"].eq(""), "empty_after_cleaning", ""))
    kept = news[news["dropped_reason"].eq("")].sort_values(["symbol", "date"], kind="stable")

    # Pipeline rule: a calendar-day bundle goes to the latest event date of its articles.
    bundle_event = kept.groupby(["symbol", "local_date"], sort=False)["event_date"].transform("max")
    kept = kept.assign(event_date=bundle_event)
    return news, kept


def build_events(kept):
    """One row per (symbol, event_date) with raw and cleaned text, in the pipeline's bundle order."""
    bundles = kept.groupby(["symbol", "local_date"], sort=False).agg(
        event_date=("event_date", "max"), text=("text", TEXT_SEPARATOR.join),
        headlines=("headline", list), urls=("URL", list), publishers=("publisher", list),
        pub_dates=("local_date", lambda d: [x.strftime("%Y-%m-%d") for x in d]),
    ).reset_index()
    events = bundles.groupby(["symbol", "event_date"], sort=True).agg(
        text=("text", TEXT_SEPARATOR.join), **{c: (c, lambda s: sum(s, [])) for c in LIST_COLUMNS},
    ).reset_index()
    events["n_headlines"] = events["headlines"].str.len()
    events["raw_text"] = events["headlines"].map(TEXT_SEPARATOR.join)
    events["first_pub_date"] = events["pub_dates"].map(min)
    return events


def attach_pipeline_labels(events, symbols):
    """Join pipeline events.csv (labels + partition) and historical_impacts_values.csv; run the match checks."""
    pipe = pd.read_csv(PIPELINE_OUT_DIR / "artifacts" / "events.csv", dtype={"symbol": str}, parse_dates=["event_date"])
    pipe = pipe[pipe["symbol"].isin(symbols)]
    checks = {}

    joined = events.merge(pipe[["symbol", "event_date", "text", "n_headlines", "IIS", "partition"]],
                          on=["symbol", "event_date"], how="outer", suffixes=("", "_pipe"),
                          validate="one_to_one", indicator=True)
    # Events without a valid target (no price row / IIS undefined) were dropped by the pipeline before events.csv.
    checks["rebuilt_events"] = int(joined["_merge"].ne("right_only").sum())
    checks["pipeline_events_top10"] = len(pipe)
    checks["rebuilt_events_without_pipeline_label"] = int(joined["_merge"].eq("left_only").sum())
    checks["pipeline_events_not_rebuilt"] = int(joined["_merge"].eq("right_only").sum())
    both = joined[joined["_merge"].eq("both")]
    checks["text_identical_to_pipeline"] = int((both["text"] == both["text_pipe"]).sum())
    checks["n_headlines_identical_to_pipeline"] = int((both["n_headlines"] == both["n_headlines_pipe"]).sum())
    assert checks["pipeline_events_not_rebuilt"] == 0, "a pipeline event could not be rebuilt from news.csv"
    assert checks["text_identical_to_pipeline"] == len(both), "rebuilt text differs from pipeline events.csv"
    assert checks["n_headlines_identical_to_pipeline"] == len(both)

    events = joined.drop(columns=["text_pipe", "n_headlines_pipe", "_merge"])
    events["partition"] = events["partition"].fillna("excluded_no_valid_target")

    # Second, independent check against the event-study table itself.
    impacts = pd.read_csv(PIPELINE_DATA_DIR / "historical_impacts_values.csv", dtype={"symbol": str},
                          usecols=["date", "symbol", "CAR", "Z_CAR", "IIS"])
    impacts = impacts[impacts["symbol"].isin(symbols)].rename(columns={"date": "event_date", "IIS": "IIS_impacts"})
    impacts["event_date"] = pd.to_datetime(impacts["event_date"])
    checks["impacts_duplicate_keys"] = int(impacts.duplicated(["symbol", "event_date"]).sum())
    assert checks["impacts_duplicate_keys"] == 0
    in_split = events["partition"].isin(PARTITION_TO_SPLIT)
    labelled = events[in_split].merge(impacts, on=["symbol", "event_date"], how="left",
                                      validate="one_to_one", indicator=True)
    checks["split_events_joined_to_one_impact_row"] = int(labelled["_merge"].eq("both").sum())
    checks["split_events_iis_equal_to_impacts"] = int((labelled["IIS"] == labelled["IIS_impacts"]).sum())
    assert checks["split_events_joined_to_one_impact_row"] == in_split.sum()
    assert checks["split_events_iis_equal_to_impacts"] == in_split.sum()

    events = events.merge(impacts[["symbol", "event_date", "CAR"]], on=["symbol", "event_date"], how="left")
    return events, checks


def build():
    ensure_dirs()
    news = load_news()
    top = top_companies_by_count(news, N_COMPANIES)
    symbols = top["symbol"].tolist()

    all_headlines, kept = map_headlines(news, symbols)
    events = build_events(kept)
    events, checks = attach_pipeline_labels(events, symbols)

    events["split"] = events["partition"].map(PARTITION_TO_SPLIT)
    events["sample_id"] = events["symbol"] + "_" + events["event_date"].dt.strftime("%Y%m%d")
    assert not events["sample_id"].duplicated().any()
    sample = events[events["split"].notna()].copy()
    sample["IIS"] = sample["IIS"].astype(int)
    assert sample["IIS"].isin(IIS_CLASSES).all()
    sample = sample.sort_values(["event_date", "symbol"]).reset_index(drop=True)

    # Chronology of the split (whole dates, no overlap) - same boundaries as the pipeline.
    bounds = sample.groupby("split")["event_date"].agg(["min", "max"])
    assert bounds.loc["train", "max"] < bounds.loc["val", "min"] <= bounds.loc["val", "max"] < bounds.loc["test", "min"]

    # Headline accounting: every top-10 headline is in exactly one place.
    event_partition = events.set_index(["symbol", "event_date"])["partition"]
    kept = kept.assign(partition=event_partition.reindex(pd.MultiIndex.from_frame(kept[["symbol", "event_date"]])).values)
    accounting = {"top10_headlines_in_news_csv": len(all_headlines)}
    accounting |= {f"dropped_{k}": int(v) for k, v in all_headlines["dropped_reason"].value_counts().items() if k}
    accounting |= {f"in_{k}": int(v) for k, v in kept["partition"].value_counts().items()}
    assert sum(v for k, v in accounting.items() if k != "top10_headlines_in_news_csv") == len(all_headlines)
    assert sample["n_headlines"].sum() == kept["partition"].isin(PARTITION_TO_SPLIT).sum()

    # RAG corpus: every top-10 headline in chronological order (FAISS ids follow this order). No labels.
    corpus = kept.assign(pub_date=kept["local_date"].dt.strftime("%Y-%m-%d"),
                         event_date=kept["event_date"].dt.strftime("%Y-%m-%d"))
    corpus = corpus.merge(events[["symbol", "event_date", "sample_id"]].assign(
        event_date=events["event_date"].dt.strftime("%Y-%m-%d")), on=["symbol", "event_date"], how="left")
    corpus = corpus.sort_values(["pub_date", "symbol", "date"], kind="stable").reset_index(drop=True)
    corpus["headline_id"] = np.arange(len(corpus))
    corpus = corpus[["headline_id", "pub_date", "event_date", "symbol", "headline", "URL", "publisher", "sample_id"]]

    cols = ["sample_id", "symbol", "event_date", "split", "IIS", "CAR", "n_headlines", "text", "raw_text",
            "first_pub_date", *LIST_COLUMNS]
    sample[cols].to_parquet(EVENTS_FILE, index=False)
    corpus.to_parquet(HEADLINES_FILE, index=False)

    # Summaries for the report's data section.
    split_stats = sample.groupby("split").agg(events=("sample_id", "size"), headlines=("n_headlines", "sum"),
                                              first=("event_date", "min"), last=("event_date", "max"),
                                              companies=("symbol", "nunique")).reindex(SPLITS)
    dist = pd.crosstab(sample["IIS"], sample["split"]).reindex(index=IIS_CLASSES, columns=SPLITS, fill_value=0)
    dist_pct = (100 * dist / dist.sum()).round(2).add_suffix("_pct")
    pd.concat([dist, dist_pct], axis=1).rename_axis("IIS").to_csv(METRICS_DIR / "data_class_distribution.csv")
    by_company = pd.crosstab(sample["symbol"], sample["split"]).reindex(columns=SPLITS).reindex(symbols)

    short_test = sample[sample["split"].eq("test") & sample["n_headlines"].le(2)]
    examples = pd.concat([short_test[short_test["IIS"].eq(c)].sample(1, random_state=42) for c in IIS_CLASSES])
    examples[["sample_id", "symbol", "event_date", "split", "IIS", "n_headlines", "raw_text", "text"]].to_csv(
        METRICS_DIR / "data_examples.csv", index=False)

    summary = {
        "sample_unit": "company-day event (pipeline): all headlines of one company mapped to the same trading day",
        "top10": top.rename(columns={"n": "headlines_in_news_csv"}).to_dict("records"),
        "alias_note": "VTRS carries Mylan (MYL) headlines through the pipeline's alias mapping in ticker_aliases.csv",
        "match_checks": checks,
        "headline_accounting": accounting,
        "split": {s: {"events": int(r.events), "headlines": int(r.headlines), "companies": int(r.companies),
                      "first_event": str(r.first.date()), "last_event": str(r.last.date())}
                  for s, r in split_stats.iterrows()},
        "class_distribution": {s: {int(k): int(v) for k, v in dist[s].items()} for s in SPLITS},
        "events_by_company": {sym: {s: int(by_company.loc[sym, s]) for s in SPLITS} for sym in symbols},
        "rag_corpus_headlines": len(corpus),
        "rag_corpus_range": [corpus["pub_date"].min(), corpus["pub_date"].max()],
        "max_headlines_per_event": int(sample["n_headlines"].max()),
    }
    (METRICS_DIR / "data_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return sample, corpus, summary, dist


def load_events(split=None):
    """The shared sample table (built on first use). ``split`` = 'train' / 'val' / 'test' or None for all."""
    if not EVENTS_FILE.exists():
        build()
    df = pd.read_parquet(EVENTS_FILE)
    for c in LIST_COLUMNS:
        df[c] = df[c].map(list)
    return df if split is None else df[df["split"].eq(split)].reset_index(drop=True)


def load_headline_corpus():
    if not HEADLINES_FILE.exists():
        build()
    return pd.read_parquet(HEADLINES_FILE)


def iis_to_class(iis):
    return np.asarray(iis, dtype=np.int64) + 3


def class_to_iis(cls):
    return np.asarray(cls, dtype=np.int64) - 3


def main():
    sample, corpus, s, dist = build()
    print("=" * 78)
    print("Shared top-10 dataset (company-day events, pipeline labels and split)")
    print("=" * 78)
    print("Top 10 companies by headline count in news.csv:")
    print("  " + ", ".join(f"{r['symbol']} ({r['headlines_in_news_csv']:,})" for r in s["top10"]))
    print(f"  note: {s['alias_note']}")
    print("\nMatch check (headline -> company-day event -> IIS):")
    for k, v in s["match_checks"].items():
        print(f"  {k:<42} {v:>7,}")
    print("\nHeadline accounting (every top-10 headline in exactly one place):")
    for k, v in s["headline_accounting"].items():
        print(f"  {k:<42} {v:>7,}")
    print("\nSplit (chronological, pipeline partitions reused):")
    for name, r in s["split"].items():
        print(f"  {name:<6} {r['first_event']} .. {r['last_event']}   events {r['events']:>6,}   "
              f"headlines {r['headlines']:>6,}")
    print("\nIIS distribution (events):")
    print(dist.to_string())
    print(f"\nRAG corpus: {s['rag_corpus_headlines']:,} headlines, {s['rag_corpus_range'][0]} .. "
          f"{s['rag_corpus_range'][1]}")
    print("All match checks passed.")


if __name__ == "__main__":
    main()
