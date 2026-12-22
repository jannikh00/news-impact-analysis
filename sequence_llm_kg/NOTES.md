# Working notes

Decisions, deviations, problems and numbers, in the order they came up (December 2026).

## Pipeline facts checked in code

- Top 10 by headline count: KR 5,057, GILD 4,938, VTRS 4,416, MDT 4,414, HD 4,409, FDX 4,356,
  FCX 4,252, WDC 4,176, AVGO 4,130, CSX 3,928. VTRS headlines start in 2009, i.e. they are Mylan
  (MYL) history through `ticker_aliases.csv` (MYL -> VTRS, Mylan + Upjohn = Viatris 2020).
- Split (seed 42, 2012-2018): train 2012-01-03..2017-06-30 (7,167 events, 19,182 headlines),
  val 2017-07-06..2018-01-09 (876 / 2,393), test 2018-01-12..2018-12-27 (1,981 / 6,886).
  Test IIS: -3 29, -2 49, -1 195, 0 1,465, +1 184, +2 40, +3 19.
- 15,517 top-10 headlines lie outside 2012-2018 (pipeline `excluded_outside_period`), plus 98 in
  window-excluded events.

## Design decisions

- Sample unit: **company-day event** (the pipeline's unit) for every classifier.
- Knowledge-graph topic: **GILD - Kite Pharma acquisition and Yescarta (CAR-T), 2017-2018**.
- LLM budget: **full test set**, 1,981 events per LLM classifier. Calls in total: 3,962
  classification + 20 extraction + 9 QA + 11 smoke/dry-run + 20 discarded (see "Extraction
  reproducibility" below).
- Class imbalance: **train both** plain and class-weighted versions of every neural model;
  compare like with like.
- Article text: the first plan was to fetch the Benzinga bodies. Benzinga answered every request
  with a Cloudflare block page ("Sorry, you have been blocked"), so nothing was fetched and no
  workaround was tried. Instead the original Gilead/Kite press releases from gilead.com
  (robots.txt allows it) serve as supporting text for 15 items; 5 items stay headline-only.
  15 pages fetched once, 2 s apart, cached in `kg/articles/` (git-ignored).

## Data (common/data.py)

- The pipeline's events.csv keeps only the cleaned text; the LLM needs raw headlines. The events
  were rebuilt from news.csv with the pipeline's own mapping (`map_to_event_date`, calendar-day
  bundles -> trading day). Check: all 15,181 top-10 events rebuilt; cleaning the raw headlines
  reproduces the pipeline's text for 15,181 / 15,181; 10,024 / 10,024 split events join one-to-one
  to historical_impacts_values.csv with the same IIS; every one of the 44,076 top-10 headlines is
  accounted for (19,182 train + 2,393 val + 6,886 test + 15,517 outside period + 98 window-excluded).
- RAG corpus: all 44,076 top-10 headlines, 2009-07-21..2020-06-11, date-ordered, no labels.

## Sequence models

- TF-IDF baseline: the pipeline's vectorizer settings, but **fit on the top-10 training events
  only** (the pipeline fit on train+validation text) so the validation tail is fully held out,
  like the sequence-model vocabulary.
- **Model-selection rule changed to validation macro-F1 for every neural model** (the pipeline
  used the lowest validation loss). Evidence from the first runs with the lowest-loss rule: the
  class-weighted LSTM was selected at epoch 1 (test macro-F1 0.101, accuracy 0.204 - below the
  majority class) while its validation macro-F1 kept rising to 0.126 by epochs 4-6; the plain
  TF-IDF MLP collapsed to "always 0" (macro-F1 0.1215). With validation macro-F1: TF-IDF MLP
  0.1948, LSTM 0.1633 / 0.1670 (weighted). The lowest-loss TF-IDF runs are kept as supplementary
  rows (`tfidf_mlp_losssel`, `tfidf_mlp_weighted_losssel`).
- Embeddings trained from scratch (no GloVe): the placeholder tokens (numtoken, moneytoken,
  tickertoken) have no pretrained vectors, the comparison stays controlled (all three models
  learn from the same 7,167 events), no 1 GB download. Downside: data-starved embeddings.
- The weighted LSTM's best validation macro-F1 was at the last allowed epoch (40); its
  validation loss rises from epoch 1 (overfitting under the weighted loss), and validation
  macro-F1 is noisy (876 events, 13-26 per extreme class). Not extended further.
- Results are deterministic: the final logged reruns reproduced all numbers exactly.

## LLM classification and RAG

- gpt-oss on NRP: base URL `https://ellm.nrp-nautilus.io/v1`, model `gpt-oss`; temperature 0,
  top_p 1, max_tokens 2048, reasoning_effort low - identical for LLM-only, RAG, extraction,
  GraphRAG and vector-RAG QA. Smoke test 1 call, dry runs 5 + 5.
- LLM-only: 1,981 events (1,969 API calls + 12 prompts already cached), 398 s with 8 workers,
  0 format retries, 0 fallbacks, all `finish_reason=stop`, 1.18 M prompt / 117 k completion
  tokens. RAG: 1,981 events (1,976 API calls + 5 cached), 0 format retries, 0 fallbacks,
  1 connection retry (API error, resent after a pause), 1.49 M / 125 k tokens.
- Re-runs read every gpt-oss answer from the cache (no API calls, same results). The logs in
  outputs/logs/ are from the original runs; the client counters in outputs/metrics/ come from a
  later cached re-run (api_calls 0, cache_hits 1981).
- Prompt choices: training base rates in the prompt (the only label information; from training
  events); no absolute dates (the target has none, context items show "N days earlier") to limit
  look-ahead from the LLM's pretraining.
- macOS problem: torch (sentence-transformers) and faiss each bundle libomp; in one process the
  search aborted ("OMP: Error #15") or segfaulted (exit 139). Not fixed with the unsafe
  KMP_DUPLICATE_LIB_OK; instead embedding runs in a worker process (`common/embed_worker.py`) and
  faiss in the main process. One 44k-item encode call also crashed on the 8 GB machine -> chunks.
- FAISS id-range filter = date filter (corpus in date order). Verified: FAISS similarities equal
  a numpy brute force (max |diff| 0.0) and all ids are inside the allowed range.
- Retrieval tuning on **validation** events only: many top matches were templated clones
  ("Benzinga's Top Upgrades, Downgrades For <date>", Vetr ratings, monthly portfolio updates)
  with cosine 0.95-0.99. Added: near-copy of target (cos >= 0.95) excluded; near-duplicates among
  results suppressed; relevance threshold 0.50 (9 of 876 validation events without context).
- RAG test run: 9,617 headlines retrieved (4.86 per event); 0 on/after the target date, 0 copies,
  0 duplicates, 0 label fields; removed before ranking: 924 exact copies, 7,018 near copies,
  4,596 near-duplicates, 4,685 below threshold; 20 events without context (classified from the
  target alone with a "none found" note).
- Result: RAG accuracy 0.562 vs 0.548, macro-F1 0.160 vs 0.173. 362 predictions changed (139
  fixed, 111 broken), 208 toward 0. Negative result reported as is.

## Knowledge graph and GraphRAG

- 20 articles (A01-A20), IIS of their GILD trading days: +3 (2017-08-28, three items), -2
  (2017-09-26), +1 (2018-06-04, 2018-12-04), 0 otherwise.
- Extraction: gpt-oss, 252 candidate triples (all 20 replies valid JSON). Validation: evidence
  quote found in the text 220 (87.3%), schema fit 233 (92.5%); verdicts Y 168 (66.7%), P 38
  (15.1%), N 46 (18.3%). Headline-only articles: 45.5% N vs 12.5% for press-release articles -
  the LLM invents quotes and facts when the input is thin (e.g. "Morgan Stanley upgraded Gilead",
  "shares rose 5%"). 21 invented MarketImpact triples (text has no impact scores). One temporal
  error (Kite "subsidiaryOf" Gilead from A05, before the deal closed).
- Human check of 40 sampled triples: 37 of 40 agree with the review verdict; the 3 differences
  are Y -> P (stricter).
- Ontology change after validation: Organization superclass (Company, Regulator,
  ResearchInstitution) so the NCI is not forced into Company; partOf (Event -> Event).
- KG: 102 nodes, 640 instance triples (+244 ontology); 187 instance relations: 103 from validated
  LLM triples, 6 manual, 78 from data (news.csv metadata, event-study IIS/CAR).
- Market impact caveat: the IIS is the GILD company-day reaction to all GILD news of that day, not
  to one article alone.
- Vector-RAG baseline: article header carries the same event-study IIS/CAR the KG has (fair
  information); chunks <= 800 chars, ~150 chars overlap; K = 5. Sensitivity variant `--diverse`
  (best chunk per article). GraphRAG: 20/20 key facts; vector RAG 6/20; diverse 12/20 (+1
  temporal error).

## Extraction reproducibility (problem found and fixed)

The extraction prompt contains the ontology vocabulary. After validation the ontology was refined
(Organization superclass, partOf). A logged re-run of kg/extract_triples.py therefore built a
different prompt, missed the LLM cache and got a different candidate set from gpt-oss (238
instead of the validated 252 triples, 20 new calls). That run was discarded: the vocabulary text
used at extraction time was reconstructed (verified byte-exact: 20 of 20 prompts hit the original
cache entries) and frozen in extract_triples.py as EXTRACTION_SCHEMA. Re-runs now reproduce the
validated 252 candidates, and llm_extracted_triples.csv / validation_sample.csv are identical to
the validated versions.

## Re-run check

The five main programs and both vector-RAG QA runs were re-run end to end. Every metric,
per-class value, confusion matrix, retrieval check, selected epoch, parameter count and QA answer
was identical to the original runs. Only run bookkeeping changed: train_seconds (LSTM 213.0 /
222.3 s, Transformer 629.3 / 233.7 s) and the LLM client counters. The original run's API calls and
times stay in `outputs/logs/`.

## Figure style

All figures use plain matplotlib defaults: default colour cycle, scikit-learn
ConfusionMatrixDisplay with the "Blues" colormap and a colour bar, standard learning-curve and bar
charts, and networkx graphs for the ontology, KG overview and multi-hop figures. The ontology
diagram's edges are read from kg/ontology.py; the KG overview is a column layout by node type.
`tools/replot_figures.py` redraws every figure from saved results (history CSVs, metrics JSONs,
qa_runs) without retraining or LLM calls.
