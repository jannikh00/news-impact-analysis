# Sequence Models, LLMs and Knowledge Graphs

Extends the event-study pipeline (`../pipeline/`) with LSTM and Transformer classifiers, gpt-oss
classification with and without retrieval (RAG), and a small financial knowledge graph with
GraphRAG question answering. Everything is built on the pipeline's data, labels (Information
Impact Score, IIS -3..+3) and chronological split; nothing in `../pipeline/` is changed.

Decisions and problems along the way: [`NOTES.md`](NOTES.md).

| Model (1,981 test events, 2018) | Accuracy | Macro-F1 |
|---|---:|---:|
| Majority class (always 0) | 0.740 | 0.121 |
| TF-IDF MLP (baseline) | 0.672 | **0.195** |
| BiLSTM | 0.643 | 0.163 |
| Transformer encoder | 0.632 | 0.163 |
| gpt-oss, zero-shot | 0.548 | 0.173 |
| gpt-oss + FAISS retrieval (RAG) | 0.562 | 0.160 |

| QA on the Gilead / Kite knowledge graph | Key facts found |
|---|---:|
| GraphRAG (SPARQL templates + gpt-oss) | **20 / 20** |
| Vector RAG (same articles, same LLM) | 6 / 20 |
| Vector RAG, one chunk per article | 12 / 20 |

## Setup

```bash
cd news-impact-analysis
source .venv/bin/activate                 # Python 3.12 environment of the pipeline
pip install -r sequence_llm_kg/requirements.txt
cp sequence_llm_kg/.env.example sequence_llm_kg/.env   # fill in NRP_LLM_BASE_URL, NRP_LLM_API_KEY, NRP_LLM_MODEL
cd sequence_llm_kg
```

The pipeline outputs must exist (`../pipeline/datasets/news.csv`, `historical_impacts_values.csv`,
`../pipeline/outputs/artifacts/events.csv`, `../pipeline/outputs/predictions/...`), i.e. pipeline
scripts 1-3 have been run. Every script below runs without arguments.

## Run order

| Step | Command | What it does | Time |
|---|---|---|---|
| data | `python -m common.data` | top-10 companies, company-day events with raw headlines, match checks, pipeline split | 10 s |
| baseline | `python tfidf_baseline.py` | pipeline TF-IDF -> MLP recipe retrained on the top-10 training events | 15 s |
| LSTM | `python lstm_classifier.py` | BiLSTM classifier (plain and class-weighted) | ~8 min |
| Transformer | `python transformer_classifier.py` | Transformer-encoder classifier (plain and class-weighted) | ~15 min |
| LLM | `python llm_classifier.py` | gpt-oss without retrieval, 1,981 test events (cached) | ~7 min |
| RAG | `python rag_classifier.py` | FAISS retrieval of earlier headlines + gpt-oss | ~8 min |
| compare | `python compare_models.py` | all models on the same events, bootstrap CIs, paired tests, RAG analysis | 1 min |
| articles | `python kg/build_articles.py` | the 20 selected GILD articles (+ Gilead press releases, local only) | 1 min |
| extract | `python kg/extract_triples.py` | gpt-oss extracts candidate triples (cached) | 2 min |
| validate | `python kg/validate_triples.py` | automatic + reviewed validation sheet `kg/validation_sample.csv` | 1 s |
| KG | `python kg/build_kg.py` | OWL ontology + RDF knowledge graph (`kg/*.ttl`), integrity checks | 2 s |
| GraphRAG | `python graph_rag.py` | GraphRAG on the three questions (or `python graph_rag.py "question"`) | 30 s |
| vector RAG | `python conventional_rag_qa.py` (and `--diverse`) | vector-RAG QA baseline on the same 20 articles | 30 s |
| QA scoring | `python qa_compare.py` | side-by-side scoring of GraphRAG and vector RAG | 1 s |
| figures | `python kg/draw_kg.py` | ontology diagram, KG overview, multi-hop path figure | 5 s |
| replot | `python tools/replot_figures.py` | redraw every figure from saved results (no training, no LLM calls) | 15 s |

LLM responses are cached in `cache/llm/` (keyed by model, settings and prompt), so re-runs cost
no API calls. Seeds are fixed (42); neural models train on CPU and are deterministic.

## Layout

```
common/            config, shared dataset (data.py), metrics + figures, sequence-model tools,
                   gpt-oss client, LLM classification loop, retrieval (FAISS), QA prompt
lstm_classifier.py, transformer_classifier.py, llm_classifier.py, rag_classifier.py, graph_rag.py
                   the five main programs
tfidf_baseline.py, compare_models.py, conventional_rag_qa.py, qa_compare.py   supporting programs
kg/                ontology.py/.ttl, kg_facts.py, build_kg.py, knowledge_graph.ttl, article list,
                   LLM extraction + validation sheet, provenance of every KG relation, figures script
tools/             replot_figures.py
outputs/           metrics/, predictions/, figures/, logs/, qa_runs/  (small result files)
data/, cache/, kg/articles/, .env   local only (git-ignored)
```
