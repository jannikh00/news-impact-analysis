"""Conventional (vector) RAG question answering: the QA baseline for the GraphRAG comparison.

Reuses the RAG classifier's retrieval pipeline (same embedding model sentence-transformers/all-MiniLM-L6-v2,
same embedding worker, FAISS exact cosine search) on the **same 20 articles** as the knowledge
graph, with a QA prompt (common/qa.py, identical to GraphRAG's) and the same gpt-oss settings.

Document preparation
- One document per article: a header line + the article text (headline + Gilead press release,
  or headline only for the 5 items without a release; kg/build_articles.py).
- Header: "[A06] 2017-10-18 | publisher | headline | Gilead (GILD) market impact on this trading
  day: IIS +0, CAR +0.25%". The impact is event-study data that the KG also holds; putting it in the
  header gives both systems the same information, so the comparison is about retrieval and
  structure, not about access to different facts.
- Chunking: press releases are long (2-9k characters), so the body is split into chunks of at
  most 800 characters along sentence boundaries, with ~150 characters (whole sentences) of
  overlap; every chunk repeats the article header so it can be cited on its own.

Retrieval: embed the question, FAISS IndexFlatIP over the chunk embeddings, top K = 5 chunks by
cosine similarity (no date filter - QA, not prediction), ranked by similarity.

Sensitivity variant (--diverse): the same, but at most one chunk per article (the best-scoring
one), so long releases cannot fill all K slots. Reported next to the standard baseline in 3.5 to
check whether the GraphRAG advantage is only a weakness of naive top-k chunk retrieval.

Usage:
    python conventional_rag_qa.py              # the three evaluation questions (standard top-5 chunks)
    python conventional_rag_qa.py --diverse    # sensitivity variant: top-5 articles (best chunk each)
    python conventional_rag_qa.py "question"
"""

import argparse
import json
import re

import faiss
import numpy as np
import pandas as pd

from common.config import KG_DIR, QA_DIR, ensure_dirs
from common.llm_client import settings
from common.qa import QUESTIONS, answer
from common.retrieval import EMBED_MODEL, embed_texts

K = 5
CHUNK_CHARS = 800
OVERLAP_CHARS = 150


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"“(])", " ".join(text.split())) if s.strip()]


def chunk_body(body):
    """Sentence-aligned chunks of <= CHUNK_CHARS with ~OVERLAP_CHARS of whole-sentence overlap."""
    sents, chunks, cur = sentences(body), [], []
    for s in sents:
        if cur and len(" ".join(cur + [s])) > CHUNK_CHARS:
            chunks.append(" ".join(cur))
            keep = []
            while cur and len(" ".join(keep)) < OVERLAP_CHARS:  # carry the last sentences over
                keep.insert(0, cur.pop())
            cur = keep
        cur.append(s)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def build_chunks():
    arts = pd.read_csv(KG_DIR / "selected_articles.csv")
    rows = []
    for _, a in arts.iterrows():
        header = (f"[{a['article_id']}] {a['pub_date']} | {a['publisher']} | {a['headline']} | Gilead (GILD) market "
                  f"impact on this trading day ({a['event_date']}): IIS {int(a['IIS']):+d}, CAR {100 * a['CAR']:+.2f}%")
        path = KG_DIR / "articles" / f"{a['article_id']}.txt"
        text = path.read_text(encoding="utf-8") if path.exists() else a["headline"]
        parts = text.split("\n\n", 1)
        body = parts[1] if len(parts) > 1 else ""
        bodies = chunk_body(body) if body.strip() else [""]
        for i, c in enumerate(bodies):
            rows.append({"article_id": a["article_id"], "chunk": i, "header": header,
                         "text": header + ("\n" + c if c else "")})
    return pd.DataFrame(rows)


class ChunkIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        X = embed_texts(chunks["text"])
        self.index = faiss.IndexFlatIP(X.shape[1])
        self.index.add(X)

    def search(self, question, k=K, diverse=False):
        q = embed_texts([question])
        D, I = self.index.search(q, len(self.chunks) if diverse else k)
        out = self.chunks.iloc[I[0]].copy()
        out["similarity"] = np.round(D[0], 4)
        if diverse:  # best chunk per article, then the top k articles
            out = out.drop_duplicates("article_id").head(k)
        return out


def run(idx, question, qid=None, qtype=None, diverse=False):
    bar = "=" * 100
    name = "Vector-RAG (diverse: 1 chunk per article)" if diverse else "Vector-RAG"
    print(f"\n{bar}\n{name} question {qid or ''} ({qtype or 'ad hoc'})\n{bar}")
    print(f"[1] Question: {question}")
    hits = idx.search(question, diverse=diverse)
    print(f"[2] Retrieved top-{K} {'articles (best chunk each)' if diverse else 'chunks'} by cosine similarity "
          f"({EMBED_MODEL}, FAISS IndexFlatIP):")
    for _, h in hits.iterrows():
        print(f"      {h['similarity']:.3f}  [{h['article_id']}] chunk {h['chunk']}: "
              f"{h['text'].splitlines()[-1][:95]}")
    arts = sorted(hits["article_id"].unique())
    print(f"[3] Articles represented: {arts}")
    context = "Retrieved passages:\n" + "\n\n".join(h["text"] for _, h in hits.iterrows())
    print(f"[4] Context for gpt-oss: {len(context):,} characters")
    res = answer(question, context)
    cited = sorted(set(re.findall(r"\[(A\d{2})\]", res["answer"]) +
                       [s for s in res["sources"] if re.fullmatch(r"A\d{2}", str(s))]))
    print(f"[5] Answer (gpt-oss):\n      {res['answer']}")
    print(f"      cited sources: {cited}  | all cited ids were retrieved: {set(cited) <= set(arts)}")
    return {"question_id": qid, "question_type": qtype, "question": question,
            "system": "vector RAG (diverse)" if diverse else "vector RAG",
            "retrieved": hits[["article_id", "chunk", "similarity", "text"]].to_dict("records"),
            "retrieved_articles": arts, "context": context, "answer": res["answer"], "cited_sources": cited,
            "cited_subset_of_context": set(cited) <= set(arts),
            "generation_settings": {k: v for k, v in settings().items() if k != "base_url"}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("question", nargs="?")
    ap.add_argument("--diverse", action="store_true", help="at most one chunk per article (sensitivity variant)")
    args = ap.parse_args()
    ensure_dirs()
    chunks = build_chunks()
    s = settings()
    print(f"Corpus: {chunks['article_id'].nunique()} articles -> {len(chunks)} chunks (<= {CHUNK_CHARS} chars, "
          f"~{OVERLAP_CHARS} chars sentence overlap) | {EMBED_MODEL} | FAISS exact cosine | K = {K}")
    print(f"gpt-oss model {s['model']} | temperature {s['temperature']} | max_tokens {s['max_tokens']} | "
          f"reasoning_effort {s['reasoning_effort']}  (same as GraphRAG)")
    idx = ChunkIndex(chunks)
    prefix = "vectorrag_diverse" if args.diverse else "vectorrag"
    if args.question:
        out = run(idx, args.question, diverse=args.diverse)
        (QA_DIR / f"{prefix}_adhoc.json").write_text(json.dumps(out, indent=2))
        return
    for q in QUESTIONS:
        out = run(idx, q["question"], q["id"], q["type"], diverse=args.diverse)
        (QA_DIR / f"{prefix}_q{q['id']}.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved outputs/qa_runs/{prefix}_q1..q{len(QUESTIONS)}.json")


if __name__ == "__main__":
    main()
