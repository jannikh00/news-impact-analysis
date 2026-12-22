"""Vector store and date-filtered retrieval for the RAG classifier, reused by the vector-RAG QA baseline.

Document preparation
- Corpus: every headline of the top-10 companies in news.csv (44,076, 2009-2020),
  i.e. the training, validation and test periods plus the pre-2012 history.
- Chunking: one headline = one chunk. Headlines are 5-20 words, far below the
  embedding model's 256-token window, so there is nothing to split and no
  chunk overlap (N/A). No labels are stored with the corpus.
- The corpus is sorted by publication date (New York calendar day); the FAISS
  id of a headline is its position in that order.

Vector storage
- Embedding model: sentence-transformers/all-MiniLM-L6-v2 (384-d), embeddings
  L2-normalized. A small, fast general-purpose sentence encoder trained for
  semantic similarity of short texts - a good fit for headlines, runs on CPU
  in about a minute for the whole corpus. It is used only for retrieval; the
  classifier is gpt-oss.
- Vector store: FAISS IndexFlatIP (exact inner product = cosine similarity on
  normalized vectors). 44k x 384 floats fit easily in memory, so exact search
  is affordable and avoids approximate-search recall loss. Index and
  embeddings are cached in cache/rag/.

Retrieval strategy (``HeadlineRetriever.retrieve``)
1. Date filter inside the vector store: only ids [0, n_before) are searched,
   where n_before = number of corpus headlines published strictly before the
   target's earliest headline date (``faiss.IDSelectorRange``). So nothing
   from the target's date(s) or later can be returned.
2. Each target headline is one query (an event may have several); the top 50
   neighbours per query are pooled, keeping the best similarity per headline.
3. Copies of the target are removed: a candidate whose normalized text
   (lowercase, alphanumerics only) equals a target headline (exact copy), or
   whose cosine similarity to a target headline is >= 0.95 (near copy: the
   same story re-posted, or a templated clone such as "Benzinga's Top
   Upgrades, Downgrades For <date>" that matches on wording, not content).
4. Near-duplicates among the candidates are removed: a candidate with cosine
   >= 0.95 to an already selected one (or the same normalized text) is
   skipped, so the K slots carry K different pieces of information.
5. Candidates below the relevance threshold (cosine 0.50, chosen on the
   validation events) are dropped as not relevant.
6. The remaining candidates are taken in order of cosine similarity until
   K = 5 are selected (any of the ten companies).
Every result is checked again (``check_result``): earlier date, not a target
headline, not a copy of it, no duplicates. Violations raise an error.
"""

import hashlib
import json
import re
import subprocess
import sys

import faiss
import numpy as np

from common.config import PKG_DIR, CACHE_DIR
from common.data import load_headline_corpus

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
K = 5
FETCH_PER_QUERY = 50
SIM_THRESHOLD = 0.50   # relevance floor (cosine), chosen on validation events
NEAR_COPY = 0.95       # cosine at or above which two headlines count as copies of each other
RAG_CACHE = CACHE_DIR / "rag"


def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def embed_texts(texts, verbose=False):
    """L2-normalized sentence embeddings, cached on disk by content hash.

    Encoding runs in a separate process (common/embed_worker.py) so that torch and
    faiss never share a process (their two OpenMP runtimes crash together on macOS).
    """
    texts = [str(t) for t in texts]
    key = hashlib.sha256(json.dumps([EMBED_MODEL, texts]).encode()).hexdigest()[:20]
    out = RAG_CACHE / "embeddings" / f"{key}.npy"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        src = out.with_suffix(".json")
        src.write_text(json.dumps(texts))
        if verbose:
            print(f"  embedding {len(texts):,} texts with {EMBED_MODEL} (worker process) ...", flush=True)
        subprocess.run([sys.executable, "-m", "common.embed_worker", str(src), str(out), EMBED_MODEL],
                       cwd=PKG_DIR, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        src.unlink()
    X = np.load(out)
    assert X.shape[0] == len(texts)
    return X


class HeadlineRetriever:
    def __init__(self, corpus=None, verbose=True):
        self.faiss = faiss
        self.corpus = (load_headline_corpus() if corpus is None else corpus).reset_index(drop=True)
        assert self.corpus["pub_date"].is_monotonic_increasing, "corpus must be in date order"
        assert (self.corpus["headline_id"].to_numpy() == np.arange(len(self.corpus))).all()
        self.pub_dates = self.corpus["pub_date"].to_numpy()
        self.norm = self.corpus["headline"].map(normalize).to_numpy()
        self.index = self._load_or_build(verbose)

    def embed(self, texts):
        return embed_texts(texts)

    def _load_or_build(self, verbose):
        RAG_CACHE.mkdir(parents=True, exist_ok=True)
        tag = f"{len(self.corpus)}_{EMBED_MODEL.split('/')[-1]}"
        idx_path = RAG_CACHE / f"headlines_{tag}.faiss"
        if idx_path.exists():
            index = self.faiss.read_index(str(idx_path))
            if verbose:
                print(f"Vector store: loaded FAISS IndexFlatIP with {index.ntotal:,} headline vectors "
                      f"({index.d}-d, {EMBED_MODEL})")
            return index
        if verbose:
            print(f"Embedding {len(self.corpus):,} headlines with {EMBED_MODEL} (one headline = one chunk) ...")
        X = embed_texts(self.corpus["headline"], verbose=verbose)
        index = self.faiss.IndexFlatIP(X.shape[1])
        index.add(X)  # ids 0..n-1 = chronological corpus order
        self.faiss.write_index(index, str(idx_path))
        if verbose:
            print(f"Vector store: built FAISS IndexFlatIP with {index.ntotal:,} vectors ({X.shape[1]}-d)")
        return index

    def n_before(self, cutoff_date):
        """Number of corpus headlines published strictly before ``cutoff_date`` (YYYY-MM-DD)."""
        return int(np.searchsorted(self.pub_dates, cutoff_date, side="left"))

    def retrieve(self, target_headlines, cutoff_date, k=K, threshold=SIM_THRESHOLD, exclude_ids=(), query_vectors=None):
        """Top-k earlier, non-duplicate, relevant headlines for an event. Returns (rows, diagnostics).

        query_vectors: optional precomputed embeddings of ``target_headlines`` (one row each); computing
        them for all targets in one batch is much faster than one worker call per event.
        """
        n_before = self.n_before(cutoff_date)
        diag = {"n_earlier_headlines": n_before, "candidates": 0, "removed_exact_copy_of_target": 0,
                "removed_near_copy_of_target": 0, "removed_near_duplicate": 0, "removed_below_threshold": 0,
                "returned": 0}
        if n_before == 0:
            diag["case"] = "no_earlier_headlines"
            return [], diag
        q = self.embed(target_headlines) if query_vectors is None else np.asarray(query_vectors, dtype=np.float32)
        params = self.faiss.SearchParameters(sel=self.faiss.IDSelectorRange(0, n_before))
        D, I = self.index.search(q, min(FETCH_PER_QUERY, n_before), params=params)
        best = {}
        for d_row, i_row in zip(D, I):
            for d, i in zip(d_row, i_row):
                if i >= 0 and (i not in best or d > best[i]):
                    best[int(i)] = float(d)
        diag["candidates"] = len(best)
        target_norm = {normalize(h) for h in target_headlines}
        exclude_ids = set(exclude_ids)
        rows, seen, kept_vecs = [], set(), []
        for i, sim in sorted(best.items(), key=lambda kv: -kv[1]):
            if self.norm[i] in target_norm or i in exclude_ids:
                diag["removed_exact_copy_of_target"] += 1
                continue
            if sim >= NEAR_COPY:  # sim = max cosine to any target headline
                diag["removed_near_copy_of_target"] += 1
                continue
            vec = self.index.reconstruct(i)
            if self.norm[i] in seen or any(float(vec @ v) >= NEAR_COPY for v in kept_vecs):
                diag["removed_near_duplicate"] += 1
                continue
            if sim < threshold:
                diag["removed_below_threshold"] += 1
                continue
            seen.add(self.norm[i])
            kept_vecs.append(vec)
            r = self.corpus.iloc[i]
            rows.append({"headline_id": int(r["headline_id"]), "pub_date": r["pub_date"], "symbol": r["symbol"],
                         "headline": r["headline"], "publisher": r["publisher"], "url": r["URL"],
                         "similarity": round(sim, 4)})
            if len(rows) == k:
                break
        diag["returned"] = len(rows)
        diag["case"] = "context" if rows else "no_relevant_earlier_headlines"
        check_result(rows, target_headlines, cutoff_date)
        return rows, diag


def check_result(rows, target_headlines, cutoff_date):
    """Hard leakage checks on one retrieval result (raise on any violation)."""
    target_norm = {normalize(h) for h in target_headlines}
    norms = [normalize(r["headline"]) for r in rows]
    assert all(r["pub_date"] < cutoff_date for r in rows), "retrieved a headline from the target date or later"
    assert not (set(norms) & target_norm), "retrieved the target headline or a copy of it"
    assert len(norms) == len(set(norms)), "retrieved duplicate headlines"
    assert all("IIS" not in r for r in rows), "labels must never travel with retrieved headlines"
