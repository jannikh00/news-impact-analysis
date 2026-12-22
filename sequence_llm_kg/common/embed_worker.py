"""Embedding worker: encodes texts with the sentence-transformer and writes the vectors to a .npy file.

It runs as a separate process (``python -m common.embed_worker <texts.json> <out.npy>``),
started by common/retrieval.embed_texts. Reason: torch (sentence-transformers) and
faiss each bundle their own OpenMP runtime on macOS; once both are initialized in
one process it aborts ("OMP: Error #15") or segfaults. Keeping torch in this
worker and faiss in the main process avoids that without the unsafe
KMP_DUPLICATE_LIB_OK workaround.
"""

import json
import sys

import numpy as np


def main(texts_path, out_path, model_name):
    from sentence_transformers import SentenceTransformer
    texts = json.loads(open(texts_path, encoding="utf-8").read())
    model = SentenceTransformer(model_name, device="cpu")
    parts = [model.encode(texts[i:i + 5000], batch_size=128, normalize_embeddings=True, convert_to_numpy=True,
                          show_progress_bar=False) for i in range(0, len(texts), 5000)]  # chunks: bounded memory
    np.save(out_path, np.vstack(parts).astype(np.float32))


if __name__ == "__main__":
    main(*sys.argv[1:4])
