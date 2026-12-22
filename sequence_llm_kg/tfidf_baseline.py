"""TF-IDF baseline (pipeline recipe) retrained on the top-10 companies with the shared split.

Why a retrain: the pipeline trained on all 360 companies. For a like-for-like
comparison the baseline must learn from the same top-10 training events and be
scored on the same 1,981 top-10 test events as the LSTM, Transformer, LLM and
RAG classifiers.

Recipe (unchanged from pipeline/2_sampling_vectorize.py and 3_classify.py)
- text: the cleaned event text (utils.clean_text; headlines joined with " | ")
- TfidfVectorizer: uni+bigrams, token pattern of the pipeline, min_df 5, max_df 0.95,
  1,000 features; **fit on the top-10 training events only**
- MLP 1000 -> 256 -> ReLU -> dropout 0.5 -> 64 -> ReLU -> 7 (utils.build_mlp),
  Adam lr 1e-3, weight decay 1e-4, batch 64, seed 42 (utils.CLASSIFY_CONFIG)
- Change, applied identically to the LSTM and Transformer: checkpoint
  selection / early stopping on validation macro-F1 (patience 10, <= 40
  epochs) with the shared loop in common/sequence.py, instead of the pipeline's lowest
  validation loss. Reason in common/sequence.py and NOTES.md.

Variants (both are reported)
- tfidf_mlp           plain cross-entropy (the pipeline's main model)
- tfidf_mlp_weighted  cross-entropy with balanced class weights n / (7 * n_c) from training labels
- tfidf_logreg        multinomial logistic regression, C = 1 (pipeline supplementary)
- majority            always the most frequent training IIS (0)
- tfidf_mlp_losssel, tfidf_mlp_weighted_losssel   supplementary: the same MLPs
  trained with the pipeline's own loop (utils.train_mlp: early stopping on validation
  loss, patience 10, <= 100 epochs), to show the effect of the selection rule

Context rows (clearly labelled, not retrained): the pipeline's all-company TF-IDF MLPs,
read from pipeline/outputs/predictions/classification_test_predictions.csv and
scored on the same top-10 test events.

Usage:
    python tfidf_baseline.py
"""

import json
import time

import numpy as np
import pandas as pd

from common.config import PIPELINE_OUT_DIR, FIG_DIR, IIS_CLASSES, METRICS_DIR, SEED, ensure_dirs
from common.data import class_to_iis, iis_to_class, load_events
from common.metrics import plot_learning_curves, print_summary, save_results
from common.sequence import SeqTrainConfig, predict_proba, set_seed, train_classifier

from utils import CLASSIFY_CONFIG, build_mlp, predict, train_mlp  # pipeline/utils.py

# Pipeline optimizer settings; selection rule shared with the LSTM / Transformer (validation macro-F1).
SHARED_CONFIG = SeqTrainConfig(lr=CLASSIFY_CONFIG.lr, weight_decay=CLASSIFY_CONFIG.weight_decay,
                           batch_size=CLASSIFY_CONFIG.batch_size, max_epochs=40, patience=10, grad_clip=1e9)


def balanced_class_weights(y, n_classes=7):
    """n / (k * count_c): scikit-learn's 'balanced' weights from the training labels (as in the pipeline)."""
    counts = np.bincount(y, minlength=n_classes)
    return len(y) / (n_classes * np.maximum(counts, 1))


def vectorize(train_text, other_texts):
    import importlib.util
    from sklearn.feature_extraction.text import TfidfVectorizer
    spec = importlib.util.spec_from_file_location("pipeline_sampling", PIPELINE_OUT_DIR.parent / "2_sampling_vectorize.py")
    pipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipe)  # only to read VECTORIZER_PARAMS; main() is not run
    vec = TfidfVectorizer(**pipe.VECTORIZER_PARAMS)
    X_train = vec.fit_transform(train_text)
    return vec, pipe.VECTORIZER_PARAMS, X_train, [vec.transform(t) for t in other_texts]


class TfidfMLP:
    """Wraps the pipeline's MLP (utils.build_mlp) so the shared loop can call model(X, lengths); lengths are ignored."""

    def __new__(cls, n_inputs):
        import torch.nn as nn

        class _M(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = build_mlp(n_inputs, 7, CLASSIFY_CONFIG)

            def forward(self, x, lengths=None):
                return self.mlp(x)
        return _M()


def train_a4(X, y, class_weights=None, label=""):
    """Pipeline MLP + optimizer settings, trained with the shared loop (selection on validation macro-F1)."""
    import torch
    set_seed(SEED)
    data = {s: (torch.as_tensor(X[s].toarray(), dtype=torch.float32), torch.zeros(X[s].shape[0], dtype=torch.long),
                torch.as_tensor(y[s])) for s in ["train", "val", "test"]}
    model = TfidfMLP(X["train"].shape[1])
    hist, info = train_classifier(model, data, SHARED_CONFIG, class_weights=class_weights, label=label)
    return predict_proba(model, data["test"][0], data["test"][1]), hist, info


def train_mlp_variant(X, y, class_weights=None):
    """Supplementary: the pipeline's own training loop (early stopping on validation loss)."""
    import torch
    torch.manual_seed(SEED); np.random.seed(SEED)
    weight = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32)
    model = build_mlp(X["train"].shape[1], 7, CLASSIFY_CONFIG)
    t0 = time.time()
    hist = train_mlp(model, torch.nn.CrossEntropyLoss(weight=weight), X["train"], y["train"], X["val"], y["val"],
                     CLASSIFY_CONFIG)
    proba = torch.softmax(torch.as_tensor(predict(model, X["test"])), dim=1).numpy()
    info = {"epochs_run": len(hist), "best_epoch": int(hist.loc[hist["val_loss"].idxmin(), "epoch"]),
            "train_seconds": round(time.time() - t0, 1)}
    return proba, hist, info


def pipeline_context_rows(test):
    """The pipeline's all-company models (trained on 160k events of 352 companies) scored on our top-10 test events."""
    pipe = pd.read_csv(PIPELINE_OUT_DIR / "predictions" / "classification_test_predictions.csv", dtype={"symbol": str})
    pipe["event_date"] = pd.to_datetime(pipe["date"])
    j = test.merge(pipe, on=["symbol", "event_date"], how="left", validate="one_to_one", suffixes=("", "_pipe"))
    assert j["pred_tfidf"].notna().all() and (j["IIS"] == j["IIS_pipe"]).all()
    return {"pipeline_allcompany_tfidf_mlp": j["pred_tfidf"].to_numpy(),
            "pipeline_allcompany_tfidf_mlp_weighted": j["pred_tfidf_weighted"].to_numpy()}


def main():
    ensure_dirs()
    events = load_events()
    split = {s: events[events["split"].eq(s)].reset_index(drop=True) for s in ["train", "val", "test"]}
    print(f"Top-10 events: train {len(split['train']):,} | val {len(split['val']):,} | test {len(split['test']):,}")

    vec, params, X_train, (X_val, X_test) = vectorize(split["train"]["text"], [split["val"]["text"], split["test"]["text"]])
    X = {"train": X_train, "val": X_val, "test": X_test}
    y = {s: iis_to_class(split[s]["IIS"]) for s in X}
    print(f"TF-IDF vocabulary fit on training text only: {len(vec.vocabulary_)} uni/bigrams "
          f"(min_df={params['min_df']}, max_df={params['max_df']}); "
          f"test events with an all-zero vector: {int((X_test.sum(axis=1) == 0).sum())}")

    weights = balanced_class_weights(y["train"])
    results, histories = {}, {}
    test = split["test"]

    selected = {}
    for name, w, title in [("tfidf_mlp", None, "TF-IDF MLP"),
                           ("tfidf_mlp_weighted", weights, "TF-IDF MLP, class-weighted")]:
        print(f"\nTraining {title} (pipeline architecture and optimizer, selection on validation macro-F1) ...")
        proba, hist, info = train_a4(X, y, w, label=name)
        histories[title], selected[title] = hist, info["best_epoch"]
        hist.to_csv(METRICS_DIR / f"{name}_history.csv", index=False)
        print(f"  -> best epoch {info['best_epoch']} of {info['epochs_run']} ({info['train_seconds']} s)")
        run = {**info, "config": {**CLASSIFY_CONFIG.to_dict(), **SHARED_CONFIG.to_dict()},
               "loss": "cross-entropy" if w is None else "class-weighted cross-entropy"}
        results[name] = save_results(name, test, class_to_iis(proba.argmax(1)), f"{title} (top-10)", run, proba)

    for name, w in [("tfidf_mlp_losssel", None), ("tfidf_mlp_weighted_losssel", weights)]:
        proba, _, info = train_mlp_variant(X, y, w)
        print(f"Supplementary {name} (pipeline loop, lowest validation loss): best epoch {info['best_epoch']} "
              f"of {info['epochs_run']}")
        results[name] = save_results(name, test, class_to_iis(proba.argmax(1)), name,
                                     {**info, "selection": "min validation loss (pipeline utils.train_mlp)"}, proba)

    print("Training logistic regression (supplementary) ...")
    from sklearn.linear_model import LogisticRegression
    logreg = LogisticRegression(C=1.0, max_iter=2000).fit(X["train"], y["train"])
    proba = logreg.predict_proba(X["test"])
    results["tfidf_logreg"] = save_results("tfidf_logreg", test, class_to_iis(proba.argmax(1)),
                                           "TF-IDF logistic regression (top-10)", {"C": 1.0}, proba)

    majority = int(pd.Series(split["train"]["IIS"]).mode().iloc[0])
    results["majority"] = save_results("majority", test, np.full(len(test), majority), "Majority class (IIS 0)",
                                       {"predicts": majority})

    for name, pred in pipeline_context_rows(test).items():
        results[name] = save_results(name, test, pred.astype(int), name.replace("_", " "),
                                     {"note": "Pipeline model trained on all companies; scored here on the top-10 test events"})

    plot_learning_curves(histories, FIG_DIR / "tfidf_learning_curves.png",
                         "TF-IDF MLP (top-10) - learning curves", selected)
    (METRICS_DIR / "tfidf_config.json").write_text(json.dumps(
        {"vectorizer": {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()},
         "vectorizer_fit_on": "top-10 training events only (2012-01-03 .. 2017-06-30)",
         "vocabulary_size": len(vec.vocabulary_), "mlp_config": CLASSIFY_CONFIG.to_dict(),
         "class_weights": dict(zip(map(str, IIS_CLASSES), np.round(weights, 4).tolist()))}, indent=2))

    print_summary("TF-IDF MLP (pipeline recipe, top-10, plain cross-entropy)", results["tfidf_mlp"])
    print_summary("TF-IDF MLP (pipeline recipe, top-10, class-weighted)", results["tfidf_mlp_weighted"])

    rows = [{"model": k, **{m: round(v[m], 4) for m in ["accuracy", "macro_precision", "macro_recall", "macro_f1",
                                                        "balanced_accuracy"]}} for k, v in results.items()]
    table = pd.DataFrame(rows)
    table.to_csv(METRICS_DIR / "tfidf_summary.csv", index=False)
    print("\nAll TF-IDF variants on the same 1,981 top-10 test events:")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
