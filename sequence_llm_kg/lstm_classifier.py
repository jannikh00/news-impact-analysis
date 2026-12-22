"""LSTM classifier of financial news market impact (IIS -3 .. +3).

Sample: one company-day event of the ten companies with the most headlines
(all its headlines, in publication order). Label: the Information Impact
Score of that event. Split: the pipeline's chronological split (common/data.py).

Components
1. Text preprocessing and tokenization - common/sequence.py: pipeline clean_text
   normalization, pipeline word-token pattern, <sep> between headlines, vocabulary
   from training events only (min freq 2), truncation/padding to 128 tokens.
2. Token embedding - nn.Embedding(V, 128, padding_idx=0), **trained from
   scratch** together with the classifier. Why not GloVe: (a) the pipeline's
   normalization replaces numbers, amounts, percentages and tickers with
   placeholder tokens (numtoken, moneytoken, tickertoken) that have no
   pretrained vector, (b) it keeps the comparison controlled - TF-IDF, LSTM and
   Transformer all learn only from the same 7,167 training events, and (c) no
   ~1 GB download. Cost: embeddings learned from 7k events are data-starved
   (discussed in the report, 1.4 d).
3. LSTM layer - one bidirectional torch.nn.LSTM (hidden 64 per direction) over
   the packed (unpadded) sequence.
4. Classification layer - the last forward and last backward hidden states are
   concatenated (128-d), dropout, then nn.Linear(128, 7) -> logits for IIS -3 .. +3.

Training: Adam (lr 1e-3, weight decay 1e-4), batch 64, <= 40 epochs,
checkpoint selection and early stopping on validation macro-F1 (patience 10,
best weights restored; same rule for every neural model), gradient clipping
1.0, seed 42, CPU. Two variants: plain
cross-entropy (``lstm``) and class-weighted cross-entropy (``lstm_weighted``,
the same balanced weights as the TF-IDF baseline).

Outputs: outputs/metrics/lstm*_metrics.json, *_confusion.csv,
outputs/predictions/lstm*_test_predictions.csv, outputs/figures/lstm*_confusion.png,
outputs/figures/lstm_learning_curves.png, outputs/metrics/lstm_config.json.

Usage:
    python lstm_classifier.py
"""

import json

import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from common.config import FIG_DIR, IIS_CLASSES, METRICS_DIR, ensure_dirs
from common.data import class_to_iis, load_events
from common.metrics import load_metrics, plot_learning_curves, print_summary, save_results
from common.sequence import (SeqTrainConfig, balanced_class_weights, count_parameters, predict_proba,
                             prepare_sequences, set_seed, train_classifier)

EMBED_DIM = 128
HIDDEN = 64          # per direction
NUM_LAYERS = 1
BIDIRECTIONAL = True
DROPOUT = 0.4
CONFIG = SeqTrainConfig(lr=1e-3, weight_decay=1e-4, batch_size=64, max_epochs=40, patience=10)


class LSTMClassifier(nn.Module):
    """Embedding -> (Bi)LSTM -> final hidden states -> dropout -> linear layer (7 IIS classes)."""

    def __init__(self, vocab_size, n_classes=7):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=0)
        self.embed_dropout = nn.Dropout(DROPOUT)
        self.lstm = nn.LSTM(EMBED_DIM, HIDDEN, num_layers=NUM_LAYERS, batch_first=True,
                            bidirectional=BIDIRECTIONAL)
        out_dim = HIDDEN * (2 if BIDIRECTIONAL else 1)
        self.dropout = nn.Dropout(DROPOUT)
        self.classifier = nn.Linear(out_dim, n_classes)

    def forward(self, ids, lengths):
        x = self.embed_dropout(self.embedding(ids))                       # (batch, seq, 128)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)                                   # h_n: (layers*dirs, batch, 64)
        h = torch.cat([h_n[-2], h_n[-1]], dim=1) if BIDIRECTIONAL else h_n[-1]  # last fwd + last bwd state
        return self.classifier(self.dropout(h))                           # (batch, 7) logits


def main():
    ensure_dirs()
    events = load_events()
    split, vocab, data, prep_stats = prepare_sequences(events)
    weights = balanced_class_weights(data["train"][2].numpy())
    test = split["test"]

    results, histories, runs, selected = {}, {}, {}, {}
    for name, w, title in [("lstm", None, "LSTM"), ("lstm_weighted", weights, "LSTM, class-weighted")]:
        set_seed(CONFIG.seed)
        model = LSTMClassifier(len(vocab))
        print(f"\nTraining {title}  ({count_parameters(model):,} trainable parameters)")
        hist, info = train_classifier(model, data, CONFIG, class_weights=w, label=name)
        proba = predict_proba(model, data["test"][0], data["test"][1])
        histories[title], selected[title] = hist, info["best_epoch"]
        hist.to_csv(METRICS_DIR / f"{name}_history.csv", index=False)
        runs[name] = {**info, "loss": "cross-entropy" if w is None else "class-weighted cross-entropy"}
        print(f"  -> best epoch {info['best_epoch']} of {info['epochs_run']} ({info['train_seconds']} s)")
        results[name] = save_results(name, test, class_to_iis(proba.argmax(1)), f"{title} (top-10)", runs[name], proba)

    plot_learning_curves(histories, FIG_DIR / "lstm_learning_curves.png", "LSTM - learning curves", selected)
    config = {
        "embedding": {"type": "trained from scratch (random init, nn.Embedding)", "dim": EMBED_DIM, "padding_idx": 0},
        "lstm": {"hidden_per_direction": HIDDEN, "layers": NUM_LAYERS, "bidirectional": BIDIRECTIONAL,
                 "input": "packed sequence (padding skipped)"},
        "classification": "concat(last forward, last backward hidden state) -> dropout -> Linear(128, 7)",
        "dropout": DROPOUT, "optimizer": "Adam", "train": CONFIG.to_dict(),
        "trainable_parameters": count_parameters(LSTMClassifier(len(vocab))),
        "class_weights": dict(zip(map(str, IIS_CLASSES), weights.round(4).tolist())),
        "preprocessing": prep_stats, "runs": runs,
    }
    (METRICS_DIR / "lstm_config.json").write_text(json.dumps(config, indent=2))

    print_summary("LSTM (plain cross-entropy)", results["lstm"])
    print_summary("LSTM (class-weighted cross-entropy)", results["lstm_weighted"])
    rows = []
    for m in ["majority", "tfidf_mlp", "tfidf_mlp_weighted", "lstm", "lstm_weighted"]:
        try:
            r = load_metrics(m)
        except FileNotFoundError:
            continue
        rows.append({"model": m, **{k: round(r[k], 4) for k in ["accuracy", "macro_precision", "macro_recall",
                                                                "macro_f1"]}})
    print("\nSame 1,981 test events - LSTM next to the TF-IDF baseline:")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
