"""Transformer-encoder classifier of financial news market impact (IIS -3 .. +3).

Built only from PyTorch components (torch.nn.TransformerEncoder /
TransformerEncoderLayer) and **trained from scratch on this task**; no
pretrained language model (no BERT or similar) is used anywhere.

Same samples, labels, split, preprocessing, vocabulary and training loop as the
LSTM (lstm_classifier.py, common/sequence.py), so the two differ only in the
sequence encoder.

Components and architectural choices (reported in 1.2)
1. Text preprocessing and tokenization - common/sequence.py (pipeline clean_text,
   pipeline token pattern, <sep> between headlines, training-only vocabulary,
   truncation/padding to 128 tokens).
2. Token embeddings - nn.Embedding(V, 128, padding_idx=0), random init,
   trained from scratch (same reasons as the LSTM), scaled by sqrt(d_model).
3. Positional embeddings - fixed **sinusoidal** encodings (Vaswani et al.
   2017), added to the token embeddings. Chosen over learnable positions
   because they add no parameters to a model trained on only 7k events and
   give every position up to 128 a sensible encoding even if it is rare in
   training (most events are < 40 tokens long).
4. Encoder - 2 x nn.TransformerEncoderLayer: d_model 128, **4 attention
   heads** (32 dims each), **feed-forward dimension 256**, GELU, dropout 0.2,
   pre-layer-norm (norm_first=True, more stable for small models trained
   from scratch), final LayerNorm. Padding positions are masked out of the
   attention (src_key_padding_mask).
5. Classification - **masked mean pooling** over the non-padding token
   representations, dropout, nn.Linear(128, 7). Mean pooling instead of a
   [CLS] token: with short texts and little data, averaging all tokens gives
   a more stable summary than a single learned query position.

Training: Adam (lr 5e-4 - lower than the LSTM's 1e-3, as usual for attention
models without warm-up; weight decay 1e-4), batch 64, <= 40 epochs, selection
and early stopping on validation macro-F1 (patience 10), gradient clipping
1.0, seed 42, CPU. Two variants: plain cross-entropy (``transformer``)
and class-weighted cross-entropy (``transformer_weighted``).

Usage:
    python transformer_classifier.py
"""

import json
import math

import pandas as pd
import torch
import torch.nn as nn

from common.config import FIG_DIR, IIS_CLASSES, METRICS_DIR, ensure_dirs
from common.data import class_to_iis, load_events
from common.metrics import load_metrics, plot_learning_curves, print_summary, save_results
from common.sequence import (MAX_LEN, SeqTrainConfig, balanced_class_weights, count_parameters, predict_proba,
                             prepare_sequences, set_seed, train_classifier)

D_MODEL = 128
N_HEADS = 4
FF_DIM = 256
N_LAYERS = 2
DROPOUT = 0.2
POSITIONAL = "sinusoidal (fixed)"
POOLING = "masked mean pooling over non-padding tokens"
CONFIG = SeqTrainConfig(lr=5e-4, weight_decay=1e-4, batch_size=64, max_epochs=40, patience=10)


class SinusoidalPositionalEncoding(nn.Module):
    """PE[pos, 2i] = sin(pos / 10000^(2i/d)), PE[pos, 2i+1] = cos(...); a fixed buffer, not trained."""

    def __init__(self, d_model, max_len=MAX_LEN):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerClassifier(nn.Module):
    """Token embedding + sinusoidal positions -> TransformerEncoder -> masked mean pool -> linear (7 classes)."""

    def __init__(self, vocab_size, n_classes=7):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, D_MODEL, padding_idx=0)
        self.positions = SinusoidalPositionalEncoding(D_MODEL)
        self.input_dropout = nn.Dropout(DROPOUT)
        layer = nn.TransformerEncoderLayer(d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=FF_DIM, dropout=DROPOUT,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=N_LAYERS, norm=nn.LayerNorm(D_MODEL),
                                             enable_nested_tensor=False)
        self.dropout = nn.Dropout(DROPOUT)
        self.classifier = nn.Linear(D_MODEL, n_classes)

    def forward(self, ids, lengths=None):
        pad = ids.eq(0)                                                        # (batch, seq) True at padding
        x = self.embedding(ids) * math.sqrt(D_MODEL)
        x = self.input_dropout(self.positions(x))
        h = self.encoder(x, src_key_padding_mask=pad)                          # (batch, seq, 128)
        keep = (~pad).unsqueeze(-1).float()
        pooled = (h * keep).sum(1) / keep.sum(1).clamp_min(1.0)                # masked mean pooling
        return self.classifier(self.dropout(pooled))                           # (batch, 7) logits


def main():
    ensure_dirs()
    events = load_events()
    split, vocab, data, prep_stats = prepare_sequences(events)
    weights = balanced_class_weights(data["train"][2].numpy())
    test = split["test"]

    results, histories, runs, selected = {}, {}, {}, {}
    for name, w, title in [("transformer", None, "Transformer"),
                           ("transformer_weighted", weights, "Transformer, class-weighted")]:
        set_seed(CONFIG.seed)
        model = TransformerClassifier(len(vocab))
        print(f"\nTraining {title}  ({count_parameters(model):,} trainable parameters)")
        hist, info = train_classifier(model, data, CONFIG, class_weights=w, label=name)
        proba = predict_proba(model, data["test"][0], data["test"][1])
        histories[title], selected[title] = hist, info["best_epoch"]
        hist.to_csv(METRICS_DIR / f"{name}_history.csv", index=False)
        runs[name] = {**info, "loss": "cross-entropy" if w is None else "class-weighted cross-entropy"}
        print(f"  -> best epoch {info['best_epoch']} of {info['epochs_run']} ({info['train_seconds']} s)")
        results[name] = save_results(name, test, class_to_iis(proba.argmax(1)), f"{title} (top-10)", runs[name], proba)

    plot_learning_curves(histories, FIG_DIR / "transformer_learning_curves.png", "Transformer - learning curves",
                         selected)
    config = {
        "token_embedding": {"type": "trained from scratch (random init, nn.Embedding)", "dim": D_MODEL,
                            "scaled_by": "sqrt(d_model)"},
        "positional_embedding": POSITIONAL, "max_len": MAX_LEN,
        "encoder": {"layers": N_LAYERS, "d_model": D_MODEL, "attention_heads": N_HEADS, "feedforward_dim": FF_DIM,
                    "activation": "gelu", "dropout": DROPOUT, "norm_first": True,
                    "padding": "src_key_padding_mask"},
        "classification": POOLING + " -> dropout -> Linear(128, 7)",
        "optimizer": "Adam", "train": CONFIG.to_dict(),
        "trainable_parameters": count_parameters(TransformerClassifier(len(vocab))),
        "class_weights": dict(zip(map(str, IIS_CLASSES), weights.round(4).tolist())),
        "preprocessing": prep_stats, "runs": runs,
    }
    (METRICS_DIR / "transformer_config.json").write_text(json.dumps(config, indent=2))

    print("\nArchitecture: "
          f"{N_LAYERS} encoder layers | {N_HEADS} heads | d_model {D_MODEL} | feed-forward {FF_DIM} | "
          f"{POSITIONAL} positions | {POOLING} | Adam lr {CONFIG.lr} | batch {CONFIG.batch_size}")
    print_summary("Transformer (plain cross-entropy)", results["transformer"])
    print_summary("Transformer (class-weighted cross-entropy)", results["transformer_weighted"])
    rows = []
    for m in ["majority", "tfidf_mlp", "tfidf_mlp_weighted", "lstm", "lstm_weighted", "transformer",
              "transformer_weighted"]:
        try:
            r = load_metrics(m)
        except FileNotFoundError:
            continue
        rows.append({"model": m, **{k: round(r[k], 4) for k in ["accuracy", "macro_precision", "macro_recall",
                                                                "macro_f1"]}})
    print("\nSame 1,981 test events - Transformer next to the LSTM and the TF-IDF baseline:")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
