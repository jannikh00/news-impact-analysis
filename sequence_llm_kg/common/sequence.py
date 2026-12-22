"""Tokenization, vocabulary, batching and the training loop shared by the LSTM and Transformer classifiers.

Preprocessing and tokenization (identical for both models, and the same text
normalization as the pipeline's TF-IDF baseline, so all three see the same words)
1. Each headline is normalized by the pipeline's ``utils.clean_text``: HTML and URLs
   removed; tickers -> ``tickertoken``, money amounts -> ``moneytoken``,
   percentages -> ``pcttoken``, fiscal quarters -> ``quarter``, other numbers
   -> ``numtoken``; lowercased; contracted negations expanded ("don't" ->
   "do not"); no stop-word removal, so negation survives.
2. Word tokens are taken with the pipeline's token pattern ``\\b[a-z][a-z-]+\\b``
   (words of 2+ letters, hyphenated compounds such as ``better-than-expected``
   kept whole).
3. An event's headlines are joined in publication order with a ``<sep>``
   token between them, so a model can tell where one headline ends.
4. The sequence is truncated to MAX_LEN = 128 tokens (covers ~97 % of events;
   test p95 = 109 tokens) and right-padded with ``<pad>`` (id 0).
5. The vocabulary is built from the **training events only**: every token
   seen at least MIN_FREQ = 2 times; everything else maps to ``<unk>``.

Training loop (``train_classifier``, also used by the TF-IDF MLP): mini-batch
Adam, gradient clipping at 1.0, seed 42, CPU (deterministic). Model selection
and early stopping use the **validation macro-F1** (ties broken by lower
validation loss; patience 10 epochs without improvement; best weights
restored). The same rule is applied to every neural model in the comparison.

Why not the pipeline's rule (lowest validation loss)? With class-weighted loss the
validation loss is lowest after the first epoch, before the model has learned
anything: the first LSTM run selected epoch 1 (test macro-F1 0.101, below the
majority baseline) although validation macro-F1 kept rising to 0.126 at epochs
4-6 (see NOTES.md). Selecting on the evaluation metric, using validation data
only, avoids that. The test set is never used for selection.
"""

import re
import time
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from common.config import SEED
from utils import TEXT_SEPARATOR, TOKEN_PATTERN  # pipeline/utils.py

PAD, UNK, SEP = "<pad>", "<unk>", "<sep>"
MAX_LEN = 128
MIN_FREQ = 2
_TOKEN = re.compile(TOKEN_PATTERN)


def tokenize(text):
    """Cleaned event text -> list of tokens with <sep> between headlines."""
    tokens = []
    for i, headline in enumerate(text.split(TEXT_SEPARATOR)):
        if i:
            tokens.append(SEP)
        tokens.extend(_TOKEN.findall(headline))
    return tokens


class Vocab:
    def __init__(self, token_lists, min_freq=MIN_FREQ):
        counts = Counter(t for toks in token_lists for t in toks if t != SEP)
        self.itos = [PAD, UNK, SEP] + sorted(t for t, c in counts.items() if c >= min_freq)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.train_token_count = sum(counts.values())
        self.train_types = len(counts)

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens, max_len=MAX_LEN):
        ids = [self.stoi.get(t, 1) for t in tokens[:max_len]]
        return ids or [1]  # an empty text becomes a single <unk>


def encode_split(texts, vocab, max_len=MAX_LEN):
    """Padded id matrix (n, max_len) and true lengths; reports truncation and OOV rate."""
    token_lists = [tokenize(t) for t in texts]
    ids = [vocab.encode(t, max_len) for t in token_lists]
    X = np.zeros((len(ids), max_len), dtype=np.int64)
    for i, row in enumerate(ids):
        X[i, :len(row)] = row
    lengths = np.array([len(r) for r in ids], dtype=np.int64)
    n_tokens = sum(min(len(t), max_len) for t in token_lists)
    unk = int((X == 1).sum())
    stats = {"truncated": int(sum(len(t) > max_len for t in token_lists)),
             "oov_rate": round(unk / max(n_tokens, 1), 4), "mean_len": round(float(lengths.mean()), 1)}
    return torch.as_tensor(X), torch.as_tensor(lengths), stats


@dataclass
class SeqTrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 40
    patience: int = 10
    grad_clip: float = 1.0
    seed: int = SEED

    def to_dict(self):
        return asdict(self)


def set_seed(seed=SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


@torch.no_grad()
def predict_logits(model, X, lengths, batch=512):
    model.eval()
    return torch.cat([model(X[i:i + batch], lengths[i:i + batch]) for i in range(0, len(X), batch)])


def predict_proba(model, X, lengths):
    return torch.softmax(predict_logits(model, X, lengths), dim=1).numpy()


def train_classifier(model, data, config, class_weights=None, label=""):
    """Train with checkpoint selection / early stopping on validation macro-F1; returns (history, info).

    data: dict with 'train' and 'val' -> (X, lengths, y class indices) tensors. X holds token ids for
        the sequence models or dense TF-IDF rows for the MLP (whose forward ignores ``lengths``).
    class_weights: optional array of 7 weights for the cross-entropy (weighted variant); the logged
        validation loss uses the same weights.
    """
    weight = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    gen = torch.Generator().manual_seed(config.seed)
    Xtr, Ltr, ytr = data["train"]
    Xva, Lva, yva = data["val"]

    history, best, best_state, stale, t0 = [], (-1.0, float("-inf")), None, 0, time.time()
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(Xtr), generator=gen).split(config.batch_size):
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx], Ltr[idx]), ytr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            opt.step()
            total += loss.item() * len(idx)
        logits = predict_logits(model, Xva, Lva)
        val_loss = float(loss_fn(logits, yva))
        pred = logits.argmax(1).numpy()
        row = {"epoch": epoch, "train_loss": total / len(Xtr), "val_loss": val_loss,
               "val_accuracy": float((pred == yva.numpy()).mean()),
               "val_macro_f1": float(f1_score(yva.numpy(), pred, labels=range(7), average="macro", zero_division=0))}
        history.append(row)
        score = (round(row["val_macro_f1"], 6), -round(val_loss, 6))  # macro-F1 first, then lower loss
        improved = score > best
        if improved:
            best, stale = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        print(f"  [{label}] epoch {epoch:2d}  train loss {row['train_loss']:.4f}  val loss {val_loss:.4f}  "
              f"val acc {row['val_accuracy']:.3f}  val macro-F1 {row['val_macro_f1']:.3f}{'  *' if improved else ''}",
              flush=True)
        if stale >= config.patience:
            break
    model.load_state_dict(best_state)
    hist = pd.DataFrame(history)
    best_row = hist.loc[(hist["val_macro_f1"].round(6) == best[0]) & (hist["val_loss"].round(6) == -best[1])].iloc[0]
    info = {"epochs_run": len(hist), "best_epoch": int(best_row["epoch"]), "selection": "max validation macro-F1",
            "best_val_macro_f1": round(float(best_row["val_macro_f1"]), 5),
            "best_val_loss": round(float(best_row["val_loss"]), 5), "train_seconds": round(time.time() - t0, 1)}
    return hist, info


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# --- experiment helpers shared by lstm_classifier.py and transformer_classifier.py -----------------

def balanced_class_weights(y, n_classes=7):
    """n / (k * count_c) from the training labels - identical to the TF-IDF weighted variant (and the pipeline)."""
    counts = np.bincount(np.asarray(y), minlength=n_classes)
    return len(y) / (n_classes * np.maximum(counts, 1))


def prepare_sequences(events, verbose=True):
    """Tokenize all splits, build the training vocabulary, return tensors + stats."""
    from common.data import iis_to_class
    split = {s: events[events["split"].eq(s)].reset_index(drop=True) for s in ["train", "val", "test"]}
    vocab = Vocab([tokenize(t) for t in split["train"]["text"]])
    data, stats = {}, {"vocab_size": len(vocab), "train_token_types": vocab.train_types,
                       "max_len": MAX_LEN, "min_freq": MIN_FREQ}
    for s, df in split.items():
        X, L, st = encode_split(df["text"], vocab)
        data[s] = (X, L, torch.as_tensor(iis_to_class(df["IIS"])))
        stats[s] = {"events": len(df), **st}
    if verbose:
        ex = split["test"].loc[split["test"]["n_headlines"].eq(2)].iloc[0]
        toks = tokenize(ex["text"])
        print("Preprocessing / tokenization example (test event " + ex["sample_id"] + "):")
        print(f"  raw headlines : {ex['raw_text'][:150]}")
        print(f"  cleaned text  : {ex['text'][:150]}")
        print(f"  tokens        : {toks[:24]}")
        print(f"  token ids     : {vocab.encode(toks)[:24]}")
        print(f"Vocabulary (training events only, min freq {MIN_FREQ}): {len(vocab):,} ids "
              f"(incl. <pad>, <unk>, <sep>) from {vocab.train_types:,} token types")
        for s in ["train", "val", "test"]:
            print(f"  {s:<5} events {stats[s]['events']:>5,}  mean length {stats[s]['mean_len']:>5}  "
                  f"truncated at {MAX_LEN}: {stats[s]['truncated']:>3}  OOV rate {stats[s]['oov_rate']:.3f}")
    return split, vocab, data, stats
