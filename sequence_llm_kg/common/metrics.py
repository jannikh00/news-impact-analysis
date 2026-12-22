"""Evaluation shared by all five classifiers: metrics, prediction files, confusion matrices, learning curves.

Every model is scored with exactly the same function on exactly the same test
events, so the numbers in the comparison tables are like-for-like:

- accuracy
- macro-precision, macro-recall, macro-F1 over all seven IIS classes
  (``labels=[-3..3]``, ``zero_division=0``: a class never predicted scores 0
  precision instead of being dropped from the average)
- balanced accuracy and weighted-F1 (supplementary)
- per-class precision / recall / F1 / support
- the 7x7 confusion matrix (rows = observed IIS, columns = predicted IIS)

``save_results`` writes  outputs/metrics/<model>_metrics.json,
outputs/metrics/<model>_confusion.csv, outputs/predictions/<model>_test_predictions.csv
and outputs/figures/<model>_confusion.png. ``print_summary`` prints the test-results
block shown in the run logs.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from common.config import FIG_DIR, IIS_CLASSES, METRICS_DIR, PRED_DIR

# --- chart style: plain matplotlib defaults ------------------------------------------------------
SERIES = [f"C{i}" for i in range(10)]  # matplotlib's default colour cycle (tab10)


def style_axes(ax):
    """Light grid on matplotlib's default axes."""
    ax.grid(True, alpha=0.3)
    ax.set_axisbelow(True)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("default")
    return plt


# --- metrics ---------------------------------------------------------------------------------------

def compute_metrics(y_true, y_pred):
    """All metrics for IIS labels (-3 .. +3). Returns a JSON-ready dict."""
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=IIS_CLASSES, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=IIS_CLASSES)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=IIS_CLASSES, average="weighted", zero_division=0)),
        "per_class": {str(c): {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                               "support": int(s[i]), "predicted": int(cm[:, i].sum())}
                      for i, c in enumerate(IIS_CLASSES)},
        "confusion_matrix": cm.tolist(),
        "predicted_distribution": {str(c): int((y_pred == c).sum()) for c in IIS_CLASSES},
    }


def save_results(model, test, y_pred, title=None, extra=None, proba=None, pred_columns=None):
    """Write metrics JSON, confusion CSV/PNG and the per-event test predictions for one model.

    test: the test events (sample_id, symbol, event_date, IIS, ...), same order as y_pred.
    proba: optional (n, 7) class probabilities, saved as p_-3 .. p_3 columns.
    pred_columns: optional dict of extra per-event columns for the predictions CSV.
    """
    m = compute_metrics(test["IIS"], y_pred)
    m = {"model": model, **m, **({"run": extra} if extra else {})}
    for d in (METRICS_DIR, PRED_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / f"{model}_metrics.json").write_text(json.dumps(m, indent=2, default=str))
    pd.DataFrame(m["confusion_matrix"], index=pd.Index(IIS_CLASSES, name="observed"),
                 columns=pd.Index(IIS_CLASSES, name="predicted")).to_csv(METRICS_DIR / f"{model}_confusion.csv")

    preds = test[["sample_id", "symbol", "event_date", "n_headlines", "IIS"]].copy()
    preds["pred"] = np.asarray(y_pred, dtype=int)
    preds["correct"] = preds["pred"].eq(preds["IIS"])
    if proba is not None:
        for i, c in enumerate(IIS_CLASSES):
            preds[f"p_{c}"] = np.round(proba[:, i], 5)
    for name, values in (pred_columns or {}).items():
        preds[name] = values
    preds.to_csv(PRED_DIR / f"{model}_test_predictions.csv", index=False)
    plot_confusion(np.array(m["confusion_matrix"]), FIG_DIR / f"{model}_confusion.png", title or model)
    return m


def load_metrics(model):
    return json.loads((METRICS_DIR / f"{model}_metrics.json").read_text())


def print_summary(name, m, note=None):
    """Readable terminal block: headline metrics, per-class table, confusion matrix."""
    line = "=" * 78
    print(f"\n{line}\nTEST RESULTS - {name}   (n = {m['n']:,} test events, 2018)\n{line}")
    if note:
        print(note)
    print(f"  accuracy          {m['accuracy']:.4f}")
    print(f"  macro-precision   {m['macro_precision']:.4f}")
    print(f"  macro-recall      {m['macro_recall']:.4f}")
    print(f"  macro-F1          {m['macro_f1']:.4f}")
    print(f"  balanced accuracy {m['balanced_accuracy']:.4f}   weighted-F1 {m['weighted_f1']:.4f}")
    print("\n  per class      precision  recall     F1   support  predicted")
    for c, v in m["per_class"].items():
        print(f"  IIS {int(c):+d}        {v['precision']:9.3f} {v['recall']:7.3f} {v['f1']:6.3f} "
              f"{v['support']:9d} {v['predicted']:10d}")
    print("\n  confusion matrix (rows = observed IIS, columns = predicted IIS)")
    print("          " + "".join(f"{c:>6d}" for c in IIS_CLASSES))
    for c, row in zip(IIS_CLASSES, m["confusion_matrix"]):
        print(f"    {c:>+3d}   " + "".join(f"{v:6d}" for v in row))
    print(line)


# --- figures ---------------------------------------------------------------------------------------

def plot_confusion(cm, filepath, title):
    """Confusion matrix (counts) with scikit-learn's standard ConfusionMatrixDisplay."""
    from sklearn.metrics import ConfusionMatrixDisplay
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(np.asarray(cm), display_labels=[f"{c:+d}" for c in IIS_CLASSES]).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=True)
    ax.set_xlabel("Predicted IIS")
    ax.set_ylabel("True IIS")
    ax.set_title(title)
    fig.tight_layout()
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


def plot_learning_curves(histories, filepath, title, selected=None):
    """Learning curves, one column per run.

    Top row: training and validation loss per epoch. Bottom row (when recorded): validation
    macro-F1, the model-selection metric. The dashed line marks the selected epoch
    (``selected[name]``; default: highest validation macro-F1, else lowest validation loss).
    """
    plt = _plt()
    n = len(histories)
    has_f1 = all("val_macro_f1" in h for h in histories.values())
    rows = 2 if has_f1 else 1
    fig, axes = plt.subplots(rows, n, figsize=(5.5 * n, 3.6 * rows), squeeze=False)
    for col, (name, h) in enumerate(histories.items()):
        if selected and name in selected:
            sel = int(selected[name])
        elif has_f1:
            sel = int(h.loc[h["val_macro_f1"].idxmax(), "epoch"])
        else:
            sel = int(h.loc[h["val_loss"].idxmin(), "epoch"])
        ax = axes[0][col]
        ax.plot(h["epoch"], h["train_loss"], label="train loss")
        ax.plot(h["epoch"], h["val_loss"], label="validation loss")
        ax.axvline(sel, color="gray", linestyle="--", label=f"selected epoch ({sel})")
        ax.set_title(f"{name}: loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-entropy loss")
        ax.legend()
        ax.grid(True, alpha=0.3)
        if has_f1:
            ax2 = axes[1][col]
            ax2.plot(h["epoch"], h["val_macro_f1"], color="C2", label="validation macro-F1")
            ax2.axvline(sel, color="gray", linestyle="--", label=f"selected epoch ({sel})")
            ax2.set_title(f"{name}: validation macro-F1")
            ax2.set_xlabel("Epoch")
            ax2.set_ylabel("Macro-F1")
            ax2.legend()
            ax2.grid(True, alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filepath, dpi=150)
    plt.close(fig)
