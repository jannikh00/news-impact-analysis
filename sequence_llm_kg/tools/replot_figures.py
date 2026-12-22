"""Redraw every figure from saved results, without retraining a model or calling the LLM.

Learning curves come from outputs/metrics/*_history.csv (selected epoch from *_metrics.json),
confusion matrices from the confusion_matrix in *_metrics.json. The plot functions are the same
ones the training scripts use (common/metrics.py), so a change of style there only needs:

    python tools/replot_figures.py

compare_models.py, qa_compare.py and kg/draw_kg.py draw their own figures from saved files and
run in seconds; this script runs them too. No metric, prediction or result file is changed
except the comparison tables those three scripts rewrite (deterministic, same content).
"""

import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
from common.config import FIG_DIR, METRICS_DIR  # noqa: E402
from common.metrics import plot_confusion, plot_learning_curves  # noqa: E402

LEARNING_CURVES = {
    "tfidf_learning_curves.png": ("TF-IDF MLP (top-10) - learning curves",
                                  [("tfidf_mlp", "TF-IDF MLP"), ("tfidf_mlp_weighted", "TF-IDF MLP, class-weighted")]),
    "lstm_learning_curves.png": ("LSTM - learning curves", [("lstm", "LSTM"), ("lstm_weighted", "LSTM, class-weighted")]),
    "transformer_learning_curves.png": ("Transformer - learning curves",
                                        [("transformer", "Transformer"),
                                         ("transformer_weighted", "Transformer, class-weighted")]),
}
CONFUSION_TITLES = {
    "majority": "Majority class (IIS 0)",
    "tfidf_logreg": "TF-IDF logistic regression (top-10)",
    "tfidf_mlp": "TF-IDF MLP (top-10)",
    "tfidf_mlp_weighted": "TF-IDF MLP, class-weighted (top-10)",
    "tfidf_mlp_losssel": "tfidf_mlp_losssel",
    "tfidf_mlp_weighted_losssel": "tfidf_mlp_weighted_losssel",
    "lstm": "LSTM (top-10)",
    "lstm_weighted": "LSTM, class-weighted (top-10)",
    "transformer": "Transformer (top-10)",
    "transformer_weighted": "Transformer, class-weighted (top-10)",
    "llm_only": "LLM only (gpt-oss)",
    "rag": "RAG (gpt-oss + FAISS)",
    "pipeline_allcompany_tfidf_mlp": "pipeline allcompany tfidf mlp",
    "pipeline_allcompany_tfidf_mlp_weighted": "pipeline allcompany tfidf mlp weighted",
}


def main():
    for png, (title, runs) in LEARNING_CURVES.items():
        histories, selected = {}, {}
        for model, label in runs:
            histories[label] = pd.read_csv(METRICS_DIR / f"{model}_history.csv")
            selected[label] = json.loads((METRICS_DIR / f"{model}_metrics.json").read_text())["run"]["best_epoch"]
        plot_learning_curves(histories, FIG_DIR / png, title, selected)
        print("redrew", png)
    for model, title in CONFUSION_TITLES.items():
        m = json.loads((METRICS_DIR / f"{model}_metrics.json").read_text())
        plot_confusion(np.array(m["confusion_matrix"]), FIG_DIR / f"{model}_confusion.png", title)
        print("redrew", f"{model}_confusion.png")
    for script in ["compare_models.py", "qa_compare.py", "kg/draw_kg.py"]:
        print(f"\n--- {script} ---")
        sys.argv = [str(PKG / script)]
        runpy.run_path(str(PKG / script), run_name="__main__")


if __name__ == "__main__":
    main()
