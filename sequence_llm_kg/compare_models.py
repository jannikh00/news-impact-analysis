"""Parts 1.4 and 2.3 - comparison of all classifiers on the same 1,981 test events, with uncertainty.

Reads the per-event test predictions written by tfidf_baseline.py, lstm_classifier.py,
transformer_classifier.py, llm_classifier.py and rag_classifier.py (outputs/predictions/) and
produces the evidence for the discussion questions:

1. Main table: accuracy, macro-precision/-recall/-F1, balanced accuracy, with 95% bootstrap
   confidence intervals (1,000 resamples of the test events, seed 42).
2. Paired comparisons (same resampled events for both models): difference in macro-F1 and
   accuracy with 95% CI and the share of resamples in which the first model wins; McNemar's
   exact test on accuracy (discordant pairs).
3. Per-class F1 of every model (figure + CSV).
4. Example headlines that the models got right or wrong.
5. RAG vs LLM-only: events fixed / broken by RAG, prediction shift toward 0, results
   by type of retrieved context (share of same-company headlines, similarity of the best
   match), and fully printed examples with the retrieved headlines.

Outputs: outputs/metrics/comparison_main.csv, comparison_paired.csv, per_class_f1.csv,
sequence_examples.csv, rag_by_context.csv, rag_analysis.json, rag_examples.md;
outputs/figures/comparison_macro_f1.png, per_class_f1.png.

Usage:  python compare_models.py
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from common.config import FIG_DIR, IIS_CLASSES, METRICS_DIR, PRED_DIR, SEED
from common.metrics import _plt, compute_metrics

MAIN = [  # (model key, display name, family)
    ("majority", "Majority class (IIS 0)", "baseline"),
    ("tfidf_logreg", "TF-IDF logistic regression", "TF-IDF"),
    ("tfidf_mlp", "TF-IDF MLP", "TF-IDF"),
    ("tfidf_mlp_weighted", "TF-IDF MLP, class-weighted", "TF-IDF"),
    ("lstm", "LSTM", "LSTM"),
    ("lstm_weighted", "LSTM, class-weighted", "LSTM"),
    ("transformer", "Transformer", "Transformer"),
    ("transformer_weighted", "Transformer, class-weighted", "Transformer"),
    ("llm_only", "LLM only (gpt-oss)", "LLM"),
    ("rag", "RAG (gpt-oss + FAISS)", "LLM"),
]
CONTEXT = [("pipeline_allcompany_tfidf_mlp", "Pipeline TF-IDF MLP, all companies (context)", "pipeline"),
           ("pipeline_allcompany_tfidf_mlp_weighted", "Pipeline TF-IDF MLP weighted, all companies (context)", "pipeline"),
           ("tfidf_mlp_losssel", "TF-IDF MLP, min-val-loss rule (supplementary)", "TF-IDF"),
           ("tfidf_mlp_weighted_losssel", "TF-IDF MLP weighted, min-val-loss rule (suppl.)", "TF-IDF")]
PAIRS = [("transformer", "lstm"), ("transformer_weighted", "lstm_weighted"),
         ("lstm", "tfidf_mlp"), ("transformer", "tfidf_mlp"),
         ("lstm_weighted", "tfidf_mlp_weighted"), ("transformer_weighted", "tfidf_mlp_weighted"),
         ("llm_only", "transformer"), ("llm_only", "transformer_weighted"), ("llm_only", "tfidf_mlp"),
         ("rag", "llm_only"), ("rag", "transformer"), ("llm_only", "majority")]
FAMILY_COLOR = {"baseline": "C7", "TF-IDF": "C0", "LSTM": "C1", "Transformer": "C2", "LLM": "C3",
                "pipeline": "C5"}
N_BOOT = 1000


def load_preds():
    base, preds = None, {}
    for key, _, _ in MAIN + CONTEXT:
        p = PRED_DIR / f"{key}_test_predictions.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if base is None:
            base = df[["sample_id", "symbol", "event_date", "n_headlines", "IIS"]]
        assert df["sample_id"].tolist() == base["sample_id"].tolist(), f"{key}: different test events"
        preds[key] = df["pred"].to_numpy()
    return base, preds


def macro_f1(y, p):
    f = []
    for c in IIS_CLASSES:
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def boot_indices(n, rng):
    return rng.integers(0, n, size=(N_BOOT, n))


def main():
    base, preds = load_preds()
    y = base["IIS"].to_numpy()
    n = len(y)
    rng = np.random.default_rng(SEED)
    B = boot_indices(n, rng)
    names = {k: d for k, d, _ in MAIN + CONTEXT}
    fam = {k: f for k, _, f in MAIN + CONTEXT}

    # 1. main table with bootstrap CIs
    boot_f1, rows = {}, []
    for key, disp, family in MAIN + CONTEXT:
        if key not in preds:
            continue
        p = preds[key]
        m = compute_metrics(y, p)
        f1s = np.array([macro_f1(y[b], p[b]) for b in B])
        accs = (p[B] == y[B]).mean(axis=1)
        boot_f1[key] = f1s
        rows.append({"model": key, "name": disp, "family": family, "role": "main" if (key, disp, family) in MAIN
                     else "context", "accuracy": m["accuracy"], "acc_ci_low": np.quantile(accs, .025),
                     "acc_ci_high": np.quantile(accs, .975), "macro_precision": m["macro_precision"],
                     "macro_recall": m["macro_recall"], "macro_f1": m["macro_f1"],
                     "f1_ci_low": np.quantile(f1s, .025), "f1_ci_high": np.quantile(f1s, .975),
                     "balanced_accuracy": m["balanced_accuracy"], "weighted_f1": m["weighted_f1"],
                     "share_pred_0": m["predicted_distribution"]["0"] / n})
    main_df = pd.DataFrame(rows)
    main_df.round(4).to_csv(METRICS_DIR / "comparison_main.csv", index=False)

    # 2. paired comparisons
    prow = []
    for a, b in PAIRS:
        if a not in preds or b not in preds:
            continue
        d_f1 = boot_f1[a] - boot_f1[b]
        d_acc = (preds[a][B] == y[B]).mean(1) - (preds[b][B] == y[B]).mean(1)
        a_ok, b_ok = preds[a] == y, preds[b] == y
        n01, n10 = int((~a_ok & b_ok).sum()), int((a_ok & ~b_ok).sum())
        mcn = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        prow.append({"model_a": a, "model_b": b,
                     "macro_f1_diff": macro_f1(y, preds[a]) - macro_f1(y, preds[b]),
                     "f1_diff_ci_low": np.quantile(d_f1, .025), "f1_diff_ci_high": np.quantile(d_f1, .975),
                     "p_a_better_f1": float((d_f1 > 0).mean()),
                     "accuracy_diff": float(a_ok.mean() - b_ok.mean()),
                     "acc_diff_ci_low": np.quantile(d_acc, .025), "acc_diff_ci_high": np.quantile(d_acc, .975),
                     "a_right_b_wrong": n10, "a_wrong_b_right": n01, "mcnemar_p": mcn})
    paired = pd.DataFrame(prow)
    paired.round(4).to_csv(METRICS_DIR / "comparison_paired.csv", index=False)

    # 3. per-class F1
    pcf = pd.DataFrame({names[k]: [compute_metrics(y, preds[k])["per_class"][str(c)]["f1"] for c in IIS_CLASSES]
                        for k, _, _ in MAIN if k in preds}, index=[f"{c:+d}" for c in IIS_CLASSES]).T
    pcf.round(4).to_csv(METRICS_DIR / "per_class_f1.csv")

    plot_main(main_df)
    plot_per_class(pcf)

    # 4. Sequence-model examples: extreme events where models disagree
    ev = pd.read_parquet(PRED_DIR.parents[1] / "data" / "top10_events.parquet", columns=["sample_id", "raw_text"])
    ex = base.merge(ev, on="sample_id")
    for k in ["tfidf_mlp", "lstm", "transformer", "llm_only", "rag"]:
        ex[f"pred_{k}"] = preds[k]
    seq_right = (ex["pred_transformer"] == ex["IIS"]) | (ex["pred_lstm"] == ex["IIS"])
    picks = pd.concat([
        ex[(ex["IIS"] != 0) & seq_right & (ex["pred_tfidf_mlp"] != ex["IIS"])].head(3).assign(case="sequence model right, TF-IDF wrong"),
        ex[(ex["IIS"] != 0) & ~seq_right & (ex["pred_tfidf_mlp"] == ex["IIS"])].head(3).assign(case="TF-IDF right, sequence models wrong"),
        ex[(ex["IIS"].abs() == 3) & (ex[[f"pred_{k}" for k in ["tfidf_mlp", "lstm", "transformer"]]].ne(ex["IIS"], axis=0).all(axis=1))].head(3)
          .assign(case="extreme event missed by all trained models"),
        ex[(ex["IIS"] != 0) & (ex["pred_llm_only"] == ex["IIS"]) & (ex["pred_transformer"] != ex["IIS"])].head(3)
          .assign(case="LLM right, Transformer wrong"),
    ])
    picks.to_csv(METRICS_DIR / "sequence_examples.csv", index=False)

    rag_summary = rag_analysis(base, preds, y)

    # print
    show = main_df[main_df["role"] == "main"].copy()
    print("=" * 110)
    print("ALL MODELS ON THE SAME 1,981 TOP-10 TEST EVENTS (2018) - 95% bootstrap CIs")
    print("=" * 110)
    for _, r in show.iterrows():
        print(f"  {r['name']:<30} acc {r['accuracy']:.3f} [{r['acc_ci_low']:.3f}, {r['acc_ci_high']:.3f}]   "
              f"macro-P {r['macro_precision']:.3f}  macro-R {r['macro_recall']:.3f}  "
              f"macro-F1 {r['macro_f1']:.3f} [{r['f1_ci_low']:.3f}, {r['f1_ci_high']:.3f}]   "
              f"pred 0: {100 * r['share_pred_0']:.0f}%")
    print("\nContext rows:")
    for _, r in main_df[main_df["role"] == "context"].iterrows():
        print(f"  {r['name']:<48} acc {r['accuracy']:.3f}   macro-F1 {r['macro_f1']:.3f}")
    print("\nPaired comparisons (A - B on the same events):")
    for _, r in paired.iterrows():
        print(f"  {r['model_a']:<21} vs {r['model_b']:<19} dF1 {r['macro_f1_diff']:+.3f} "
              f"[{r['f1_diff_ci_low']:+.3f}, {r['f1_diff_ci_high']:+.3f}] P(A better) {r['p_a_better_f1']:.2f} | "
              f"dAcc {r['accuracy_diff']:+.3f} McNemar p {r['mcnemar_p']:.3g}")
    print("\nPer-class F1:")
    print(pcf.round(3).to_string())
    print("\nRAG vs LLM-only:", json.dumps(rag_summary["overall"], indent=None))


def rag_analysis(base, preds, y):
    retr = pd.read_json(PRED_DIR / "rag_retrievals.jsonl", lines=True).set_index("sample_id")
    df = base.copy()
    df["llm"], df["rag"] = preds["llm_only"], preds["rag"]
    rag_pred = pd.read_csv(PRED_DIR / "rag_test_predictions.csv").set_index("sample_id")
    llm_pred = pd.read_csv(PRED_DIR / "llm_only_test_predictions.csv").set_index("sample_id")
    df["n_context"] = df["sample_id"].map(rag_pred["n_context"])
    df["top_sim"] = df["sample_id"].map(rag_pred["top_similarity"])
    df["same_co"] = df["sample_id"].map(rag_pred["context_same_company"])
    df["llm_reason"], df["rag_reason"] = df["sample_id"].map(llm_pred["reason"]), df["sample_id"].map(rag_pred["reason"])
    df["fixed"] = (df["llm"] != df["IIS"]) & (df["rag"] == df["IIS"])
    df["broken"] = (df["llm"] == df["IIS"]) & (df["rag"] != df["IIS"])
    df["changed"] = df["llm"] != df["rag"]

    def block(g):
        return pd.Series({"events": len(g), "changed": int(g["changed"].sum()), "fixed": int(g["fixed"].sum()),
                          "broken": int(g["broken"].sum()),
                          "acc_llm": (g["llm"] == g["IIS"]).mean(), "acc_rag": (g["rag"] == g["IIS"]).mean(),
                          "f1_llm": macro_f1(g["IIS"].to_numpy(), g["llm"].to_numpy()),
                          "f1_rag": macro_f1(g["IIS"].to_numpy(), g["rag"].to_numpy()),
                          "pred0_llm": (g["llm"] == 0).mean(), "pred0_rag": (g["rag"] == 0).mean(),
                          "nonzero_recall_llm": ((g["llm"] != 0) & (g["IIS"] != 0)).sum() / max((g["IIS"] != 0).sum(), 1),
                          "nonzero_recall_rag": ((g["rag"] != 0) & (g["IIS"] != 0)).sum() / max((g["IIS"] != 0).sum(), 1)})

    df["context_company"] = pd.cut(df["same_co"].fillna(0), [-1, 0, 2, 5],
                                   labels=["no same-company headline", "1-2 same-company", "3-5 same-company"])
    df["top_similarity_bin"] = pd.cut(df["top_sim"].fillna(0), [-1, 0.5, 0.6, 0.7, 0.8, 0.95],
                                      labels=["no context", "0.50-0.60", "0.60-0.70", "0.70-0.80", "0.80-0.95"])
    df["true_class"] = np.where(df["IIS"] == 0, "IIS 0", np.where(df["IIS"] > 0, "IIS > 0", "IIS < 0"))
    parts = []
    for col in ["context_company", "top_similarity_bin", "true_class"]:
        t = df.groupby(col, observed=True).apply(block, include_groups=False).reset_index().rename(columns={col: "group"})
        t.insert(0, "breakdown", col)
        parts.append(t)
    by = pd.concat(parts)
    by.round(4).to_csv(METRICS_DIR / "rag_by_context.csv", index=False)

    overall = {"events": int(len(df)), "changed_by_rag": int(df["changed"].sum()), "fixed": int(df["fixed"].sum()),
               "broken": int(df["broken"].sum()), "pred0_llm": round(float((df["llm"] == 0).mean()), 4),
               "pred0_rag": round(float((df["rag"] == 0).mean()), 4),
               "mean_abs_pred_llm": round(float(np.abs(df["llm"]).mean()), 4),
               "mean_abs_pred_rag": round(float(np.abs(df["rag"]).mean()), 4),
               "changes_toward_0": int((df["changed"] & (np.abs(df["rag"]) < np.abs(df["llm"]))).sum()),
               "changes_away_from_0": int((df["changed"] & (np.abs(df["rag"]) > np.abs(df["llm"]))).sum()),
               "sign_flips": int((df["changed"] & (np.sign(df["rag"]) * np.sign(df["llm"]) < 0)).sum())}

    # examples: fixed and broken, non-zero true labels first, deterministic order
    def pick(mask, k):
        cand = df[mask].copy()
        cand["prio"] = (cand["IIS"] != 0).astype(int) * 10 + cand["n_context"].fillna(0)
        return cand.sort_values(["prio", "event_date"], ascending=[False, True]).head(k)
    ex = pd.concat([pick(df["fixed"], 4).assign(case="RAG fixed the LLM-only answer"),
                    pick(df["broken"], 4).assign(case="RAG broke a correct LLM-only answer")])
    md = []
    for _, r in ex.iterrows():
        rr = retr.loc[r["sample_id"]]
        md.append(f"**{r['case']}: {r['sample_id']}** - true IIS {r['IIS']:+d} | LLM-only {r['llm']:+d} | RAG {r['rag']:+d}\n")
        md.append("Target headlines: " + " | ".join(f"\"{h}\"" for h in rr["headlines"][:4]) +
                  (" | ..." if len(rr["headlines"]) > 4 else "") + "\n")
        md.append("| # | company | published | days earlier | similarity | retrieved headline |\n|---|---|---|---:|---:|---|")
        for i, c in enumerate(rr["retrieved"], 1):
            days = (pd.Timestamp(rr["first_pub_date"]) - pd.Timestamp(c["pub_date"])).days
            md.append(f"| {i} | {c['symbol']} | {c['pub_date']} | {days} | {c['similarity']:.3f} | {c['headline']} |")
        md.append(f"\nLLM-only reason: _{r['llm_reason']}_  \nRAG reason: _{r['rag_reason']}_\n")
    (METRICS_DIR / "rag_examples.md").write_text("\n".join(md))
    summary = {"overall": overall, "examples": ex[["sample_id", "case", "IIS", "llm", "rag"]].to_dict("records")}
    (METRICS_DIR / "rag_analysis.json").write_text(json.dumps(summary, indent=2, default=int))
    return summary


def plot_main(df):
    plt = _plt()
    d = df[df["role"] == "main"].sort_values("macro_f1")
    y = np.arange(len(d))
    colors = [FAMILY_COLOR[f] for f in d["family"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, (col, lo, hi, title) in zip(axes, [("macro_f1", "f1_ci_low", "f1_ci_high", "Macro-F1"),
                                               ("accuracy", "acc_ci_low", "acc_ci_high", "Accuracy")]):
        err = np.vstack([d[col] - d[lo], d[hi] - d[col]])
        ax.barh(y, d[col], xerr=err, color=colors, capsize=3)
        maj = df.loc[df["model"] == "majority", col].iloc[0]
        ax.axvline(maj, color="black", linestyle="--", linewidth=1, label="majority class")
        ax.set_yticks(y, d["name"])
        ax.set_xlabel(title)
        ax.set_title(f"{title} with 95% bootstrap CI")
        ax.grid(True, axis="x", alpha=0.3)
    from matplotlib.patches import Patch
    handles = [Patch(color=c, label=f) for f, c in FAMILY_COLOR.items() if f in set(d["family"])]
    handles.append(axes[0].get_lines()[-1])
    fig.legend(handles=handles, labels=[h.get_label() for h in handles], loc="lower center", ncol=len(handles))
    fig.suptitle("All classifiers on the same 1,981 test events")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG_DIR / "comparison_macro_f1.png", dpi=150)
    plt.close(fig)


def plot_per_class(pcf):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(pcf.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    fig.colorbar(im, ax=ax, label="F1")
    for i in range(pcf.shape[0]):
        for j in range(pcf.shape[1]):
            v = pcf.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.5 else "black")
    ax.set_xticks(range(pcf.shape[1]), [f"IIS {c}" for c in pcf.columns])
    ax.set_yticks(range(pcf.shape[0]), pcf.index)
    ax.set_title("F1 per IIS class (test, n = 1,981)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "per_class_f1.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
