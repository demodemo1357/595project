"""Update the inline paper with verified LR, SVM, XGBoost, and SFT BERT results."""
from pathlib import Path
import hashlib
import json
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from scipy.stats import rankdata

REPORT = Path(__file__).resolve().parents[1]
MODELS = REPORT.parent / "models_595"
sys.path.insert(0, str(MODELS / "scripts"))
from common import load_data, score, save_json

STUDY = MODELS / "embedding_table_comparison/regularization_search"
XGB_STUDY = MODELS / "xgboost_comparison/word_table"
METRICS = ["precision", "recall", "accuracy", "f1", "auc"]
LABELS = ["BERT table + LR", "BERT table + SVM", "BERT table + XGBoost", "SFT BERT (BCE)"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def checked_metrics(path, frame, expected):
    table = pd.read_csv(path)
    for key in ["sample_id", "source_group_id", "class_name", "authorship"]:
        assert table[key].tolist() == frame[key].tolist(), str(path)
    assert np.array_equal(table.gold, frame.misinformation_label)
    actual = score(frame, "misinformation_label", ["true", "false"], table.prediction.to_numpy())
    assert actual == {k: expected[k] for k in actual}
    continuous = table["score_false"] if "score_false" in table else table["logit_false"]
    assert np.isfinite(continuous).all()
    assert np.array_equal((continuous > 0).astype(int), table.prediction)
    precision, recall, f1, _ = precision_recall_fscore_support(
        table.gold, table.prediction, labels=[0, 1], average="macro", zero_division=0)
    auc = float(roc_auc_score(table.gold, continuous))
    rank = rankdata(continuous, method="average")
    p = int(table.gold.sum())
    rank_auc = (rank[table.gold == 1].sum() - p*(p+1)/2) / (p*(len(table)-p))
    assert np.isclose(auc, rank_auc, atol=1e-12)
    assert np.isclose(f1, expected["macro_f1"], atol=1e-12)
    reference_auc = expected.get("roc_auc", expected.get("auc"))
    if reference_auc is not None:
        assert np.isclose(auc, reference_auc, atol=1e-12)
    return {"precision": float(precision), "recall": float(recall),
            "accuracy": float(accuracy_score(table.gold, table.prediction)), "f1": float(f1), "auc": auc}


def make_plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(8.0, 3.0))
    x = np.arange(len(METRICS))
    width = .19
    colors = {"BERT table + XGBoost": "#aa4499", "BERT table + LR": "#4477aa",
              "BERT table + SVM": "#66ccee", "SFT BERT (BCE)": "#228833"}
    for index, metric in enumerate(METRICS):
        ordered = sorted(rows, key=lambda row: (row[metric], row["model"]))
        for position, row in enumerate(ordered):
            location = index + (position - (len(rows)-1)/2)*width
            bars = ax.bar([location], [row[metric]*100], width=width,
                          color=colors[row["model"]], zorder=3)
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8, rotation=90)
    ax.set_xticks(x, ["Precision", "Recall", "Accuracy", "F1", "ROC-AUC"])
    ax.set_ylim(0, 116)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_ylabel("Score (%)")
    ax.grid(axis="y", alpha=.2, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Patch(facecolor=colors[row["model"]], label=row["model"]) for row in rows]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1.17),
              ncol=4, frameon=False, fontsize=9, handlelength=1.4, columnspacing=1.1)
    fig.tight_layout()
    for suffix in ["pdf", "png"]:
        fig.savefig(REPORT / "figures" / ("encoder_comparison." + suffix), dpi=220, bbox_inches="tight")
    plt.close(fig)


def replace_block(source, name, body):
    pattern = rf"(?s)% BEGIN GENERATED: {name}.*?% END GENERATED: {name}"
    replacement = f"% BEGIN GENERATED: {name}\n{body}\n% END GENERATED: {name}"
    assert len(re.findall(pattern, source)) == 1, name
    return re.sub(pattern, lambda _: replacement, source)


def main():
    frames, hashes = load_data()
    baseline = read_json(STUDY / "metrics.json")
    baseline_verification = read_json(STUDY / "verification.json")
    assert baseline_verification["passed"] and baseline_verification["transformer_layers_used"] == 0
    features = baseline["features"]
    assert features["transformer_layers_used"] == 0 and not features["embedding_table_updated"]
    assert features["token_ids_match_sft_cache"]
    assert features["data_sha256"] == {s: hashes[s] for s in ["train", "validation", "test"]}
    bce_dir = MODELS / "bce_bert/seed42_epochs2"
    bce = read_json(bce_dir / "metrics.json")
    assert bce["outputs"] == 1 and bce["loss"] == "BCEWithLogitsLoss"
    assert bce["epochs_trained"] == bce["evaluated_epoch"] == 2
    assert bce["configuration"]["data_sha256"] == hashes
    assert read_json(bce_dir / "verification.json")["passed"]
    xgboost = read_json(XGB_STUDY / "metrics.json")
    xgb_check = read_json(XGB_STUDY / "verification.json")
    assert xgb_check["passed"] and xgb_check["transformer_layers_used"] == 0
    assert xgb_check["same_embedding_feature_file_as_lr_svm"] and xgb_check["same_training_fitted_scaler"]
    assert xgb_check["selection_saved_before_test_evaluation"]
    assert xgboost["protocol"]["data_sha256"] == {s: hashes[s] for s in ["train", "validation", "test"]}
    assert xgboost["protocol"]["feature_file_sha256"] == hashlib.sha256((STUDY / "features.npz").read_bytes()).hexdigest()
    rows, sources = [], []
    for alg, label in zip(["lr", "svm", "xgb", "bert"], LABELS):
        if alg == "bert":
            path, expected = bce_dir / "final_epoch/test_predictions.csv", bce["splits"]["test"]
        elif alg == "xgb":
            path, expected = XGB_STUDY / "test_predictions.csv", xgboost["splits"]["test"]
        else:
            path, expected = STUDY / alg / "test_predictions.csv", baseline["models"][alg]["splits"]["test"]
        values = checked_metrics(path, frames["test"], expected)
        rows.append({"model": label, "task": "binary", "split": "test", **values})
        sources.append({"model": label, "prediction_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    rows.sort(key=lambda row: (row["f1"], row["accuracy"], row["model"]))
    by_name = {row["model"]: row for row in rows}
    lr, svm, xgb_row, bert = [by_name[name] for name in LABELS]
    minima = {key: min(row[key] for row in rows) for key in METRICS}
    relative = [{"model": row["model"], "unit": "relative percent", "comparison": "against the column minimum",
                 **{key: (row[key]/minima[key] - 1)*100 for key in METRICS}} for row in rows]
    cells = [r"\begin{table*}[t]", r"\centering", r"\setlength{\tabcolsep}{4pt}",
             r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r"Model & Precision & Recall & Accuracy & F1 & AUC \\", r"\midrule"]
    for index, row in enumerate(rows):
        values = []
        for key in METRICS:
            cell = f"{row[key]*100:.2f}"
            if row[key] > minima[key] + 1e-12:
                cell += f"({relative[index][key]:+.2f}" + r"\%)"
            values.append(cell)
        cells.append(row["model"] + " & " + " & ".join(values) + r" \\")
    cells += [r"\bottomrule", r"\end{tabular}%", "}",
              r"\caption{Test results on 1,572 articles, ordered from lowest to highest F1. Scores are percentages; parentheses show the relative increase over the lowest score in each column. LR, SVM, and XGBoost use the same word-table vectors. SFT BERT uses its full encoder after two epochs.}",
              r"\label{tab:model-main}", r"\end{table*}", "",
              r"\begin{figure*}[t]", r"\centering",
              r"\includegraphics[width=\textwidth]{figures/encoder_comparison.pdf}",
              r"\caption{Test scores for the four models. Within each metric, bars are ordered from lowest to highest; colors identify models. Values are percentages.}",
              r"\label{fig:model-comparison}", r"\end{figure*}"]
    all_best = all(bert[k] >= max(r[k] for r in rows) for k in METRICS)
    lead = ("SFT BERT has the highest measured score on all five metrics: " if all_best else
            "SFT BERT reaches ")
    result = [r"\section{Results and Discussion}", r"\label{sec:results}", "",
              "Table~\\ref{tab:model-main} and Figure~\\ref{fig:model-comparison} compare the four methods on the same True/False task. "
              + lead + f"{bert['precision']*100:.2f}\\% precision, {bert['recall']*100:.2f}\\% recall, "
              f"{bert['accuracy']*100:.2f}\\% accuracy, {bert['f1']*100:.2f}\\% F1, and {bert['auc']*100:.2f}\\% AUC.", "",
              f"BERT table + XGBoost reaches {xgb_row['accuracy']*100:.2f}\\% accuracy and {xgb_row['f1']*100:.2f}\\% F1. "
              f"LR reaches {lr['accuracy']*100:.2f}\\% accuracy and {lr['f1']*100:.2f}\\% F1, while "
              f"SVM reaches {svm['accuracy']*100:.2f}\\% accuracy and {svm['f1']*100:.2f}\\% F1. "
              f"SFT BERT's F1 is {(bert['f1']-xgb_row['f1'])*100:.2f} percentage points higher than XGBoost, "
              f"{(bert['f1']-lr['f1'])*100:.2f} points higher than LR, and {(bert['f1']-svm['f1'])*100:.2f} points higher than SVM. "
              "The percentages in parentheses in the table use the lowest score in each column as their reference.", "",
              f"The AUC scores are {lr['auc']:.4f} for LR, {svm['auc']:.4f} for SVM, {xgb_row['auc']:.4f} for XGBoost, "
              f"and {bert['auc']:.4f} for SFT BERT. XGBoost has a slightly higher AUC than LR and SVM, "
              "although its accuracy and F1 at the 0.5 probability threshold are lower. "
              "The ranking by AUC therefore differs from the row order, which uses F1.", ""]
    if all_best:
        result += ["These results support SFT BERT as a suitable model for this binary misinformation task. "
                   "It provides contextual text representations and adapts its encoder to the labeled news articles. "
                   "The improvement reflects the use of Transformer layers together with supervised fine-tuning, "
                   "while the LR, SVM, and XGBoost baselines use only the word-embedding table.", ""]
    else:
        result += ["The results compare word-table classifiers with a contextual model trained on the labeled news articles. "
                   "Their measured scores describe performance on this dataset.", ""]
    main_path = REPORT / "main.tex"
    source = main_path.read_text(encoding="utf-8-sig")
    source = replace_block(source, "model_floats", "\n".join(cells))
    source = replace_block(source, "results", "\n".join(result))
    main_path.write_text(source, encoding="utf-8")
    make_plot(rows)
    pd.DataFrame(rows).to_csv(REPORT / "figures/binary_model_scores.csv", index=False)
    pd.DataFrame(relative).to_csv(REPORT / "figures/binary_model_gains.csv", index=False)
    metadata = {"task": "binary", "target": "source True/False label", "outputs": 1,
        "loss": "BCEWithLogitsLoss", "epochs": 2,
        "data_sha256": {s: hashes[s] for s in ["train", "validation", "test"]},
        "reported_splits": ["test"], "reported_metrics": METRICS, "metric_average": "macro",
        "auc_positive_label": "False (1)", "baseline_transformer_layers": 0,
        "baseline_features": "mean of fixed pretrained BERT word-table lookups, content tokens only",
        "baseline_metrics_sha256": hashlib.sha256((STUDY / "metrics.json").read_bytes()).hexdigest(),
        "xgboost_metrics_sha256": hashlib.sha256((XGB_STUDY / "metrics.json").read_bytes()).hexdigest(),
        "row_order": "ascending test F1", "plot_order": "ascending score within each metric",
        "model_metrics_sha256": hashlib.sha256((bce_dir / "metrics.json").read_bytes()).hexdigest(),
        "prediction_rows_checked": len(rows)*len(frames["test"]), "sources": sources, "results": rows,
        "differences": {"unit": "relative percent", "reference": "minimum reported score per metric", "rows": relative}}
    save_json(REPORT / "figures/binary_results_data.json", metadata)
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps({"passed": True, "baseline_transformer_layers": 0, "prediction_rows_checked": metadata["prediction_rows_checked"]}))


if __name__ == "__main__":
    main()

