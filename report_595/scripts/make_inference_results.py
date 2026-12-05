"""Add the measured inference-time table without changing model scores."""
from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd

REPORT = Path(__file__).resolve().parents[1]
BENCHMARK = REPORT.parent / "models_595/inference_benchmark/results.json"
FIGURE_DATA = REPORT / "figures/inference_timing_data.json"


def main():
    path = BENCHMARK if BENCHMARK.exists() else FIGURE_DATA
    measured = json.loads(path.read_text(encoding="utf-8-sig"))
    assert measured["passed"]
    protocol = measured["protocol"]
    assert protocol["rows"] == 1572 and protocol["batch_size"] == 16
    assert protocol["repeats"] == 3 and not protocol["training_performed"]
    assert protocol["features_match_saved_test_vectors"] and protocol["token_ids_match_sft"]
    scores = json.loads((REPORT / "figures/binary_results_data.json").read_text(encoding="utf-8-sig"))
    assert protocol["test_sha256"] == scores["data_sha256"]["test"]
    rows = measured["results"]
    assert [r["model"] for r in rows] == [r["model"] for r in scores["results"]]
    for row in rows:
        assert row["saved_test_predictions_reproduced"]
        assert len(row["runs_seconds"]) == 3
        assert np.isclose(row["test_seconds"], np.median(row["runs_seconds"]), atol=1e-10)
        assert np.isclose(row["milliseconds_per_article"], row["test_seconds"]*1000/1572, atol=1e-10)
    short = {"BERT table + XGBoost": "XGBoost", "BERT table + LR": "LR",
             "BERT table + SVM": "SVM", "SFT BERT (BCE)": "SFT BERT"}
    cells = [r"\subsection{Inference Time}", r"\label{subsec:inference-time}", "",
        "Table~\\ref{tab:inference-time} reports inference time for 1,572 test articles in batches of 16, "
        "using the median of three full runs after warmup. Timing includes tokenization, feature construction, "
        "prediction, and CPU--GPU transfers for BERT. Model loading and disk access are excluded. "
        "The baselines use four CPU threads. SFT BERT uses a GPU with bfloat16 computation. "
        "The ms/article column is total test time divided by 1,572.", "",
        r"\begin{table}[!htbp]", r"\centering", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}llrr@{}}", r"\toprule",
        r"Model & Device & Test (s) & ms/article \\", r"\midrule"]
    for row in rows:
        cells.append(f"{short[row['model']]} & {row['device']} & {row['test_seconds']:.2f} & "
                     f"{row['milliseconds_per_article']:.2f}" + r" \\")
    cells += [r"\bottomrule", r"\end{tabular}",
        r"\caption{Inference time on 1,572 articles. Rows follow the F1 order in Table~\ref{tab:model-main}. The first three methods include BERT word-table lookup and pooling.}",
        r"\label{tab:inference-time}", r"\end{table}", ""]
    by_name = {row["model"]: row for row in rows}
    bert = by_name["SFT BERT (BCE)"]
    lr, svm = by_name["BERT table + LR"], by_name["BERT table + SVM"]
    assert bert["test_seconds"] > max(lr["test_seconds"], svm["test_seconds"])
    cells += ["The word-table models offer faster inference in this setup, while SFT BERT provides higher "
        "prediction scores. These times depend on the stated hardware and batch size.", ""]
    marker = "inference_time"
    block = f"% BEGIN GENERATED: {marker}\n" + "\n".join(cells).rstrip() + f"\n% END GENERATED: {marker}"
    source_path = REPORT / "main.tex"
    source = source_path.read_text(encoding="utf-8-sig")
    pattern = rf"% BEGIN GENERATED: {marker}.*?% END GENERATED: {marker}"
    if re.search(pattern, source, flags=re.DOTALL):
        source, count = re.subn(pattern, lambda _: block, source, flags=re.DOTALL)
        assert count == 1
    else:
        anchor = r"\section{Conclusion}"
        assert source.count(anchor) == 1
        source = source.replace(anchor, block + "\n\n" + anchor)
    source_path.write_text(source, encoding="utf-8")
    FIGURE_DATA.write_text(json.dumps(measured, indent=2)+"\n", encoding="utf-8")
    pd.DataFrame([{k: value for k, value in row.items() if k != "runs_seconds"} for row in rows]).to_csv(
        REPORT / "figures/inference_times.csv", index=False)
    print(json.dumps({"passed": True, "rows": len(rows), "test_articles": protocol["rows"],
                      "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
