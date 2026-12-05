"""Compare XGBoost with existing models using identical BERT word-table features."""
import hashlib
import itertools
import json
import platform
import sys
import time

from common import ROOT, load_data, save_json, sha256, score
sys.path.insert(0, str(ROOT / "_vendor_xgboost"))
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import xgboost as xgb

BASE = ROOT / "embedding_table_comparison/regularization_search"
OUTPUT = ROOT / "xgboost_comparison/word_table"
GRID = [{"max_depth": depth, "learning_rate": rate}
        for depth, rate in itertools.product([2, 4, 6], [.05, .1])]
METRICS = ["precision", "recall", "accuracy", "f1", "auc"]


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def metrics(frame, pred, scores):
    assert np.isfinite(scores).all() and len(scores) == len(frame)
    result = score(frame, "misinformation_label", ["true", "false"], pred)
    gold = frame.misinformation_label.to_numpy()
    auc = float(roc_auc_score(gold, scores))
    ranks = rankdata(scores, method="average")
    p = int(gold.sum())
    rank_auc = float((ranks[gold == 1].sum() - p*(p+1)/2) / (p*(len(gold)-p)))
    assert abs(auc-rank_auc) < 1e-12
    average = result["classification_report"]["macro avg"]
    result.update({"precision": average["precision"], "recall": average["recall"],
                   "f1": average["f1-score"], "auc": auc, "independent_rank_auc": rank_auc})
    return result


def get_predictions(model, values):
    margin = model.predict(values, output_margin=True).astype(np.float64)
    probability = model.predict_proba(values)[:, 1]
    assert np.allclose(expit(margin), probability, atol=1e-7, rtol=1e-5)
    pred = (margin > 0).astype(np.int64)
    assert np.array_equal(pred, model.predict(values))
    return pred, margin, probability


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "metrics.json").exists():
        raise SystemExit("XGBoost has already been evaluated. Reuse the saved results.")
    frames, hashes = load_data()
    provenance = load_json(BASE / "features.json")
    assert provenance["transformer_layers_used"] == 0
    assert provenance["embedding_table_shape"] == [30522, 768]
    assert provenance["embedding_table_updated"] is False
    assert provenance["token_ids_match_sft_cache"]
    for split in ["train", "validation", "test"]:
        assert provenance["data_sha256"][split] == hashes[split]
        assert provenance["sample_ids"][split] == frames[split].sample_id.tolist()
    lr_model = joblib.load(BASE / "lr/classifier.joblib")
    svm_model = joblib.load(BASE / "svm/classifier.joblib")
    scaler = lr_model.steps[0][1]
    other_scaler = svm_model.steps[0][1]
    assert np.array_equal(scaler.mean_, other_scaler.mean_)
    assert np.array_equal(scaler.scale_, other_scaler.scale_)
    with np.load(BASE / "features.npz") as stored:
        raw_train, raw_validation = stored["train"], stored["validation"]
    assert np.allclose(scaler.mean_, raw_train.mean(axis=0, dtype=np.float64), atol=1e-12)
    train, validation = scaler.transform(raw_train), scaler.transform(raw_validation)
    assert train.shape == (7336, 768) and validation.shape == (1572, 768)
    joblib.dump(scaler, OUTPUT / "scaler.joblib")
    common = {"objective": "binary:logistic", "eval_metric": "logloss", "n_estimators": 1200,
              "tree_method": "hist", "device": "cpu", "n_jobs": 4,
              "min_child_weight": 5, "subsample": .8, "colsample_bytree": .8,
              "reg_lambda": 1., "reg_alpha": 0., "random_state": 42}
    report_files = {name: sha256(ROOT.parent / name) for name in ["report_595/main.tex"]}
    protocol = {"task": "binary", "target": "misinformation_label", "labels": {"0": "True", "1": "False"},
                "positive_label": "False (1)", "features": "same 768-dimensional mean BERT word-table vectors as LR/SVM",
                "transformer_layers_used": 0, "scaling": "reuse the exact LR/SVM training-fitted StandardScaler",
                "feature_file_sha256": sha256(BASE / "features.npz"),
                "feature_metadata_sha256": sha256(BASE / "features.json"),
                "data_sha256": {s: hashes[s] for s in ["train", "validation", "test"]},
                "grid": GRID, "fixed_parameters": common, "early_stopping": {"rounds": 50, "metric": "validation logloss", "save_best": True},
                "selection": "highest validation F1 averaged over the two labels; ties retain earlier candidate",
                "fit_split": "train", "refit_on_train_plus_validation": False,
                "decision_rule": "probability of False > 0.5; equivalent to positive raw margin",
                "test_threshold_tuning": False, "report_modified": False,
                "xgboost_version": xgb.__version__, "python": platform.python_version(),
                "wheel_sha256": "2d30fa513673101f542fdcbd18f30c8f96c064046f798635ac08663e9969f81b",
                "wheel_source": "https://pypi.org/project/xgboost/3.4.1/#files",
                "report_files_before": report_files}
    save_json(OUTPUT / "protocol.json", protocol)
    started_all = time.perf_counter()
    trials, best = [], None
    y_train = frames["train"].misinformation_label.to_numpy()
    y_validation = frames["validation"].misinformation_label.to_numpy()
    for index, parameters in enumerate(GRID):
        started = time.perf_counter()
        save_json(OUTPUT / "progress.json", {"phase": "training", "trial": index+1, "total": len(GRID), "parameters": parameters})
        print(json.dumps({"event": "trial_start", "trial": index+1, **parameters}), flush=True)
        stop = xgb.callback.EarlyStopping(rounds=50, metric_name="logloss", data_name="validation_0", save_best=True)
        model = xgb.XGBClassifier(**common, **parameters, callbacks=[stop])
        with threadpool_limits(limits=4):
            model.fit(train, y_train, eval_set=[(validation, y_validation)], verbose=100)
        pred, margin, _ = get_predictions(model, validation)
        result = metrics(frames["validation"], pred, margin)
        history = model.evals_result()
        trees = model.get_booster().num_boosted_rounds()
        assert trees == model.best_iteration + 1
        row = {"trial": index+1, **parameters, "trees": trees,
               "validation_precision": result["precision"], "validation_recall": result["recall"],
               "validation_accuracy": result["accuracy"], "validation_f1": result["f1"],
               "validation_auc": result["auc"], "validation_logloss": float(model.best_score),
               "fit_seconds": time.perf_counter()-started}
        trials.append(row)
        save_json(OUTPUT / f"trial_{index+1}_history.json", history)
        pd.DataFrame(trials).to_csv(OUTPUT / "validation_trials.csv", index=False)
        if best is None or result["f1"] > best["validation_f1"] + 1e-12:
            best = row
            model.save_model(OUTPUT / "selected_model.json")
        print(json.dumps({"event": "trial_complete", **row}), flush=True)
    save_json(OUTPUT / "selection_before_test.json", best)
    print(json.dumps({"event": "selection_locked", **best}), flush=True)
    chosen = xgb.XGBClassifier()
    chosen.load_model(OUTPUT / "selected_model.json")
    assert chosen.get_booster().num_boosted_rounds() == best["trees"]
    joblib_scaler = joblib.load(OUTPUT / "scaler.joblib")
    with np.load(BASE / "features.npz") as stored:
        raw_test = stored["test"]
    test = joblib_scaler.transform(raw_test)
    held_out = {}
    for split, values in [("validation", validation), ("test", test)]:
        pred, margin, probability = get_predictions(chosen, values)
        held_out[split] = metrics(frames[split], pred, margin)
        table = frames[split][["sample_id", "source_group_id", "class_name", "authorship"]].copy()
        table["gold"], table["prediction"] = frames[split].misinformation_label, pred
        table["score_false"], table["probability_1"] = margin, probability
        table.to_csv(OUTPUT / (split + "_predictions.csv"), index=False)
    rows = []
    for alg, classifier in [("lr", lr_model), ("svm", svm_model)]:
        saved = pd.read_csv(BASE / alg / "test_predictions.csv")
        assert saved.sample_id.tolist() == frames["test"].sample_id.tolist()
        pred, margin = classifier.predict(raw_test), classifier.decision_function(raw_test)
        assert np.array_equal(pred, saved.prediction)
        assert np.allclose(margin, saved.score_false, atol=1e-10)
        actual = metrics(frames["test"], pred, margin)
        rows.append({"model": "BERT table + " + alg.upper(), **{k: actual[k] for k in METRICS}})
    rows.append({"model": "BERT table + XGBoost", **{k: held_out["test"][k] for k in METRICS}})
    pd.DataFrame(rows).to_csv(OUTPUT / "comparison.csv", index=False)
    result = {"model": "BERT table + XGBoost", "task": "binary", "selection": best, "splits": held_out,
              "fit_search_seconds": time.perf_counter()-started_all, "protocol": protocol, "comparison": rows}
    save_json(OUTPUT / "metrics.json", result)
    unchanged = all(sha256(ROOT.parent / name) == digest for name,digest in report_files.items())
    save_json(OUTPUT / "verification.json", {"passed": True, "same_embedding_feature_file_as_lr_svm": True,
              "same_training_fitted_scaler": True, "transformer_layers_used": 0,
              "selected_model_reloaded": True, "validation_rows": 1572, "test_rows": 1572,
              "roc_auc_independently_rank_verified": True, "lr_svm_original_predictions_reproduced": True,
              "selection_saved_before_test_evaluation": True, "report_files_unchanged": unchanged,
              "classifier_sha256": sha256(OUTPUT / "selected_model.json"),
              "test_predictions_sha256": sha256(OUTPUT / "test_predictions.csv")})
    lines = ["# XGBoost using BERT word-table embeddings", "",
             "Test set: 1,572 articles. Precision, recall, and F1 are averaged over True and False. AUC treats False as positive.", "",
             "| Model | Precision | Recall | Accuracy | F1 | AUC |", "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append("| " + row["model"] + " | " + " | ".join(f"{row[k]*100:.2f}%" for k in METRICS[:4]) + f" | {row['auc']:.4f} |")
    lines += ["", f"Selected XGBoost: depth {best['max_depth']}, learning rate {best['learning_rate']}, {best['trees']} trees.",
              "Settings were selected on validation F1 from six candidates; validation log loss controls early stopping.",
              "Input vectors and training-fitted scaling match LR/SVM. No Transformer layers are used by XGBoost.",
              "The existing report was not changed.", ""]
    (OUTPUT / "XGB_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print(json.dumps({"event": "complete", "report_unchanged": unchanged, "search_seconds": result["fit_search_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
