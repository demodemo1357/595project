"""Train LR/SVM on mean BERT word-table vectors, without any Transformer layers."""
import hashlib
import json
import time
import warnings

from common import ROOT, load_data, save_json, score, sha256
import joblib
import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
from transformers import BertTokenizerFast

STUDY = ROOT / "embedding_table_comparison/regularization_search"
CS = [.0001, .001, .01, .1, 1., 10.]


def features(frames, hashes):
    source = ROOT / "pretrained/bert-base-uncased"
    vocab_hash = sha256(source / "vocab.txt")
    tokenizer = BertTokenizerFast(vocab_file=str(source / "vocab.txt"),
                                  do_lower_case=True, model_max_length=512)
    identity = {"data": hashes, "vocab": vocab_hash, "lowercase": True, "max_length": 512}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    token_cache = ROOT / "cache" / ("tokens_" + key + ".pt")
    from bert_data import prepare_tokens
    saved_tokens = prepare_tokens(frames, hashes, tokenizer, 512)
    assert saved_tokens["identity"] == identity
    with safe_open(str(source / "model.safetensors"), framework="pt", device="cpu") as weights:
        keys = [key for key in weights.keys() if key.endswith("embeddings.word_embeddings.weight")]
        assert len(keys) == 1
        tensor_key = keys[0]
        table = weights.get_tensor(tensor_key).numpy().copy()
    assert table.shape == (30522, 768) and np.isfinite(table).all()
    arrays, counts = {}, {}
    for split in ["train", "validation", "test"]:
        original = tokenizer(frames[split].text.tolist(), truncation=False, padding=False,
                             return_attention_mask=False, return_token_type_ids=False, verbose=False)["input_ids"]
        tokens = [ids if len(ids) <= 512 else ids[:511] + [tokenizer.sep_token_id] for ids in original]
        assert tokens == saved_tokens["tokens"][split], split
        vectors = []
        for ids in tokens:
            assert ids[0] == tokenizer.cls_token_id and ids[-1] == tokenizer.sep_token_id
            content = np.asarray(ids[1:-1], dtype=np.int64)
            assert 0 < len(content) <= 510
            vectors.append(table[content].mean(axis=0, dtype=np.float64).astype(np.float32))
        arrays[split] = np.stack(vectors)
        counts[split] = {"rows": len(tokens), "mean_content_tokens": float(np.mean([len(x)-2 for x in tokens]))}
        assert arrays[split].shape == (len(frames[split]), 768)
        assert np.isfinite(arrays[split]).all()
        for index in [0, len(tokens)//2, len(tokens)-1]:
            content = np.asarray(tokens[index][1:-1], dtype=np.int64)
            weights = np.bincount(content, minlength=len(table)).astype(np.float64)
            independent = weights @ table / len(content)
            assert np.allclose(independent, arrays[split][index], atol=1e-7)
        print(json.dumps({"event": "embedding_table_features", "split": split, "rows": len(tokens)}), flush=True)
    np.savez_compressed(STUDY / "features.npz", **arrays)
    provenance = {"model": "bert-base-uncased", "tokenizer": "BertTokenizerFast; uncased WordPiece",
                  "vocab_sha256": vocab_hash, "source_weights_sha256": sha256(source / "model.safetensors"),
                  "loaded_tensor_only": tensor_key, "embedding_table_shape": list(table.shape),
                  "embedding_table_sha256": hashlib.sha256(table.tobytes()).hexdigest(),
                  "transformer_layers_used": 0, "position_embeddings_used": False,
                  "segment_embeddings_used": False, "embedding_layer_norm_used": False,
                  "embedding_table_updated": False, "pooling": "mean of content-token word vectors",
                  "special_tokens_in_pooling": False, "max_tokens_including_special_tokens": 512,
                  "token_ids_match_sft_cache": True, "token_cache_sha256": sha256(token_cache),
                  "data_sha256": {s: hashes[s] for s in arrays}, "token_statistics": counts,
                  "sample_ids": {s: frames[s].sample_id.tolist() for s in arrays}}
    save_json(STUDY / "features.json", provenance)
    return arrays, provenance


def classifier(algorithm, c):
    estimator = (LogisticRegression(C=c, max_iter=3000, random_state=42) if algorithm == "lr"
                 else LinearSVC(C=c, dual="auto", max_iter=20000, random_state=42))
    return make_pipeline(StandardScaler(), estimator)


def main():
    STUDY.mkdir(parents=True, exist_ok=True)
    if (STUDY / "metrics.json").exists():
        raise SystemExit("Results already exist; reuse them rather than overwrite an evaluated run.")
    frames, hashes = load_data()
    protocol = {"task": "binary", "target": "misinformation_label", "labels": {"0": "True", "1": "False"},
                "input": "mean of pretrained BERT word embedding table lookups; no Transformer layers",
                "pooling": "content tokens only; excluding CLS, SEP, and padding", "max_tokens": 512,
                "feature_scaling": "StandardScaler fitted on training vectors only",
                "C_candidates": CS, "selection": "highest validation macro-F1; ties keep the first C",
                "search_rationale": "The initial .01-10 validation grid selected its smallest C for both models; extend toward stronger regularization. Earlier run retained in the parent folder.",
                "fit_split": "train", "refit_on_train_plus_validation": False,
                "decision_rule": "decision score > 0 predicts False", "test_threshold_tuning": False,
                "test_scores_previously_observed_for_other_feature_methods": True,
                "data_sha256": {s: hashes[s] for s in ["train", "validation", "test"]}}
    save_json(STUDY / "protocol.json", protocol)
    with threadpool_limits(limits=4):
        arrays, provenance = features(frames, hashes)
        trials, selected, models = [], {}, {}
        y = frames["train"].misinformation_label.to_numpy()
        for alg in ["lr", "svm"]:
            best = None
            for c in CS:
                model = classifier(alg, c)
                started = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    model.fit(arrays["train"], y)
                assert not any(issubclass(w.category, ConvergenceWarning) for w in caught), (alg, c)
                pred = model.predict(arrays["validation"])
                validation = score(frames["validation"], "misinformation_label", ["true", "false"], pred)
                row = {"algorithm": alg, "C": c, "validation_macro_f1": validation["macro_f1"],
                       "validation_accuracy": validation["accuracy"], "fit_seconds": time.perf_counter() - started}
                trials.append(row)
                print(json.dumps({"event": "validation_trial", **row}), flush=True)
                if best is None or row["validation_macro_f1"] > best["validation_macro_f1"] + 1e-12:
                    best, models[alg] = row, model
            selected[alg] = best
            directory = STUDY / alg
            directory.mkdir(exist_ok=True)
            joblib.dump(models[alg], directory / "classifier.joblib")
        pd.DataFrame(trials).to_csv(STUDY / "validation_trials.csv", index=False)
        save_json(STUDY / "selection.json", selected)
        results = {}
        for alg in ["lr", "svm"]:
            directory = STUDY / alg
            model = joblib.load(directory / "classifier.joblib")
            assert np.array_equal(model.classes_, [0, 1])
            result = {"model": "BERT word table + " + alg.upper(), "task": "binary",
                      "selected_settings": selected[alg], "transformer_layers_used": 0, "splits": {}}
            for split in ["validation", "test"]:
                pred = model.predict(arrays[split])
                scores = model.decision_function(arrays[split])
                assert np.array_equal(pred, (scores > 0).astype(int))
                metrics = score(frames[split], "misinformation_label", ["true", "false"], pred)
                gold = frames[split].misinformation_label.to_numpy()
                metrics["roc_auc"] = float(roc_auc_score(gold, scores))
                ranks = rankdata(scores, method="average")
                p = int(gold.sum())
                rank_auc = float((ranks[gold == 1].sum() - p * (p+1)/2) / (p * (len(gold)-p)))
                assert np.isclose(metrics["roc_auc"], rank_auc, atol=1e-12)
                result["splits"][split] = metrics
                output = frames[split][["sample_id", "source_group_id", "class_name", "authorship"]].copy()
                output["gold"], output["prediction"], output["score_false"] = gold, pred, scores
                if alg == "lr":
                    output["probability_1"] = expit(scores)
                output.to_csv(directory / (split + "_predictions.csv"), index=False)
                print(json.dumps({"event": "evaluation", "algorithm": alg, "split": split,
                                  **{k: metrics[k] for k in ["accuracy", "macro_f1", "roc_auc"]}}), flush=True)
            results[alg] = result
        save_json(STUDY / "metrics.json", {"protocol": protocol, "features": provenance, "models": results})
        save_json(STUDY / "verification.json", {"passed": True, "transformer_layers_used": 0,
                  "loaded_weight_tensor": provenance["loaded_tensor_only"], "token_ids_match_sft": True,
                  "embedding_mean_independently_checked": True, "auc_independently_checked": True,
                  "prediction_rows_checked": 2 * (1572 + 1572), "settings_selected_before_test_evaluation": True,
                  "data_sha256": protocol["data_sha256"]})


if __name__ == "__main__":
    main()
