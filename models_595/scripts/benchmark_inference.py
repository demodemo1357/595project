"""Measure existing models from cleaned text to predictions; no training."""
import gc
import json
import math
import os
import platform
import sys
import time

from common import ROOT, load_data, save_json, sha256
sys.path.insert(0, str(ROOT / "_vendor_xgboost"))
from binary_bert import BertForBinaryClassification
import joblib
import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from scipy.special import expit
from threadpoolctl import threadpool_limits
from transformers import BertTokenizerFast
import transformers
import xgboost as xgb

BASE = ROOT / "embedding_table_comparison/regularization_search"
XGB = ROOT / "xgboost_comparison/word_table"
BERT = ROOT / "bce_bert/seed42_epochs2"
OUTPUT = ROOT / "inference_benchmark"
BATCH_SIZE = 16
REPEATS = 3
THREADS = 4


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def cpu_name():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except OSError:
        return platform.processor()


def main():
    if (OUTPUT / "results.json").exists():
        raise SystemExit("Inference timings already exist; keep the recorded run.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available()
    torch.set_num_threads(THREADS)
    torch.set_float32_matmul_precision("high")
    frames, hashes = load_data()
    frame = frames["test"]
    texts = frame.text.tolist()
    source = ROOT / "pretrained/bert-base-uncased"
    tokenizer = BertTokenizerFast(vocab_file=str(source / "vocab.txt"),
        do_lower_case=True, model_max_length=512)
    with safe_open(str(source / "model.safetensors"), framework="pt", device="cpu") as weights:
        keys = [key for key in weights.keys() if key.endswith("embeddings.word_embeddings.weight")]
        assert len(keys) == 1
        table = weights.get_tensor(keys[0]).numpy().copy()
    assert table.shape == (30522, 768)
    classifiers = {key: joblib.load(BASE / key / "classifier.joblib") for key in ["lr", "svm"]}
    scaler = joblib.load(XGB / "scaler.joblib")
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(XGB / "selected_model.json")
    xgb_model.set_params(n_jobs=THREADS, device="cpu")
    bert_record = read_json(BERT / "metrics.json")
    checkpoint = ROOT / bert_record["checkpoint"]
    bert_model = BertForBinaryClassification.from_pretrained(str(checkpoint),
        local_files_only=True, attn_implementation="sdpa").to("cuda").eval()
    assert bert_model.classifier.weight.shape == (1, 768)

    def tokenize(items):
        original = tokenizer(items, truncation=False, padding=False,
            return_attention_mask=False, return_token_type_ids=False, verbose=False)["input_ids"]
        return [ids if len(ids) <= 512 else ids[:511] + [tokenizer.sep_token_id] for ids in original]

    def features(tokens):
        return np.stack([table[np.asarray(ids[1:-1], dtype=np.int64)].mean(
            axis=0, dtype=np.float64).astype(np.float32) for ids in tokens])

    @torch.inference_mode()
    def batch_predict(key, items):
        tokens = tokenize(items)
        if key == "bert":
            length = math.ceil(max(map(len, tokens))/8)*8
            ids = torch.zeros((len(tokens), length), dtype=torch.long)
            mask = torch.zeros_like(ids)
            for index, sequence in enumerate(tokens):
                ids[index, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)
                mask[index, :len(sequence)] = 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = bert_model(input_ids=ids.to("cuda"), attention_mask=mask.to("cuda")).logits
            raw = scores[:, 0].float().cpu().numpy()
        else:
            vectors = features(tokens)
            if key == "xgb":
                raw = xgb_model.predict(scaler.transform(vectors), output_margin=True)
            else:
                raw = classifiers[key].decision_function(vectors)
        decision = (raw > 0).astype(np.int64)
        # Return the usual output score as well as the binary decision.
        output_score = raw if key == "svm" else expit(raw)
        return decision, output_score

    def full_run(key):
        pred, values = [], []
        for offset in range(0, len(texts), BATCH_SIZE):
            labels, scores = batch_predict(key, texts[offset:offset+BATCH_SIZE])
            pred.append(labels)
            values.append(scores)
        return np.concatenate(pred), np.concatenate(values)

    # Check the online feature path against the original saved test vectors.
    tokens = tokenize(texts)
    with np.load(BASE / "features.npz") as stored:
        assert np.array_equal(features(tokens), stored["test"])
    token_identity = {"data": hashes, "vocab": sha256(source / "vocab.txt"),
                      "lowercase": True, "max_length": 512}
    import hashlib
    token_key = hashlib.sha256(json.dumps(token_identity, sort_keys=True).encode()).hexdigest()[:20]
    cached = torch.load(ROOT / "cache" / ("tokens_"+token_key+".pt"), weights_only=True)
    assert cached["tokens"]["test"] == tokens
    references = {}
    for key, path in [("lr", BASE / "lr/test_predictions.csv"),
                      ("svm", BASE / "svm/test_predictions.csv"),
                      ("xgb", XGB / "test_predictions.csv"),
                      ("bert", BERT / "final_epoch/test_predictions.csv")]:
        saved = pd.read_csv(path)
        assert saved.sample_id.tolist() == frame.sample_id.tolist()
        references[key] = saved.prediction.to_numpy()
    model_paths = {"lr": BASE / "lr/classifier.joblib", "svm": BASE / "svm/classifier.joblib",
                   "xgb": XGB / "selected_model.json", "bert": checkpoint / "model.safetensors"}
    source_hashes = {key: sha256(path) for key, path in model_paths.items()}
    protocol = {"rows": len(texts), "split": "test", "batch_size": BATCH_SIZE,
        "repeats": REPEATS, "warmup_batches_per_model": 5, "max_tokens": 512,
        "input": "cleaned article text in the saved test order",
        "included": ["tokenization", "token truncation", "word-table lookup and pooling for baselines",
                     "training-fitted feature scaling for baselines", "input tensor creation for BERT",
                     "CPU-to-GPU and GPU-to-CPU transfers for BERT", "model scoring", "decision threshold"],
        "excluded": ["disk I/O", "model loading", "initial dataset cleaning", "warmup", "verification"],
        "timing": "wall-clock perf_counter; CUDA synchronized before and after timed passes",
        "summary": "median of three complete test passes",
        "per_article": "amortized total test time divided by 1572; not single-request latency",
        "baseline_device": "CPU", "baseline_cpu_thread_limit": THREADS,
        "bert_device": "CUDA", "bert_precision": "bfloat16 autocast; float32 weights",
        "cpu": cpu_name(), "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "transformers": transformers.__version__, "xgboost": xgb.__version__,
        "tokenizers_parallelism": os.environ.get("TOKENIZERS_PARALLELISM"),
        "test_sha256": hashes["test"], "model_sha256": source_hashes,
        "features_match_saved_test_vectors": True, "token_ids_match_sft": True,
        "training_performed": False}
    save_json(OUTPUT / "protocol.json", protocol)
    print(json.dumps({"event": "benchmark_start", "rows": len(texts), "cpu": protocol["cpu"],
                      "gpu": protocol["gpu"], "batch_size": BATCH_SIZE}), flush=True)
    keys = ["xgb", "lr", "svm", "bert"]
    names = {"xgb": "BERT table + XGBoost", "lr": "BERT table + LR",
             "svm": "BERT table + SVM", "bert": "SFT BERT (BCE)"}
    timings = {key: [] for key in keys}
    with threadpool_limits(limits=THREADS):
        for key in keys:
            for _ in range(5):
                batch_predict(key, texts[:BATCH_SIZE])
        torch.cuda.synchronize()
        # Rotate order across passes to reduce dependence on benchmark order.
        for repeat in range(REPEATS):
            order = keys[repeat:] + keys[:repeat]
            for key in order:
                gc.collect()
                torch.cuda.synchronize()
                started = time.perf_counter()
                predictions, scores = full_run(key)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-started
                assert np.array_equal(predictions, references[key]), (key, "changed predictions")
                assert np.isfinite(scores).all()
                timings[key].append(elapsed)
                pd.DataFrame({"sample_id": frame.sample_id, "prediction": predictions,
                              "score": scores}).to_csv(OUTPUT / (key+"_predictions.csv"), index=False)
                save_json(OUTPUT / "progress.json", {"timings_seconds": timings})
                print(json.dumps({"event": "timed_pass", "model": key,
                                  "repeat": repeat+1, "seconds": elapsed}), flush=True)
    rows = []
    for key in keys:
        median = float(np.median(timings[key]))
        rows.append({"model": names[key], "device": "GPU" if key == "bert" else "CPU",
                     "test_seconds": median, "milliseconds_per_article": median*1000/len(texts),
                     "articles_per_second": len(texts)/median, "runs_seconds": timings[key],
                     "saved_test_predictions_reproduced": True})
    assert all(sha256(path) == source_hashes[key] for key, path in model_paths.items())
    save_json(OUTPUT / "results.json", {"passed": True, "protocol": protocol, "results": rows})
    pd.DataFrame([{k: v for k, v in row.items() if k != "runs_seconds"} for row in rows]).to_csv(
        OUTPUT / "summary.csv", index=False)
    save_json(OUTPUT / "verification.json", {"passed": True,
        "models_unchanged": True, "training_performed": False, "test_rows": len(texts),
        "predictions_match_all_saved_models_in_all_passes": True,
        "features_match_saved_test_vectors": True, "token_ids_match_sft": True,
        "timed_passes": REPEATS*len(keys)})
    print(json.dumps({"event": "benchmark_complete", "results": rows}), flush=True)


if __name__ == "__main__":
    main()
