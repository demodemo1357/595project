"""Refit a regularized BCE linear head on all training articles.

The existing Qwen LoRA checkpoint is unchanged. Pooling and regularization are
selected by validation AUC; the test set is evaluated only in a separate stage.
"""
import argparse
import gc
import json
import time

import train_qwen_lora as train
import joblib
import numpy as np
import torch
from peft.utils import set_peft_model_state_dict
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def features(model, sequences, pad_id, batch_size, split, out):
    cache = out / (split + "_features.npz")
    if cache.exists():
        saved = np.load(cache)
        return {name: saved[name] for name in saved.files}
    model.eval()
    last, mean = [], []
    started = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(sequences), batch_size):
            batch = train.collate(sequences[offset:offset + batch_size], pad_id)
            position_ids = (batch["attention_mask"].cumsum(-1) - 1).clamp_min(0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = model.backbone(**batch, position_ids=position_ids, use_cache=False).last_hidden_state
            vectors = train.pooled_vectors(hidden, batch["input_ids"], batch["attention_mask"], pad_id)
            last.append(vectors["last"].cpu().numpy())
            mean.append(vectors["mean"].cpu().numpy())
            if offset == 0 or (offset // batch_size + 1) % 10 == 0 or offset + batch_size >= len(sequences):
                progress = {"phase": "feature_extraction", "split": split,
                    "processed": min(offset + batch_size, len(sequences)), "total": len(sequences),
                    "seconds": time.perf_counter() - started}
                train.save_json(out / "progress.json", progress)
                train.emit("features", **progress)
    result = {"last": np.concatenate(last), "mean": np.concatenate(mean)}
    assert all(np.isfinite(values).all() for values in result.values())
    np.savez(cache, **result)
    return result


def pool(data, name):
    if name == "last_mean":
        return np.concatenate([data["last"], data["mean"]], axis=1)
    return data[name]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["fit", "test"], default="fit")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--adapter-run", default="qwen35_08b_lora_r8_epochs2")
    parser.add_argument("--run-name", default="qwen35_lora_head_refit")
    args = parser.parse_args()
    out = train.ROOT / "qwen_lora" / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    parent = train.ROOT / "qwen_lora" / args.adapter_run
    parent_protocol = json.loads((parent / "protocol.json").read_text())
    selected = parent / "selected_checkpoint"
    adapter_training = json.loads((selected / "training.json").read_text())
    settings = argparse.Namespace(**parent_protocol["settings"])
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(settings.seed)
    torch.cuda.manual_seed_all(settings.seed)
    frames, hashes = train.load_data()
    assert hashes == parent_protocol["data_sha256"]
    source = train.ROOT / "pretrained/Qwen3.5-0.8B"
    tokenizer = train.PreTrainedTokenizerFast(tokenizer_file=str(source / "tokenizer.json"),
        eos_token="<|endoftext|>", pad_token="<|endoftext|>", padding_side="left", model_max_length=settings.max_length)
    tokens = train.prepare_tokens(frames, tokenizer, settings.max_length, out, hashes)["tokens"]
    model, _ = train.build_model(settings, source)
    status = set_peft_model_state_dict(model.backbone, load_file(selected / "adapter/adapter_model.safetensors"))
    assert not status.unexpected_keys
    model.requires_grad_(False)
    model.backbone.config.pad_token_id = tokenizer.pad_token_id
    protocol_path = out / "protocol.json"
    if args.stage == "fit":
        if protocol_path.exists():
            raise FileExistsError("This head fit already exists. Choose a new --run-name.")
        protocol = {"model": "Qwen/Qwen3.5-0.8B", "method": "LoRA backbone followed by fully refitted BCE linear head",
            "parent_checkpoint": str(selected.relative_to(train.ROOT)), "adapter_training": adapter_training,
            "head_training_articles": len(frames["train"]), "data_sha256": hashes,
            "pooling_candidates": ["last", "mean", "last_mean"],
            "C_candidates": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
            "selection": "highest validation AUC, then F1; training-only feature standardization",
            "loss": "binary logistic loss with L2 regularization", "threshold": 0.5,
            "source_sha256": train.digest(__file__), "base_protocol": parent_protocol,
            "current_test_used_for_selection": False,
            "adapter_sha256": train.digest(selected / "adapter/adapter_model.safetensors")}
        train.save_json(protocol_path, protocol)
        extracted = {split: features(model, tokens[split], tokenizer.pad_token_id, args.batch_size, split, out)
                     for split in ["train", "validation"]}
        del model
        gc.collect()
        torch.cuda.empty_cache()
        candidates, best = [], None
        with threadpool_limits(limits=4):
            for pooling in protocol["pooling_candidates"]:
                scaler = StandardScaler()
                x_train = scaler.fit_transform(pool(extracted["train"], pooling))
                x_val = scaler.transform(pool(extracted["validation"], pooling))
                for c in protocol["C_candidates"]:
                    head = LogisticRegression(C=c, penalty="l2", solver="lbfgs", max_iter=3000, random_state=42)
                    head.fit(x_train, frames["train"].misinformation_label.to_numpy())
                    raw = head.decision_function(x_val)
                    scores = train.metrics(frames["validation"], raw)
                    row = {"pooling": pooling, "C": c, "feature_dimension": x_train.shape[1],
                           "iterations": int(head.n_iter_[0]), "validation": scores}
                    candidates.append(row)
                    train.emit("head_candidate", **row)
                    if best is None or (scores["auc"], scores["f1"]) > (best["validation"]["auc"], best["validation"]["f1"]):
                        best = row
                        joblib.dump({"pooling": pooling, "scaler": scaler, "head": head}, out / "selected_head.joblib")
                        saved = frames["validation"][["sample_id", "group_id", "authorship", "misinformation_label"]].copy()
                        saved["logit_false"] = raw
                        saved["probability_false"] = head.predict_proba(x_val)[:, 1]
                        saved["prediction"] = (raw > 0).astype(int)
                        saved.to_csv(out / "validation_predictions.csv", index=False)
        train.save_json(out / "head_candidates.json", candidates)
        train.save_json(out / "selection.json", best)
        train.save_json(out / "progress.json", {"phase": "head_selected", **best})
        train.emit("head_selected", **best)
        return

    protocol = json.loads(protocol_path.read_text())
    assert protocol["adapter_sha256"] == train.digest(selected / "adapter/adapter_model.safetensors")
    assert protocol["parent_checkpoint"] == str(selected.relative_to(train.ROOT))
    assert protocol["data_sha256"] == hashes
    selection = json.loads((out / "selection.json").read_text())
    assert not (out / "metrics.json").exists()
    selected_head = joblib.load(out / "selected_head.joblib")
    assert selected_head["pooling"] == selection["pooling"]
    started = time.perf_counter()
    data = features(model, tokens["test"], tokenizer.pad_token_id, args.batch_size, "test", out)
    transformed = selected_head["scaler"].transform(pool(data, selected_head["pooling"]))
    raw = selected_head["head"].decision_function(transformed)
    scores = train.metrics(frames["test"], raw)
    scores["evaluation_seconds"] = time.perf_counter() - started
    saved = frames["test"][["sample_id", "group_id", "authorship", "misinformation_label"]].copy()
    saved["logit_false"] = raw
    saved["probability_false"] = selected_head["head"].predict_proba(transformed)[:, 1]
    saved["prediction"] = (raw > 0).astype(int)
    saved.to_csv(out / "test_predictions.csv", index=False)
    result = {"model": protocol["model"], "method": protocol["method"], "selection": selection,
              "adapter_training_steps": adapter_training["step"],
              "adapter_training_epoch_equivalent": adapter_training["epoch_equivalent"],
              "head_training_articles": len(frames["train"]),
              "splits": {"validation": selection["validation"], "test": scores},
              "protocol": protocol}
    train.save_json(out / "metrics.json", result)
    train.save_json(out / "progress.json", {"phase": "complete", "test": scores})
    train.emit("run_complete", test=scores)


if __name__ == "__main__":
    main()
