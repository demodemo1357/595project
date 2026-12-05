"""Two-epoch one-logit BERT fine-tuning; epoch 2 is the primary reported model."""
import gc
import json
import math
import platform
import random
import time

from common import ROOT, TASKS, load_data, save_json, save_predictions, score, sha256
from binary_bert import BertForBinaryClassification
from bert_data import collate, prepare_tokens
import numpy as np
import pandas as pd
import torch
from transformers import BertTokenizerFast, get_linear_schedule_with_warmup

STUDY = ROOT / "bce_bert"


@torch.inference_mode()
def predict_bce(model, tokens, batch_size):
    model.eval()
    chunks = []
    for start in range(0, len(tokens), batch_size):
        batch = collate(tokens[start:start + batch_size])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**batch).logits
        assert logits.shape == (len(batch["input_ids"]), 1)
        chunks.append(logits[:, 0].float().cpu().numpy())
    raw = np.concatenate(chunks)
    false_prob = torch.sigmoid(torch.from_numpy(raw)).numpy()
    return raw, np.column_stack([1.0 - false_prob, false_prob])


def evaluate(model, frames, tokens, target, names, directory, eval_batch):
    directory.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for split in ["validation", "test"]:
        raw, probabilities = predict_bce(model, tokens[split], eval_batch)
        pred = (probabilities[:, 1] > .5).astype(np.int64)
        assert np.array_equal(pred, (raw > 0).astype(np.int64))
        metrics[split] = score(frames[split], target, names, pred)
        y = frames[split][target].to_numpy()
        metrics[split]["bce_loss"] = float((np.logaddexp(0., raw.astype(np.float64)) - y * raw).mean())
        path = directory / (split + "_predictions.csv")
        save_predictions(path, frames[split], target, pred, probabilities)
        saved = pd.read_csv(path)
        saved["logit_false"] = raw
        saved.to_csv(path, index=False)
        print(json.dumps({"event": "bce_evaluation", "checkpoint": directory.name, "split": split,
            **{k: metrics[split][k] for k in ["accuracy", "macro_f1", "bce_loss"]}}), flush=True)
    return metrics


def run(args):
    assert args.task == "binary" and args.model == "bert-base-uncased"
    assert torch.cuda.is_available(), "A CUDA GPU is required."
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    name = f"seed{args.seed}_epochs{args.epochs}"
    out = STUDY / name
    if (out / "metrics.json").exists():
        raise SystemExit("This BCE run already has results. Keep them and use a new run configuration.")
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / "pretrained/bert-base-uncased"
    checkpoints = STUDY / "checkpoints" / name
    best_checkpoint = checkpoints / "best_validation"
    final_checkpoint = checkpoints / f"epoch_{args.epochs}"
    frames, hashes = load_data()
    target, names = TASKS["binary"]
    tokenizer = BertTokenizerFast(vocab_file=str(source / "vocab.txt"), do_lower_case=True,
                                  model_max_length=args.max_length)
    prepared = prepare_tokens(frames, hashes, tokenizer, args.max_length)
    tokens = prepared["tokens"]
    model = BertForBinaryClassification.from_pretrained(str(source), num_labels=1,
        local_files_only=True, attn_implementation="sdpa").to("cuda")
    assert model.classifier.weight.shape == (1, 768) and model.num_labels == 1
    assert all(p.requires_grad for p in model.parameters())
    torch.cuda.reset_peak_memory_stats()
    exclude = ("bias", "LayerNorm.weight", "layer_norm.weight")
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in exclude)], "weight_decay": .01},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in exclude)], "weight_decay": 0.0}],
        lr=args.learning_rate, eps=1e-8, fused=True)
    per_epoch = math.ceil(len(frames["train"]) / args.effective_batch)
    total_steps = per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(.1 * total_steps), total_steps)
    protocol = {"task": "binary", "outputs": 1, "loss": "BCEWithLogitsLoss", "labels": {"0": "true", "1": "false"},
        "positive_logit": "false", "decision_rule": "predict false if sigmoid(logit) > 0.5; otherwise true",
        "epochs": args.epochs, "seed": args.seed, "primary_checkpoint": f"after exactly {args.epochs} epochs",
        "secondary_checkpoint": "highest epoch-end validation macro-F1; report separately if from another epoch",
        "initialization": "fresh pretrained bert-base-uncased encoder and a new one-output classification layer",
        "dataset_changes": "none", "data_sha256": hashes, "max_tokens": args.max_length,
        "input_view": "prefix; same tokenizer and token IDs as the earlier CE run",
        "encoder_sha256": sha256(source / "model.safetensors"), "vocab_sha256": sha256(source / "vocab.txt"),
        "learning_rate": args.learning_rate, "optimizer": "AdamW", "weight_decay": .01,
        "warmup_ratio": .1, "effective_batch": args.effective_batch, "micro_batch": args.micro_batch,
        "gradient_clip_norm": 1.0, "precision": "bfloat16 autocast; float32 parameters and BCE loss",
        "test_scores_used_for_selection": False, "earlier_test_results_already_known": True}
    config = {**protocol, "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "classifier_weight_shape": list(model.classifier.weight.shape), "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
        "token_statistics": prepared["statistics"]}
    save_json(out / "protocol.json", protocol)
    save_json(out / "config.json", config)
    print(json.dumps({"event": "bce_training_start", **config}), flush=True)
    started = time.perf_counter()
    history, best_f1, best_epoch, step = [], -1., None, 0
    train_y = frames["train"][target].to_numpy()
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = np.random.default_rng(args.seed + epoch - 1).permutation(len(train_y))
        loss_sum, seen = 0., 0
        epoch_started = time.perf_counter()
        for offset in range(0, len(permutation), args.effective_batch):
            group = permutation[offset:offset + args.effective_batch]
            optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(group), args.micro_batch):
                ix = group[start:start + args.micro_batch]
                batch = collate([tokens["train"][int(i)] for i in ix], train_y[ix].tolist())
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    raw_loss = model(**batch).loss
                    loss = raw_loss * (len(ix) / len(group))
                assert torch.isfinite(loss)
                loss.backward()
                loss_sum += float(raw_loss.detach()) * len(ix)
                seen += len(ix)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            scheduler.step()
            step += 1
            if step % 50 == 0 or offset + args.effective_batch >= len(permutation):
                progress = {"phase": "training", "epoch": epoch, "step": step, "total_steps": total_steps,
                    "train_loss": loss_sum / seen, "elapsed_seconds": time.perf_counter() - started,
                    "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3}
                save_json(out / "progress.json", progress)
                print(json.dumps(progress), flush=True)
        raw, p = predict_bce(model, tokens["validation"], args.eval_batch)
        metrics = score(frames["validation"], target, names, (p[:, 1] > .5).astype(int))
        y = frames["validation"][target].to_numpy()
        current = {"epoch": epoch, "train_loss": loss_sum / seen,
            "validation_accuracy": metrics["accuracy"], "validation_macro_f1": metrics["macro_f1"],
            "validation_bce_loss": float((np.logaddexp(0., raw.astype(np.float64)) - y * raw).mean()),
            "seconds": time.perf_counter() - epoch_started}
        history.append(current)
        if metrics["macro_f1"] > best_f1:
            best_f1, best_epoch = metrics["macro_f1"], epoch
            model.save_pretrained(best_checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(best_checkpoint)
            save_json(best_checkpoint / "selection.json", current)
        save_json(out / "history.json", history)
        print(json.dumps({"event": "bce_epoch_end", **current, "best_validation_epoch": best_epoch}), flush=True)
    assert step == total_steps
    model.save_pretrained(final_checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(final_checkpoint)
    fit_seconds = time.perf_counter() - started
    save_json(final_checkpoint / "training.json", {"epochs": args.epochs, "steps": step, "configuration": config})
    del optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    result = {"model": "bert-base-uncased", "task": "binary", "loss": "BCEWithLogitsLoss", "outputs": 1,
        "seed": args.seed, "epochs_trained": args.epochs, "evaluated_epoch": args.epochs,
        "primary_checkpoint_rule": "final epoch, specified before training",
        "fit_seconds": fit_seconds, "best_validation_epoch": best_epoch, "configuration": config,
        "checkpoint": final_checkpoint.relative_to(ROOT).as_posix(),
        "splits": evaluate(model, frames, tokens, target, names, out / "final_epoch", args.eval_batch)}
    if best_epoch != args.epochs:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model = BertForBinaryClassification.from_pretrained(str(best_checkpoint), local_files_only=True,
            attn_implementation="sdpa").to("cuda")
        result["validation_selected_checkpoint"] = {"evaluated_epoch": best_epoch,
            "checkpoint": best_checkpoint.relative_to(ROOT).as_posix(),
            "splits": evaluate(model, frames, tokens, target, names, out / "best_validation", args.eval_batch)}
    save_json(out / "metrics.json", result)
    save_json(out / "progress.json", {"phase": "complete", "epochs_trained": args.epochs,
        "evaluated_epoch": args.epochs, "fit_seconds": fit_seconds, "best_validation_epoch": best_epoch})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    save_json(out / "verification.json", {"passed": True, "outputs": 1, "loss": "BCEWithLogitsLoss",
        "epochs_trained": args.epochs, "training_steps_checked": step == total_steps})
    print(json.dumps({"event": "bce_run_complete", "test": result["splits"]["test"]}), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--effective-batch", type=int, default=16)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.set_defaults(model="bert-base-uncased", task="binary", epochs=2,
                        max_length=512, learning_rate=2e-5, seed=42)
    run(parser.parse_args())
