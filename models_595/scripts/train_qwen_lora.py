"""Train Qwen3.5 text-backbone LoRA on the existing binary news splits.

Uses official Hugging Face Transformers and PEFT implementations. The task head
and BCE loss are explicit; no generated-label or next-token loss is used.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import random
import time

ROOT = Path(os.environ.get("MISINFO_MODELS_ROOT", Path(__file__).resolve().parents[1])).resolve()
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HOME", str(ROOT / "qwen_lora/cache"))

import numpy as np
import torch
from torch import nn
from accelerate import init_empty_weights
from peft import LoraConfig, TaskType, get_peft_model
from peft.utils import set_peft_model_state_dict
from safetensors.torch import load_file
from safetensors import safe_open
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import transformers
import peft
from transformers import (
    PreTrainedTokenizerFast, Qwen3_5TextConfig, Qwen3_5TextModel,
    get_linear_schedule_with_warmup,
)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def emit(event, **values):
    print(json.dumps({"event": event, **values}, ensure_ascii=True), flush=True)


def load_data():
    from common import load_data as load_verified_data
    frames, hashes = load_verified_data()
    for frame in frames.values():
        assert set(frame.misinformation_label) == {0, 1}
        assert frame.sample_id.is_unique
    return frames, hashes


def prepare_tokens(frames, tokenizer, max_length, out, data_hashes):
    identity = {"data_sha256": data_hashes, "tokenizer_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
                "max_length": max_length, "format": "raw article prefix plus one endoftext token"}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    path = out.parent / ("tokens_" + key + ".pt")
    if path.exists():
        return torch.load(path, weights_only=True)
    tokens, stats = {}, {}
    for split, frame in frames.items():
        raw = tokenizer(frame.text.tolist(), add_special_tokens=False, truncation=False,
                        return_attention_mask=False, return_token_type_ids=False)["input_ids"]
        lengths = np.asarray([len(x) for x in raw])
        tokens[split] = [seq[:max_length - 1] + [tokenizer.eos_token_id] for seq in raw]
        stats[split] = {"rows": len(raw), "mean_content_tokens": float(lengths.mean()),
                        "truncated_fraction": float((lengths > max_length - 1).mean())}
    result = {"tokens": tokens, "statistics": stats, "identity": identity}
    torch.save(result, path)
    return result


class BinaryQwen(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(backbone.config.hidden_size, 1, dtype=torch.float32)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attention_mask, labels=None):
        assert torch.all(attention_mask[:, -1] == 1), "Use left padding for last-token pooling."
        position_ids = (attention_mask.cumsum(-1) - 1).clamp_min(0)
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                               position_ids=position_ids, use_cache=False).last_hidden_state
        logits = self.classifier(hidden[:, -1].float()).squeeze(-1).float()
        loss = None if labels is None else nn.functional.binary_cross_entropy_with_logits(logits, labels.float())
        return logits, loss


def build_model(args, source):
    full_config = json.loads((source / "config.json").read_text(encoding="utf-8-sig"))
    config = Qwen3_5TextConfig(**full_config["text_config"])
    config.pad_token_id = full_config["text_config"]["eos_token_id"]
    config.use_cache = False
    config._attn_implementation = "sdpa"
    with init_empty_weights():
        base = Qwen3_5TextModel(config)
    prefix = "model.language_model."
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        weights = {key[len(prefix):]: checkpoint.get_tensor(key) for key in checkpoint.keys() if key.startswith(prefix)}
    loaded = base.load_state_dict(weights, strict=True, assign=True)
    assert not loaded.missing_keys and not loaded.unexpected_keys
    assert all(not p.is_meta for p in base.parameters())
    assert all(not b.is_meta for b in base.buffers())
    del weights
    base.requires_grad_(False)
    if args.triangular_kernel:
        from qwen_delta_kernel import install
        install(base)
    if args.checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=args.rank,
                      lora_alpha=args.alpha, lora_dropout=args.dropout,
                      target_modules="all-linear", bias="none")
    backbone = get_peft_model(base, lora)
    model = BinaryQwen(backbone).to("cuda")
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    assert names and all("lora_" in name or name.startswith("classifier.") for name in names)
    return model, {"text_tensors_loaded_strictly": len(loaded.missing_keys) == 0,
                   "loaded_text_tensor_count": len(base.state_dict()) - sum("lora_" in k for k in base.state_dict()),
                   "total_parameters": sum(p.numel() for p in model.parameters()),
                   "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                   "trainable_parameter_names": names,
                   "base_parameter_dtype": str(base.embed_tokens.weight.dtype)}


def collate(sequences, pad_id, labels=None, device="cuda"):
    length = math.ceil(max(map(len, sequences)) / 8) * 8
    ids = torch.full((len(sequences), length), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, seq in enumerate(sequences):
        ids[i, -len(seq):] = torch.tensor(seq, dtype=torch.long)
        mask[i, -len(seq):] = 1
    batch = {"input_ids": ids.to(device), "attention_mask": mask.to(device)}
    if labels is not None:
        batch["labels"] = torch.tensor(labels, dtype=torch.float32, device=device)
    return batch


@torch.inference_mode()
def predict(model, sequences, pad_id, batch_size):
    model.eval()
    pieces = []
    for offset in range(0, len(sequences), batch_size):
        batch = collate(sequences[offset:offset + batch_size], pad_id)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(**batch)
        pieces.append(logits.cpu().numpy())
    raw = np.concatenate(pieces)
    assert np.isfinite(raw).all()
    return raw


def metrics(frame, logits):
    y = frame.misinformation_label.to_numpy()
    predictions = (logits > 0).astype(np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(y, predictions, average="macro", zero_division=0)
    return {"rows": len(y), "accuracy": float(accuracy_score(y, predictions)),
            "precision": float(precision), "recall": float(recall), "f1": float(f1),
            "auc": float(roc_auc_score(y, logits)),
            "bce_loss": float((np.logaddexp(0., logits.astype(np.float64)) - y * logits).mean())}


def save_checkpoint(model, directory, extra):
    directory.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(directory / "adapter", safe_serialization=True)
    torch.save(model.classifier.state_dict(), directory / "classifier.pt")
    save_json(directory / "training.json", extra)



def pooled_vectors(hidden, input_ids, attention_mask, pad_id):
    """Last-position and mean content vectors; exclude padding and the final marker."""
    content = attention_mask.bool() & input_ids.ne(pad_id)
    mean = ((hidden.float() * content.unsqueeze(-1)).sum(1)
            / content.sum(1, keepdim=True).clamp_min(1))
    return {"last": hidden[:, -1].float(), "mean": mean}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--effective-batch", type=int, default=16)
    parser.add_argument("--eval-batch", type=int, default=2)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--triangular-kernel", action="store_true")
    parser.add_argument("--validation-every", type=int, default=50)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-improvement", type=float, default=1e-4)
    parser.add_argument("--target-auc", type=float)
    parser.add_argument("--run-name", default="qwen35_08b_lora_r8_epochs2")
    args = parser.parse_args()
    if min(args.epochs, args.micro_batch, args.effective_batch, args.eval_batch,
           args.validation_every, args.patience, args.rank) < 1 or args.max_length < 2:
        parser.error("Epochs, batch sizes, rank, validation interval, and patience must be positive.")
    if args.effective_batch % args.micro_batch:
        parser.error("Effective batch size must be divisible by micro-batch size.")
    if args.target_auc is not None and not 0 <= args.target_auc <= 1:
        parser.error("Target AUC must be between 0 and 1.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Qwen training requires a CUDA GPU with bfloat16 support.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    source = ROOT / "pretrained/Qwen3.5-0.8B"
    out = ROOT / "qwen_lora" / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "protocol.json").exists():
        raise FileExistsError("This run already exists. Choose a new --run-name.")
    frames, hashes = load_data()
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(source / "tokenizer.json"),
        eos_token="<|endoftext|>", pad_token="<|endoftext|>", padding_side="left",
        model_max_length=args.max_length)
    assert tokenizer.eos_token_id == tokenizer.pad_token_id == 248044
    tokens = prepare_tokens(frames, tokenizer, args.max_length, out, hashes)["tokens"]
    model, information = build_model(args, source)
    model.backbone.config.pad_token_id = tokenizer.pad_token_id
    protocol = {"model": "Qwen/Qwen3.5-0.8B",
        "revision": "2fc06364715b967f1860aea9cf38778875588b17",
        "task": "binary article classification", "label_mapping": {"0": "true", "1": "false"},
        "loss": "BCEWithLogitsLoss", "outputs": 1, "threshold": 0.5,
        "settings": vars(args), "model_information": information, "data_sha256": hashes,
        "checkpoint_selection": "validation AUC, with F1 as a tie-break",
        "test_used_for_training_or_selection": False,
        "pretrained_sha256": digest(source / "model.safetensors"),
        "tokenizer_sha256": digest(source / "tokenizer.json"),
        "source_sha256": digest(__file__)}
    save_json(out / "protocol.json", protocol)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.01)
    total_steps = math.ceil(len(frames["train"]) / args.effective_batch) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(0.1 * total_steps), total_steps)
    history, best, best_auc, bad_checks, step, seen_total = [], None, -float("inf"), 0, 0, 0
    stop_reason = None
    train_y = frames["train"].misinformation_label.to_numpy()
    started = time.perf_counter()

    def validate():
        nonlocal best, best_auc, bad_checks
        raw = predict(model, tokens["validation"], tokenizer.pad_token_id, args.eval_batch)
        scores = metrics(frames["validation"], raw)
        record = {"step": step, "epoch_equivalent": seen_total / len(train_y), "validation": scores}
        history.append(record)
        if best is None or (scores["auc"], scores["f1"]) > (best["validation"]["auc"], best["validation"]["f1"]):
            best = record
            save_checkpoint(model, out / "selected_checkpoint", record)
        bad_checks = 0 if scores["auc"] > best_auc + args.min_improvement else bad_checks + 1
        best_auc = max(best_auc, scores["auc"])
        save_json(out / "history.json", history)
        emit("validation", **record)
        model.train()
        if args.target_auc is not None and scores["auc"] >= args.target_auc:
            return "validation_target_reached"
        if bad_checks >= args.patience:
            return "validation_plateau"
        return None

    for epoch in range(args.epochs):
        model.train()
        order = np.random.default_rng(args.seed + epoch).permutation(len(train_y))
        for offset in range(0, len(order), args.effective_batch):
            group = order[offset:offset + args.effective_batch]
            optimizer.zero_grad(set_to_none=True)
            for micro in range(0, len(group), args.micro_batch):
                ix = group[micro:micro + args.micro_batch]
                batch = collate([tokens["train"][int(i)] for i in ix], tokenizer.pad_token_id, train_y[ix].tolist())
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, raw_loss = model(**batch)
                    loss = raw_loss * len(ix) / len(group)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss.")
                loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            if not torch.isfinite(norm):
                raise RuntimeError("Non-finite gradient norm.")
            optimizer.step()
            scheduler.step()
            step += 1
            seen_total += len(group)
            if step == 1 or step % 10 == 0:
                emit("training", step=step, maximum_steps=total_steps,
                     epoch_equivalent=seen_total / len(train_y), loss=float(raw_loss.detach()))
            if step % args.validation_every == 0 or offset + len(group) == len(order):
                stop_reason = validate()
                if stop_reason:
                    break
        if stop_reason:
            break
    selected = out / "selected_checkpoint"
    status = set_peft_model_state_dict(model.backbone, load_file(selected / "adapter/adapter_model.safetensors"))
    assert not status.unexpected_keys
    model.classifier.load_state_dict(torch.load(selected / "classifier.pt", map_location="cpu", weights_only=True))
    tokenizer.save_pretrained(selected / "tokenizer")
    result = {"model": protocol["model"], "max_planned_epochs": args.epochs,
        "epochs_run": seen_total / len(train_y), "optimizer_steps_run": step,
        "stop_reason": stop_reason or "maximum_epochs_reached", "selected_checkpoint": "selected_checkpoint",
        "selected": best, "training_and_validation_seconds": time.perf_counter() - started}
    save_json(out / "metrics.json", result)
    emit("adapter_selected", **result)


if __name__ == "__main__":
    main()
