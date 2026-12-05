"""Shared tokenization and batch creation for the binary models."""
import json
import math
from common import ROOT, sha256
import numpy as np
import torch

def prepare_tokens(frames, hashes, tokenizer, max_length):
    identity = {"data": hashes, "vocab": sha256(ROOT / "pretrained/bert-base-uncased/vocab.txt"),
                "lowercase": True, "max_length": max_length}
    import hashlib
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    (ROOT / "cache").mkdir(parents=True, exist_ok=True)
    path = ROOT / "cache" / ("tokens_" + key + ".pt")
    if path.exists():
        return torch.load(path, weights_only=True)
    tokens, statistics = {}, {}
    for split, frame in frames.items():
        ids = tokenizer(frame.text.tolist(), truncation=False, padding=False,
                        return_attention_mask=False, return_token_type_ids=False)["input_ids"]
        lengths = [len(x) for x in ids]
        tokens[split] = [x if len(x) <= max_length else x[:max_length - 1] + [tokenizer.sep_token_id]
                         for x in ids]
        statistics[split] = {"rows": len(ids), "mean_original_wordpieces": float(np.mean(lengths)),
                             "truncated_fraction": float(np.mean(np.asarray(lengths) > max_length))}
    result = {"tokens": tokens, "statistics": statistics, "identity": identity}
    torch.save(result, path)
    return result


def collate(sequences, labels=None, device="cuda"):
    length = int(math.ceil(max(map(len, sequences)) / 8) * 8)
    ids = torch.zeros((len(sequences), length), dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, seq in enumerate(sequences):
        ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask[i, :len(seq)] = 1
    batch = {"input_ids": ids.to(device), "attention_mask": mask.to(device)}
    if labels is not None:
        batch["labels"] = torch.tensor(labels, dtype=torch.long, device=device)
    return batch


