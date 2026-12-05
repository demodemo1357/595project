"""Shared data checks and metrics for the CSE595 classification experiments."""
from pathlib import Path
import hashlib
import json
import os
import sys

ROOT = Path(os.environ.get("MISINFO_MODELS_ROOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT / "_vendor"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "huggingface"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

DATA = Path(os.environ.get("MISINFO_DATA_ROOT", ROOT.parent / "dataset_595" / "data")).resolve()
TASKS = {"binary": ("misinformation_label", ["true", "false"])}
DATA_HASHES = {
    "train": "b8dd79c6fd61c4d3bdab4dafa2ef84971a0da4702c573a1949f003ee6ba29a29",
    "validation": "742844b4b89389afb1d177c167d65eda9e95c18dc58a636c016dc384074c28c0",
    "test": "46579088a91f3cf38c0c1343ec8d81b5285a9cdf7fe1bb18251acff086921f16",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=True), encoding="utf-8")
    tmp.replace(path)


def load_data():
    frames, hashes = {}, {}
    for name, expected in [("train", 7336), ("validation", 1572), ("test", 1572)]:
        p = DATA / (name + ".csv")
        hashes[name] = sha256(p)
        if hashes[name] != DATA_HASHES[name]:
            raise ValueError("The frozen data file changed: " + name)
        frames[name] = pd.read_csv(p, dtype={"veracity": str})
        assert len(frames[name]) == expected
        assert frames[name].text.notna().all()
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        assert set(frames[a].group_id).isdisjoint(frames[b].group_id)
        assert set(frames[a].text_sha256).isdisjoint(frames[b].text_sha256)
    return frames, hashes


def score(frame, target, names, predictions):
    labels = list(range(len(names)))
    gold = frame[target].to_numpy()
    pred = np.asarray(predictions)
    result = {"rows": len(frame), "accuracy": float(accuracy_score(gold, pred)),
              "macro_f1": float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0)),
              "weighted_f1": float(f1_score(gold, pred, labels=labels, average="weighted", zero_division=0)),
              "classification_report": classification_report(gold, pred, labels=labels,
                  target_names=names, output_dict=True, zero_division=0),
              "confusion_matrix": confusion_matrix(gold, pred, labels=labels).tolist()}
    if target == "misinformation_label":
        result["by_authorship"] = {}
        for author in ["human", "ai"]:
            mask = frame.authorship.eq(author).to_numpy()
            result["by_authorship"][author] = {
                "rows": int(mask.sum()),
                "accuracy": float(accuracy_score(gold[mask], pred[mask])),
                "macro_f1": float(f1_score(gold[mask], pred[mask], labels=labels,
                                           average="macro", zero_division=0))}
        mask = frame.authorship.eq("ai") & frame.veracity.eq("true")
        result["ai_true_false_positive_rate"] = float((pred[mask] == 1).mean())
    return result


def save_predictions(path, frame, target, pred, probabilities=None):
    out = frame[["sample_id", "source_group_id", "class_name", "authorship"]].copy()
    out["gold"] = frame[target].to_numpy()
    out["prediction"] = pred
    if probabilities is not None:
        for i in range(probabilities.shape[1]):
            out["probability_" + str(i)] = probabilities[:, i]
    out.to_csv(path, index=False)

