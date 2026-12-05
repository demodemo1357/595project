"""Predict a source True/False label with any of the four trained models."""
import argparse
import json
from pathlib import Path
import sys

from common import ROOT
sys.path.insert(0, str(ROOT / "_vendor_xgboost"))
from binary_bert import BertForBinaryClassification
from bert_data import collate
import joblib
import numpy as np
from safetensors import safe_open
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch
from transformers import BertTokenizerFast
import xgboost as xgb


class NewsDetector:
    def __init__(self, method, device="auto"):
        if method not in {"lr", "svm", "xgb", "bert"}:
            raise ValueError("Choose lr, svm, xgb, or bert.")
        self.method = method
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        source = ROOT / "pretrained/bert-base-uncased"
        self.tokenizer = BertTokenizerFast(vocab_file=str(source / "vocab.txt"),
            do_lower_case=True, model_max_length=512)
        if method == "bert":
            checkpoint = ROOT / "bce_bert/checkpoints/seed42_epochs2/epoch_2"
            self.model = BertForBinaryClassification.from_pretrained(str(checkpoint),
                local_files_only=True, attn_implementation="sdpa").to(self.device).eval()
        else:
            with safe_open(str(source / "model.safetensors"), framework="pt", device="cpu") as weights:
                keys = [key for key in weights.keys() if key.endswith("embeddings.word_embeddings.weight")]
                assert len(keys) == 1
                self.table = weights.get_tensor(keys[0]).numpy().copy()
            assert self.table.shape == (30522, 768)
            if method == "xgb":
                directory = ROOT / "xgboost_comparison/word_table"
                self.model = xgb.XGBClassifier()
                self.model.load_model(directory / "selected_model.json")
                self.model.set_params(n_jobs=4, device="cpu")
                self.scaler = joblib.load(directory / "scaler.joblib")
            else:
                self.model = joblib.load(ROOT / "embedding_table_comparison/regularization_search" /
                                         method / "classifier.joblib")

    def tokenize(self, texts):
        original = self.tokenizer(texts, truncation=False, padding=False,
            return_attention_mask=False, return_token_type_ids=False, verbose=False)["input_ids"]
        return [ids if len(ids) <= 512 else ids[:511]+[self.tokenizer.sep_token_id] for ids in original]

    @torch.inference_mode()
    def predict(self, texts, batch_size=16):
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Provide at least one nonempty article.")
        outputs = []
        with threadpool_limits(limits=4):
            for start in range(0, len(texts), batch_size):
                tokens = self.tokenize(texts[start:start+batch_size])
                if self.method == "bert":
                    batch = collate(tokens, device=self.device)
                    if self.device.startswith("cuda"):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = self.model(**batch).logits
                    else:
                        logits = self.model(**batch).logits
                    scores = logits[:, 0].float().cpu().numpy()
                else:
                    features = np.stack([self.table[np.asarray(ids[1:-1], dtype=np.int64)].mean(
                        axis=0, dtype=np.float64).astype(np.float32) for ids in tokens])
                    if self.method == "xgb":
                        scores = self.model.predict(self.scaler.transform(features), output_margin=True)
                    else:
                        scores = self.model.decision_function(features)
                for value in scores:
                    row = {"model": self.method, "label_id": int(value > 0),
                           "label": "False" if value > 0 else "True", "score_false": float(value)}
                    if self.method != "svm":
                        row["probability_false"] = float(expit(value))
                    outputs.append(row)
        return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["lr", "svm", "xgb", "bert"], required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path, help="A UTF-8 article text file.")
    group.add_argument("--text", help="Article text supplied directly.")
    args = parser.parse_args()
    text = args.input.read_text(encoding="utf-8-sig") if args.input else args.text
    sys.path.insert(0, str(ROOT.parent / "dataset_595/scripts"))
    from build_dataset import clean_text
    cleaned = clean_text(text)
    print(json.dumps(NewsDetector(args.model, args.device).predict([cleaned])[0], indent=2))


if __name__ == "__main__":
    main()
