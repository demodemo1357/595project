"""Predict True/False with the adapted Qwen backbone and refitted linear head."""
import argparse
import json
from pathlib import Path
import sys

import train_qwen_lora as train
from refit_qwen_head import pool
import joblib
import torch
from peft.utils import set_peft_model_state_dict
from safetensors.torch import load_file


class QwenNewsDetector:
    def __init__(self, run_name="qwen35_lora_head_refit"):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Qwen prediction requires a CUDA GPU with bfloat16 support.")
        directory = train.ROOT / "qwen_lora" / run_name
        protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
        selected = train.ROOT / protocol["parent_checkpoint"]
        if train.digest(selected / "adapter/adapter_model.safetensors") != protocol["adapter_sha256"]:
            raise ValueError("The adapter differs from the one used to fit this head.")
        settings = argparse.Namespace(**protocol["base_protocol"]["settings"])
        source = train.ROOT / "pretrained/Qwen3.5-0.8B"
        self.max_length = settings.max_length
        self.tokenizer = train.PreTrainedTokenizerFast(tokenizer_file=str(source / "tokenizer.json"),
            eos_token="<|endoftext|>", pad_token="<|endoftext|>", padding_side="left")
        self.model, _ = train.build_model(settings, source)
        status = set_peft_model_state_dict(self.model.backbone,
            load_file(selected / "adapter/adapter_model.safetensors"))
        assert not status.unexpected_keys
        self.model.requires_grad_(False)
        self.model.eval()
        self.bundle = joblib.load(directory / "selected_head.joblib")

    @torch.inference_mode()
    def predict(self, texts, batch_size=2):
        if batch_size < 1 or not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Provide nonempty articles and a positive batch size.")
        raw = self.tokenizer(texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        sequences = [ids[:self.max_length - 1] + [self.tokenizer.eos_token_id] for ids in raw]
        rows = []
        for offset in range(0, len(sequences), batch_size):
            batch = train.collate(sequences[offset:offset + batch_size], self.tokenizer.pad_token_id)
            positions = (batch["attention_mask"].cumsum(-1) - 1).clamp_min(0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = self.model.backbone(**batch, position_ids=positions,
                                             use_cache=False).last_hidden_state
            vectors = train.pooled_vectors(hidden, batch["input_ids"], batch["attention_mask"],
                                           self.tokenizer.pad_token_id)
            vectors = {name: values.cpu().numpy() for name, values in vectors.items()}
            x = self.bundle["scaler"].transform(pool(vectors, self.bundle["pooling"]))
            scores = self.bundle["head"].decision_function(x)
            probabilities = self.bundle["head"].predict_proba(x)[:, 1]
            for score, probability in zip(scores, probabilities):
                rows.append({"model": "qwen", "label_id": int(score > 0),
                    "label": "False" if score > 0 else "True", "score_false": float(score),
                    "probability_false": float(probability)})
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="qwen35_lora_head_refit")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path, help="A UTF-8 article text file.")
    group.add_argument("--text", help="Article text supplied directly.")
    args = parser.parse_args()
    text = args.input.read_text(encoding="utf-8-sig") if args.input else args.text
    sys.path.insert(0, str(train.ROOT.parent / "dataset_595/scripts"))
    from build_dataset import clean_text
    cleaned = clean_text(text)
    if not cleaned.strip():
        parser.error("The article is empty after text cleaning.")
    print(json.dumps(QwenNewsDetector(args.run_name).predict([cleaned])[0], indent=2))


if __name__ == "__main__":
    main()
