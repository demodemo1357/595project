"""Download the pinned Qwen3.5-0.8B files used by the text-backbone classifier."""
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(os.environ.get("MISINFO_MODELS_ROOT", Path(__file__).resolve().parents[1])).resolve()
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


def main():
    destination = ROOT / "pretrained/Qwen3.5-0.8B"
    snapshot_download("Qwen/Qwen3.5-0.8B", revision=REVISION, local_dir=str(destination),
        allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                        "tokenizer_config.json", "special_tokens_map.json"])
    config = json.loads((destination / "config.json").read_text(encoding="utf-8"))
    assert config["text_config"]["hidden_size"] == 1024
    assert config["text_config"]["num_hidden_layers"] == 24
    assert (destination / "model.safetensors").is_file()
    print(json.dumps({"directory": str(destination), "revision": REVISION}))


if __name__ == "__main__":
    main()
