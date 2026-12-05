"""Download and verify the original BERT files used by all four models."""
from pathlib import Path
import hashlib
import json

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "model.safetensors": "68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def main():
    destination = ROOT / "pretrained/bert-base-uncased"
    snapshot_download("google-bert/bert-base-uncased", local_dir=str(destination),
                      allow_patterns=["model.safetensors", "config.json", "vocab.txt"])
    for name, expected in EXPECTED.items():
        actual = hashlib.sha256((destination / name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"{name} differs from the reported experiment's pretrained file.")
    print(json.dumps({"verified": True, "directory": str(destination)}))


if __name__ == "__main__":
    main()
