"""Download the exact eight upstream files, checking every byte against the build manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "reports" / "dataset_audit.json")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    for item in manifest["raw_files"]:
        path = ROOT / item["file"]
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]:
            print(f"Verified existing {path.name}", flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".download")
        request = urllib.request.Request(item["url"], headers={"User-Agent": "CSE595-research-dataset/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != item["sha256"]:
            raise RuntimeError(f"Checksum mismatch for {item['url']}; upstream revision changed.")
        temporary.replace(path)
        print(f"Downloaded and verified {path.name}", flush=True)


if __name__ == "__main__":
    main()
