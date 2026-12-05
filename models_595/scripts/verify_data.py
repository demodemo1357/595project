"""Check the rebuilt data hashes, labels, paired stories, and split isolation."""
from pathlib import Path
import json

from common import DATA, load_data
import pandas as pd


def main():
    frames, hashes = load_data()
    actual = pd.concat(frames.values(), ignore_index=True)
    assert actual.sample_id.is_unique
    assert actual.text_sha256.is_unique
    for split, frame in frames.items():
        assert frame.groupby("misinformation_label").size().nunique() == 1
        assert frame.groupby(["misinformation_label", "authorship"]).size().nunique() == 1
        assert frame.groupby("group_id").size().eq(2).all()
        assert frame.groupby("group_id").authorship.nunique().eq(2).all()
        assert frame.language.eq("en").all()
        assert frame.char_count.between(750, 5000).all()
    print(json.dumps({"passed": True, "articles": len(actual), "sha256": hashes}, indent=2))


if __name__ == "__main__":
    main()
