"""Check the rebuilt data against the exact published release and split IDs."""
from pathlib import Path
import json

from common import DATA, load_data
import pandas as pd


def main():
    frames, hashes = load_data()
    metadata = Path(__file__).resolve().parents[2] / "dataset_595/metadata/split_assignments.csv"
    expected = pd.read_csv(metadata, dtype={"veracity": str})
    actual = pd.concat(frames.values(), ignore_index=True)
    columns = expected.columns.tolist()
    assert actual.sample_id.is_unique
    pd.testing.assert_frame_equal(
        actual[columns].sort_values("sample_id").reset_index(drop=True),
        expected.sort_values("sample_id").reset_index(drop=True))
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
