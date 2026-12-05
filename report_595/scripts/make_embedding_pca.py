"""Draw a shared 2D PCA view of BERT word-table means, without Transformer layers."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

REPORT = Path(__file__).resolve().parents[1]
PROJECT = REPORT.parent
DATA = PROJECT / "dataset_595/data"
CACHE = PROJECT / "models_595/embedding_table_comparison/regularization_search"
OUTPUT = REPORT / "figures"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_embeddings():
    metadata = json.loads((CACHE / "features.json").read_text(encoding="utf-8"))
    assert metadata["transformer_layers_used"] == 0
    feature_path = CACHE / "features.npz"
    frames, arrays, sources = [], [], []
    for split, expected in [("train", 7336), ("validation", 1572), ("test", 1572)]:
        path = DATA / (split + ".csv")
        frame = pd.read_csv(path, dtype={"veracity": str})
        digest = sha256(path)
        assert metadata["data_sha256"][split] == digest
        assert metadata["sample_ids"][split] == frame.sample_id.tolist(), split
        assert metadata["max_tokens_including_special_tokens"] == 512
        assert frame["split"].eq(split).all()
        with np.load(feature_path) as data:
            features = data[split].astype(np.float64)
        assert features.shape == (expected, 768) and np.isfinite(features).all()
        assert len(frame) == expected and frame.sample_id.is_unique
        frames.append(frame[["sample_id", "source_group_id", "split", "authorship", "veracity", "class_name"]])
        arrays.append(features)
        sources.append({"split": split, "rows": len(frame), "dataset_sha256": digest,
                        "feature_cache": feature_path.relative_to(PROJECT).as_posix(),
                        "feature_cache_sha256": sha256(feature_path),
                        "cache_metadata_sha256": sha256(CACHE / "features.json"),
                        "embedding_table_sha256": metadata["embedding_table_sha256"],
                        "vocab_sha256": metadata["vocab_sha256"]})
    frame = pd.concat(frames, ignore_index=True)
    matrix = np.concatenate(arrays)
    benchmark = pd.read_csv(DATA / "benchmark.csv", usecols=["sample_id", "split", "class_name"])
    assert len(frame) == 10480 and frame.sample_id.is_unique
    assert set(frame.sample_id) == set(benchmark.sample_id)
    assert frame.groupby("class_name").size().eq(2620).all()
    assert frame.set_index("sample_id")[["split", "class_name"]].sort_index().equals(
        benchmark.set_index("sample_id")[["split", "class_name"]].sort_index())
    assert len({s["embedding_table_sha256"] for s in sources}) == 1
    assert len({s["vocab_sha256"] for s in sources}) == 1
    return frame, matrix, sources


def make_plot(frame, explained):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    colors = {"true": "#0072B2", "false": "#D55E00"}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2), sharex=True, sharey=True)
    rng = np.random.default_rng(42)
    for ax, author, title in zip(axes, ["human", "ai"], ["(a) Human-written", "(b) AI-written"]):
        subset = frame.loc[frame.authorship.eq(author)]
        subset = subset.iloc[rng.permutation(len(subset))]
        assert len(subset) == 5240
        ax.scatter(subset.pc1, subset.pc2, c=subset.veracity.map(colors), s=5,
                   alpha=.30, edgecolors="none", rasterized=True)
        ax.set_title(title + " (5,240 articles)", loc="left", pad=8)
        ax.set_xlabel(f"PC 1 ({explained[0]*100:.1f}% variance)")
        ax.grid(alpha=.13, linewidth=.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(f"PC 2 ({explained[1]*100:.1f}% variance)")
    for dimension, setter in [("pc1", "set_xlim"), ("pc2", "set_ylim")]:
        low, high = frame[dimension].min(), frame[dimension].max()
        pad = (high - low) * .045
        getattr(axes[0], setter)(low - pad, high + pad)
    legend = [Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=colors[label],
                     markeredgecolor="none", markersize=5, label=label.title())
              for label in ["true", "false"]]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(.5, -.005), fontsize=10)
    fig.subplots_adjust(left=.105, right=.985, top=.88, bottom=.23, wspace=.20)
    for suffix in ["pdf", "png"]:
        fig.savefig(OUTPUT / ("bert_pca_2d." + suffix), dpi=300, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


def main():
    OUTPUT.mkdir(exist_ok=True)
    frame, embeddings, sources = load_embeddings()
    train = frame["split"].eq("train").to_numpy()
    with threadpool_limits(limits=4):
        pca = PCA(n_components=2, svd_solver="full")
        pca.fit(embeddings[train])
        coordinates = pca.transform(embeddings)
    assert pca.n_samples_ == 7336
    assert coordinates.shape == (10480, 2) and np.isfinite(coordinates).all()
    assert np.allclose(coordinates[train].mean(axis=0), 0, atol=1e-10)
    assert np.allclose(pca.components_ @ pca.components_.T, np.eye(2), atol=1e-10)
    frame["pc1"], frame["pc2"] = coordinates[:, 0], coordinates[:, 1]
    coordinates_path = OUTPUT / "bert_pca_coordinates.csv"
    frame.to_csv(coordinates_path, index=False)
    np.savez_compressed(OUTPUT / "bert_pca_projection.npz", components=pca.components_, mean=pca.mean_,
                        explained_variance_ratio=pca.explained_variance_ratio_)
    make_plot(frame, pca.explained_variance_ratio_)
    summary = {"method": "PCA", "input_features": "768-dimensional means of pretrained BERT word-table lookups",
               "transformer_layers_used": 0,
               "input_view": "first 512 tokens including special tokens", "centering": "training mean",
               "feature_standardization": False, "projection_fit_split": "train", "projection_fit_rows": 7336,
               "plot_splits": ["train", "validation", "test"], "plotted_rows": len(frame),
               "labels_used_to_fit_projection": False, "shared_projection_and_axes": True,
               "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
               "total_explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
               "group_counts": frame.groupby("class_name").size().to_dict(),
               "group_centroids": frame.groupby("class_name")[["pc1", "pc2"]].mean().to_dict(orient="index"),
               "sources": sources, "coordinates_sha256": sha256(coordinates_path),
               "all_ids_and_split_membership_verified": True}
    (OUTPUT / "bert_pca_metadata.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ["sources", "group_centroids"]}, indent=2))


if __name__ == "__main__":
    main()
