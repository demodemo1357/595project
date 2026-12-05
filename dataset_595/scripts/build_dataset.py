"""Build a reproducible English news benchmark without fitting any classifier."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import html
import json
from pathlib import Path
import re
import sys
import unicodedata
import zlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "_vendor").exists():
    sys.path.insert(0, str(ROOT / "_vendor"))
from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

DetectorFactory.seed = 42
CLASS_MAP = {"HR": (0, "human_true", "human", "true", 0),
             "HF": (1, "human_false", "human", "false", 1),
             "MR": (2, "ai_true", "ai", "true", 0),
             "MF": (3, "ai_false", "ai", "false", 1)}
WORD = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
UI_LINE = re.compile(
    r"^(?:advertisement|advertising|skip to (?:main )?content|read more|related (?:articles|stories)|"
    r"follow us|share (?:this|on)|sign (?:up|in)|subscribe(?: to)?|get the free .{0,50}email|"
    r"please enter a valid|thanks for signing|accept (?:all )?cookies|cookie (?:policy|settings)|"
    r"privacy (?:policy|notice)|all rights reserved|enlarge this image|toggle caption|"
    r"click here|request a demo|you.re signed out)(?:\b|$)", re.I)
BAD_PAGE = re.compile(r"^(?:access denied|403 forbidden|404 (?:error|not found)|"
                      r"page not found|just a moment|checking your browser|"
                      r"enable javascript|this (?:page|site) (?:isn.t|is not) available)", re.I)
NON_NEWS = re.compile(r"\b(?:horoscope|crossword|privacy policy|cookie policy|"
                      r"legislative tracking software|terms of (?:use|service))\b", re.I)
REFUSAL = re.compile(r"^(?:i (?:am sorry|cannot|can't)|as an ai(?: language model)?|"
                     r"i apologize|sorry,? (?:but )?i)", re.I)


def stable(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalized(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def clean_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    text = html.unescape(unicodedata.normalize("NFKC", value))
    text = re.sub(r"<[^>\n]+>", " ", text)
    text = re.sub(r"\{\{.*?\}\}", " ", text, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+|www\.\S+|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", " ", text)
    text = text.translate(str.maketrans({"\u200b": "", "\ufeff": "", "\u00ad": "",
                                       "\u2018": "'", "\u2019": "'", "\u201c": '"',
                                       "\u201d": '"', "\u00a0": " "}))
    kept, seen = [], set()
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip(" \t*#")
        if not line or UI_LINE.match(line):
            continue
        if re.fullmatch(r"[\w.-]+\.(?:com|org|net|co\.uk)", line, re.I):
            continue
        # Remove explicit front-of-line rating tags, never ordinary occurrences in prose.
        line = re.sub(r"^(?:fact[ -]?check(?:ing)?|rating|verdict)\s*:\s*", "", line, flags=re.I)
        line = re.sub(r"^(?:TRUE|FALSE|FAKE NEWS|REAL NEWS)\s*:\s*", "", line)
        key = normalized(line)
        if key and key not in seen:
            kept.append(line)
            seen.add(key)
    return re.sub(r"\s+", " ", " ".join(kept)).strip()


def english_check(text: str) -> tuple[bool, str, float]:
    letters = [char for char in text if char.isalpha()]
    if not letters or sum(char.isascii() for char in letters) / len(letters) < 0.98:
        return False, "non_latin", 0.0
    # Check separated windows too, so mixed-language tails do not pass on an English lead.
    windows = [text] if len(text) <= 2500 else [text[:1800], text[-1800:]]
    lowest = 1.0
    for window in windows:
        try:
            guesses = detect_langs(window)
        except LangDetectException:
            return False, "undetermined", 0.0
        best = guesses[0]
        if best.lang != "en" or best.prob < 0.99:
            return False, best.lang, float(best.prob)
        lowest = min(lowest, float(best.prob))
    return True, "en", lowest


class UnionFind:
    def __init__(self, keys):
        self.parent = {key: key for key in keys}

    def find(self, key):
        parent = self.parent
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def connect_near_duplicates(groups, uf):
    """LSH candidates, followed by actual 4-word-shingle Jaccard >= .85."""
    rng = np.random.default_rng(595)
    a = rng.integers(1, 4294967291, size=48, dtype=np.uint64)
    b = rng.integers(0, 4294967291, size=48, dtype=np.uint64)
    buckets, shingles = defaultdict(list), {}
    matched = 0
    for number, (gid, rows) in enumerate(sorted(groups.items()), 1):
        # Human originals identify duplicate source stories; all variants are already grouped.
        text = next(row["text"] for row in rows if row["authorship"] == "human")
        tokens = normalized(text).split()
        values = np.unique(np.array([zlib.crc32(" ".join(tokens[i:i+4]).encode())
                                     for i in range(len(tokens)-3)], dtype=np.uint64))
        if len(values) < 30:
            continue
        sig = ((values[:, None] * a + b) % np.uint64(4294967291)).min(axis=0)
        candidates = set()
        keys = [(band, tuple(int(x) for x in sig[band*4:(band+1)*4])) for band in range(12)]
        for key in keys:
            candidates.update(buckets[key])
        for previous in candidates:
            other = shingles[previous]
            if min(len(values), len(other)) / max(len(values), len(other)) < 0.85:
                continue
            overlap = len(np.intersect1d(values, other, assume_unique=True))
            similarity = overlap / (len(values) + len(other) - overlap)
            if similarity >= 0.85:
                uf.union(gid, previous)
                matched += 1
        shingles[gid] = values
        for key in keys:
            buckets[key].append(gid)
        if number % 2000 == 0:
            print(f"Duplicate audit: {number} story groups", flush=True)
    return matched


def load_rows(raw_dir, min_chars, max_chars):
    all_rows, exclusions, manifest, counts = [], [], [], Counter()
    for source in ["gossipcop", "politifact"]:
        for file in sorted((raw_dir / source).glob("*.parquet")):
            code = file.name.split("-")[0]
            label, cname, author, veracity, misinfo = CLASS_MAP[code]
            frame = pd.read_parquet(file)
            manifest.append({"file": str(file.relative_to(ROOT)), "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                             "bytes": file.stat().st_size, "rows": len(frame),
                             "url": f"https://huggingface.co/datasets/Jinyan1/{'GossipCop' if source == 'gossipcop' else 'PolitiFact'}/resolve/main/data/{file.name}"})
            for _, raw in frame.iterrows():
                counts[f"{source}/{code}/raw"] += 1
                original_id = str(raw["id"])
                gid = f"{source}:{original_id}"
                text = clean_text(raw["text"])
                title = clean_text(raw.get("title", ""))
                reason, lang, confidence = "", "unchecked", 0.0
                if BAD_PAGE.match(text) or REFUSAL.match(text):
                    reason = "error_page_or_refusal"
                elif NON_NEWS.search(title):
                    reason = "non_news_page"
                elif not min_chars <= len(text) <= max_chars:
                    reason = "outside_character_range"
                elif len(WORD.findall(text)) < 100:
                    reason = "too_few_english_word_tokens"
                else:
                    ok, lang, confidence = english_check(text)
                    if not ok:
                        reason = "not_confident_english"
                if reason:
                    exclusions.append({"source_dataset": source, "source_id": original_id,
                                       "source_class": code, "reason": reason, "char_count": len(text),
                                       "language_guess": lang, "language_confidence": confidence})
                    counts[f"{source}/{code}/{reason}"] += 1
                    continue
                all_rows.append({"sample_id": stable(gid + ':' + code + ':' + normalized(text))[:24],
                                 "source_group_id": gid, "source_dataset": source,
                                 "source_id": original_id, "source_class": code,
                                 "class_label": label, "class_name": cname, "authorship": author,
                                 "authorship_label": int(author == "ai"), "veracity": veracity,
                                 "misinformation_label": misinfo, "text": text, "title": title,
                                 "language": "en", "language_confidence": round(confidence, 6),
                                 "char_count": len(text), "word_count": len(WORD.findall(text)),
                                 "generator": "human" if author == "human" else "ChatGPT_upstream_version_unspecified",
                                 "text_sha256": stable(normalized(text))})
                counts[f"{source}/{code}/passed_text_filters"] += 1
            print(f"Cleaned {source}/{code}: {len(frame)} raw rows", flush=True)
    if not all_rows:
        raise ValueError("No source rows loaded. Download the eight source parquet files into raw/{gossipcop,politifact}.")
    return all_rows, exclusions, manifest, counts


def construct(raw_dir, seed=42, min_chars=750, max_chars=5000):
    rows, exclusions, manifest, counts = load_rows(raw_dir, min_chars, max_chars)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["source_group_id"]].append(row)
    pairs = {}
    for gid, members in sorted(grouped.items()):
        by_author = defaultdict(list)
        for row in members:
            by_author[row["authorship"]].append(row)
        if set(by_author) != {"human", "ai"} or len({r["veracity"] for r in members}) != 1:
            counts["unpaired_or_inconsistent_groups"] += 1
            continue
        # Upstream duplicate variants use a label-independent, deterministic representative.
        pair = [min(by_author[author], key=lambda r: r["text_sha256"]) for author in ["human", "ai"]]
        if pair[0]["text_sha256"] == pair[1]["text_sha256"]:
            counts["identical_human_ai_groups_removed"] += 1
            continue
        pairs[gid] = pair

    uf = UnionFind(pairs)
    exact, titles = {}, {}
    for gid, pair in sorted(pairs.items()):
        for row in pair:
            key = row["text_sha256"]
            if key in exact:
                uf.union(gid, exact[key])
            exact[key] = gid
        key = normalized(pair[0]["title"])
        if len(key.split()) >= 5:
            if key in titles:
                uf.union(gid, titles[key])
            titles[key] = gid
    counts["near_duplicate_matches"] = connect_near_duplicates(pairs, uf)
    components = defaultdict(list)
    for gid in pairs:
        components[uf.find(gid)].append(gid)

    eligible = {"gossipcop": defaultdict(list), "politifact": defaultdict(list)}
    for gids in components.values():
        labels = {pairs[gid][0]["veracity"] for gid in gids}
        if len(labels) > 1:
            counts["conflicting_label_components_removed"] += 1
            continue
        # Prefer primary-domain representatives, avoiding primary/external overlap.
        gid = min(gids, key=lambda g: (not g.startswith("gossipcop:"), stable(f"{seed}:{g}")))
        pair = pairs[gid]
        cid = stable("|".join(sorted(gids)))[:24]
        for row in pair:
            row["group_id"] = cid
        eligible[pair[0]["source_dataset"]][pair[0]["veracity"]].append(pair)
        counts["redundant_story_groups_removed"] += len(gids)-1

    n = min(len(eligible["gossipcop"][label]) for label in ["true", "false"])
    n = (n // 20) * 20  # exact 70/15/15 stratification and equal class counts.
    if n < 100:
        raise ValueError(f"Only {n} paired stories per veracity class; inspect source quality.")
    selected = []
    for label in ["true", "false"]:
        choices = sorted(eligible["gossipcop"][label], key=lambda pair: stable(f"{seed}:{pair[0]['group_id']}"))
        selected.extend(choices[:n])
    idx = np.arange(len(selected))
    labels = [pair[0]["misinformation_label"] for pair in selected]
    train_idx, hold_idx = train_test_split(idx, test_size=0.30, stratify=labels, random_state=seed)
    val_idx, test_idx = train_test_split(hold_idx, test_size=0.5,
                                       stratify=[labels[i] for i in hold_idx], random_state=seed)
    records = []
    for split, indices in [("train", train_idx), ("validation", val_idx), ("test", test_idx)]:
        for i in indices:
            for row in selected[i]:
                records.append(dict(row, split=split))
    external = [dict(row, split="external_test") for label in ["true", "false"]
                for pair in eligible["politifact"][label] for row in pair]
    main = pd.DataFrame(records).sort_values(["split", "sample_id"]).reset_index(drop=True)
    ext = pd.DataFrame(external).sort_values("sample_id").reset_index(drop=True)
    audit = {"seed": seed, "min_chars": min_chars, "max_chars": max_chars,
             "english_confidence_min": 0.99, "ascii_letter_fraction_min": 0.98,
             "near_duplicate_method": "48-hash LSH plus >=0.85 Jaccard of word 4-shingles on human originals",
             "raw_files": manifest, "filter_counts": dict(sorted(counts.items())),
             "eligible_story_groups": {source: {label: len(items) for label, items in by_label.items()}
                                       for source, by_label in eligible.items()},
             "selected_groups_per_veracity": n,
             "primary_rows": len(main), "primary_story_groups": main.group_id.nunique(),
             "primary_class_counts": main.class_name.value_counts().sort_index().to_dict(),
             "split_class_counts": pd.crosstab(main.split, main.class_name).to_dict(orient="index"),
             "external_rows": len(ext), "external_class_counts": ext.class_name.value_counts().sort_index().to_dict(),
             "length_summary": {name: {column: {"min": int(part[column].min()),
                                                   "median": float(part[column].median()),
                                                   "max": int(part[column].max())}
                                        for column in ["char_count", "word_count"]}
                                for name, part in main.groupby("class_name")},
             "test_used_for_selection": False,
             "label_origin": "Inherited upstream benchmark labels; no new claim-level factual annotation."}
    assert main.groupby("group_id").split.nunique().max() == 1
    assert main.text_sha256.is_unique and ext.text_sha256.is_unique
    assert not set(main.group_id) & set(ext.group_id)
    assert not set(main.text_sha256) & set(ext.text_sha256)
    assert main.groupby(["split", "class_name"]).size().groupby(level=0).nunique().max() == 1
    return main, ext, audit, pd.DataFrame(exclusions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main_df, external_df, audit, exclusions = construct(args.raw_dir, seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = args.output_dir.parent / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    main_df.to_csv(args.output_dir / "benchmark.csv", index=False)
    for split in ["train", "validation", "test"]:
        main_df[main_df.split == split].to_csv(args.output_dir / f"{split}.csv", index=False)
    external_df.to_csv(args.output_dir / "external_test.csv", index=False)
    exclusions.to_csv(reports / "text_exclusions.csv", index=False)
    (reports / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({k: audit[k] for k in ["primary_rows", "primary_story_groups", "split_class_counts",
                                           "external_rows", "external_class_counts"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
