import sys
import os
from pathlib import Path
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("MISINFO_DATA_ROOT", ROOT / "data"))
sys.path.insert(0, str(ROOT / "scripts"))
from build_dataset import CLASS_MAP, clean_text, english_check


class CleaningTests(unittest.TestCase):
    def test_preserve_negation_numbers_and_hyphenated_content(self):
        text = "The trial did not show an effect in 2020-2021. COVID-19 cases fell by 10%."
        self.assertEqual(clean_text(text), text)

    def test_remove_markup_and_url_but_keep_article(self):
        text = "<p>The study &amp; report agree.</p>\nSubscribe to our newsletter\nhttps://example.com"
        self.assertEqual(clean_text(text), "The study & report agree.")

    def test_language_is_not_merely_latin_alphabet(self):
        self.assertTrue(english_check("This English news article discusses a public health study and its results. " * 12)[0])
        self.assertFalse(english_check("Les chercheurs ont publié une nouvelle étude sur la santé publique et les résultats. " * 12)[0])
        self.assertFalse(english_check("这是一个中文新闻文章。" * 30)[0])


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = pd.read_csv(DATA / "benchmark.csv", dtype={"veracity": str})
        cls.external = pd.read_csv(DATA / "external_test.csv", dtype={"veracity": str})

    def test_unique_examples_and_no_exact_text_duplicates(self):
        both = pd.concat([self.main, self.external])
        self.assertTrue(both.sample_id.is_unique)
        self.assertTrue(both.text_sha256.is_unique)

    def test_related_versions_never_cross_splits(self):
        both = pd.concat([self.main, self.external])
        self.assertEqual(both.groupby("group_id").split.nunique().max(), 1)

    def test_every_story_has_one_human_and_one_ai_version(self):
        both = pd.concat([self.main, self.external])
        self.assertTrue(both.groupby("group_id").size().eq(2).all())
        self.assertTrue(both.groupby("group_id").authorship.nunique().eq(2).all())
        self.assertTrue(both.groupby("group_id").veracity.nunique().eq(1).all())

    def test_exact_class_balance_within_primary_splits(self):
        table = pd.crosstab(self.main.split, self.main.class_name)
        self.assertEqual(len(table.columns), 4)
        self.assertTrue(table.nunique(axis=1).eq(1).all())

    def test_labels_are_consistent(self):
        for _, row in pd.concat([self.main, self.external]).iterrows():
            label, name, author, veracity, misinformation = CLASS_MAP[row.source_class]
            self.assertEqual((row.class_label, row.class_name, row.authorship, row.veracity, row.misinformation_label),
                             (label, name, author, veracity, misinformation))

    def test_english_and_length_constraints(self):
        both = pd.concat([self.main, self.external])
        self.assertTrue(both.language.eq("en").all())
        self.assertTrue(both.language_confidence.ge(.99).all())
        self.assertTrue(both.char_count.between(750, 5000).all())
        self.assertTrue(both.word_count.ge(100).all())
        self.assertTrue(both.char_count.eq(both.text.str.len()).all())

    def test_primary_and_external_domains(self):
        self.assertEqual(set(self.main.source_dataset), {"gossipcop"})
        self.assertEqual(set(self.external.source_dataset), {"politifact"})
        self.assertFalse(set(self.main.group_id) & set(self.external.group_id))

    def test_split_files_match_master(self):
        for split in ["train", "validation", "test"]:
            actual = pd.read_csv(DATA / f"{split}.csv")
            self.assertEqual(set(actual.sample_id), set(self.main[self.main.split == split].sample_id))


if __name__ == "__main__":
    unittest.main()
