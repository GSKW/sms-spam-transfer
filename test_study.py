"""Проверки очистки, разбиения и опубликованных контрольных чисел."""

import csv
import json
import unittest

from datasets import RESULTS, clean, template
from study import folds


class CleaningTests(unittest.TestCase):
    def test_duplicates_conflicts_and_common_templates(self):
        rows = [("Good  DAY", "ham"), ("good day", "ham"),
                ("Hi", "spam"), ("HI", "ham"), ("Room 123", "ham")]
        items, audit = clean(rows, {template("room 7")})
        self.assertEqual(items, [("good day", 0)])
        self.assertEqual(audit["distinct"], 3)
        self.assertEqual(audit["unambiguous"], 2)

    def test_groups_never_leak(self):
        data = [(f"{word} {i}", k % 2)
                for k, word in enumerate("abcdefghijklmnopqrst") for i in range(4)]
        parts = folds(data)
        self.assertEqual(sorted(sum(parts, [])), sorted(data))
        seen = set()
        for part in parts:
            groups = {template(text) for text, _ in part}
            self.assertTrue(seen.isdisjoint(groups))
            seen.update(groups)


class ResultsTests(unittest.TestCase):
    def test_published_results(self):
        with (RESULTS / "metrics.csv").open(encoding="utf-8") as file:
            table = {(r["scenario"], r["model"]): r for r in csv.DictReader(file)}
        expected = {"uci": (32, 44), "transfer": (470, 592), "local_20": (287, 339),
                    "fixed_tfidf_20": (306, 350), "other_users": (386, 457)}
        for stage, counts in expected.items():
            row = table[stage, "logreg"]
            self.assertEqual((int(row["fp"]), int(row["fn"])), counts)
        for (stage, model), row in table.items():
            tn, fp, fn, tp = [int(row[k]) for k in ("tn", "fp", "fn", "tp")]
            self.assertEqual(tn+fp+fn+tp, 5159 if stage == "uci" else 3081)
            self.assertAlmostEqual(2*tp / (2*tp+fp+fn), float(row["f1"]), places=7)

    def test_thresholds(self):
        with (RESULTS / "thresholds.csv").open(encoding="utf-8") as file:
            table = list(csv.DictReader(file))
        self.assertEqual([float(r["threshold"]) for r in table], [i/10 for i in range(1, 10)])
        fp = [int(r["fp"]) for r in table]
        fn = [int(r["fn"]) for r in table]
        self.assertEqual(fp, sorted(fp, reverse=True))
        self.assertEqual(fn, sorted(fn))
        self.assertEqual((fp[4], fn[4]), (470, 592))
        self.assertEqual((fp[4] - fp[5], fn[5] - fn[4]), (73, 73))

    def test_length_totals(self):
        with (RESULTS / "length.csv").open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        for source, expected in (("UCI", (4485, 32, 44, 598)), ("ExAIS", (1216, 470, 592, 803))):
            parts = [r for r in rows if r["dataset"] == source]
            self.assertEqual({r["length"] for r in parts}, {"under_100", "100_plus"})
            self.assertEqual(tuple(sum(int(r[k]) for r in parts) for k in ("tn", "fp", "fn", "tp")),
                             expected)

    def test_word_errors_after_training(self):
        with (RESULTS / "word_errors.csv").open(encoding="utf-8") as file:
            table = {(r["scenario"], r["word"]): r for r in csv.DictReader(file)}
        for stage, expected in (("transfer", 63), ("fixed_tfidf_20", 3), ("local_20", 3)):
            cash = table[stage, "cash"]
            self.assertEqual((int(cash["ham"]), int(cash["fp"])), (73, expected))
        for (_, word), r in table.items():
            base = table["transfer", word]
            self.assertEqual((r["ham"], r["spam"]), (base["ham"], base["spam"]))

    def test_words_and_controls(self):
        with (RESULTS / "words.csv").open(encoding="utf-8") as file:
            words = {(r["dataset"], r["word"]): r for r in csv.DictReader(file)}
        self.assertEqual(int(words["UCI", "cash"]["spam"]), 54)
        self.assertEqual(int(words["ExAIS", "cash"]["spam"]), 6)
        self.assertEqual(int(words["ExAIS", "cash"]["fp"]), 63)
        audit = json.loads((RESULTS / "audit.json").read_text(encoding="utf-8"))
        self.assertEqual(audit["ablation"]["cash"]["fp"], 413)
        self.assertEqual(audit["ablation"]["cash"]["fn"], 592)
        self.assertGreater(audit["f1_if_only_prevalence_changed"], .95)


if __name__ == "__main__":
    unittest.main()
