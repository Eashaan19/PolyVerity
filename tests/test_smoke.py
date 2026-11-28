"""Fast CPU unit & stub-mode smoke tests for PolyVerity (unittest & pytest compatible)."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402


def _load_module(filename: str):
    path = PROJECT_ROOT / filename
    spec = importlib.util.spec_from_file_location(filename.replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TestPolyVeritySmoke(unittest.TestCase):
    def test_detect_lang_pure_and_mixed_scripts(self) -> None:
        self.assertEqual(config.detect_lang("Drinking hot water cures viral infections."), "en")
        self.assertEqual(config.detect_lang("WHO ने कहा है कि गर्म पानी पीने से कुछ नहीं होता।"), "hi")
        self.assertEqual(config.detect_lang("COVID-19 вакцина не содержит микрочипы."), "ru")
        self.assertEqual(config.detect_lang("UNHCR أعلنت منظمة الصحة العالمية البيان."), "ar")
        # Empty or digits-only defaults safely to 'en'
        self.assertEqual(config.detect_lang(""), "en")
        self.assertEqual(config.detect_lang("12345 !!!"), "en")
        # Below 15% non-Latin threshold stays 'en'
        mostly_en = "This is a long English paragraph about global statistics " + "अ"
        self.assertEqual(config.detect_lang(mostly_en), "en")

    def test_label_mappings_and_nli_pair_order(self) -> None:
        # All 7 X-FACT labels + UK/US variants + integer ClassLabels
        xfact_names = [
            "true",
            "mostly true",
            "partly true/misleading",
            "mostly false",
            "false",
            "complicated/hard to categorize",
            "other",
        ]
        expected = [0, 0, 2, 1, 1, 2, 2]
        for idx, (lbl_str, exp) in enumerate(zip(xfact_names, expected)):
            self.assertEqual(config.map_xfact_label(lbl_str), exp)
            self.assertEqual(config.map_xfact_label(idx, feature_names=xfact_names), exp)
        self.assertEqual(config.map_xfact_label("complicated/hard to categorise"), 2)

        # XNLI label swap: 0(entailment)->0, 1(neutral)->2, 2(contradiction)->1
        self.assertEqual(config.XNLI_LABEL_MAP[0], 0)
        self.assertEqual(config.XNLI_LABEL_MAP[1], 2)
        self.assertEqual(config.XNLI_LABEL_MAP[2], 1)

        # Directional NLI tokenizer pair order (claim first, evidence second)
        recorded: dict[str, object] = {}

        class DummyTokenizer:
            def __call__(self, first, second, truncation=None, max_length=None, padding=None):
                recorded["first"] = first
                recorded["second"] = second
                recorded["truncation"] = truncation
                recorded["max_length"] = max_length
                return {"input_ids": [[1, 2]]}

        out = config.tokenize_claim_evidence(DummyTokenizer(), ["Claim A"], ["Evidence B"])
        self.assertEqual(recorded["first"], ["Claim A"])
        self.assertEqual(recorded["second"], ["Evidence B"])
        self.assertEqual(recorded["truncation"], "only_second")
        self.assertEqual(recorded["max_length"], config.MAX_VERIFIER_LEN)
        self.assertIn("input_ids", out)

    def test_unified_schema_validation_and_leakage_checks(self) -> None:
        valid_df = pd.DataFrame(
            [
                {
                    "id": "xnli_train_000001_en",
                    "group_id": "xnli_train_000001",
                    "lang": "en",
                    "claim": "A dog runs in a park.",
                    "evidence": "A brown dog is sprinting across green grass.",
                    "label": 0,
                    "source": "xnli",
                    "split": "train",
                }
            ]
        )
        config.validate_unified_df(valid_df, name="valid")

        # Missing column
        with self.assertRaises(ValueError):
            config.validate_unified_df(valid_df.drop(columns=["evidence"]), name="missing_col")

        # Empty claim
        bad_claim = valid_df.copy()
        bad_claim.loc[0, "claim"] = "   "
        with self.assertRaises(ValueError):
            config.validate_unified_df(bad_claim, name="empty_claim")

        # Invalid label
        bad_label = valid_df.copy()
        bad_label.loc[0, "label"] = 3
        with self.assertRaises(ValueError):
            config.validate_unified_df(bad_label, name="bad_label")

        # Split leakage detection
        val_df = valid_df.copy()
        val_df["split"] = "val"
        test_df = valid_df.copy()
        test_df["group_id"] = "xnli_test_000009"
        test_df["split"] = "test"
        with self.assertRaises(AssertionError):
            config.assert_no_split_leakage(valid_df, val_df, test_df)

    def test_calibration_ece_and_abstention_math(self) -> None:
        rng = np.random.default_rng(config.SEED)
        n = 400
        labels = rng.integers(0, 3, size=n)
        # Construct deliberately overconfident logits (scaled up by 4.0 with occasional wrong peaks)
        logits = np.full((n, 3), -2.5, dtype=np.float64)
        for i, y in enumerate(labels):
            if i % 4 == 0:
                wrong = (y + 1) % 3
                logits[i, wrong] = 4.5
            else:
                logits[i, y] = 4.5 + rng.normal(0.0, 0.5)

        probs_before = config.softmax_np(logits, temperature=1.0)
        ece_before, bins_b = config.compute_ece(probs_before, labels, n_bins=15)
        nll_before = config.compute_nll(logits, labels, temperature=1.0)
        self.assertEqual(len(bins_b), 15)
        self.assertGreaterEqual(ece_before, 0.0)
        self.assertLessEqual(ece_before, 1.0)

        temp_t = config.fit_temperature_lbfgs(logits, labels)
        self.assertGreater(temp_t, 1.0)
        probs_after = config.softmax_np(logits, temperature=temp_t)
        ece_after, _ = config.compute_ece(probs_after, labels, n_bins=15)
        nll_after = config.compute_nll(logits, labels, temperature=temp_t)
        self.assertLess(nll_after, nll_before)
        self.assertLess(ece_after, ece_before)

        thresh_res = config.select_abstention_threshold(probs_after, labels, target_precision=0.80)
        self.assertIn("threshold", thresh_res)
        verdict_low, _, _ = config.apply_abstention(np.array([0.40, 0.35, 0.25]), threshold=0.70)
        self.assertEqual(verdict_low, config.ABSTAIN_LABEL)

    def test_ensure_dirs_and_stub_demo_engine(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = config.ensure_dirs(tmpdir)
            for key in ("data_dir", "query_cache_dir", "baselines_dir", "retrieved_dir", "checkpoints_dir", "translations_dir", "results_dir"):
                self.assertTrue(paths[key].is_dir(), f"Expected directory created: {paths[key]}")

            demo_mod = _load_module("05_gradio_demo.py")
            # Live mode must refuse to return mock outputs when artifacts are absent
            with self.assertRaises(FileNotFoundError):
                demo_mod.LivePolyVerityEngine(paths=paths)

            stub = demo_mod.StubPolyVerityEngine()
            demo_mod.run_self_test(stub)
            res = stub.fact_check("WHO ने कहा गर्म पानी पीने से COVID ठीक होता है", threshold=0.95)
            self.assertEqual(res["detected_lang"], "hi")
            self.assertEqual(res["verdict"], config.ABSTAIN_LABEL)


if __name__ == "__main__":
    unittest.main()
