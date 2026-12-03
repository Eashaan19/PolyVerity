"""Fast CPU unit & stub-mode smoke tests for PolyVerity (unittest & pytest compatible)."""

from __future__ import annotations

import importlib.util
import py_compile
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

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

    def test_xfact_dynamic_discovery_and_empty_val_fallback(self) -> None:
        setup_mod = _load_module("01_setup_and_data.py")

        # 1) Empty DataFrame constructed with UNIFIED_COLUMNS keeps exact 8-column schema
        empty_df = pd.DataFrame([], columns=config.UNIFIED_COLUMNS)
        self.assertEqual(list(empty_df.columns), config.UNIFIED_COLUMNS)

        label_names = [
            "true",
            "mostly true",
            "partly true/misleading",
            "mostly false",
            "false",
            "complicated/hard to categorize",
            "other",
        ]

        def _make_raw_rows(lang: str, n: int, split_tag: str, use_int_labels: bool = True) -> pd.DataFrame:
            rows = []
            for i in range(n):
                lbl = (i % 7) if use_int_labels else label_names[i % 7]
                rows.append(
                    {
                        "language": lang,
                        "claim": f"Claim {split_tag} {lang} #{i}",
                        "evidence_1": f"Evidence {split_tag} {lang} #{i}",
                        "label": lbl,
                    }
                )
            return pd.DataFrame(rows)

        def _run_mocked(repo_files: list[str], parquet_tables: dict[str, pd.DataFrame], use_int_labels: bool = True):
            class FakeHfApi:
                def list_repo_files(self, repo_id: str, repo_type: str = "dataset", revision: str | None = None):
                    assert repo_id == setup_mod.XFACT_REPO_ID
                    assert repo_type == "dataset"
                    assert revision == setup_mod.XFACT_PARQUET_REVISION
                    return repo_files

            def fake_hf_hub_download(repo_id: str, filename: str, repo_type: str = "dataset", revision: str | None = None):
                return filename

            fake_hf = types.SimpleNamespace(HfApi=FakeHfApi, hf_hub_download=fake_hf_hub_download)
            lbl_meta = label_names if use_int_labels else None

            with (
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}),
                mock.patch.object(setup_mod, "_extract_parquet_label_names", return_value=lbl_meta),
                mock.patch.object(pd, "read_parquet", side_effect=lambda p: parquet_tables[str(p)].copy()),
            ):
                return setup_mod.load_and_process_xfact()

        # 2) Primary all_languages/<split>/*.parquet discovery (including dev + test_in_domain + ood + zeroshot)
        tables_primary = {
            "all_languages/train/0000.parquet": pd.concat(
                [_make_raw_rows("hi", 10, "tr"), _make_raw_rows("ar", 10, "tr")], ignore_index=True
            ),
            "all_languages/dev/0000.parquet": pd.concat(
                [_make_raw_rows("hi", 3, "dev"), _make_raw_rows("ar", 3, "dev")], ignore_index=True
            ),
            "all_languages/test_in_domain/0000.parquet": _make_raw_rows("hi", 4, "tid"),
            "all_languages/ood/0000.parquet": _make_raw_rows("ar", 4, "ood"),
            "all_languages/zeroshot/0000.parquet": _make_raw_rows("ru", 5, "zs"),
        }
        xf_tr, xf_va, xf_te, meta, _ = _run_mocked(list(tables_primary.keys()), tables_primary)
        self.assertEqual(len(xf_tr), 20)
        self.assertEqual(len(xf_va), 6)
        self.assertEqual(len(xf_te), 13)
        self.assertEqual(meta["xfact_eval_only_langs"], ["ru"])
        self.assertFalse(meta["xfact_val_stratified_from_train"])
        self.assertNotIn("ru", set(xf_tr["lang"]))
        self.assertNotIn("ru", set(xf_va["lang"]))

        # 3) Per-language <lang>/<split>/*.parquet fallback when all_languages/ is absent
        tables_per_lang = {
            "hi/train/0000.parquet": _make_raw_rows("hi", 6, "tr").drop(columns=["language"]),
            "ar/train/0000.parquet": _make_raw_rows("ar", 6, "tr").drop(columns=["language"]),
            "hi/validation/0000.parquet": _make_raw_rows("hi", 2, "val").drop(columns=["language"]),
            "ru/zeroshot/0000.parquet": _make_raw_rows("ru", 3, "zs").drop(columns=["language"]),
        }
        xf_tr2, xf_va2, xf_te2, meta2, _ = _run_mocked(list(tables_per_lang.keys()), tables_per_lang)
        self.assertEqual(len(xf_tr2), 12)
        self.assertEqual(len(xf_va2), 2)
        self.assertEqual(len(xf_te2), 3)
        self.assertFalse(meta2["xfact_val_stratified_from_train"])

        # 4) Missing dev/validation triggers stratified 10% xfact_val fallback with zero leakage
        tables_no_dev = {
            "all_languages/train/0000.parquet": pd.concat(
                [_make_raw_rows("hi", 20, "tr"), _make_raw_rows("ar", 20, "tr")], ignore_index=True
            ),
            "all_languages/test/0000.parquet": _make_raw_rows("hi", 5, "te"),
            "all_languages/zeroshot/0000.parquet": _make_raw_rows("ru", 5, "zs"),
        }
        xf_tr3, xf_va3, xf_te3, meta3, _ = _run_mocked(list(tables_no_dev.keys()), tables_no_dev)
        self.assertTrue(meta3["xfact_val_stratified_from_train"])
        self.assertGreater(len(xf_va3), 0)
        self.assertEqual(len(xf_tr3) + len(xf_va3), 40)
        self.assertEqual(list(xf_va3.columns), config.UNIFIED_COLUMNS)
        self.assertTrue((xf_va3["split"] == "val").all())
        config.validate_unified_df(xf_tr3, name="xf_tr3")
        config.validate_unified_df(xf_va3, name="xf_va3")
        config.validate_unified_df(xf_te3, name="xf_te3")
        config.assert_no_split_leakage(xf_tr3, xf_va3, xf_te3)

    def test_verifier_trainer_no_label_mutation_and_v5_args(self) -> None:
        src = (PROJECT_ROOT / "03_train_verifier.py").read_text(encoding="utf-8")
        self.assertNotIn("inputs.pop(", src)
        self.assertNotIn("warmup_ratio", src)
        self.assertIn("warmup_steps", src)
        self.assertIn("torch.float32", src)
        self.assertIn("AutoModelForSequenceClassification.from_pretrained", src)

        for fname in (
            "config.py",
            "01_setup_and_data.py",
            "02_retrieval_and_baselines.py",
            "03_train_verifier.py",
            "04_evaluate_and_stress_test.py",
            "05_gradio_demo.py",
            "06_evidence_ablation.py",
            "07_upgrade_pipeline_v2.py",
            "08_upgrade_pipeline_v3.py",
            "09_upgrade_pipeline_v4.py",
        ):
            py_compile.compile(str(PROJECT_ROOT / fname), doraise=True)

    def test_fast_bm25_matches_okapi_exact_scores(self) -> None:
        import math

        docs = [
            ["who", "confirmed", "water", "does", "not", "cure", "covid"],
            ["गर्म", "पानी", "पीने", "से", "वायरस", "खत्म", "नहीं", "होता"],
            ["вакцина", "не", "содержит", "микрочипы", "covid"],
            ["covid", "vaccine", "microchips", "claim", "refuted"],
            ["water", "water", "climate", "record", "warmest"],
            ["common", "word", "appears", "everywhere"],
        ]

        class DummyBM25:
            def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25) -> None:
                self.k1 = k1
                self.b = b
                self.corpus_size = len(corpus_tokens)
                self.doc_len = [len(d) for d in corpus_tokens]
                self.avgdl = sum(self.doc_len) / self.corpus_size
                self.doc_freqs: list[dict[str, int]] = []
                nd: dict[str, int] = {}
                for doc in corpus_tokens:
                    freqs: dict[str, int] = {}
                    for tok in doc:
                        freqs[tok] = freqs.get(tok, 0) + 1
                    self.doc_freqs.append(freqs)
                    for tok in freqs:
                        nd[tok] = nd.get(tok, 0) + 1
                idf_sum = 0.0
                negative_idfs = []
                self.idf: dict[str, float] = {}
                for tok, freq in nd.items():
                    val = math.log(self.corpus_size - freq + 0.5) - math.log(freq + 0.5)
                    self.idf[tok] = val
                    idf_sum += val
                    if val < 0:
                        negative_idfs.append(tok)
                avg_idf = idf_sum / len(self.idf)
                eps = epsilon * avg_idf
                for tok in negative_idfs:
                    self.idf[tok] = eps

            def get_scores(self, query: list[str]) -> np.ndarray:
                scores = np.zeros(self.corpus_size, dtype=np.float64)
                doc_len = np.asarray(self.doc_len, dtype=np.float64)
                for q in query:
                    q_freq = np.asarray([df.get(q, 0) for df in self.doc_freqs], dtype=np.float64)
                    idf = self.idf.get(q)
                    if idf is not None:
                        scores += idf * (
                            q_freq * (self.k1 + 1.0)
                            / (q_freq + self.k1 * (1.0 - self.b + self.b * doc_len / self.avgdl))
                        )
                return scores

        dummy = DummyBM25(docs)
        scorer = config.FastBM25Scorer(dummy)
        queries = [
            ["water", "water", "vaccine"],
            ["गर्म", "पानी", "oov_token"],
            ["unknown_only_token"],
            ["вакцина", "микрочипы"],
        ]
        ref_scores = np.vstack([dummy.get_scores(q) for q in queries])
        fast_scores = scorer.score_batch(queries)
        self.assertTrue(np.allclose(fast_scores, ref_scores, atol=1e-5))

        topk = scorer.topk_indices(queries, k=3, chunk_size=2)
        self.assertEqual(len(topk), len(queries))
        for row_idx, preds in enumerate(topk):
            sorted_ref = np.sort(ref_scores[row_idx])[::-1][:3]
            self.assertTrue(np.allclose(ref_scores[row_idx, preds], sorted_ref, atol=1e-5))
            if len(np.unique(np.round(ref_scores[row_idx], 5))) >= 3:
                expected_top3 = np.argsort(-ref_scores[row_idx], kind="mergesort")[:3].tolist()
                self.assertEqual(preds, expected_top3)

    def test_curated_kb_dedup_and_relevance_gate(self) -> None:
        kb_entries = config.load_curated_kb()
        self.assertEqual(len(kb_entries), 160)
        lang_counts = {lg: 0 for lg in config.LANGS}
        seen_pairs: set[tuple[str, str]] = set()
        for entry in kb_entries:
            lang = entry["lang"]
            text = entry["text"]
            lang_counts[lang] += 1
            self.assertEqual(
                config.detect_lang(text),
                lang,
                f"detect_lang mismatch for {entry['kb_id']}: {text}",
            )
            pair = (lang, config.normalize_text(text))
            self.assertNotIn(pair, seen_pairs, f"Duplicate KB passage: {pair}")
            seen_pairs.add(pair)
        self.assertEqual(lang_counts, {"en": 40, "hi": 40, "ar": 40, "ru": 40})

        # Synthetic FAISS index testing textual Jaccard dedup, cross-lingual vector dedup, and 0.60 gate
        class DummyFaissIndex:
            def __init__(self, vecs: np.ndarray) -> None:
                self.vecs = vecs

            def reconstruct(self, idx: int) -> np.ndarray:
                return self.vecs[idx]

        corpus_ids = ["d0", "d1", "d2", "d3", "d4"]
        doc_text_map = {
            "d0": "Jul 1, 2020 — NASA confirms the Great Wall of China is not visible from the Moon with the naked eye.",
            "d1": "21 de mar. de 2020 — NASA confirms the Great Wall of China is not visible from the Moon with the naked eye.",
            "d2": "Translation of Great Wall statement in another script.",
            "d3": "Миф о том, что Великая Китайская стена видна с Луны невооружённым глазом, опровергнут космонавтами.",
            "d4": "Unrelated low similarity passage.",
        }
        doc_lang_map = {"d0": "en", "d1": "en", "d2": "ar", "d3": "ru", "d4": "en"}
        vecs = np.array(
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.98, 0.20, 0.0],  # cosine with d0 ~ 0.98 >= 0.88 -> cross-lingual dup
                [0.75, 0.66, 0.0],  # cosine with d0 = 0.75 < 0.88 -> kept!
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        dummy_idx = DummyFaissIndex(vecs)

        selected, best_sc = config.select_diverse_evidences(
            scores_1d=[0.88, 0.87, 0.85, 0.80, 0.45],
            idxs_1d=[0, 1, 2, 3, 4],
            corpus_ids=corpus_ids,
            doc_text_map=doc_text_map,
            doc_lang_map=doc_lang_map,
            faiss_index=dummy_idx,
            min_score=0.60,
            top_k=3,
        )
        self.assertAlmostEqual(best_sc, 0.88, places=5)
        self.assertEqual([s["doc_id"] for s in selected], ["d0", "d3"])

        # Below 0.60 threshold -> empty selected list
        low_sel, low_best = config.select_diverse_evidences(
            scores_1d=[0.58, 0.51],
            idxs_1d=[0, 3],
            corpus_ids=corpus_ids,
            doc_text_map=doc_text_map,
            doc_lang_map=doc_lang_map,
            faiss_index=dummy_idx,
            min_score=0.60,
            top_k=3,
        )
        self.assertEqual(low_sel, [])
        self.assertAlmostEqual(low_best, 0.58, places=5)

        # Stub engine verifies Great Wall -> Refutes and Out-of-Scope -> No Relevant Evidence Found
        demo_mod = _load_module("05_gradio_demo.py")
        stub = demo_mod.StubPolyVerityEngine()
        gw = stub.fact_check("The Great Wall of China is visible from the Moon.")
        self.assertEqual(gw["verdict"], "Refutes")
        self.assertFalse(gw["no_relevant_evidence"])
        self.assertGreaterEqual(len(gw["evidences"]), 1)

        oos = stub.fact_check("The purple penguins of Kepler-442b won three chess championships.")
        self.assertEqual(oos["verdict"], config.NO_EVIDENCE_LABEL)
        self.assertTrue(oos["no_relevant_evidence"])
        self.assertEqual(oos["evidences"], [])

    def test_v2_rrf_per_lang_calibration_and_pooling(self) -> None:
        # 1) Reciprocal Rank Fusion promotes dual-hit consensus candidates
        fused = config.reciprocal_rank_fusion([10, 20, 30], [20, 40, 10], rrf_k=60, top_k=4)
        self.assertEqual(set(fused), {10, 20, 30, 40})
        self.assertIn(fused[0], (10, 20))

        # 2) Per-language temperature scaling improves both NLL and ECE across all 4 languages
        rng = np.random.default_rng(config.SEED + 7)
        langs = ["en"] * 80 + ["hi"] * 80 + ["ar"] * 80 + ["ru"] * 80
        labels = rng.integers(0, 3, size=len(langs))
        scale_map = {"en": 2.5, "hi": 4.0, "ar": 3.5, "ru": 5.0}
        logits = np.full((len(langs), 3), -1.5, dtype=np.float64)
        for i, (lg, y) in enumerate(zip(langs, labels)):
            sc = scale_map[lg]
            if i % 4 == 0:
                logits[i, (y + 1) % 3] = sc
            else:
                logits[i, y] = sc + rng.normal(0.0, 0.3)

        probs_raw = config.softmax_np(logits, 1.0)
        ece_raw, _ = config.compute_ece(probs_raw, labels, n_bins=15)
        temps = config.fit_per_language_temperatures(logits, labels, langs, min_lang_samples=30)
        for lg in config.LANGS:
            self.assertIn(lg, temps)
            self.assertGreater(temps[lg], 1.0)
        probs_cal = config.apply_per_language_temperature(logits, langs, temps)
        ece_cal, _ = config.compute_ece(probs_cal, labels, n_bins=15)
        self.assertLess(ece_cal, ece_raw)

        # 3) Weighted passage pooling prioritizes high-reranker passage and ignores NaN slots
        p_probs = np.array(
            [
                [[0.90, 0.05, 0.05], [0.10, 0.80, 0.10], [np.nan, np.nan, np.nan]],
                [[0.10, 0.80, 0.10], [0.85, 0.10, 0.05], [0.20, 0.20, 0.60]],
            ],
            dtype=np.float64,
        )
        p_scores = np.array([[0.95, 0.20, np.nan], [0.15, 0.92, 0.10]], dtype=np.float64)
        pooled = config.weighted_passage_pooling(p_probs, p_scores, alpha=4.0)
        self.assertEqual(pooled.shape, (2, 3))
        self.assertTrue(np.allclose(pooled.sum(axis=1), 1.0, atol=1e-6))
        self.assertEqual(int(pooled[0].argmax()), 0)
        self.assertEqual(int(pooled[1].argmax()), 0)

        # 4) Updated Stub presets 3 (Arabic Oceans 71%) and 5 (Sirius) return Supports with cross-lingual evidence
        demo_mod = _load_module("05_gradio_demo.py")
        stub = demo_mod.StubPolyVerityEngine()
        ar_oceans = stub.fact_check(demo_mod.CURATED_DEMO_CLAIMS[2]["claim"])
        self.assertEqual(ar_oceans["detected_lang"], "ar")
        self.assertEqual(ar_oceans["verdict"], "Supports")
        self.assertFalse(ar_oceans["no_relevant_evidence"])

        sirius = stub.fact_check(demo_mod.CURATED_DEMO_CLAIMS[4]["claim"])
        self.assertEqual(sirius["detected_lang"], "en")
        self.assertEqual(sirius["verdict"], "Supports")
        self.assertFalse(sirius["no_relevant_evidence"])

        # 5) Verify PolyVerity_Master.ipynb parses cleanly as valid JSON with V2 cells
        import json as _json
        nb = _json.loads((PROJECT_ROOT / "PolyVerity_Master.ipynb").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(nb["cells"]), 14)
        all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("07_upgrade_pipeline_v2.py", all_src)
        self.assertIn("06_evidence_ablation.py", all_src)

    def test_mnli_head_swap_nli_order_and_decisive_top5(self) -> None:
        # 1) Verify [0, 2, 1] classifier head swap using model.config.label2id (weight + bias + config)
        class DummyTensor:
            def __init__(self, arr: np.ndarray) -> None:
                self.data = arr.copy()

            @property
            def shape(self):
                return self.data.shape

        class DummyHead:
            def __init__(self) -> None:
                self.weight = DummyTensor(
                    np.array(
                        [
                            [1.0, 2.0],  # 0: entailment
                            [3.0, 4.0],  # 1: neutral
                            [5.0, 6.0],  # 2: contradiction
                        ],
                        dtype=np.float32,
                    )
                )
                self.bias = DummyTensor(np.array([0.1, 0.2, 0.3], dtype=np.float32))

        dummy_model = types.SimpleNamespace(
            config=types.SimpleNamespace(
                label2id={"entailment": 0, "neutral": 1, "contradiction": 2},
                id2label={0: "entailment", 1: "neutral", 2: "contradiction"},
            ),
            classifier=DummyHead(),
        )
        swapped = config.permute_mnli_head_to_polyverity(dummy_model)
        # Expected PolyVerity order: 0=Supports (was 0), 1=Refutes (was 2), 2=NEI (was 1)
        self.assertTrue(np.allclose(swapped.classifier.weight.data[0], [1.0, 2.0]))
        self.assertTrue(np.allclose(swapped.classifier.weight.data[1], [5.0, 6.0]))
        self.assertTrue(np.allclose(swapped.classifier.weight.data[2], [3.0, 4.0]))
        self.assertTrue(np.allclose(swapped.classifier.bias.data, [0.1, 0.3, 0.2]))
        self.assertEqual(swapped.config.id2label, config.LABEL_ID2STR)
        self.assertEqual(swapped.config.label2id, config.LABEL_STR2ID)

        # Idempotent if called a second time
        swapped_again = config.permute_mnli_head_to_polyverity(swapped)
        self.assertTrue(np.allclose(swapped_again.classifier.bias.data, [0.1, 0.3, 0.2]))

        # 2) Verify tokenize_evidence_claim passes (evidence, claim) with truncation='only_first'
        rec: dict[str, object] = {}

        class DummyTok:
            def __call__(self, first, second, truncation=None, max_length=None, padding=None):
                rec["first"] = first
                rec["second"] = second
                rec["truncation"] = truncation
                return {"input_ids": [[1, 2, 3]]}

        config.tokenize_evidence_claim(DummyTok(), ["Claim X"], ["Evidence Y"])
        self.assertEqual(rec["first"], ["Evidence Y"])
        self.assertEqual(rec["second"], ["Claim X"])
        self.assertEqual(rec["truncation"], "only_first")

        # 3) Verify Decisive Top-5 rescues rank #3 gold evidence and falls back to NEI when below gamma
        p5 = np.array(
            [
                # Row 0: rank 1 & 2 are NEI retrieval misses, rank 3 is strong Refutes -> should rescue Refutes (1)!
                [
                    [0.05, 0.05, 0.90],
                    [0.08, 0.07, 0.85],
                    [0.04, 0.92, 0.04],
                    [0.10, 0.10, 0.80],
                    [np.nan, np.nan, np.nan],
                ],
                # Row 1: all 5 passages are weak/NEI -> should stay Not Enough Info (2)
                [
                    [0.20, 0.15, 0.65],
                    [0.18, 0.12, 0.70],
                    [0.10, 0.22, 0.68],
                    [0.15, 0.15, 0.70],
                    [0.12, 0.10, 0.78],
                ],
            ],
            dtype=np.float64,
        )
        s5 = np.array(
            [
                [0.82, 0.78, 0.75, 0.60, np.nan],
                [0.80, 0.74, 0.70, 0.65, 0.60],
            ],
            dtype=np.float64,
        )
        preds, probs = config.decisive_top5_aggregation(p5, s5, gamma=0.50)
        self.assertEqual(preds.tolist(), [1, 2])
        self.assertEqual(probs.argmax(axis=1).tolist(), [1, 2])
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-6))

    def test_v3_dedup_3way_rrf_and_asymmetric_decisive(self) -> None:
        # 1) 3-way RRF promotes candidates surfaced by dense + BM25 + Char-TFIDF
        fused, sc_map = config.reciprocal_rank_fusion_multi(
            [[10, 20, 30], [20, 40, 10], [20, 50, 30]],
            weights=[1.0, 0.55, 0.55],
            top_k=5,
        )
        self.assertEqual(fused[0], 20)
        self.assertEqual(len(fused), 5)
        self.assertGreater(sc_map[20], sc_map[10])

        # 2) Cross-lingual semantic deduplication removes 4-language parallel copies and frees Top-K slots
        vecs = np.array(
            [
                [1.0, 0.0, 0.0],    # 0: wrong premise (en)
                [0.98, 0.20, 0.0],  # 1: wrong premise (hi) cos~0.98 -> drop!
                [0.97, 0.24, 0.0],  # 2: wrong premise (ar) cos~0.97 -> drop!
                [0.96, 0.28, 0.0],  # 3: wrong premise (ru) cos~0.96 -> drop!
                [0.0, 1.0, 0.0],    # 4: distinct premise B (en) -> keep!
                [0.0, 0.0, 1.0],    # 5: distinct gold premise C -> keep!
            ],
            dtype=np.float32,
        )
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        deduped = config.deduplicate_candidate_indices([0, 1, 2, 3, 4, 5], vecs, top_k=3, dedup_cosine=0.88)
        self.assertEqual(deduped, [0, 4, 5])

        # dedup_cosine > 1.0 cleanly disables vector dedup for ablation
        no_dedup = config.deduplicate_candidate_indices([0, 1, 2, 3, 4, 5], vecs, top_k=3, dedup_cosine=1.01)
        self.assertEqual(no_dedup, [0, 1, 2])

        # 3) Asymmetric Stance-Dominant Decisive Top-K:
        #   - Row 0: lower-similarity Refutes passage (w=0.45, P_ref=0.52 > P_nei=0.38) rescued by beta=0.5, gamma_ref=0.30
        #   - Row 1: X-FACT NEI guard: high-similarity snippet (w=0.90) with P_ref=0.40 < P_nei=0.52 MUST stay NEI!
        #   - Row 2: Strong Supports at rank 6 (beyond top-5) rescued when max_k=8!
        p8 = np.full((3, 8, 3), np.nan, dtype=np.float64)
        s8 = np.full((3, 8), np.nan, dtype=np.float64)
        # Row 0
        p8[0, 0] = [0.10, 0.15, 0.75]; s8[0, 0] = 0.80
        p8[0, 1] = [0.10, 0.52, 0.38]; s8[0, 1] = 0.45  # u * 0.52 = sqrt(0.45)*0.52 = 0.349 >= 0.30
        # Row 1 (NEI override bug regression test)
        p8[1, 0] = [0.08, 0.40, 0.52]; s8[1, 0] = 0.90  # P_ref < P_nei -> blocked by nei_ratio=1.0!
        p8[1, 1] = [0.15, 0.25, 0.60]; s8[1, 1] = 0.85
        # Row 2 (Rank 6 Supports rescued by Top-8)
        for k in range(5):
            p8[2, k] = [0.10, 0.10, 0.80]; s8[2, k] = 0.75 - 0.03 * k
        p8[2, 5] = [0.86, 0.06, 0.08]; s8[2, 5] = 0.55

        preds, probs = config.asymmetric_decisive_topk_aggregation(
            p8, s8, gamma_sup=0.40, gamma_ref=0.30, beta=0.50, nei_ratio=1.0, max_k=8
        )
        self.assertEqual(preds.tolist(), [1, 2, 0])
        self.assertEqual(probs.argmax(axis=1).tolist(), [1, 2, 0])
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-6))

        # Verify max_k=5 misses rank-6 passage on Row 2 (falls back to NEI)
        preds_k5, _ = config.asymmetric_decisive_topk_aggregation(
            p8, s8, gamma_sup=0.40, gamma_ref=0.30, beta=0.50, nei_ratio=1.0, max_k=5
        )
        self.assertEqual(preds_k5.tolist(), [1, 2, 2])

        # Verify V3 notebook cell exists
        import json as _json
        nb = _json.loads((PROJECT_ROOT / "PolyVerity_Master.ipynb").read_text(encoding="utf-8"))
        all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("08_upgrade_pipeline_v3.py", all_src)

    def test_v4_conflict_free_batches_and_paths(self) -> None:
        # 1) Verify all V4 paths exist in config.get_paths()
        p = config.get_paths(PROJECT_ROOT)
        for key in (
            "bge_v4_dir",
            "mdeberta_v4_dir",
            "checkpoints_v4_dir",
            "faiss_index_v4",
            "reranked_v4_val",
            "reranked_v4_test",
            "temperature_v4_json",
            "threshold_v4_json",
        ):
            self.assertIn(key, p, f"Missing V4 path key: {key}")

        # 2) Verify build_conflict_free_batches with heavy XNLI-style group multiplicity
        group_keys: list[str] = []
        for g in range(40):
            group_keys.extend([f"g_{g:03d}"] * 4)
        for g in range(40, 50):
            group_keys.extend([f"g_{g:03d}"] * 12)  # exact 12x shared premise case!

        batch_size = 16
        batches1 = config.build_conflict_free_batches(group_keys, batch_size=batch_size, seed=config.SEED)
        batches2 = config.build_conflict_free_batches(group_keys, batch_size=batch_size, seed=config.SEED)
        self.assertEqual(batches1, batches2, "build_conflict_free_batches must be deterministic")

        seen_indices: list[int] = []
        for b in batches1:
            self.assertGreaterEqual(len(b), 2)
            self.assertLessEqual(len(b), batch_size)
            b_keys = [group_keys[idx] for idx in b]
            self.assertEqual(len(b_keys), len(set(b_keys)), f"Duplicate group key found in batch: {b_keys}")
            seen_indices.extend(b)

        self.assertEqual(len(seen_indices), len(set(seen_indices)), "Duplicate sample index across batches!")
        self.assertEqual(set(seen_indices), set(range(len(group_keys))))

        # 3) Verify 09_upgrade_pipeline_v4.py invariants & PolyVerity_Master.ipynb V4 cell
        v4_src = (PROJECT_ROOT / "09_upgrade_pipeline_v4.py").read_text(encoding="utf-8")
        self.assertNotIn("warmup_ratio", v4_src)
        self.assertIn("warmup_steps", v4_src)
        self.assertIn("permute_mnli_head_to_polyverity", v4_src)
        self.assertIn("0.85", v4_src)
        self.assertNotIn("mean(", v4_src.split("def _encode_cls_l2")[1].split("def _load_gold_sets")[0])

        import json as _json
        nb = _json.loads((PROJECT_ROOT / "PolyVerity_Master.ipynb").read_text(encoding="utf-8"))
        all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("09_upgrade_pipeline_v4.py", all_src)

    def test_v4_demo_engine_and_frontend_contract(self) -> None:
        self.assertTrue(hasattr(config, "DenseBGEV4Encoder"))
        demo_mod = _load_module("05_gradio_demo.py")

        # 1) Stub engine runs on V4 contract, populates all 6 curated claims, and exposes raw -> calibrated fields
        stub = demo_mod.StubPolyVerityEngine()
        self.assertEqual(stub.verifier_version, "v4-stub")
        self.assertIn("V4", stub.model_badge)
        self.assertEqual(len(stub.demo_cache["tab1"]), len(demo_mod.CURATED_DEMO_CLAIMS))
        demo_mod.run_self_test(stub)

        hindi_res = stub.fact_check(demo_mod.CURATED_DEMO_CLAIMS[0]["claim"])
        self.assertIn("raw_probabilities", hindi_res)
        self.assertIn("temperature", hindi_res)
        self.assertEqual(hindi_res["verifier_version"], "v4-stub")

        # 2) require_v4=True refuses to silently fall back to V1/V2 when V4 checkpoints are absent
        with tempfile.TemporaryDirectory() as tmp:
            tmp_paths = config.get_paths(tmp)
            with self.assertRaises(FileNotFoundError) as ctx:
                demo_mod.LivePolyVerityEngine(paths=tmp_paths, use_cache=False, require_v4=True)
            self.assertIn("V4", str(ctx.exception))

        # 3) Verify 05_gradio_demo.py wires V4 retriever/index/verifier & Purple Penguins gate chip
        demo_src = (PROJECT_ROOT / "05_gradio_demo.py").read_text(encoding="utf-8")
        for token in (
            "faiss_index_v4",
            "bge_v4_dir",
            "mdeberta_v4_dir",
            "DenseBGEV4Encoder",
            "asymmetric_decisive_topk_aggregation",
            "CURATED_DEMO_CLAIMS[5]",
        ):
            self.assertIn(token, demo_src)

        import json as _json
        nb = _json.loads((PROJECT_ROOT / "PolyVerity_Master.ipynb").read_text(encoding="utf-8"))
        cell21_src = "".join(nb["cells"][21].get("source", []))
        self.assertIn("require_v4=True", cell21_src)


if __name__ == "__main__":
    unittest.main()
