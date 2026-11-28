"""05_gradio_demo.py — Two-Tab PolyVerity Gradio Demo (--stub CPU mode, --build-cache, and live Colab)."""

from __future__ import annotations

import argparse
import html
import importlib
import pickle
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config as _pv_config

if not hasattr(_pv_config, "select_diverse_evidences"):
    importlib.reload(_pv_config)

from config import (
    ABSTAIN_LABEL,
    BGE_MODEL_NAME,
    LABEL_ID2STR,
    LANGS,
    LANG_NAMES,
    MAX_BGE_LEN,
    MAX_VERIFIER_LEN,
    MIN_EVIDENCE_SIMILARITY,
    NO_EVIDENCE_LABEL,
    NLLBTranslator,
    apply_abstention,
    detect_lang,
    ensure_dirs,
    get_torch_dtype,
    get_vram_gb,
    load_json,
    mount_drive_if_colab,
    normalize_text,
    save_json,
    select_diverse_evidences,
    softmax_np,
    sync_curated_kb_index,
    token_jaccard,
    tokenize_claim_evidence,
)

# 6 Curated Demo Claims (4-language scripts + space/medical facts + <0.60 relevance gate)
CURATED_DEMO_CLAIMS: list[dict[str, str]] = [
    {
        "title": "1. Mixed-Script Hindi Health Myth (WHO ने कहा...)",
        "claim": "WHO ने कहा है कि रोज़ सुबह गर्म पानी पीने से COVID-19 वायरस पूरी तरह खत्म हो जाता है।",
        "en_seed": "The World Health Organization stated that drinking hot water every morning completely cures COVID-19.",
    },
    {
        "title": "2. Russian Mixed-Script Vaccine Claim (COVID-19 вакцина)",
        "claim": "COVID-19 вакцина содержит микрочипы, которые отслеживают местоположение каждого человека.",
        "en_seed": "The COVID-19 vaccine contains microchips that track every person's location.",
    },
    {
        "title": "3. Arabic RTL Climate Consensus (WMO)",
        "claim": "أعلنت منظمة الأرصاد العالمية أن العقد الماضي كان الأكثر حرارة في التاريخ المسجل.",
        "en_seed": "The World Meteorological Organization announced that the past decade was the warmest on record.",
    },
    {
        "title": "4. Space Myth: Great Wall Visible from the Moon",
        "claim": "The Great Wall of China is clearly visible from the Moon with the naked eye.",
        "en_seed": "The Great Wall of China is clearly visible from the Moon with the naked eye.",
    },
    {
        "title": "5. Medical Consensus: Antibiotics vs. Viruses",
        "claim": "Antibiotics are effective against bacterial infections but do not cure viral illnesses like influenza or the common cold.",
        "en_seed": "Antibiotics are effective against bacterial infections but do not cure viral illnesses like influenza or the common cold.",
    },
    {
        "title": "6. Out-of-Scope Claim (< 0.60 Relevance Gate)",
        "claim": "The purple penguins of Kepler-442b won three intergalactic chess championships last Tuesday.",
        "en_seed": "The purple penguins of Kepler-442b won three intergalactic chess championships last Tuesday.",
    },
]

VERDICT_COLORS = {
    "Supports": "#1E8449",
    "Refutes": "#C0392B",
    "Not Enough Info": "#2471A3",
    ABSTAIN_LABEL: "#7D6608",
    NO_EVIDENCE_LABEL: "#6B7280",
}


def _build_no_evidence_result(
    mode: str,
    claim: str,
    lang: str,
    tau: float,
    min_ev: float,
    best_score: float,
    explanation: str,
) -> dict[str, Any]:
    return {
        "mode": mode,
        "claim": claim,
        "detected_lang": lang,
        "verdict": NO_EVIDENCE_LABEL,
        "raw_pred_label": "Not Enough Info",
        "confidence": 0.0,
        "threshold": tau,
        "min_evidence_score": min_ev,
        "best_evidence_score": float(best_score),
        "no_relevant_evidence": True,
        "probabilities": {"Supports": 0.0, "Refutes": 0.0, "Not Enough Info": 1.0},
        "evidences": [],
        "explanation": explanation,
    }


# ---------------------------------------------------------------------------
# Stub Engine (Strictly Isolated to --stub Mode Only)
# ---------------------------------------------------------------------------
class StubPolyVerityEngine:
    """Deterministic CPU stub engine for instant local UI layout & automated smoke tests."""

    mode = "stub"

    def __init__(
        self,
        default_threshold: float = 0.62,
        default_min_evidence_score: float = MIN_EVIDENCE_SIMILARITY,
    ) -> None:
        self.default_threshold = default_threshold
        self.default_min_evidence_score = default_min_evidence_score

    def fact_check(
        self,
        claim: str,
        threshold: float | None = None,
        min_evidence_score: float | None = None,
    ) -> dict[str, Any]:
        tau = float(self.default_threshold if threshold is None else threshold)
        min_ev = float(
            self.default_min_evidence_score if min_evidence_score is None else min_evidence_score
        )
        norm_claim = normalize_text(claim)
        lang = detect_lang(norm_claim)
        low = norm_claim.lower()

        if any(
            tok in low
            for tok in (
                "great wall",
                "महान दीवार",
                "سور الصين",
                "великая китайская стена",
                "microchip",
                "микрочип",
                "hot water",
                "गर्म पानी",
                "cures covid",
                "eliminated all bus",
            )
        ):
            probs = np.array([0.05, 0.90, 0.05], dtype=np.float64)
            if any(tok in low for tok in ("great wall", "महान दीवार", "سور الصين", "великая китайская стена")):
                evidences = [
                    {
                        "doc_id": "kb_great_wall_moon_en",
                        "lang": "en",
                        "score": 0.871,
                        "text": "NASA confirms the Great Wall of China is not visible from the Moon with the naked eye because its width of roughly five to ten meters falls far below human visual angular resolution from 384,000 kilometers away.",
                        "localized_text": "[Stub Localized] NASA confirms the Great Wall of China is not visible from the Moon with the naked eye.",
                    },
                    {
                        "doc_id": "kb_great_wall_moon_ru",
                        "lang": "ru",
                        "score": 0.814,
                        "text": "Миф о том, что Великая Китайская стена видна с Луны невооружённым глазом, возник ещё в XVIII веке и опровергнут космонавтами.",
                        "localized_text": "[Stub Localized] Astronauts debunked the myth that the Great Wall is visible from the Moon.",
                    },
                    {
                        "doc_id": "kb_great_wall_moon_hi",
                        "lang": "hi",
                        "score": 0.782,
                        "text": "चीन के पहले अंतरिक्ष यात्री यांग लिवेई ने पुष्टि की थी कि पृथ्वी की निचली कक्षा से भी नंगी आंखों से चीन की महान दीवार दिखाई नहीं देती।",
                        "localized_text": "[Stub Localized] Taikonaut Yang Liwei confirmed the Great Wall is not visible to the naked eye even from low Earth orbit.",
                    },
                ]
            else:
                evidences = [
                    {
                        "doc_id": "kb_covid_hot_water_en",
                        "lang": "en",
                        "score": 0.842,
                        "text": "The World Health Organization states that drinking hot water, tea, or warm lemon beverages does not cure COVID-19 or eliminate viral infections inside the human body.",
                        "localized_text": "[Stub Localized] Official public health guidance refutes the claim.",
                    },
                    {
                        "doc_id": "kb_covid_hot_water_hi",
                        "lang": "hi",
                        "score": 0.781,
                        "text": "चिकित्सा विशेषज्ञों के अनुसार गर्म पानी पीने से गले को केवल अस्थायी आराम मिलता है, लेकिन यह वायरस को नष्ट नहीं करता।",
                        "localized_text": "[Stub Localized] WHO confirms hot water does not cure viral infections.",
                    },
                    {
                        "doc_id": "kb_covid_vaccine_microchips_ru",
                        "lang": "ru",
                        "score": 0.735,
                        "text": "Медицинские регуляторы опровергли слухи о чипировании через вакцины от COVID-19.",
                        "localized_text": "[Stub Localized] Medical regulators debunked microchip rumors in vaccines.",
                    },
                ]
        elif any(
            tok in low
            for tok in (
                "warmest",
                "الأكثر حرارة",
                "antibiotic",
                "एंटीबायोटिक",
                "المضادات الحيوية",
                "антибиотики",
                "marathon",
                "cheered",
            )
        ):
            probs = np.array([0.91, 0.03, 0.06], dtype=np.float64)
            if any(tok in low for tok in ("antibiotic", "एंटीबायोटिक", "المضادات الحيوية", "антибиотики")):
                evidences = [
                    {
                        "doc_id": "kb_antibiotics_viruses_en",
                        "lang": "en",
                        "score": 0.889,
                        "text": "Antibiotics are designed solely to kill or inhibit bacteria and do not cure viral infections such as influenza, the common cold, or COVID-19.",
                        "localized_text": "[Stub Localized] Antibiotics target bacteria and do not cure viral illnesses.",
                    },
                    {
                        "doc_id": "kb_antibiotics_viruses_hi",
                        "lang": "hi",
                        "score": 0.824,
                        "text": "विषाणुओं में जीवाणुओं जैसी कोशिका भित्ति नहीं होती, इसलिए एंटीबायोटिक दवाएं वायरस के प्रजनन को रोकने में पूरी तरह निष्प्रभावी रहती हैं।",
                        "localized_text": "[Stub Localized] Viruses lack bacterial cell walls, making antibiotics ineffective against viral infections.",
                    },
                    {
                        "doc_id": "kb_antibiotics_viruses_ar",
                        "lang": "ar",
                        "score": 0.793,
                        "text": "تحذر منظمة الصحة العالمية من تناول المضادات الحيوية لعلاج نزلات البرد الفيروسية لأنها لا تفيد المريض.",
                        "localized_text": "[Stub Localized] WHO warns against using antibiotics for viral colds.",
                    },
                ]
            else:
                evidences = [
                    {
                        "doc_id": "kb_wmo_warmest_decade_en",
                        "lang": "en",
                        "score": 0.876,
                        "text": "The World Meteorological Organization confirmed that the past decade was the warmest ten-year period in the instrumental global temperature record since 1850.",
                        "localized_text": "[Stub Localized] WMO confirmed the past decade was the warmest on record.",
                    },
                    {
                        "doc_id": "kb_wmo_warmest_decade_ar",
                        "lang": "ar",
                        "score": 0.812,
                        "text": "سجلت تقارير المناخ الصادرة عن الأمم المتحدة ارتفاعاً متواصلاً في حرارة المحيطات وذوبان الأنهار الجليدية خلال العقد الأخير.",
                        "localized_text": "[Stub Localized] International climate reports confirm rising mean temperatures.",
                    },
                    {
                        "doc_id": "kb_wmo_warmest_decade_ru",
                        "lang": "ru",
                        "score": 0.764,
                        "text": "Международные метеорологические службы связывают рекордное потепление последнего десятилетия с антропогенными выбросами парниковых газов.",
                        "localized_text": "[Stub Localized] Meteorological services link the warmest decade to greenhouse gas emissions.",
                    },
                ]
        else:
            best_score = 0.412
            return _build_no_evidence_result(
                mode="stub",
                claim=norm_claim,
                lang=lang,
                tau=tau,
                min_ev=min_ev,
                best_score=best_score,
                explanation=(
                    f"[STUB MODE] Detected script language: {LANG_NAMES.get(lang, lang)} ({lang}). "
                    f"No relevant evidence found in the index (best cross-lingual match similarity={best_score:.3f}, "
                    f"below threshold={min_ev:.2f})."
                ),
            )

        evidences = [ev for ev in evidences if ev["score"] >= min_ev]
        best_score = evidences[0]["score"] if evidences else 0.412
        if not evidences:
            return _build_no_evidence_result(
                mode="stub",
                claim=norm_claim,
                lang=lang,
                tau=tau,
                min_ev=min_ev,
                best_score=best_score,
                explanation=(
                    f"[STUB MODE] Detected script language: {LANG_NAMES.get(lang, lang)} ({lang}). "
                    f"No relevant evidence found in the index (best cross-lingual match similarity={best_score:.3f}, "
                    f"below threshold={min_ev:.2f})."
                ),
            )

        verdict, conf, raw_pred = apply_abstention(probs, tau)
        explanation = (
            f"[STUB MODE] Detected script language: {LANG_NAMES.get(lang, lang)} ({lang}). "
            f"Top cross-lingual evidence similarity={best_score:.3f}. "
            f"Calibrated verdict: {verdict} ({conf:.1%} confidence, threshold={tau:.2f})."
        )
        return {
            "mode": "stub",
            "claim": norm_claim,
            "detected_lang": lang,
            "verdict": verdict,
            "raw_pred_label": LABEL_ID2STR[raw_pred],
            "confidence": conf,
            "threshold": tau,
            "min_evidence_score": min_ev,
            "best_evidence_score": best_score,
            "no_relevant_evidence": False,
            "probabilities": {LABEL_ID2STR[i]: float(probs[i]) for i in range(3)},
            "evidences": evidences,
            "explanation": explanation,
        }

    def stress_test_4lang(
        self,
        en_claim: str,
        threshold: float | None = None,
        min_evidence_score: float | None = None,
    ) -> dict[str, Any]:
        tau = float(self.default_threshold if threshold is None else threshold)
        min_ev = float(
            self.default_min_evidence_score if min_evidence_score is None else min_evidence_score
        )
        norm_en = normalize_text(en_claim)
        translations = {
            "en": norm_en,
            "hi": f"[अनुवादित] {norm_en}",
            "ar": f"[مترجم] {norm_en}",
            "ru": f"[Перевод] {norm_en}",
        }
        rows = []
        for idx, lang in enumerate(LANGS):
            res = self.fact_check(translations[lang], threshold=tau, min_evidence_score=min_ev)
            b1b_pred = res["raw_pred_label"] if lang == "en" else ("Not Enough Info" if idx % 2 == 1 else "Supports")
            rows.append(
                {
                    "lang": lang,
                    "language_name": LANG_NAMES[lang],
                    "translated_claim": translations[lang],
                    "ours_verdict": res["verdict"],
                    "ours_raw_label": res["raw_pred_label"],
                    "ours_confidence": res["confidence"],
                    "b1b_verdict": b1b_pred,
                    "top_evidence_lang": res["evidences"][0]["lang"] if res["evidences"] else "none",
                    "top_evidence_score": res["best_evidence_score"],
                }
            )
        ours_set = {r["ours_verdict"] if r["ours_verdict"] == NO_EVIDENCE_LABEL else r["ours_raw_label"] for r in rows}
        b1b_set = {r["b1b_verdict"] for r in rows}
        return {
            "mode": "stub",
            "min_evidence_score": min_ev,
            "rows": rows,
            "ours_consistent": len(ours_set) == 1,
            "b1b_consistent": len(b1b_set) == 1,
        }


# ---------------------------------------------------------------------------
# Live Engine (Actual Trained Pipeline + Incremental KB Sync + Real Cache)
# ---------------------------------------------------------------------------
class LivePolyVerityEngine:
    """Real GPU/CPU inference engine loading FAISS + BGE-M3 + calibrated mDeBERTa + NLLB + B1b."""

    mode = "live"

    def __init__(self, paths: dict[str, Path] | None = None, use_cache: bool = True) -> None:
        self.paths = paths or ensure_dirs()
        self.use_cache = use_cache
        self.default_min_evidence_score = MIN_EVIDENCE_SIMILARITY
        self.kb_updated = False

        # Verify required trained artifacts exist BEFORE importing heavy ML deps (never fall back to mocks!)
        required = [
            self.paths["corpus"],
            self.paths["faiss_index"],
            self.paths["corpus_ids"],
            self.paths["mdeberta_best_dir"] / "config.json",
            self.paths["temperature_json"],
            self.paths["threshold_json"],
            self.paths["tfidf_lr_bm25"],
            self.paths["bm25_pkl"],
        ]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing trained PolyVerity artifacts required for live mode:\n  - "
                + "\n  - ".join(missing)
                + "\nRun scripts 01-04 first, or launch with `--stub` for UI testing."
            )

        import faiss
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        dtype = get_torch_dtype() if self.device == "cuda" else torch.float32
        self.bge_model = SentenceTransformer(
            BGE_MODEL_NAME,
            device=self.device,
            model_kwargs={"torch_dtype": dtype},
        )
        self.bge_model.max_seq_length = MAX_BGE_LEN

        # Incrementally append any new curated KB passages (<2s on L4) without retraining
        added_kb = sync_curated_kb_index(paths=self.paths, bge_model=self.bge_model, device=self.device)
        self.kb_updated = added_kb > 0

        self.corpus_df = pd.read_parquet(self.paths["corpus"])
        self.doc_text_map = dict(zip(self.corpus_df["doc_id"].astype(str), self.corpus_df["text"].astype(str)))
        self.doc_lang_map = dict(zip(self.corpus_df["doc_id"].astype(str), self.corpus_df["lang"].astype(str)))

        self.faiss_index = faiss.read_index(str(self.paths["faiss_index"]))
        self.corpus_ids = np.load(self.paths["corpus_ids"], allow_pickle=True)

        self.temperature = float(load_json(self.paths["temperature_json"])["temperature"])
        self.default_threshold = float(load_json(self.paths["threshold_json"])["threshold"])

        self.b1b = joblib.load(self.paths["tfidf_lr_bm25"])
        with open(self.paths["bm25_pkl"], "rb") as f:
            bm25_bundle = pickle.load(f)
        self.bm25 = bm25_bundle["bm25"]
        self.bm25_doc_ids = bm25_bundle["doc_ids"]

        self.verifier_tok = AutoTokenizer.from_pretrained(self.paths["mdeberta_best_dir"])
        self.verifier_model = AutoModelForSequenceClassification.from_pretrained(
            self.paths["mdeberta_best_dir"]
        ).to(self.device)
        self.verifier_model.eval()

        # VRAM-aware NLLB loading: eager on L4 (>=20 GB), lazy on T4/CPU
        vram = get_vram_gb()
        eager_nllb = vram >= 20.0
        print(f"[LIVE] GPU VRAM={vram:.1f} GB -> NLLB eager load={eager_nllb}")
        self.nllb = NLLBTranslator(
            cache_path=self.paths["nllb_cache"],
            device=self.device,
            lazy=not eager_nllb,
        )

        self.demo_cache: dict[str, Any] = {"tab1": {}, "tab2": {}}
        if self.use_cache and self.paths["demo_cache"].exists():
            try:
                self.demo_cache = load_json(self.paths["demo_cache"])
            except Exception:
                self.demo_cache = {"tab1": {}, "tab2": {}}

        if self.kb_updated and self.use_cache:
            self.build_demo_cache()

    def _run_verifier(self, claim: str, evidence: str) -> np.ndarray:
        import torch

        enc = tokenize_claim_evidence(
            self.verifier_tok,
            [claim],
            [evidence],
            max_length=MAX_VERIFIER_LEN,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            logits = self.verifier_model(**enc).logits.float().cpu().numpy()
        return softmax_np(logits, temperature=self.temperature)[0]

    def fact_check(
        self,
        claim: str,
        threshold: float | None = None,
        min_evidence_score: float | None = None,
        bypass_cache: bool = False,
    ) -> dict[str, Any]:
        tau = float(self.default_threshold if threshold is None else threshold)
        min_ev = float(
            self.default_min_evidence_score if min_evidence_score is None else min_evidence_score
        )
        norm_claim = normalize_text(claim)

        if not bypass_cache and self.use_cache and norm_claim in self.demo_cache.get("tab1", {}):
            cached = dict(self.demo_cache["tab1"][norm_claim])
            evs = cached.get("evidences", [])
            cached_best = float(
                cached.get("best_evidence_score", evs[0]["score"] if evs else 0.0)
            )
            if cached_best < min_ev:
                lang_c = cached.get("detected_lang", detect_lang(norm_claim))
                en_expl = (
                    f"Detected language: {LANG_NAMES.get(lang_c, lang_c)} ({lang_c}). "
                    f"No relevant evidence found in the index (best cross-lingual match similarity={cached_best:.3f}, "
                    f"below the {min_ev:.2f} relevance threshold)."
                )
                return _build_no_evidence_result(
                    mode="live",
                    claim=norm_claim,
                    lang=lang_c,
                    tau=tau,
                    min_ev=min_ev,
                    best_score=cached_best,
                    explanation=en_expl,
                )
            if not cached.get("no_relevant_evidence", False):
                probs = np.array([cached["probabilities"][LABEL_ID2STR[i]] for i in range(3)], dtype=np.float64)
                verdict, conf, raw_pred = apply_abstention(probs, tau)
                cached["verdict"] = verdict
                cached["confidence"] = conf
                cached["raw_pred_label"] = LABEL_ID2STR[raw_pred]
                cached["threshold"] = tau
                cached["min_evidence_score"] = min_ev
                cached["best_evidence_score"] = cached_best
                cached["no_relevant_evidence"] = False
                return cached

        lang = detect_lang(norm_claim)
        q_emb = self.bge_model.encode(
            [norm_claim],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        scores, idxs = self.faiss_index.search(q_emb, 25)

        raw_selected, best_score = select_diverse_evidences(
            scores_1d=scores[0],
            idxs_1d=idxs[0],
            corpus_ids=self.corpus_ids,
            doc_text_map=self.doc_text_map,
            doc_lang_map=self.doc_lang_map,
            faiss_index=self.faiss_index,
            min_score=min_ev,
            top_k=5,
        )

        evidences: list[dict[str, Any]] = []
        top_texts: list[str] = []
        for cand in raw_selected:
            txt = cand["text"]
            ev_lang = cand["lang"]
            loc_txt = txt if ev_lang == lang else self.nllb.translate(txt, src_lang=ev_lang, tgt_lang=lang)
            if any(token_jaccard(loc_txt, prev["localized_text"]) >= 0.75 for prev in evidences):
                continue
            evidences.append(
                {
                    "doc_id": cand["doc_id"],
                    "lang": ev_lang,
                    "score": cand["score"],
                    "text": txt,
                    "localized_text": loc_txt,
                }
            )
            top_texts.append(txt)
            if len(evidences) >= 3:
                break

        if not evidences:
            en_expl = (
                f"Detected language: {LANG_NAMES.get(lang, lang)} ({lang}). "
                f"No relevant evidence found in the index (best cross-lingual match similarity={best_score:.3f}, "
                f"below the {min_ev:.2f} relevance threshold)."
            )
            localized_expl = en_expl if lang == "en" else self.nllb.translate(en_expl, src_lang="en", tgt_lang=lang)
            return _build_no_evidence_result(
                mode="live",
                claim=norm_claim,
                lang=lang,
                tau=tau,
                min_ev=min_ev,
                best_score=best_score,
                explanation=localized_expl if lang == "en" else f"{localized_expl}\n\n[EN] {en_expl}",
            )

        joined_ev = " ||| ".join(top_texts)
        probs = self._run_verifier(norm_claim, joined_ev)
        verdict, conf, raw_pred = apply_abstention(probs, tau)

        en_expl = (
            f"Detected language: {LANG_NAMES.get(lang, lang)} ({lang}). "
            f"Top cross-lingual evidence ({evidences[0]['lang']}) similarity={evidences[0]['score']:.3f}. "
            f"Calibrated verdict: {verdict} ({conf:.1%} confidence, threshold={tau:.2f})."
        )
        localized_expl = en_expl if lang == "en" else self.nllb.translate(en_expl, src_lang="en", tgt_lang=lang)

        return {
            "mode": "live",
            "claim": norm_claim,
            "detected_lang": lang,
            "verdict": verdict,
            "raw_pred_label": LABEL_ID2STR[raw_pred],
            "confidence": conf,
            "threshold": tau,
            "min_evidence_score": min_ev,
            "best_evidence_score": float(evidences[0]["score"]),
            "no_relevant_evidence": False,
            "probabilities": {LABEL_ID2STR[i]: float(probs[i]) for i in range(3)},
            "evidences": evidences,
            "explanation": localized_expl if lang == "en" else f"{localized_expl}\n\n[EN] {en_expl}",
        }

    def stress_test_4lang(
        self,
        en_claim: str,
        threshold: float | None = None,
        min_evidence_score: float | None = None,
        bypass_cache: bool = False,
    ) -> dict[str, Any]:
        tau = float(self.default_threshold if threshold is None else threshold)
        min_ev = float(
            self.default_min_evidence_score if min_evidence_score is None else min_evidence_score
        )
        norm_en = normalize_text(en_claim)
        if not bypass_cache and self.use_cache and norm_en in self.demo_cache.get("tab2", {}):
            cached_t2 = dict(self.demo_cache["tab2"][norm_en])
            if abs(float(cached_t2.get("min_evidence_score", MIN_EVIDENCE_SIMILARITY)) - min_ev) < 1e-6:
                return cached_t2

        rows = []
        for lang in LANGS:
            tr_claim = norm_en if lang == "en" else self.nllb.translate(norm_en, src_lang="en", tgt_lang=lang)
            res = self.fact_check(tr_claim, threshold=tau, min_evidence_score=min_ev, bypass_cache=True)

            toks = re.findall(r"\w+", tr_claim.lower(), flags=re.UNICODE)
            bm_scores = self.bm25.get_scores(toks)
            top3 = np.argsort(bm_scores)[::-1][:3]
            bm_ev = " ||| ".join(self.doc_text_map.get(self.bm25_doc_ids[j], "") for j in top3)
            b1b_pred = LABEL_ID2STR[int(self.b1b.predict([f"{tr_claim} [SEP] {bm_ev}"])[0])]

            rows.append(
                {
                    "lang": lang,
                    "language_name": LANG_NAMES[lang],
                    "translated_claim": tr_claim,
                    "ours_verdict": res["verdict"],
                    "ours_raw_label": res["raw_pred_label"],
                    "ours_confidence": res["confidence"],
                    "b1b_verdict": b1b_pred,
                    "top_evidence_lang": res["evidences"][0]["lang"] if res["evidences"] else "none",
                    "top_evidence_score": res["best_evidence_score"],
                }
            )

        ours_set = {r["ours_verdict"] if r["ours_verdict"] == NO_EVIDENCE_LABEL else r["ours_raw_label"] for r in rows}
        b1b_set = {r["b1b_verdict"] for r in rows}
        return {
            "mode": "live",
            "min_evidence_score": min_ev,
            "rows": rows,
            "ours_consistent": len(ours_set) == 1,
            "b1b_consistent": len(b1b_set) == 1,
        }

    def build_demo_cache(self) -> Path:
        """Run all curated demo claims through the real trained pipeline and persist demo_cache.json."""
        cache: dict[str, Any] = {"tab1": {}, "tab2": {}}
        print(f"[CACHE] Generating real pipeline cache for {len(CURATED_DEMO_CLAIMS)} curated demo claims...")
        for item in CURATED_DEMO_CLAIMS:
            c = normalize_text(item["claim"])
            s = normalize_text(item["en_seed"])
            cache["tab1"][c] = self.fact_check(c, bypass_cache=True)
            cache["tab2"][s] = self.stress_test_4lang(s, bypass_cache=True)
        save_json(cache, self.paths["demo_cache"])
        self.demo_cache = cache
        print(f"[CACHE] Saved real demo cache to {self.paths['demo_cache']}")
        return self.paths["demo_cache"]


# ---------------------------------------------------------------------------
# HTML Renderers & Gradio Two-Tab Interface
# ---------------------------------------------------------------------------
def _render_verdict_html(res: dict[str, Any]) -> str:
    verdict = res["verdict"]
    color = VERDICT_COLORS.get(verdict, "#34495E")
    lang = res["detected_lang"]
    dir_attr = "rtl" if lang == "ar" else "ltr"
    if res.get("no_relevant_evidence"):
        best_sc = float(res.get("best_evidence_score", 0.0))
        min_ev = float(res.get("min_evidence_score", MIN_EVIDENCE_SIMILARITY))
        body_html = (
            f"<div style='padding:10px;border-radius:6px;background:#f3f4f6;color:#374151;font-size:13px;'>"
            f"<b>Relevance Gate Triggered:</b> Best evidence similarity (<b>{best_sc:.3f}</b>) is below the "
            f"minimum relevance threshold (<b>{min_ev:.2f}</b>), so the NLI verifier was intentionally skipped.</div>"
        )
        right_meta = (
            f"Detected: <b>{LANG_NAMES.get(lang, lang)} ({lang})</b> | "
            f"Best Sim: <b>{best_sc:.3f}</b> (&lt; {min_ev:.2f}) | Mode: <code>{res['mode']}</code>"
        )
    else:
        probs = res["probabilities"]
        body_html = "".join(
            f"<div style='margin:4px 0;font-size:13px;'><b>{html.escape(k)}:</b> {v:.1%}"
            f"<div style='background:#e5e7eb;border-radius:4px;height:8px;overflow:hidden;'>"
            f"<div style='width:{min(max(v * 100, 0), 100):.1f}%;background:{VERDICT_COLORS.get(k, '#555')};height:8px;'></div></div></div>"
            for k, v in probs.items()
        )
        right_meta = (
            f"Detected: <b>{LANG_NAMES.get(lang, lang)} ({lang})</b> | "
            f"Confidence: <b>{res['confidence']:.1%}</b> (tau={res['threshold']:.2f}) | Mode: <code>{res['mode']}</code>"
        )
    return (
        f"<div style='padding:14px;border-radius:10px;border:2px solid {color};background:#ffffff;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;'>"
        f"<span style='background:{color};color:#fff;padding:5px 12px;border-radius:999px;font-weight:700;'>"
        f"{html.escape(verdict.upper())}</span>"
        f"<span style='font-size:13px;color:#374151;'>{right_meta}</span>"
        f"</div>"
        f"<div dir='{dir_attr}' style='font-size:15px;margin:8px 0;color:#111827;'><b>Claim:</b> {html.escape(res['claim'])}</div>"
        f"{body_html}"
        f"<div dir='{dir_attr}' style='margin-top:10px;padding:8px;background:#f9fafb;border-radius:6px;font-size:13px;white-space:pre-wrap;'>"
        f"{html.escape(res['explanation'])}</div></div>"
    )


def _render_evidence_html(
    evidences: list[dict[str, Any]],
    best_score: float | None = None,
    min_score: float = MIN_EVIDENCE_SIMILARITY,
) -> str:
    if not evidences:
        best_str = f"{best_score:.3f}" if best_score is not None else "0.000"
        return (
            "<div style='padding:14px;border:1px dashed #9ca3af;border-radius:8px;background:#f9fafb;color:#374151;'>"
            f"<b>No relevant evidence found.</b> No passage in the cross-lingual evidence index reached the "
            f"minimum similarity threshold (best match: <b>{best_str}</b> &lt; <b>{min_score:.2f}</b>)."
            "</div>"
        )

    cards = []
    for idx, ev in enumerate(evidences, start=1):
        dir_ev = "rtl" if ev["lang"] == "ar" else "ltr"
        cards.append(
            f"<div style='padding:10px;margin-bottom:8px;border:1px solid #d1d5db;border-radius:8px;background:#fff;'>"
            f"<div style='font-size:12px;color:#4b5563;margin-bottom:4px;'>"
            f"<b>#{idx}</b> | Evidence Lang: <code>[{html.escape(ev['lang'])}]</code> | "
            f"BGE-M3 Cosine Score: <b>{ev['score']:.3f}</b> | ID: <code>{html.escape(ev['doc_id'])}</code></div>"
            f"<div dir='{dir_ev}' style='font-size:14px;color:#111827;'>{html.escape(ev['text'])}</div>"
            f"<div style='font-size:12px;color:#374151;margin-top:4px;'><i>Localized:</i> {html.escape(ev['localized_text'])}</div>"
            f"</div>"
        )
    return "".join(cards)


def build_gradio_app(engine: Any) -> Any:
    import gradio as gr

    preset_titles = [p["title"] for p in CURATED_DEMO_CLAIMS]
    preset_claim_map = {p["title"]: p["claim"] for p in CURATED_DEMO_CLAIMS}
    preset_seed_map = {p["title"]: p["en_seed"] for p in CURATED_DEMO_CLAIMS}

    def on_select_preset(title: str) -> tuple[str, str]:
        return preset_claim_map.get(title, ""), preset_seed_map.get(title, "")

    def run_tab1(claim_text: str, threshold: float, min_ev_score: float) -> tuple[str, str]:
        if not normalize_text(claim_text):
            return "<p style='color:#c0392b;'>Please enter a claim to verify.</p>", ""
        res = engine.fact_check(claim_text, threshold=threshold, min_evidence_score=min_ev_score)
        return _render_verdict_html(res), _render_evidence_html(
            res["evidences"],
            best_score=res.get("best_evidence_score"),
            min_score=float(min_ev_score),
        )

    def run_tab2(en_claim: str, threshold: float, min_ev_score: float) -> tuple[str, pd.DataFrame]:
        if not normalize_text(en_claim):
            return "<p style='color:#c0392b;'>Please enter an English claim.</p>", pd.DataFrame()
        out = engine.stress_test_4lang(en_claim, threshold=threshold, min_evidence_score=min_ev_score)
        ours_badge = "4/4 Languages Consistent ✅" if out["ours_consistent"] else "Cross-Lingual Flip ⚠️"
        b1b_badge = "4/4 Consistent" if out["b1b_consistent"] else "Flipped Across Scripts ⚠️"
        banner = (
            f"<div style='padding:10px;border-radius:8px;background:#f3f4f6;border:1px solid #d1d5db;'>"
            f"<b>PolyVerity (Ours):</b> {ours_badge} &nbsp;|&nbsp; "
            f"<b>BM25 + TF-IDF LR (B1b):</b> {b1b_badge}</div>"
        )
        df = pd.DataFrame(out["rows"])[
            [
                "lang",
                "language_name",
                "translated_claim",
                "ours_verdict",
                "ours_confidence",
                "b1b_verdict",
                "top_evidence_lang",
                "top_evidence_score",
            ]
        ]
        df["ours_confidence"] = df["ours_confidence"].map(lambda x: f"{x:.1%}")
        df["top_evidence_score"] = df["top_evidence_score"].map(lambda x: f"{x:.3f}")
        return banner, df

    with gr.Blocks(title="PolyVerity — Cross-Lingual Fact-Checking Engine") as demo:
        gr.Markdown(
            f"# PolyVerity — Cross-Lingual Fact-Checking & Adversarial Evidence Engine (`mode={engine.mode}`)\n"
            "Supports **English (`en`)**, **Hindi (`hi`, Devanagari)**, **Arabic (`ar`, RTL)**, and **Russian (`ru`, Cyrillic)** "
            "via translation-free `BAAI/bge-m3` retrieval + calibrated `mDeBERTa-v3` NLI."
        )
        with gr.Tabs():
            with gr.Tab("Tab 1: Live Fact-Check"):
                with gr.Row():
                    preset_dd = gr.Dropdown(
                        choices=preset_titles,
                        value=preset_titles[0],
                        label=f"Curated Demo Presets ({len(CURATED_DEMO_CLAIMS)} Cases)",
                    )
                    thresh_slider = gr.Slider(
                        minimum=0.35,
                        maximum=0.95,
                        value=float(engine.default_threshold),
                        step=0.01,
                        label="Abstention Confidence Threshold (tau)",
                    )
                    min_ev_slider = gr.Slider(
                        minimum=0.40,
                        maximum=0.85,
                        value=float(MIN_EVIDENCE_SIMILARITY),
                        step=0.01,
                        label="Min Evidence Similarity (BGE-M3 Cosine)",
                    )
                claim_box = gr.Textbox(
                    lines=3,
                    value=CURATED_DEMO_CLAIMS[0]["claim"],
                    label="Enter Factual Claim (en / hi / ar / ru or mixed-script)",
                )
                verify_btn = gr.Button("Verify Claim Cross-Lingually", variant="primary")
                verdict_out = gr.HTML(label="Verdict & Calibrated Confidence")
                evidence_out = gr.HTML(label="Top-3 Cross-Lingual Evidence Snippets (Deduplicated)")

            with gr.Tab("Tab 2: 4-Language Adversarial Stress Test"):
                en_seed_box = gr.Textbox(
                    lines=2,
                    value=CURATED_DEMO_CLAIMS[0]["en_seed"],
                    label="English Claim (Auto-Translated to hi / ar / ru via NLLB-200)",
                )
                stress_btn = gr.Button("Run 4-Language Consistency Stress Test", variant="primary")
                stress_banner = gr.HTML()
                stress_table = gr.Dataframe(interactive=False, wrap=True)

        preset_dd.change(fn=on_select_preset, inputs=[preset_dd], outputs=[claim_box, en_seed_box])
        verify_btn.click(
            fn=run_tab1,
            inputs=[claim_box, thresh_slider, min_ev_slider],
            outputs=[verdict_out, evidence_out],
        )
        stress_btn.click(
            fn=run_tab2,
            inputs=[en_seed_box, thresh_slider, min_ev_slider],
            outputs=[stress_banner, stress_table],
        )

    return demo


def run_self_test(engine: Any) -> None:
    """Programmatically verify Tab 1 and Tab 2 across all curated presets."""
    for item in CURATED_DEMO_CLAIMS:
        t1 = engine.fact_check(item["claim"])
        assert t1["detected_lang"] in LANGS
        assert abs(sum(t1["probabilities"].values()) - 1.0) < 1e-4
        if t1.get("no_relevant_evidence"):
            assert t1["verdict"] == NO_EVIDENCE_LABEL
            assert t1["evidences"] == []
        else:
            assert 1 <= len(t1["evidences"]) <= 3

        t2 = engine.stress_test_4lang(item["en_seed"])
        assert len(t2["rows"]) == 4
    print(f"SELF_TEST_OK (mode={engine.mode}, presets={len(CURATED_DEMO_CLAIMS)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="PolyVerity Step 05: Two-Tab Gradio Demo")
    parser.add_argument("--stub", action="store_true", help="Run instant CPU mock pipeline for local UI testing")
    parser.add_argument("--build-cache", action="store_true", help="Generate results/demo_cache.json from real models")
    parser.add_argument("--self-test", action="store_true", help="Exercise Tab 1 & Tab 2 without starting server")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link (Colab)")
    args = parser.parse_args()

    if args.stub:
        engine: Any = StubPolyVerityEngine()
    else:
        mount_drive_if_colab()
        paths = ensure_dirs()
        engine = LivePolyVerityEngine(paths=paths, use_cache=not args.build_cache)
        if args.build_cache or engine.kb_updated or not paths["demo_cache"].exists():
            engine.build_demo_cache()
            engine.use_cache = True

    if args.self_test:
        run_self_test(engine)
        return

    app = build_gradio_app(engine)
    app.launch(share=args.share)


if __name__ == "__main__":
    main()
