"""05_gradio_demo.py — Two-Tab PolyVerity Gradio Demo (--stub CPU mode, --build-cache, and live Colab)."""

from __future__ import annotations

import argparse
import html
import importlib
import pickle
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config as _pv_config

if not hasattr(_pv_config, "decisive_top5_aggregation"):
    importlib.reload(_pv_config)

from config import (
    ABSTAIN_LABEL,
    BGE_MODEL_NAME,
    HYBRID_RRF_K,
    LABEL_ID2STR,
    LANGS,
    LANG_NAMES,
    MAX_BGE_LEN,
    MAX_VERIFIER_LEN,
    MIN_EVIDENCE_SIMILARITY,
    NO_EVIDENCE_LABEL,
    RERANKER_MODEL_NAME,
    CrossEncoderReranker,
    FastBM25Scorer,
    NLLBTranslator,
    apply_abstention,
    apply_per_language_temperature,
    decisive_top5_aggregation,
    detect_lang,
    ensure_dirs,
    get_torch_dtype,
    get_vram_gb,
    load_json,
    mount_drive_if_colab,
    normalize_text,
    reciprocal_rank_fusion,
    save_json,
    select_diverse_evidences,
    softmax_np,
    sync_curated_kb_index,
    token_jaccard,
    tokenize_claim_evidence,
    tokenize_evidence_claim,
    weighted_passage_pooling,
)

# 6 Curated Demo Claims (4-language scripts + space/medical facts + <0.60 relevance gate)
CURATED_DEMO_CLAIMS: list[dict[str, str]] = [
    {
        "title": "1. Mixed-Script Hindi Health Myth (WHO ने कहा...)",
        "pill": "HI · Hot water COVID",
        "claim": "WHO ने कहा है कि रोज़ सुबह गर्म पानी पीने से COVID-19 वायरस पूरी तरह खत्म हो जाता है।",
        "en_seed": "The World Health Organization stated that drinking hot water every morning completely cures COVID-19.",
    },
    {
        "title": "2. Russian Mixed-Script Vaccine Claim (COVID-19 вакцина)",
        "pill": "RU · Vaccine microchips",
        "claim": "COVID-19 вакцина содержит микрочипы, которые отслеживают местоположение каждого человека.",
        "en_seed": "The COVID-19 vaccine contains microchips that track every person's location.",
    },
    {
        "title": "3. Arabic RTL Geography Fact (Oceans 71%)",
        "pill": "AR · Oceans 71%",
        "claim": "تغطي المحيطات حوالي 71 بالمئة من سطح الأرض.",
        "en_seed": "Oceans cover about 71 percent of Earth's surface.",
    },
    {
        "title": "4. Space Myth: Great Wall Visible from the Moon",
        "pill": "EN · Great Wall from Moon",
        "claim": "The Great Wall of China is clearly visible from the Moon with the naked eye.",
        "en_seed": "The Great Wall of China is clearly visible from the Moon with the naked eye.",
    },
    {
        "title": "5. Astronomy Fact: Brightest Star (Sirius)",
        "pill": "EN · Sirius brightest star",
        "claim": "Sirius is the brightest star in the night sky.",
        "en_seed": "Sirius is the brightest star in the night sky.",
    },
    {
        "title": "6. Out-of-Scope Claim (< 0.60 Relevance Gate)",
        "pill": "EN · Out-of-scope gate",
        "claim": "The purple penguins of Kepler-442b won three intergalactic chess championships last Tuesday.",
        "en_seed": "The purple penguins of Kepler-442b won three intergalactic chess championships last Tuesday.",
    },
]

# Source-trust weighting: curated KB passages (written from authoritative sources such as WHO, NASA, WMO)
# get a small ranking bonus over scraped web snippets when choosing the passage the verdict is based on.
KB_TRUST_BONUS = 0.05

# Verdict words and sentences in all 4 languages for the "verdict in all languages" panel.
# Hand-written (not machine-translated) so the verdict itself is never mistranslated.
MULTI_VERDICT_WORDS: dict[str, dict[str, str]] = {
    "Supports": {"en": "SUPPORTED", "hi": "समर्थित", "ar": "مدعوم", "ru": "ПОДТВЕРЖДЕНО"},
    "Refutes": {"en": "REFUTED", "hi": "खंडित", "ar": "مُفنَّد", "ru": "ОПРОВЕРГНУТО"},
    "Not Enough Info": {"en": "NOT ENOUGH INFO", "hi": "पर्याप्त जानकारी नहीं", "ar": "معلومات غير كافية", "ru": "НЕДОСТАТОЧНО ДАННЫХ"},
    ABSTAIN_LABEL: {"en": "UNVERIFIED", "hi": "असत्यापित", "ar": "غير مُتحقَّق منه", "ru": "НЕ ПРОВЕРЕНО"},
    NO_EVIDENCE_LABEL: {"en": "NO EVIDENCE FOUND", "hi": "कोई प्रमाण नहीं मिला", "ar": "لم يُعثر على أدلة", "ru": "ДОКАЗАТЕЛЬСТВ НЕ НАЙДЕНО"},
}
MULTI_SENTENCES: dict[str, dict[str, str]] = {
    "Supports": {
        "en": "The most relevant evidence backs this claim.",
        "hi": "सबसे प्रासंगिक प्रमाण इस दावे का समर्थन करता है।",
        "ar": "أكثر الأدلة صلةً تؤيد هذا الادعاء.",
        "ru": "Наиболее релевантные данные подтверждают это утверждение.",
    },
    "Refutes": {
        "en": "The most relevant evidence contradicts this claim.",
        "hi": "सबसे प्रासंगिक प्रमाण इस दावे का खंडन करता है।",
        "ar": "أكثر الأدلة صلةً تُفنِّد هذا الادعاء.",
        "ru": "Наиболее релевантные данные опровергают это утверждение.",
    },
    "Not Enough Info": {
        "en": "Related evidence was found, but it neither confirms nor contradicts the claim.",
        "hi": "संबंधित प्रमाण मिला, लेकिन वह इस दावे की न तो पुष्टि करता है और न ही खंडन।",
        "ar": "عُثر على أدلة ذات صلة، لكنها لا تؤكد الادعاء ولا تنفيه.",
        "ru": "Найдены связанные данные, но они не подтверждают и не опровергают утверждение.",
    },
    ABSTAIN_LABEL: {
        "en": "The model is not confident enough to give a verdict.",
        "hi": "मॉडल निर्णय देने के लिए पर्याप्त रूप से आश्वस्त नहीं है।",
        "ar": "النموذج غير واثق بما يكفي لإصدار حكم.",
        "ru": "Модель недостаточно уверена, чтобы вынести вердикт.",
    },
    NO_EVIDENCE_LABEL: {
        "en": "Nothing in the evidence index is close enough, so PolyVerity does not guess.",
        "hi": "प्रमाण संग्रह में कुछ भी पर्याप्त रूप से मेल नहीं खाता, इसलिए PolyVerity अनुमान नहीं लगाता।",
        "ar": "لا يوجد في قاعدة الأدلة ما يطابق بدرجة كافية، لذلك لا يخمّن PolyVerity.",
        "ru": "В базе доказательств нет ничего достаточно близкого, поэтому PolyVerity не угадывает.",
    },
}
CONFIDENCE_WORD: dict[str, str] = {"en": "Confidence", "hi": "विश्वास", "ar": "الثقة", "ru": "Уверенность"}
ORIGINAL_WORD: dict[str, str] = {"en": "original", "hi": "मूल", "ar": "الأصل", "ru": "оригинал"}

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
    latency_ms: float = 0.0,
    verifier_version: str = "v1",
) -> dict[str, Any]:
    return {
        "mode": mode,
        "verifier_version": verifier_version,
        "latency_ms": round(float(latency_ms), 1),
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
    verifier_version = "v2-stub"
    has_reranker = True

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
        t0 = time.perf_counter()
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
            probs = np.array([0.04, 0.91, 0.05], dtype=np.float64)
            if any(tok in low for tok in ("great wall", "महान दीवार", "سور الصين", "великая китайская стена")):
                evidences = [
                    {
                        "doc_id": "kb_great_wall_moon_en",
                        "lang": "en",
                        "score": 0.871,
                        "rerank_score": 0.962,
                        "text": "NASA confirms the Great Wall of China is not visible from the Moon with the naked eye because its width of roughly five to ten meters falls far below human visual angular resolution from 384,000 kilometers away.",
                        "localized_text": "[Stub Localized] NASA confirms the Great Wall of China is not visible from the Moon with the naked eye.",
                    },
                    {
                        "doc_id": "kb_great_wall_moon_ru",
                        "lang": "ru",
                        "score": 0.814,
                        "rerank_score": 0.918,
                        "text": "Миф о том, что Великая Китайская стена видна с Луны невооружённым глазом, возник ещё в XVIII веке и опровергнут космонавтами.",
                        "localized_text": "[Stub Localized] Astronauts debunked the myth that the Great Wall is visible from the Moon.",
                    },
                    {
                        "doc_id": "kb_great_wall_moon_hi",
                        "lang": "hi",
                        "score": 0.782,
                        "rerank_score": 0.884,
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
                        "rerank_score": 0.951,
                        "text": "The World Health Organization states that drinking hot water, tea, or warm lemon beverages does not cure COVID-19 or eliminate viral infections inside the human body.",
                        "localized_text": "[Stub Localized] Official public health guidance refutes the claim.",
                    },
                    {
                        "doc_id": "kb_covid_hot_water_hi",
                        "lang": "hi",
                        "score": 0.781,
                        "rerank_score": 0.903,
                        "text": "चिकित्सा विशेषज्ञों के अनुसार गर्म पानी पीने से गले को केवल अस्थायी आराम मिलता है, लेकिन यह वायरस को नष्ट नहीं करता।",
                        "localized_text": "[Stub Localized] WHO confirms hot water does not cure viral infections.",
                    },
                    {
                        "doc_id": "kb_covid_vaccine_microchips_ru",
                        "lang": "ru",
                        "score": 0.735,
                        "rerank_score": 0.865,
                        "text": "Медицинские регуляторы опровергли слухи о чипировании через вакцины от COVID-19.",
                        "localized_text": "[Stub Localized] Medical regulators debunked microchip rumors in vaccines.",
                    },
                ]
        elif any(
            tok in low
            for tok in (
                "oceans",
                "ocean",
                "المحيطات",
                "71",
                "sirius",
                "brightest star",
                "сириус",
                "सिरियस",
                "الشعرى",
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
            probs = np.array([0.92, 0.03, 0.05], dtype=np.float64)
            if any(tok in low for tok in ("oceans", "ocean", "المحيطات", "71")):
                evidences = [
                    {
                        "doc_id": "kb_oceans_71_ar",
                        "lang": "ar",
                        "score": 0.896,
                        "rerank_score": 0.971,
                        "text": "تغطي المحيطات والبحار حوالي 71 بالمئة من إجمالي مساحة سطح كوكب الأرض وتحتوي على قرابة 97 بالمئة من مياهه.",
                        "localized_text": "[Stub Localized] Oceans and seas cover about 71 percent of Earth's total surface area.",
                    },
                    {
                        "doc_id": "kb_oceans_71_en",
                        "lang": "en",
                        "score": 0.864,
                        "rerank_score": 0.946,
                        "text": "According to NOAA, oceans cover approximately 71 percent of Earth's surface and hold about 97 percent of all water on the planet.",
                        "localized_text": "[Stub Localized] NOAA confirms oceans cover approximately 71 percent of Earth's surface.",
                    },
                    {
                        "doc_id": "kb_oceans_71_hi",
                        "lang": "hi",
                        "score": 0.812,
                        "rerank_score": 0.891,
                        "text": "पृथ्वी की सतह का लगभग 71 प्रतिशत भाग महासागरों और समुद्रों से ढका हुआ है।",
                        "localized_text": "[Stub Localized] Roughly 71 percent of Earth's surface is covered by oceans.",
                    },
                ]
            elif any(tok in low for tok in ("sirius", "brightest star", "сириус", "सिरियस", "الشعرى")):
                evidences = [
                    {
                        "doc_id": "kb_sirius_brightest_en",
                        "lang": "en",
                        "score": 0.904,
                        "rerank_score": 0.978,
                        "text": "Sirius, located in the constellation Canis Major, is the brightest star in Earth's night sky with an apparent visual magnitude of -1.46.",
                        "localized_text": "[Stub Localized] Sirius in Canis Major is the brightest star in Earth's night sky.",
                    },
                    {
                        "doc_id": "kb_sirius_brightest_ru",
                        "lang": "ru",
                        "score": 0.841,
                        "rerank_score": 0.931,
                        "text": "Сириус в созвездии Большого Пса является самой яркой звездой ночного неба Земли.",
                        "localized_text": "[Stub Localized] Sirius in Canis Major is the brightest star in Earth's night sky.",
                    },
                    {
                        "doc_id": "kb_sirius_brightest_ar",
                        "lang": "ar",
                        "score": 0.805,
                        "rerank_score": 0.889,
                        "text": "يُعد نجم الشعرى اليمانية ألمع نجم في سماء الليل كما يُرى من كوكب الأرض.",
                        "localized_text": "[Stub Localized] Sirius is the brightest star in the night sky as seen from Earth.",
                    },
                ]
            elif any(tok in low for tok in ("antibiotic", "एंटीबायोटिक", "المضادات الحيوية", "антибиотики")):
                evidences = [
                    {
                        "doc_id": "kb_antibiotics_viruses_en",
                        "lang": "en",
                        "score": 0.889,
                        "rerank_score": 0.961,
                        "text": "Antibiotics are designed solely to kill or inhibit bacteria and do not cure viral infections such as influenza, the common cold, or COVID-19.",
                        "localized_text": "[Stub Localized] Antibiotics target bacteria and do not cure viral illnesses.",
                    },
                    {
                        "doc_id": "kb_antibiotics_viruses_hi",
                        "lang": "hi",
                        "score": 0.824,
                        "rerank_score": 0.912,
                        "text": "विषाणुओं में जीवाणुओं जैसी कोशिका भित्ति नहीं होती, इसलिए एंटीबायोटिक दवाएं वायरस के प्रजनन को रोकने में पूरी तरह निष्प्रभावी रहती हैं।",
                        "localized_text": "[Stub Localized] Viruses lack bacterial cell walls, making antibiotics ineffective against viral infections.",
                    },
                    {
                        "doc_id": "kb_antibiotics_viruses_ar",
                        "lang": "ar",
                        "score": 0.793,
                        "rerank_score": 0.879,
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
                        "rerank_score": 0.955,
                        "text": "The World Meteorological Organization confirmed that the past decade was the warmest ten-year period in the instrumental global temperature record since 1850.",
                        "localized_text": "[Stub Localized] WMO confirmed the past decade was the warmest on record.",
                    },
                    {
                        "doc_id": "kb_wmo_warmest_decade_ar",
                        "lang": "ar",
                        "score": 0.812,
                        "rerank_score": 0.908,
                        "text": "سجلت تقارير المناخ الصادرة عن الأمم المتحدة ارتفاعاً متواصلاً في حرارة المحيطات وذوبان الأنهار الجليدية خلال العقد الأخير.",
                        "localized_text": "[Stub Localized] International climate reports confirm rising mean temperatures.",
                    },
                    {
                        "doc_id": "kb_wmo_warmest_decade_ru",
                        "lang": "ru",
                        "score": 0.764,
                        "rerank_score": 0.869,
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
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                verifier_version=self.verifier_version,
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
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                verifier_version=self.verifier_version,
            )

        verdict, conf, raw_pred = apply_abstention(probs, tau)
        explanation = (
            f"[STUB MODE] Detected script language: {LANG_NAMES.get(lang, lang)} ({lang}). "
            f"Top cross-lingual evidence similarity={best_score:.3f}. "
            f"Calibrated verdict: {verdict} ({conf:.1%} confidence, threshold={tau:.2f})."
        )
        return {
            "mode": "stub",
            "verifier_version": self.verifier_version,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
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

    def translate_claim(self, text: str, src_lang: str, tgt_lang: str) -> str:
        if src_lang == tgt_lang:
            return normalize_text(text)
        tag = {"en": "[Translated]", "hi": "[अनुवादित]", "ar": "[مترجم]", "ru": "[Перевод]"}[tgt_lang]
        return f"{tag} {normalize_text(text)}"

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
        src = detect_lang(norm_en)
        translations = {lang: self.translate_claim(norm_en, src, lang) for lang in LANGS}
        rows = []
        for idx, lang in enumerate(LANGS):
            res = self.fact_check(translations[lang], threshold=tau, min_evidence_score=min_ev)
            b1b_pred = res["raw_pred_label"] if lang == "en" else ("Not Enough Info" if idx % 2 == 1 else "Supports")
            rows.append(
                {
                    "lang": lang,
                    "language_name": LANG_NAMES[lang],
                    "translated_claim": translations[lang],
                    "is_source": lang == src,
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
    """Real GPU/CPU inference engine loading FAISS + BGE-M3 + Reranker + calibrated mDeBERTa (V2 or V1) + NLLB + B1b."""

    mode = "live"

    def __init__(
        self,
        paths: dict[str, Path] | None = None,
        use_cache: bool = True,
        use_reranker: bool = True,
    ) -> None:
        self.paths = paths or ensure_dirs()
        self.use_cache = use_cache
        self.default_min_evidence_score = MIN_EVIDENCE_SIMILARITY
        self.kb_updated = False

        # Auto-detect non-destructive V2 upgrade (Step 07); seamlessly fall back to V1 if not yet trained
        has_v2 = (
            (self.paths["mdeberta_v2_dir"] / "config.json").exists()
            and self.paths["temperature_v2_json"].exists()
            and self.paths["threshold_v2_json"].exists()
        )
        self.verifier_version = "v2" if has_v2 else "v1"
        verifier_dir = self.paths["mdeberta_v2_dir"] if has_v2 else self.paths["mdeberta_best_dir"]
        temp_path = self.paths["temperature_v2_json"] if has_v2 else self.paths["temperature_json"]
        thresh_path = self.paths["threshold_v2_json"] if has_v2 else self.paths["threshold_json"]

        # Verify required trained artifacts exist BEFORE importing heavy ML deps (never fall back to mocks!)
        required = [
            self.paths["corpus"],
            self.paths["faiss_index"],
            self.paths["corpus_ids"],
            verifier_dir / "config.json",
            temp_path,
            thresh_path,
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
        self.doc_id_to_idx = {str(did): i for i, did in enumerate(self.corpus_ids)}

        temp_payload = load_json(temp_path)
        self.temperature = float(temp_payload["temperature"])
        self.selected_mode = str(temp_payload.get("selected_mode", "top1"))
        self.nli_pair_order = str(
            temp_payload.get("nli_pair_order", "evidence_claim" if has_v2 else "claim_evidence")
        )
        self.decisive_gamma = float(temp_payload.get("decisive_gamma", 0.50))
        self.rerank_dense_weight = float(temp_payload.get("rerank_dense_weight", 0.50))
        self.top1_temps: dict[str, float] = temp_payload.get(
            "top1_temperatures",
            temp_payload.get("per_lang_temperatures", {"global": self.temperature}),
        )
        self.best3_temps: dict[str, float] = temp_payload.get("best3_temperatures", self.top1_temps)
        self.default_threshold = float(load_json(thresh_path)["threshold"])

        self.b1b = joblib.load(self.paths["tfidf_lr_bm25"])
        with open(self.paths["bm25_pkl"], "rb") as f:
            bm25_bundle = pickle.load(f)
        self.bm25 = bm25_bundle["bm25"]
        self.bm25_doc_ids = bm25_bundle["doc_ids"]
        self.bm25_fast = FastBM25Scorer(self.bm25)

        self.verifier_tok = AutoTokenizer.from_pretrained(verifier_dir)
        self.verifier_model = AutoModelForSequenceClassification.from_pretrained(verifier_dir).to(self.device)
        self.verifier_model.eval()

        # VRAM-aware loading: eager on L4 (>=20 GB), lazy on T4/CPU
        vram = get_vram_gb()
        eager_aux = vram >= 20.0
        self.reranker: CrossEncoderReranker | None = None
        if use_reranker:
            try:
                self.reranker = CrossEncoderReranker(
                    RERANKER_MODEL_NAME,
                    device=self.device,
                    lazy=not eager_aux,
                )
            except Exception as exc:
                print(f"[LIVE] Cross-encoder reranker unavailable ({exc}); continuing with BGE-M3 dense ranking.")
                self.reranker = None
        self.has_reranker = self.reranker is not None
        print(
            f"[LIVE] Verifier={self.verifier_version.upper()} ({self.selected_mode}) | "
            f"Reranker={self.has_reranker} | GPU VRAM={vram:.1f} GB -> eager_aux={eager_aux}"
        )

        self.nllb = NLLBTranslator(
            cache_path=self.paths["nllb_cache"],
            device=self.device,
            lazy=not eager_aux,
        )

        self.demo_cache: dict[str, Any] = {"tab1": {}, "tab2": {}}
        if self.use_cache and self.paths["demo_cache"].exists():
            try:
                self.demo_cache = load_json(self.paths["demo_cache"])
            except Exception:
                self.demo_cache = {"tab1": {}, "tab2": {}}

        if self.kb_updated and self.use_cache:
            self.build_demo_cache()

    def _run_verifier_logits(self, claim: str, evidences: list[str]) -> np.ndarray:
        import torch

        cleaned = [_clean_snippet(e) or str(e) for e in evidences]
        tok_fn = tokenize_evidence_claim if self.nli_pair_order == "evidence_claim" else tokenize_claim_evidence
        enc = tok_fn(
            self.verifier_tok,
            [claim] * len(cleaned),
            cleaned,
            max_length=MAX_VERIFIER_LEN,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            return self.verifier_model(**enc).logits.float().cpu().numpy()

    def _run_verifier(self, claim: str, evidences: list[str], lang: str, rerank_scores: list[float]) -> np.ndarray:
        logits = self._run_verifier_logits(claim, evidences)
        if self.selected_mode == "decisive_top5" and len(evidences) >= 1:
            per_probs = apply_per_language_temperature(logits, [lang] * len(evidences), self.top1_temps)
            r_arr = np.asarray(rerank_scores[: len(evidences)], dtype=np.float64)[None, :]
            _, probs = decisive_top5_aggregation(per_probs[None, :, :], r_arr, gamma=self.decisive_gamma)
            return probs[0]
        if self.selected_mode == "weighted_top3" and len(evidences) > 1:
            per_probs = apply_per_language_temperature(logits[:3], [lang] * min(3, len(evidences)), self.top1_temps)
            r_arr = np.asarray(rerank_scores[: min(3, len(evidences))], dtype=np.float64)[None, :]
            return weighted_passage_pooling(per_probs[None, :, :], r_arr, alpha=4.0)[0]
        if self.selected_mode == "best3_recal" and len(evidences) > 1:
            per_probs = apply_per_language_temperature(logits[:3], [lang] * min(3, len(evidences)), self.top1_temps)
            best_idx = int(np.argmax(per_probs.max(axis=1)))
            return apply_per_language_temperature(logits[best_idx : best_idx + 1], [lang], self.best3_temps)[0]
        return apply_per_language_temperature(logits[0:1], [lang], self.top1_temps)[0]

    def fact_check(
        self,
        claim: str,
        threshold: float | None = None,
        min_evidence_score: float | None = None,
        bypass_cache: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        tau = float(self.default_threshold if threshold is None else threshold)
        min_ev = float(
            self.default_min_evidence_score if min_evidence_score is None else min_evidence_score
        )
        norm_claim = normalize_text(claim)

        if not bypass_cache and self.use_cache and norm_claim in self.demo_cache.get("tab1", {}):
            cached = dict(self.demo_cache["tab1"][norm_claim])
            if cached.get("verifier_version", "v1") == self.verifier_version:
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
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        verifier_version=self.verifier_version,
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
                    cached["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                    return cached

        lang = detect_lang(norm_claim)
        q_emb = self.bge_model.encode(
            [norm_claim],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        dense_scores, dense_idxs = self.faiss_index.search(q_emb, 25)
        dense_score_map = {
            int(idx): float(sc) for idx, sc in zip(dense_idxs[0], dense_scores[0]) if int(idx) >= 0
        }
        best_dense_score = float(dense_scores[0][0]) if len(dense_scores[0]) else 0.0

        # Early out-of-scope relevance gate on BGE-M3 semantic similarity
        if best_dense_score < min_ev:
            en_expl = (
                f"Detected language: {LANG_NAMES.get(lang, lang)} ({lang}). "
                f"No relevant evidence found in the index (best cross-lingual match similarity={best_dense_score:.3f}, "
                f"below the {min_ev:.2f} relevance threshold)."
            )
            localized_expl = en_expl if lang == "en" else self.nllb.translate(en_expl, src_lang="en", tgt_lang=lang)
            return _build_no_evidence_result(
                mode="live",
                claim=norm_claim,
                lang=lang,
                tau=tau,
                min_ev=min_ev,
                best_score=best_dense_score,
                explanation=localized_expl if lang == "en" else f"{localized_expl}\n\n[EN] {en_expl}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                verifier_version=self.verifier_version,
            )

        # Hybrid RRF (BGE-M3 dense top-20 + FastBM25 top-20) -> Cross-Encoder Rerank top-15
        toks = re.findall(r"\w+", norm_claim.lower(), flags=re.UNICODE)
        bm_top_raw = self.bm25_fast.topk_indices([toks], k=20)[0]
        bm_corpus_idxs = [
            self.doc_id_to_idx[str(self.bm25_doc_ids[j])]
            for j in bm_top_raw
            if str(self.bm25_doc_ids[j]) in self.doc_id_to_idx
        ]
        fused_idxs = reciprocal_rank_fusion(
            [int(i) for i in dense_idxs[0][:20] if int(i) >= 0],
            bm_corpus_idxs,
            rrf_k=HYBRID_RRF_K,
            top_k=15,
        )

        # Compute dense cosine score for every fused candidate & filter to semantically relevant candidates
        cand_idxs: list[int] = []
        cand_dense: list[float] = []
        cand_texts: list[str] = []
        q_vec = q_emb[0]
        for idx in fused_idxs:
            d_sc = dense_score_map.get(idx)
            if d_sc is None:
                try:
                    d_sc = float(np.dot(q_vec, self.faiss_index.reconstruct(int(idx))))
                except Exception:
                    d_sc = 0.0
            if d_sc < min_ev - 0.05:
                continue
            did = str(self.corpus_ids[idx])
            txt = self.doc_text_map.get(did, "")
            if txt:
                cand_idxs.append(idx)
                cand_dense.append(d_sc)
                cand_texts.append(txt)

        if not cand_idxs:
            cand_idxs = [int(i) for i in dense_idxs[0] if int(i) >= 0]
            cand_dense = [float(s) for s in dense_scores[0][: len(cand_idxs)]]
            cand_texts = [self.doc_text_map.get(str(self.corpus_ids[i]), "") for i in cand_idxs]

        rerank_map: dict[int, float] = {}
        if self.reranker is not None and cand_texts:
            r_scores = self.reranker.score_pairs([norm_claim] * len(cand_texts), cand_texts)
            for idx, r_sc in zip(cand_idxs, r_scores):
                rerank_map[idx] = float(r_sc)

        # Combine reranker + dense + curated KB trust bonus for ranking, then deduplicate via select_diverse_evidences
        blended_pairs: list[tuple[float, int, float]] = []
        for idx, d_sc in zip(cand_idxs, cand_dense):
            did = str(self.corpus_ids[idx])
            kb_bonus = KB_TRUST_BONUS if did.startswith("kb_") else 0.0
            if idx in rerank_map:
                w_d = self.rerank_dense_weight
                rank_sc = (1.0 - w_d) * rerank_map[idx] + w_d * d_sc + kb_bonus
            else:
                rank_sc = d_sc + kb_bonus
            blended_pairs.append((rank_sc, idx, d_sc))
        blended_pairs.sort(key=lambda x: -x[0])

        sorted_scores = [p[0] for p in blended_pairs]
        sorted_idxs = [p[1] for p in blended_pairs]
        dense_lookup = {p[1]: p[2] for p in blended_pairs}

        raw_selected, _ = select_diverse_evidences(
            scores_1d=sorted_scores,
            idxs_1d=sorted_idxs,
            corpus_ids=self.corpus_ids,
            doc_text_map=self.doc_text_map,
            doc_lang_map=self.doc_lang_map,
            faiss_index=self.faiss_index,
            min_score=0.0,
            top_k=5,
        )

        evidences: list[dict[str, Any]] = []
        top_texts: list[str] = []
        top_rscores: list[float] = []
        for cand in raw_selected:
            txt = cand["text"]
            ev_lang = cand["lang"]
            idx_c = int(cand.get("index", self.doc_id_to_idx.get(str(cand["doc_id"]), -1)))
            d_sc = float(dense_lookup.get(idx_c, best_dense_score))
            r_sc = rerank_map.get(idx_c)
            w_d = self.rerank_dense_weight
            blended_sc = float(w_d * d_sc + (1.0 - w_d) * r_sc) if r_sc is not None else d_sc
            disp_sc = float(min(1.0, max(d_sc, r_sc if r_sc is not None else d_sc)))
            top_texts.append(txt)
            top_rscores.append(blended_sc)
            if len(evidences) < 3:
                loc_txt = txt if ev_lang == lang else self.nllb.translate(txt, src_lang=ev_lang, tgt_lang=lang)
                if any(token_jaccard(loc_txt, prev["localized_text"]) >= 0.75 for prev in evidences):
                    continue
                ev_item: dict[str, Any] = {
                    "doc_id": cand["doc_id"],
                    "lang": ev_lang,
                    "score": disp_sc,
                    "dense_score": d_sc,
                    "text": txt,
                    "localized_text": loc_txt,
                }
                if r_sc is not None:
                    ev_item["rerank_score"] = float(r_sc)
                evidences.append(ev_item)
            if len(top_texts) >= 5:
                break

        if not evidences:
            en_expl = (
                f"Detected language: {LANG_NAMES.get(lang, lang)} ({lang}). "
                f"No relevant evidence found in the index (best cross-lingual match similarity={best_dense_score:.3f}, "
                f"below the {min_ev:.2f} relevance threshold)."
            )
            localized_expl = en_expl if lang == "en" else self.nllb.translate(en_expl, src_lang="en", tgt_lang=lang)
            return _build_no_evidence_result(
                mode="live",
                claim=norm_claim,
                lang=lang,
                tau=tau,
                min_ev=min_ev,
                best_score=best_dense_score,
                explanation=localized_expl if lang == "en" else f"{localized_expl}\n\n[EN] {en_expl}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                verifier_version=self.verifier_version,
            )

        probs = self._run_verifier(norm_claim, top_texts, lang=lang, rerank_scores=top_rscores)
        verdict, conf, raw_pred = apply_abstention(probs, tau)

        en_expl = (
            f"Detected language: {LANG_NAMES.get(lang, lang)} ({lang}). "
            f"Top cross-lingual evidence ({evidences[0]['lang']}) relevance={evidences[0]['score']:.3f}. "
            f"Calibrated verdict ({self.verifier_version.upper()}): {verdict} ({conf:.1%} confidence, threshold={tau:.2f})."
        )
        localized_expl = en_expl if lang == "en" else self.nllb.translate(en_expl, src_lang="en", tgt_lang=lang)

        return {
            "mode": "live",
            "verifier_version": self.verifier_version,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "claim": norm_claim,
            "detected_lang": lang,
            "verdict": verdict,
            "raw_pred_label": LABEL_ID2STR[raw_pred],
            "confidence": conf,
            "threshold": tau,
            "min_evidence_score": min_ev,
            "best_evidence_score": float(best_dense_score),
            "no_relevant_evidence": False,
            "probabilities": {LABEL_ID2STR[i]: float(probs[i]) for i in range(3)},
            "evidences": evidences,
            "explanation": localized_expl if lang == "en" else f"{localized_expl}\n\n[EN] {en_expl}",
        }

    def translate_claim(self, text: str, src_lang: str, tgt_lang: str) -> str:
        """Translate a claim between any two of the 4 languages (NLLB-200, cached on Drive)."""
        if src_lang == tgt_lang:
            return normalize_text(text)
        return self.nllb.translate(normalize_text(text), src_lang=src_lang, tgt_lang=tgt_lang)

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
            if (
                cached_t2.get("verifier_version", "v1") == self.verifier_version
                and abs(float(cached_t2.get("min_evidence_score", MIN_EVIDENCE_SIMILARITY)) - min_ev) < 1e-6
            ):
                return cached_t2

        src = detect_lang(norm_en)
        rows = []
        for lang in LANGS:
            tr_claim = self.translate_claim(norm_en, src, lang)
            res = self.fact_check(tr_claim, threshold=tau, min_evidence_score=min_ev, bypass_cache=True)

            toks = re.findall(r"\w+", tr_claim.lower(), flags=re.UNICODE)
            top3 = self.bm25_fast.topk_indices([toks], k=3)[0]
            bm_ev = " ||| ".join(self.doc_text_map.get(self.bm25_doc_ids[j], "") for j in top3)
            b1b_pred = LABEL_ID2STR[int(self.b1b.predict([f"{tr_claim} [SEP] {bm_ev}"])[0])]

            rows.append(
                {
                    "lang": lang,
                    "language_name": LANG_NAMES[lang],
                    "translated_claim": tr_claim,
                    "is_source": lang == src,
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
            "verifier_version": self.verifier_version,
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
# Cards use Gradio's own CSS variables so text stays readable in light AND dark mode.
UI_CSS = """
.pv-wrap {font-family: inherit; color: var(--body-text-color);}
.pv-hero {padding: 6px 0 12px;}
.pv-title {font-size: 30px; font-weight: 850; letter-spacing: -.5px; margin: 0 0 6px;
           display: flex; align-items: center; gap: 10px; flex-wrap: wrap;}
.pv-tagline {font-size: 15px; color: var(--body-text-color-subdued); margin: 0 0 10px; max-width: 780px; line-height: 1.45;}
.pv-pills {display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 4px;}
.pv-pill {display: inline-flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 700;
          padding: 4px 11px; border-radius: 999px; border: 1px solid var(--border-color-primary);
          background: var(--block-background-fill); color: var(--body-text-color);}
.pv-pill.accent {background: var(--color-accent-soft); border-color: var(--color-accent);}
.pv-card {border: 1px solid var(--border-color-primary); border-radius: 16px; padding: 18px 20px;
          background: var(--block-background-fill); margin-bottom: 12px;
          box-shadow: 0 1px 3px rgba(0,0,0,0.04);}
.pv-verdict {border-width: 2px;}
.pv-row {display: flex; align-items: center; gap: 10px; flex-wrap: wrap;}
.pv-badge {display: inline-flex; align-items: center; gap: 8px; color: #fff; font-weight: 800;
           font-size: 20px; letter-spacing: .5px; padding: 8px 18px; border-radius: 999px;}
.pv-sub {font-size: 15px; line-height: 1.5; margin: 10px 0 4px;}
.pv-meta {font-size: 13px; color: var(--body-text-color-subdued); margin-top: 8px;}
.pv-meter {position: relative; height: 12px; border-radius: 999px; background: var(--border-color-primary);
           overflow: visible; margin: 14px 0 4px;}
.pv-meter > .fill {height: 12px; border-radius: 999px; transition: width .25s ease;}
.pv-meter > .tick {position: absolute; top: -5px; width: 2px; height: 22px; background: var(--body-text-color);}
.pv-meter-lbl {display: flex; justify-content: space-between; font-size: 12px;
               color: var(--body-text-color-subdued);}
.pv-claim {font-size: 17px; font-weight: 650; margin: 12px 0 0; line-height: 1.4;}
.pv-chip {display: inline-block; font-size: 12px; font-weight: 700; padding: 3px 9px; border-radius: 999px;
          border: 1px solid var(--border-color-primary); color: var(--body-text-color);}
.pv-chip.used {background: var(--color-accent-soft); border-color: var(--color-accent);}
.pv-ev-text {font-size: 15px; line-height: 1.55; margin: 10px 0 6px;}
.pv-ev-tr {font-size: 13px; color: var(--body-text-color-subdued); border-left: 3px solid var(--border-color-primary);
           padding-left: 10px; margin-top: 6px;}
.pv-rel {display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--body-text-color-subdued); margin-left: auto;}
.pv-rel > .bar {width: 70px; height: 6px; border-radius: 999px; background: var(--border-color-primary); overflow: hidden;}
.pv-rel > .bar > i {display: block; height: 6px; background: var(--color-accent);}
.pv-h {font-size: 13px; font-weight: 750; text-transform: uppercase; letter-spacing: .7px;
       color: var(--body-text-color-subdued); margin: 18px 0 8px;}
.pv-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 12px;}
.pv-steps {display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-top: 6px;}
.pv-step {border: 1px dashed var(--border-color-primary); border-radius: 14px; padding: 14px 16px;
          background: var(--block-background-fill);}
.pv-step-n {font-size: 11px; font-weight: 800; text-transform: uppercase; letter-spacing: .7px;
            color: var(--color-accent); margin-bottom: 4px;}
.pv-step-t {font-size: 14px; font-weight: 700; margin-bottom: 4px;}
.pv-step-d {font-size: 13px; color: var(--body-text-color-subdued); line-height: 1.4;}
.pv-lang {font-size: 13px; font-weight: 800; text-transform: uppercase; letter-spacing: .6px;
          color: var(--body-text-color-subdued);}
.pv-small-badge {display: inline-block; color: #fff; font-weight: 800; font-size: 13px; padding: 4px 11px;
                 border-radius: 999px; margin-top: 10px;}
.pv-summary {display: grid; grid-template-columns: 1fr 1fr; gap: 12px;}
.pv-big {font-size: 30px; font-weight: 800;}
details.pv-more summary {cursor: pointer; font-size: 13px; color: var(--body-text-color-subdued); margin-top: 10px;}
.pv-quick-lbl {font-size: 12px; font-weight: 700; color: var(--body-text-color-subdued); margin: 2px 0 4px;}
"""

EMPTY_STATE_HTML = (
    "<div class='pv-wrap'><div class='pv-steps'>"
    "<div class='pv-step'><div class='pv-step-n'>Step 1</div>"
    "<div class='pv-step-t'>Enter a claim in any script</div>"
    "<div class='pv-step-d'>Type or click a 1-click example in English, Hindi (Devanagari), Arabic (RTL), or Russian (Cyrillic).</div></div>"
    "<div class='pv-step'><div class='pv-step-n'>Step 2</div>"
    "<div class='pv-step-t'>Cross-lingual search &amp; rerank</div>"
    "<div class='pv-step-d'>BGE-M3 + hybrid RRF + multilingual cross-encoder search all 4 languages directly with no pre-translation.</div></div>"
    "<div class='pv-step'><div class='pv-step-n'>Step 3</div>"
    "<div class='pv-step-t'>Calibrated verdict or abstention</div>"
    "<div class='pv-step-d'>Returns Supports / Refutes / NEI with calibrated confidence — or safely abstains when evidence is missing or unsure.</div></div>"
    "</div></div>"
)

VERDICT_ICON = {"Supports": "✓", "Refutes": "✗", "Not Enough Info": "?", ABSTAIN_LABEL: "~", NO_EVIDENCE_LABEL: "∅"}
VERDICT_SHORT = {ABSTAIN_LABEL: "UNVERIFIED", NO_EVIDENCE_LABEL: "NO EVIDENCE FOUND"}
SOURCE_NAMES = {"curated_kb": "Fact KB", "xnli": "XNLI corpus"}
_DATE_PREFIX = re.compile(r"^\s*[^—\n]{0,30}\d[^—\n]{0,30}\s+—\s+")


def _short(verdict: str) -> str:
    return VERDICT_SHORT.get(verdict, verdict.upper())


def _source_label(src: str) -> str:
    src = str(src or "")
    if src.startswith("xfact"):
        return "X-FACT news"
    return SOURCE_NAMES.get(src, "Corpus")


def _clean_snippet(text: str) -> str:
    """Drop leading scraped dates such as '21 de mar. de 2020 — ' from X-FACT web snippets (display only)."""
    return _DATE_PREFIX.sub("", str(text)).strip()


def _plain_sentence(res: dict[str, Any]) -> str:
    verdict = res["verdict"]
    if res.get("no_relevant_evidence"):
        return ("This claim is outside what PolyVerity knows: nothing in its evidence index is close enough, "
                "so it does not guess.")
    if verdict == "Supports":
        return "The most relevant evidence backs this claim."
    if verdict == "Refutes":
        return "The most relevant evidence contradicts this claim."
    if verdict == "Not Enough Info":
        return "Related evidence was found, but it neither confirms nor contradicts the claim."
    lean = res.get("raw_pred_label", "")
    return (f"The model leans <b>{html.escape(lean)}</b> but is only {res['confidence']:.0%} sure, below the "
            f"{res['threshold']:.0%} needed, so it does not give a verdict.")


def _render_verdict_html(res: dict[str, Any]) -> str:
    verdict = res["verdict"]
    color = VERDICT_COLORS.get(verdict, "#34495E")
    lang = res["detected_lang"]
    dir_attr = "rtl" if lang == "ar" else "ltr"
    lang_name = LANG_NAMES.get(lang, lang)
    ver_tag = str(res.get("verifier_version", "v1")).upper()
    lat_ms = float(res.get("latency_ms", 0.0))
    lat_bit = f" · {ver_tag} · {lat_ms:.0f} ms" if lat_ms > 0 else f" · {ver_tag}"

    if res.get("no_relevant_evidence"):
        best_sc = float(res.get("best_evidence_score", 0.0))
        min_ev = float(res.get("min_evidence_score", MIN_EVIDENCE_SIMILARITY))
        meter = ""
        meta = (f"Detected language: <b>{html.escape(lang_name)}</b> · best match relevance "
                f"<b>{best_sc:.2f}</b>, needs {min_ev:.2f}{html.escape(lat_bit)}")
        scores = ""
    else:
        conf, tau = float(res["confidence"]), float(res["threshold"])
        meter = (
            f"<div class='pv-meter'><div class='fill' style='width:{conf * 100:.1f}%;background:{color};'></div>"
            f"<div class='tick' style='left:calc({tau * 100:.1f}% - 1px);' title='needed to give a verdict'></div></div>"
            f"<div class='pv-meter-lbl'><span>Confidence <b>{conf:.0%}</b></span>"
            f"<span>needed for a verdict: {tau:.0%}</span></div>"
        )
        ev0 = res["evidences"][0] if res.get("evidences") else None
        ev_bit = (f" · judged against <b>{html.escape(LANG_NAMES.get(ev0['lang'], ev0['lang']))}</b> evidence "
                  f"(relevance {ev0['score']:.2f})") if ev0 else ""
        meta = f"Detected language: <b>{html.escape(lang_name)}</b>{ev_bit}{html.escape(lat_bit)}"
        rows = "".join(
            f"<div class='pv-meter-lbl' style='margin-top:6px;'><span>{html.escape(k)}</span><span>{v:.1%}</span></div>"
            f"<div class='pv-meter' style='height:6px;margin:3px 0 0;'><div class='fill' style='height:6px;width:{v * 100:.1f}%;"
            f"background:{VERDICT_COLORS.get(k, '#555')};'></div></div>"
            for k, v in res["probabilities"].items()
        )
        scores = f"<details class='pv-more'><summary>Show all three scores</summary>{rows}</details>"

    local_note = ""
    expl = str(res.get("explanation", ""))
    if lang != "en" and "[EN]" in expl:
        local_txt = expl.split("[EN]")[0].strip()
        if local_txt:
            local_note = (f"<details class='pv-more'><summary>Explanation in {html.escape(lang_name)}</summary>"
                          f"<div dir='{dir_attr}' class='pv-ev-tr' style='font-size:14px;'>{html.escape(local_txt)}</div></details>")

    return (
        f"<div class='pv-wrap'><div class='pv-card pv-verdict' style='border-color:{color};'>"
        f"<div class='pv-row'><span class='pv-badge' style='background:{color};'>"
        f"<span>{VERDICT_ICON.get(verdict, '')}</span>{html.escape(_short(verdict))}</span></div>"
        f"<div dir='{dir_attr}' class='pv-claim'>“{html.escape(res['claim'])}”</div>"
        f"<div class='pv-sub'>{_plain_sentence(res)}</div>"
        f"{meter}<div class='pv-meta'>{meta}</div>{scores}{local_note}</div></div>"
    )


def _render_evidence_html(
    evidences: list[dict[str, Any]],
    best_score: float | None = None,
    min_score: float = MIN_EVIDENCE_SIMILARITY,
    source_map: dict[str, str] | None = None,
    user_lang: str = "en",
) -> str:
    if not evidences:
        return ""
    source_map = source_map or {}
    cards = []
    for idx, ev in enumerate(evidences, start=1):
        dir_ev = "rtl" if ev["lang"] == "ar" else "ltr"
        text = _clean_snippet(ev["text"])
        loc = _clean_snippet(ev.get("localized_text", ""))
        show_tr = bool(loc) and normalize_text(loc) != normalize_text(text)
        tr_dir = "rtl" if user_lang == "ar" else "ltr"
        tr_html = (f"<div dir='{tr_dir}' class='pv-ev-tr'>Translated to {html.escape(LANG_NAMES.get(user_lang, user_lang))}: "
                   f"{html.escape(loc)}</div>") if show_tr else ""
        used = "<span class='pv-chip used'>Primary evidence</span>" if idx == 1 else ""
        score = float(ev["score"])
        rerank_chip = (
            f"<span class='pv-chip'>Reranker {float(ev['rerank_score']):.2f}</span>"
            if ev.get("rerank_score") is not None
            else ""
        )
        cards.append(
            f"<div class='pv-card'><div class='pv-row'>{used}"
            f"<span class='pv-chip'>{html.escape(ev['lang'].upper())} · {html.escape(LANG_NAMES.get(ev['lang'], ev['lang']))}</span>"
            f"<span class='pv-chip'>{html.escape(_source_label(source_map.get(str(ev.get('doc_id')), '')))}</span>"
            f"{rerank_chip}"
            f"<span class='pv-rel'>relevance <span class='bar'><i style='width:{max(0.0, min(score, 1.0)) * 100:.0f}%'></i></span>"
            f"<b>{score:.2f}</b></span></div>"
            f"<div dir='{dir_ev}' class='pv-ev-text'>{html.escape(text)}</div>{tr_html}</div>"
        )
    return f"<div class='pv-wrap'><div class='pv-h'>Cross-lingual evidence ({len(evidences)})</div>{''.join(cards)}</div>"


def _render_multilang_html(res: dict[str, Any], translations: dict[str, str]) -> str:
    """The verdict shown in English, Hindi, Arabic and Russian side by side."""
    verdict = res["verdict"]
    color = VERDICT_COLORS.get(verdict, "#34495E")
    src = res["detected_lang"]
    show_conf = not res.get("no_relevant_evidence")
    cards = []
    for lang in LANGS:
        d = "rtl" if lang == "ar" else "ltr"
        word = MULTI_VERDICT_WORDS.get(verdict, {}).get(lang, _short(verdict))
        sentence = MULTI_SENTENCES.get(verdict, {}).get(lang, "")
        conf = f"<div class='pv-meta' dir='{d}'>{CONFIDENCE_WORD[lang]}: {float(res['confidence']):.0%}</div>" if show_conf else ""
        tag = f" · {ORIGINAL_WORD[lang]}" if lang == src else ""
        cards.append(
            f"<div class='pv-card' dir='{d}'><div class='pv-lang'>{html.escape(LANG_NAMES.get(lang, lang))}{html.escape(tag)}</div>"
            f"<div class='pv-ev-text'>“{html.escape(translations.get(lang, ''))}”</div>"
            f"<span class='pv-small-badge' style='background:{color};'>{VERDICT_ICON.get(verdict, '')} {html.escape(word)}</span>"
            f"<div class='pv-ev-text' style='font-size:14px;'>{html.escape(sentence)}</div>{conf}</div>"
        )
    return (f"<div class='pv-wrap'><div class='pv-h'>Verdict in all 4 languages</div>"
            f"<div class='pv-grid'>{''.join(cards)}</div></div>")


def _render_stress_html(out: dict[str, Any]) -> str:
    rows = out["rows"]

    def agree(labels: list[str]) -> int:
        return max(labels.count(x) for x in set(labels)) if labels else 0

    ours_labels = [r["ours_verdict"] if r["ours_verdict"] == NO_EVIDENCE_LABEL else r["ours_raw_label"] for r in rows]
    base_labels = [r["b1b_verdict"] for r in rows]
    n_ours, n_base, n = agree(ours_labels), agree(base_labels), len(rows)
    ver_lbl = str(out.get("verifier_version", "v1")).upper()
    ours_sub = "BGE-M3 + Reranker + mDeBERTa V2" if ver_lbl.startswith("V2") else "BGE-M3 retrieval + mDeBERTa"

    def summary(title: str, k: int, sub: str) -> str:
        ok = k == n
        col = "#1E8449" if ok else "#C0392B"
        return (f"<div class='pv-card' style='border-color:{col};border-width:2px;'>"
                f"<div class='pv-lang'>{html.escape(title)}</div>"
                f"<div class='pv-big' style='color:{col};'>{k}/{n} agree {'✓' if ok else '✗'}</div>"
                f"<div class='pv-meta'>{html.escape(sub)}</div></div>")

    head = (f"<div class='pv-summary'>{summary('PolyVerity', n_ours, ours_sub)}"
            f"{summary('Keyword baseline (B1b)', n_base, 'BM25 retrieval + TF-IDF classifier')}</div>")
    cards = []
    for r, lab in zip(rows, ours_labels):
        shown = r["ours_verdict"]  # what the user sees: UNVERIFIED when below the threshold
        color = VERDICT_COLORS.get(shown, "#34495E")
        d = "rtl" if r["lang"] == "ar" else "ltr"
        conf = "" if shown == NO_EVIDENCE_LABEL else f" · {float(r['ours_confidence']):.0%}"
        abst = f"leans {lab}" if shown == ABSTAIN_LABEL else ""
        ev_lang = r.get("top_evidence_lang", "none")
        ev_txt = ("no evidence" if ev_lang == "none" else
                  f"evidence: {html.escape(LANG_NAMES.get(ev_lang, ev_lang))}, relevance {float(r['top_evidence_score']):.2f}")
        cards.append(
            f"<div class='pv-card'><div class='pv-lang'>{html.escape(r['language_name'])}{' · original' if r.get('is_source') else ''}</div>"
            f"<div dir='{d}' class='pv-ev-text'>{html.escape(r['translated_claim'])}</div>"
            f"<span class='pv-small-badge' style='background:{color};'>{VERDICT_ICON.get(shown, '')} {html.escape(_short(shown))}{conf}</span>"
            f"<div class='pv-meta'>{abst.strip()}{' · ' if abst else ''}{ev_txt}</div>"
            f"<div class='pv-meta'>Baseline says: <b>{html.escape(r['b1b_verdict'])}</b></div></div>"
        )
    return f"<div class='pv-wrap'>{head}<div class='pv-h'>Verdict per language</div><div class='pv-grid'>{''.join(cards)}</div></div>"


def build_gradio_app(engine: Any) -> Any:
    import gradio as gr

    corpus = getattr(engine, "corpus_df", None)
    source_map: dict[str, str] = {}
    if corpus is not None and "source" in getattr(corpus, "columns", []):
        source_map = dict(zip(corpus["doc_id"].astype(str), corpus["source"].astype(str)))

    ver_tag = str(getattr(engine, "verifier_version", "v1")).upper()
    reranker_pill = "BGE-M3 + Cross-Encoder Reranker" if getattr(engine, "has_reranker", False) else "BGE-M3 Cross-Lingual RAG"

    def _all_languages(res: dict[str, Any]) -> str:
        src = res["detected_lang"]
        try:
            translations = {lang: engine.translate_claim(res["claim"], src, lang) for lang in LANGS}
        except Exception as exc:  # translation must never break the verdict
            print(f"[WARN] all-language panel skipped: {exc}")
            return ""
        return _render_multilang_html(res, translations)

    def run_tab1(claim_text: str, threshold: float, min_ev_score: float) -> tuple[str, str, str]:
        if not normalize_text(claim_text):
            return EMPTY_STATE_HTML, "", ""
        res = engine.fact_check(claim_text, threshold=threshold, min_evidence_score=min_ev_score)
        return _render_verdict_html(res), _all_languages(res), _render_evidence_html(
            res["evidences"],
            best_score=res.get("best_evidence_score"),
            min_score=float(min_ev_score),
            source_map=source_map,
            user_lang=res["detected_lang"],
        )

    def run_tab2(en_claim: str, threshold: float, min_ev_score: float) -> str:
        if not normalize_text(en_claim):
            return "<div class='pv-wrap'><div class='pv-card'>Type a claim first (English, Hindi, Arabic or Russian).</div></div>"
        return _render_stress_html(engine.stress_test_4lang(en_claim, threshold=threshold, min_evidence_score=min_ev_score))

    def _make_quick_handler(item: dict[str, str]):
        def _handler(threshold: float, min_ev_score: float) -> tuple[str, str, str, str, str]:
            v_html, m_html, e_html = run_tab1(item["claim"], threshold, min_ev_score)
            return item["claim"], item["en_seed"], v_html, m_html, e_html
        return _handler

    # CSS is injected through an HTML block so it works the same on Gradio 5 and 6.
    with gr.Blocks(title="PolyVerity — Cross-Lingual Fact-Checking") as demo:
        gr.HTML(
            f"<style>{UI_CSS}</style>"
            f"<div class='pv-wrap pv-hero'>"
            f"<div class='pv-title'>PolyVerity</div>"
            f"<div class='pv-tagline'>Translation-free cross-lingual fact verification across "
            f"<b>English, Hindi, Arabic, and Russian</b> — with cross-encoder evidence reranking and calibrated abstention.</div>"
            f"<div class='pv-pills'>"
            f"<span class='pv-pill accent'>4 Scripts · EN · HI · AR · RU</span>"
            f"<span class='pv-pill'>{html.escape(reranker_pill)}</span>"
            f"<span class='pv-pill'>Verifier {html.escape(ver_tag)} · Per-Lang Calibrated</span>"
            f"</div></div>"
        )
        with gr.Tabs():
            with gr.Tab("Fact-check a claim"):
                with gr.Row():
                    claim_box = gr.Textbox(
                        lines=2,
                        value=CURATED_DEMO_CLAIMS[0]["claim"],
                        label="Enter a claim in English, Hindi, Arabic, or Russian",
                        placeholder="e.g. Drinking hot water cures COVID-19",
                        scale=5,
                    )
                    verify_btn = gr.Button("Check claim", variant="primary", size="lg", scale=1)
                gr.HTML("<div class='pv-quick-lbl'>1-click demo claims:</div>")
                quick_btns: list[tuple[Any, dict[str, str]]] = []
                with gr.Row():
                    for item in CURATED_DEMO_CLAIMS:
                        btn = gr.Button(item["pill"], size="sm", variant="secondary")
                        quick_btns.append((btn, item))
                verdict_out = gr.HTML(value=EMPTY_STATE_HTML)
                multilang_out = gr.HTML()
                evidence_out = gr.HTML()

            with gr.Tab("Same claim, 4 languages"):
                gr.Markdown(
                    "Type one claim in **English, Hindi, Arabic or Russian**. PolyVerity translates it into the other three "
                    "languages and verifies each version independently — testing whether the verdict stays "
                    "**consistent across all four scripts**."
                )
                with gr.Row():
                    en_seed_box = gr.Textbox(lines=2, value=CURATED_DEMO_CLAIMS[0]["en_seed"], label="Claim (English, Hindi, Arabic or Russian)", scale=4)
                    stress_btn = gr.Button("Run 4-language test", variant="primary", size="lg", scale=1)
                stress_out = gr.HTML()

        with gr.Accordion("Advanced settings", open=False):
            with gr.Row():
                thresh_slider = gr.Slider(
                    minimum=0.35, maximum=0.95, value=float(engine.default_threshold), step=0.01,
                    label="Confidence needed to give a verdict (tau)",
                    info="Below this, PolyVerity answers UNVERIFIED instead of guessing.",
                )
                min_ev_slider = gr.Slider(
                    minimum=0.40, maximum=0.85, value=float(MIN_EVIDENCE_SIMILARITY), step=0.01,
                    label="Minimum evidence relevance",
                    info="If no evidence is at least this similar, the claim is treated as out of scope.",
                )
        gr.Markdown(
            f"<div style='font-size:12px;opacity:.75;margin-top:8px;'>Hybrid BGE-M3 + BM25 RRF &amp; bge-reranker-v2-m3 · "
            f"mDeBERTa-v3 ({ver_tag}) with calibrated confidence · NLLB-200 localization · runs locally, zero external APIs</div>"
        )

        verify_btn.click(fn=run_tab1, inputs=[claim_box, thresh_slider, min_ev_slider], outputs=[verdict_out, multilang_out, evidence_out])
        claim_box.submit(fn=run_tab1, inputs=[claim_box, thresh_slider, min_ev_slider], outputs=[verdict_out, multilang_out, evidence_out])
        for btn, item in quick_btns:
            btn.click(
                fn=_make_quick_handler(item),
                inputs=[thresh_slider, min_ev_slider],
                outputs=[claim_box, en_seed_box, verdict_out, multilang_out, evidence_out],
            )
        stress_btn.click(fn=run_tab2, inputs=[en_seed_box, thresh_slider, min_ev_slider], outputs=[stress_out])
        en_seed_box.submit(fn=run_tab2, inputs=[en_seed_box, thresh_slider, min_ev_slider], outputs=[stress_out])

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
