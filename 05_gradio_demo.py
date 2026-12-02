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
        "pill": "हिन्दी — Does hot water cure COVID?",
        "claim": "WHO ने कहा है कि रोज़ सुबह गर्म पानी पीने से COVID-19 वायरस पूरी तरह खत्म हो जाता है।",
        "en_seed": "The World Health Organization stated that drinking hot water every morning completely cures COVID-19.",
    },
    {
        "title": "2. Russian Mixed-Script Vaccine Claim (COVID-19 вакцина)",
        "pill": "Русский — Microchips in vaccines?",
        "claim": "COVID-19 вакцина содержит микрочипы, которые отслеживают местоположение каждого человека.",
        "en_seed": "The COVID-19 vaccine contains microchips that track every person's location.",
    },
    {
        "title": "3. Arabic RTL Geography Fact (Oceans 71%)",
        "pill": "العربية — Oceans cover 71% of Earth?",
        "claim": "تغطي المحيطات حوالي 71 بالمئة من سطح الأرض.",
        "en_seed": "Oceans cover about 71 percent of Earth's surface.",
    },
    {
        "title": "4. Space Myth: Great Wall Visible from the Moon",
        "pill": "English — Great Wall visible from the Moon?",
        "claim": "The Great Wall of China is clearly visible from the Moon with the naked eye.",
        "en_seed": "The Great Wall of China is clearly visible from the Moon with the naked eye.",
    },
    {
        "title": "5. Astronomy Fact: Brightest Star (Sirius)",
        "pill": "English — Is Sirius the brightest star?",
        "claim": "Sirius is the brightest star in the night sky.",
        "en_seed": "Sirius is the brightest star in the night sky.",
    },
    {
        "title": "6. Out-of-Scope Claim (< 0.60 Relevance Gate)",
        "pill": "English — Purple penguins (nonsense test)",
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

# High-contrast verdict colours (white text on each passes WCAG AA); always paired with an icon + word.
VERDICT_COLORS = {
    "Supports": "#166534",
    "Refutes": "#b91c1c",
    "Not Enough Info": "#1d4ed8",
    ABSTAIN_LABEL: "#92400e",
    NO_EVIDENCE_LABEL: "#44403c",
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

    def translate(self, text: str, src_lang: str = "auto", tgt_lang: str = "en") -> dict[str, Any]:
        """Stub translation (no NLLB loaded): marks the text so the UI flow can be tested offline."""
        t0 = time.perf_counter()
        norm = normalize_text(text)
        src = detect_lang(norm) if src_lang in (None, "", "auto") else src_lang
        out = norm if src == tgt_lang else f"[Stub {LANG_NAMES.get(tgt_lang, tgt_lang)}] {norm}"
        return {"mode": "stub", "source_text": norm, "src_lang": src, "tgt_lang": tgt_lang, "translation": out,
                "engine": "stub (NLLB-200 loads in live mode)", "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1)}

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

    def translate(self, text: str, src_lang: str = "auto", tgt_lang: str = "en") -> dict[str, Any]:
        """Translate between EN / HI / AR / RU with the project's NLLB-200 translator (cached on disk)."""
        t0 = time.perf_counter()
        norm = normalize_text(text)
        src = detect_lang(norm) if src_lang in (None, "", "auto") else src_lang
        out = self.translate_claim(norm, src, tgt_lang)
        return {"mode": "live", "source_text": norm, "src_lang": src, "tgt_lang": tgt_lang, "translation": out,
                "engine": "NLLB-200 (distilled 600M)", "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1)}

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
# UI / UX: "The PolyVerity Times" — an open broadsheet you read, swipe and turn
# ---------------------------------------------------------------------------
# Design notes:
#  * Every page is a cream newspaper sheet lying on a dark desk; all text is black ink on paper (very high
#    contrast), serif body type at 19-22px, so it reads comfortably for every age group.
#  * Navigation is client-side: choosing a section plays a 3D page-turn, then the next page settles in.
#  * Verdicts land as rubber stamps (colour + symbol + plain words), so they are clear even without colour.
UI_FONTS_HEAD = (
    "<link rel='preconnect' href='https://fonts.googleapis.com'>"
    "<link rel='preconnect' href='https://fonts.gstatic.com' crossorigin>"
    "<link rel='stylesheet' href='https://fonts.googleapis.com/css2?"
    "family=UnifrakturMaguntia&family=Anton&family=Libre+Baskerville:ital,wght@0,400;0,700;1,700&family=Playfair+Display:ital,wght@0,700;0,900;1,700"
    "&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;0,8..60,700;1,8..60,400"
    "&family=Oswald:wght@500;700&family=Noto+Serif+Devanagari:wght@400;600;700"
    "&family=Noto+Naskh+Arabic:wght@400;600;700&display=swap'>"
)

# Runs once on page load: forces the light paper look and installs the page-turning navigator.
UI_APP_JS = """
() => {
  const dropDark = () => { document.body.classList.remove('dark');
    document.querySelectorAll('.dark').forEach(e => e.classList.remove('dark')); };
  dropDark(); setTimeout(dropDark, 300);
  if (window.__pvInstalled) return; window.__pvInstalled = true;

  /* ---- Motion: one progress value p (0..1) drives everything, eased with the same curve the Thryd app
     uses in framer-motion: cubic-bezier(0.22, 1, 0.36, 1). ---- */
  const bezier = (x1, y1, x2, y2) => {
    const A = (a, b) => 1 - 3 * b + 3 * a, B = (a, b) => 3 * b - 6 * a, C = a => 3 * a;
    const calc = (t, a, b) => ((A(a, b) * t + B(a, b)) * t + C(a)) * t;
    const slope = (t, a, b) => 3 * A(a, b) * t * t + 2 * B(a, b) * t + C(a);
    return x => {
      if (x <= 0) return 0; if (x >= 1) return 1;
      let t = x;
      for (let i = 0; i < 8; i++) { const s = slope(t, x1, x2); if (Math.abs(s) < 1e-6) break; t -= (calc(t, x1, x2) - x) / s; }
      let lo = 0, hi = 1;
      for (let i = 0; i < 20 && Math.abs(calc(t, x1, x2) - x) > 1e-5; i++) {
        if (calc(t, x1, x2) < x) lo = t; else hi = t; t = (lo + hi) / 2; }
      return calc(t, y1, y2);
    };
  };
  const EASE = bezier(0.22, 1, 0.36, 1);          // Thryd's curve: snapping home after a drag / swipe
  const EASE_TURN = bezier(0.6, 0.02, 0.3, 1);     // full page turn: gentle lift, smooth sweep, soft landing
  const animate = (from, to, ms, onUpdate, ease = EASE) => new Promise(res => {
    const t0 = performance.now();
    const frame = now => { const k = Math.min(1, (now - t0) / ms); onUpdate(from + (to - from) * ease(k));
      if (k < 1) requestAnimationFrame(frame); else res(); };
    requestAnimationFrame(frame);
  });

  const ORDER = ['cover', 'check', 'world', 'translate', 'guide'];
  const spread = id => document.getElementById('pv-spread-' + id);
  const pagesOf = el => [el.querySelector('.np-left'), el.querySelector('.np-right')];
  const host = () => document.querySelector('.gradio-container') || document.body;
  const narrow = () => window.innerWidth < 900;
  let current = 'cover', busy = false;

  /* A newspaper never scrolls: each page is scaled (CSS zoom) just enough for its content to fit the sheet. */
  const fitPage = pg => {
    if (narrow()) { pg.style.removeProperty('--fit'); return; }
    pg.style.setProperty('--fit', '1');
    for (let i = 0; i < 3; i++) {
      const need = pg.scrollHeight, have = pg.clientHeight;
      if (need <= have + 1) break;
      const cur = parseFloat(pg.style.getPropertyValue('--fit')) || 1;
      pg.style.setProperty('--fit', Math.max(0.78, cur * (have / need) * 0.995).toFixed(4));
    }
  };
  const fitAll = () => document.querySelectorAll('.np-spread.pv-active .np-page, #pv-spread-cover:not(.pv-inactive) .np-page').forEach(fitPage);
  let fitQueued = false;
  const queueFit = () => { if (fitQueued) return; fitQueued = true; requestAnimationFrame(() => { fitQueued = false; fitAll(); }); };
  window.addEventListener('resize', queueFit);
  new MutationObserver(muts => { if (muts.some(m => !(m.target.closest && m.target.closest('.np-leaf, .np-under, .np-rail')))) queueFit(); })
    .observe(document.body, { childList: true, subtree: true, characterData: true });
  if (document.fonts) document.fonts.ready.then(queueFit);

  const show = id => { ORDER.forEach(p => { const el = spread(p); if (!el) return;
    el.classList.toggle('pv-active', p === id); el.classList.toggle('pv-inactive', p !== id); }); fitAll(); };

  const layer = (cls, left, top, w, h) => { const d = document.createElement('div'); d.className = cls;
    Object.assign(d.style, { left: left + 'px', top: top + 'px', width: w + 'px', height: h + 'px' }); return d; };
  const cloneOf = (src, W, H, x, y) => {
    const c = src.cloneNode(true); c.removeAttribute('id'); c.querySelectorAll('[id]').forEach(n => n.removeAttribute('id'));
    c.classList.add('np-clone'); c.classList.remove('np-settle-f', 'np-settle-b');
    Object.assign(c.style, { position: 'absolute', left: (-x) + 'px', top: (-y) + 'px', height: (src.offsetHeight || H) + 'px',
      margin: '0', transform: 'none', opacity: '1', visibility: 'visible' });
    ['width', 'max-width', 'min-width'].forEach(k => c.style.setProperty(k, k === 'width' ? W + 'px' : (k === 'max-width' ? 'none' : '0'), 'important'));
    c.style.setProperty('flex', 'none', 'important');
    return c; };
  const syncScroll = (clone, src) => { if (src.scrollTop) clone.scrollTop = src.scrollTop; };

  /* A newsprint leaf made of N vertical strips chained together: each strip hinges on the previous one, so the
     sheet BENDS (the free edge trails behind) instead of turning as one stiff board. Faces carry slices of the
     page clones; per-strip shading follows the curve. */
  function buildLeaf(rect, H, fwd, liftEl, landEl, offY) {
    const N = 10, W = rect.width, w = W / N;
    const leaf = layer('np-leaf', rect.left, rect.top, W, H);
    leaf.style.perspective = '2400px';
    leaf.style.perspectiveOrigin = fwd ? '0% 50%' : '100% 50%';
    const strips = []; let parent = leaf;
    for (let i = 0; i < N; i++) {
      const st = document.createElement('div'); st.className = 'np-strip';
      const left = i === 0 ? (fwd ? 0 : W - w) : (fwd ? w : -w);
      Object.assign(st.style, { left: left + 'px', top: '0px', width: (w + 0.8) + 'px', height: H + 'px',
        transformOrigin: fwd ? 'left center' : 'right center' });
      const fx = fwd ? i * w : W - (i + 1) * w, bx = fwd ? W - (i + 1) * w : i * w;
      const mk = (src, x, y, back) => { const f = document.createElement('div'); f.className = 'np-face' + (back ? ' np-back' : '');
        const c = cloneOf(src, W, H, x, y); f.appendChild(c); syncScroll(c, src);
        const sh = document.createElement('div'); sh.className = 'np-shade'; f.appendChild(sh); st.appendChild(f); return sh; };
      const fs = mk(liftEl, fx, offY, false), bs = landEl ? mk(landEl, bx, 0, true) : null;
      parent.appendChild(st); strips.push({ st, fs, bs }); parent = st;
    }
    // base angle (deg, signed) + how far the free edge lags behind (deg)
    const pose = (base, lag, lift) => {
      const s = fwd ? -1 : 1, k = lag / (N - 1);
      strips.forEach((t, i) => {
        const rel = i === 0 ? base : -s * k * (0.6 + 0.8 * i / (N - 1));
        t.st.style.transform = i === 0 ? `translateZ(${lift}px) rotateY(${rel}deg)` : `rotateY(${rel}deg)`;
        let cum = base; for (let j = 1; j <= i; j++) cum += -s * k * (0.6 + 0.8 * j / (N - 1));
        const a = Math.abs(cum) * Math.PI / 180, sh = Math.pow(Math.abs(Math.sin(a)), 1.4);
        t.fs.style.opacity = (Math.abs(cum) < 90 ? sh * 0.38 : 0).toFixed(3);
        if (t.bs) t.bs.style.opacity = (Math.abs(cum) >= 90 ? sh * 0.32 : 0).toFixed(3);
      });
    };
    return { leaf, pose };
  }

  function finishTurn(set, target, fwd, cleanup, landSpread) {
    return async p0 => {
      if (p0 < 0.02) await animate(0, 1, 1250, set, EASE_TURN);
      else await animate(p0, 1, 450 + 500 * (1 - p0), set);
      cleanup(); current = target; settle(landSpread, fwd); refreshChrome();
    };
  }

  /* Turning between two-page spreads (and phone single pages) */
  function prepare(target) {
    if (!narrow() && (current === 'cover' || target === 'cover')) return prepareCover(target);
    const fwd = ORDER.indexOf(target) > ORDER.indexOf(current), s = fwd ? -1 : 1, single = narrow();
    const cur = spread(current), nxt = spread(target), [cL, cR] = pagesOf(cur);
    const lift = single ? (cL || cur) : (fwd ? cR : cL), keep = single ? null : (fwd ? cL : cR);
    const r = lift.getBoundingClientRect(), rk = keep ? keep.getBoundingClientRect() : null;
    const top = Math.max(r.top, 0), offY = top - r.top;
    const H = Math.max(160, Math.min(window.innerHeight - top, Math.max(r.bottom, rk ? rk.bottom : 0) - top));

    let under = null;
    if (keep) { under = layer('np-under', rk.left, top, rk.width, H); const c = cloneOf(keep, rk.width, H, 0, offY);
      under.appendChild(c); syncScroll(c, keep); }
    const cast = layer('np-cast', r.left, top, r.width, H);
    cast.style.background = `linear-gradient(${fwd ? 'to right' : 'to left'}, rgba(20,12,4,.5), rgba(20,12,4,0) 70%)`;
    show(target);
    const [nL, nR] = pagesOf(nxt), land = single ? null : (fwd ? nL : nR);
    const { leaf, pose } = buildLeaf({ left: r.left, top, width: r.width }, H, fwd, lift, land, offY);
    const h = host(); h.appendChild(cast); if (under) h.appendChild(under); h.appendChild(leaf);

    const set = p => {
      const q = single ? p * 0.6 : p, curl = Math.sin(q * Math.PI);
      pose(s * 180 * q, 70 * curl, 30 * curl);
      cast.style.opacity = (single ? curl : (q < 0.5 ? curl : 0)).toFixed(3);
      if (under) under.style.filter = `brightness(${1 - Math.max(0, q - 0.5) * 0.3})`;
      if (single) leaf.style.opacity = String(1 - Math.max(0, (p - 0.55) / 0.45));
    };
    set(0);
    const cleanup = () => { leaf.remove(); cast.remove(); if (under) under.remove(); };
    return { fwd, set, finish: finishTurn(set, target, fwd, cleanup, nxt),
      cancel: async p0 => { await animate(p0, 0, 280 + 320 * p0, set); show(current); cleanup(); } };
  }

  /* Opening the folded cover: it slides from the centre onto the right half, then turns over the fold and lands as
     the left page of the spread underneath. Closing plays the same motion backwards. */
  function prepareCover(target) {
    const opening = current === 'cover';
    const spreadId = opening ? target : current;
    const cover = spread('cover').querySelector('.np-page'), sp = spread(spreadId);
    show(spreadId); sp.style.visibility = 'hidden';
    const [L, R] = pagesOf(sp); const rR = R.getBoundingClientRect(), H = rR.height, top = Math.max(rR.top, 0);
    const rS = sp.getBoundingClientRect();
    show(current); sp.style.visibility = '';
    // the closed cover sits centred on the desk with the same size as one page (works even while it is hidden)
    const dx = (rS.left + (rS.width - rR.width) / 2) - rR.left;
    const { leaf, pose } = buildLeaf({ left: rR.left, top, width: rR.width }, H, true, cover, L, 0);
    const cast = layer('np-cast', rR.left, top, rR.width, H);
    cast.style.background = 'linear-gradient(to right, rgba(20,12,4,.5), rgba(20,12,4,0) 70%)';
    show(spreadId); sp.classList.add('np-opening');
    const h = host(); h.appendChild(cast); h.appendChild(leaf);
    const SLIDE = 0.28;
    const setOpen = u => {          // u: 0 = closed cover in the centre, 1 = fully open spread
      const a = Math.min(1, u / SLIDE), slide = 1 - (1 - a) * (1 - a) * (1 - a);
      leaf.style.transform = `translateX(${dx * (1 - slide)}px)`;
      sp.style.setProperty('--np-open', u >= SLIDE ? '1' : '0');
      const q = Math.max(0, (u - SLIDE) / (1 - SLIDE)), curl = Math.sin(q * Math.PI);
      pose(-180 * q, 60 * curl, 26 * curl);
      cast.style.opacity = (q < 0.5 ? curl : 0).toFixed(3);
    };
    const set = p => setOpen(opening ? p : 1 - p);
    set(0);
    const cleanup = () => { leaf.remove(); cast.remove(); sp.classList.remove('np-opening'); sp.style.removeProperty('--np-open'); };
    const landTarget = opening ? spreadId : 'cover';
    return { fwd: opening, set,
      finish: async p0 => {
        if (p0 < 0.02) await animate(0, 1, 1500, set, EASE_TURN); else await animate(p0, 1, 500 + 600 * (1 - p0), set);
        cleanup(); show(landTarget); current = landTarget; settle(spread(landTarget), opening); refreshChrome(); },
      cancel: async p0 => { await animate(p0, 0, 300 + 350 * p0, set); cleanup(); show(current); } };
  }

  function settle(sp, fwd) {
    if (!sp) return;
    const [L, R] = pagesOf(sp), el = (narrow() || !L) ? sp : (fwd ? L : R), cls = fwd ? 'np-settle-f' : 'np-settle-b';
    if (!el) return; el.classList.add(cls); setTimeout(() => el.classList.remove(cls), 700);
  }

  const neighbour = dir => ORDER[ORDER.indexOf(current) + dir];
  window.pvDebugTurn = target => prepare(target);   // used only by automated visual checks
  window.pvGo = async target => {
    if (busy || !target || target === current || !spread(target)) return;
    busy = true; hideHint();
    try { const t = prepare(target); await t.finish(0); } finally { busy = false; }
  };

  /* ---- Drag / touch swipe: the leaf follows the pointer, then eases home ---- */
  let drag = null;
  const NO_SWIPE = 'input, textarea, button, select, a, summary, label, [role=slider], .np-noswipe, .gradio-slider';
  document.addEventListener('pointerdown', e => {
    if (busy || e.button > 0 || !e.target.closest('.np-spread') || e.target.closest(NO_SWIPE)) return;
    drag = { x: e.clientX, y: e.clientY, id: e.pointerId, turn: null, p: 0, hist: [] };
  });
  document.addEventListener('pointermove', e => {
    if (!drag || e.pointerId !== drag.id) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (!drag.turn) {
      if (Math.abs(dy) > 26 && Math.abs(dy) > Math.abs(dx)) { drag = null; return; }
      if (Math.abs(dx) < 12) return;
      const target = neighbour(dx < 0 ? 1 : -1);
      if (!target) { drag = null; return; }
      busy = true; hideHint(); window.getSelection()?.removeAllRanges(); document.body.classList.add('np-dragging');
      drag.turn = prepare(target); drag.w = narrow() ? window.innerWidth : window.innerWidth / 2;
    }
    drag.p = Math.max(0, Math.min(1, (drag.turn.fwd ? -dx : dx) / (drag.w * 1.25)));
    drag.hist.push([performance.now(), e.clientX]); if (drag.hist.length > 6) drag.hist.shift();
    drag.turn.set(drag.p); e.preventDefault();
  }, { passive: false });
  const endDrag = async e => {
    if (!drag || (e && e.pointerId !== drag.id)) return;
    const d = drag; drag = null; document.body.classList.remove('np-dragging');
    if (!d.turn) return;
    const [t0, x0] = d.hist[0] || [0, 0], [t1, x1] = d.hist[d.hist.length - 1] || [1, 0];
    const v = (x1 - x0) / Math.max(1, t1 - t0), fling = d.turn.fwd ? v < -0.35 : v > 0.35;
    try { if (d.p > 0.33 || (fling && d.p > 0.03)) await d.turn.finish(d.p); else await d.turn.cancel(d.p); }
    finally { busy = false; }
  };
  document.addEventListener('pointerup', endDrag); document.addEventListener('pointercancel', endDrag);

  /* ---- Laptop trackpad two-finger swipe (horizontal wheel), scrubbed live like the Thryd deck ---- */
  let wheel = null, wheelTimer = 0;
  document.addEventListener('wheel', e => {
    if (!e.target.closest('.np-spread') || Math.abs(e.deltaX) <= Math.abs(e.deltaY)) return;
    if (busy && !wheel) return;
    e.preventDefault();
    if (!wheel) {
      if (Math.abs(e.deltaX) < 4) return;
      const target = neighbour(e.deltaX > 0 ? 1 : -1); if (!target) return;
      busy = true; hideHint(); wheel = { acc: 0, turn: prepare(target), w: narrow() ? window.innerWidth : window.innerWidth / 2 };
    }
    wheel.acc += wheel.turn.fwd ? e.deltaX : -e.deltaX;
    wheel.p = Math.max(0, Math.min(1, wheel.acc / (wheel.w * 0.9)));
    wheel.turn.set(wheel.p);
    clearTimeout(wheelTimer);
    wheelTimer = setTimeout(async () => { const w = wheel; wheel = null;
      try { if (w.p > 0.18) await w.turn.finish(w.p); else await w.turn.cancel(w.p); } finally { busy = false; } }, 120);
  }, { passive: false });

  /* ---- Keyboard, index links, edge arrows and the swipe hint ---- */
  document.addEventListener('keydown', e => {
    if (e.target.closest && e.target.closest('input, textarea, select, [contenteditable]')) return;
    if (e.key === 'ArrowRight') window.pvGo(neighbour(1));
    if (e.key === 'ArrowLeft') window.pvGo(neighbour(-1));
    if (e.key === 'Enter' && e.target.closest && e.target.closest('[data-pv-go]')) window.pvGo(e.target.closest('[data-pv-go]').getAttribute('data-pv-go'));
  });
  document.addEventListener('click', e => {
    const t = e.target.closest('[data-pv-go]'); if (t) { e.preventDefault(); window.pvGo(t.getAttribute('data-pv-go')); }
  });
  const hint = document.createElement('div'); hint.className = 'np-hint';
  hint.innerHTML = "<span class='hand'>☞</span> Swipe or drag the paper to turn the page &nbsp;·&nbsp; ← → keys work too";
  document.body.appendChild(hint);
  function hideHint() { hint.classList.add('gone'); }
  function refreshChrome() {}

  /* ---- Opening ceremony: a rolled paper tied with a red ribbon is delivered, untied and unrolled into the cover,
     then the little papers are thrown out onto the piles at both sides. Click anywhere to skip. ---- */
  const SMOOTH = 'cubic-bezier(.22,1,.36,1)';
  async function playIntro() {
    const cover = document.querySelector('#pv-spread-cover .np-coverpage');
    if (!cover || window.__pvIntroDone) { document.body.classList.add('pv-cover-shown', 'pv-ready'); return; }
    window.__pvIntroDone = true;
    busy = true;
    const anims = []; let skipped = false;
    const run = (el, frames, opts) => { const a = el.animate(frames, Object.assign({ fill: 'both' }, opts)); anims.push(a); return a.finished.catch(() => {}); };
    const skip = () => { skipped = true; anims.forEach(a => { try { a.finish(); } catch (e) {} }); };
    document.addEventListener('pointerdown', skip, { once: true });

    const rc = cover.getBoundingClientRect();
    const cx = rc.left + rc.width / 2, cyC = rc.top + rc.height / 2;
    const foldH = Math.round(Math.max(150, rc.height * 0.27)), half = foldH / 2;
    const stage = document.createElement('div'); stage.className = 'np-intro';
    stage.innerHTML = `
      <div class='np-fold' style='width:${rc.width}px;height:${foldH}px;left:${rc.left}px;top:${cyC - half}px'>
        <div class='np-flap top'><div class='mast'>The PolyVerity Times</div><div class='rule'></div></div>
        <div class='np-flap bot'><div class='lines'></div></div>
        <div class='np-ribbon'>
          <div class='band'></div>
          <div class='loop l'></div><div class='loop r'></div>
          <div class='tail l'></div><div class='tail r'></div>
          <div class='knot'></div>
        </div>
      </div>
      <div class='np-intro-caption'>Today's edition has arrived</div>`;
    document.body.appendChild(stage);
    const fold = stage.querySelector('.np-fold');
    const q = sel => stage.querySelector(sel), cap = q('.np-intro-caption');
    const fTop = q('.np-flap.top'), fBot = q('.np-flap.bot');

    // 1. delivery: the folded paper is tossed onto the desk and settles with a soft bounce
    run(cap, [{ opacity: 0, transform: 'translate(-50%, 10px)' }, { opacity: 1, transform: 'translate(-50%, 0)' }], { duration: 600, delay: 300, easing: SMOOTH });
    await run(fold, [
      { transform: 'translateY(-75vh) rotate(-16deg) scale(.9)', opacity: 0 },
      { transform: 'translateY(16px) rotate(2.5deg) scale(1)', opacity: 1, offset: .7 },
      { transform: 'translateY(-5px) rotate(-.8deg)', offset: .86 },
      { transform: 'translateY(0) rotate(0deg)', opacity: 1 }], { duration: 950, easing: 'cubic-bezier(.3,.7,.3,1)' });
    if (!skipped) await new Promise(r => setTimeout(r, 350));

    // 2. untie: bow loops spin loose, tails drop, the band slips off
    await Promise.all([
      run(q('.loop.l'), [{ transform: 'rotate(-35deg)', opacity: 1 }, { transform: 'translate(-60px,-70px) rotate(-260deg) scale(.4)', opacity: 0 }], { duration: 800, easing: SMOOTH }),
      run(q('.loop.r'), [{ transform: 'rotate(35deg)', opacity: 1 }, { transform: 'translate(60px,-70px) rotate(260deg) scale(.4)', opacity: 0 }], { duration: 800, easing: SMOOTH }),
      run(q('.knot'), [{ transform: 'scale(1)', opacity: 1 }, { transform: 'scale(0)', opacity: 0 }], { duration: 500, delay: 150, easing: SMOOTH }),
      run(q('.tail.l'), [{ transform: 'rotate(18deg)', opacity: 1 }, { transform: 'translate(-30px,180px) rotate(70deg)', opacity: 0 }], { duration: 900, delay: 120, easing: 'cubic-bezier(.5,0,.75,0)' }),
      run(q('.tail.r'), [{ transform: 'rotate(-18deg)', opacity: 1 }, { transform: 'translate(30px,180px) rotate(-70deg)', opacity: 0 }], { duration: 900, delay: 120, easing: 'cubic-bezier(.5,0,.75,0)' }),
      run(q('.band'), [{ transform: 'translateY(0) scaleY(1)', opacity: 1 }, { transform: 'translateY(170px) scaleY(.6)', opacity: 0 }], { duration: 850, delay: 350, easing: 'cubic-bezier(.5,0,.75,0)' }),
      run(cap, [{ opacity: 1 }, { opacity: 0 }], { duration: 500, delay: 300 }),
    ]);
    if (!skipped) await new Promise(r => setTimeout(r, 200));

    // 3. unfold: the paper opens from the middle crease towards both ends at once
    const D = rc.height / 2, OPEN = 1300, EASE_OPEN = 'cubic-bezier(.5,.05,.25,1)';
    document.body.classList.add('pv-unrolling');
    await Promise.all([
      run(cover, [{ clipPath: 'inset(50% 0 50% 0)' }, { clipPath: 'inset(0% 0 0% 0)' }], { duration: OPEN, easing: EASE_OPEN }),
      run(fTop, [
        { transform: 'translateY(0) perspective(900px) rotateX(0deg)', opacity: 1 },
        { transform: `translateY(${-D * 0.9}px) perspective(900px) rotateX(58deg)`, opacity: 1, offset: .88 },
        { transform: `translateY(${-D}px) perspective(900px) rotateX(78deg)`, opacity: 0 }], { duration: OPEN, easing: EASE_OPEN }),
      run(fBot, [
        { transform: 'translateY(0) perspective(900px) rotateX(0deg)', opacity: 1 },
        { transform: `translateY(${D * 0.9}px) perspective(900px) rotateX(-58deg)`, opacity: 1, offset: .88 },
        { transform: `translateY(${D}px) perspective(900px) rotateX(-78deg)`, opacity: 0 }], { duration: OPEN, easing: EASE_OPEN }),
    ]);
    document.body.classList.add('pv-cover-shown'); document.body.classList.remove('pv-unrolling');
    anims.length = 0; cover.getAnimations().forEach(a => a.cancel());
    stage.remove();

    // 4. throw-out: the little papers fly from the paper to the piles on both sides
    document.body.classList.add('pv-ready', 'pv-throwing');
    const minis = [...document.querySelectorAll('.np-mini')];
    const flights = minis.map((m, i) => {
      const r = m.getBoundingClientRect(), dx = cx - (r.left + r.width / 2), dy = cyC - (r.top + r.height / 2);
      const spin = (i % 2 ? 1 : -1) * (220 + (i * 47) % 160);
      return run(m, [
        { translate: `${dx}px ${dy}px`, scale: '0.15', rotate: `${spin}deg`, opacity: 0 },
        { opacity: 1, offset: 0.15 },
        { translate: `${dx * 0.08}px ${dy * 0.08 - 30}px`, scale: '1.08', rotate: `${spin * 0.06}deg`, offset: 0.8 },
        { translate: '0px 0px', scale: '1', rotate: '0deg', opacity: 1 }],
        { duration: 1000, delay: 80 * (i % 10), easing: SMOOTH, fill: 'backwards' });
    });
    await Promise.all(flights);
    document.body.classList.remove('pv-throwing');
    document.removeEventListener('pointerdown', skip);
    busy = false;
  }

  const init = () => { if (!spread('cover')) return setTimeout(init, 100); show('cover'); refreshChrome();
    (document.fonts ? document.fonts.ready : Promise.resolve()).then(() => setTimeout(playIntro, 250)); };
  init();
}
"""

UI_CSS = """
:root { --ink:#1a1714; --ink-2:#38322c; --ink-3:#5a5249; --paper:#e9dabb; --paper-2:#dccaa4; --paper-3:#f1e6cc;
  --np-noise:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='240' height='240'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='3' stitchTiles='stitch'/><feColorMatrix values='0 0 0 0 .22  0 0 0 0 .18  0 0 0 0 .12  0 0 0 .13 0'/></filter><rect width='100%25' height='100%25' filter='url(%23n)'/></svg>");
  --np-fibre:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='420' height='420'><filter id='f'><feTurbulence type='fractalNoise' baseFrequency='.012 .42' numOctaves='2' seed='7' stitchTiles='stitch'/><feColorMatrix values='0 0 0 0 .35  0 0 0 0 .28  0 0 0 0 .18  0 0 0 .07 0'/></filter><rect width='100%25' height='100%25' filter='url(%23f)'/></svg>");
  --np-mottle:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='600' height='600'><filter id='m'><feTurbulence type='fractalNoise' baseFrequency='.006' numOctaves='2' seed='3' stitchTiles='stitch'/><feColorMatrix values='0 0 0 0 .55  0 0 0 0 .45  0 0 0 0 .25  0 0 0 .10 0'/></filter><rect width='100%25' height='100%25' filter='url(%23m)'/></svg>");
  --np-crease:linear-gradient(180deg, transparent 49.55%, rgba(60,45,25,.10) 49.9%, rgba(255,255,250,.55) 50.15%, transparent 50.6%);
  --np-aging:radial-gradient(circle at 16% 78%, rgba(140,92,35,.13), transparent 16%), radial-gradient(circle at 84% 14%, rgba(140,92,35,.10), transparent 13%), radial-gradient(circle at 62% 58%, rgba(140,92,35,.06), transparent 22%), radial-gradient(ellipse at 50% 45%, transparent 48%, rgba(125,80,28,.34) 100%);
  --red:#b91c1c;
  --serif:'Source Serif 4','Noto Serif Devanagari','Noto Naskh Arabic',Georgia,'Times New Roman',serif;
  --head:'Playfair Display','Noto Serif Devanagari','Noto Naskh Arabic',Georgia,serif;
  --label:'Oswald','Arial Narrow','Noto Serif Devanagari',sans-serif;
  --gothic:'UnifrakturMaguntia','Old English Text MT',var(--head);
  --display:'Anton','Oswald',Impact,'Arial Narrow',sans-serif;
  --bask:'Libre Baskerville','Playfair Display',Georgia,serif; }

/* ---------- The desk ---------- */
body, gradio-app { background-color: #241c17 !important;
  background-image: radial-gradient(ellipse at 50% 0%, rgba(255,214,150,.18), transparent 60%),
    repeating-linear-gradient(92deg, rgba(255,255,255,.018) 0 2px, transparent 2px 9px),
    linear-gradient(180deg, #3a2d24, #1c1511) !important; background-attachment: fixed !important; }
.gradio-container, .dark .gradio-container, .gradio-container.dark {
  background: transparent !important; max-width: none !important; width: 100% !important; margin: 0 !important; padding-left: 76px !important; padding-right: 76px !important;
  font-family: var(--serif) !important; padding-top: 26px !important;
  --body-text-color: #1a1714; --body-text-color-subdued: #5a5249; --block-title-text-color: #1a1714;
  --block-label-text-color: #38322c; --block-info-text-color: #5a5249;
  --block-background-fill: transparent; --background-fill-primary: #fffaf0; --background-fill-secondary: #efe5cf;
  --border-color-primary: #1a1714; --input-background-fill: #fffaf0; --input-background-fill-focus: #ffffff;
  --input-border-color: #1a1714; --input-border-color-focus: #b91c1c; --color-accent: #b91c1c; --color-accent-soft: #f5e1d8;
  --body-text-size: 19px; --input-text-size: 21px; --block-label-text-size: 17px; --block-info-text-size: 16px;
  --block-title-text-size: 18px; --slider-color: #1a1714; --block-border-width: 0px; --block-shadow: none;
  --layout-gap: 14px; --block-padding: 0px; --block-radius: 2px;
}
footer { opacity: .8; } footer, footer * { color: #e7dcc7 !important; }
.pv-bare, .pv-bare > div { background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important; }

/* ---------- The open broadsheet (two-page spread with a centre fold) ---------- */
.np-spread { gap: 0 !important; flex-wrap: nowrap !important; align-items: stretch !important; position: relative;
  touch-action: pan-y; border-radius: 4px;
  box-shadow: 0 2px 0 #e6d9bd, 0 4px 0 #d6c7a5, 0 6px 0 #c6b58f, 0 40px 90px rgba(0,0,0,.65) !important; }
#pv-spread-check:not(.pv-active), #pv-spread-world:not(.pv-active), #pv-spread-translate:not(.pv-active),
#pv-spread-guide:not(.pv-active), #pv-spread-cover.pv-inactive { display: none !important; }
.np-page { background-color: var(--paper) !important; color: var(--ink); position: relative; min-width: 0 !important;
  padding: 30px 40px 40px !important; border: none !important; flex: 1 1 0 !important; }
.np-left { border-radius: 4px 0 0 4px !important;
  background-image: var(--np-noise), var(--np-fibre), var(--np-mottle), var(--np-crease), var(--np-aging),
    linear-gradient(90deg, rgba(0,0,0,.06), transparent 3%, transparent 86%, rgba(60,40,20,.12) 95%, rgba(30,20,10,.30) 100%) !important;
  background-size: 240px 240px, 420px 420px, 600px 600px, 100% 100%, 100% 100%, 100% 100% !important; }
.np-right { border-radius: 0 4px 4px 0 !important;
  background-image: var(--np-noise), var(--np-fibre), var(--np-mottle), var(--np-crease), var(--np-aging),
    linear-gradient(90deg, rgba(30,20,10,.32) 0%, rgba(60,40,20,.12) 5%, transparent 14%, transparent 97%, rgba(0,0,0,.06)) !important;
  background-size: 240px 240px, 420px 420px, 600px 600px, 100% 100%, 100% 100%, 100% 100% !important; }
/* ink soaks slightly into newsprint */
.np-page .np, .np-page .np * { text-shadow: 0 0 .5px rgba(26,23,20,.35); }
.np-page .np-stamp, .np-page .np-stamp * { text-shadow: none; }
/* a peeling corner on the right page invites the reader to turn it */
.np-spread::after { content: ''; position: absolute; z-index: 5; right: 0; bottom: 0; width: 54px; height: 54px; pointer-events: none;
  background: linear-gradient(315deg, #2a201a 0 48%, #e2d3b2 50%, #f3ead6 70%, #d9c9a6 100%);
  border-top-left-radius: 6px; box-shadow: -4px -4px 10px rgba(0,0,0,.15); animation: np-peel 3.2s cubic-bezier(.22,1,.36,1) infinite; }
@keyframes np-peel { 0%, 60%, 100% { width: 46px; height: 46px; } 75% { width: 74px; height: 74px; } }

/* page-turn layers (built by the page-turn script) */
.np-leaf { position: fixed; z-index: 60; transform-style: preserve-3d; pointer-events: none; will-change: transform; }
.np-face { position: absolute; inset: 0; overflow: hidden; backface-visibility: hidden; -webkit-backface-visibility: hidden;
  background: var(--paper); box-shadow: 0 0 40px rgba(0,0,0,.25); }
.np-face.np-back { transform: rotateY(180deg); }
.np-face > .np-clone { flex: none !important; border-radius: 0 !important; min-height: 100%; }
.np-shade { position: absolute; inset: 0; pointer-events: none; opacity: 0; }
.np-gloss { position: absolute; inset: -10% -60%; pointer-events: none; opacity: 0;
  background: linear-gradient(100deg, transparent 38%, rgba(255,255,255,.38) 50%, transparent 62%); }
.np-under { position: fixed; z-index: 59; overflow: hidden; pointer-events: none; background: var(--paper); }
.np-under > .np-clone { border-radius: 0 !important; }
.np-cast { position: fixed; z-index: 58; pointer-events: none; opacity: 0; }
body.np-dragging, body.np-dragging * { user-select: none !important; cursor: grabbing !important; }
.np-spread .np-page { cursor: grab; }
.np-spread .np-page :is(input, textarea, button, select, summary, label) { cursor: auto; }
.np-spread .np-page button { cursor: pointer; }

/* the newsprint flops into place after landing */
.np-settle-f { animation: np-settle-f .7s cubic-bezier(.22,1,.36,1); transform-origin: right center; }
.np-settle-b { animation: np-settle-b .7s cubic-bezier(.22,1,.36,1); transform-origin: left center; }
@keyframes np-settle-f { 0% { transform: perspective(2400px) rotateY(-9deg) skewY(.8deg); } 45% { transform: perspective(2400px) rotateY(2.5deg); }
  75% { transform: perspective(2400px) rotateY(-.8deg); } 100% { transform: none; } }
@keyframes np-settle-b { 0% { transform: perspective(2400px) rotateY(9deg) skewY(-.8deg); } 45% { transform: perspective(2400px) rotateY(-2.5deg); }
  75% { transform: perspective(2400px) rotateY(.8deg); } 100% { transform: none; } }

/* edge arrows + swipe hint */
.np-arrow { position: fixed; top: 50%; z-index: 70; transform: translateY(-50%); display: flex; flex-direction: column;
  align-items: center; gap: 4px; width: 56px; padding: 14px 0; border: 2px solid #f3ead6; border-radius: 999px;
  background: rgba(26,23,20,.86); color: #f7f1e3; cursor: pointer; font-family: 'Oswald', sans-serif;
  box-shadow: 0 10px 30px rgba(0,0,0,.45); transition: transform .5s cubic-bezier(.22,1,.36,1), opacity .4s ease, background .2s ease; }
.np-arrow .sym { font-size: 38px; line-height: .8; }
.np-arrow .txt { font-size: 10px; letter-spacing: 1px; text-transform: uppercase; writing-mode: vertical-rl; }
.np-arrow.prev { left: 8px; } .np-arrow.next { right: 8px; }
.np-arrow:hover { background: #b91c1c; transform: translateY(-50%) scale(1.08); }
.np-arrow.off { opacity: 0; pointer-events: none; }
.np-hint { position: fixed; left: 50%; bottom: 22px; z-index: 70; transform: translateX(-50%);
  font-family: 'Oswald', sans-serif; font-size: 17px; letter-spacing: 1px; color: #f7f1e3; background: rgba(26,23,20,.9);
  border: 2px solid #f3ead6; padding: 10px 22px; border-radius: 999px; box-shadow: 0 10px 30px rgba(0,0,0,.45);
  transition: opacity .6s cubic-bezier(.22,1,.36,1), transform .6s cubic-bezier(.22,1,.36,1); white-space: nowrap; }
.np-hint .hand { display: inline-block; animation: np-swipe 1.8s cubic-bezier(.22,1,.36,1) infinite; }
@keyframes np-swipe { 0% { transform: translateX(14px); } 60%, 100% { transform: translateX(-14px); } }
.np-hint.gone { opacity: 0; transform: translate(-50%, 30px); pointer-events: none; }

/* ---------- Masthead ---------- */
.np { font-family: var(--serif); color: var(--ink); }
.np-ears { display: grid; grid-template-columns: 150px 1fr 150px; align-items: center; gap: 16px; }
.np-ear { border: 2px solid var(--ink); padding: 8px 10px; font-family: var(--label); font-size: 13px;
  letter-spacing: 1.5px; text-transform: uppercase; text-align: center; color: var(--ink-2); line-height: 1.35; }
.np-ear b { display: block; font-family: var(--serif); font-size: 16px; letter-spacing: 0; text-transform: none; color: var(--ink); }
.np-mast { font-family: var(--gothic); font-size: clamp(40px, 4.4vw, 82px); text-align: center; line-height: 1;
  color: var(--ink); animation: np-ink 1.2s ease both; }
@keyframes np-ink { from { opacity: 0; filter: blur(6px); letter-spacing: 8px; } to { opacity: 1; filter: none; } }
.np-dateline { display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; margin-top: 12px;
  border-top: 4px double var(--ink); border-bottom: 1.5px solid var(--ink); padding: 8px 2px;
  font-family: var(--label); font-size: 15px; letter-spacing: 1.5px; text-transform: uppercase; color: var(--ink); }

/* ---------- Front page ---------- */
.np-h1 { font-family: var(--display); font-weight: 400; font-size: clamp(58px, 7vw, 124px); line-height: .92;
  text-align: center; letter-spacing: 1px; text-transform: uppercase; margin: 14px 0 4px; color: var(--ink); }
.np-h1 span { display: inline-block; animation: np-drop .7s cubic-bezier(.2,.9,.3,1.3) both; }
.np-h1 span:nth-child(2) { animation-delay: .15s; } .np-h1 span:nth-child(3) { animation-delay: .3s; }
.np-h1 span:nth-child(4) { animation-delay: .45s; } .np-h1 span:nth-child(5) { animation-delay: .6s; }
.np-h1 span:nth-child(6) { animation-delay: .75s; } .np-h1 span:nth-child(7) { animation-delay: .9s; }
@keyframes np-drop { from { opacity: 0; transform: translateY(-40px) rotate(-3deg); } to { opacity: 1; transform: none; } }
.np-deck { font-family: var(--head); font-style: italic; font-weight: 700; font-size: clamp(20px, 2.3vw, 26px);
  text-align: center; color: var(--ink-2); max-width: 840px; margin: 0 auto 22px; line-height: 1.35; }
.np-rule { border: 0; border-top: 1.5px solid var(--ink); margin: 18px 0; }
.np-lead-grid { display: grid; grid-template-columns: 1.7fr 1fr; gap: 30px; border-top: 4px double var(--ink); padding-top: 20px; }
.np-byline { font-family: var(--label); font-size: 14px; letter-spacing: 1.5px; text-transform: uppercase; color: var(--ink-3); margin-bottom: 10px; }
.np-cols { column-count: 2; column-gap: 28px; column-rule: 1px solid #b8ab92; font-size: 19px; line-height: 1.62; text-align: justify; hyphens: auto; }
.np-cols p { margin: 0 0 12px; }
.np-cols p:first-child::first-letter { float: left; font-family: var(--head); font-weight: 900; font-size: 74px;
  line-height: .82; padding: 6px 8px 0 0; color: var(--red); }
.np-exhibit { border: 2px solid var(--ink); padding: 16px; background: var(--paper-3); position: relative;
  box-shadow: 6px 6px 0 var(--ink); }
.np-exhibit-lbl { font-family: var(--label); font-size: 14px; letter-spacing: 2px; text-transform: uppercase; color: var(--ink-3); }
.np-exhibit-claim { font-family: var(--head); font-weight: 700; font-size: 25px; line-height: 1.25; margin: 10px 0 70px; }
.np-exhibit .np-stamp { position: absolute; right: 18px; bottom: 74px; font-size: 40px; animation-delay: 1.1s; }
.np-caption { font-style: italic; font-size: 16px; color: var(--ink-2); border-top: 1px solid var(--ink); padding-top: 8px; line-height: 1.45; }

/* Rubber stamp */
.np-stamp { display: inline-block; font-family: var(--label); font-weight: 700; text-transform: uppercase; letter-spacing: 3px;
  color: var(--vc, var(--red)); border: 6px double var(--vc, var(--red)); padding: 8px 18px; border-radius: 8px;
  transform: rotate(-11deg); line-height: 1.05; text-align: center; background: rgba(255,255,255,.35);
  mix-blend-mode: multiply; animation: np-slam .55s cubic-bezier(.2,1.4,.4,1) both .2s;
  -webkit-mask-image: radial-gradient(circle at 30% 40%, #000 60%, rgba(0,0,0,.82) 61%, #000 75%);
          mask-image: radial-gradient(circle at 30% 40%, #000 60%, rgba(0,0,0,.82) 61%, #000 75%); }
@keyframes np-slam { 0% { opacity: 0; transform: scale(3.2) rotate(-28deg); } 60% { opacity: 1; transform: scale(.92) rotate(-9deg); }
  100% { opacity: 1; transform: scale(1) rotate(-11deg); } }

/* Ticker */
.np-ticker { display: flex; align-items: stretch; border: 2px solid var(--ink); margin: 24px 0 6px; overflow: hidden; background: var(--paper-3); }
.np-ticker .lbl { flex: none; background: var(--red); color: #fff; font-family: var(--label); font-size: 16px; letter-spacing: 2px;
  padding: 10px 14px; text-transform: uppercase; display: flex; align-items: center; gap: 8px; }
.np-ticker .lbl i { width: 10px; height: 10px; border-radius: 50%; background: #fff; animation: np-blink 1s infinite; }
@keyframes np-blink { 50% { opacity: .2; } }
.np-ticker .track { overflow: hidden; flex: 1; display: flex; align-items: center; }
.np-ticker .move { display: inline-flex; gap: 46px; white-space: nowrap; padding-left: 30px; font-size: 18px; font-weight: 600;
  animation: np-scroll 38s linear infinite; }
.np-ticker:hover .move { animation-play-state: paused; }
@keyframes np-scroll { to { transform: translateX(-50%); } }

/* Index: inside today's edition */
.np-index-h { font-family: var(--label); font-size: 20px; letter-spacing: 3px; text-transform: uppercase; text-align: center;
  border-top: 4px double var(--ink); border-bottom: 1.5px solid var(--ink); padding: 8px; margin: 26px 0 16px; }
.np-index { display: grid; grid-template-columns: 1fr; gap: 0; }
.np-index-item { padding: 12px 14px 14px; border-top: 1.5px solid var(--ink); cursor: pointer; display: grid; grid-template-columns: 110px 1fr; gap: 4px 16px;
  transition: background .3s cubic-bezier(.22,1,.36,1), padding .3s cubic-bezier(.22,1,.36,1); }
.np-index-item:first-child { border-top: none; }
.np-index-item:hover { padding-left: 22px; }
.np-index-item .np-index-page { grid-row: span 2; align-self: center; font-size: 17px; }
.np-index-item:hover { background: rgba(185,28,28,.06); }
.np-index-page { font-family: var(--label); font-size: 15px; letter-spacing: 2px; text-transform: uppercase; color: var(--red); }
.np-index-title { font-family: var(--head); font-weight: 900; font-size: 30px; line-height: 1.1; margin: 4px 0 8px; }
.np-index-desc { font-size: 18px; line-height: 1.5; color: var(--ink-2); }

/* ---------- Buttons ---------- */
.np-turn { font-family: var(--label) !important; font-size: 19px !important; letter-spacing: 1.5px !important; text-transform: uppercase;
  min-height: 60px; border-radius: 3px !important; border: 2px solid var(--ink) !important; background: var(--paper-3) !important;
  color: var(--ink) !important; box-shadow: 4px 4px 0 var(--ink) !important; transition: all .15s ease !important; }
.np-turn:hover { background: var(--ink) !important; color: var(--paper) !important; transform: translate(-2px,-2px);
  box-shadow: 6px 6px 0 var(--red) !important; }
.np-go { font-family: var(--label) !important; font-size: 23px !important; letter-spacing: 2px !important; text-transform: uppercase;
  min-height: 66px; border-radius: 3px !important; border: 2px solid var(--ink) !important; background: var(--ink) !important;
  color: var(--paper) !important; box-shadow: 5px 5px 0 var(--red) !important; transition: all .15s ease !important; }
.np-go:hover { transform: translate(-2px,-2px); box-shadow: 8px 8px 0 var(--red) !important; }
.np-go:active { transform: translate(3px,3px); box-shadow: 1px 1px 0 var(--red) !important; }
.np-clear { font-family: var(--label) !important; font-size: 18px !important; letter-spacing: 1.5px !important; text-transform: uppercase;
  min-height: 66px; border-radius: 3px !important; border: 2px solid var(--ink) !important; background: transparent !important; color: var(--ink) !important; }
.np-clip { font-family: var(--serif) !important; font-size: 18px !important; font-weight: 600 !important; text-align: left !important;
  justify-content: flex-start !important; white-space: normal !important; line-height: 1.35 !important; min-height: 64px;
  padding: 12px 16px !important; border-radius: 2px !important; border: 2px dashed var(--ink) !important;
  background: var(--paper-3) !important; color: var(--ink) !important; transition: transform .15s ease, box-shadow .15s ease !important; }
.np-clip:hover { transform: rotate(-1.2deg) translateY(-3px); box-shadow: 4px 6px 0 rgba(0,0,0,.18) !important; }
.np-nav { gap: 8px !important; flex-wrap: wrap !important; margin: 4px 0 6px !important; }
.np-nav-btn { font-family: var(--label) !important; font-size: 15px !important; letter-spacing: 1.2px !important; text-transform: uppercase;
  border-radius: 2px !important; border: 1.5px solid var(--ink) !important; background: transparent !important; color: var(--ink) !important;
  min-height: 44px; }
.np-nav-btn:hover { background: rgba(26,23,20,.08) !important; }
.np-nav-active { background: var(--ink) !important; color: var(--paper) !important; }

/* Inputs on paper */
.np-page textarea { font-family: var(--serif) !important; font-size: 22px !important; line-height: 1.55 !important;
  background: var(--paper-3) !important; color: var(--ink) !important; border: 2px solid var(--ink) !important;
  border-radius: 2px !important; padding: 14px 16px !important; }
.np-page textarea:focus { box-shadow: 4px 4px 0 var(--red) !important; border-color: var(--ink) !important; }
.np-page .label-wrap, .np-page .label-wrap span { font-family: var(--label) !important; font-size: 18px !important;
  letter-spacing: 1.5px; text-transform: uppercase; color: var(--ink) !important; }

/* ---------- Inner pages ---------- */
.np-folio { display: flex; justify-content: space-between; gap: 10px; flex-wrap: wrap; font-family: var(--label); font-size: 14px;
  letter-spacing: 1.5px; text-transform: uppercase; color: var(--ink-2); border-bottom: 1.5px solid var(--ink); padding-bottom: 6px; }
.np-folio .g { font-family: var(--gothic); font-size: 24px; letter-spacing: 0; text-transform: none; color: var(--ink); }
.np-section { font-family: var(--display); font-weight: 400; text-transform: uppercase; letter-spacing: .5px;
  font-size: clamp(42px, 4.6vw, 76px); line-height: .95; margin: 16px 0 6px; }
.np-section-deck { font-size: 20px; font-style: italic; color: var(--ink-2); margin: 0 0 14px; line-height: 1.5;
  border-bottom: 4px double var(--ink); padding-bottom: 14px; }
.np-step { font-family: var(--label); font-size: 18px; letter-spacing: 2px; text-transform: uppercase; color: var(--ink);
  display: flex; align-items: center; gap: 10px; margin: 12px 0 4px; }
.np-step .n { display: inline-grid; place-items: center; width: 32px; height: 32px; border-radius: 50%; background: var(--red);
  color: #fff; font-size: 16px; letter-spacing: 0; }
.np-step-hint { font-size: 17px; color: var(--ink-3); margin: 0 0 6px 42px; font-style: italic; }

/* Result article */
.np-result { border-top: 4px double var(--ink); border-bottom: 1.5px solid var(--ink); padding: 18px 0 20px; margin-top: 18px;
  animation: np-print .6s ease both; }
@keyframes np-print { from { opacity: 0; clip-path: inset(0 0 100% 0); } to { opacity: 1; clip-path: inset(0 0 0 0); } }
.np-kicker { font-family: var(--label); font-size: 16px; letter-spacing: 2.5px; text-transform: uppercase; color: var(--red); }
.np-result-grid { display: grid; grid-template-columns: 1fr 260px; gap: 24px; align-items: center; }
.np-claim { font-family: var(--head); font-weight: 900; font-size: clamp(26px, 3.4vw, 40px); line-height: 1.15; margin: 8px 0 12px; }
.np-verdict-line { font-size: 21px; line-height: 1.55; margin: 0; }
.np-stamp-wrap { display: grid; place-items: center; min-height: 190px; }
.np-stamp.big { font-size: 38px; padding: 12px 22px; }
.np-stamp.big .ic { display: block; font-size: 46px; line-height: 1; margin-bottom: 4px; }
.np-meter-t { display: flex; justify-content: space-between; gap: 10px; flex-wrap: wrap; align-items: baseline; margin: 18px 0 8px;
  font-family: var(--label); font-size: 17px; letter-spacing: 1.5px; text-transform: uppercase; }
.np-meter-t b { font-family: var(--head); font-size: 30px; letter-spacing: 0; color: var(--vc); }
.np-meter { position: relative; height: 22px; border: 2px solid var(--ink); background: var(--paper-3); }
.np-meter > .fill { height: 100%; background-color: var(--vc);
  background-image: repeating-linear-gradient(45deg, rgba(255,255,255,.18) 0 6px, transparent 6px 12px);
  transform-origin: left; animation: np-grow 1.1s cubic-bezier(.2,.8,.2,1) both .3s; }
@keyframes np-grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
.np-meter > .tick { position: absolute; top: -9px; width: 4px; height: 36px; background: var(--ink); }
.np-meter-note { font-size: 16px; font-style: italic; color: var(--ink-3); margin-top: 8px; }
.np-facts { margin-top: 14px; font-family: var(--label); font-size: 15px; letter-spacing: 1.2px; text-transform: uppercase; color: var(--ink-2); }
.np-facts b { color: var(--ink); }
details.np-more { margin-top: 12px; }
details.np-more summary { cursor: pointer; font-family: var(--label); font-size: 17px; letter-spacing: 1.5px; text-transform: uppercase; color: var(--red); }
.np-prob { display: grid; grid-template-columns: 200px 1fr 60px; gap: 12px; align-items: center; margin-top: 10px; font-size: 18px; }
.np-prob .bar { height: 12px; border: 1.5px solid var(--ink); background: var(--paper-3); }
.np-prob .bar > i { display: block; height: 100%; }
.np-tr { font-size: 18px; line-height: 1.55; color: var(--ink-2); border-left: 4px solid var(--red); padding: 4px 0 4px 14px; margin-top: 8px; }

/* Sources */
.np-src-h { font-family: var(--label); font-size: 20px; letter-spacing: 3px; text-transform: uppercase; margin: 26px 0 4px; }
.np-src-sub { font-style: italic; font-size: 17px; color: var(--ink-3); margin: 0 0 12px; }
.np-srcs { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 0; border-top: 1.5px solid var(--ink); }
.np-src { padding: 14px 18px 16px; border-left: 1.5px solid var(--ink); animation: np-print .6s ease both; }
.np-src:first-child { border-left: none; padding-left: 0; }
.np-src.main { background: rgba(185,28,28,.05); }
.np-src-top { font-family: var(--label); font-size: 14px; letter-spacing: 1.3px; text-transform: uppercase; color: var(--ink-2); line-height: 1.6; }
.np-src-top .m { color: #fff; background: var(--red); padding: 1px 8px; margin-right: 6px; }
.np-src-num { font-family: var(--head); font-weight: 900; font-size: 22px; margin: 4px 0 4px; }
.np-src-text { font-size: 19px; line-height: 1.62; margin: 6px 0; }
.np-strength { font-family: var(--label); font-size: 14px; letter-spacing: 1.2px; text-transform: uppercase; color: var(--ink-2); }
.np-strength i { display: inline-block; width: 12px; height: 12px; border: 1.5px solid var(--ink); margin-right: 3px; vertical-align: -1px; }
.np-strength i.on { background: var(--ink); }

/* Empty / waiting */
.np-wait { border: 2px dashed var(--ink); padding: 22px; margin-top: 16px; text-align: center; background: var(--paper-3); }
.np-wait .big { font-family: var(--head); font-weight: 900; font-size: 30px; }
.np-wait p { font-size: 19px; color: var(--ink-2); margin: 6px 0 0; }

/* World desk */
.np-sum { display: grid; grid-template-columns: 1fr 1fr; gap: 0; border: 2px solid var(--ink); margin-top: 16px; }
.np-sum > div { padding: 16px 20px; animation: np-print .6s ease both; }
.np-sum > div + div { border-left: 2px solid var(--ink); }
.np-sum .who { font-family: var(--label); font-size: 16px; letter-spacing: 2px; text-transform: uppercase; color: var(--ink-3); }
.np-sum .big { font-family: var(--head); font-weight: 900; font-size: 36px; color: var(--sc); margin: 4px 0; }
.np-sum .d { font-size: 17px; color: var(--ink-2); }
.np-dispatches { display: grid; grid-template-columns: repeat(2, 1fr); gap: 0; margin-top: 16px; border-top: 4px double var(--ink); }
.np-dispatch { padding: 14px 16px 18px; border-bottom: 1.5px solid var(--ink); animation: np-print .6s ease both; }
.np-dispatch:nth-child(odd) { border-right: 1.5px solid var(--ink); padding-left: 0; }
.np-dispatch .from { font-family: var(--label); font-size: 14px; letter-spacing: 2px; text-transform: uppercase; color: var(--red); }
.np-dispatch .city { font-family: var(--head); font-weight: 900; font-size: 26px; margin: 2px 0 8px; }
.np-dispatch .txt { font-size: 18px; line-height: 1.55; min-height: 90px; }
.np-dispatch .np-stamp { font-size: 19px; padding: 6px 10px; border-width: 4px; margin: 14px 0 10px; letter-spacing: 1.5px; }
.np-dispatch .meta { font-size: 16px; color: var(--ink-2); line-height: 1.5; }

/* Reader's guide */
.np-legend { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 18px 26px; margin-top: 8px; }
.np-legend-row { display: grid; grid-template-columns: 150px 1fr; gap: 16px; align-items: center; padding: 10px 0; border-bottom: 1px solid #b8ab92; }
.np-legend-row .np-stamp { font-size: 17px; padding: 6px 8px; border-width: 4px; letter-spacing: 1px; animation: none; transform: rotate(-6deg); }
.np-legend-row h4 { font-family: var(--head); font-weight: 900; font-size: 22px; margin: 0; }
.np-legend-row p { font-size: 18px; margin: 2px 0 0; color: var(--ink-2); line-height: 1.5; }
.np-letters { column-count: 1; column-gap: 30px; column-rule: 1px solid #b8ab92; margin-top: 8px; }
.np-letter { break-inside: avoid; margin-bottom: 18px; }
.np-letter .q { font-family: var(--head); font-weight: 900; font-size: 21px; line-height: 1.3; }
.np-letter .a { font-size: 18px; line-height: 1.6; color: var(--ink-2); margin-top: 6px; }
.np-letter .a::first-letter { font-weight: 700; }

.np-foot { text-align: center; font-family: var(--label); font-size: 14px; letter-spacing: 1.5px; text-transform: uppercase;
  color: var(--ink-3); border-top: 1.5px solid var(--ink); padding-top: 10px; margin-top: 18px; }


/* ---------- Vintage keepsake modules (boxes, bars, leaders) ---------- */
.np-seal { border: 2px solid var(--ink); border-radius: 10px; padding: 8px 6px; text-align: center; font-family: var(--label);
  text-transform: uppercase; letter-spacing: 1.5px; font-size: 14px; line-height: 1.2; }
.np-seal .crest { width: 38px; height: 38px; margin: 0 auto 4px; border-radius: 50%; border: 2px solid var(--ink);
  display: grid; place-items: center; font-size: 20px; font-weight: 700; }
.np-seal small { display: block; font-family: var(--bask); font-style: italic; text-transform: none; letter-spacing: 0; font-size: 13px; }
.np-ear { border-radius: 10px; text-transform: none; letter-spacing: 0; font-family: var(--serif); font-size: 14px; }
.np-ear .t { display: block; font-family: var(--display); font-size: 18px; letter-spacing: 1.5px; text-transform: uppercase;
  border-bottom: 1.5px solid var(--ink); margin-bottom: 4px; }
.np-sub { font-family: var(--bask); font-style: italic; font-weight: 700; font-size: clamp(20px, 2vw, 32px); text-align: center;
  margin: 0 0 14px; padding-bottom: 12px; border-bottom: 4px double var(--ink); }
.np-front-grid { display: grid; grid-template-columns: 1.05fr 1fr .9fr; gap: 0; }
.np-col { padding: 0 16px; border-left: 1.5px solid var(--ink); display: flex; flex-direction: column; gap: 14px; }
.np-col:first-child { padding-left: 0; border-left: none; } .np-col:last-child { padding-right: 0; }
.np-kick-h { font-family: var(--bask); font-weight: 700; font-style: italic; font-size: 28px; line-height: 1; }
.np-news p { font-size: 18px; line-height: 1.5; margin: 0 0 10px; text-align: justify; }
.np-tagrow { display: flex; align-items: stretch; border: 2px solid var(--ink); margin-top: auto; }
.np-tag { background: var(--ink); color: var(--paper); font-family: var(--display); letter-spacing: 1.5px; text-transform: uppercase;
  font-size: 15px; padding: 5px 10px; }
.np-tag-val { font-family: var(--bask); font-style: italic; font-size: 16px; padding: 5px 10px; }
.np-photo { border: 2px solid var(--ink); padding: 8px; background: rgba(255,250,235,.3); }
.np-photo-in { position: relative; min-height: 230px; padding: 16px; background:
  repeating-linear-gradient(45deg, rgba(26,23,20,.05) 0 2px, transparent 2px 6px), linear-gradient(160deg, #d9c7a0, #c8b287);
  border: 1px solid var(--ink); filter: sepia(.3); }
.np-photo-in .np-exhibit-claim { font-size: 21px; margin: 0 0 12px; }
.np-photo-in .np-stamp { position: absolute; right: 14px; bottom: 16px; animation-delay: 1.1s; }
.np-photo-cap { text-align: center; padding-top: 8px; line-height: 1.3; }
.np-photo-cap small { display: block; font-family: var(--display); letter-spacing: 1.5px; text-transform: uppercase; font-size: 14px; }
.np-photo-cap b { display: block; font-family: var(--bask); font-size: 21px; }
.np-photo-cap span { font-family: var(--display); letter-spacing: 2px; text-transform: uppercase; font-size: 15px; }
.np-box { border: 2px solid var(--ink); border-radius: 12px; padding: 0 14px 12px; background: rgba(255,250,235,.22); overflow: hidden; }
.np-box-h { background: var(--ink); color: var(--paper); font-family: var(--display); font-size: 22px; letter-spacing: 2px;
  text-transform: uppercase; text-align: center; padding: 6px 8px; margin: 0 -14px 10px; text-shadow: none !important; }
.np-box-dark { background: var(--ink); color: var(--paper); display: flex; align-items: center; gap: 12px; padding: 12px 16px;
  font-family: var(--display); font-size: 20px; letter-spacing: 1.5px; text-transform: uppercase; line-height: 1.1; }
.np-box-dark * { text-shadow: none !important; }
.np-big-num { font-size: 64px; line-height: .9; color: #f3c969; }
.np-langs-list { list-style: none; padding: 0; margin: 0; display: grid; gap: 8px; }
.np-langs-list li { display: flex; align-items: center; gap: 10px; border-bottom: 1px dashed var(--ink); padding-bottom: 6px; }
.np-langs-list li:last-child { border-bottom: none; }
.np-langs-list .ic { width: 34px; height: 34px; flex: none; border: 2px solid var(--ink); border-radius: 50%; display: grid; place-items: center; font-size: 16px; }
.np-langs-list b { display: block; font-size: 20px; } .np-langs-list small { font-size: 14px; color: var(--ink-3); font-style: italic; }
.np-right-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 16px; }
.np-dots { list-style: none; padding: 0; margin: 0; }
.np-dots li { display: flex; align-items: baseline; gap: 6px; font-size: 18px; font-weight: 600; padding: 5px 0; }
.np-dots .lead { flex: 1; border-bottom: 2.5px dotted var(--ink); transform: translateY(-5px); }
.np-dots b { font-size: 22px; }
.np-steps { margin: 0; padding-left: 26px; } .np-steps li { margin-bottom: 8px; font-size: 18px; }
.np-steps li::marker { font-family: var(--display); font-size: 20px; }
.np-steps b { display: block; font-family: var(--bask); } .np-steps small { font-size: 16px; color: var(--ink-3); font-style: italic; }
.np-big-h { font-family: var(--display); font-size: clamp(40px, 4.2vw, 68px); text-transform: uppercase; line-height: 1;
  letter-spacing: .5px; margin: 20px 0 6px; padding-bottom: 6px; border-bottom: 4px double var(--ink); }
.np-index-title { font-family: var(--bask) !important; }
.np-cheers { margin-top: 18px; background: var(--ink); color: var(--paper); font-family: var(--bask); font-style: italic; font-weight: 700;
  font-size: 19px; text-align: center; padding: 10px 12px; text-shadow: none !important; }
.np-box-h, .np-tag, .np-cheers, .np-box-dark { text-shadow: none !important; }
@media (max-width: 1250px) { .np-front-grid { grid-template-columns: 1fr 1fr; } .np-front-grid .np-col:last-child { grid-column: span 2;
  border-left: none; padding: 14px 0 0; border-top: 1.5px solid var(--ink); } .np-right-grid { grid-template-columns: 1fr; } }
@media (max-width: 900px) { .np-front-grid { grid-template-columns: 1fr; } .np-col { border-left: none; padding: 12px 0 0;
  border-top: 1.5px solid var(--ink); } .np-front-grid .np-col:last-child { grid-column: auto; } }

/* ---------- Every page is exactly the same size (a fixed sheet); long content scrolls inside it ---------- */
.np-spread { height: calc(100vh - 58px) !important; min-height: 620px; max-height: 1100px; }
.np-page { height: 100% !important; max-height: 100% !important; overflow-y: auto !important; overflow-x: hidden !important;
  scrollbar-width: thin; scrollbar-color: #7a6a52 transparent; overscroll-behavior: contain; }
.np-page::-webkit-scrollbar { width: 8px; } .np-page::-webkit-scrollbar-thumb { background: #7a6a52; border-radius: 8px; }
.np-face > .np-clone, .np-under > .np-clone { height: 100% !important; overflow: hidden !important; }
.np-left > div, .np-right > div { flex: none !important; }

/* ---------- Layout fixes ---------- */
/* Gradio columns wrap overflowing children into extra columns when height is fixed: force one straight column */
.np-page { flex-direction: column !important; flex-wrap: nowrap !important; justify-content: flex-start !important; }
.np-page > * { flex: 0 0 auto !important; width: 100% !important; max-width: 100% !important; }
.np-page .np-turn { min-height: 60px !important; max-height: 72px !important; }
/* white-on-black elements must beat Gradio's prose colour */
.np-box-h, .np-box-dark, .np-box-dark *, .np-tag, .np-cheers, .np-ticker .lbl, .np-chip.main, .np-src-top .m,
.np-step .n, .np-nav-active { color: #f3e9d2 !important; }
.np-big-num { color: #f3c969 !important; }
/* headline sizes must beat Gradio's prose h1/h2 */
.np .np-h1 { font-family: var(--display) !important; font-size: clamp(64px, 6.6vw, 118px) !important; line-height: .92 !important;
  font-weight: 400 !important; text-transform: uppercase; margin: 14px 0 6px !important; }
.np .np-claim { font-size: clamp(26px, 2.6vw, 38px) !important; line-height: 1.15 !important; font-weight: 900 !important; }
.np-mast { font-size: clamp(38px, 3.6vw, 66px) !important; }
.np-ears { grid-template-columns: 128px 1fr 128px !important; gap: 12px !important; }
.np-ear { font-size: 13px !important; padding: 6px 8px !important; }
.np-ear .t { font-size: 16px !important; }
.np-front-grid { grid-template-columns: 1.1fr 1fr !important; }
.np-front-grid .np-col:last-child { grid-column: auto !important; border-top: none !important; border-left: 1.5px solid var(--ink) !important;
  padding: 0 0 0 16px !important; }
.np-news p { text-align: left !important; hyphens: none; }
.np-under-row { display: grid; grid-template-columns: 1.4fr 1fr; gap: 14px; margin-top: 16px; padding-top: 14px; border-top: 4px double var(--ink); }
.np-under-row .np-langs-list { grid-template-columns: 1fr 1fr; }
.np-photo-in { min-height: 250px; }
.np-stamp.mid { font-size: 24px; padding: 8px 14px; border-width: 5px; }
.np-stamp.mid .ic { display: block; font-size: 30px; line-height: 1; }
.np-photo-in .np-stamp { right: 10px; bottom: 12px; }
.np-nav-btn { font-size: 14px !important; padding: 6px 10px !important; min-width: 0 !important; }
.np-page textarea::placeholder { color: #6b5f4f !important; opacity: 1; }
@media (max-width: 1100px) { .np-front-grid, .np-under-row, .np-under-row .np-langs-list { grid-template-columns: 1fr !important; }
  .np-front-grid .np-col:last-child { border-left: none !important; padding: 14px 0 0 !important; border-top: 1.5px solid var(--ink) !important; } }

/* ---------- Curved newsprint leaf (chained strips) ---------- */
.np-strip { position: absolute; transform-style: preserve-3d; will-change: transform; }
.np-strip > .np-face { box-shadow: none !important; }
.np-strip > .np-face > .np-clone { border-radius: 0 !important; box-shadow: none !important; }
.np-strip > .np-face > .np-shade { background: rgba(28,16,6,1); }
.np-strip > .np-face.np-back > .np-shade { background: rgba(28,16,6,1); }

/* ---------- The folded cover (single page on the desk) ---------- */
#pv-spread-cover { justify-content: center !important; box-shadow: none !important; background: transparent !important; }
#pv-spread-cover::after { display: none !important; }
.np-coverpage { flex: 0 0 50% !important; width: 50% !important; max-width: 50% !important; border-radius: 3px 4px 4px 3px !important;
  background-image: var(--np-noise), var(--np-fibre), var(--np-mottle), var(--np-crease), var(--np-aging),
    linear-gradient(90deg, rgba(30,20,10,.30) 0%, rgba(60,40,20,.10) 2.5%, transparent 7%) !important;
  background-size: 240px 240px, 420px 420px, 600px 600px, 100% 100%, 100% 100%, 100% 100% !important;
  box-shadow: -3px 0 0 #cdbd99, 2px 2px 0 #e6d9bd, 4px 4px 0 #d6c7a5, 6px 6px 0 #c6b58f, 0 40px 90px rgba(0,0,0,.7) !important; }
.np-coverpage::before { content: ''; position: absolute; right: 0; bottom: 0; width: 60px; height: 60px; pointer-events: none;
  background: linear-gradient(315deg, #2a201a 0 48%, #e2d3b2 50%, #f3ead6 70%, #d9c9a6 100%);
  box-shadow: -4px -4px 10px rgba(0,0,0,.15); animation: np-peel 3.2s cubic-bezier(.22,1,.36,1) infinite; z-index: 3; }
.np-opening { box-shadow: none !important; }
.np-opening::after { display: none !important; }
.np-opening .np-left { visibility: hidden !important; }
.np-opening .np-right { opacity: var(--np-open, 0); }
.np-cover-h { font-family: var(--display); font-size: clamp(64px, 7.4vw, 132px); line-height: .9; text-align: center; text-transform: uppercase;
  margin: 14px 0 4px; animation: np-drop .8s cubic-bezier(.22,1,.36,1) both .2s; }
.np-cover-row { display: grid; grid-template-columns: 1.35fr 1fr; gap: 18px; align-items: center; margin-top: 8px; }
.np-cover-list { list-style: none; margin: 0; padding: 0; }
.np-cover-list li { display: flex; align-items: baseline; gap: 8px; padding: 8px 0; font-size: 19px; font-weight: 700; cursor: pointer;
  border-bottom: 1px dashed rgba(26,23,20,.4); transition: padding .3s cubic-bezier(.22,1,.36,1), color .2s ease; }
.np-cover-list li:last-child { border-bottom: none; }
.np-cover-list li:hover { padding-left: 10px; color: var(--red); }
.np-cover-list li .lead { flex: 1; border-bottom: 2.5px dotted var(--ink); transform: translateY(-5px); }
.np-cover-list li small { font-family: var(--label); font-size: 15px; letter-spacing: 1px; }
.np-cover-stamp { display: grid; place-items: center; text-align: center; gap: 12px; }
.np-cover-stamp .np-stamp { font-size: 34px; animation-delay: .9s; }
.np-cover-stamp p { font-family: var(--bask); font-style: italic; font-size: 17px; margin: 0; line-height: 1.5; }

/* ---------- Side rails: tiny newspapers drifting down the desk ---------- */
:root { --rail: clamp(150px, 13vw, 210px); }
.np-rail { position: fixed; top: 0; bottom: 0; width: var(--rail); overflow: hidden; z-index: 0;
  -webkit-mask-image: linear-gradient(transparent 0, #000 8%, #000 92%, transparent 100%);
          mask-image: linear-gradient(transparent 0, #000 8%, #000 92%, transparent 100%); }
.np-rail.left { left: 0; } .np-rail.right { right: 0; }
.np-rail-track { padding: 0 16px; animation: np-rail-down 80s linear infinite; will-change: transform; }
.np-rail.right .np-rail-track { animation-duration: 96s; animation-delay: -40s; }
.np-rail:hover .np-rail-track { animation-play-state: paused; }
@keyframes np-rail-down { from { transform: translateY(-50%); } to { transform: translateY(0); } }
.np-mini { position: relative; margin-bottom: 30px; padding: 9px 11px 11px; color: var(--ink); border-radius: 2px;
  background-color: var(--paper); background-image: var(--np-noise), var(--np-aging); background-size: 240px 240px, 100% 100%;
  box-shadow: 0 1px 0 #d6c7a5, 0 2px 0 #c6b58f, 0 14px 26px rgba(0,0,0,.55); transform: rotate(var(--tilt, -2deg));
  transition: transform .5s cubic-bezier(.22,1,.36,1); }
.np-mini:hover { transform: rotate(0deg) scale(1.07); z-index: 2; }
.np-mini .m { font-family: var(--gothic); font-size: 15px; text-align: center; line-height: 1.1; padding-bottom: 3px; border-bottom: 3px double var(--ink); }
.np-mini .d { display: flex; justify-content: space-between; font-family: var(--label); font-size: 9px; letter-spacing: 1px;
  text-transform: uppercase; border-bottom: 1px solid var(--ink); padding: 2px 0; margin-bottom: 6px; }
.np-mini .h { font-family: var(--display); font-size: 19px; line-height: 1.05; text-transform: uppercase; }
.np-mini .h[dir=rtl] { font-family: 'Noto Naskh Arabic', var(--display); font-weight: 700; text-transform: none; }
.np-mini .np-stamp { font-size: 13px; padding: 3px 7px; border-width: 3px; letter-spacing: 1px; margin: 8px 0 5px; animation: none;
  transform: rotate(-7deg); }
.np-mini .t { font-size: 13px; line-height: 1.35; font-style: italic; color: var(--ink-2); }
.np-mini .lines { height: 22px; margin-top: 7px; background: repeating-linear-gradient(180deg, rgba(26,23,20,.32) 0 1px, transparent 1px 4px); }
.gradio-container { position: relative; z-index: 1; }
@media (min-width: 1100px) {
  .gradio-container { padding-left: calc(var(--rail) + 14px) !important; padding-right: calc(var(--rail) + 14px) !important; }
  .np-arrow.prev { left: calc(var(--rail) - 30px); } .np-arrow.next { right: calc(var(--rail) - 30px); }
}
@media (max-width: 1099px) { .np-rail { display: none; } }
@media (max-width: 900px) { .np-coverpage { flex-basis: 100% !important; width: 100% !important; max-width: 100% !important; }
  .np-cover-row { grid-template-columns: 1fr; } }

.np-photo-svg { position: relative; border: 1px solid var(--ink); line-height: 0; filter: sepia(.25) contrast(1.05); }
.np-photo-svg svg { width: 100%; height: auto; display: block; }
.np-photo-svg .np-stamp { position: absolute; right: 10px; bottom: 10px; line-height: 1.05; }
.np-photo-cap b { font-size: 18px !important; }

/* ---------- Fit fixes ---------- */
.np-spread { height: calc(100vh - 96px) !important; }
.np-cover-mast { font-size: clamp(40px, 3.9vw, 70px) !important; }
.np-coverpage .np-cover-h { font-size: clamp(56px, 6vw, 104px); }
.np-coverpage .np-cover-row { grid-template-columns: 1fr !important; gap: 14px; }
.np-coverpage .np-photo-cap b { font-size: 17px !important; }
.np-result-grid { grid-template-columns: 1fr !important; gap: 6px !important; }
.np .np-claim { font-size: clamp(24px, 2.1vw, 32px) !important; }
.np-stamp-wrap { min-height: 0 !important; justify-items: end; margin: -4px 8px 0 0; }
.np-stamp.big { font-size: 28px !important; }
.np-stamp.big .ic { font-size: 34px !important; }
.np-go { font-size: 20px !important; }
.np-nav-btn { font-size: 13px !important; }

footer, .footer { display: none !important; }
.np-hint { top: 16px; bottom: auto !important; font-size: 15px; padding: 8px 18px; }
.np-hint.gone { transform: translate(-50%, -30px) !important; }
.np-coverpage .np-photo-svg svg { height: 165px; }
.np-coverpage .np-sub { font-size: clamp(18px, 1.6vw, 26px); }
.np-go { white-space: nowrap !important; }

/* ---------- No scrolling: pages fit their sheet ---------- */
.np-page { overflow: hidden !important; }
.np-page > * { zoom: var(--fit, 1); }
.np-src-text { display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }
.np-tr { display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.np-meter-note { display: none; }
.np-srcs { grid-template-columns: 1fr !important; }
.np-src { border-left: none !important; padding-left: 0 !important; border-bottom: 1px solid #b8ab92; }

/* ---------- Compact pages that fit at (nearly) full size ---------- */
.np-page { padding: 24px 32px 26px !important; }
.np-section { font-size: clamp(34px, 3.1vw, 54px) !important; margin: 10px 0 2px !important; }
.np-section-deck { font-size: 18px !important; margin: 0 0 8px !important; padding-bottom: 8px !important; }
.np-step { margin: 8px 0 4px !important; font-size: 16px !important; }
.np-step-hint { display: none; }
.np-clip { min-height: 46px !important; font-size: 16px !important; padding: 8px 12px !important; }
.np-go, .np-clear { min-height: 54px !important; }
.np-turn { min-height: 46px !important; font-size: 16px !important; }
.np-result { padding: 12px 0 12px !important; margin-top: 10px !important; }
.np-result-grid { grid-template-columns: 1fr auto !important; gap: 14px !important; align-items: center !important; }
.np-stamp-wrap { margin: 0 !important; }
.np-meter-t { margin: 10px 0 6px !important; }
.np-facts { margin-top: 8px !important; font-size: 13px !important; }
.np-src-h { margin: 14px 0 4px !important; font-size: 18px !important; }
.np-src { padding: 8px 0 !important; border-bottom: none !important; }
.np-sum .big { font-size: 26px !important; } .np-sum > div { padding: 10px 14px !important; }
.np-dispatch { padding: 10px 12px 12px !important; }
.np-dispatch .city { font-size: 20px !important; margin: 0 0 4px !important; }
.np-dispatch .txt { font-size: 16px !important; min-height: 0 !important; display: -webkit-box; -webkit-line-clamp: 2;
  -webkit-box-orient: vertical; overflow: hidden; }
.np-dispatch .np-stamp { margin: 8px 0 6px !important; }
.np-legend-row { padding: 6px 0 !important; grid-template-columns: 140px 1fr !important; }
.np-legend-row h4 { font-size: 19px !important; } .np-legend-row p { font-size: 16px !important; }
.np-letter { margin-bottom: 12px !important; }
.np-coverpage .np-cover-h { font-size: clamp(50px, 5vw, 92px) !important; margin: 8px 0 2px !important; }
.np-coverpage .np-photo-svg svg { height: 135px !important; }
.np-coverpage .np-sub { margin-bottom: 10px !important; padding-bottom: 8px !important; }
.np-cover-list li { padding: 6px 0 !important; font-size: 18px !important; }

/* ---------- Side rails as a pile of old folded newspapers ---------- */
.np-rail { overflow: visible !important; }
.np-rail.left { left: -18px !important; } .np-rail.right { right: -18px !important; }
.np-rail-track { padding: 0 10px !important; animation-duration: 150s !important; }
.np-rail.right .np-rail-track { animation-duration: 175s !important; animation-delay: -70s !important; }
.np-mini { margin-bottom: -46px !important; padding: 12px 14px 16px !important; width: calc(100% + 26px);
  transform: translateX(var(--shift, 0)) rotate(var(--tilt, -4deg)) !important;
  background-image: var(--np-noise),
    linear-gradient(90deg, transparent 49%, rgba(60,40,20,.16) 50%, rgba(255,250,235,.35) 51%, transparent 53%),
    linear-gradient(180deg, rgba(255,250,235,.25), transparent 40%, rgba(120,80,30,.18)),
    var(--np-aging) !important;
  background-size: 240px 240px, 100% 100%, 100% 100%, 100% 100% !important;
  box-shadow: 0 1px 0 #cdbd99, 0 3px 0 #bfae88, 0 18px 30px rgba(0,0,0,.6), 0 2px 6px rgba(0,0,0,.35) !important;
  filter: sepia(.12) brightness(.97); }
.np-mini:nth-child(3n) { filter: sepia(.28) brightness(.9); }
.np-mini:nth-child(4n+1) { filter: sepia(.18) brightness(.94); }
.np-mini:hover { transform: translateX(var(--shift, 0)) rotate(0deg) scale(1.06) !important; z-index: 20 !important; filter: none; }
.np-mini .lines { height: 34px !important; }

/* printed-paper icons instead of emoji */
.np-hint .hand { font-size: 22px; line-height: 1; vertical-align: -2px; font-family: 'Source Serif 4', Georgia, serif; }
.np-clip { padding-left: 40px !important; position: relative; }
.np-clip::before { content: ''; position: absolute; left: 12px; top: 50%; width: 18px; height: 18px; transform: translateY(-50%) rotate(-90deg);
  background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%231a1714' stroke-width='2' stroke-linecap='round'><circle cx='6' cy='6' r='3'/><circle cx='6' cy='18' r='3'/><path d='M20 4 8.1 15.9M14.5 14.5 20 20M8.1 8.1 12 12'/></svg>") no-repeat center / contain; opacity: .85; }
.np-wait .big::before { content: '❦'; display: block; font-size: 28px; color: var(--red); margin-bottom: 2px; }

/* ---------- Translation Desk ---------- */
.np-radio, .np-radio > div { background: transparent !important; border: none !important; padding: 0 !important; }
.np-radio .wrap { gap: 8px !important; }
.np-radio label { font-family: var(--serif) !important; font-size: 17px !important; font-weight: 600 !important; color: var(--ink) !important;
  background: var(--paper-3) !important; border: 2px solid var(--ink) !important; border-radius: 3px !important; padding: 7px 12px !important;
  box-shadow: 2px 2px 0 var(--ink); transition: transform .2s cubic-bezier(.22,1,.36,1), box-shadow .2s ease; cursor: pointer; }
.np-radio label:hover { transform: translate(-1px,-1px); box-shadow: 3px 3px 0 var(--red); }
.np-radio label.selected, .np-radio label:has(input:checked) { background: var(--ink) !important; color: var(--paper) !important; box-shadow: 2px 2px 0 var(--red); }
.np-radio label.selected *, .np-radio label:has(input:checked) * { color: var(--paper) !important; }
.np-radio input[type=radio] { accent-color: var(--red); }
.np-tr-out { font-family: var(--head); font-weight: 700; font-size: clamp(24px, 2.2vw, 34px); line-height: 1.3; margin: 10px 0 14px;
  padding: 14px 18px; border-left: 6px solid var(--red); background: rgba(255,250,235,.35); }
.np-tr-orig { font-size: 17px; line-height: 1.5; color: var(--ink-2); }

.np-radio, .np-radio * { background-color: transparent !important; box-shadow: none; }
.np-radio label { background-color: var(--paper-3) !important; box-shadow: 2px 2px 0 var(--ink) !important; }
.np-radio label.selected, .np-radio label:has(input:checked) { background-color: var(--ink) !important; box-shadow: 2px 2px 0 var(--red) !important; }
.np-radio input[type=radio] { display: none !important; }

/* ---------- Opening ceremony: rolled paper + red ribbon ---------- */
body:not(.pv-cover-shown) .np-coverpage { clip-path: inset(0 0 100% 0); }
body:not(.pv-ready) .np-mini { opacity: 0; }
body:not(.pv-ready) .np-hint { opacity: 0; }
.np-intro { position: fixed; inset: 0; z-index: 90; pointer-events: none; }
.np-intro-caption { position: absolute; left: 50%; bottom: 16%; transform: translateX(-50%); font-family: 'UnifrakturMaguntia', serif;
  font-size: 34px; color: #f3e9d2; text-shadow: 0 2px 12px rgba(0,0,0,.6); white-space: nowrap; opacity: 0; }
.np-roll { position: absolute; filter: drop-shadow(0 26px 30px rgba(0,0,0,.6)); transform-origin: center; }
.np-roll-body { position: absolute; inset: 0; border-radius: 999px; overflow: hidden; display: grid; place-items: center;
  background-image: var(--np-noise),
    linear-gradient(180deg, #6d5d42 0%, #b9a782 10%, #ecdfc1 26%, #fbf4e1 38%, #ecdfc1 52%, #cdbb93 72%, #9b8862 88%, #5e4f37 100%);
  background-size: 240px 240px, 100% 100%; }
.np-roll-body span { font-family: 'UnifrakturMaguntia', serif; font-size: clamp(22px, 2.4vw, 38px); color: rgba(26,23,20,.78);
  transform: scaleY(.82); letter-spacing: .5px; }
.np-roll-body::after { content: ''; position: absolute; inset: 0;
  background: repeating-linear-gradient(90deg, transparent 0 22px, rgba(60,40,20,.05) 22px 23px); }
.np-roll-end { position: absolute; top: 0; bottom: 0; width: 34%; max-width: 70px; border-radius: 50%;
  background: repeating-radial-gradient(circle at 50% 50%, #e9dcbf 0 3px, #b6a37c 3px 4px, #efe3c8 4px 7px);
  box-shadow: inset 0 0 10px rgba(0,0,0,.35); }
.np-roll-end.l { left: -6px; transform: scaleX(.32); transform-origin: left; }
.np-roll-end.r { right: -6px; transform: scaleX(.32); transform-origin: right; }
.np-ribbon { position: absolute; left: 50%; top: 0; bottom: 0; width: 0; }
.np-ribbon .band { position: absolute; left: -17px; top: -4px; bottom: -4px; width: 34px; border-radius: 6px;
  background: linear-gradient(90deg, #6f0d0d, #b71c1c 25%, #e53935 50%, #b71c1c 75%, #6f0d0d); box-shadow: 0 0 6px rgba(0,0,0,.35); }
.np-ribbon .loop { position: absolute; top: -46px; width: 58px; height: 46px; border: 12px solid #c62828; border-radius: 50% 50% 46% 46%;
  box-shadow: inset 0 0 0 2px rgba(0,0,0,.15), 0 4px 8px rgba(0,0,0,.3); }
.np-ribbon .loop.l { right: 2px; transform: rotate(-35deg); transform-origin: right bottom; }
.np-ribbon .loop.r { left: 2px; transform: rotate(35deg); transform-origin: left bottom; }
.np-ribbon .tail { position: absolute; top: -6px; width: 22px; height: 70px;
  background: linear-gradient(90deg, #8e1414, #d32f2f 50%, #8e1414); clip-path: polygon(0 0, 100% 0, 100% 100%, 50% 82%, 0 100%); }
.np-ribbon .tail.l { right: 0; transform: rotate(18deg); transform-origin: top right; }
.np-ribbon .tail.r { left: 0; transform: rotate(-18deg); transform-origin: top left; }
.np-ribbon .knot { position: absolute; left: -16px; top: -18px; width: 32px; height: 30px; border-radius: 9px;
  background: radial-gradient(circle at 40% 35%, #ef5350, #b71c1c 70%); box-shadow: 0 3px 6px rgba(0,0,0,.4); }

/* while papers are thrown they fly above everything and are never clipped */
body.pv-throwing .np-rail { z-index: 95 !important; -webkit-mask-image: none !important; mask-image: none !important; overflow: visible !important; }
body.pv-throwing .gradio-container { z-index: auto !important; }

/* ---------- Plan-aligned pieces: evidence scores, stress test markers ---------- */
.np-stamp-plain { text-align: center; font-family: var(--bask); font-style: italic; font-weight: 700; font-size: 16px; margin-top: 8px; }
.np-stamp-wrap { display: flex !important; flex-direction: column; align-items: center; }
.np-src { padding: 6px 0 8px !important; border-bottom: 1px dashed rgba(26,23,20,.35) !important; }
.np-src:last-child { border-bottom: none !important; }
.np-src-top { display: flex; flex-wrap: wrap; align-items: center; gap: 2px 6px; }
.np-sim { margin-left: auto; font-family: var(--label); letter-spacing: 1px; }
.np-src-text { font-size: 16px !important; line-height: 1.5 !important; -webkit-line-clamp: 2 !important; margin: 3px 0 !important; }
.np-tr { font-size: 15px !important; -webkit-line-clamp: 1 !important; margin-top: 2px !important; padding: 2px 0 2px 10px !important; }
.np-vs { display: flex; align-items: center; gap: 8px; margin-top: 8px; font-size: 15px; flex-wrap: wrap; }
.np-vs .who { font-family: var(--label); font-size: 12px; letter-spacing: 1.2px; text-transform: uppercase; width: 76px; color: var(--ink-3); }
.np-vs .np-stamp { margin: 0 !important; }
.np-vs.base b { font-family: var(--bask); }
.np-ok, .np-flip, .np-ref { font-family: var(--label); font-size: 12px; letter-spacing: 1px; text-transform: uppercase; padding: 2px 6px; border-radius: 3px; }
.np-ok { color: #166534; border: 1.5px solid #166534; } .np-flip { color: #fff; background: #b91c1c; }
.np-ref { color: var(--ink-3); border: 1.5px dashed var(--ink-3); }
.np-sum .d b { font-family: var(--label); letter-spacing: 1px; }

/* ---------- Folded newspaper bundle (intro) ---------- */
.np-fold { position: absolute; filter: drop-shadow(0 26px 30px rgba(0,0,0,.6)); }
.np-flap { position: absolute; left: 0; right: 0; height: 50%; overflow: hidden; backface-visibility: hidden;
  background-color: var(--paper); background-image: var(--np-noise), var(--np-aging); background-size: 240px 240px, 100% 100%; }
.np-flap.top { top: 0; transform-origin: 50% 100%; border-radius: 3px 3px 0 0;
  box-shadow: inset 0 -14px 18px -10px rgba(60,40,20,.45); display: flex; flex-direction: column; justify-content: flex-end; padding: 0 22px 10px; }
.np-flap.bot { bottom: 0; transform-origin: 50% 0%; border-radius: 0 0 3px 3px;
  box-shadow: inset 0 14px 18px -10px rgba(60,40,20,.45), 0 4px 0 #d6c7a5, 0 7px 0 #c6b58f; padding: 14px 22px; }
.np-flap .mast { font-family: 'UnifrakturMaguntia', serif; font-size: clamp(26px, 2.6vw, 44px); text-align: center; color: var(--ink); line-height: 1; }
.np-flap .rule { border-top: 4px double var(--ink); margin-top: 6px; }
.np-flap .lines { height: 100%; background: repeating-linear-gradient(180deg, rgba(26,23,20,.28) 0 2px, transparent 2px 9px); opacity: .7; }

/* no curled page corners anywhere (they covered text) */
.np-spread::after, .np-coverpage::before { display: none !important; content: none !important; }
/* one-line folios */
.np-folio span:last-child { display: none; }

.np-nav { flex-wrap: nowrap !important; gap: 5px !important; }
.np-nav-btn { padding: 6px 4px !important; font-size: 13px !important; letter-spacing: .6px !important; white-space: nowrap !important; }

/* ---------- Verdict in all 4 languages ---------- */
.np-ml-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0; border-top: 1.5px solid var(--ink); }
.np-ml { padding: 8px 10px; border-bottom: 1px dashed rgba(26,23,20,.35); }
.np-ml:nth-child(odd) { border-right: 1px dashed rgba(26,23,20,.35); }
.np-ml-lang { font-family: var(--label); font-size: 13px; letter-spacing: 1.2px; text-transform: uppercase; color: var(--red); }
.np-ml-claim { font-size: 15px; line-height: 1.4; margin: 2px 0 6px; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.np-ml-stamp { font-size: 14px !important; padding: 3px 8px !important; border-width: 3px !important; letter-spacing: 1px !important; animation: none !important; transform: rotate(-4deg) !important; }
.np-ml-sent { font-size: 13px; color: var(--ink-2); font-style: italic; margin-top: 5px; line-height: 1.35; }
@media (max-width: 1250px) { .np-cols, .np-letters { column-count: 1; } .np-result-grid { grid-template-columns: 1fr; } }
@media (max-width: 900px) {
  .gradio-container { padding-left: 10px !important; padding-right: 10px !important; }
  .np-spread { flex-direction: column !important; height: auto !important; max-height: none !important; }
  .np-page { height: auto !important; max-height: none !important; overflow: visible !important; }
  .np-page > * { zoom: 1 !important; }
  .np-page { padding: 20px 18px 26px !important; border-radius: 4px !important; background-image: none !important; }
  .np-spread::after { display: none; }
  .np-arrow { width: 44px; padding: 10px 0; } .np-arrow .txt { display: none; }
  .np-hint { font-size: 14px; white-space: normal; width: 86vw; text-align: center; }
  .np-ears { grid-template-columns: 1fr; } .np-ear { display: none; }
  .np-lead-grid, .np-result-grid, .np-index, .np-sum, .np-dispatches { grid-template-columns: 1fr; }
  .np-cols, .np-letters { column-count: 1; }
  .np-index-item, .np-dispatch, .np-src { border-left: none !important; padding-left: 0; border-top: 1.5px solid var(--ink); }
  .np-sum > div + div { border-left: none; border-top: 2px solid var(--ink); }
  .np-prob { grid-template-columns: 130px 1fr 52px; }
}
"""

# Plain-language verdict wording (works for every age group).
VERDICT_ICON = {"Supports": "✓", "Refutes": "✗", "Not Enough Info": "?", ABSTAIN_LABEL: "~", NO_EVIDENCE_LABEL: "∅"}
VERDICT_WORD = {   # official labels from the project plan (printed on the stamps)
    "Supports": "SUPPORTS",
    "Refutes": "REFUTES",
    "Not Enough Info": "NOT ENOUGH INFO",
    ABSTAIN_LABEL: "UNVERIFIED",
    NO_EVIDENCE_LABEL: "NO EVIDENCE",
}
VERDICT_PLAIN = {  # plain words printed alongside, for every reader
    "Supports": "Likely true",
    "Refutes": "Likely false",
    "Not Enough Info": "Not enough info",
    ABSTAIN_LABEL: "Unsure",
    NO_EVIDENCE_LABEL: "Outside our archive",
}
VERDICT_SHORT = VERDICT_WORD  # backwards-compatible alias
SOURCE_NAMES = {"curated_kb": "Curated fact library", "xnli": "XNLI corpus"}
NATIVE_NAMES = {"en": "English", "hi": "हिन्दी", "ar": "العربية", "ru": "Русский"}
_DATE_PREFIX = re.compile(r"^\s*[^—\n]{0,30}\d[^—\n]{0,30}\s+—\s+")


def _short(verdict: str) -> str:
    return VERDICT_WORD.get(verdict, verdict.upper())


def _source_label(src: str) -> str:
    src = str(src or "")
    if src.startswith("xfact"):
        return "News fact-check (X-FACT)"
    return SOURCE_NAMES.get(src, "Evidence library")


def _clean_snippet(text: str) -> str:
    """Drop leading scraped dates such as '21 de mar. de 2020 — ' from X-FACT web snippets (display only)."""
    return _DATE_PREFIX.sub("", str(text)).strip()


def _sure_word(conf: float, tau: float) -> str:
    if conf < tau:
        return "Not sure enough"
    if conf >= 0.85:
        return "Very sure"
    if conf >= 0.70:
        return "Fairly sure"
    return "Somewhat sure"


def _strength(score: float) -> str:
    word = "Strong match" if score >= 0.85 else "Good match" if score >= 0.70 else "Partial match"
    on = max(1, min(5, round(score * 5)))
    boxes = "".join(f"<i class='{'on' if k < on else ''}'></i>" for k in range(5))
    return f"<span class='np-strength'>{boxes} {word}</span>"


def _stamp(verdict: str, extra_cls: str = "", with_icon: bool = False) -> str:
    color = VERDICT_COLORS.get(verdict, "#38322c")
    icon = f"<span class='ic'>{VERDICT_ICON.get(verdict, '')}</span>" if with_icon else f"{VERDICT_ICON.get(verdict, '')} "
    words = html.escape(_short(verdict)).replace(" ", "<br>", 1) if with_icon else html.escape(_short(verdict))
    return f"<span class='np-stamp {extra_cls}' style='--vc:{color};'>{icon}{words}</span>"


def _plain_sentence(res: dict[str, Any]) -> str:
    verdict = res["verdict"]
    if res.get("no_relevant_evidence"):
        return "Our reporters couldn't find anything close enough to this claim, so we won't guess."
    if verdict == "Supports":
        return "The best evidence we found backs this claim up."
    if verdict == "Refutes":
        return "The best evidence we found says this claim is wrong."
    if verdict == "Not Enough Info":
        return "We found related evidence, but it doesn't clearly confirm or deny the claim."
    lean = VERDICT_PLAIN.get(res.get("raw_pred_label", ""), res.get("raw_pred_label", ""))
    return (f"It leans towards <b>{html.escape(lean.lower())}</b>, but we're only {res['confidence']:.0%} sure — "
            f"not enough to print a firm answer.")


EMPTY_STATE_HTML = (
    "<div class='np'><div class='np-wait'><div class='big'>The desk is waiting for your claim</div>"
    "<p>Type one above and press <b>Check this claim</b> — or pick one of today's rumours.</p></div></div>"
)


def _render_verdict_html(res: dict[str, Any]) -> str:
    verdict = res["verdict"]
    color = VERDICT_COLORS.get(verdict, "#38322c")
    lang = res["detected_lang"]
    dir_attr = "rtl" if lang == "ar" else "ltr"
    lang_name = LANG_NAMES.get(lang, lang)
    lat_ms = float(res.get("latency_ms", 0.0))

    facts = [f"Language: <b>{html.escape(lang_name)}</b>"]
    if res.get("no_relevant_evidence"):
        best_sc = float(res.get("best_evidence_score", 0.0))
        min_ev = float(res.get("min_evidence_score", MIN_EVIDENCE_SIMILARITY))
        meter = (
            f"<div class='np-meter-t'><span>Closest match in our archive</span><b>{best_sc:.0%}</b></div>"
            f"<div class='np-meter'><div class='fill' style='width:{best_sc * 100:.1f}%;'></div>"
            f"<div class='tick' style='left:calc({min_ev * 100:.1f}% - 2px);'></div></div>"
            f"<div class='np-meter-note'>The black line marks the {min_ev:.0%} match we need before we'll judge a claim.</div>"
        )
        scores = ""
    else:
        conf, tau = float(res["confidence"]), float(res["threshold"])
        meter = (
            f"<div class='np-meter-t'><span>How sure are we? {_sure_word(conf, tau)}</span><b>{conf:.0%}</b></div>"
            f"<div class='np-meter'><div class='fill' style='width:{conf * 100:.1f}%;'></div>"
            f"<div class='tick' style='left:calc({tau * 100:.1f}% - 2px);'></div></div>"
            f"<div class='np-meter-note'>The black line marks the {tau:.0%} certainty we need before printing a firm answer.</div>"
        )
        ev0 = res["evidences"][0] if res.get("evidences") else None
        if ev0:
            facts.append(f"Main evidence in <b>{html.escape(LANG_NAMES.get(ev0['lang'], ev0['lang']))}</b>")
        rows = "".join(
            f"<div class='np-prob'><span>{VERDICT_ICON.get(k, '')} {html.escape(VERDICT_WORD.get(k, k).capitalize())}</span>"
            f"<span class='bar'><i style='width:{v * 100:.1f}%;background:{VERDICT_COLORS.get(k, '#555')};'></i></span>"
            f"<b>{v:.0%}</b></div>"
            for k, v in res["probabilities"].items()
        )
        scores = f"<details class='np-more'><summary>See the full breakdown</summary>{rows}</details>"
    if lat_ms > 0:
        facts.append(f"Checked in <b>{lat_ms:.0f} ms</b>")
    facts.append(f"Model <b>{html.escape(str(res.get('verifier_version', 'v1')).upper())}</b>")

    local_note = ""
    expl = str(res.get("explanation", ""))
    if lang != "en" and "[EN]" in expl:
        local_txt = expl.split("[EN]")[0].strip()
        if local_txt:
            local_note = (f"<details class='np-more'><summary>Explanation in {html.escape(lang_name)}</summary>"
                          f"<div dir='{dir_attr}' class='np-tr'>{html.escape(local_txt)}</div></details>")

    return (
        f"<div class='np'><article class='np-result' style='--vc:{color};' role='status' aria-live='polite'>"
        f"<div class='np-kicker'>Fact check · Detected language: {html.escape(lang_name)}</div>"
        f"<div class='np-result-grid'><div>"
        f"<h2 dir='{dir_attr}' class='np-claim'>“{html.escape(res['claim'])}”</h2>"
        f"<p class='np-verdict-line'><b>Our verdict: {html.escape(VERDICT_PLAIN.get(verdict, verdict))}.</b> {_plain_sentence(res)}</p>"
        f"</div><div class='np-stamp-wrap'>{_stamp(verdict, 'mid', with_icon=True)}"
        f"<div class='np-stamp-plain'>{html.escape(VERDICT_PLAIN.get(verdict, ''))}</div></div></div>"
        f"{meter}{scores}{local_note}</article></div>"
    )


def _render_evidence_html(
    evidences: list[dict[str, Any]],
    best_score: float | None = None,
    min_score: float = MIN_EVIDENCE_SIMILARITY,
    source_map: dict[str, str] | None = None,
    user_lang: str = "en",
) -> str:
    """Top-3 cross-lingual evidence snippets with language tags and similarity scores (as specified in the plan)."""
    if not evidences:
        return ""
    source_map = source_map or {}
    cards = []
    for idx, ev in enumerate(evidences[:3], start=1):
        dir_ev = "rtl" if ev["lang"] == "ar" else "ltr"
        text = _clean_snippet(ev["text"])
        loc = _clean_snippet(ev.get("localized_text", ""))
        show_tr = idx == 1 and bool(loc) and normalize_text(loc) != normalize_text(text)
        tr_dir = "rtl" if user_lang == "ar" else "ltr"
        tr_html = (f"<div dir='{tr_dir}' class='np-tr'><b>{html.escape(LANG_NAMES.get(user_lang, user_lang))}:</b> "
                   f"{html.escape(loc)}</div>") if show_tr else ""
        score = max(0.0, min(float(ev["score"]), 1.0))
        main_tag = "<span class='m'>★ Main</span>" if idx == 1 else ""
        cards.append(
            f"<div class='np-src{' main' if idx == 1 else ''}' style='animation-delay:{idx * 0.12:.2f}s'>"
            f"<div class='np-src-top'>{main_tag}<b>{idx}</b> · {html.escape(ev['lang'].upper())} "
            f"{html.escape(NATIVE_NAMES.get(ev['lang'], ev['lang']))} · "
            f"{html.escape(_source_label(source_map.get(str(ev.get('doc_id')), '')))}"
            f"<span class='np-sim'>similarity <b>{score:.2f}</b></span></div>"
            f"<div dir='{dir_ev}' class='np-src-text'>{html.escape(text)}</div>{tr_html}</div>"
        )
    return (
        f"<div class='np'><div class='np-src-h'>Top evidence ({len(cards)})</div>"
        f"<div class='np-srcs'>{''.join(cards)}</div></div>"
    )


def _render_multilang_html(res: dict[str, Any], translations: dict[str, str]) -> str:
    """The verdict shown in English, Hindi, Arabic and Russian side by side (hand-written verdict words)."""
    verdict = res["verdict"]
    color = VERDICT_COLORS.get(verdict, "#38322c")
    src = res["detected_lang"]
    show_conf = not res.get("no_relevant_evidence")
    cards = []
    for lang in LANGS:
        d = "rtl" if lang == "ar" else "ltr"
        word = MULTI_VERDICT_WORDS.get(verdict, {}).get(lang, _short(verdict))
        sentence = MULTI_SENTENCES.get(verdict, {}).get(lang, "")
        conf = f" · {CONFIDENCE_WORD[lang]}: {float(res['confidence']):.0%}" if show_conf else ""
        tag = f" · {ORIGINAL_WORD[lang]}" if lang == src else ""
        cards.append(
            f"<div class='np-ml' dir='{d}'><div class='np-ml-lang'>{html.escape(NATIVE_NAMES.get(lang, lang))}{html.escape(tag)}</div>"
            f"<div class='np-ml-claim'>“{html.escape(translations.get(lang, ''))}”</div>"
            f"<span class='np-stamp np-ml-stamp' style='--vc:{color};'>{VERDICT_ICON.get(verdict, '')} {html.escape(word)}</span>"
            f"<div class='np-ml-sent'>{html.escape(sentence)}{html.escape(conf)}</div></div>"
        )
    return (f"<div class='np'><div class='np-src-h'>Verdict in all 4 languages</div>"
            f"<div class='np-ml-grid'>{''.join(cards)}</div></div>")


def _render_stress_html(out: dict[str, Any]) -> str:
    """4-language adversarial stress test: PolyVerity vs the BM25 baseline, with match / flip markers per language."""
    rows = out["rows"]

    def agree(labels: list[str]) -> int:
        return max(labels.count(x) for x in set(labels)) if labels else 0

    ours_labels = [r["ours_verdict"] if r["ours_verdict"] == NO_EVIDENCE_LABEL else r["ours_raw_label"] for r in rows]
    base_labels = [r["b1b_verdict"] for r in rows]
    n_ours, n_base, n = agree(ours_labels), agree(base_labels), len(rows)

    def summary(who: str, k: int, desc: str) -> str:
        ok = k == n
        col = "#166534" if ok else "#b91c1c"
        word = "CONSISTENT" if ok else "INCONSISTENT"
        return (f"<div style='--sc:{col};'><div class='who'>{html.escape(who)}</div>"
                f"<div class='big'>{'✓' if ok else '✗'} {k} of {n} agree</div><div class='d'><b>{word}</b> · {html.escape(desc)}</div></div>")

    head = (f"<div class='np-sum'>{summary('PolyVerity', n_ours, 'BGE-M3 + mDeBERTa')}"
            f"{summary('Baseline (B1b)', n_base, 'BM25 + TF-IDF')}</div>")

    def mark(label: str, ref: str) -> str:
        return "<span class='np-ok'>✓ match</span>" if label == ref else "<span class='np-flip'>✗ flips</span>"

    cards = []
    for i, (r, lab, base) in enumerate(zip(rows, ours_labels, base_labels)):
        shown = r["ours_verdict"]
        d = "rtl" if r["lang"] == "ar" else "ltr"
        ref_i = next((k for k, row in enumerate(rows) if row.get("is_source")), 0)
        ref_o, ref_b = ours_labels[ref_i], base_labels[ref_i]
        o_mark = "<span class='np-ref'>original</span>" if i == ref_i else mark(lab, ref_o)
        b_mark = "<span class='np-ref'>original</span>" if i == ref_i else mark(base, ref_b)
        cards.append(
            f"<div class='np-dispatch' style='animation-delay:{i * 0.12:.2f}s'>"
            f"<div class='city'>{html.escape(NATIVE_NAMES.get(r['lang'], r['language_name']))}</div>"
            f"<div dir='{d}' class='txt'>{html.escape(r['translated_claim'])}</div>"
            f"<div class='np-vs'><span class='who'>PolyVerity</span>{_stamp(shown)}{o_mark}</div>"
            f"<div class='np-vs base'><span class='who'>Baseline</span>"
            f"<b>{html.escape(VERDICT_PLAIN.get(base, base))}</b>{b_mark}</div></div>"
        )
    return f"<div class='np'>{head}<div class='np-dispatches'>{''.join(cards)}</div></div>"


def _render_translation_html(res: dict[str, Any]) -> str:
    src, tgt = res["src_lang"], res["tgt_lang"]
    d_out = "rtl" if tgt == "ar" else "ltr"
    d_in = "rtl" if src == "ar" else "ltr"
    return (
        "<div class='np'><article class='np-result np-tr-result'>"
        f"<div class='np-kicker'>Translation · {html.escape(LANG_NAMES.get(src, src))} → {html.escape(LANG_NAMES.get(tgt, tgt))}</div>"
        f"<div dir='{d_out}' class='np-tr-out'>{html.escape(res['translation'])}</div>"
        f"<div class='np-tr-orig'><b>Original ({html.escape(NATIVE_NAMES.get(src, src))}):</b> "
        f"<span dir='{d_in}'>{html.escape(res['source_text'])}</span></div>"
        f"<div class='np-facts'>Translated by <b>{html.escape(res.get('engine', 'NLLB-200'))}</b>"
        f" &nbsp;·&nbsp; <b>{float(res.get('latency_ms', 0)):.0f} ms</b></div>"
        "</article></div>"
    )


TRANSLATE_EMPTY_HTML = (
    "<div class='np'><div class='np-wait'><div class='big'>Nothing to translate yet</div>"
    "<p>Type on the left, pick a language, press <b>Translate</b>.</p></div></div>"
)


def _today() -> str:
    import datetime as _dt

    d = _dt.date.today()
    return f"{d.strftime('%A')}, {d.strftime('%B')} {d.day}, {d.year}"


def _folio(page_no: int, section: str) -> str:
    return (f"<div class='np'><div class='np-folio'><span class='g'>The PolyVerity Times</span>"
            f"<span>Page {page_no} · {html.escape(section)}</span><span>{_today()}</span></div></div>")


def _cover_html() -> str:
    """The folded front cover: name, headline, a photo, and what's inside. Nothing else."""
    inside = (("check", "Live Fact-Check", "P. 2"), ("world", "4-Language Stress Test", "P. 4"),
              ("translate", "The Translation Desk", "P. 6"), ("guide", "Reader's Guide", "P. 8"))
    items = "".join(
        f"<li data-pv-go='{pid}' role='link' tabindex='0'><span>{t}</span><i class='lead'></i><small>{pg}</small></li>"
        for pid, t, pg in inside
    )
    return (
        "<div class='np'>"
        "<div class='np-mast np-cover-mast'>The PolyVerity Times</div>"
        f"<div class='np-dateline'><span>{_today()}</span><span>EN · हिन्दी · العربية · RU</span></div>"
        "<div class='np-cover-h'>Is it true?</div>"
        "<div class='np-sub'>Check any claim, in 4 languages</div>"
        "<div class='np-cover-row'>"
        f"<div><div class='np-box'><div class='np-box-h'>Inside</div><ol class='np-cover-list'>{items}</ol></div></div>"
        "</div></div>"
    )


def _rail_sources(engine: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Real content for the side piles: the pipeline's own cached verdicts + passages from the curated evidence KB."""
    cache = getattr(engine, "demo_cache", None) or {}
    paths = getattr(engine, "paths", None)
    if not cache.get("tab1"):
        try:
            paths = paths or ensure_dirs()
            if paths["demo_cache"].exists():
                cache = load_json(paths["demo_cache"])
        except Exception:
            cache = {}
    verdicts = [r for r in (cache.get("tab1") or {}).values() if isinstance(r, dict) and r.get("verdict")]
    kb: list[dict[str, Any]] = []
    try:
        paths = paths or ensure_dirs()
        kb_path = paths.get("curated_kb")
        if kb_path is not None and Path(kb_path).exists():
            kb = [p for p in load_json(kb_path) if isinstance(p, dict) and p.get("text")]
    except Exception:
        kb = []
    return verdicts, kb


def _rails_html(verdicts: list[dict[str, Any]], kb: list[dict[str, Any]]) -> str:
    """Two piles of little papers drifting down the desk. Every item is real project data:
    a cached pipeline verdict (claim, stamp, confidence, top evidence) or an evidence passage from the curated KB."""
    def short(t: str, n: int) -> str:
        t = _clean_snippet(t)
        return t if len(t) <= n else t[: n - 1].rstrip() + "…"

    tilts = ("-7deg", "5deg", "-3deg", "8deg", "-9deg", "4deg", "-5deg", "7deg", "-2deg", "6deg")
    shifts = ("-14px", "12px", "-6px", "16px", "-18px", "8px", "-10px", "14px", "-4px", "10px")

    def wrap(i: int, inner: str) -> str:
        return (f"<div class='np-mini' style='--tilt:{tilts[i % 10]};--shift:{shifts[i % 10]};z-index:{(i * 7) % 5 + 1}'>"
                f"<div class='m'>The PolyVerity Times</div>{inner}<div class='lines'></div></div>")

    def verdict_mini(i: int, r: dict[str, Any]) -> str:
        lang = str(r.get("detected_lang", ""))
        d = "rtl" if lang == "ar" else "ltr"
        ev = (r.get("evidences") or [{}])[0]
        ev_txt = ev.get("localized_text") or ev.get("text") or ""
        conf = "" if r.get("no_relevant_evidence") else f"{float(r.get('confidence', 0)):.0%} sure"
        return wrap(i, f"<div class='d'><span>Fact check · {html.escape(lang.upper())}</span><span>{conf}</span></div>"
                       f"<div class='h' dir='{d}'>{html.escape(short(str(r.get('claim', '')), 70))}</div>"
                       f"{_stamp(str(r['verdict']))}"
                       + (f"<div class='t' dir='{'rtl' if ev.get('lang') == 'ar' and ev_txt == ev.get('text') else 'ltr'}'>"
                          f"{html.escape(short(ev_txt, 80))}</div>" if ev_txt else ""))

    def kb_mini(i: int, p: dict[str, Any]) -> str:
        lang = str(p.get("lang", ""))
        d = "rtl" if lang == "ar" else "ltr"
        topic = str(p.get("topic", "")).replace("_", " ").strip().title()
        return wrap(i, f"<div class='d'><span>Evidence archive · {html.escape(lang.upper())}</span><span></span></div>"
                       f"<div class='h'>{html.escape(topic)}</div>"
                       f"<div class='t' dir='{d}'>{html.escape(short(str(p['text']), 110))}</div>")

    # one KB passage per topic, rotating through the four languages, so the piles stay varied
    picked, seen = [], set()
    for k, p in enumerate(kb):
        topic = p.get("topic")
        if topic in seen or p.get("lang") != LANGS[len(picked) % len(LANGS)]:
            continue
        seen.add(topic)
        picked.append(p)
        if len(picked) >= 10:
            break
    items = []
    for j in range(max(len(verdicts), len(picked))):
        if j < len(verdicts):
            items.append(("v", verdicts[j]))
        if j < len(picked):
            items.append(("k", picked[j]))
    if not items:
        return ""
    minis = [verdict_mini(i, x) if kind == "v" else kb_mini(i, x) for i, (kind, x) in enumerate(items)]
    left, right = "".join(minis[0::2]), "".join(minis[1::2])
    # each track holds its papers twice so the endless downward drift loops seamlessly
    return (f"<div class='np-rail left' aria-hidden='true'><div class='np-rail-track'>{left}{left}</div></div>"
            f"<div class='np-rail right' aria-hidden='true'><div class='np-rail-track'>{right}{right}</div></div>")


def _guide_html(engine: Any) -> tuple[str, str]:
    """Stamp legend + reader questions, describing what this code actually does (values read from the engine/config)."""
    tau = float(getattr(engine, "default_threshold", 0.0))
    items = (
        ("Supports", "The retrieved evidence entails the claim."),
        ("Refutes", "The retrieved evidence contradicts the claim."),
        ("Not Enough Info", "Related evidence, but it neither confirms nor contradicts."),
        (ABSTAIN_LABEL, f"Calibrated confidence is below the {tau:.0%} threshold, so no firm verdict."),
        (NO_EVIDENCE_LABEL, f"No evidence passes the {MIN_EVIDENCE_SIMILARITY:.2f} relevance gate, so we don't guess."),
    )
    rows = "".join(
        f"<div class='np-legend-row'><div>{_stamp(k)}</div><div><h4>{VERDICT_PLAIN[k]}</h4><p>{d}</p></div></div>"
        for k, d in items
    )
    ver = str(getattr(engine, "verifier_version", "v1")).upper()
    rerank = " + bge-reranker-v2-m3" if getattr(engine, "has_reranker", False) else ""
    letters = (
        ("“Which languages work?”", "English, Hindi (Devanagari), Arabic (right-to-left) and Russian (Cyrillic). "
                                    "The language is detected from the script."),
        ("“Where's the evidence from?”", "Our indexed corpus: XNLI premises and X-FACT evidence snippets in all four "
                                          "languages, plus a curated fact library. It is searched across languages without translating first."),
        ("“Which models are used?”", f"BGE-M3 retrieval{rerank}, the {ver} mDeBERTa-v3 verifier with temperature "
                                      "calibration, and NLLB-200 for translation. All open-source, no paid APIs."),
        ("“Why ‘unverified’ sometimes?”", f"When calibrated confidence is under {tau:.0%}, we show UNVERIFIED instead of guessing."),
    )
    letters_html = "".join(f"<div class='np-letter'><div class='q'>{q}</div><div class='a'>{a}</div></div>" for q, a in letters)
    legend = (
        "<div class='np'><div class='np-src-h' style='margin-top:6px;'>Our stamps, explained</div>"
        f"<div class='np-legend' style='grid-template-columns:1fr;'>{rows}</div></div>"
    )
    letters_page = (
        "<div class='np'><div class='np-section' style='font-size:clamp(34px,3.6vw,54px);'>Letters to the Editor</div>"
        f"<div class='np-letters'>{letters_html}</div></div>"
    )
    return legend, letters_page


def _section_head(page_no: int, title: str, deck: str) -> str:
    return f"<div class='np'><div class='np-section'>{html.escape(title)}</div><p class='np-section-deck'>{deck}</p></div>"


def _step_label(n: str, title: str, hint: str = "") -> str:
    hint_html = f"<div class='np-step-hint'>{hint}</div>" if hint else ""
    return f"<div class='np'><div class='np-step'><span class='n'>{n}</span>{title}</div>{hint_html}</div>"


def _supported_kwargs(fn: Any, **kwargs: Any) -> dict[str, Any]:
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    return {k: v for k, v in kwargs.items() if k in params}


NAV_PAGES = (("cover", "Cover"), ("check", "Check"), ("world", "Stress"), ("translate", "Translate"), ("guide", "Guide"))


def build_gradio_app(engine: Any) -> Any:
    import gradio as gr

    corpus = getattr(engine, "corpus_df", None)
    source_map: dict[str, str] = {}
    if corpus is not None and "source" in getattr(corpus, "columns", []):
        source_map = dict(zip(corpus["doc_id"].astype(str), corpus["source"].astype(str)))

    ver_tag = str(getattr(engine, "verifier_version", "v1")).upper()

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
            return ("<div class='np'><div class='np-wait'><div class='big'>Type a claim first (English, हिन्दी, العربية or Русский)</div>"
                    "<p>Then press the button and our four desks will each check it.</p></div></div>")
        return _render_stress_html(engine.stress_test_4lang(en_claim, threshold=threshold, min_evidence_score=min_ev_score))

    def _make_quick_handler(item: dict[str, str]):
        def _handler(threshold: float, min_ev_score: float) -> tuple[str, str, str, str, str]:
            v_html, m_html, e_html = run_tab1(item["claim"], threshold, min_ev_score)
            return item["claim"], item["en_seed"], v_html, m_html, e_html
        return _handler

    def _go_js(pid: str) -> str:
        return f"() => {{ if (window.pvGo) window.pvGo('{pid}'); }}"

    def nav_row(current: str) -> None:
        with gr.Row(elem_classes=["np-nav"]):
            for pid, label in NAV_PAGES:
                cls = ["np-nav-btn"] + (["np-nav-active"] if pid == current else [])
                b = gr.Button(label, elem_classes=cls, size="sm", min_width=120)
                b.click(fn=None, js=_go_js(pid))

    def turn_button(label: str, pid: str) -> None:
        b = gr.Button(label, elem_classes=["np-turn"])
        b.click(fn=None, js=_go_js(pid))

    blocks_kwargs = _supported_kwargs(
        gr.Blocks.__init__, title="The PolyVerity Times — Check if it's true", head=UI_FONTS_HEAD, js=UI_APP_JS
    )
    with gr.Blocks(**blocks_kwargs) as demo:
        # CSS is injected through an HTML block so it works the same on Gradio 5 and 6.
        gr.HTML(f"<style>{UI_CSS}</style>", elem_classes=["pv-bare"])

        # Each section is an open two-page spread: a gr.Row holding a left and a right page column.
        def spread(pid: str):
            return gr.Row(elem_id=f"pv-spread-{pid}", elem_classes=["np-spread"], equal_height=True)

        def page(side: str):
            return gr.Column(elem_classes=["np-page", f"np-{side}"], scale=1, min_width=0)

        gr.HTML(_rails_html(*_rail_sources(engine)), elem_classes=["pv-bare"])

        # ------------------------------ Page 1: the folded cover ------------------------------
        with gr.Row(elem_id="pv-spread-cover", elem_classes=["np-spread"], equal_height=True):
            with gr.Column(elem_classes=["np-page", "np-coverpage"], scale=1, min_width=0):
                gr.HTML(_cover_html(), elem_classes=["pv-bare"])
                turn_button("Open the paper  →", "check")

        # ------------------------------ Pages 3–4: Fact Check Desk ------------------------------
        with spread("check"):
            with page("left"):
                nav_row("check")
                gr.HTML(_section_head(2, "Live Fact-Check", "Paste a claim in any of 4 languages. We stamp the verdict."), elem_classes=["pv-bare"])
                gr.HTML(_step_label("1", "Your claim", "English, हिन्दी, العربية or Русский"),
                        elem_classes=["pv-bare"])
                claim_box = gr.Textbox(lines=2, value="", label="Your claim", show_label=False,
                                       placeholder="For example: Drinking hot water cures COVID-19")
                with gr.Row():
                    verify_btn = gr.Button("Check it  →", elem_classes=["np-go"], scale=3)
                    clear_btn = gr.Button("Clear", elem_classes=["np-clear"], scale=1)
                gr.HTML(_step_label("2", "Or tap an example"),
                        elem_classes=["pv-bare"])
                quick_btns: list[tuple[Any, dict[str, str]]] = []
                examples = [CURATED_DEMO_CLAIMS[k] for k in (0, 1, 2, 3)]   # Hindi, Russian, Arabic, English
                for i in range(0, len(examples), 2):
                    with gr.Row():
                        for item in examples[i:i + 2]:
                            btn = gr.Button(item["pill"], elem_classes=["np-clip"])
                            quick_btns.append((btn, item))
                multilang_out = gr.HTML(elem_classes=["pv-bare"])
            with page("right"):
                gr.HTML(_folio(3, "Today's verdict"), elem_classes=["pv-bare"])
                verdict_out = gr.HTML(value=EMPTY_STATE_HTML, elem_classes=["pv-bare"])
                evidence_out = gr.HTML(elem_classes=["pv-bare"])

        # ------------------------------ Pages 5–6: World Desk ------------------------------
        with spread("world"):
            with page("left"):
                nav_row("world")
                gr.HTML(_section_head(4, "The Stress Test", "One claim in any of the 4 languages, translated into the other three. "
                                      "A trustworthy checker gives the same verdict every time."), elem_classes=["pv-bare"])
                gr.HTML(_step_label("1", "Your claim", "English, हिन्दी, العربية or Русский"), elem_classes=["pv-bare"])
                en_seed_box = gr.Textbox(lines=2, value=CURATED_DEMO_CLAIMS[3]["en_seed"], label="Claim (English, Hindi, Arabic or Russian)",
                                         show_label=False)
                stress_btn = gr.Button("Run the 4-language test  →", elem_classes=["np-go"])
            with page("right"):
                gr.HTML(_folio(5, "PolyVerity vs baseline"), elem_classes=["pv-bare"])
                stress_out = gr.HTML(value=("<div class='np'><div class='np-wait'><div class='big'>Ready for the stress test</div>"
                                            "<p>Press the button to compare.</p></div></div>"),
                                     elem_classes=["pv-bare"])

        # ------------------------------ Pages 6–7: Translation Desk ------------------------------
        lang_choices = [("English", "en"), ("हिन्दी · Hindi", "hi"), ("العربية · Arabic", "ar"), ("Русский · Russian", "ru")]
        with spread("translate"):
            with page("left"):
                nav_row("translate")
                gr.HTML(_section_head(6, "The Translation Desk", "Read any text in your own language."), elem_classes=["pv-bare"])
                gr.HTML(_step_label("1", "Text to translate"), elem_classes=["pv-bare"])
                tr_in = gr.Textbox(lines=3, value="", label="Text to translate", show_label=False,
                                   placeholder="Type or paste text in English, हिन्दी, العربية or Русский")
                gr.HTML(_step_label("2", "From"), elem_classes=["pv-bare"])
                tr_from = gr.Radio(choices=[("Detect it for me", "auto")] + lang_choices, value="auto",
                                   show_label=False, elem_classes=["np-radio"])
                gr.HTML(_step_label("3", "Into"), elem_classes=["pv-bare"])
                tr_to = gr.Radio(choices=lang_choices, value="en", show_label=False, elem_classes=["np-radio"])
                tr_btn = gr.Button("Translate  →", elem_classes=["np-go"])
            with page("right"):
                gr.HTML(_folio(7, "Translation"), elem_classes=["pv-bare"])
                tr_out = gr.HTML(value=TRANSLATE_EMPTY_HTML, elem_classes=["pv-bare"])
                tr_state = gr.State("")
                tr_check_btn = gr.Button("Fact-check this translation  →", elem_classes=["np-turn"])

        # ------------------------------ Pages 8–9: Reader's Guide ------------------------------
        guide_left, guide_right = _guide_html(engine)
        with spread("guide"):
            with page("left"):
                nav_row("guide")
                gr.HTML(_section_head(8, "Reader's Guide", "What our stamps mean."),
                        elem_classes=["pv-bare"])
                gr.HTML(guide_left, elem_classes=["pv-bare"])
            with page("right"):
                gr.HTML(_folio(9, "Letters"), elem_classes=["pv-bare"])
                gr.HTML(guide_right, elem_classes=["pv-bare"])
                with gr.Accordion("Editor's settings (optional)", open=False):
                    thresh_slider = gr.Slider(
                        minimum=0.35, maximum=0.95, value=float(engine.default_threshold), step=0.01,
                        label="How sure must we be before printing an answer?",
                        info="Higher = more “unsure” answers, but firm answers are more reliable.",
                    )
                    min_ev_slider = gr.Slider(
                        minimum=0.40, maximum=0.85, value=float(MIN_EVIDENCE_SIMILARITY), step=0.01,
                        label="How close must the evidence be?",
                        info="If nothing is at least this similar, we print “no evidence found”.",
                    )
                with gr.Row():
                    turn_button("← Back to the cover", "cover")
                    turn_button("Check a claim now →", "check")

        # -------------------------------- Wiring --------------------------------
        verify_btn.click(fn=run_tab1, inputs=[claim_box, thresh_slider, min_ev_slider], outputs=[verdict_out, multilang_out, evidence_out])
        claim_box.submit(fn=run_tab1, inputs=[claim_box, thresh_slider, min_ev_slider], outputs=[verdict_out, multilang_out, evidence_out])
        clear_btn.click(fn=lambda: ("", EMPTY_STATE_HTML, "", ""), outputs=[claim_box, verdict_out, multilang_out, evidence_out])
        for btn, item in quick_btns:
            btn.click(
                fn=_make_quick_handler(item),
                inputs=[thresh_slider, min_ev_slider],
                outputs=[claim_box, en_seed_box, verdict_out, multilang_out, evidence_out],
            )
        stress_btn.click(fn=run_tab2, inputs=[en_seed_box, thresh_slider, min_ev_slider], outputs=[stress_out])

        def run_translate(text: str, src: str, tgt: str) -> tuple[str, str]:
            if not normalize_text(text):
                return TRANSLATE_EMPTY_HTML, ""
            res = engine.translate(text, src_lang=src, tgt_lang=tgt)
            return _render_translation_html(res), res["translation"]

        tr_btn.click(fn=run_translate, inputs=[tr_in, tr_from, tr_to], outputs=[tr_out, tr_state])
        tr_in.submit(fn=run_translate, inputs=[tr_in, tr_from, tr_to], outputs=[tr_out, tr_state])
        tr_check_btn.click(fn=lambda t: t, inputs=[tr_state], outputs=[claim_box]).then(fn=None, js=_go_js("check"))
        en_seed_box.submit(fn=run_tab2, inputs=[en_seed_box, thresh_slider, min_ev_slider], outputs=[stress_out])

    # Gradio 6 moved head/js from Blocks() to launch(). Wrap launch() so the page-turn / intro scripts and fonts are
    # always injected, including when the notebook calls a plain `app.launch(share=True)`.
    launch_extra = _supported_kwargs(
        gr.Blocks.launch,
        **{k: v for k, v in {"head": UI_FONTS_HEAD, "js": UI_APP_JS}.items() if k not in blocks_kwargs},
    )
    demo._pv_launch_kwargs = launch_extra
    _orig_launch = demo.launch

    def _launch_with_ui(*args: Any, **kwargs: Any) -> Any:
        for key, val in launch_extra.items():
            kwargs.setdefault(key, val)
        return _orig_launch(*args, **kwargs)

    demo.launch = _launch_with_ui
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
