"""05_gradio_demo.py — Two-Tab PolyVerity Gradio Demo (--stub CPU mode, --build-cache, and live Colab)."""

from __future__ import annotations

import argparse
import hashlib
import html
import importlib
import itertools
import json
import pickle
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config as _pv_config

if not hasattr(_pv_config, "DenseBGEV4Encoder"):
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
    DenseBGEV4Encoder,
    FastBM25Scorer,
    NLLBTranslator,
    apply_abstention,
    apply_per_language_temperature,
    asymmetric_decisive_topk_aggregation,
    decisive_top5_aggregation,
    deduplicate_candidate_indices,
    detect_lang,
    ensure_dirs,
    get_torch_dtype,
    get_vram_gb,
    load_json,
    mount_drive_if_colab,
    normalize_text,
    reciprocal_rank_fusion,
    reciprocal_rank_fusion_multi,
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
    verifier_version = "v4-stub"
    model_badge = "V4 · 3-Model Ensemble (Stub)"
    has_reranker = True

    def __init__(
        self,
        default_threshold: float = 0.65,
        default_min_evidence_score: float = MIN_EVIDENCE_SIMILARITY,
    ) -> None:
        self.default_threshold = default_threshold
        self.default_min_evidence_score = default_min_evidence_score
        self.demo_cache: dict[str, Any] = {"tab1": {}, "tab2": {}}
        self._populate_stub_cache()

    def _populate_stub_cache(self) -> None:
        cache: dict[str, Any] = {"tab1": {}, "tab2": {}}
        for item in CURATED_DEMO_CLAIMS:
            c = normalize_text(item["claim"])
            s = normalize_text(item["en_seed"])
            cache["tab1"][c] = self.fact_check(c)
            cache["tab2"][s] = self.stress_test_4lang(s)
        self.demo_cache = cache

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
        stub_temp = 1.08
        raw_probs = softmax_np(np.log(np.clip(probs, 1e-6, 1.0)) * stub_temp, temperature=1.0)
        explanation = (
            f"[STUB MODE · {self.verifier_version.upper()}] Detected script language: "
            f"{LANG_NAMES.get(lang, lang)} ({lang}). Top cross-lingual evidence similarity={best_score:.3f}. "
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
            "raw_probabilities": {LABEL_ID2STR[i]: float(raw_probs[i]) for i in range(3)},
            "temperature": stub_temp,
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
            "verifier_version": self.verifier_version,
            "min_evidence_score": min_ev,
            "rows": rows,
            "ours_consistent": len(ours_set) == 1,
            "b1b_consistent": len(b1b_set) == 1,
        }


# ---------------------------------------------------------------------------
# Live Engine (Actual Trained Pipeline + Incremental KB Sync + Real Cache)
# ---------------------------------------------------------------------------
class LivePolyVerityEngine:
    """Real GPU/CPU inference engine prioritizing V4 (BGE-M3-V4 + 3-Model Ensemble), with V2/V1 fallback."""

    mode = "live"

    def __init__(
        self,
        paths: dict[str, Path] | None = None,
        use_cache: bool = True,
        use_reranker: bool = True,
        require_v4: bool = False,
    ) -> None:
        self.paths = paths or ensure_dirs()
        self.use_cache = use_cache
        self.default_min_evidence_score = MIN_EVIDENCE_SIMILARITY
        self.kb_updated = False

        v4_artifacts = [
            self.paths["bge_v4_dir"] / "config.json",
            self.paths["faiss_index_v4"],
            self.paths["mdeberta_v4_dir"] / "config.json",
            self.paths["temperature_v4_json"],
            self.paths["threshold_v4_json"],
        ]
        has_v4 = all(p.exists() for p in v4_artifacts)
        if require_v4 and not has_v4:
            missing_v4 = [str(p) for p in v4_artifacts if not p.exists()]
            raise FileNotFoundError(
                "V4 artifacts are required (require_v4=True) but missing:\n  - "
                + "\n  - ".join(missing_v4)
                + "\nRun 09_upgrade_pipeline_v4.py first, or launch with `--stub` for UI testing."
            )

        has_v2 = (
            (self.paths["mdeberta_v2_dir"] / "config.json").exists()
            and self.paths["temperature_v2_json"].exists()
            and self.paths["threshold_v2_json"].exists()
        )
        if has_v4:
            self.verifier_version = "v4"
            active_faiss_path = self.paths["faiss_index_v4"]
            verifier_dir = self.paths["mdeberta_v4_dir"]
            temp_path = self.paths["temperature_v4_json"]
            thresh_path = self.paths["threshold_v4_json"]
        elif has_v2:
            self.verifier_version = "v2"
            active_faiss_path = self.paths["faiss_index"]
            verifier_dir = self.paths["mdeberta_v2_dir"]
            temp_path = self.paths["temperature_v2_json"]
            thresh_path = self.paths["threshold_v2_json"]
        else:
            self.verifier_version = "v1"
            active_faiss_path = self.paths["faiss_index"]
            verifier_dir = self.paths["mdeberta_best_dir"]
            temp_path = self.paths["temperature_json"]
            thresh_path = self.paths["threshold_json"]

        # Verify required trained artifacts exist BEFORE importing heavy ML deps (never fall back to mocks!)
        required = [
            self.paths["corpus"],
            active_faiss_path,
            self.paths["corpus_ids"],
            verifier_dir / "config.json",
            temp_path,
            thresh_path,
            self.paths["tfidf_lr_bm25"],
            self.paths["bm25_pkl"],
        ]
        if has_v4:
            required.append(self.paths["bge_v4_dir"] / "config.json")
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing trained PolyVerity artifacts required for live mode:\n  - "
                + "\n  - ".join(missing)
                + "\nRun scripts 01-04 (and 09 for V4) first, or launch with `--stub` for UI testing."
            )

        import faiss
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = get_torch_dtype() if self.device == "cuda" else torch.float32
        if has_v4:
            self.bge_model: Any = DenseBGEV4Encoder(
                self.paths["bge_v4_dir"],
                device=self.device,
                dtype=dtype,
                max_seq_length=MAX_BGE_LEN,
            )
        else:
            from sentence_transformers import SentenceTransformer

            self.bge_model = SentenceTransformer(
                BGE_MODEL_NAME,
                device=self.device,
                model_kwargs={"torch_dtype": dtype},
            )
            self.bge_model.max_seq_length = MAX_BGE_LEN

        # Incrementally append any new curated KB passages (<2s on L4) without retraining
        added_kb = sync_curated_kb_index(
            paths=self.paths,
            bge_model=self.bge_model,
            device=self.device,
            faiss_index_path=active_faiss_path,
        )
        self.kb_updated = added_kb > 0

        self.corpus_df = pd.read_parquet(self.paths["corpus"])
        self.doc_text_map = dict(zip(self.corpus_df["doc_id"].astype(str), self.corpus_df["text"].astype(str)))
        self.doc_lang_map = dict(zip(self.corpus_df["doc_id"].astype(str), self.corpus_df["lang"].astype(str)))

        self.faiss_index = faiss.read_index(str(active_faiss_path))
        self.corpus_ids = np.load(self.paths["corpus_ids"], allow_pickle=True)
        self.doc_id_to_idx = {str(did): i for i, did in enumerate(self.corpus_ids)}
        self.unit_vecs: np.ndarray | None = None
        self.char_bundle: dict[str, Any] | None = None
        self.char_pos_lut: np.ndarray | None = None

        if has_v4:
            vecs = np.ascontiguousarray(self.faiss_index.reconstruct_n(0, self.faiss_index.ntotal), dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            self.unit_vecs = vecs / np.maximum(norms, 1e-12)
            if self.paths["tfidf_char_retriever"].exists():
                self.char_bundle = joblib.load(self.paths["tfidf_char_retriever"])
                self.char_pos_lut = np.asarray(
                    [self.doc_id_to_idx.get(str(d), -1) for d in self.char_bundle["doc_ids"]],
                    dtype=np.int64,
                )

        temp_payload = load_json(temp_path)
        self.top1_temps: dict[str, float] = temp_payload.get(
            "per_lang_temperatures",
            temp_payload.get(
                "top1_temperatures",
                {"global": float(temp_payload.get("temperature", 1.0))},
            ),
        )
        self.temperature = float(temp_payload.get("temperature", self.top1_temps.get("global", 1.0)))
        self.best3_temps: dict[str, float] = temp_payload.get("best3_temperatures", self.top1_temps)
        self.selected_mode = str(
            temp_payload.get("selected_mode", "3model_asymmetric_decisive_top8" if has_v4 else "top1")
        )
        self.nli_pair_order = str(
            temp_payload.get("nli_pair_order", "evidence_claim" if (has_v4 or has_v2) else "claim_evidence")
        )
        self.decisive_gamma = float(temp_payload.get("decisive_gamma", 0.50))
        self.rerank_dense_weight = float(temp_payload.get("rerank_dense_weight", 0.50))
        self.dedup_cosine = float(temp_payload.get("dedup_cosine", 0.78))
        self.blend_weights: dict[str, float] = dict(
            temp_payload.get("blend_weights", {"dense": 0.85, "rerank": 0.05, "rrf": 0.10})
        )
        self.asym_params: dict[str, Any] = dict(
            temp_payload.get(
                "asymmetric_params",
                {"gamma_sup": 0.27, "gamma_ref": 0.32, "beta": 1.0, "nei_ratio": 1.15, "max_k": 5},
            )
        )

        raw_tau = float(load_json(thresh_path)["threshold"])
        if has_v4 and raw_tau < 0.55:
            self.default_threshold = 0.65
            print(f"[LIVE] threshold_v4.json val tau={raw_tau:.2f} -> using calibrated demo abstention tau=0.65")
        else:
            self.default_threshold = raw_tau

        self.b1b = joblib.load(self.paths["tfidf_lr_bm25"])
        with open(self.paths["bm25_pkl"], "rb") as f:
            bm25_bundle = pickle.load(f)
        self.bm25 = bm25_bundle["bm25"]
        self.bm25_doc_ids = bm25_bundle["doc_ids"]
        self.bm25_fast = FastBM25Scorer(self.bm25)

        def _load_seq_cls(ckpt_dir: Path) -> tuple[Any, Any]:
            tok = AutoTokenizer.from_pretrained(str(ckpt_dir))
            try:
                mdl = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir), dtype=dtype).to(self.device)
            except TypeError:
                mdl = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir), torch_dtype=dtype).to(self.device)
            mdl.eval()
            return tok, mdl

        def _extract_temps(payload: dict[str, Any], default_t: float = 1.0) -> dict[str, float]:
            return dict(
                payload.get(
                    "per_lang_temperatures",
                    payload.get("top1_temperatures", {"global": float(payload.get("temperature", default_t))}),
                )
            )

        self.verifier_members: list[dict[str, Any]] = []
        if has_v4:
            ens_w = temp_payload.get("ensemble_weights", {"V4": 0.35, "V2": 0.35, "V3": 0.30})
            v4_tok, v4_mdl = _load_seq_cls(self.paths["mdeberta_v4_dir"])
            self.verifier_members.append(
                {"name": "V4", "tok": v4_tok, "model": v4_mdl, "weight": float(ens_w.get("V4", 0.35)), "temps": self.top1_temps}
            )
            if (self.paths["mdeberta_v2_dir"] / "config.json").exists() and float(ens_w.get("V2", 0.0)) > 0:
                v2_temps = (
                    _extract_temps(load_json(self.paths["temperature_v2_json"]), 2.06)
                    if self.paths["temperature_v2_json"].exists()
                    else {"global": 2.06}
                )
                v2_tok, v2_mdl = _load_seq_cls(self.paths["mdeberta_v2_dir"])
                self.verifier_members.append(
                    {"name": "V2", "tok": v2_tok, "model": v2_mdl, "weight": float(ens_w.get("V2", 0.35)), "temps": v2_temps}
                )
            if (self.paths["xlmr_v3_dir"] / "config.json").exists() and float(ens_w.get("V3", 0.0)) > 0:
                v3_temps = (
                    _extract_temps(load_json(self.paths["temperature_v3_json"]), 1.0)
                    if self.paths["temperature_v3_json"].exists()
                    else {"global": 1.0}
                )
                v3_tok, v3_mdl = _load_seq_cls(self.paths["xlmr_v3_dir"])
                self.verifier_members.append(
                    {"name": "V3", "tok": v3_tok, "model": v3_mdl, "weight": float(ens_w.get("V3", 0.30)), "temps": v3_temps}
                )
            w_tot = sum(m["weight"] for m in self.verifier_members) or 1.0
            for m in self.verifier_members:
                m["weight"] /= w_tot
            self.verifier_tok = self.verifier_members[0]["tok"]
            self.verifier_model = self.verifier_members[0]["model"]
            self.model_badge = (
                f"V4 · {len(self.verifier_members)}-Model Ensemble"
                if len(self.verifier_members) > 1
                else "V4 · BGE-M3-V4 + mDeBERTa-2mil7"
            )
        else:
            v_tok, v_mdl = _load_seq_cls(verifier_dir)
            self.verifier_members.append(
                {"name": self.verifier_version.upper(), "tok": v_tok, "model": v_mdl, "weight": 1.0, "temps": self.top1_temps}
            )
            self.verifier_tok = v_tok
            self.verifier_model = v_mdl
            self.model_badge = self.verifier_version.upper()

        # Lazy-load auxiliary models (Reranker & NLLB-200) on first uncached live claim so UI launches cleanly in seconds
        vram = get_vram_gb()
        self.reranker: CrossEncoderReranker | None = None
        if use_reranker:
            try:
                self.reranker = CrossEncoderReranker(
                    RERANKER_MODEL_NAME,
                    device=self.device,
                    lazy=True,
                )
            except Exception as exc:
                print(f"[LIVE] Cross-encoder reranker unavailable ({exc}); continuing with BGE-M3 dense ranking.")
                self.reranker = None
        self.has_reranker = self.reranker is not None
        names_str = "+".join(m["name"] for m in self.verifier_members)
        ret_str = "BGE-M3-V4" if has_v4 else "BGE-M3"
        print(
            f"[LIVE] Retriever={ret_str} | Verifier={self.verifier_version.upper()} ({names_str}, {self.selected_mode}) | "
            f"Reranker={self.has_reranker} (lazy) | NLLB=lazy | tau={self.default_threshold:.2f} | GPU VRAM={vram:.1f} GB"
        )

        self.nllb = NLLBTranslator(
            cache_path=self.paths["nllb_cache"],
            device=self.device,
            lazy=True,
        )

        self.demo_cache: dict[str, Any] = {"tab1": {}, "tab2": {}}
        if self.use_cache and self.paths["demo_cache"].exists():
            try:
                self.demo_cache = load_json(self.paths["demo_cache"])
            except Exception:
                self.demo_cache = {"tab1": {}, "tab2": {}}

        if self.kb_updated and self.use_cache:
            self.build_demo_cache()

    def _run_verifier_logits(
        self, claim: str, evidences: list[str], tokenizer: Any | None = None, model: Any | None = None
    ) -> np.ndarray:
        import torch

        tok = self.verifier_tok if tokenizer is None else tokenizer
        mdl = self.verifier_model if model is None else model
        cleaned = [_clean_snippet(e) or str(e) for e in evidences]
        tok_fn = tokenize_evidence_claim if self.nli_pair_order == "evidence_claim" else tokenize_claim_evidence
        enc = tok_fn(
            tok,
            [claim] * len(cleaned),
            cleaned,
            max_length=MAX_VERIFIER_LEN,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            return mdl(**enc).logits.float().cpu().numpy()

    def _aggregate_verifier_probs(
        self, logits: np.ndarray, evidences: list[str], lang: str, rerank_scores: list[float],
        top1_temps: dict[str, float], best3_temps: dict[str, float],
    ) -> np.ndarray:
        if self.selected_mode == "decisive_top5" and len(evidences) >= 1:
            per_probs = apply_per_language_temperature(logits, [lang] * len(evidences), top1_temps)
            r_arr = np.asarray(rerank_scores[: len(evidences)], dtype=np.float64)[None, :]
            _, probs = decisive_top5_aggregation(per_probs[None, :, :], r_arr, gamma=self.decisive_gamma)
            return probs[0]
        if self.selected_mode == "weighted_top3" and len(evidences) > 1:
            per_probs = apply_per_language_temperature(logits[:3], [lang] * min(3, len(evidences)), top1_temps)
            r_arr = np.asarray(rerank_scores[: min(3, len(evidences))], dtype=np.float64)[None, :]
            return weighted_passage_pooling(per_probs[None, :, :], r_arr, alpha=4.0)[0]
        if self.selected_mode == "best3_recal" and len(evidences) > 1:
            per_probs = apply_per_language_temperature(logits[:3], [lang] * min(3, len(evidences)), top1_temps)
            best_idx = int(np.argmax(per_probs.max(axis=1)))
            return apply_per_language_temperature(logits[best_idx : best_idx + 1], [lang], best3_temps)[0]
        return apply_per_language_temperature(logits[0:1], [lang], top1_temps)[0]

    def _run_verifier(self, claim: str, evidences: list[str], lang: str, rerank_scores: list[float], return_raw: bool = False):
        """Calibrated class probabilities. With return_raw=True also returns the same aggregation at T=1 (uncalibrated)."""
        if self.verifier_version == "v4":
            n_ev = len(evidences)
            ens_cal = np.zeros((n_ev, 3), dtype=np.float64)
            ens_raw = np.zeros((n_ev, 3), dtype=np.float64)
            unit = {"global": 1.0}
            for member in self.verifier_members:
                logits = self._run_verifier_logits(claim, evidences, tokenizer=member["tok"], model=member["model"])
                w = float(member["weight"])
                ens_cal += w * apply_per_language_temperature(logits, [lang] * n_ev, member["temps"])
                ens_raw += w * apply_per_language_temperature(logits, [lang] * n_ev, unit)
            r_arr = np.asarray(rerank_scores[:n_ev], dtype=np.float64)[None, :]
            g_sup = float(self.asym_params.get("gamma_sup", 0.27))
            g_ref = float(self.asym_params.get("gamma_ref", 0.32))
            beta = float(self.asym_params.get("beta", 1.0))
            nei_ratio = float(self.asym_params.get("nei_ratio", 1.15))
            max_k = self.asym_params.get("max_k", 5)
            _, cal_probs = asymmetric_decisive_topk_aggregation(
                ens_cal[None, :, :], r_arr, gamma_sup=g_sup, gamma_ref=g_ref, beta=beta, nei_ratio=nei_ratio, max_k=max_k
            )
            if not return_raw:
                return cal_probs[0]
            _, raw_probs = asymmetric_decisive_topk_aggregation(
                ens_raw[None, :, :], r_arr, gamma_sup=g_sup, gamma_ref=g_ref, beta=beta, nei_ratio=nei_ratio, max_k=max_k
            )
            return cal_probs[0], raw_probs[0]

        logits = self._run_verifier_logits(claim, evidences)
        probs = self._aggregate_verifier_probs(logits, evidences, lang, rerank_scores, self.top1_temps, self.best3_temps)
        if not return_raw:
            return probs
        unit = {"global": 1.0}
        return probs, self._aggregate_verifier_probs(logits, evidences, lang, rerank_scores, unit, unit)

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
        search_k = 60 if self.verifier_version == "v4" else 25
        dense_scores, dense_idxs = self.faiss_index.search(q_emb, search_k)
        dense_score_map = {
            int(idx): float(sc) for idx, sc in zip(dense_idxs[0], dense_scores[0]) if int(idx) >= 0
        }
        best_dense_score = float(dense_scores[0][0]) if len(dense_scores[0]) else 0.0

        # Early out-of-scope relevance gate on semantic similarity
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

        q_vec = q_emb[0]
        if self.verifier_version == "v4":
            # V4 3-Way Hybrid RRF (BGE-M3-V4 dense top-60 + FastBM25 top-40 + Char-TFIDF top-40) + cosine dedup -> top-16 rerank
            toks = re.findall(r"\w+", norm_claim.lower(), flags=re.UNICODE)
            bm_top_raw = self.bm25_fast.topk_indices([toks], k=40)[0]
            bm_corpus_idxs = [
                self.doc_id_to_idx[str(self.bm25_doc_ids[j])]
                for j in bm_top_raw
                if str(self.bm25_doc_ids[j]) in self.doc_id_to_idx
            ]
            ranked_lists: list[list[int]] = [
                [int(i) for i in dense_idxs[0][:60] if int(i) >= 0],
                bm_corpus_idxs,
            ]
            rrf_weights: list[float] = [1.0, 0.55]
            if self.char_bundle is not None and self.char_pos_lut is not None:
                c_vec = self.char_bundle["vectorizer"].transform([norm_claim])
                sims = (c_vec @ self.char_bundle["doc_matrix"].T).toarray()[0]
                n_c = len(sims)
                ck = min(40, n_c)
                if ck > 0:
                    part = np.argpartition(-sims, ck - 1)[:ck] if ck < n_c else np.arange(n_c)
                    order = part[np.argsort(-sims[part])]
                    char_idxs = [
                        int(self.char_pos_lut[idx])
                        for idx in order
                        if sims[idx] > 0.0 and int(self.char_pos_lut[idx]) >= 0
                    ]
                    ranked_lists.append(char_idxs)
                    rrf_weights.append(0.35)

            fused_idxs, rrf_scores = reciprocal_rank_fusion_multi(
                ranked_lists, weights=rrf_weights, rrf_k=HYBRID_RRF_K, top_k=60
            )
            dedup_pool = deduplicate_candidate_indices(
                fused_idxs, self.unit_vecs, top_k=16, dedup_cosine=self.dedup_cosine
            )
            cand_idxs: list[int] = []
            cand_dense: list[float] = []
            cand_texts: list[str] = []
            for idx in dedup_pool:
                if self.unit_vecs is not None and 0 <= idx < len(self.unit_vecs):
                    d_sc = float(np.dot(q_vec, self.unit_vecs[idx]))
                else:
                    d_sc = dense_score_map.get(idx, 0.0)
                if d_sc < min_ev - 0.05:
                    continue
                did = str(self.corpus_ids[idx])
                txt = self.doc_text_map.get(did, "")
                if txt:
                    cand_idxs.append(idx)
                    cand_dense.append(d_sc)
                    cand_texts.append(txt)

            if not cand_idxs:
                cand_idxs = [int(i) for i in dense_idxs[0][:16] if int(i) >= 0]
                cand_dense = [float(s) for s in dense_scores[0][: len(cand_idxs)]]
                cand_texts = [self.doc_text_map.get(str(self.corpus_ids[i]), "") for i in cand_idxs]

            rerank_map: dict[int, float] = {}
            if self.reranker is not None and cand_texts:
                r_scores = self.reranker.score_pairs([norm_claim] * len(cand_texts), cand_texts, max_length=256)
                for idx, r_sc in zip(cand_idxs, r_scores):
                    rerank_map[idx] = float(r_sc)

            max_rrf = max((rrf_scores.get(i, 0.0) for i in cand_idxs), default=0.0) or 1.0
            w_d = float(self.blend_weights.get("dense", 0.85))
            w_r = float(self.blend_weights.get("rerank", 0.05))
            w_f = float(self.blend_weights.get("rrf", 0.10))
            blended_pairs: list[tuple[float, int, float]] = []
            for idx, d_sc in zip(cand_idxs, cand_dense):
                did = str(self.corpus_ids[idx])
                kb_bonus = KB_TRUST_BONUS if did.startswith("kb_") else 0.0
                rrf_n = float(rrf_scores.get(idx, 0.0) / max_rrf)
                if idx in rerank_map:
                    base_sc = w_d * d_sc + w_r * rerank_map[idx] + w_f * rrf_n
                else:
                    base_sc = (w_d + w_r) * d_sc + w_f * rrf_n
                blended_pairs.append((base_sc + kb_bonus, idx, d_sc))
            blended_pairs.sort(key=lambda x: -x[0])

            sorted_scores = [p[0] for p in blended_pairs]
            sorted_idxs = [p[1] for p in blended_pairs]
            dense_lookup = {p[1]: p[2] for p in blended_pairs}
            blend_lookup = {p[1]: p[0] for p in blended_pairs}

            raw_selected, _ = select_diverse_evidences(
                scores_1d=sorted_scores,
                idxs_1d=sorted_idxs,
                corpus_ids=self.corpus_ids,
                doc_text_map=self.doc_text_map,
                doc_lang_map=self.doc_lang_map,
                faiss_index=self.faiss_index,
                min_score=0.0,
                top_k=8,
                dedup_cosine=self.dedup_cosine,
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
                b_sc = float(min(1.0, max(0.0, blend_lookup.get(idx_c, d_sc))))
                disp_sc = float(min(1.0, max(d_sc, r_sc if r_sc is not None else d_sc)))
                top_texts.append(txt)
                top_rscores.append(b_sc)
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
                if len(top_texts) >= 8:
                    break
        else:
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
            cand_idxs = []
            cand_dense = []
            cand_texts = []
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

            rerank_map = {}
            if self.reranker is not None and cand_texts:
                r_scores = self.reranker.score_pairs([norm_claim] * len(cand_texts), cand_texts)
                for idx, r_sc in zip(cand_idxs, r_scores):
                    rerank_map[idx] = float(r_sc)

            # Combine reranker + dense + curated KB trust bonus for ranking, then deduplicate via select_diverse_evidences
            blended_pairs = []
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

            evidences = []
            top_texts = []
            top_rscores = []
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
                    ev_item = {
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

        probs, raw_probs = self._run_verifier(norm_claim, top_texts, lang=lang, rerank_scores=top_rscores, return_raw=True)
        verdict, conf, raw_pred = apply_abstention(probs, tau)
        eff_temp = sum(
            float(m["weight"]) * float(m["temps"].get(lang, m["temps"].get("global", 1.0)))
            for m in self.verifier_members
        )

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
            "raw_probabilities": {LABEL_ID2STR[i]: float(raw_probs[i]) for i in range(3)},
            "temperature": float(eff_temp),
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
# UI / UX: PolyVerity as a social app — Stories, a Fact Feed, Messages (chat) and the 4-language test
# ---------------------------------------------------------------------------
# Every verdict, score, translation and passage shown comes from the engine (live pipeline or its own cache)
# or from the project's curated KB. Nothing is invented by the UI.
UI_FONTS_HEAD = (
    "<link rel='preconnect' href='https://fonts.googleapis.com'>"
    "<link rel='preconnect' href='https://fonts.gstatic.com' crossorigin>"
    "<link rel='stylesheet' href='https://fonts.googleapis.com/css2?"
    "family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700;800"
    "&family=Noto+Sans+Devanagari:wght@400;600;700&family=Noto+Sans+Arabic:wght@400;600;700&display=swap'>"
)

VERDICT_ICON = {"Supports": "✓", "Refutes": "✗", "Not Enough Info": "?", ABSTAIN_LABEL: "~", NO_EVIDENCE_LABEL: "∅"}
VERDICT_WORD = {   # official labels from the project plan
    "Supports": "SUPPORTS",
    "Refutes": "REFUTES",
    "Not Enough Info": "NOT ENOUGH INFO",
    ABSTAIN_LABEL: "UNVERIFIED",
    NO_EVIDENCE_LABEL: "NO EVIDENCE",
}
VERDICT_PLAIN = {  # plain words shown alongside, for every reader
    "Supports": "Likely true",
    "Refutes": "Likely false",
    "Not Enough Info": "Not enough info",
    ABSTAIN_LABEL: "Unsure",
    NO_EVIDENCE_LABEL: "Outside evidence archive",
}
VERDICT_SHORT = VERDICT_WORD
SOURCE_NAMES = {"curated_kb": "Curated fact library", "xnli": "XNLI corpus"}
NATIVE_NAMES = {"en": "English", "hi": "हिन्दी", "ar": "العربية", "ru": "Русский"}
LANG_GLYPH = {"en": "Aa", "hi": "अ", "ar": "ع", "ru": "Я"}
LANG_GRADIENT = {   # bold Bento Pop colour per language (white text stays readable on each)
    "en": "linear-gradient(135deg,#2f45e8 0%,#5b6cff 100%)",
    "hi": "linear-gradient(135deg,#e85400 0%,#ff7a1a 100%)",
    "ar": "linear-gradient(135deg,#077a58 0%,#0fb37f 100%)",
    "ru": "linear-gradient(135deg,#d8105f 0%,#ff3d8b 100%)",
}
_DATE_PREFIX = re.compile(r"^\s*[^—\n]{0,30}\d[^—\n]{0,30}\s+—\s+")


def _short(verdict: str) -> str:
    return VERDICT_WORD.get(verdict, verdict.upper())


def _source_label(src: str) -> str:
    src = str(src or "")
    if src.startswith("xfact"):
        return "X-FACT news snippet"
    return SOURCE_NAMES.get(src, "Evidence corpus")


def _clean_snippet(text: str) -> str:
    """Drop leading scraped dates such as '21 de mar. de 2020 — ' from X-FACT web snippets (display only)."""
    return _DATE_PREFIX.sub("", str(text)).strip()


def _trim(text: str, n: int) -> str:
    t = _clean_snippet(text)
    return t if len(t) <= n else t[: n - 1].rstrip() + "…"


def _dir(lang: str) -> str:
    return "rtl" if lang == "ar" else "ltr"


# UI wording in the reader's chosen language (Hindi / Arabic / Russian). Only interface text is translated here;
# claims, evidence and NLLB translations always stay exactly as the pipeline produced them.
UI_TRANSLATIONS: dict[str, tuple[str, str, str]] = {
    # navigation + theme + account
    "Home": ("होम", "الرئيسية", "Главная"),
    "Messages": ("संदेश", "الرسائل", "Сообщения"),
    "4 Languages": ("4 भाषाएँ", "4 لغات", "4 языка"),
    "Translate": ("अनुवाद", "ترجمة", "Перевод"),
    "Dark mode": ("डार्क मोड", "الوضع الداكن", "Тёмная тема"),
    "Light mode": ("लाइट मोड", "الوضع الفاتح", "Светлая тема"),
    "4-Language Stress Test": ("4-भाषा परीक्षण", "اختبار اللغات الأربع", "Тест на 4 языках"),
    "Verdict Guide": ("निर्णय गाइड", "دليل الأحكام", "Гид по вердиктам"),
    "Saved": ("सहेजे गए", "المحفوظات", "Сохранённое"),
    "Removed from Saved": ("सहेजे गए से हटाया", "أُزيل من المحفوظات", "Удалено из сохранённого"),
    "Only you can see what you've saved.": ("आपने जो सहेजा है उसे केवल आप देख सकते हैं।", "أنت وحدك ترى ما حفظته.",
                                            "Сохранённое видите только вы."),
    "post": ("पोस्ट", "منشور", "пост"),
    "posts": ("पोस्ट", "منشورات", "постов"),
    "Save posts to see them again": ("पोस्ट सहेजें और बाद में फिर देखें", "احفظ المنشورات لتراها مجددًا", "Сохраняйте посты, чтобы вернуться к ним"),
    "Tap the bookmark under any post. Saved posts stay in this browser.": (
        "किसी भी पोस्ट के नीचे बुकमार्क दबाएँ। सहेजी गई पोस्ट इसी ब्राउज़र में रहती हैं।",
        "اضغط على الإشارة المرجعية أسفل أي منشور. تبقى المنشورات المحفوظة في هذا المتصفح.",
        "Нажмите на закладку под постом. Сохранённое хранится в этом браузере."),
    "Cross-Lingual Verification": ("बहुभाषी सत्यापन", "التحقق عبر اللغات", "Межъязыковая проверка"),
    "PolyVerity": ("PolyVerity", "PolyVerity", "PolyVerity"),
    "The retrieved evidence entails the claim.": ("मिला प्रमाण दावे की पुष्टि करता है।", "الدليل المسترجَع يؤكد الادعاء.",
                                                  "Найденные доказательства подтверждают утверждение."),
    "The retrieved evidence contradicts the claim.": ("मिला प्रमाण दावे का खंडन करता है।", "الدليل المسترجَع يناقض الادعاء.",
                                                      "Найденные доказательства опровергают утверждение."),
    "Related evidence, but it neither confirms nor contradicts.": ("संबंधित प्रमाण, पर न पुष्टि करता है न खंडन।",
                                                                   "دليل ذو صلة، لكنه لا يؤكد ولا ينفي.",
                                                                   "Есть связанные данные, но они не подтверждают и не опровергают."),
    "Green and red are the only two opposing verdicts. The grey states mean PolyVerity is being careful instead of guessing.": (
        "हरा और लाल ही दो विपरीत निर्णय हैं। धूसर स्थितियों का अर्थ है कि PolyVerity अनुमान लगाने के बजाय सावधानी बरत रहा है।",
        "الأخضر والأحمر هما الحكمان المتعاكسان الوحيدان. الحالات الرمادية تعني أن PolyVerity يتحرّى الحذر بدل التخمين.",
        "Зелёный и красный — единственные противоположные вердикты. Серые состояния означают, что PolyVerity осторожничает, а не угадывает."),
    "Language": ("भाषा", "اللغة", "Язык"),
    "fact-checking in 4 languages": ("4 भाषाओं में तथ्य जाँच", "تدقيق الحقائق بأربع لغات", "проверка фактов на 4 языках"),
    # composer
    "Is it true?": ("क्या यह सच है?", "هل هذا صحيح؟", "Это правда?"),
    "Check any claim in English, हिन्दी, العربية or Русский. Your check appears as a new post.": (
        "अंग्रेज़ी, हिन्दी, العربية या Русский में कोई भी दावा जाँचें। आपकी जाँच एक नई पोस्ट के रूप में दिखेगी।",
        "تحقّق من أي ادعاء بالإنجليزية أو हिन्दी أو العربية أو Русский. سيظهر تحقّقك كمنشور جديد.",
        "Проверьте любое утверждение на English, हिन्दी, العربية или русском. Результат появится как новый пост."),
    "Paste a claim or a forwarded message…": ("कोई दावा या फ़ॉरवर्ड किया गया संदेश पेस्ट करें…", "الصق ادعاءً أو رسالة محوّلة…",
                                              "Вставьте утверждение или пересланное сообщение…"),
    "Check claim": ("दावा जाँचें", "تحقّق من الادعاء", "Проверить"),
    # posts
    "Fact check": ("तथ्य जाँच", "تدقيق الحقائق", "Проверка фактов"),
    "just now": ("अभी", "الآن", "только что"),
    "pipeline result": ("पाइपलाइन परिणाम", "نتيجة النظام", "результат системы"),
    "Double-tap to reveal the verdict": ("फ़ैसला देखने के लिए दो बार टैप करें", "انقر مرتين لإظهار الحكم", "Нажмите дважды, чтобы увидеть вердикт"),
    "Reveal verdict": ("फ़ैसला देखें", "إظهار الحكم", "Показать вердикт"),
    "Our verdict:": ("हमारा फ़ैसला:", "حكمنا:", "Наш вердикт:"),
    "How sure the model is": ("मॉडल कितना आश्वस्त है", "مدى ثقة النموذج", "Уверенность модели"),
    "Needed for a firm verdict:": ("पक्के फ़ैसले के लिए आवश्यक:", "المطلوب لحكم مؤكد:", "Нужно для вердикта:"),
    "Closest evidence match": ("सबसे क़रीबी प्रमाण", "أقرب دليل مطابق", "Ближайшее совпадение"),
    "Needed to judge a claim:": ("दावा परखने के लिए आवश्यक:", "المطلوب للحكم على الادعاء:", "Нужно для оценки:"),
    "Evidence": ("प्रमाण", "الأدلة", "Доказательства"),
    "similarity": ("समानता", "التشابه", "сходство"),
    "No evidence passed the relevance gate.": ("कोई प्रमाण प्रासंगिकता सीमा पार नहीं कर सका।", "لم يتجاوز أي دليل حد الصلة.",
                                               "Ни одно доказательство не прошло порог релевантности."),
    "X-FACT news snippet": ("X-FACT समाचार अंश", "مقتطف أخبار X-FACT", "фрагмент новостей X-FACT"),
    "Curated fact library": ("चयनित तथ्य संग्रह", "مكتبة حقائق منتقاة", "курируемая библиотека фактов"),
    "Evidence corpus": ("प्रमाण संग्रह", "مجموعة الأدلة", "корпус доказательств"),
    "Evidence archive": ("प्रमाण संग्रह", "أرشيف الأدلة", "Архив доказательств"),
    "One of the passages PolyVerity searches across languages.": (
        "उन अंशों में से एक जिन्हें PolyVerity सभी भाषाओं में खोजता है।", "أحد المقاطع التي يبحث فيها PolyVerity عبر اللغات.",
        "Один из фрагментов, которые PolyVerity ищет на всех языках."),
    "You're all caught up": ("आपने सब देख लिया", "لقد شاهدت كل شيء", "Вы всё посмотрели"),
    "You've seen all the posts from the pipeline and the evidence archive.": (
        "आपने पाइपलाइन और प्रमाण संग्रह की सभी पोस्ट देख लीं।", "لقد شاهدت جميع منشورات النظام وأرشيف الأدلة.",
        "Вы посмотрели все посты системы и архива доказательств."),
    "checked by": ("जाँचा:", "تحقّق منه:", "проверил(а):"),
    # plain verdict words
    "Likely true": ("संभवतः सच", "على الأرجح صحيح", "Скорее правда"),
    "Likely false": ("संभवतः झूठ", "على الأرجح خاطئ", "Скорее ложь"),
    "Not enough info": ("पर्याप्त जानकारी नहीं", "معلومات غير كافية", "Недостаточно данных"),
    "Unsure": ("अनिश्चित", "غير متأكد", "Не уверено"),
    "Outside evidence archive": ("प्रमाण संग्रह से बाहर", "خارج أرشيف الأدلة", "Вне архива доказательств"),
    "Relevance gate": ("प्रासंगिकता सीमा", "حد الصلة", "Порог релевантности"),
    "passed": ("पार", "تم الاجتياز", "пройден"),
    "failed": ("विफल", "لم يُجتز", "не пройден"),
    "Temperature scaling": ("तापमान स्केलिंग", "معايرة الحرارة", "Температурная калибровка"),
    "raw": ("कच्चा", "خام", "до"),
    "calibrated": ("कैलिब्रेटेड", "بعد المعايرة", "после"),
    "Live NLLB translation": ("लाइव NLLB अनुवाद", "ترجمة NLLB مباشرة", "Перевод NLLB в live-режиме"),
    "Translation appears in live mode (NLLB-200)": ("अनुवाद लाइव मोड (NLLB-200) में दिखता है", "تظهر الترجمة في الوضع المباشر (NLLB-200)",
                                                    "Перевод появляется в live-режиме (NLLB-200)"),
    # messages
    "online": ("ऑनलाइन", "متصل", "в сети"),
    "Hi! Paste or forward any message in English, हिन्दी, العربية or Русский and I'll check it against the evidence.": (
        "नमस्ते! अंग्रेज़ी, हिन्दी, العربية या Русский में कोई भी संदेश पेस्ट या फ़ॉरवर्ड करें, मैं उसे प्रमाणों से जाँचूँगा।",
        "مرحبًا! الصق أو حوّل أي رسالة بالإنجليزية أو हिन्दी أو العربية أو Русский وسأتحقق منها مقابل الأدلة.",
        "Привет! Вставьте или перешлите любое сообщение на English, हिन्दी, العربية или русском — я проверю его по доказательствам."),
    "Message… (paste a forward)": ("संदेश… (फ़ॉरवर्ड पेस्ट करें)", "رسالة… (الصق رسالة محوّلة)", "Сообщение… (вставьте пересланное)"),
    "Send": ("भेजें", "إرسال", "Отправить"),
    # 4-language test
    "Same claim, 4 languages": ("एक दावा, 4 भाषाएँ", "ادعاء واحد، 4 لغات", "Одно утверждение, 4 языка"),
    "Type a claim in any of the 4 languages. It is translated into the other three and each version is checked separately.": (
        "4 में से किसी भी भाषा में दावा लिखें। इसका बाकी तीन भाषाओं में अनुवाद होगा और हर संस्करण अलग से जाँचा जाएगा।",
        "اكتب ادعاءً بأي من اللغات الأربع. ستتم ترجمته إلى اللغات الثلاث الأخرى والتحقق من كل نسخة على حدة.",
        "Введите утверждение на любом из 4 языков. Оно будет переведено на три других, и каждая версия проверяется отдельно."),
    "Run the 4-language test": ("4-भाषा परीक्षण चलाएँ", "تشغيل اختبار اللغات الأربع", "Запустить тест на 4 языках"),
    "4-Language stress test": ("4-भाषा तनाव परीक्षण", "اختبار الضغط بأربع لغات", "Стресс-тест на 4 языках"),
    "swipe →": ("स्वाइप करें →", "اسحب ←", "листайте →"),
    "PolyVerity agree": ("PolyVerity सहमत", "اتفاق PolyVerity", "Совпадения PolyVerity"),
    "Baseline (B1b) agree": ("बेसलाइन (B1b) सहमत", "اتفاق خط الأساس (B1b)", "Совпадения базовой модели (B1b)"),
    "Baseline": ("बेसलाइन", "خط الأساس", "Базовая модель"),
    "original": ("मूल", "الأصل", "оригинал"),
    "✓ match": ("✓ मेल", "✓ مطابق", "✓ совпадает"),
    "✗ flips": ("✗ बदला", "✗ تغيّر", "✗ меняется"),
    "The same claim, checked separately in English, हिन्दी, العربية and Русский. A trustworthy checker gives the same verdict every time.": (
        "वही दावा, अंग्रेज़ी, हिन्दी, العربية और Русский में अलग-अलग जाँचा गया। भरोसेमंद जाँचकर्ता हर बार एक ही फ़ैसला देता है।",
        "الادعاء نفسه، تم التحقق منه بشكل منفصل بالإنجليزية و हिन्दी والعربية و Русский. المدقق الموثوق يعطي الحكم نفسه في كل مرة.",
        "Одно и то же утверждение, проверенное отдельно на English, हिन्दी, العربية и русском. Надёжная проверка каждый раз даёт один и тот же вердикт."),
    # translate
    "NLLB-200 translation between the 4 languages.": ("4 भाषाओं के बीच NLLB-200 अनुवाद।", "ترجمة NLLB-200 بين اللغات الأربع.",
                                                     "Перевод NLLB-200 между 4 языками."),
    "Type or paste text…": ("टेक्स्ट लिखें या पेस्ट करें…", "اكتب أو الصق نصًا…", "Введите или вставьте текст…"),
    "From": ("से", "من", "С"),
    "Into": ("में", "إلى", "На"),
    "Detect": ("पहचानें", "اكتشاف تلقائي", "Определить"),
    "Fact-check this translation": ("इस अनुवाद की तथ्य जाँच करें", "تحقّق من هذه الترجمة", "Проверить этот перевод"),
    # sidebar + settings
    "Cross-lingual fact-checking": ("बहुभाषी तथ्य जाँच", "تدقيق الحقائق عبر اللغات", "Межъязыковая проверка фактов"),
    "What the stickers mean": ("स्टिकर का अर्थ", "ماذا تعني الملصقات", "Что означают наклейки"),
    "Settings": ("सेटिंग्स", "الإعدادات", "Настройки"),
    "Confidence needed for a verdict": ("फ़ैसले के लिए आवश्यक विश्वास", "الثقة المطلوبة للحكم", "Уверенность для вердикта"),
    "Below this, the verdict is UNVERIFIED instead of a guess.": ("इससे कम होने पर अनुमान के बजाय UNVERIFIED दिखता है।",
                                                                  "دون هذا الحد يظهر الحكم UNVERIFIED بدلًا من التخمين.",
                                                                  "Ниже этого порога вердикт — UNVERIFIED, а не догадка."),
    "Minimum evidence relevance": ("न्यूनतम प्रमाण प्रासंगिकता", "الحد الأدنى لصلة الدليل", "Минимальная релевантность"),
    "If no evidence is this similar, the claim is out of scope.": ("यदि कोई प्रमाण इतना समान नहीं है, तो दावा दायरे से बाहर है।",
                                                                   "إذا لم يكن أي دليل بهذا التشابه، فالادعاء خارج النطاق.",
                                                                   "Если ни одно доказательство не настолько похоже, утверждение вне области."),
    # profile
    "checks": ("जाँच", "تحقّقات", "проверок"),
    "liked": ("पसंद", "إعجابات", "нравится"),
    "Edit profile": ("प्रोफ़ाइल बदलें", "تعديل الملف", "Изменить профиль"),
    "Your past searches will appear here as highlights.": ("आपकी पिछली खोजें यहाँ हाइलाइट्स के रूप में दिखेंगी।",
                                                           "ستظهر عمليات بحثك السابقة هنا كأبرز اللقطات.",
                                                           "Ваши прошлые проверки появятся здесь как актуальное."),
    "♥ Liked": ("♥ पसंद", "♥ الإعجابات", "♥ Понравилось"),
    "No liked posts yet": ("अभी कोई पसंद की गई पोस्ट नहीं", "لا توجد منشورات معجب بها بعد", "Пока нет понравившихся постов"),
    "Tap ♥ on any post in your feed.": ("फ़ीड की किसी भी पोस्ट पर ♥ टैप करें।", "اضغط ♥ على أي منشور في موجزك.", "Нажмите ♥ на любом посте в ленте."),
    "Your profile": ("आपकी प्रोफ़ाइल", "ملفك الشخصي", "Ваш профиль"),
    "Sign in to like posts and keep a history of your checks.": ("पोस्ट पसंद करने और अपनी जाँचों का इतिहास रखने के लिए साइन इन करें।",
                                                                  "سجّل الدخول للإعجاب بالمنشورات وحفظ سجل تحقّقاتك.",
                                                                  "Войдите, чтобы ставить лайки и хранить историю проверок."),
    # sign-in screen
    "Fact-check anything in English, हिन्दी, العربية or Русский.": ("अंग्रेज़ी, हिन्दी, العربية या Русский में कुछ भी जाँचें।",
                                                                    "تحقّق من أي شيء بالإنجليزية أو हिन्दी أو العربية أو Русский.",
                                                                    "Проверяйте что угодно на English, हिन्दी, العربية или русском."),
    "Choose a username": ("उपयोगकर्ता नाम चुनें", "اختر اسم مستخدم", "Выберите имя пользователя"),
    "Your language": ("आपकी भाषा", "لغتك", "Ваш язык"),
    "Continue": ("जारी रखें", "متابعة", "Продолжить"),
    "Continue as guest": ("अतिथि के रूप में जारी रखें", "المتابعة كضيف", "Продолжить как гость"),
    "Sign out": ("साइन आउट", "تسجيل الخروج", "Выйти"),
    "Your profile is saved only in this browser. No password and no account server.": (
        "आपकी प्रोफ़ाइल केवल इस ब्राउज़र में सहेजी जाती है। कोई पासवर्ड नहीं, कोई अकाउंट सर्वर नहीं।",
        "يُحفظ ملفك الشخصي في هذا المتصفح فقط. بلا كلمة مرور ولا خادم حسابات.",
        "Профиль хранится только в этом браузере. Без пароля и без сервера аккаунтов."),
    "Sign in to like posts and keep them on your profile.": ("पोस्ट पसंद करने और उन्हें अपनी प्रोफ़ाइल पर रखने के लिए साइन इन करें।",
                                                             "سجّل الدخول للإعجاب بالمنشورات وحفظها في ملفك.",
                                                             "Войдите, чтобы ставить лайки и сохранять посты в профиле."),
    # toasts
    "Saved to your liked posts": ("आपकी पसंद में सहेजा गया", "حُفظ في إعجاباتك", "Сохранено в понравившихся"),
    "Copied — paste it anywhere": ("कॉपी हो गया — कहीं भी पेस्ट करें", "تم النسخ — الصقه في أي مكان", "Скопировано — вставьте куда угодно"),
    "Signed out": ("साइन आउट हो गया", "تم تسجيل الخروج", "Вы вышли"),
    "Welcome,": ("स्वागत है,", "مرحبًا بك،", "Добро пожаловать,"),
    # stories
    "Claim": ("दावा", "الادعاء", "Утверждение"),
    "Tap to see the verdict →": ("फ़ैसला देखने के लिए टैप करें →", "اضغط لرؤية الحكم ←", "Нажмите, чтобы увидеть вердикт →"),
    "Our verdict": ("हमारा फ़ैसला", "حكمنا", "Наш вердикт"),
    "sure": ("निश्चित", "متأكد", "уверенности"),
    "The evidence": ("प्रमाण", "الأدلة", "Доказательства"),
    "Checked in all 4 languages": ("सभी 4 भाषाओं में जाँचा गया", "تم التحقق بجميع اللغات الأربع", "Проверено на всех 4 языках"),
    "consistent ✓": ("सुसंगत ✓", "متسق ✓", "согласовано ✓"),
    "not consistent": ("असंगत", "غير متسق", "не согласовано"),
}


def _i18n_map() -> dict[str, dict[str, str]]:
    """English UI text -> {hi, ar, ru}. Verdict sentences come from the hand-written MULTI_SENTENCES."""
    out = {en: dict(zip(("hi", "ar", "ru"), tr)) for en, tr in UI_TRANSLATIONS.items()}
    for per_lang in MULTI_SENTENCES.values():
        out[per_lang["en"]] = {k: v for k, v in per_lang.items() if k != "en"}
    g = f"{MIN_EVIDENCE_SIMILARITY:.2f}"
    out[_gate_sentence(MIN_EVIDENCE_SIMILARITY)] = {
        "hi": f"कोई भी प्रमाण {g} प्रासंगिकता सीमा पार नहीं कर सका — अनुमान लगाने से इनकार।",
        "ar": f"لم يتجاوز أي دليل حد الصلة {g} — نرفض التخمين.",
        "ru": f"Ни одно доказательство не прошло порог релевантности {g} — мы не гадаем.",
    }
    return out


def _shown_verdict(res: dict[str, Any]) -> str:
    """The verdict to display. An out-of-scope claim is ALWAYS 'no evidence' (never its raw model label)."""
    return NO_EVIDENCE_LABEL if res.get("no_relevant_evidence") else res["verdict"]


def _gate_sentence(gate: float) -> str:
    return f"No evidence passed the {gate:.2f} relevance gate — refusing to guess."


def _plain_sentence(res: dict[str, Any]) -> str:
    """English verdict sentence (hand-written MULTI_SENTENCES; the page shows the reader's language)."""
    if res.get("no_relevant_evidence"):
        return _gate_sentence(float(res.get("min_evidence_score", MIN_EVIDENCE_SIMILARITY)))
    return MULTI_SENTENCES.get(res["verdict"], {}).get("en", "")


def _quoted(text: str, lang: str) -> str:
    """Quotation marks that suit the script: «…» for Arabic, “…” otherwise."""
    return f"«{text}»" if lang == "ar" else f"“{text}”"


_PLACEHOLDER_TR = re.compile(r"^\s*\[(?:Translated|अनुवादित|مترجم|Перевод|Stub[^\]]*)\]")


def _real_translation(text: str | None) -> str | None:
    """Drop demo-mode placeholder translations ('[Translated] …'); real NLLB output passes through."""
    if not text or _PLACEHOLDER_TR.match(str(text)):
        return None
    return str(text)


def _signals(res: dict[str, Any]) -> str:
    """Two PolyVerity signals: the relevance gate result and temperature scaling (raw -> calibrated, T)."""
    best = float(res.get("best_evidence_score", 0.0))
    gate = float(res.get("min_evidence_score", MIN_EVIDENCE_SIMILARITY))
    passed = (not res.get("no_relevant_evidence")) and best >= gate
    chips = [f"<span class='ig-sig {'ok' if passed else 'bad'}'><span>Relevance gate</span> {best:.2f} "
             f"{'≥' if passed else '<'} {gate:.2f} · <span>{'passed' if passed else 'failed'}</span></span>"]
    raw, temp = res.get("raw_probabilities"), res.get("temperature")
    if raw and temp and not res.get("no_relevant_evidence"):
        raw_top = max(float(v) for v in raw.values())
        chips.append(f"<span class='ig-sig'><span>Temperature scaling</span> <span>raw</span> {raw_top:.0%} → "
                     f"<span>calibrated</span> {float(res['confidence']):.0%} · T = {float(temp):.2f}</span>")
    return f"<div class='ig-sigs'>{''.join(chips)}</div>"


_ICONS = {
    "home": "<path d='M3 10.5 12 3l9 7.5V21h-6v-6H9v6H3z'/>",
    "chat": "<path d='M21 12a8.5 8.5 0 0 1-12.3 7.6L3 21l1.5-5.4A8.5 8.5 0 1 1 21 12z'/>",
    "globe": "<circle cx='12' cy='12' r='9'/><path d='M3 12h18M12 3c2.5 2.7 3.8 5.7 3.8 9s-1.3 6.3-3.8 9c-2.5-2.7-3.8-5.7-3.8-9S9.5 5.7 12 3z'/>",
    "translate": "<path d='M4 5h9M8.5 3v2c0 4-2.5 7.5-5 9M6 9c1.5 2.5 3.8 4.3 6 5'/><path d='M13 21l4-10 4 10M14.6 17h4.8'/>",
    "heart": "<path d='M12 20.5s-7.5-4.6-9.2-9.3C1.6 7.7 4 4.5 7.3 4.5c2 0 3.6 1.1 4.7 2.8 1.1-1.7 2.7-2.8 4.7-2.8 3.3 0 5.7 3.2 4.5 6.7-1.7 4.7-9.2 9.3-9.2 9.3z'/>",
    "comment": "<path d='M21 11.5a8.5 8.5 0 0 1-12.6 7.4L3 20.5l1.6-5A8.5 8.5 0 1 1 21 11.5z'/>",
    "share": "<path d='M22 3 11 14M22 3l-7 18-4-7-7-4z'/>",
    "save": "<path d='M6 3h12v18l-6-4.5L6 21z'/>",
    "eye": "<path d='M1.5 12S5.5 5 12 5s10.5 7 10.5 7-4 7-10.5 7S1.5 12 1.5 12z'/><circle cx='12' cy='12' r='3'/>",
    "plus": "<path d='M12 5v14M5 12h14'/>",
    "check": "<path d='m5 12.5 4.5 4.5L19 7'/>",
    "moon": "<path d='M20.5 14.5A8.5 8.5 0 0 1 9.5 3.5a8.5 8.5 0 1 0 11 11z'/>",
    "search": "<circle cx='11' cy='11' r='7'/><path d='m20.5 20.5-4.5-4.5'/>",
    "menu": "<path d='M4 6h16M4 12h16M4 18h16'/>",
    "logout": "<path d='M15 4h4v16h-4M10 8l-4 4 4 4M6 12h10'/>",
    "guide": "<path d='M4 5.5A2.5 2.5 0 0 1 6.5 3H20v15H6.5A2.5 2.5 0 0 0 4 20.5z'/><path d='M4 20.5A2.5 2.5 0 0 0 6.5 23H20v-5'/><path d='M9 8h7M9 12h5'/>",
    "close": "<path d='M6 6l12 12M18 6 6 18'/>",
    "sun": "<circle cx='12' cy='12' r='4'/><path d='M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4'/>",
}


def _icon(name: str, cls: str = "") -> str:
    return (f"<svg class='ig-ic {cls}' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='1.9' "
            f"stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>{_ICONS[name]}</svg>")


_LOGO_IDS = itertools.count()


def _logo_mark(size: int = 34) -> str:
    """PolyVerity emblem: four script nodes (EN/HI/AR/RU) converging on a verification check inside a hexagonal seal."""
    gid = f"pvg{next(_LOGO_IDS)}"   # unique gradient id: a hidden copy (e.g. the rail on phones) must not blank the others
    return (
        f"<svg class='pv-mark' width='{size}' height='{size}' viewBox='0 0 40 40' aria-hidden='true'>"
        f"<defs><linearGradient id='{gid}' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='#6c4cff'/>"
        "<stop offset='.6' stop-color='#c13584'/><stop offset='1' stop-color='#fd7e14'/></linearGradient></defs>"
        f"<path d='M20 2.5 35.2 11.25v17.5L20 37.5 4.8 28.75v-17.5z' fill='url(#{gid})'/>"
        "<g stroke='#fff' stroke-width='1.4' stroke-linecap='round' fill='none' opacity='.55'>"
        "<path d='M20 8.5c0 4 1.5 6.5 0 10'/><path d='M31 20c-4 0-6.5 1.5-10 0'/>"
        "<path d='M20 31.5c0-4-1.5-6.5 0-10'/><path d='M9 20c4 0 6.5-1.5 10 0'/></g>"
        "<g fill='#fff'><circle cx='20' cy='8' r='2.1'/><circle cx='32' cy='20' r='2.1'/><circle cx='20' cy='32' r='2.1'/>"
        "<circle cx='8' cy='20' r='2.1'/></g>"
        "<path d='M14.6 20.4l3.7 3.7 7.2-8.1' fill='none' stroke='#fff' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'/>"
        "</svg>"
    )


def _verified() -> str:
    return ("<svg class='ig-verified' viewBox='0 0 24 24' aria-label='verified'><path fill='#3897f0' d='M12 1.5l2.6 2 3.2-.4 1 3.1 2.8 1.6-1 3.1"
            " 1 3.1-2.8 1.6-1 3.1-3.2-.4-2.6 2-2.6-2-3.2.4-1-3.1-2.8-1.6 1-3.1-1-3.1 2.8-1.6 1-3.1 3.2.4z'/>"
            "<path d='m8 12.3 2.7 2.7L16.2 9.4' stroke='#fff' stroke-width='2.2' fill='none' stroke-linecap='round'/></svg>")


def _sticker(verdict: str, cls: str = "") -> str:
    color = VERDICT_COLORS.get(verdict, "#475569")
    return (f"<span class='ig-sticker {cls}' style='--vc:{color}'><span class='i'>{VERDICT_ICON.get(verdict, '')}</span>"
            f"<span class='w'>{html.escape(_short(verdict))}</span><span class='p'>{html.escape(VERDICT_PLAIN.get(verdict, ''))}</span></span>")


def _avatar(lang: str, size: str = "") -> str:
    return (f"<span class='ig-av {size}'><span class='ring'></span>"
            f"<span class='face' style='background:{LANG_GRADIENT.get(lang, LANG_GRADIENT['en'])}'>{LANG_GLYPH.get(lang, '?')}</span></span>")


def _evidence_items(res: dict[str, Any], source_map: dict[str, str], limit: int = 3) -> str:
    user_lang = res.get("detected_lang", "en")
    out = []
    for i, ev in enumerate((res.get("evidences") or [])[:limit], start=1):
        text = _clean_snippet(ev.get("text", ""))
        loc = _clean_snippet(ev.get("localized_text", ""))
        tr = (f"<div class='ig-ev-tr' dir='{_dir(user_lang)}'>{html.escape(loc)}</div>"
              if loc and normalize_text(loc) != normalize_text(text) else "")
        out.append(
            f"<div class='ig-ev'><div class='ig-ev-h'><b>{ev['lang'].upper()}</b> · "
            f"<span>{html.escape(_source_label(source_map.get(str(ev.get('doc_id')), '')))}</span>"
            f"<span class='sim'><span>similarity</span> {max(0.0, min(float(ev.get('score', 0)), 1.0)):.2f}</span></div>"
            f"<div class='ig-ev-t' dir='{_dir(ev['lang'])}'>{html.escape(text)}</div>{tr}</div>"
        )
    return "".join(out)


def _multi_row(verdict: str, src: str, translations: dict[str, str] | None = None) -> str:
    """The verdict in all 4 languages (hand-written words from MULTI_VERDICT_WORDS; claim translations when available)."""
    color = VERDICT_COLORS.get(verdict, "#475569")
    chips = []
    for lang in LANGS:
        word = MULTI_VERDICT_WORDS.get(verdict, {}).get(lang, _short(verdict))
        tag = f" · {ORIGINAL_WORD[lang]}" if lang == src else ""
        tr = translations.get(lang) if translations else None
        if lang != src:
            tr = _real_translation(tr)
        claim = (f"<div class='c' dir='{_dir(lang)}'>{html.escape(_trim(tr, 90))}</div>" if tr else
                 (f"<div class='c na'>Live NLLB translation</div>" if translations else ""))
        chips.append(f"<div class='ig-ml' dir='{_dir(lang)}' style='--vc:{color}'><div class='l'>{html.escape(NATIVE_NAMES[lang])}{html.escape(tag)}</div>"
                     f"{claim}<div class='w'>{VERDICT_ICON.get(verdict, '')} {html.escape(word)}</div></div>")
    return f"<div class='ig-ml-row'>{''.join(chips)}</div>"


def _meter(res: dict[str, Any]) -> str:
    if res.get("no_relevant_evidence"):
        best = float(res.get("best_evidence_score", 0.0))
        gate = float(res.get("min_evidence_score", MIN_EVIDENCE_SIMILARITY))
        return (f"<div class='ig-meter'><div class='t'><span>Closest evidence match</span><b>{best:.0%}</b></div>"
                f"<div class='bar'><i style='width:{best * 100:.0f}%'></i><u style='left:{gate * 100:.0f}%'></u></div>"
                f"<div class='n'><span>Needed to judge a claim:</span> <b>{gate:.0%}</b></div></div>")
    conf, tau = float(res["confidence"]), float(res["threshold"])
    color = VERDICT_COLORS.get(_shown_verdict(res), "#475569")
    return (f"<div class='ig-meter' style='--vc:{color}'><div class='t'><span>How sure the model is</span><b>{conf:.0%}</b></div>"
            f"<div class='bar'><i style='width:{conf * 100:.0f}%'></i><u style='left:{tau * 100:.0f}%'></u></div>"
            f"<div class='n'><span>Needed for a firm verdict:</span> <b>{tau:.0%}</b></div></div>")


def _post_html(res: dict[str, Any], source_map: dict[str, str], *, kind: str, translations: dict[str, str] | None = None,
               revealed: bool = False, pid: str = "") -> str:
    """One feed post for a fact-check result. kind: 'mine' (just checked) or 'cache' (pipeline demo cache)."""
    lang = res.get("detected_lang", "en")
    verdict = _shown_verdict(res)
    when = "just now" if kind == "mine" else "pipeline result"
    pid = f"{'m' if kind == 'mine' else 'c'}-{hashlib.md5(str(res['claim']).encode('utf-8')).hexdigest()[:10]}"
    ev_html = _evidence_items(res, source_map)
    n_ev = len((res.get("evidences") or [])[:3])
    comments = (f"<details class='ig-comments'><summary><span>Evidence</span> ({n_ev})</summary>"
                f"{ev_html}</details>") if n_ev else "<div class='ig-comments none'>No evidence passed the relevance gate.</div>"
    share_txt = f"{res['claim']} — PolyVerity: {_short(verdict)} ({VERDICT_PLAIN.get(verdict, '')})"
    return (
        f"<article class='ig-post{' fresh' if kind == 'mine' else ''}{' revealed' if revealed else ''}' data-pid='{html.escape(pid)}' "
        f"data-claim='{html.escape(str(res['claim']))}' data-verdict='{html.escape(_short(verdict))}' "
        f"data-color='{VERDICT_COLORS.get(verdict, '#475569')}' data-lang='{html.escape(lang)}'>"
        f"<header class='ig-post-h'>{_avatar(lang)}<div><div class='u'>polyverity {_verified()}</div>"
        f"<div class='s'><span>Fact check</span> · {html.escape(NATIVE_NAMES.get(lang, lang))} · <span>{when}</span></div></div></header>"
        f"<div class='ig-media' style='background:{LANG_GRADIENT.get(lang, LANG_GRADIENT['en'])}' title='Double-tap to reveal the verdict'>"
        f"<div class='q' dir='{_dir(lang)}'>{html.escape(_quoted(_trim(res['claim'], 220), lang))}</div>"
        f"<div class='hint'>{_icon('eye')}<span>Double-tap to reveal the verdict</span></div>"
        f"<div class='burst'>{_sticker(verdict, 'big')}</div></div>"
        f"<div class='ig-actions'>"
        f"<button class='ig-act comment' aria-label='Evidence'>{_icon('comment')}</button>"
        f"<button class='ig-act share' aria-label='Copy' data-share='{html.escape(share_txt)}'>{_icon('share')}</button>"
        f"<button class='ig-reveal'>{_icon('eye')}<span>Reveal verdict</span></button>"
        f"<button class='ig-act save' aria-label='Save'>{_icon('save')}</button></div>"
        f"<div class='ig-after'>"
        f"<div class='ig-cap'><b>polyverity</b> <span>Our verdict:</span> <b style='color:{VERDICT_COLORS.get(verdict, '#475569')}'>"
        f"{html.escape(VERDICT_PLAIN.get(verdict, verdict))}</b> · <span>{html.escape(_plain_sentence(res))}</span>"
        f" <span class='tag'>#{html.escape(_short(verdict).replace(' ', ''))}</span> <span class='tag'>#{html.escape(LANG_NAMES.get(lang, lang))}</span></div>"
        f"{_meter(res)}{_signals(res)}{_multi_row(verdict, lang, translations)}{comments}</div>"
        f"</article>"
    )


def _kb_post_html(p: dict[str, Any]) -> str:
    """A passage from the curated evidence KB, shown as a post (real corpus text, no verdict attached)."""
    lang = str(p.get("lang", "en"))
    topic = str(p.get("topic", "")).replace("_", " ").strip().title()
    text = _clean_snippet(p.get("text", ""))
    return (
        f"<article class='ig-post kb' data-pid='k-{html.escape(str(p.get('kb_id', topic)))}' data-claim='{html.escape(topic)}' "
        f"data-verdict='ARCHIVE' data-color='#8e8e8e' data-lang='{html.escape(lang)}'>"
        f"<header class='ig-post-h'>{_avatar(lang)}<div><div class='u'>polyverity.archive</div>"
        f"<div class='s'><span>Evidence archive</span> · {html.escape(NATIVE_NAMES.get(lang, lang))}</div></div></header>"
        f"<div class='ig-kbm' style='background:{LANG_GRADIENT.get(lang, LANG_GRADIENT['en'])}'>"
        f"<span class='gl'>{LANG_GLYPH.get(lang, '')}</span><div class='kt'>{html.escape(topic)}</div>"
        f"<div class='kx' dir='{_dir(lang)}'>{html.escape(_trim(text, 160))}</div></div>"
        f"<div class='ig-actions'>"
        f"<button class='ig-act share' aria-label='Copy' data-share='{html.escape(text)}'>{_icon('share')}</button>"
        f"<button class='ig-act save' aria-label='Save'>{_icon('save')}</button></div>"
        f"<div class='ig-cap'><b>polyverity.archive</b> <span>One of the passages PolyVerity searches across languages.</span> "
        f"<span class='tag'>#{html.escape(LANG_NAMES.get(lang, lang))}</span></div>"
        f"<div class='ig-kb' dir='{_dir(lang)}'><div class='x'>{html.escape(text)}</div></div></article>"
    )


def _real_sources(engine: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The pipeline's own demo cache (tab1 verdicts, tab2 4-language runs) and the curated KB passages."""
    cache = getattr(engine, "demo_cache", None) or {}
    paths = getattr(engine, "paths", None)
    if not cache.get("tab1"):
        try:
            paths = paths or ensure_dirs()
            if paths["demo_cache"].exists():
                cache = load_json(paths["demo_cache"])
        except Exception:
            cache = {}
    kb: list[dict[str, Any]] = []
    try:
        paths = paths or ensure_dirs()
        kb_path = paths.get("curated_kb")
        if kb_path is not None and Path(kb_path).exists():
            kb = [p for p in load_json(kb_path) if isinstance(p, dict) and p.get("text")]
    except Exception:
        kb = []
    return cache or {}, kb


def _stories_payload(cache: dict[str, Any], source_map: dict[str, str]) -> list[dict[str, Any]]:
    """Story slides built from cached pipeline results: claim -> verdict -> evidence -> all 4 languages."""
    seed_of = {normalize_text(c["claim"]): normalize_text(c["en_seed"]) for c in CURATED_DEMO_CLAIMS}
    label_of = {normalize_text(c["claim"]): c["pill"] for c in CURATED_DEMO_CLAIMS}
    stories = []
    for i, (claim, res) in enumerate((cache.get("tab1") or {}).items()):
        if not isinstance(res, dict) or not res.get("verdict"):
            continue
        lang, verdict = res.get("detected_lang", "en"), _shown_verdict(res)
        slides: list[dict[str, Any]] = [
            {"t": "claim", "text": res.get("claim", claim), "dir": _dir(lang), "lang": NATIVE_NAMES.get(lang, lang)},
            {"t": "verdict", "html": _sticker(verdict, "big"), "sentence": _plain_sentence(res),
             "conf": None if res.get("no_relevant_evidence") else f"{float(res.get('confidence', 0)):.0%}"},
        ]
        evs = [{"lang": e["lang"].upper(), "dir": _dir(e["lang"]), "text": _trim(e.get("text", ""), 220),
                "score": f"{float(e.get('score', 0)):.2f}", "src": _source_label(source_map.get(str(e.get('doc_id')), ''))}
               for e in (res.get("evidences") or [])[:3]]
        if evs:
            slides.append({"t": "evidence", "items": evs})
        t2 = (cache.get("tab2") or {}).get(seed_of.get(normalize_text(res.get("claim", claim)), ""), {})
        rows = [{"name": NATIVE_NAMES.get(r["lang"], r["lang"]), "dir": _dir(r["lang"]),
                 "claim": _trim(_real_translation(r["translated_claim"]) or (r["translated_claim"] if r.get("is_source") else
                                "Translation appears in live mode (NLLB-200)"), 120),
                 "html": _sticker(r["ours_verdict"], "small")} for r in t2.get("rows", [])]
        if rows:
            slides.append({"t": "langs", "rows": rows, "consistent": bool(t2.get("ours_consistent"))})
        stories.append({"id": f"s{i}", "lang": lang, "glyph": LANG_GLYPH.get(lang, "?"), "grad": LANG_GRADIENT.get(lang, LANG_GRADIENT["en"]),
                        "label": _trim(label_of.get(normalize_text(res.get("claim", claim)), res.get("claim", claim)), 22), "slides": slides})
    return stories


def _stories_bar_html(stories: list[dict[str, Any]]) -> str:
    bubbles = "".join(
        f"<button class='ig-story' data-story='{s['id']}'><span class='ig-av lg'><span class='ring'></span>"
        f"<span class='face' style='background:{s['grad']}'>{s['glyph']}</span></span><span class='lbl'>{html.escape(s['label'])}</span></button>"
        for s in stories
    )
    data = html.escape(json.dumps(stories, ensure_ascii=False), quote=True)
    if not bubbles:
        bubbles = "<div class='ig-stories-empty'>Stories appear once the pipeline has built its demo cache.</div>"
    return f"<div class='ig-stories'>{bubbles}</div><div id='ig-stories-data' hidden data-json=\"{data}\"></div>"


EMPTY_STATE_HTML = ""


def _render_stress_html(out: dict[str, Any]) -> str:
    """4-language stress test: EN / HI / AR / RU side by side, PolyVerity vs the B1b baseline, match / flip per language."""
    rows = out["rows"]

    def agree(labels: list[str]) -> int:
        return max(labels.count(x) for x in set(labels)) if labels else 0

    ours = [r["ours_verdict"] if r["ours_verdict"] == NO_EVIDENCE_LABEL else r["ours_raw_label"] for r in rows]
    base = [r["b1b_verdict"] for r in rows]
    n_o, n_b, n = agree(ours), agree(base), len(rows)
    ref = next((k for k, r in enumerate(rows) if r.get("is_source")), 0)
    cards = []
    for i, r in enumerate(rows):
        lang = r["lang"]
        mo = "<span class='ref'>original</span>" if i == ref else ("<span class='ok'>✓ match</span>" if ours[i] == ours[ref] else "<span class='flip'>✗ flips</span>")
        mb = "<span class='ref'>original</span>" if i == ref else ("<span class='ok'>✓ match</span>" if base[i] == base[ref] else "<span class='flip'>✗ flips</span>")
        conf = "" if r["ours_verdict"] == NO_EVIDENCE_LABEL else f"{float(r['ours_confidence']):.0%}"
        claim = _real_translation(r["translated_claim"]) if i != ref else r["translated_claim"]
        q = (f"<div class='q' dir='{_dir(lang)}'>{html.escape(_quoted(_trim(claim, 150), lang))}</div>" if claim
             else "<div class='q na'>Translation appears in live mode (NLLB-200)</div>")
        cards.append(
            f"<div class='bx-lc' style='--lg:{LANG_GRADIENT.get(lang)}'><div class='hd'>{html.escape(NATIVE_NAMES.get(lang, lang))}</div>{q}"
            f"<div class='vs'><div class='row'><span class='who'>PolyVerity</span>{_sticker(r['ours_verdict'], 'small')}"
            f"<span class='cf'>{conf}</span>{mo}</div>"
            f"<div class='row'><span class='who'>Baseline</span><b>{html.escape(VERDICT_PLAIN.get(r['b1b_verdict'], r['b1b_verdict']))}</b>{mb}</div></div></div>"
        )
    col_o = "#16a34a" if n_o == n else "#dc2626"
    col_b = "#16a34a" if n_b == n else "#dc2626"
    return (
        f"<article class='ig-post bx-stress'><header class='ig-post-h'>{_avatar(rows[ref]['lang'] if rows else 'en')}<div>"
        f"<div class='u'>polyverity {_verified()}</div><div class='s'><span>4-Language stress test</span></div></div></header>"
        f"<div class='bx-lgrid'>{''.join(cards)}</div>"
        f"<div class='ig-score'><div><b style='color:{col_o}'>{n_o}/{n}</b><span>PolyVerity agree</span></div>"
        f"<div><b style='color:{col_b}'>{n_b}/{n}</b><span>Baseline (B1b) agree</span></div></div>"
        f"<div class='ig-cap'><b>polyverity</b> The same claim, checked separately in English, हिन्दी, العربية and Русский. "
        f"A trustworthy checker gives the same verdict every time.</div></article>"
    )


def _render_translation_html(res: dict[str, Any]) -> str:
    src, tgt = res["src_lang"], res["tgt_lang"]
    return (
        f"<div class='ig-card ig-tr-out'><div class='h'>{html.escape(LANG_NAMES.get(src, src))} → {html.escape(LANG_NAMES.get(tgt, tgt))}</div>"
        f"<div class='o' dir='{_dir(tgt)}'>{html.escape(res['translation'])}</div>"
        f"<div class='src' dir='{_dir(src)}'>{html.escape(res['source_text'])}</div>"
        f"<div class='f'>{html.escape(res.get('engine', 'NLLB-200'))} · {float(res.get('latency_ms', 0)):.0f} ms</div></div>"
    )


TRANSLATE_EMPTY_HTML = ""


def _chat_user_html(text: str) -> str:
    return f"<div class='ig-msg me'><div class='b' dir='{_dir(detect_lang(normalize_text(text)))}'>{html.escape(text)}</div></div>"


def _chat_bot_html(res: dict[str, Any], source_map: dict[str, str], translations: dict[str, str] | None) -> str:
    verdict = _shown_verdict(res)
    evs = []
    for e in (res.get("evidences") or [])[:3]:
        evs.append(f"<div class='chip' dir='{_dir(e['lang'])}'><b>{e['lang'].upper()} · {float(e.get('score', 0)):.2f}</b> "
                   f"{html.escape(_trim(e.get('text', ''), 110))}</div>")
    ev_html = f"<div class='ev'>{''.join(evs)}</div>" if evs else ""
    return (
        f"<div class='ig-msg bot'>{_avatar(res.get('detected_lang', 'en'), 'sm')}<div class='b'>"
        f"<div class='top'>{_sticker(verdict)}</div><div class='s'>{html.escape(_plain_sentence(res))}</div>"
        f"{_meter(res)}{_signals(res)}{ev_html}{_multi_row(verdict, res.get('detected_lang', 'en'), translations)}</div></div>"
    )


CHAT_WELCOME_HTML = (
    "<div class='ig-msg bot'><span class='ig-av sm'><span class='ring'></span><span class='face' style='background:"
    + LANG_GRADIENT["en"] + "'>✓</span></span><div class='b'>Hi! Paste or forward any message in English, हिन्दी, "
    "العربية or Русский and I'll check it against the evidence.</div></div>"
)

UI_APP_JS = r"""
() => {
  const dropDark = () => { document.body.classList.remove('dark'); document.querySelectorAll('.dark').forEach(e => e.classList.remove('dark')); };
  dropDark(); setTimeout(dropDark, 300);
  if (window.__igInstalled) return; window.__igInstalled = true;
  const EASE = 'cubic-bezier(.22,1,.36,1)';

  /* ---------- interface language: follows the language chosen at sign-in ---------- */
  const I18N = __I18N__;
  let LANG = 'en';
  const tr = s => (LANG === 'en' || !I18N[s]) ? s : (I18N[s][LANG] || s);
  const KEEP = 'textarea, script, style, input, .ig-media .q, .ig-ev-t, .ig-ev-tr, .ig-kb, .ig-msg.me, .ig-slide .q, .ig-ml, .ig-tr-out .o, .ig-tr-out .src, .ig-chip, .ig-story .lbl, .ig-viewer .claim .q, .ig-viewer .evidence .e div, .ig-viewer .langs .q, .pv-langs';
  function localizeText(n) {
    const p = n.parentElement; if (!p || p.closest(KEEP)) return;
    const cur = n.nodeValue.trim(); if (!cur) return;
    // Gradio re-renders by reusing text nodes: if this node now holds different content, forget what it used to say
    if (n.__en !== undefined && cur !== n.__en && !Object.values(I18N[n.__en] || {}).includes(cur)) n.__en = undefined;
    if (n.__en === undefined) { if (!I18N[cur]) return; n.__en = cur; }
    const want = tr(n.__en);
    if (cur !== want) n.nodeValue = n.nodeValue.replace(cur, want);
  }
  function localize(root) {
    if (!root) return;
    if (root.nodeType === 3) return localizeText(root);
    if (root.nodeType !== 1) return;
    const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT); let n;
    while ((n = w.nextNode())) localizeText(n);
    (root.matches && root.matches('[placeholder]') ? [root] : []).concat([...root.querySelectorAll('[placeholder]')]).forEach(el => {
      if (el.dataset.enPh === undefined) { if (!I18N[el.placeholder]) return; el.dataset.enPh = el.placeholder; }
      const want = tr(el.dataset.enPh); if (el.placeholder !== want) el.placeholder = want;
    });
  }
  function setLang(l) {
    LANG = ['hi', 'ar', 'ru'].includes(l) ? l : 'en';
    document.documentElement.lang = LANG;
    document.body.classList.toggle('ig-lang-ar', LANG === 'ar');
    localize(document.body);
  }
  new MutationObserver(ms => ms.forEach(m => {
    if (m.type === 'characterData') localizeText(m.target); else m.addedNodes.forEach(localize);
  })).observe(document.body, { childList: true, subtree: true, characterData: true });
  window.pvSetLang = setLang;

  /* ---------- splash ---------- */
  try { LANG = localStorage.getItem('pv-lang') || 'en'; } catch (e) {}
  const splash = document.createElement('div'); splash.className = 'ig-splash';
  splash.innerHTML = "<div class='bx-tiles'><i>Aa</i><i>अ</i><i>ع</i><i>Я</i></div><div class='name'>PolyVerity</div><div class='from'>" + tr('fact-checking in 4 languages') + "</div>";
  document.body.appendChild(splash);
  setTimeout(() => splash.classList.add('out'), 1300); setTimeout(() => splash.remove(), 2000);

  /* ---------- appearance: light / dark like Instagram, remembered between visits ---------- */
  const setTheme = dark => { document.body.classList.toggle('ig-dark', dark);
    document.querySelectorAll('.ig-theme span').forEach(s => s.textContent = dark ? 'Light mode' : 'Dark mode');
    try { localStorage.setItem('pv-theme', dark ? 'dark' : 'light'); } catch (e) {} };
  let savedDark = false; try { savedDark = localStorage.getItem('pv-theme') === 'dark'; } catch (e) {}
  setTheme(savedDark); setTimeout(() => setTheme(document.body.classList.contains('ig-dark')), 600);
  document.addEventListener('click', e => { if (e.target.closest('.ig-theme')) { e.preventDefault(); setTheme(!document.body.classList.contains('ig-dark')); } });

  /* ---------- interface language: EN / हि / ع / RU switcher in the header, remembered in this browser ---------- */
  const pickLang = l => { setLang(l); try { localStorage.setItem('pv-lang', LANG); } catch (e) {}
    document.querySelectorAll('[data-ui-lang]').forEach(b => b.classList.toggle('on', b.dataset.uiLang === LANG)); };
  const bootLang = () => { if (!document.querySelector('[data-ui-lang]')) return setTimeout(bootLang, 200); pickLang(LANG); };
  bootLang();

  /* ---------- Verdict Guide drawer: opens from the header or the rail, closes with ×, backdrop or Esc ---------- */
  const guide = open => document.body.classList.toggle('pv-guide-shown', open);
  document.addEventListener('click', e => {
    const l = e.target.closest('[data-ui-lang]'); if (l) { e.preventDefault(); pickLang(l.dataset.uiLang); return; }
    if (e.target.closest('.pv-guide-open')) { e.preventDefault(); guide(true); return; }
    if (e.target.closest('.pv-guide-close')) { e.preventDefault(); guide(false); }
  });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') guide(false); });

  /* ---------- views (Home / Messages / 4 Languages / Translate) ---------- */
  /* ---------- Saved: bookmark any post, kept in this browser (like Instagram's Saved) ---------- */
  const getSaved = () => { try { return JSON.parse(localStorage.getItem('pv-saved') || '{}') || {}; } catch (e) { return {}; } };
  const putSaved = S => { try { localStorage.setItem('pv-saved', JSON.stringify(S)); } catch (e) {} };
  const markSaved = () => { const S = getSaved();
    document.querySelectorAll('.ig-post[data-pid]').forEach(p => { const b = p.querySelector('.ig-act.save'); if (b) b.classList.toggle('on', !!S[p.dataset.pid]); });
    const n = Object.keys(S).length; document.querySelectorAll('.pv-saved-count').forEach(el => { el.textContent = n || ''; el.classList.toggle('show', n > 0); }); };
  const snapshot = post => { const c = post.cloneNode(true); c.classList.remove('fresh', 'popping', 'ig-pending', 'seen', 'logged'); c.classList.add('revealed');
    c.querySelectorAll('details').forEach(d => d.open = false); return c.outerHTML; };
  function toggleSave(btn) {
    const post = btn.closest('.ig-post'); if (!post || !post.dataset.pid) return;
    const S = getSaved(), id = post.dataset.pid;
    if (S[id]) { delete S[id]; toast('Removed from Saved'); } else { S[id] = { html: snapshot(post), ts: Date.now() }; toast('Saved'); }
    putSaved(S); markSaved();
    btn.animate([{ transform: 'scale(1)' }, { transform: 'scale(1.3)' }, { transform: 'scale(1)' }], { duration: 340, easing: EASE });
    if (document.getElementById('ig-view-saved')?.classList.contains('active')) renderSaved();
  }
  function renderSaved() {
    const root = document.getElementById('pv-saved-root'); if (!root) return;
    const items = Object.values(getSaved()).sort((a, b) => b.ts - a.ts);
    root.innerHTML = `<div class='pv-saved-h'><div class='ig-h1'>Saved</div><p class='ig-sub'><span>Only you can see what you've saved.</span> ` +
      `<b>${items.length}</b> <span>${items.length === 1 ? 'post' : 'posts'}</span></p></div>` +
      (items.length ? `<div class='bx-feed pv-saved-feed'>${items.map(s => s.html).join('')}</div>`
        : `<div class='pv-saved-empty'>${document.querySelector('.ig-act.save')?.innerHTML || ''}<b>Save posts to see them again</b>` +
          `<span>Tap the bookmark under any post. Saved posts stay in this browser.</span></div>`);
    markSaved();
  }
  new MutationObserver(() => { if (document.querySelector('.ig-post[data-pid] .ig-act.save:not(.chk)')) {
    document.querySelectorAll('.ig-act.save:not(.chk)').forEach(b => b.classList.add('chk')); markSaved(); } })
    .observe(document.body, { childList: true, subtree: true });

  window.igView = v => {
    if (v === 'saved') renderSaved();
    document.querySelectorAll('.ig-view').forEach(el => el.classList.toggle('active', el.id === 'ig-view-' + v));
    document.querySelectorAll('[data-view]').forEach(el => el.classList.toggle('on', el.dataset.view === v));
    window.scrollTo({ top: 0, behavior: 'smooth' });
    if (v === 'chat') setTimeout(scrollChat, 50);
  };
  const scrollChat = () => { const c = document.querySelector('.ig-chat-scroll'); if (c) c.scrollTop = c.scrollHeight; };

  /* ---------- posts: double-tap / reveal / like / save / share / evidence ---------- */
  const reveal = post => {
    if (!post || post.classList.contains('revealed')) return;
    post.classList.add('revealed', 'popping'); setTimeout(() => post.classList.remove('popping'), 900);
  };
  let lastTap = 0;
  document.addEventListener('dblclick', e => { const m = e.target.closest('.ig-media'); if (m) reveal(m.closest('.ig-post')); });
  document.addEventListener('touchend', e => {
    const m = e.target.closest('.ig-media'); if (!m) return;
    const now = Date.now(); if (now - lastTap < 320) { reveal(m.closest('.ig-post')); e.preventDefault(); } lastTap = now;
  });
  document.addEventListener('click', e => {
    const nav = e.target.closest('[data-view]'); if (nav) { e.preventDefault(); window.igView(nav.dataset.view); return; }
    const rv = e.target.closest('.ig-reveal'); if (rv) { reveal(rv.closest('.ig-post')); return; }
    const save = e.target.closest('.ig-act.save'); if (save) { toggleSave(save); return; }
    const com = e.target.closest('.ig-act.comment'); if (com) { const p = com.closest('.ig-post'); reveal(p); const d = p.querySelector('details'); if (d) d.open = !d.open; return; }
    const sh = e.target.closest('.ig-act.share'); if (sh) { navigator.clipboard && navigator.clipboard.writeText(sh.dataset.share || ''); toast('Copied — paste it anywhere'); return; }
    const dot = e.target.closest('.ig-carousel .dots i'); if (dot) { const tr = dot.closest('.ig-carousel').querySelector('.track'); tr.scrollTo({ left: tr.clientWidth * (+dot.dataset.i), behavior: 'smooth' }); return; }
  });
  function toast(msg) { const t = document.createElement('div'); t.className = 'ig-toast'; t.textContent = tr(msg); document.body.appendChild(t);
    setTimeout(() => t.classList.add('out'), 1600); setTimeout(() => t.remove(), 2100); }
  // carousel dots follow the swipe
  document.addEventListener('scroll', e => {
    const tr = e.target; if (!tr.classList || !tr.classList.contains('track')) return;
    const i = Math.round(tr.scrollLeft / Math.max(1, tr.clientWidth));
    tr.parentElement.querySelectorAll('.dots i').forEach((d, k) => d.classList.toggle('on', k === i));
  }, true);
  // new results arrive: freshly checked posts burst their sticker; chats scroll to the newest message
  new MutationObserver(() => {
    document.querySelectorAll('.ig-post.fresh:not(.seen)').forEach((p, k) => { p.classList.add('seen');
      if (k === 0) {   // the newest answer: scroll it into view, then burst the verdict sticker
        const y = p.getBoundingClientRect().top + window.scrollY - 16;
        window.scrollTo({ top: y, behavior: 'smooth' });
        setTimeout(() => reveal(p), 650);
      } else { reveal(p); }
    });
    document.querySelectorAll('.ig-carousel:not(.init)').forEach(c => { c.classList.add('init'); const d = c.querySelector('.dots i'); if (d) d.classList.add('on'); });
    scrollChat();
  }).observe(document.body, { childList: true, subtree: true });

  /* ---------- endless feed: reveal the next batch of real posts as the reader nears the bottom ---------- */
  let loading = false;
  const loadMore = () => {
    if (loading) return;
    const pending = [...document.querySelectorAll('#ig-view-home .ig-post.ig-pending')];
    const sentinel = document.querySelector('.ig-sentinel');
    if (!pending.length) { if (sentinel) sentinel.classList.add('done'); const c = document.querySelector('.ig-caught'); if (c) c.classList.add('show'); return; }
    loading = true; if (sentinel) sentinel.classList.add('busy');
    setTimeout(() => { pending.slice(0, 6).forEach(p => p.classList.remove('ig-pending')); if (sentinel) sentinel.classList.remove('busy'); loading = false; }, 650);
  };
  const watchFeed = () => {
    const s = document.querySelector('.ig-sentinel'); if (!s) return setTimeout(watchFeed, 300);
    new IntersectionObserver(es => es.forEach(e => e.isIntersecting && loadMore()), { rootMargin: '600px 0px' }).observe(s);
  };
  watchFeed();

  /* ---------- stories viewer ---------- */
  let stories = [], si = 0, sj = 0, timer = null, paused = false, startedAt = 0, elapsed = 0;
  const DUR = 5200;
  const loadStories = () => { const el = document.getElementById('ig-stories-data'); try { stories = JSON.parse(el ? el.dataset.json : '[]'); } catch (e) { stories = []; } };
  const viewer = document.createElement('div'); viewer.className = 'ig-viewer';
  viewer.innerHTML = "<div class='box'><div class='bars'></div><div class='head'></div><div class='stage'></div>" +
    "<button class='ig-viewer-x' aria-label='Close'>×</button><div class='tapL'></div><div class='tapR'></div></div>";
  document.body.appendChild(viewer);
  function esc(s) { return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }
  const slideHTML = s => {
    if (s.t === 'claim') return `<div class='sl claim'><div class='k'><span>Claim</span> · ${esc(s.lang)}</div><div class='q' dir='${s.dir}'>${s.dir === 'rtl' ? '«' + esc(s.text) + '»' : '“' + esc(s.text) + '”'}</div><div class='k2'>Tap to see the verdict →</div></div>`;
    if (s.t === 'verdict') return `<div class='sl verdict'><div class='k'>Our verdict</div>${s.html}<div class='s'>${esc(s.sentence)}</div>${s.conf ? `<div class='c'>${esc(s.conf)} <span>sure</span></div>` : ''}</div>`;
    if (s.t === 'evidence') return `<div class='sl evidence'><div class='k'>The evidence</div>${s.items.map(e => `<div class='e'><b>${esc(e.lang)} · similarity ${esc(e.score)}</b><span>${esc(e.src)}</span><div dir='${e.dir}'>${esc(e.text)}</div></div>`).join('')}</div>`;
    if (s.t === 'langs') return `<div class='sl langs'><div class='k'><span>Checked in all 4 languages</span> · <span>${s.consistent ? 'consistent ✓' : 'not consistent'}</span></div>${s.rows.map(r => `<div class='r'><div class='n'>${esc(r.name)}</div><div class='q' dir='${r.dir}'>“${esc(r.claim)}”</div>${r.html}</div>`).join('')}</div>`;
    return '';
  };
  const render = () => {
    const st = stories[si]; if (!st) return close();
    const box = viewer.querySelector('.box');
    box.style.setProperty('--grad', st.grad);
    viewer.querySelector('.bars').innerHTML = st.slides.map((_, k) => `<i><b style='width:${k < sj ? 100 : 0}%'></b></i>`).join('');
    viewer.querySelector('.head').innerHTML = `<span class='ig-av sm'><span class='ring'></span><span class='face' style='background:${st.grad}'>${esc(st.glyph)}</span></span><b>polyverity</b><span>${esc(st.label)}</span>`;
    const stage = viewer.querySelector('.stage'); stage.innerHTML = slideHTML(st.slides[sj]);
    stage.firstElementChild && stage.firstElementChild.animate([{ opacity: 0, transform: 'translateY(14px) scale(.98)' }, { opacity: 1, transform: 'none' }], { duration: 420, easing: EASE });
    elapsed = 0; startedAt = performance.now(); tick();
    const btn = document.querySelector(`.ig-story[data-story='${st.id}']`); if (btn) btn.classList.add('seen');
  };
  const tick = () => {
    cancelAnimationFrame(timer);
    const bar = viewer.querySelectorAll('.bars i b')[sj];
    const step = now => {
      if (!viewer.classList.contains('open')) return;
      const t = paused ? elapsed : elapsed + (now - startedAt);
      if (bar) bar.style.width = Math.min(100, t / DUR * 100) + '%';
      if (t >= DUR) { next(); return; }
      timer = requestAnimationFrame(step);
    };
    timer = requestAnimationFrame(step);
  };
  const next = () => { const st = stories[si]; if (sj < st.slides.length - 1) sj++; else if (si < stories.length - 1) { si++; sj = 0; } else return close(); render(); };
  const prev = () => { if (sj > 0) sj--; else if (si > 0) { si--; sj = 0; } render(); };
  const open = id => { loadStories(); si = Math.max(0, stories.findIndex(s => s.id === id)); sj = 0; viewer.classList.add('open'); render(); };
  const close = () => { viewer.classList.remove('open'); cancelAnimationFrame(timer); };
  document.addEventListener('click', e => { const b = e.target.closest('.ig-story'); if (b) open(b.dataset.story); });
  viewer.querySelector('.ig-viewer-x').addEventListener('click', close);
  viewer.querySelector('.tapR').addEventListener('click', next);
  viewer.querySelector('.tapL').addEventListener('click', prev);
  const hold = on => { if (on) { elapsed += performance.now() - startedAt; paused = true; } else { paused = false; startedAt = performance.now(); } };
  ['pointerdown'].forEach(ev => viewer.querySelector('.stage').addEventListener(ev, () => hold(true)));
  ['pointerup', 'pointerleave'].forEach(ev => viewer.querySelector('.stage').addEventListener(ev, () => paused && hold(false)));
  document.addEventListener('keydown', e => { if (!viewer.classList.contains('open')) return;
    if (e.key === 'ArrowRight') next(); if (e.key === 'ArrowLeft') prev(); if (e.key === 'Escape') close(); });
}
"""

UI_CSS = r"""
:root { --ig: linear-gradient(45deg,#f09433 0%,#e6683c 25%,#dc2743 50%,#cc2366 75%,#bc1888 100%);
  --ink:#111; --ink-2:#3a3a3a; --ink-3:#6b6b6b; --line:#dbdbdb; --bg:#fafafa; --card:#fff; --blue:#0095f6;
  --font: 'Inter','Noto Sans Devanagari','Noto Sans Arabic',system-ui,-apple-system,'Segoe UI',sans-serif; }
body, gradio-app { background: var(--bg) !important; }
.gradio-container, .dark .gradio-container, .gradio-container.dark { background: transparent !important; max-width: 1180px !important;
  margin: 0 auto !important; font-family: var(--font) !important; padding: 18px 16px 90px !important;
  --body-text-color:#111; --body-text-color-subdued:#6b6b6b; --block-background-fill: transparent; --background-fill-primary:#fff;
  --border-color-primary:#dbdbdb; --input-background-fill:#fff; --input-border-color:#dbdbdb; --input-border-color-focus:#a8a8a8;
  --color-accent:#0095f6; --block-border-width:0px; --block-shadow:none; --block-padding:0px; --layout-gap:14px;
  --body-text-size:17px; --input-text-size:18px; --block-label-text-size:15px; --slider-color:#0095f6; }
footer, .footer { display: none !important; }
.pv-bare, .pv-bare > div { background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important; }
.ig-ic { width: 26px; height: 26px; flex: none; }
.ig-verified { width: 15px; height: 15px; vertical-align: -2px; margin-left: 2px; }

/* splash */
.ig-splash { position: fixed; inset: 0; z-index: 200; background: #fff; display: grid; place-content: center; justify-items: center; gap: 10px;
  transition: opacity .6s cubic-bezier(.22,1,.36,1); }
.ig-splash.out { opacity: 0; pointer-events: none; }
.ig-splash .logo { width: 96px; height: 96px; border-radius: 28px; background: var(--ig); display: grid; place-items: center;
  animation: ig-pop .8s cubic-bezier(.22,1.4,.36,1) both; box-shadow: 0 18px 40px rgba(220,39,67,.35); }
.ig-splash .mark { color: #fff; font-size: 54px; font-weight: 800; }
.ig-splash .name { font-family: 'Grand Hotel', cursive; font-size: 46px; animation: ig-up .7s .2s cubic-bezier(.22,1,.36,1) both; }
.ig-splash .from { color: var(--ink-3); font-size: 15px; animation: ig-up .7s .35s cubic-bezier(.22,1,.36,1) both; }
@keyframes ig-pop { from { transform: scale(.4); opacity: 0; } to { transform: none; opacity: 1; } }
@keyframes ig-up { from { transform: translateY(12px); opacity: 0; } to { transform: none; opacity: 1; } }

/* layout: left nav | views | right sidebar */
.ig-shell { align-items: flex-start !important; gap: 28px !important; flex-wrap: nowrap !important; }
.ig-left { position: sticky; top: 18px; max-width: 230px !important; min-width: 200px !important; }
.ig-right { position: sticky; top: 18px; max-width: 320px !important; min-width: 280px !important; }
.ig-center { max-width: 600px !important; min-width: 0 !important; }
.ig-view:not(.active) { display: none !important; }
.ig-logo { font-family: 'Grand Hotel', cursive; font-size: 40px; line-height: 1; padding: 10px 12px 22px; }
.ig-nav { display: flex; flex-direction: column; gap: 4px; }
.ig-nav a { display: flex; align-items: center; gap: 14px; padding: 12px; border-radius: 12px; color: var(--ink); text-decoration: none;
  font-size: 18px; font-weight: 500; cursor: pointer; transition: background .2s ease; }
.ig-nav a:hover { background: #f2f2f2; }
.ig-nav a.on { font-weight: 800; }
.ig-nav a.on .ig-ic { stroke-width: 2.6; }

/* cards */
.ig-card { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 16px; }
.ig-h1 { font-size: 22px; font-weight: 800; margin: 2px 0 4px; }
.ig-sub { color: var(--ink-3); font-size: 15px; margin: 0 0 10px; }
.ig-composer textarea, .ig-chat-in textarea, .ig-input textarea { border-radius: 22px !important; border: 1px solid var(--line) !important;
  padding: 12px 18px !important; font-size: 18px !important; background: #fff !important; }
.ig-btn { background: var(--blue) !important; color: #fff !important; border: none !important; border-radius: 12px !important;
  font-weight: 700 !important; font-size: 17px !important; min-height: 48px; transition: filter .2s ease, transform .2s ease !important; }
.ig-btn:hover { filter: brightness(1.08); transform: translateY(-1px); }
.ig-btn.grad { background: var(--ig) !important; }
.ig-chip { background: #efefef !important; color: var(--ink) !important; border: none !important; border-radius: 999px !important;
  font-size: 15px !important; font-weight: 600 !important; padding: 8px 14px !important; min-height: 0 !important; white-space: normal !important; }
.ig-chip:hover { background: #e3e3e3 !important; }
.ig-chips { gap: 8px !important; flex-wrap: wrap !important; }

/* stories */
.ig-stories { display: flex; gap: 16px; overflow-x: auto; padding: 14px 6px 10px; scrollbar-width: none; }
.ig-stories::-webkit-scrollbar { display: none; }
.ig-story { display: flex; flex-direction: column; align-items: center; gap: 6px; background: none; border: none; cursor: pointer; width: 84px; flex: none; }
.ig-story .lbl { font-size: 13px; color: var(--ink-2); max-width: 84px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ig-stories-empty { color: var(--ink-3); font-size: 15px; padding: 10px; }
.ig-av { position: relative; display: inline-grid; place-items: center; width: 42px; height: 42px; flex: none; }
.ig-av .ring { position: absolute; inset: 0; border-radius: 50%; background: var(--ig); }
.ig-av .face { position: relative; width: calc(100% - 6px); height: calc(100% - 6px); border-radius: 50%; border: 2.5px solid #fff;
  display: grid; place-items: center; color: #fff; font-weight: 800; font-size: 15px; }
.ig-av.lg { width: 74px; height: 74px; } .ig-av.lg .face { font-size: 26px; border-width: 3px; }
.ig-av.sm { width: 32px; height: 32px; } .ig-av.sm .face { font-size: 12px; border-width: 2px; }
.ig-story.seen .ring { background: #c7c7c7; }
.ig-story:hover .ig-av { transform: scale(1.05); transition: transform .3s cubic-bezier(.22,1,.36,1); }

/* posts */
.ig-post { background: var(--card); border: 1px solid var(--line); border-radius: 14px; margin: 0 0 22px; overflow: hidden;
  animation: ig-up .5s cubic-bezier(.22,1,.36,1) both; }
.ig-post-h { display: flex; align-items: center; gap: 10px; padding: 12px 14px; }
.ig-post-h .u { font-weight: 700; font-size: 16px; } .ig-post-h .s { font-size: 13px; color: var(--ink-3); }
.ig-media { position: relative; aspect-ratio: 4 / 5; display: grid; place-items: center; padding: 34px; color: #fff; cursor: pointer;
  user-select: none; overflow: hidden; }
.ig-media .q { font-size: clamp(24px, 3.2vw, 34px); font-weight: 800; line-height: 1.25; text-align: center; text-shadow: 0 2px 18px rgba(0,0,0,.25); }
.ig-media .hint { position: absolute; bottom: 16px; left: 50%; transform: translateX(-50%); display: flex; align-items: center; gap: 8px;
  font-size: 14px; font-weight: 600; background: rgba(0,0,0,.35); padding: 8px 14px; border-radius: 999px; white-space: nowrap; }
.ig-media .hint .ig-ic { width: 18px; height: 18px; }
.ig-media .burst { position: absolute; inset: 0; display: grid; place-items: center; opacity: 0; pointer-events: none; background: rgba(0,0,0,.18); }
.ig-post.revealed .ig-media .burst { opacity: 1; }
.ig-post.revealed .ig-media .hint, .ig-post.revealed .ig-reveal { display: none; }
.ig-post.popping .burst .ig-sticker { animation: ig-burst .8s cubic-bezier(.2,1.5,.4,1) both; }
@keyframes ig-burst { 0% { transform: scale(0) rotate(-30deg); } 60% { transform: scale(1.15) rotate(-6deg); } 100% { transform: scale(1) rotate(-6deg); } }
.ig-post.popping .burst::after { content: ''; position: absolute; width: 60%; aspect-ratio: 1; border-radius: 50%; border: 6px solid rgba(255,255,255,.85);
  animation: ig-ring .8s ease-out both; }
@keyframes ig-ring { from { transform: scale(.3); opacity: 1; } to { transform: scale(1.4); opacity: 0; } }
.ig-after { display: none; }
.ig-post.revealed .ig-after { display: block; animation: ig-up .45s cubic-bezier(.22,1,.36,1) both; }
.ig-actions { display: flex; align-items: center; gap: 4px; padding: 8px 8px 2px; }
.ig-act { background: none; border: none; padding: 6px; cursor: pointer; color: var(--ink); border-radius: 8px; }
.ig-act:hover { color: #6b6b6b; }
.ig-act.like.on { color: #ed4956; } .ig-act.like.on svg { fill: #ed4956; }
.ig-act.save { margin-left: auto; } .ig-act.save.on svg { fill: var(--ink); }
.ig-reveal { display: inline-flex; align-items: center; gap: 6px; margin-left: 6px; background: var(--ig); color: #fff; border: none;
  border-radius: 999px; padding: 8px 14px; font-weight: 700; font-size: 14px; cursor: pointer; }
.ig-reveal .ig-ic { width: 18px; height: 18px; }
.ig-cap { padding: 6px 14px 4px; font-size: 16px; line-height: 1.5; }
.ig-cap .tag { color: #00376b; }
.ig-comments { padding: 2px 14px 14px; font-size: 15px; }
.ig-comments summary { color: var(--ink-3); cursor: pointer; padding: 4px 0; }
.ig-comments.none { color: var(--ink-3); }
.ig-ev { padding: 8px 0; border-bottom: 1px solid #efefef; }
.ig-ev:last-child { border-bottom: none; }
.ig-ev-h { font-size: 13px; color: var(--ink-3); display: flex; gap: 6px; flex-wrap: wrap; } .ig-ev-h .sim { margin-left: auto; }
.ig-ev-t { font-size: 15px; line-height: 1.5; margin-top: 3px; }
.ig-ev-tr { font-size: 14px; color: var(--ink-2); margin-top: 4px; padding-left: 10px; border-left: 3px solid #e6683c; }

/* sticker (the verdict) */
.ig-sticker { display: inline-flex; flex-direction: column; align-items: center; background: #fff; color: var(--vc); border-radius: 16px;
  padding: 8px 14px; box-shadow: 0 10px 24px rgba(0,0,0,.22); border: 3px solid var(--vc); line-height: 1.05; transform: rotate(-4deg); }
.ig-sticker .i { font-size: 20px; font-weight: 900; } .ig-sticker .w { font-weight: 900; letter-spacing: .5px; font-size: 16px; }
.ig-sticker .p { font-size: 12px; font-weight: 600; color: var(--ink-2); margin-top: 3px; }
.ig-sticker.big { padding: 16px 26px; border-width: 5px; border-radius: 22px; transform: rotate(-6deg); }
.ig-sticker.big .i { font-size: 44px; } .ig-sticker.big .w { font-size: 30px; } .ig-sticker.big .p { font-size: 17px; }
.ig-sticker.small { flex-direction: row; gap: 6px; padding: 4px 10px; border-width: 2px; border-radius: 10px; transform: none; box-shadow: none; }
.ig-sticker.small .p { display: none; } .ig-sticker.small .w { font-size: 13px; } .ig-sticker.small .i { font-size: 14px; }

/* confidence meter + 4-language row */
.ig-meter { padding: 6px 14px 8px; }
.ig-meter .t { display: flex; justify-content: space-between; font-size: 14px; color: var(--ink-2); }
.ig-meter .t b { font-size: 18px; color: var(--vc, var(--ink)); }
.ig-meter .bar { position: relative; height: 10px; background: #efefef; border-radius: 999px; margin-top: 6px; }
.ig-meter .bar i { display: block; height: 100%; border-radius: 999px; background: var(--vc, #8e8e8e); }
.ig-meter .bar u { position: absolute; top: -4px; width: 3px; height: 18px; background: var(--ink); border-radius: 2px; }
.ig-meter .n { font-size: 13px; color: var(--ink-3); margin-top: 6px; }
.ig-ml-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; padding: 4px 14px 10px; }
.ig-ml { border: 1px solid var(--line); border-radius: 12px; padding: 8px; text-align: center; }
.ig-ml .l { font-size: 12px; color: var(--ink-3); } .ig-ml .w { font-size: 13px; font-weight: 800; color: var(--vc); margin-top: 3px; }
.ig-ml .c { font-size: 12px; color: var(--ink-2); margin-top: 3px; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }

/* archive post */
.ig-kb { margin: 0 14px; padding: 18px; border-radius: 14px; background: #f7f7f7; border: 1px solid #efefef; }
.ig-kb .k { font-weight: 800; font-size: 18px; margin-bottom: 6px; } .ig-kb .x { font-size: 16px; line-height: 1.55; color: var(--ink-2); }

/* carousel (4-language test) */
.ig-carousel { position: relative; }
.ig-carousel .track { display: flex; overflow-x: auto; scroll-snap-type: x mandatory; scrollbar-width: none; }
.ig-carousel .track::-webkit-scrollbar { display: none; }
.ig-slide { flex: 0 0 100%; scroll-snap-align: start; aspect-ratio: 4 / 5; padding: 28px; color: #fff; display: flex; flex-direction: column; gap: 14px; justify-content: center; }
.ig-slide .lng { font-size: 15px; font-weight: 700; opacity: .9; text-transform: uppercase; letter-spacing: 1px; }
.ig-slide .q { font-size: clamp(22px, 2.8vw, 30px); font-weight: 800; line-height: 1.3; }
.ig-slide .vs { background: rgba(255,255,255,.95); color: var(--ink); border-radius: 14px; padding: 12px; display: grid; gap: 8px; }
.ig-slide .row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 15px; }
.ig-slide .who { width: 86px; font-size: 13px; color: var(--ink-3); font-weight: 600; }
.ig-slide .ok { color: #16a34a; font-weight: 700; font-size: 13px; } .ig-slide .flip { color: #fff; background: #dc2626; border-radius: 6px; padding: 1px 6px; font-weight: 700; font-size: 13px; }
.ig-slide .ref { color: var(--ink-3); font-size: 13px; font-weight: 600; } .ig-slide .cf { font-size: 13px; color: var(--ink-3); }
.ig-carousel .dots { position: absolute; bottom: 12px; left: 0; right: 0; display: flex; justify-content: center; gap: 6px; }
.ig-carousel .dots i { width: 8px; height: 8px; border-radius: 50%; background: rgba(255,255,255,.55); cursor: pointer; transition: all .3s ease; }
.ig-carousel .dots i.on { background: #fff; width: 20px; border-radius: 6px; }
.ig-score { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; padding: 10px 14px; }
.ig-score div { border: 1px solid var(--line); border-radius: 12px; padding: 10px; text-align: center; }
.ig-score b { font-size: 26px; font-weight: 800; display: block; } .ig-score span { font-size: 13px; color: var(--ink-3); }

/* translate */
.ig-tr-out .h { font-size: 13px; color: var(--ink-3); font-weight: 700; text-transform: uppercase; letter-spacing: .6px; }
.ig-tr-out .o { font-size: 24px; font-weight: 800; line-height: 1.35; margin: 8px 0; }
.ig-tr-out .src { font-size: 15px; color: var(--ink-2); } .ig-tr-out .f { font-size: 13px; color: var(--ink-3); margin-top: 8px; }
.ig-radio, .ig-radio * { background-color: transparent !important; }
.ig-radio label { background: #efefef !important; border: none !important; border-radius: 999px !important; padding: 8px 14px !important;
  font-size: 15px !important; font-weight: 600 !important; cursor: pointer; }
.ig-radio label.selected, .ig-radio label:has(input:checked) { background: var(--ink) !important; color: #fff !important; }
.ig-radio label.selected *, .ig-radio label:has(input:checked) * { color: #fff !important; }
.ig-radio input[type=radio] { display: none !important; }

/* messages */
.ig-chat-head { display: flex; align-items: center; gap: 10px; padding: 12px 14px; border-bottom: 1px solid var(--line); }
.ig-chat-head b { font-size: 17px; } .ig-chat-head span { font-size: 13px; color: #16a34a; }
.ig-chat-scroll { height: 58vh; overflow-y: auto; padding: 14px; display: flex; flex-direction: column; gap: 12px; scroll-behavior: smooth; }
.ig-msg { display: flex; gap: 8px; align-items: flex-end; animation: ig-up .4s cubic-bezier(.22,1,.36,1) both; }
.ig-msg .b { max-width: 82%; padding: 10px 14px; border-radius: 22px; font-size: 16px; line-height: 1.45; }
.ig-msg.me { justify-content: flex-end; }
.ig-msg.me .b { background: linear-gradient(135deg,#7638fa,#a238ff 50%,#ff0069); color: #fff; border-bottom-right-radius: 6px; }
.ig-msg.bot .b { background: #efefef; color: var(--ink); border-bottom-left-radius: 6px; }
.ig-msg.bot .top { margin: 4px 0 8px; } .ig-msg.bot .s { margin-bottom: 4px; }
.ig-msg.bot .ig-meter, .ig-msg.bot .ig-ml-row { padding-left: 0; padding-right: 0; }
.ig-msg .ev { display: grid; gap: 6px; margin: 6px 0; } .ig-msg .chip { background: #fff; border-radius: 12px; padding: 8px 10px; font-size: 14px; }
.ig-msg .chip b { display: block; font-size: 12px; color: var(--ink-3); }

/* right sidebar */
.ig-profile { display: flex; align-items: center; gap: 12px; padding: 8px 0 14px; }
.ig-profile .u { font-weight: 800; font-size: 17px; } .ig-profile .s { color: var(--ink-3); font-size: 14px; }
.ig-legend { display: grid; gap: 8px; } .ig-legend div { display: flex; align-items: center; gap: 10px; font-size: 14px; color: var(--ink-2); }
.ig-side-h { font-weight: 700; color: var(--ink-3); font-size: 14px; margin: 12px 0 8px; }
.ig-models { font-size: 13px; color: var(--ink-3); line-height: 1.6; margin-top: 12px; }

/* stories viewer */
.ig-viewer { position: fixed; inset: 0; z-index: 150; background: #1a1a1a; display: none; place-items: center; }
.ig-viewer.open { display: grid; animation: ig-fade .3s ease both; }
@keyframes ig-fade { from { opacity: 0; } to { opacity: 1; } }
.ig-viewer .box { position: relative; width: min(440px, 100vw); height: min(780px, 100vh); border-radius: 14px; overflow: hidden;
  background: var(--grad); color: #fff; display: flex; flex-direction: column; }
.ig-viewer .bars { display: flex; gap: 4px; padding: 10px 10px 0; } .ig-viewer .bars i { flex: 1; height: 3px; background: rgba(255,255,255,.35); border-radius: 3px; overflow: hidden; }
.ig-viewer .bars b { display: block; height: 100%; background: #fff; }
.ig-viewer .head { display: flex; align-items: center; gap: 10px; padding: 10px 12px; font-size: 15px; } .ig-viewer .head span:last-child { opacity: .85; }
.ig-viewer .stage { flex: 1; display: grid; place-items: center; padding: 18px 22px 40px; }
.ig-viewer .ig-viewer-x { position: absolute; top: 34px; right: 10px; z-index: 3; background: none; border: none; color: #fff; font-size: 34px; cursor: pointer; }
.ig-viewer .tapL, .ig-viewer .tapR { position: absolute; top: 70px; bottom: 0; width: 30%; z-index: 2; cursor: pointer; }
.ig-viewer .tapL { left: 0; } .ig-viewer .tapR { right: 0; }
.ig-viewer .sl { width: 100%; text-align: center; display: grid; gap: 14px; justify-items: center; }
.ig-viewer .k { font-size: 14px; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; opacity: .9; }
.ig-viewer .k2 { font-size: 14px; opacity: .8; }
.ig-viewer .claim .q { font-size: 30px; font-weight: 800; line-height: 1.3; }
.ig-viewer .verdict .s { font-size: 19px; font-weight: 600; max-width: 340px; } .ig-viewer .verdict .c { font-size: 34px; font-weight: 800; }
.ig-viewer .evidence .e { background: rgba(255,255,255,.95); color: var(--ink); border-radius: 14px; padding: 10px 12px; text-align: left; width: 100%; font-size: 15px; line-height: 1.45; }
.ig-viewer .evidence .e b { font-size: 12px; color: var(--ink-3); } .ig-viewer .evidence .e span { font-size: 12px; color: var(--ink-3); float: right; }
.ig-viewer .langs .r { background: rgba(255,255,255,.95); color: var(--ink); border-radius: 14px; padding: 8px 12px; width: 100%; display: grid; gap: 4px; justify-items: start; text-align: left; }
.ig-viewer .langs .n { font-size: 12px; font-weight: 700; color: var(--ink-3); } .ig-viewer .langs .q { font-size: 15px; }
.ig-toast { position: fixed; bottom: 90px; left: 50%; transform: translateX(-50%); background: #262626; color: #fff; padding: 10px 18px;
  border-radius: 10px; font-size: 15px; z-index: 160; transition: opacity .4s ease; } .ig-toast.out { opacity: 0; }


/* ---------- beat Gradio's default prose / button styles ---------- */
.ig-nav a, .ig-nav a * { text-decoration: none !important; color: var(--ink) !important; }
.ig-story, .ig-story:hover { background: none !important; border: none !important; box-shadow: none !important; padding: 0 !important; }
.ig-verified { display: inline-block !important; width: 15px !important; height: 15px !important; }
.ig-post-h .u, .ig-profile .u, .ig-chat-head b { white-space: nowrap; }
.ig-media .q, .ig-media .hint, .ig-media .hint *, .ig-slide .q, .ig-slide .lng, .ig-viewer, .ig-viewer .head *, .ig-viewer .claim *,
.ig-viewer .verdict .s, .ig-viewer .verdict .c, .ig-viewer .k, .ig-viewer .k2, .ig-msg.me .b, .ig-btn, .ig-reveal, .ig-reveal *,
.ig-av .face, .ig-splash .mark { color: #fff !important; }
.ig-slide .vs, .ig-slide .vs *:not(.ig-sticker):not(.ig-sticker *):not(.ok):not(.flip) { color: var(--ink) !important; }
.ig-slide .vs .flip { color: #fff !important; } .ig-slide .vs .ok { color: #16a34a !important; }
.ig-viewer .evidence .e, .ig-viewer .langs .r { color: var(--ink) !important; }
.ig-viewer .evidence .e *, .ig-viewer .langs .r *:not(.ig-sticker):not(.ig-sticker *) { color: inherit; }
.ig-sticker { color: var(--vc) !important; } .ig-sticker .w, .ig-sticker .i { color: var(--vc) !important; } .ig-sticker .p { color: var(--ink-2) !important; }
.ig-media .q { font-family: var(--font) !important; }

/* ---------- Dark mode (Instagram-style black theme) ---------- */
body.ig-dark { --ink:#f5f5f5; --ink-2:#d4d4d4; --ink-3:#a8a8a8; --line:#262626; --bg:#000; --card:#000; }
body.ig-dark, body.ig-dark gradio-app { background: #000 !important; }
body.ig-dark .gradio-container { --body-text-color:#f5f5f5; --body-text-color-subdued:#a8a8a8; --background-fill-primary:#121212;
  --border-color-primary:#262626; --input-background-fill:#121212; --input-border-color:#363636; --block-label-text-color:#a8a8a8;
  --block-title-text-color:#f5f5f5; --block-info-text-color:#a8a8a8; color: #f5f5f5; }
body.ig-dark .ig-composer textarea, body.ig-dark .ig-chat-in textarea, body.ig-dark .ig-input textarea { background: #121212 !important; color: #f5f5f5 !important; border-color: #363636 !important; }
body.ig-dark .ig-chip, body.ig-dark .ig-radio label { background: #262626 !important; color: #f5f5f5 !important; }
body.ig-dark .ig-chip:hover { background: #363636 !important; }
body.ig-dark .ig-radio label.selected, body.ig-dark .ig-radio label:has(input:checked) { background: #f5f5f5 !important; }
body.ig-dark .ig-radio label.selected *, body.ig-dark .ig-radio label:has(input:checked) * { color: #000 !important; }
body.ig-dark .ig-nav a:hover { background: #1a1a1a; }
body.ig-dark .ig-msg.bot .b { background: #262626; }
body.ig-dark .ig-msg .chip { background: #121212; }
body.ig-dark .ig-kb { background: #121212; border-color: #262626; }
body.ig-dark .ig-meter .bar { background: #262626; }
body.ig-dark .ig-ev { border-color: #262626; }
body.ig-dark .ig-cap .tag { color: #e0f1ff; }
body.ig-dark .ig-av .face { border-color: #000; }
body.ig-dark .ig-sticker { background: #fff; }
body.ig-dark .ig-slide .vs { background: rgba(18,18,18,.95); }
body.ig-dark .ig-slide .vs, body.ig-dark .ig-slide .vs *:not(.ig-sticker):not(.ig-sticker *):not(.ok):not(.flip) { color: #f5f5f5 !important; }
body.ig-dark .ig-splash { background: #000; } body.ig-dark .ig-splash .name { color: #f5f5f5; }
body.ig-dark .ig-toast { background: #f5f5f5; color: #000; }
body.ig-dark label, body.ig-dark .label-wrap, body.ig-dark .label-wrap * { color: #f5f5f5 !important; }
.ig-theme { margin-top: 10px; }
body, .ig-post, .ig-card, .ig-nav a, .ig-chip { transition: background-color .35s ease, color .35s ease, border-color .35s ease; }
@media (max-width: 1000px) { body.ig-dark .ig-left { background: #000 !important; border-color: #262626; } .ig-theme { margin-top: 0; } }

/* ---------- endless feed ---------- */
.ig-post.ig-pending { display: none !important; }
.ig-sentinel { height: 64px; display: grid; place-items: center; }
.ig-sentinel.done { display: none; }
.ig-spin { width: 30px; height: 30px; border-radius: 50%; border: 3px solid var(--line); border-top-color: var(--ink-3); opacity: 0; }
.ig-sentinel.busy .ig-spin { opacity: 1; animation: ig-rot .8s linear infinite; }
@keyframes ig-rot { to { transform: rotate(360deg); } }
.ig-caught { display: none; text-align: center; padding: 28px 10px 40px; color: var(--ink-3); }
.ig-caught.show { display: grid; justify-items: center; gap: 6px; animation: ig-up .5s cubic-bezier(.22,1,.36,1) both; }
.ig-caught .ig-ic { width: 58px; height: 58px; padding: 12px; border-radius: 50%; border: 2px solid transparent;
  background: linear-gradient(var(--bg), var(--bg)) padding-box, var(--ig) border-box; color: var(--ink); }
.ig-caught b { color: var(--ink); font-size: 20px; } .ig-caught span { font-size: 15px; }

/* ---------- profile sign-in ---------- */
.ig-me { margin-top: 2px; }
.ig-me-av { width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center; font-weight: 800; font-size: 14px; flex: none;
  background: #dbdbdb; color: #fff !important; }
.ig-me-av.on { background: var(--ig); }
.ig-hello { font-size: 15px; font-weight: 600; color: var(--ink-3); min-height: 0; }
.ig-by { font-size: 13px; color: var(--ink-2); font-weight: 600; }
.ig-gate { position: fixed; inset: 0; z-index: 180; background: rgba(0,0,0,.55); display: none; place-items: center; padding: 16px; }
.ig-gate.open { display: grid; animation: ig-fade .3s ease both; }
.ig-gate .card { width: min(380px, 100%); background: var(--card); border: 1px solid var(--line); border-radius: 18px; padding: 26px 26px 20px;
  display: grid; gap: 10px; text-align: center; animation: ig-pop .45s cubic-bezier(.22,1.3,.36,1) both; }
.ig-gate .ig-logo { padding: 0 0 4px; color: var(--ink); }
.ig-gate .lead { color: var(--ink-3); font-size: 15px; margin: 0 0 6px; }
.ig-gate .nm { font: inherit; font-size: 17px; padding: 12px 14px; border-radius: 10px; border: 1px solid var(--line); background: var(--bg); color: var(--ink); }
.ig-gate .nm.err { border-color: #ed4956; animation: ig-shake .4s ease; }
@keyframes ig-shake { 25% { transform: translateX(-6px); } 75% { transform: translateX(6px); } }
.ig-gate .lbl { font-size: 13px; color: var(--ink-3); text-align: left; margin-top: 4px; }
.ig-gate .langs { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.ig-gate .langs button { font: inherit; font-size: 15px; font-weight: 600; padding: 9px; border-radius: 10px; border: 1px solid var(--line);
  background: var(--card); color: var(--ink); cursor: pointer; }
.ig-gate .langs button.on { background: var(--ink); color: var(--bg); border-color: var(--ink); }
.ig-gate .go { font: inherit; font-weight: 700; font-size: 16px; padding: 12px; border: none; border-radius: 10px; background: var(--ig); color: #fff; cursor: pointer; margin-top: 6px; }
.ig-gate .guest, .ig-gate .out { font: inherit; font-size: 15px; font-weight: 600; background: none; border: none; color: var(--blue); cursor: pointer; padding: 4px; }
.ig-gate .out { display: none; color: #ed4956; } .ig-gate.signed .out { display: block; } .ig-gate.signed .guest { display: none; }
.ig-gate .note { font-size: 12px; color: var(--ink-3); margin: 4px 0 0; }

/* ---------- action icons without Gradio's button chrome; chat 4-language row in 2 columns ---------- */
.ig-act, .ig-act:hover { background: none !important; box-shadow: none !important; border: none !important; min-width: 0 !important; }
.ig-msg .ig-ml-row { grid-template-columns: 1fr 1fr; }
.ig-kb + .ig-actions { padding-top: 6px; }

/* ---------- profile page ---------- */
.ig-prof-head { display: flex; align-items: center; gap: 28px; padding: 18px 8px 8px; }
.ig-prof-av { position: relative; width: 120px; height: 120px; flex: none; display: grid; place-items: center; }
.ig-prof-av .ring { position: absolute; inset: 0; border-radius: 50%; background: var(--ig); }
.ig-prof-av .face { position: relative; width: calc(100% - 8px); height: calc(100% - 8px); border-radius: 50%; border: 4px solid var(--bg);
  background: linear-gradient(135deg,#4f5bd5,#962fbf 55%,#d62976); color: #fff !important; display: grid; place-items: center; font-size: 48px; font-weight: 800; }
.ig-prof .nm { font-size: 24px; font-weight: 800; }
.ig-prof .stats { display: flex; gap: 22px; margin: 8px 0 4px; font-size: 16px; } .ig-prof .stats b { font-weight: 800; }
.ig-prof .lang { color: var(--ink-3); font-size: 15px; }
.ig-prof-btn { font: inherit; font-weight: 700; font-size: 15px; padding: 8px 18px; border-radius: 10px; border: none; background: #efefef; color: var(--ink); cursor: pointer; margin-top: 10px; }
body.ig-dark .ig-prof-btn { background: #262626; }
.ig-prof-empty { text-align: center; } .ig-prof-empty .ig-prof-btn { background: var(--blue); color: #fff; }
.ig-hls { display: flex; gap: 18px; overflow-x: auto; padding: 18px 8px 14px; scrollbar-width: none; }
.ig-hls::-webkit-scrollbar { display: none; }
.ig-hl { display: grid; justify-items: center; gap: 6px; background: none !important; border: none !important; cursor: pointer; flex: none; width: 80px; position: relative; padding: 0 !important; }
.ig-hl .ring { width: 72px; height: 72px; border-radius: 50%; display: block; opacity: .95; }
.ig-hl .face { position: absolute; top: 4px; width: 64px; height: 64px; border-radius: 50%; background: var(--bg); border: 3px solid var(--bg);
  display: grid; place-items: center; font-weight: 800; font-size: 22px; color: var(--ink); box-shadow: inset 0 0 0 1px var(--line); }
.ig-hl .lbl { font-size: 12px; color: var(--ink-2); white-space: nowrap; }
.ig-hl:hover .ring { transform: scale(1.05); transition: transform .3s cubic-bezier(.22,1,.36,1); }
.ig-hl-empty, .ig-grid-empty { color: var(--ink-3); font-size: 15px; }
.ig-tabs { border-top: 1px solid var(--line); display: flex; justify-content: center; }
.ig-tabs span { font-size: 13px; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; padding: 12px; border-top: 1px solid var(--ink); margin-top: -1px; }
.ig-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; }
.ig-grid-empty { grid-column: 1 / -1; display: grid; justify-items: center; gap: 6px; padding: 40px 10px; text-align: center; }
.ig-grid-empty svg { width: 54px; height: 54px; color: var(--ink); } .ig-grid-empty b { color: var(--ink); font-size: 20px; }
.ig-tile { position: relative; aspect-ratio: 1; border: none !important; padding: 10px !important; cursor: pointer; overflow: hidden; border-radius: 4px !important;
  display: grid; align-content: center; text-align: center; color: #fff !important; background: #8e8e8e !important; }
.ig-tile .g { position: absolute; inset: 0; } .ig-tile .g-en { background: linear-gradient(135deg,#4f5bd5,#962fbf 55%,#d62976); }
.ig-tile .g-hi { background: linear-gradient(135deg,#f58529,#dd2a7b 60%,#8134af); } .ig-tile .g-ar { background: linear-gradient(135deg,#0f9b8e,#2a6fdb 60%,#5b3cc4); }
.ig-tile .g-ru { background: linear-gradient(135deg,#e53935,#d81b60 50%,#6a1b9a); }
.ig-tile .t { position: relative; font-size: 14px; font-weight: 700; line-height: 1.3; color: #fff !important; display: -webkit-box; -webkit-line-clamp: 4; -webkit-box-orient: vertical; overflow: hidden; }
.ig-tile .v { position: absolute; left: 8px; bottom: 8px; background: #fff; color: var(--vc) !important; font-size: 11px; font-weight: 800; padding: 2px 7px; border-radius: 6px; }
.ig-tile:hover::after { content: ''; position: absolute; inset: 0; background: rgba(0,0,0,.2); }
.ig-modal { position: fixed; inset: 0; z-index: 170; background: rgba(0,0,0,.65); display: none; place-items: center; padding: 20px; overflow-y: auto; }
.ig-modal.open { display: grid; animation: ig-fade .25s ease both; }
.ig-modal .inner { width: min(520px, 100%); max-height: 92vh; overflow-y: auto; border-radius: 14px; }
.ig-modal .inner .ig-post { margin: 0; }
.ig-modal .ig-modal-x { position: fixed; top: 14px; right: 18px; background: none; border: none; color: #fff; font-size: 40px; cursor: pointer; }
@media (max-width: 1000px) { .ig-prof-head { gap: 16px; } .ig-prof-av { width: 86px; height: 86px; } .ig-prof-av .face { font-size: 34px; } }

/* opening screen: the name must read clearly on white and on black */
.ig-splash .name { background: var(--ig); -webkit-background-clip: text; background-clip: text; color: transparent !important;
  -webkit-text-fill-color: transparent; font-size: 56px !important; line-height: 1.2; padding: 0 6px; }
.ig-splash .from { color: #555 !important; font-size: 16px !important; font-weight: 600; }
body.ig-dark .ig-splash .from { color: #bdbdbd !important; }

/* right sidebar: no stray scrollbars, tidy Settings panel in both themes */
.ig-right, .ig-right * { overflow-x: hidden !important; scrollbar-width: none; }
.ig-right ::-webkit-scrollbar { display: none; }
.ig-right .label-wrap { padding: 6px 0 !important; }
body.ig-dark .ig-right input[type=number] { background: #121212 !important; color: #f5f5f5 !important; border-color: #363636 !important; }

/* ---------- Arabic interface reads right-to-left ---------- */
body.ig-lang-ar .ig-card, body.ig-lang-ar .ig-cap, body.ig-lang-ar .ig-meter, body.ig-lang-ar .ig-side-h, body.ig-lang-ar .ig-legend,
body.ig-lang-ar .ig-profile, body.ig-lang-ar .ig-prof .meta, body.ig-lang-ar .ig-gate .card, body.ig-lang-ar .ig-caught,
body.ig-lang-ar .ig-comments summary, body.ig-lang-ar .ig-post-h .s { direction: rtl; text-align: right; }
body.ig-lang-ar .ig-gate .card, body.ig-lang-ar .ig-caught { text-align: center; }
.ig-prof .stats i { font-style: normal; }

/* example chips keep each claim's own reading direction even in the Arabic interface */
.ig-chip, .ig-story .lbl, .ig-media .q, .ig-tile .t, .ig-hl .lbl { unicode-bidi: plaintext; }
body.ig-lang-ar .ig-chips { direction: ltr; }
/* phones: bottom tab bar, single column */
@media (max-width: 1000px) {
  .ig-shell { flex-direction: column !important; }
  .ig-right { display: none !important; }
  .ig-left { position: fixed !important; bottom: 0; left: 0; right: 0; top: auto; z-index: 100; max-width: none !important; background: #fff;
    border-top: 1px solid var(--line); padding: 4px 8px !important; }
  .ig-logo { display: none; }
  .ig-nav { flex-direction: row; justify-content: space-around; }
  .ig-nav a { flex-direction: column; gap: 2px; font-size: 11px; padding: 6px; }
  .ig-center { max-width: 100% !important; }
  .ig-ml-row { grid-template-columns: repeat(2, 1fr); }
}

/* ---------- slim left icon rail, always visible ---------- */
.ig-left { position: fixed !important; left: 0; top: 0; bottom: 0; width: 76px !important; min-width: 76px !important;
  max-width: 76px !important; z-index: 90; padding: 0 !important; background: var(--card) !important; border-right: 1px solid var(--line); }
.gradio-container { padding-left: 100px !important; }
.ig-rail { height: 100vh; display: flex; flex-direction: column; align-items: center; padding: 22px 0 18px; }
.ig-rail a { position: relative; width: 50px; height: 50px; display: grid; place-items: center; border-radius: 12px; cursor: pointer;
  color: var(--ink) !important; text-decoration: none !important; transition: background .2s ease; }
.ig-rail a:hover { background: rgba(127,127,127,.13); }
.ig-rail a .ig-ic { transition: transform .25s cubic-bezier(.22,1,.36,1); } .ig-rail a:hover .ig-ic { transform: scale(1.1); }
.ig-rail a.on .ig-ic { stroke-width: 2.7; }
.ig-rail-logo .mk { width: 36px; height: 36px; border-radius: 11px; background: var(--ig); color: #fff !important; display: grid; place-items: center;
  font-weight: 900; font-size: 20px; box-shadow: 0 6px 16px rgba(220,39,67,.35); }
.ig-rail-main { display: flex; flex-direction: column; align-items: center; gap: 12px; margin-top: 44px; }
.ig-rail-bottom { margin-top: auto; }
.ig-rail .tip { position: absolute; left: 62px; top: 50%; white-space: nowrap; background: var(--ink); color: var(--bg) !important; font-size: 14px;
  font-weight: 600; padding: 6px 11px; border-radius: 8px; opacity: 0; pointer-events: none; transform: translate(-6px, -50%);
  transition: opacity .2s ease, transform .2s ease; z-index: 5; }
.ig-rail a:hover .tip { opacity: 1; transform: translate(0, -50%); }
.ig-rail .ig-me-av { width: 30px; height: 30px; font-size: 13px; }
.ig-rail .ig-me.on .ig-me-av { outline: 2px solid var(--ink); outline-offset: 2px; }
.ig-more-menu { position: fixed; left: 86px; bottom: 22px; background: var(--card); border: 1px solid var(--line); border-radius: 14px;
  box-shadow: 0 12px 34px rgba(0,0,0,.22); padding: 8px; display: none; min-width: 240px; z-index: 96; }
.ig-more-menu.open { display: grid; animation: ig-up .25s cubic-bezier(.22,1,.36,1) both; }
.ig-more-menu a { width: auto; height: auto; display: flex; align-items: center; justify-content: flex-start; gap: 12px; padding: 12px 14px; font-size: 16px; }
.ig-more-menu a span { color: var(--ink) !important; }
body.ig-lang-ar .ig-more-menu a { direction: rtl; }
@media (max-width: 1000px) {
  .ig-left { top: auto !important; bottom: 0 !important; left: 0; right: 0; width: auto !important; max-width: none !important; height: 62px;
    border-right: none; border-top: 1px solid var(--line); }
  .gradio-container { padding-left: 12px !important; padding-right: 12px !important; padding-bottom: 84px !important; }
  .ig-rail { flex-direction: row; height: 62px; padding: 0 6px; justify-content: space-around; }
  .ig-rail-logo, .ig-rail .tip { display: none !important; }
  .ig-rail-main { flex-direction: row; margin: 0; gap: 2px; flex: 1; justify-content: space-around; }
  .ig-rail-bottom { margin: 0; }
  .ig-rail a { width: 44px; height: 44px; }
  .ig-more-menu { left: auto; right: 10px; bottom: 72px; }
}

.ig-reveal, .ig-reveal:hover { background: var(--ig) !important; color: #fff !important; opacity: 1 !important; border: none !important; }
@media (max-width: 1000px) {
  .ig-shell, .ig-center, .ig-view, .ig-card, .ig-post, .ig-stories { width: 100% !important; max-width: 100% !important; min-width: 0 !important; box-sizing: border-box; }
  .ig-shell > * { min-width: 0 !important; }
  .ig-media .q { font-size: 22px; } .ig-media { padding: 22px; }
}

@media (max-width: 1000px) {
  html, body { overflow-x: hidden !important; }
  .gradio-container, .gradio-container .main, .gradio-container .app, .gradio-container .wrap, .gradio-container .contain,
  .gradio-container .fillable { width: 100% !important; max-width: 100vw !important; min-width: 0 !important; box-sizing: border-box !important; }
  .gradio-container .main, .gradio-container .app, .gradio-container .wrap, .gradio-container .contain { padding-left: 0 !important; padding-right: 0 !important; }
}

/* =====================================================================
   BENTO POP THEME — bold colour tiles, chunky type, playful motion
   ===================================================================== */
:root { --bx-lime:#6c4cff; --bx-pink:#ff5ca8; --bx-blue:#3d5afe; --bx-orange:#ff8a00; --bx-mint:#10b981; --bx-lav:#b69cff; --bx-sun:#ffd23f;
  --ig: linear-gradient(135deg,#3d5afe,#ff5ca8); --bg:#f4f2ec; --card:#ffffff; --line:#e6e2d6;
  --font: 'Space Grotesk','Inter','Noto Sans Devanagari','Noto Sans Arabic',system-ui,sans-serif; }
body.ig-dark { --bg:#0e0e10; --card:#19191d; --line:#2b2b31; }
body, gradio-app { background: var(--bg) !important; }
.gradio-container, .gradio-container * { font-family: var(--font); }
.gradio-container .ig-kb .x, .gradio-container .ig-ev-t, .gradio-container .ig-msg .b { font-family: 'Inter','Noto Sans Devanagari','Noto Sans Arabic',system-ui,sans-serif; }

/* splash: tiles snap together */
.ig-splash { background: var(--bg) !important; }
.ig-splash .logo { display: none; }
.bx-tiles { display: grid; grid-template-columns: 58px 58px; gap: 8px; }
.bx-tiles i { width: 58px; height: 58px; border-radius: 18px; display: grid; place-items: center; font-style: normal; font-weight: 700;
  font-size: 24px; color: #111; animation: bx-in .7s cubic-bezier(.2,1.6,.4,1) both; }
.bx-tiles i:nth-child(1) { background: var(--bx-lime); --fx: -120px; --fy: -80px; }
.bx-tiles i:nth-child(2) { background: var(--bx-pink); --fx: 120px; --fy: -80px; animation-delay: .08s; }
.bx-tiles i:nth-child(3) { background: var(--bx-sun); --fx: -120px; --fy: 80px; animation-delay: .16s; }
.bx-tiles i:nth-child(4) { background: var(--bx-lav); --fx: 120px; --fy: 80px; animation-delay: .24s; }
@keyframes bx-in { from { transform: translate(var(--fx), var(--fy)) rotate(-25deg) scale(.4); opacity: 0; } to { transform: none; opacity: 1; } }
.ig-splash .name { background: none !important; -webkit-text-fill-color: currentColor !important; color: var(--ink) !important;
  font-family: var(--font) !important; font-weight: 700; font-size: 54px !important; letter-spacing: -2px; margin-top: 14px; }
.ig-splash .from { color: var(--ink-3) !important; }

/* rail: floating black pill, lime for the active item */
.ig-left { top: 16px !important; bottom: 16px !important; left: 16px !important; border-radius: 30px; border: none !important;
  background: #111 !important; height: auto !important; box-shadow: 0 14px 40px rgba(0,0,0,.18); }
.gradio-container { padding-left: 120px !important; }
.ig-rail { height: calc(100vh - 32px); }
.ig-rail a { color: #f5f5f5 !important; border-radius: 18px; }
.ig-rail a:hover { background: rgba(255,255,255,.1); }
.ig-rail a.on { background: var(--bx-lime); color: #111 !important; }
.ig-rail-logo .mk { background: var(--bx-lime) !important; color: #111 !important; border-radius: 14px; box-shadow: none; }
.ig-rail .tip { background: var(--bx-lime); color: #111 !important; }
.ig-rail .ig-me-av { background: #3a3a40; } .ig-rail .ig-me-av.on { background: var(--bx-pink) !important; }
.ig-more-menu { left: 104px; border-radius: 22px; border: none; }

/* headings */
.ig-h1 { font-size: clamp(42px, 5.2vw, 68px) !important; font-weight: 700 !important; letter-spacing: -2.5px; line-height: .95; margin: 4px 0 12px !important; }
.ig-card { border: none !important; border-radius: 32px !important; padding: 24px !important; }

/* the hero composer tile */
.bx-hero { background: var(--bx-lime) !important; color: #111 !important; padding: 30px !important; }
.bx-hero, .bx-hero * { color: #111 !important; }
.bx-hero .ig-sub { font-size: 18px !important; opacity: .8; }
.bx-hero .ig-hello { font-weight: 700; font-size: 16px; }
.bx-hero textarea { background: #fff !important; border: 2.5px solid #111 !important; border-radius: 22px !important; font-size: 19px !important; color: #111 !important; }
.bx-hero .ig-btn { background: #111 !important; color: var(--bx-lime) !important; border-radius: 20px !important; font-size: 19px !important; min-height: 56px; }
.bx-hero .ig-btn:hover { transform: translateY(-2px) rotate(-.5deg); }
.bx-hero .ig-chip { background: #fff !important; border: 2px solid #111 !important; color: #111 !important; border-radius: 16px !important; }
.bx-hero .ig-chip:hover { background: var(--bx-pink) !important; }
.ig-btn, .ig-btn.grad { background: #111 !important; color: var(--bx-lime) !important; border-radius: 18px !important; }
body.ig-dark .ig-btn:not(.bx-hero .ig-btn) { background: var(--bx-lime) !important; color: #111 !important; }

/* stories become rounded colour tiles */
.ig-story .ig-av.lg { width: 86px; height: 86px; }
.ig-story .ring { border-radius: 26px; background: #111; }
.ig-story .face { border-radius: 22px; border: none !important; width: calc(100% - 8px); height: calc(100% - 8px); font-size: 30px !important; }
.ig-story.seen .ring { background: var(--line); }
.ig-story .lbl { font-weight: 600; }

/* feed: bento mosaic */
.bx-feed { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; grid-auto-flow: dense; margin-bottom: 16px; }
.bx-feed > .ig-post { margin: 0 !important; border: none !important; border-radius: 30px !important; }
.bx-feed > .ig-post:not(.kb) { grid-column: 1 / -1; }
.ig-post { background: var(--card); }
.ig-post-h .u, .ig-post .ig-verified, .ig-post-h .ig-av { display: none !important; }
.ig-post-h { padding: 18px 22px 0 !important; }
.ig-post-h .s { font-size: 13px !important; font-weight: 700; text-transform: uppercase; letter-spacing: 1.2px; color: var(--ink-3); }
.ig-by { font-size: 13px; }
.ig-media { aspect-ratio: 16 / 9 !important; margin: 12px 14px 0; border-radius: 24px; padding: 30px !important; place-items: end start !important; }
.ig-media .q { font-size: clamp(26px, 3.2vw, 42px) !important; font-weight: 700 !important; letter-spacing: -1px; text-shadow: none !important; text-align: start !important; line-height: 1.1 !important; }
.ig-media .hint { background: rgba(0,0,0,.55) !important; top: 18px; bottom: auto !important; left: auto !important; right: 18px; transform: none !important; }
.ig-media .burst { background: rgba(255,255,255,.14) !important; place-items: center !important; }
.ig-sticker.big { border-radius: 26px; border: 4px solid #111 !important; box-shadow: 7px 7px 0 #111 !important; transform: rotate(-4deg); }
.ig-post.popping .burst .ig-sticker { animation: bx-slam .75s cubic-bezier(.2,1.6,.4,1) both !important; }
@keyframes bx-slam { 0% { transform: translateY(-150%) rotate(-22deg) scale(1.3); opacity: 0; } 55% { transform: translateY(5%) rotate(-1deg) scale(.95); opacity: 1; }
  78% { transform: translateY(-3%) rotate(-6deg); } 100% { transform: rotate(-4deg); } }
.ig-post.popping .burst::after { border-radius: 26px !important; border-color: #111 !important; }
.ig-reveal, .ig-reveal:hover { background: #111 !important; color: var(--bx-lime) !important; border-radius: 14px !important; }
.ig-reveal .ig-ic, .ig-reveal span { color: var(--bx-lime) !important; }
body.ig-dark .ig-reveal { background: var(--bx-lime) !important; } body.ig-dark .ig-reveal * { color: #111 !important; }
.ig-actions { padding: 10px 14px 2px !important; }
.ig-cap { padding: 6px 22px 4px !important; }
.ig-meter, .ig-ml-row, .ig-comments { padding-left: 22px !important; padding-right: 22px !important; }
.ig-meter .bar { height: 14px; border-radius: 999px; }
.ig-ml { border-radius: 18px; border: 2px solid var(--line); }

/* archive facts: pastel tiles, two per row */
.bx-feed > .ig-post.kb { --bx-c: #e4f87a; background: var(--bx-c) !important; display: flex; flex-direction: column; min-height: 260px; }
.bx-feed > .ig-post.kb:nth-of-type(5n+2) { --bx-c: #ffc4e0; }
.bx-feed > .ig-post.kb:nth-of-type(5n+3) { --bx-c: #dcd2ff; }
.bx-feed > .ig-post.kb:nth-of-type(5n+4) { --bx-c: #ffe68f; }
.bx-feed > .ig-post.kb:nth-of-type(5n) { --bx-c: #b8f0d7; }
.bx-feed > .ig-post.kb, .bx-feed > .ig-post.kb * { color: #111 !important; }
.ig-post.kb .ig-kb { background: transparent !important; border: none !important; padding: 8px 22px 0 !important; margin: 0 !important; flex: 1; }
.ig-post.kb .ig-kb .k { font-size: 24px; font-weight: 700; letter-spacing: -.5px; line-height: 1.1; margin-bottom: 8px; }
.ig-post.kb .ig-kb .x { font-size: 15px !important; line-height: 1.5; display: -webkit-box; -webkit-line-clamp: 6; -webkit-box-orient: vertical; overflow: hidden; }
.ig-post.kb .ig-cap { display: none; }
.ig-post.kb .ig-post-h .s { color: rgba(0,0,0,.55) !important; }

/* chat, gate, profile: rounder and bolder */
.ig-msg .b { border-radius: 24px !important; }
.ig-msg.me .b { background: var(--bx-blue) !important; }
.ig-gate .card { border-radius: 32px; }
.ig-gate .go { background: #111 !important; color: var(--bx-lime) !important; border-radius: 18px; }
.ig-gate .langs button { border-radius: 16px; } .ig-gate .langs button.on { background: var(--bx-lime) !important; color: #111 !important; border-color: #111; }
.ig-gate .ig-logo { font-family: var(--font) !important; font-weight: 700; letter-spacing: -1.5px; font-size: 38px; }
.ig-prof-av .ring { background: var(--bx-lime) !important; border-radius: 40px; }
.ig-prof-av .face { border-radius: 34px !important; background: linear-gradient(135deg,var(--bx-blue),var(--bx-pink)) !important; }
.ig-tile { border-radius: 22px !important; }
.ig-hl .ring { border-radius: 24px; } .ig-hl .face { border-radius: 20px; }
.ig-carousel, .ig-slide { border-radius: 24px; }
.ig-viewer .box { border-radius: 32px; }
.ig-sticker.small { border-radius: 12px; }
@media (max-width: 1000px) {
  .ig-left { left: 10px !important; right: 10px !important; bottom: 10px !important; top: auto !important; height: 64px !important; border-radius: 22px; }
  .gradio-container { padding-left: 12px !important; padding-bottom: 92px !important; }
  .ig-more-menu { left: auto; right: 14px; bottom: 86px; }
  .bx-feed { grid-template-columns: 1fr; }
  .ig-media { aspect-ratio: 4 / 5 !important; }
}

/* bento fixes: rail icons always light on the black pill */
.ig-left .ig-rail a, .ig-left .ig-rail a .ig-ic, .ig-left .ig-rail a span:not(.tip):not(.ig-me-av) { color: #f5f5f5 !important; }
.ig-left .ig-rail a.on, .ig-left .ig-rail a.on .ig-ic { color: #111 !important; }
.ig-left .ig-more-menu a, .ig-left .ig-more-menu a .ig-ic, .ig-left .ig-more-menu a span { color: var(--ink) !important; }
/* hero tile keeps white inputs in both themes */
body.ig-dark .bx-hero textarea { background: #fff !important; color: #111 !important; border-color: #111 !important; }
body.ig-dark .bx-hero .ig-chip { background: #fff !important; color: #111 !important; }
body.ig-dark .bx-hero .ig-chip:hover { background: var(--bx-pink) !important; }
.ig-chip { direction: ltr !important; unicode-bidi: isolate !important; }
/* right column as bento tiles */
.ig-right .ig-profile { background: var(--bx-lav); border-radius: 28px; padding: 18px !important; }
.ig-right .ig-profile, .ig-right .ig-profile * { color: #111 !important; }
.ig-right .ig-verified { display: none !important; }
.ig-right .ig-profile .ig-av .ring { border-radius: 22px; background: #111; }
.ig-right .ig-profile .ig-av .face { border-radius: 18px; border: none; }
.ig-right .ig-side-h { margin-top: 18px; font-size: 13px !important; text-transform: uppercase; letter-spacing: 1.2px; }
.ig-right .ig-legend { background: var(--card); border-radius: 28px; padding: 16px; }

/* rail icons: make the icon's inner paths follow the link colour (Gradio's prose rule was painting them dark) */
.ig-left .ig-rail a .ig-ic, .ig-left .ig-rail a .ig-ic * { color: inherit !important; stroke: currentColor !important; }
/* side tiles: beat the transparent .pv-bare child rule */
.ig-right .pv-bare > .ig-profile { background: var(--bx-lav) !important; }
.ig-right .pv-bare > .ig-legend { background: var(--card) !important; }

/* ===== electric violet accent (replaces lime) ===== */
.ig-left .ig-rail a.on, .ig-left .ig-rail a.on .ig-ic { color: #fff !important; }
.ig-rail-logo .mk { color: #fff !important; }
.ig-rail .tip { color: #fff !important; }
.bx-hero { background: linear-gradient(135deg,#6c4cff 0%,#8a5cff 60%,#a66bff 100%) !important; }
.bx-hero, .bx-hero * { color: #fff !important; }
.bx-hero textarea { color: #111 !important; border-color: rgba(255,255,255,.0) !important; box-shadow: 0 8px 24px rgba(40,10,120,.25); }
.bx-hero .ig-chip { color: #111 !important; border-color: transparent !important; background: rgba(255,255,255,.92) !important; }
.bx-hero .ig-chip:hover { background: #fff !important; transform: translateY(-2px); }
.bx-hero .ig-btn, body.ig-dark .bx-hero .ig-btn { background: #fff !important; color: #5a3bf0 !important; }
.ig-btn, .ig-btn.grad, body.ig-dark .ig-btn:not(.bx-hero .ig-btn) { background: #6c4cff !important; color: #fff !important; }
.ig-reveal, .ig-reveal:hover, body.ig-dark .ig-reveal { background: #6c4cff !important; }
.ig-reveal .ig-ic, .ig-reveal span, body.ig-dark .ig-reveal * { color: #fff !important; }
.ig-gate .go { background: #6c4cff !important; color: #fff !important; }
.ig-gate .langs button.on { background: #6c4cff !important; color: #fff !important; border-color: #6c4cff !important; }
.bx-tiles i:nth-child(1) { color: #fff; }
.ig-prof-av .ring { background: #6c4cff !important; }

/* ===== archive passages as full posts ===== */
.bx-feed > .ig-post.kb { grid-column: 1 / -1; background: var(--card) !important; min-height: 0; display: block; }
.bx-feed > .ig-post.kb, .bx-feed > .ig-post.kb * { color: var(--ink) !important; }
.bx-feed > .ig-post.kb .ig-post-h .s, .bx-feed > .ig-post.kb .ig-post-h .s * { color: var(--ink-3) !important; }
.bx-feed > .ig-post.kb .ig-kbm, .bx-feed > .ig-post.kb .ig-kbm * { color: #fff !important; }
.bx-feed > .ig-post.kb .ig-cap .tag { color: #3d5afe !important; }
.ig-post.kb .ig-cap { display: block !important; }
.ig-kbm { position: relative; overflow: hidden; margin: 12px 14px 0; border-radius: 24px; padding: 30px; aspect-ratio: 16 / 9;
  display: flex; flex-direction: column; justify-content: flex-end; gap: 10px; }
.ig-kbm .gl { position: absolute; right: 18px; top: -10px; font-size: 170px; font-weight: 700; line-height: 1; opacity: .16; pointer-events: none; }
.ig-kbm .kt { position: relative; font-size: clamp(28px, 3.4vw, 44px); font-weight: 700; letter-spacing: -1px; line-height: 1.05; }
.ig-kbm .kx { position: relative; font-size: 17px; line-height: 1.45; opacity: .95; display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }
.ig-post.kb .ig-kb { padding: 2px 22px 18px !important; margin: 0 !important; background: transparent !important; border: none !important; }
.ig-post.kb .ig-kb .x { font-size: 15px !important; color: var(--ink-2) !important; -webkit-line-clamp: unset !important; display: block !important; }
@media (max-width: 1000px) { .ig-kbm { aspect-ratio: 4 / 5; } }

/* ===== verdict sticker never covers the claim: it slams into the card's top corner ===== */
.ig-media { aspect-ratio: auto !important; min-height: 300px; }
.ig-media .burst { inset: auto !important; top: 18px !important; right: 18px !important; left: auto !important; bottom: auto !important;
  background: none !important; display: block !important; place-items: unset !important; }
body.ig-lang-ar .ig-media .burst { right: auto !important; left: 18px !important; }
.ig-post.revealed .ig-media { padding-top: 168px !important; }
.ig-sticker.big { padding: 10px 18px !important; }
.ig-sticker.big .i { font-size: 30px !important; } .ig-sticker.big .w { font-size: 22px !important; } .ig-sticker.big .p { font-size: 14px !important; }
.ig-sticker .p { color: #333 !important; font-weight: 700 !important; }
.ig-post.popping .burst::after { display: none !important; }
@media (max-width: 1000px) { .ig-media { min-height: 360px; } .ig-post.revealed .ig-media { padding-top: 150px !important; } }

.bx-hero .ig-btn.grad, .bx-hero button.ig-btn, body.ig-dark .bx-hero .ig-btn.grad { background: #fff !important; color: #5a3bf0 !important;
  box-shadow: 0 8px 22px rgba(40,10,120,.28) !important; }
.bx-hero .ig-sub { opacity: .92 !important; }

/* More menu: dark text on the light card (light mode), light text on the dark card (dark mode) */
.ig-left .ig-rail .ig-more-menu a, .ig-left .ig-rail .ig-more-menu a span, .ig-left .ig-rail .ig-more-menu a .ig-ic,
.ig-left .ig-rail .ig-more-menu a .ig-ic * { color: var(--ink) !important; }
.ig-left .ig-rail .ig-more-menu a:hover { background: rgba(108,76,255,.10) !important; }

.ig-left .ig-rail .ig-more-menu a span:not(.tip):not(.ig-me-av), .ig-left .ig-rail .ig-more-menu a .ig-ic:not(.tip) { color: var(--ink) !important; }

/* ===== demo polish: 16:9 layout, signals, compact 4-language strip, stress grid, Arabic typography ===== */
.gradio-container { max-width: 1560px !important; }
.ig-center { max-width: 860px !important; }
.ig-right { position: sticky !important; top: 16px !important; align-self: flex-start !important; }
.ig-sigs { display: flex; flex-wrap: wrap; gap: 8px; padding: 2px 22px 10px; }
.ig-sig { font-size: 13px; font-weight: 600; padding: 5px 10px; border-radius: 10px; background: rgba(108,76,255,.10); color: var(--ink) !important; }
.ig-sig.ok { background: rgba(22,163,74,.12); } .ig-sig.bad { background: rgba(220,38,38,.12); }
.ig-sig * { color: inherit !important; }
.ig-msg .ig-sigs { padding: 2px 0 8px; }
.ig-ml-row { grid-template-columns: repeat(2, 1fr) !important; }
.ig-ml { text-align: start; }
.ig-ml .w { display: inline-block; white-space: nowrap; font-size: 12px !important; padding: 3px 9px; border-radius: 8px; margin-top: 6px;
  background: color-mix(in srgb, var(--vc) 13%, transparent); }
.ig-ml .c.na, .bx-lc .q.na { font-style: italic; opacity: .7; font-size: 12px !important; font-weight: 500 !important; }
.bx-lgrid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; padding: 12px 14px 4px; }
.bx-lc { border-radius: 22px; overflow: hidden; background: var(--card); border: 2px solid var(--line); display: flex; flex-direction: column; }
.bx-lc .hd { background: var(--lg); color: #fff !important; font-weight: 700; padding: 10px 14px; font-size: 15px; }
.bx-lc .q { font-size: 15px; font-weight: 600; line-height: 1.45; padding: 10px 14px; flex: 1; }
.bx-lc .vs { padding: 8px 14px 12px; display: grid; gap: 8px; border-top: 1px solid var(--line); }
.bx-lc .row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; font-size: 13px; }
.bx-lc .who { width: 100%; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .8px; color: var(--ink-3); }
.bx-lc .ok { color: #16a34a; font-weight: 700; font-size: 12px; } .bx-lc .flip { color: #fff !important; background: #dc2626; border-radius: 6px; padding: 1px 6px; font-weight: 700; font-size: 12px; }
.bx-lc .ref { color: var(--ink-3); font-size: 12px; font-weight: 600; } .bx-lc .cf { font-size: 12px; color: var(--ink-3); }
@media (max-width: 1280px) { .bx-lgrid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 640px) { .bx-lgrid { grid-template-columns: 1fr; } }
/* Arabic: right-to-left with room for dots and diacritics */
[dir=rtl].q, .ig-media .q[dir=rtl], .ig-kbm .kx[dir=rtl], .bx-lc .q[dir=rtl], .ig-viewer .claim .q[dir=rtl], .ig-ml .c[dir=rtl], .ig-ev-t[dir=rtl] {
  line-height: 1.8 !important; font-family: 'Noto Sans Arabic', var(--font) !important; }
.ig-media .q[dir=rtl] { letter-spacing: 0 !important; }

/* ===== cleanup: 4-view rail, header with logo + tools, Verdict Guide drawer (no right column) ===== */
.ig-center { max-width: 900px !important; margin: 0 auto !important; width: 900px !important; flex: 0 1 900px !important; }
.ig-card .form:has(.ig-radio), .ig-radio, .ig-radio > div, .ig-radio fieldset { background: transparent !important; border: none !important; box-shadow: none !important; }
.ig-rail-logo { background: none !important; }
.ig-rail-logo .pv-mark { display: block; filter: drop-shadow(0 6px 14px rgba(193,53,132,.35)); }
.ig-left .ig-rail .ig-rail-bottom a.pv-guide-open { cursor: pointer; }

.pv-header { position: sticky; top: 0; z-index: 60; display: flex; align-items: center; gap: 14px; padding: 16px 2px 12px;
  background: linear-gradient(var(--bg) 75%, transparent); }
.pv-brand { display: flex; align-items: center; gap: 12px; cursor: pointer; text-decoration: none !important; }
.pv-brand .wm b { display: block; font-size: 22px; font-weight: 700; letter-spacing: -.035em; line-height: 1.1;
  background: linear-gradient(120deg,#6c4cff,#c13584 60%,#fd7e14); -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; }
.pv-brand .wm span { display: block; font-size: 12.5px; font-weight: 500; color: var(--ink-3) !important; letter-spacing: .01em; }
.pv-tools { margin-left: auto; display: flex; align-items: center; gap: 8px; }
.pv-langs { display: flex; background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 3px; gap: 2px; }
.pv-langs button { font: inherit; font-size: 13px; font-weight: 700; min-width: 34px; padding: 6px 8px; border: none; border-radius: 9px;
  background: none; color: var(--ink-3); cursor: pointer; }
.pv-langs button.on { background: linear-gradient(120deg,#6c4cff,#c13584); color: #fff !important; }
.pv-icon-btn, .pv-guide-btn { font: inherit; display: inline-flex; align-items: center; gap: 8px; height: 40px; border-radius: 12px; cursor: pointer;
  background: var(--card); border: 1px solid var(--line); color: var(--ink) !important; }
.pv-icon-btn { width: 40px; justify-content: center; padding: 0; }
.pv-guide-btn { padding: 0 14px; font-size: 14px; font-weight: 600; }
.pv-icon-btn:hover, .pv-guide-btn:hover { border-color: #c13584; color: #c13584 !important; }
.pv-icon-btn .ig-ic, .pv-guide-btn .ig-ic { width: 18px; height: 18px; }
.pv-icon-btn .s, body.ig-dark .pv-icon-btn .m { display: none; }
body.ig-dark .pv-icon-btn .s { display: block; }

.pv-backdrop { position: fixed; inset: 0; background: rgba(10,10,14,.42); opacity: 0; pointer-events: none; transition: opacity .25s ease; z-index: 190; }
.pv-drawer { position: fixed; top: 0; right: 0; bottom: 0; width: min(420px, 92vw); background: var(--card); color: var(--ink);
  border-left: 4px solid transparent; border-image: linear-gradient(180deg,#6c4cff,#c13584,#fd7e14) 1;
  box-shadow: -18px 0 40px rgba(0,0,0,.18); transform: translateX(105%); transition: transform .34s cubic-bezier(.22,1,.36,1);
  z-index: 200; padding: 22px; overflow-y: auto; }
body.pv-guide-shown .pv-backdrop { opacity: 1; pointer-events: auto; }
body.pv-guide-shown .pv-drawer { transform: none; }
.pv-drawer .g-head { display: flex; align-items: center; justify-content: space-between; }
.pv-drawer .g-head b { font-size: 22px; font-weight: 800; letter-spacing: -.02em; background: linear-gradient(120deg,#6c4cff,#c13584 60%,#fd7e14);
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }
.pv-drawer .g-x { width: 38px; height: 38px; border-radius: 12px; border: 1px solid var(--line); background: var(--bg); color: var(--ink);
  display: grid; place-items: center; cursor: pointer; }
.pv-drawer .g-x:hover { color: #c13584; border-color: #c13584; }
.pv-drawer .g-x .ig-ic { width: 18px; height: 18px; }
.pv-drawer .g-sub { font-size: 14px; color: var(--ink-3); line-height: 1.55; margin: 10px 0 16px; }
.pv-drawer .g-list { display: grid; gap: 10px; }
.pv-drawer .g-row { display: grid; grid-template-columns: 150px 1fr; gap: 12px; align-items: center; padding: 12px; border: 1px solid var(--line);
  border-radius: 16px; background: var(--bg); }
.pv-drawer .g-row .ig-sticker.small { width: 100%; justify-content: center; white-space: nowrap; box-sizing: border-box; padding: 5px 8px !important;
  margin: 0 !important; }
.pv-drawer .g-row .ig-sticker.small .w { font-size: 11.5px !important; letter-spacing: .3px; }
.pv-drawer .g-row .ig-sticker.small .p { display: none !important; }
.pv-drawer .g-row b { display: block; font-size: 14.5px; color: var(--ink); }
.pv-drawer .g-row span:not(.ig-sticker):not(.i):not(.w):not(.p) { font-size: 13.5px; color: var(--ink-3); line-height: 1.45; }
.pv-drawer .g-metrics { margin-top: 16px; padding: 14px; border-radius: 16px; border: 1px solid var(--line); background: var(--bg); }
.pv-drawer .g-metrics b { display: block; font-size: 13.5px; color: var(--ink); margin-bottom: 6px; }
.pv-drawer .g-metrics p { font-size: 12.8px; color: var(--ink-3); line-height: 1.5; margin: 0; }
body.ig-lang-ar .pv-drawer { direction: rtl; text-align: right; }
/* text boxes: only the inner field draws its rounded shape (no grey square Gradio corners behind it) */
.ig-composer, .ig-input, .ig-chat-in { background: transparent !important; border: none !important; box-shadow: none !important; }
.ig-composer *:not(textarea):not(input), .ig-input *:not(textarea):not(input), .ig-chat-in *:not(textarea):not(input) {
  background: transparent !important; border-color: transparent !important; box-shadow: none !important; }
.form:has(> .ig-composer), .form:has(> .ig-input), .form:has(> .ig-chat-in) { background: transparent !important; border: none !important;
  box-shadow: none !important; }
.ig-chat-in textarea { white-space: nowrap !important; overflow: hidden !important; text-overflow: ellipsis; }

/* Saved tab */
.ig-rail a { position: relative; }
.pv-saved-count { position: absolute; top: 4px; right: 4px; min-width: 17px; height: 17px; padding: 0 4px; border-radius: 9px; font-style: normal;
  font-size: 10.5px; font-weight: 800; line-height: 17px; text-align: center; color: #fff !important; background: linear-gradient(120deg,#c13584,#fd7e14);
  display: none; pointer-events: none; }
.pv-saved-count.show { display: block; }
.pv-saved-h { background: var(--card); border: 1px solid var(--line); border-radius: 28px; padding: 22px 24px; margin-bottom: 16px; }
.pv-saved-h .ig-sub { margin: 4px 0 0 !important; } .pv-saved-h .ig-sub b { color: #c13584; }
.pv-saved-empty { display: grid; justify-items: center; text-align: center; gap: 8px; padding: 56px 20px; border: 2px dashed var(--line);
  border-radius: 28px; color: var(--ink-3); }
.pv-saved-empty .ig-ic { width: 52px; height: 52px; padding: 12px; border: 2px solid var(--ink); border-radius: 50%; color: var(--ink); }
.pv-saved-empty b { font-size: 20px; color: var(--ink); } .pv-saved-empty span { font-size: 14.5px; max-width: 420px; }
.ig-act.save.on .ig-ic { fill: currentColor; }
.pv-saved-feed .ig-post { opacity: 1 !important; display: block !important; }

/* beat the older global button styles (light grey fill) in both themes */
.pv-header .pv-langs button { background: transparent !important; color: var(--ink-3) !important; box-shadow: none !important; }
.pv-header .pv-langs button.on { background: linear-gradient(120deg,#6c4cff,#c13584) !important; color: #fff !important; }
.pv-header .pv-icon-btn, .pv-header .pv-guide-btn, .pv-drawer .g-x { background: var(--card) !important; color: var(--ink) !important;
  border: 1px solid var(--line) !important; box-shadow: none !important; }
.pv-header .pv-icon-btn *, .pv-header .pv-guide-btn *, .pv-drawer .g-x * { color: inherit !important; }
.pv-header .pv-icon-btn:hover, .pv-header .pv-guide-btn:hover, .pv-drawer .g-x:hover { border-color: #c13584 !important; color: #c13584 !important; }
.pv-header .pv-langs { background: var(--card) !important; }
@media (max-width: 760px) { .pv-brand .wm span, .pv-guide-btn span { display: none; } .pv-guide-btn { width: 40px; padding: 0; justify-content: center; } }

/* =====================================================================
   PHONES + TABLETS (≤1000px): full-width column, Instagram-style bottom tab bar
   ===================================================================== */
@media (max-width: 1000px) {
  html, body { overflow-x: hidden !important; }
  .gradio-container { padding: 0 12px 96px 12px !important; max-width: 100vw !important; }
  .ig-shell { display: block !important; }
  .ig-center { width: 100% !important; max-width: 100% !important; flex: 1 1 auto !important; margin: 0 !important; min-width: 0 !important; }
  .ig-center > *, .ig-view, .ig-view > *, .ig-card, .bx-feed, .ig-post { max-width: 100% !important; min-width: 0 !important; box-sizing: border-box !important; }

  /* bottom tab bar: 5 tabs in one row (Verdict Guide lives in the header on phones) */
  .ig-left { position: fixed !important; left: 10px !important; right: 10px !important; bottom: 10px !important; top: auto !important;
    width: auto !important; min-width: 0 !important; max-width: none !important; height: 64px !important; border-radius: 22px !important;
    z-index: 120 !important; padding: 0 !important; }
  .ig-left > *, .ig-left .pv-bare, .ig-left .pv-bare > div { height: 100% !important; }
  .ig-left .ig-rail { display: flex !important; flex-direction: row !important; align-items: center !important; height: 64px !important;
    padding: 0 8px !important; gap: 0 !important; }
  .ig-left .ig-rail-logo, .ig-left .ig-rail-bottom, .ig-left .ig-rail .tip { display: none !important; }
  .ig-left .ig-rail-main { display: flex !important; flex-direction: row !important; flex: 1 !important; justify-content: space-around !important;
    align-items: center !important; margin: 0 !important; gap: 0 !important; height: 64px !important; }
  .ig-left .ig-rail-main a { width: 48px !important; height: 48px !important; margin: 0 !important; display: grid !important; place-items: center !important; }
  .ig-left .ig-rail-main a .ig-ic { width: 24px !important; height: 24px !important; }

  /* header: logo + name on the left, compact tools on the right */
  .pv-header { gap: 8px; padding: 10px 0 8px; }
  .pv-brand { gap: 8px; min-width: 0; } .pv-brand .pv-mark { width: 32px; height: 32px; }
  .pv-brand .wm b { font-size: 18px; } .pv-brand .wm span { display: none; }
  .pv-tools { gap: 6px; }
  .pv-header .pv-langs { padding: 2px; } .pv-header .pv-langs button { min-width: 28px; padding: 5px 5px; font-size: 12px; }
  .pv-header .pv-icon-btn, .pv-header .pv-guide-btn { width: 36px !important; height: 36px !important; padding: 0 !important; justify-content: center; }
  .pv-header .pv-guide-btn span { display: none; }

  /* stories, hero, chips */
  .ig-stories { gap: 12px !important; padding: 4px 0 8px !important; }
  .ig-story { min-width: 70px !important; width: 70px !important; }
  .ig-story .ig-av, .ig-story .ig-av.lg { width: 66px !important; height: 66px !important; }
  .ig-story .lbl { max-width: 70px !important; font-size: 11.5px !important; }
  .bx-hero { padding: 18px !important; border-radius: 26px !important; }
  .ig-h1 { font-size: 34px !important; line-height: 1.1 !important; }
  .ig-sub { font-size: 14.5px !important; }
  .ig-chips { display: grid !important; grid-template-columns: 1fr 1fr !important; gap: 8px !important; }
  .ig-chips > button, .ig-chip { width: 100% !important; min-width: 0 !important; font-size: 13px !important; padding: 8px 10px !important; white-space: normal !important; }

  /* posts */
  .ig-media { min-height: 300px !important; padding: 20px !important; }
  .ig-media .q { font-size: 21px !important; line-height: 1.35 !important; }
  .ig-post.revealed .ig-media { padding-top: 132px !important; }
  .ig-sticker.big { padding: 8px 14px !important; } .ig-sticker.big .i { font-size: 24px !important; }
  .ig-sticker.big .w { font-size: 18px !important; } .ig-sticker.big .p { font-size: 12px !important; }
  .ig-media .burst { top: 12px !important; right: 12px !important; }
  body.ig-lang-ar .ig-media .burst { left: 12px !important; right: auto !important; }
  .ig-cap, .ig-meter, .ig-sigs, .ig-ml-row, .ig-comments { padding-left: 14px !important; padding-right: 14px !important; }
  .ig-ml-row { grid-template-columns: 1fr !important; }
  .ig-actions { padding: 8px 10px !important; }

  /* messages, stress test, translate */
  .ig-chat-scroll { height: 46vh !important; }
  #ig-view-chat .ig-chips { display: flex !important; flex-wrap: nowrap !important; overflow-x: auto !important; scrollbar-width: none; padding-bottom: 4px; }
  #ig-view-chat .ig-chips::-webkit-scrollbar { display: none; }
  #ig-view-chat .ig-chips > button { flex: 0 0 auto !important; width: auto !important; white-space: nowrap !important; }
  .ig-msg .b, .ig-msg > div:last-child { max-width: 86% !important; }
  .bx-lgrid { grid-template-columns: 1fr !important; padding: 10px !important; }
  .ig-radio .wrap { flex-wrap: wrap !important; gap: 6px !important; }
  .pv-drawer { width: 100vw !important; padding: 18px !important; }
  .pv-drawer .g-row { grid-template-columns: 1fr !important; gap: 8px !important; }
  .pv-drawer .g-row .ig-sticker.small { width: auto !important; justify-self: start; }
}
@media (max-width: 380px) { .pv-brand .wm { display: none; } }
"""


def _supported_kwargs(fn: Any, **kwargs: Any) -> dict[str, Any]:
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    return {k: v for k, v in kwargs.items() if k in params}


def build_gradio_app(engine: Any) -> Any:
    import gradio as gr

    corpus = getattr(engine, "corpus_df", None)
    source_map: dict[str, str] = {}
    if corpus is not None and "source" in getattr(corpus, "columns", []):
        source_map = dict(zip(corpus["doc_id"].astype(str), corpus["source"].astype(str)))

    ver_tag = str(getattr(engine, "verifier_version", "v1")).upper()
    model_badge = str(getattr(engine, "model_badge", ver_tag))
    cache, kb = _real_sources(engine)
    stories = _stories_payload(cache, source_map)

    # feed: cached pipeline verdicts interleaved with ALL evidence-archive passages (rotating languages, varied topics);
    # the first few are shown, the rest load as you scroll (infinite feed like Instagram)
    by_lang: dict[str, list[dict[str, Any]]] = {lang: [] for lang in LANGS}
    for p in kb:
        by_lang.setdefault(str(p.get("lang", "en")), []).append(p)
    for lang in by_lang:
        by_lang[lang].sort(key=lambda x: str(x.get("topic", "")))
        half = len(by_lang[lang]) // 2   # offset each language so neighbouring posts are about different topics
        by_lang[lang] = by_lang[lang][half:] + by_lang[lang][:half] if lang in ("hi", "ru") else by_lang[lang]
    picked = []
    for k in range(max((len(v) for v in by_lang.values()), default=0)):
        for lang in LANGS:
            if k < len(by_lang.get(lang, [])):
                picked.append(by_lang[lang][k])
    cached_posts = [_post_html(r, source_map, kind="cache", pid=f"c{i}") for i, r in enumerate((cache.get("tab1") or {}).values())
                    if isinstance(r, dict) and r.get("verdict")]
    # the pipeline's cached 4-language test runs are real results too: show them as carousel posts in the feed
    stress_posts = [_render_stress_html(v) for v in (cache.get("tab2") or {}).values() if isinstance(v, dict) and v.get("rows")]
    kb_posts = [_kb_post_html(p) for p in picked]
    pools, cursor, feed_items = {"v": cached_posts, "s": stress_posts, "k": kb_posts}, {"v": 0, "s": 0, "k": 0}, []
    while any(cursor[t] < len(pools[t]) for t in pools):
        for t in ("v", "k", "s", "k"):
            if cursor[t] < len(pools[t]):
                feed_items.append(pools[t][cursor[t]])
                cursor[t] += 1
    first = 8
    base_feed_html = (
        "<div class='bx-feed'>" + "".join(feed_items[:first])
        + "".join(x.replace("<article class='ig-post", "<article class='ig-post ig-pending", 1) for x in feed_items[first:])
        + "</div><div class='ig-sentinel'><span class='ig-spin'></span></div>"
        + f"<div class='ig-caught'>{_icon('check')}<b>You're all caught up</b>"
          "<span>You've seen all the posts from the pipeline and the evidence archive.</span></div>"
    )

    def _translations(res: dict[str, Any]) -> dict[str, str] | None:
        src = res["detected_lang"]
        try:
            return {lang: engine.translate_claim(res["claim"], src, lang) for lang in LANGS}
        except Exception as exc:  # translation must never break the verdict
            print(f"[WARN] all-language panel skipped: {exc}")
            return None

    def run_check(claim_text: str, threshold: float, min_ev_score: float, posts: list[str]) -> tuple[str, list[str], str]:
        posts = list(posts or [])
        if normalize_text(claim_text):
            res = engine.fact_check(claim_text, threshold=threshold, min_evidence_score=min_ev_score)
            posts.insert(0, _post_html(res, source_map, kind="mine", translations=_translations(res), pid=f"m{len(posts)}"))
        return (f"<div class='bx-feed bx-mine'>{''.join(posts)}</div>" if posts else ""), posts, ""

    def run_chat(text: str, threshold: float, min_ev_score: float, log: list[str]) -> tuple[str, list[str], str]:
        log = list(log or [])
        if normalize_text(text):
            res = engine.fact_check(text, threshold=threshold, min_evidence_score=min_ev_score)
            log += [_chat_user_html(text), _chat_bot_html(res, source_map, _translations(res))]
        return f"<div class='ig-chat-scroll'>{CHAT_WELCOME_HTML}{''.join(log)}</div>", log, ""

    def run_stress(claim: str, threshold: float, min_ev_score: float) -> str:
        if not normalize_text(claim):
            return ""
        return _render_stress_html(engine.stress_test_4lang(claim, threshold=threshold, min_evidence_score=min_ev_score))

    def run_translate(text: str, src: str, tgt: str) -> tuple[str, str]:
        if not normalize_text(text):
            return "", ""
        res = engine.translate(text, src_lang=src, tgt_lang=tgt)
        return _render_translation_html(res), res["translation"]

    def _go_js(view: str) -> str:
        return f"() => {{ if (window.igView) window.igView('{view}'); }}"

    # slim icon rail fixed to the left edge (bottom tab bar on phones); labels appear on hover
    nav = (
        "<nav class='ig-rail' aria-label='Main'>"
        f"<a class='ig-rail-logo' data-view='home' aria-label='PolyVerity'>{_logo_mark(38)}<span class='tip'>PolyVerity</span></a>"
        "<div class='ig-rail-main'>"
        f"<a data-view='home' class='on' aria-label='Home'>{_icon('home')}<span class='tip'>Home</span></a>"
        f"<a data-view='chat' aria-label='Messages'>{_icon('share')}<span class='tip'>Messages</span></a>"
        f"<a data-view='world' aria-label='4-Language Stress Test'>{_icon('globe')}<span class='tip'>4-Language Stress Test</span></a>"
        f"<a data-view='translate' aria-label='Translate'>{_icon('translate')}<span class='tip'>Translate</span></a>"
        f"<a data-view='saved' aria-label='Saved'>{_icon('save')}<i class='pv-saved-count'></i><span class='tip'>Saved</span></a>"
        "</div>"
        f"<div class='ig-rail-bottom'><a class='pv-guide-open' aria-label='Verdict Guide'>{_icon('guide')}<span class='tip'>Verdict Guide</span></a></div>"
        "</nav>"
    )
    tau = float(getattr(engine, "default_threshold", 0.0))
    guide_items = (
        ("Supports", "The retrieved evidence entails the claim."),
        ("Refutes", "The retrieved evidence contradicts the claim."),
        ("Not Enough Info", "Related evidence, but it neither confirms nor contradicts."),
        (ABSTAIN_LABEL, f"Calibrated confidence is below the {tau:.0%} threshold, so no firm verdict."),
        (NO_EVIDENCE_LABEL, f"No evidence passes the {MIN_EVIDENCE_SIMILARITY:.2f} relevance gate, so PolyVerity does not guess."),
    )
    guide_rows = "".join(f"<div class='g-row'>{_sticker(k, 'small')}<div><b>{VERDICT_PLAIN[k]}</b><span>{d}</span></div></div>"
                         for k, d in guide_items)
    v4_stat_line = "77.36% Acc · 90.38% XNLI R@8 · 0.0414 ECE · 65.81% 4-Lang Cons."
    try:
        res_dir = Path((getattr(engine, "paths", None) or {}).get("results_dir") or (Path(__file__).resolve().parent / "results"))
        v4_p = res_dir / "v4_improvement_progression.csv"
        v4_r = res_dir / "v4_reranker_metrics.csv"
        if v4_p.exists():
            df_p = pd.read_csv(v4_p)
            clean_rows = df_p[~df_p["stage"].astype(str).str.startswith("Diag:")]
            if len(clean_rows):
                best_r = clean_rows.iloc[-1]
                r8_str = "90.38%"
                if v4_r.exists():
                    df_r = pd.read_csv(v4_r)
                    m_r = df_r[(df_r["dataset"] == "XNLI") & (df_r["lang"] == "ALL") & df_r["retriever"].astype(str).str.contains("V4")]
                    if len(m_r):
                        r8_str = f"{float(m_r.iloc[-1]['recall@8']) * 100:.2f}%"
                v4_stat_line = (
                    f"{float(best_r['all_acc']) * 100:.2f}% Acc · {r8_str} XNLI R@8 · "
                    f"{float(best_r['ece_15bin']):.4f} ECE · {float(best_r['consistency_4lang']) * 100:.2f}% 4-Lang Cons."
                )
    except Exception:
        pass
    guide_metrics = (
        f"<div class='g-metrics'><b>Active Engine · {html.escape(model_badge)}</b>"
        f"<p>{html.escape(v4_stat_line)}<br>Error isolation: BGE-M3-V4 searches across scripts without translating; NLLB-200 runs post-verdict only.</p></div>"
    )
    guide = (
        "<div class='pv-backdrop pv-guide-close'></div>"
        "<aside class='pv-drawer' aria-label='Verdict Guide'>"
        f"<div class='g-head'><b>Verdict Guide</b><button class='g-x pv-guide-close' aria-label='Close'>{_icon('close')}</button></div>"
        "<p class='g-sub'>Green and red are the only two opposing verdicts. The grey states mean PolyVerity is being careful "
        f"instead of guessing.</p><div class='g-list'>{guide_rows}</div>{guide_metrics}</aside>"
    )
    header = (
        f"<header class='pv-header'><a class='pv-brand' data-view='home'>{_logo_mark(40)}<div class='wm'><b>PolyVerity</b>"
        f"<span>Cross-Lingual Verification · {html.escape(model_badge)}</span></div></a>"
        "<div class='pv-tools'>"
        "<div class='pv-langs' role='group' aria-label='Interface language'>"
        "<button data-ui-lang='en'>EN</button><button data-ui-lang='hi'>हि</button>"
        "<button data-ui-lang='ar'>ع</button><button data-ui-lang='ru'>RU</button></div>"
        f"<button class='pv-icon-btn ig-theme' aria-label='Dark mode' title='Dark mode'>{_icon('moon', 'm')}{_icon('sun', 's')}</button>"
        f"<button class='pv-guide-btn pv-guide-open'>{_icon('guide')}<span>Verdict Guide</span></button>"
        "</div></header>"
    )
    examples = [
        CURATED_DEMO_CLAIMS[0],
        CURATED_DEMO_CLAIMS[1],
        CURATED_DEMO_CLAIMS[2],
        CURATED_DEMO_CLAIMS[3],
        CURATED_DEMO_CLAIMS[5],
    ]

    app_js = UI_APP_JS.replace("__I18N__", json.dumps(_i18n_map(), ensure_ascii=False))
    blocks_kwargs = _supported_kwargs(gr.Blocks.__init__, title="PolyVerity — Is it true?", head=UI_FONTS_HEAD, js=app_js)
    with gr.Blocks(**blocks_kwargs) as demo:
        # CSS is injected through an HTML block so it works the same on Gradio 5 and 6.
        gr.HTML(f"<style>{UI_CSS}</style>{guide}", elem_classes=["pv-bare"])
        posts_state, chat_state = gr.State([]), gr.State([])
        # the model's calibrated defaults (no settings panel shown to visitors)
        thresh_slider = gr.State(float(engine.default_threshold))
        min_ev_slider = gr.State(float(MIN_EVIDENCE_SIMILARITY))
        with gr.Row(elem_classes=["ig-shell"]):
            with gr.Column(elem_classes=["ig-left"], scale=0, min_width=76):
                gr.HTML(nav, elem_classes=["pv-bare"])

            with gr.Column(elem_classes=["ig-center"], scale=1, min_width=0):
                gr.HTML(header, elem_classes=["pv-bare"])
                # ---------------- Home: stories + composer + feed ----------------
                with gr.Column(elem_id="ig-view-home", elem_classes=["ig-view", "active"]):
                    gr.HTML(_stories_bar_html(stories), elem_classes=["pv-bare"])
                    with gr.Column(elem_classes=["ig-card", "bx-hero"]):
                        gr.HTML("<div class='ig-h1'>Is it true?</div><p class='ig-sub'>Check any claim in English, हिन्दी, العربية "
                                "or Русский. Your check appears as a new post.</p>", elem_classes=["pv-bare"])
                        claim_box = gr.Textbox(lines=2, show_label=False, label="Claim", elem_classes=["ig-composer"],
                                               placeholder="Paste a claim or a forwarded message…")
                        check_btn = gr.Button("Check claim", elem_id="ig-check-btn", elem_classes=["ig-btn", "grad"])
                        with gr.Row(elem_classes=["ig-chips"]):
                            quick = [(gr.Button(c["pill"], elem_classes=["ig-chip"], size="sm"), c) for c in examples]
                    user_feed = gr.HTML(elem_classes=["pv-bare"])
                    gr.HTML(base_feed_html, elem_classes=["pv-bare"])

                # ---------------- Saved: bookmarked posts (kept in this browser) ----------------
                with gr.Column(elem_id="ig-view-saved", elem_classes=["ig-view"]):
                    gr.HTML("<div id='pv-saved-root'></div>", elem_classes=["pv-bare"])

                # ---------------- Messages: chat with PolyVerity ----------------
                with gr.Column(elem_id="ig-view-chat", elem_classes=["ig-view", "ig-card"]):
                    gr.HTML(f"<div class='ig-chat-head'>{_avatar('en', 'sm')}<b>polyverity</b>{_verified()}<span>● online</span></div>",
                            elem_classes=["pv-bare"])
                    chat_log = gr.HTML(f"<div class='ig-chat-scroll'>{CHAT_WELCOME_HTML}</div>", elem_id="ig-chat-log", elem_classes=["pv-bare"])
                    with gr.Row(elem_classes=["ig-chips"]):
                        chat_quick = [(gr.Button(c["pill"], elem_classes=["ig-chip"], size="sm"), c) for c in examples]
                    with gr.Row():
                        chat_in = gr.Textbox(lines=1, show_label=False, label="Message", scale=5, elem_classes=["ig-chat-in"],
                                             placeholder="Message… (paste a forward)")
                        chat_send = gr.Button("Send", elem_classes=["ig-btn"], scale=1, min_width=90)

                # ---------------- 4 Languages: stress test ----------------
                with gr.Column(elem_id="ig-view-world", elem_classes=["ig-view"]):
                    with gr.Column(elem_classes=["ig-card"]):
                        gr.HTML("<div class='ig-h1'>Same claim, 4 languages</div><p class='ig-sub'>Type a claim in any of the 4 languages. "
                                "It is translated into the other three and each version is checked separately.</p>",
                                elem_classes=["pv-bare"])
                        seed_box = gr.Textbox(lines=2, show_label=False, label="Claim", elem_classes=["ig-input"],
                                              value=CURATED_DEMO_CLAIMS[3]["en_seed"])
                        stress_btn = gr.Button("Run the 4-language test", elem_classes=["ig-btn", "grad"])
                    stress_out = gr.HTML(elem_classes=["pv-bare"])

                # ---------------- Translate ----------------
                with gr.Column(elem_id="ig-view-translate", elem_classes=["ig-view"]):
                    lang_choices = [("English", "en"), ("हिन्दी", "hi"), ("العربية", "ar"), ("Русский", "ru")]
                    with gr.Column(elem_classes=["ig-card"]):
                        gr.HTML("<div class='ig-h1'>Translate</div><p class='ig-sub'>NLLB-200 translation between the 4 languages.</p>",
                                elem_classes=["pv-bare"])
                        tr_in = gr.Textbox(lines=3, show_label=False, label="Text", elem_classes=["ig-input"],
                                           placeholder="Type or paste text…")
                        gr.HTML("<div class='ig-side-h'>From</div>", elem_classes=["pv-bare"])
                        tr_from = gr.Radio(choices=[("Detect", "auto")] + lang_choices, value="auto", show_label=False, label="From", elem_classes=["ig-radio"])
                        gr.HTML("<div class='ig-side-h'>Into</div>", elem_classes=["pv-bare"])
                        tr_to = gr.Radio(choices=lang_choices, value="en", show_label=False, label="Into", elem_classes=["ig-radio"])
                        tr_btn = gr.Button("Translate", elem_classes=["ig-btn"])
                    tr_out = gr.HTML(elem_classes=["pv-bare"])
                    tr_state = gr.State("")
                    tr_check_btn = gr.Button("Fact-check this translation", elem_classes=["ig-btn", "grad"])

        # -------------------------------- wiring --------------------------------
        check_btn.click(run_check, [claim_box, thresh_slider, min_ev_slider, posts_state], [user_feed, posts_state, claim_box])
        claim_box.submit(run_check, [claim_box, thresh_slider, min_ev_slider, posts_state], [user_feed, posts_state, claim_box])
        for btn, item in quick:
            btn.click(lambda t, m, p, c=item["claim"]: run_check(c, t, m, p), [thresh_slider, min_ev_slider, posts_state],
                      [user_feed, posts_state, claim_box])
        chat_send.click(run_chat, [chat_in, thresh_slider, min_ev_slider, chat_state], [chat_log, chat_state, chat_in])
        chat_in.submit(run_chat, [chat_in, thresh_slider, min_ev_slider, chat_state], [chat_log, chat_state, chat_in])
        for btn, item in chat_quick:
            btn.click(lambda t, m, lg, c=item["claim"]: run_chat(c, t, m, lg), [thresh_slider, min_ev_slider, chat_state],
                      [chat_log, chat_state, chat_in])
        stress_btn.click(run_stress, [seed_box, thresh_slider, min_ev_slider], [stress_out])
        seed_box.submit(run_stress, [seed_box, thresh_slider, min_ev_slider], [stress_out])
        tr_btn.click(run_translate, [tr_in, tr_from, tr_to], [tr_out, tr_state])
        tr_in.submit(run_translate, [tr_in, tr_from, tr_to], [tr_out, tr_state])
        tr_check_btn.click(
            run_check,
            [tr_state, thresh_slider, min_ev_slider, posts_state],
            [user_feed, posts_state, claim_box],
        ).then(fn=None, js=_go_js("home"))

    # Gradio 6 moved head/js from Blocks() to launch(). Wrap launch() so the app scripts and fonts are always injected,
    # including when the notebook calls a plain `app.launch(share=True)`.
    launch_extra = _supported_kwargs(
        gr.Blocks.launch,
        **{k: v for k, v in {"head": UI_FONTS_HEAD, "js": app_js}.items() if k not in blocks_kwargs},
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
    parser.add_argument("--require-v4", action="store_true", help="Fail immediately if V4 artifacts are missing")
    args = parser.parse_args()

    if args.stub:
        engine: Any = StubPolyVerityEngine()
    else:
        mount_drive_if_colab()
        paths = ensure_dirs()
        engine = LivePolyVerityEngine(paths=paths, use_cache=not args.build_cache, require_v4=args.require_v4)
        _t1 = engine.demo_cache.get("tab1", {})
        _stale_cache = len(_t1) < len(CURATED_DEMO_CLAIMS) or any(
            v.get("verifier_version") != engine.verifier_version for v in _t1.values()
        )
        if args.build_cache or engine.kb_updated or not paths["demo_cache"].exists() or _stale_cache:
            engine.build_demo_cache()
            engine.use_cache = True

    if args.self_test:
        run_self_test(engine)
        return

    app = build_gradio_app(engine)
    app.launch(share=args.share)


if __name__ == "__main__":
    main()
