"""04_evaluate_and_stress_test.py — 5-system evaluation, isolated Translate-Test, ECE, consistency & failures."""

from __future__ import annotations

import argparse
import importlib
import json
import pickle
import re
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config as _pv_config

if not hasattr(_pv_config, "FastBM25Scorer"):
    importlib.reload(_pv_config)

from config import (
    ECE_NUM_BINS,
    LABEL_ID2STR,
    LANGS,
    MAX_BGE_LEN,
    MAX_VERIFIER_LEN,
    NLLBTranslator,
    SEED,
    TRANSLATE_TEST_CAP_PER_LANG,
    BGE_MODEL_NAME,
    FastBM25Scorer,
    assert_gpu_available,
    compute_ece,
    ensure_dirs,
    exists_or_build,
    free_gpu,
    get_torch_dtype,
    load_json,
    mount_drive_if_colab,
    normalize_text,
    set_seed,
    softmax_np,
    tokenize_claim_evidence,
)


def _unicode_tokens(text: str) -> list[str]:
    return re.findall(r"\w+", normalize_text(text).lower(), flags=re.UNICODE)


def _predict_verifier_logits(
    model: Any,
    tokenizer: Any,
    claims: list[str],
    evidences: list[str],
    device: str,
    batch_size: int = 32,
) -> np.ndarray:
    """Run batched (claim, evidence) inference returning raw logits."""
    all_logits: list[np.ndarray] = []
    model.eval()
    for start in range(0, len(claims), batch_size):
        c_batch = claims[start : start + batch_size]
        e_batch = evidences[start : start + batch_size]
        enc = tokenize_claim_evidence(
            tokenizer,
            c_batch,
            e_batch,
            max_length=MAX_VERIFIER_LEN,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            out = model(**enc)
            all_logits.append(out.logits.float().cpu().numpy())
    return np.vstack(all_logits) if all_logits else np.zeros((0, 3), dtype=np.float32)


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "n": int(len(y_true)),
    }


def _select_matched_test_subset(
    xnli_test: pd.DataFrame,
    xf_test: pd.DataFrame,
    cap_per_lang: int = TRANSLATE_TEST_CAP_PER_LANG,
) -> pd.DataFrame:
    """Select aligned XNLI test group_ids (up to cap_per_lang) + up to cap_per_lang per lang for X-FACT."""
    en_groups = xnli_test[xnli_test["lang"] == "en"]["group_id"].unique()[:cap_per_lang]
    xnli_cap = xnli_test[xnli_test["group_id"].isin(en_groups)].copy()

    xf_parts = []
    for lang in LANGS:
        sub = xf_test[xf_test["lang"] == lang]
        if len(sub) > 0:
            xf_parts.append(sub.iloc[:cap_per_lang])
    xf_cap = pd.concat(xf_parts, ignore_index=True) if xf_parts else xf_test.iloc[0:0].copy()
    return pd.concat([xnli_cap, xf_cap], ignore_index=True)


# ---------------------------------------------------------------------------
# Plot Helpers: 3x3 Confusion Matrices, Reliability Diagrams & Consistency
# ---------------------------------------------------------------------------
def plot_confusion_matrices(
    preds_by_system: dict[str, tuple[np.ndarray, np.ndarray]],
    title_prefix: str,
    out_path: Path,
) -> None:
    labels_txt = [LABEL_ID2STR[i] for i in range(3)]
    n_sys = len(preds_by_system)
    fig, axes = plt.subplots(1, n_sys, figsize=(4.3 * n_sys, 4.0), dpi=300)
    if n_sys == 1:
        axes = [axes]

    for ax, (sys_name, (y_true, y_pred)) in zip(axes, preds_by_system.items()):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2], normalize="true")
        sns.heatmap(
            cm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            xticklabels=labels_txt,
            yticklabels=labels_txt,
            cbar=False,
            ax=ax,
        )
        ax.set_title(f"{sys_name} ({title_prefix})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_reliability_diagram(
    bins_before: list[dict[str, float]],
    bins_after: list[dict[str, float]],
    ece_before: float,
    ece_after: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
    for ax, bins, title, ece_val in [
        (axes[0], bins_before, f"Before Temp Scaling (ECE = {ece_before:.4f})", ece_before),
        (axes[1], bins_after, f"After Temp Scaling (ECE = {ece_after:.4f})", ece_after),
    ]:
        centers = [(b["bin_low"] + b["bin_high"]) / 2.0 for b in bins]
        accs = [b["avg_accuracy"] for b in bins]
        counts = [b["count"] for b in bins]
        width = 1.0 / max(len(bins), 1)
        ax.bar(centers, accs, width=width * 0.9, alpha=0.8, color="#2E86C1", edgecolor="#1B4F72", label="Accuracy")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Confidence Bin")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def compute_consistency_audit(
    xnli_df: pd.DataFrame,
    preds_map: dict[str, np.ndarray],
    results_dir: Path,
) -> pd.DataFrame:
    """Compute 4-Language Cross-Lingual Consistency Score & pairwise agreement heatmaps."""
    summary_rows: list[dict[str, Any]] = []
    pairwise_mats: dict[str, pd.DataFrame] = {}

    for sys_name, preds in preds_map.items():
        tmp = xnli_df[["group_id", "lang"]].copy()
        tmp["pred"] = preds
        piv = tmp.pivot(index="group_id", columns="lang", values="pred").dropna()
        all4 = (
            (piv["en"] == piv["hi"]) & (piv["en"] == piv["ar"]) & (piv["en"] == piv["ru"])
        ).mean()

        pair_mat = pd.DataFrame(index=LANGS, columns=LANGS, dtype=float)
        for l1 in LANGS:
            for l2 in LANGS:
                pair_mat.loc[l1, l2] = float((piv[l1] == piv[l2]).mean())
        pairwise_mats[sys_name] = pair_mat

        summary_rows.append(
            {
                "system": sys_name,
                "n_groups": int(len(piv)),
                "all_4_agree_pct": float(all4 * 100.0),
                "mean_off_diag_agreement_pct": float(
                    np.mean([pair_mat.loc[a, b] for a in LANGS for b in LANGS if a != b]) * 100.0
                ),
            }
        )

    cons_df = pd.DataFrame(summary_rows)
    cons_df.to_csv(results_dir / "consistency_summary.csv", index=False)

    plot_systems = [s for s in ["B1b", "B2b", "Ours"] if s in pairwise_mats]
    fig, axes = plt.subplots(1, len(plot_systems), figsize=(4.5 * len(plot_systems), 4.0), dpi=300)
    if len(plot_systems) == 1:
        axes = [axes]
    for ax, sys_name in zip(axes, plot_systems):
        sns.heatmap(
            pairwise_mats[sys_name],
            annot=True,
            fmt=".3f",
            cmap="YlGn",
            vmin=0.0,
            vmax=1.0,
            ax=ax,
        )
        ax.set_title(f"{sys_name} — 4-Lang Agreement", fontsize=10.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(results_dir / "consistency_pairwise_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return cons_df


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main(force: bool = False, allow_cpu: bool = False) -> dict[str, Path]:
    mount_drive_if_colab()
    paths = ensure_dirs()
    set_seed(SEED)
    device = assert_gpu_available(allow_cpu=allow_cpu)

    import faiss
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    targets = [
        paths["results_dir"] / "metrics_full_test.csv",
        paths["results_dir"] / "metrics_5systems_matched.csv",
        paths["results_dir"] / "ece_summary.csv",
        paths["results_dir"] / "consistency_summary.csv",
        paths["results_dir"] / "abstention_evaluation.csv",
        paths["results_dir"] / "failures.csv",
    ]

    def _build() -> None:
        corpus_df = pd.read_parquet(paths["corpus"])
        xnli_test = pd.read_parquet(paths["xnli_test"])
        xf_test = pd.read_parquet(paths["xfact_test"])
        ret_test = pd.read_parquet(paths["retrieved_test"])
        full_test = pd.concat([xnli_test, xf_test], ignore_index=True)

        temp_info = load_json(paths["temperature_json"])
        thresh_info = load_json(paths["threshold_json"])
        temperature = float(temp_info["temperature"])
        tau = float(thresh_info["threshold"])

        # Lookups from pre-retrieved test top-5
        top3_bge_map: dict[str, str] = {}
        bm25_map: dict[str, str] = {}
        for row in ret_test.itertuples(index=False):
            texts = json.loads(row.top5_texts)[:3]
            top3_bge_map[str(row.id)] = " ||| ".join(t for t in texts if t)
            bm25_map[str(row.id)] = str(row.bm25_top3_text)

        # Load classical baselines B1a & B1b
        b1a = joblib.load(paths["tfidf_lr_claim"])
        b1b = joblib.load(paths["tfidf_lr_bm25"])

        # Load trained mDeBERTa verifier
        verifier_tok = AutoTokenizer.from_pretrained(paths["mdeberta_best_dir"])
        verifier_model = AutoModelForSequenceClassification.from_pretrained(paths["mdeberta_best_dir"]).to(device)

        # -------------------------------------------------------------------
        # Part A: Full Test Evaluation (B1a, B1b, Ours)
        # -------------------------------------------------------------------
        full_claims = full_test["claim"].astype(str).tolist()
        full_bm25_ev = [bm25_map.get(rid, "") for rid in full_test["id"].astype(str)]
        full_bge_ev = [top3_bge_map.get(rid, "") for rid in full_test["id"].astype(str)]
        y_full = full_test["label"].astype(int).to_numpy()

        t0 = time.perf_counter()
        p_b1a_full = b1a.predict(full_claims)
        lat_b1a = (time.perf_counter() - t0) * 1000.0 / max(len(full_claims), 1)

        t0 = time.perf_counter()
        p_b1b_full = b1b.predict([f"{c} [SEP] {e}" for c, e in zip(full_claims, full_bm25_ev)])
        lat_b1b = (time.perf_counter() - t0) * 1000.0 / max(len(full_claims), 1)

        t0 = time.perf_counter()
        logits_ours_full = _predict_verifier_logits(verifier_model, verifier_tok, full_claims, full_bge_ev, device)
        lat_ours = (time.perf_counter() - t0) * 1000.0 / max(len(full_claims), 1)
        probs_ours_uncal = softmax_np(logits_ours_full, temperature=1.0)
        probs_ours_cal = softmax_np(logits_ours_full, temperature=temperature)
        p_ours_full = np.argmax(probs_ours_cal, axis=1)

        full_rows = []
        ds_tags = np.where(full_test["source"].str.startswith("xfact"), "X-FACT", "XNLI")
        for sys_name, preds, lat in [("B1a", p_b1a_full, lat_b1a), ("B1b", p_b1b_full, lat_b1b), ("Ours", p_ours_full, lat_ours)]:
            full_rows.append({"system": sys_name, "dataset": "ALL", "lang": "ALL", "mean_ms": lat, **_classification_metrics(y_full, preds)})
            for ds_name in ("XNLI", "X-FACT"):
                mask_ds = ds_tags == ds_name
                if mask_ds.any():
                    full_rows.append({"system": sys_name, "dataset": ds_name, "lang": "ALL", "mean_ms": lat, **_classification_metrics(y_full[mask_ds], preds[mask_ds])})
                for lang in LANGS:
                    mask_l = mask_ds & (full_test["lang"].to_numpy() == lang)
                    if mask_l.any():
                        full_rows.append({"system": sys_name, "dataset": ds_name, "lang": lang, "mean_ms": lat, **_classification_metrics(y_full[mask_l], preds[mask_l])})

        pd.DataFrame(full_rows).to_csv(paths["results_dir"] / "metrics_full_test.csv", index=False)

        # Confusion matrices on XNLI & X-FACT full splits
        xnli_mask = ds_tags == "XNLI"
        xf_mask = ds_tags == "X-FACT"
        plot_confusion_matrices(
            {
                "B1a": (y_full[xnli_mask], p_b1a_full[xnli_mask]),
                "B1b": (y_full[xnli_mask], p_b1b_full[xnli_mask]),
                "Ours": (y_full[xnli_mask], p_ours_full[xnli_mask]),
            },
            "XNLI Test",
            paths["results_dir"] / "confusion_matrices_xnli.png",
        )
        if xf_mask.any():
            plot_confusion_matrices(
                {
                    "B1a": (y_full[xf_mask], p_b1a_full[xf_mask]),
                    "B1b": (y_full[xf_mask], p_b1b_full[xf_mask]),
                    "Ours": (y_full[xf_mask], p_ours_full[xf_mask]),
                },
                "X-FACT Test",
                paths["results_dir"] / "confusion_matrices_xfact.png",
            )

        # ECE before vs after scaling + reliability diagram
        ece_rows = []
        for scope_name, mask in [("ALL", np.ones(len(y_full), dtype=bool)), ("XNLI", xnli_mask), ("X-FACT", xf_mask)]:
            if not mask.any():
                continue
            eb, bins_b = compute_ece(probs_ours_uncal[mask], y_full[mask], n_bins=ECE_NUM_BINS)
            ea, bins_a = compute_ece(probs_ours_cal[mask], y_full[mask], n_bins=ECE_NUM_BINS)
            ece_rows.append({"scope": scope_name, "ece_before": eb, "ece_after": ea, "temperature": temperature})
            if scope_name == "ALL":
                plot_reliability_diagram(bins_b, bins_a, eb, ea, paths["results_dir"] / "reliability_diagram.png")
        pd.DataFrame(ece_rows).to_csv(paths["results_dir"] / "ece_summary.csv", index=False)

        # Abstention evaluation on full test
        max_conf = np.max(probs_ours_cal, axis=1)
        keep_mask = max_conf >= tau
        abs_rows = []
        for scope_name, mask in [("ALL", np.ones(len(y_full), dtype=bool)), ("XNLI", xnli_mask), ("X-FACT", xf_mask)]:
            if not mask.any():
                continue
            sub_keep = mask & keep_mask
            cov = float(np.sum(sub_keep) / np.sum(mask))
            sel_acc = float(accuracy_score(y_full[sub_keep], p_ours_full[sub_keep])) if sub_keep.any() else 0.0
            sel_f1 = float(f1_score(y_full[sub_keep], p_ours_full[sub_keep], average="macro", zero_division=0)) if sub_keep.any() else 0.0
            abs_rows.append({"scope": scope_name, "threshold": tau, "coverage": cov, "selective_accuracy": sel_acc, "selective_macro_f1": sel_f1})
        pd.DataFrame(abs_rows).to_csv(paths["results_dir"] / "abstention_evaluation.csv", index=False)

        # -------------------------------------------------------------------
        # Part B: 5-System Matched Comparison (B1a, B1b, B2a, B2b, Ours)
        # -------------------------------------------------------------------
        matched_df = _select_matched_test_subset(xnli_test, xf_test, cap_per_lang=TRANSLATE_TEST_CAP_PER_LANG)
        m_ids = matched_df["id"].astype(str).tolist()
        m_claims = matched_df["claim"].astype(str).tolist()
        m_langs = matched_df["lang"].astype(str).tolist()
        m_sources = matched_df["source"].astype(str).tolist()
        y_m = matched_df["label"].astype(int).to_numpy()
        m_ds_tags = np.where(matched_df["source"].str.startswith("xfact"), "X-FACT", "XNLI")

        # Translate non-English claims to English using NLLBTranslator (cached to Parquet)
        nllb = NLLBTranslator(cache_path=paths["nllb_cache"], device=device, lazy=True)
        en_claims = list(m_claims)
        t_nllb_start = time.perf_counter()
        for src_lang in ["hi", "ar", "ru"]:
            idxs = [i for i, lg in enumerate(m_langs) if lg == src_lang]
            if idxs:
                translated = nllb.translate_batch([m_claims[i] for i in idxs], src_lang=src_lang, tgt_lang="en", batch_size=16)
                for idx_pos, tr_txt in zip(idxs, translated):
                    en_claims[idx_pos] = tr_txt
        nllb_total_ms = (time.perf_counter() - t_nllb_start) * 1000.0
        nllb_ms_per_claim = nllb_total_ms / max(len(m_claims), 1)
        nllb.unload()

        # Build fair English-only BM25 for B2a on XNLI, and retain full-corpus BM25 for non-English X-FACT
        with open(paths["bm25_pkl"], "rb") as f:
            bm25_full_bundle = pickle.load(f)
        bm25_full = bm25_full_bundle["bm25"]
        bm25_full_ids = bm25_full_bundle["doc_ids"]
        doc_text_map = dict(zip(corpus_df["doc_id"].astype(str), corpus_df["text"].astype(str)))

        en_corpus_sub = corpus_df[corpus_df["lang"] == "en"].reset_index(drop=True)
        en_corpus_texts = en_corpus_sub["text"].astype(str).tolist()
        bm25_en = BM25Okapi([_unicode_tokens(t) for t in en_corpus_texts])
        bm25_en_fast = FastBM25Scorer(bm25_en)
        bm25_full_fast = FastBM25Scorer(bm25_full)

        print("[B2a] Retrieving fair English-corpus BM25 on XNLI and full-corpus BM25 on non-English X-FACT...")
        t_b2a = time.perf_counter()
        b2a_evid: list[str] = [""] * len(en_claims)
        xnli_q_pos = [i for i, src in enumerate(m_sources) if src == "xnli"]
        xf_q_pos = [i for i, src in enumerate(m_sources) if src != "xnli"]

        if xnli_q_pos:
            xnli_top3 = bm25_en_fast.topk_indices([_unicode_tokens(en_claims[i]) for i in xnli_q_pos], k=3)
            for pos, top3 in zip(xnli_q_pos, xnli_top3):
                b2a_evid[pos] = " ||| ".join(en_corpus_texts[j] for j in top3)
        if xf_q_pos:
            # X-FACT ground-truth snippets are strictly non-English (hi/ar/ru), so searching full corpus
            # documents lexical Translate-Query failure cleanly without stripping all X-FACT evidence.
            xf_top3 = bm25_full_fast.topk_indices([_unicode_tokens(en_claims[i]) for i in xf_q_pos], k=3)
            for pos, top3 in zip(xf_q_pos, xf_top3):
                b2a_evid[pos] = " ||| ".join(doc_text_map.get(bm25_full_ids[j], "") for j in top3)
        logits_b2a = _predict_verifier_logits(verifier_model, verifier_tok, en_claims, b2a_evid, device)
        b2a_lat = nllb_ms_per_claim + ((time.perf_counter() - t_b2a) * 1000.0 / max(len(m_claims), 1))
        p_b2a = np.argmax(softmax_np(logits_b2a, temperature=temperature), axis=1)

        # B2b: NLLB -> en -> BGE-M3 cross-lingual retrieval -> mDeBERTa (isolates translation drift)
        free_gpu(verifier_model)
        bge_model = SentenceTransformer(BGE_MODEL_NAME, device=device, model_kwargs={"torch_dtype": get_torch_dtype()})
        bge_model.max_seq_length = MAX_BGE_LEN
        faiss_index = faiss.read_index(str(paths["faiss_index"]))
        corpus_ids = np.load(paths["corpus_ids"], allow_pickle=True)

        t_b2b = time.perf_counter()
        en_embs = bge_model.encode(
            en_claims,
            batch_size=128 if device == "cuda" else 16,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        _, b2b_idxs = faiss_index.search(en_embs, 3)
        b2b_evid = [
            " ||| ".join(doc_text_map.get(str(corpus_ids[j]), "") for j in row if j >= 0)
            for row in b2b_idxs
        ]
        b2b_ret_ms = (time.perf_counter() - t_b2b) * 1000.0 / max(len(m_claims), 1)
        free_gpu(bge_model)

        verifier_model = AutoModelForSequenceClassification.from_pretrained(paths["mdeberta_best_dir"]).to(device)
        t_b2b_cls = time.perf_counter()
        logits_b2b = _predict_verifier_logits(verifier_model, verifier_tok, en_claims, b2b_evid, device)
        b2b_lat = nllb_ms_per_claim + b2b_ret_ms + ((time.perf_counter() - t_b2b_cls) * 1000.0 / max(len(m_claims), 1))
        p_b2b = np.argmax(softmax_np(logits_b2b, temperature=temperature), axis=1)

        # Matched predictions for B1a, B1b, Ours
        m_bm25_ev = [bm25_map.get(rid, "") for rid in m_ids]
        m_bge_ev = [top3_bge_map.get(rid, "") for rid in m_ids]
        p_b1a_m = b1a.predict(m_claims)
        p_b1b_m = b1b.predict([f"{c} [SEP] {e}" for c, e in zip(m_claims, m_bm25_ev)])
        logits_ours_m = _predict_verifier_logits(verifier_model, verifier_tok, m_claims, m_bge_ev, device)
        p_ours_m = np.argmax(softmax_np(logits_ours_m, temperature=temperature), axis=1)

        matched_systems = [
            ("B1a", p_b1a_m, lat_b1a, "Claim-only TF-IDF+LR"),
            ("B1b", p_b1b_m, lat_b1b, "Claim + BM25 top-3 TF-IDF+LR"),
            ("B2a", p_b2a, b2a_lat, "NLLB->en->BM25 (en-corpus on XNLI; full-corpus lexical failure on non-en X-FACT)"),
            ("B2b", p_b2b, b2b_lat, "Controlled NLLB->en->BGE-M3 (isolates translation drift & latency)"),
            ("Ours", p_ours_m, lat_ours, "Native BGE-M3 cross-lingual RAG -> fine-tuned mDeBERTa + T"),
        ]

        matched_rows = []
        for sys_name, preds, lat, note in matched_systems:
            matched_rows.append({"system": sys_name, "dataset": "ALL", "lang": "ALL", "mean_ms": lat, "notes": note, **_classification_metrics(y_m, preds)})
            for ds_name in ("XNLI", "X-FACT"):
                dmask = m_ds_tags == ds_name
                if dmask.any():
                    matched_rows.append({"system": sys_name, "dataset": ds_name, "lang": "ALL", "mean_ms": lat, "notes": note, **_classification_metrics(y_m[dmask], preds[dmask])})
                for lang in LANGS:
                    lmask = dmask & (matched_df["lang"].to_numpy() == lang)
                    if lmask.any():
                        matched_rows.append({"system": sys_name, "dataset": ds_name, "lang": lang, "mean_ms": lat, "notes": note, **_classification_metrics(y_m[lmask], preds[lmask])})

        matched_csv = pd.DataFrame(matched_rows)
        matched_csv.to_csv(paths["results_dir"] / "metrics_5systems_matched.csv", index=False)
        print("\n[EVAL] 5-System Matched Summary (ALL):")
        print(matched_csv[(matched_csv["dataset"] == "ALL") & (matched_csv["lang"] == "ALL")].to_string(index=False))

        # -------------------------------------------------------------------
        # Part C: 4-Language Consistency Audit & failures.csv
        # -------------------------------------------------------------------
        m_xnli_mask = m_ds_tags == "XNLI"
        cons_df = compute_consistency_audit(
            matched_df[m_xnli_mask],
            {
                "B1b": p_b1b_m[m_xnli_mask],
                "B2b": p_b2b[m_xnli_mask],
                "Ours": p_ours_m[m_xnli_mask],
            },
            paths["results_dir"],
        )
        print("\n[CONSISTENCY] 4-Language Parallel Agreement:")
        print(cons_df.to_string(index=False))

        # Build failures.csv: top 20 highest-confidence errors + 20 most inconsistent XNLI groups
        err_df = full_test.copy()
        err_df["evidence_used"] = full_bge_ev
        err_df["pred_label"] = p_ours_full
        err_df["pred_name"] = [LABEL_ID2STR[int(p)] for p in p_ours_full]
        err_df["true_name"] = [LABEL_ID2STR[int(t)] for t in y_full]
        err_df["confidence"] = max_conf
        err_df["failure_bucket"] = "high_confidence_error"
        err_df["manual_error_tag"] = ""

        wrong_df = err_df[err_df["pred_label"] != err_df["label"]].sort_values("confidence", ascending=False).head(20)

        # 20 most inconsistent XNLI groups (most distinct predictions across the 4 languages)
        xnli_err = err_df[xnli_mask].copy()
        grp_stats = (
            xnli_err.groupby("group_id")["pred_label"]
            .agg(n_unique_preds="nunique")
            .reset_index()
            .sort_values("n_unique_preds", ascending=False)
        )
        inconsistent_gids = grp_stats[grp_stats["n_unique_preds"] > 1].head(20)["group_id"].tolist()
        inc_rows = xnli_err[xnli_err["group_id"].isin(inconsistent_gids)].copy()
        inc_rows["failure_bucket"] = "cross_lingual_inconsistent"
        inc_rows["manual_error_tag"] = ""

        failures_df = pd.concat([wrong_df, inc_rows], ignore_index=True)
        failures_df.to_csv(paths["results_dir"] / "failures.csv", index=False)
        print(f"[FAILURES] Exported {len(failures_df)} diagnostic rows to {paths['results_dir'] / 'failures.csv'}")

        free_gpu(verifier_model, verifier_tok)

    exists_or_build(targets, _build, force=force, description="04_evaluate_and_stress_test results")
    print("[04] Complete.")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PolyVerity Step 04: 5-System Evaluation & Stress Testing")
    parser.add_argument("--force", action="store_true", help="Re-run evaluation even if CSVs exist")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU fallback for debugging")
    args = parser.parse_args()
    main(force=args.force, allow_cpu=args.allow_cpu)
