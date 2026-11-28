"""07_upgrade_pipeline_v2.py — Full V2 Accuracy Upgrade Pipeline (Non-Destructive).

Executes and logs the complete iterative improvement progression on top of V1 (01-06):
  1. Hybrid RRF (BGE-M3 dense + vectorized BM25) + BAAI/bge-reranker-v2-m3 cross-encoder reranking
     on validation & test sets -> results/v2_reranker_metrics.csv
  2. Oracle-evidence ceiling diagnostic + V1 verifier evaluated on reranked top-1 evidence
  3. Verifier V2 training from MoritzLaurer/mDeBERTa-v3-base-mnli-xnli (head permuted to PolyVerity
     [Supports, Refutes, NEI]) with 2-stage curriculum:
       - Stage 1: 15k/lang XNLI + 20% BGE-M3 hard-negative NEI pairs + optional FEVER fact pairs
       - Stage 2: Cleaned top-1 X-FACT (3x Supports upsampling) + XNLI/hard-negative replay
       - Label smoothing (0.05) + inverse-frequency class weights -> models/mdeberta_v2_best/
  4. Per-language LBFGS temperature scaling (en/hi/ar/ru) & abstention calibration across
     top1, weighted_top3, and recalibrated best3 -> models/temperature_v2.json & threshold_v2.json
  5. Full untouched test evaluation (21,347 rows) ->
       results/v2_improvement_progression.csv
       results/v2_progression_chart.png
       results/v2_per_class_metrics.csv
       results/v2_ece_per_lang.csv
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import math
import pickle
import re
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

import config as _pv_config

if not hasattr(_pv_config, "CrossEncoderReranker"):
    importlib.reload(_pv_config)

from config import (
    ABSTENTION_TARGET_PRECISION,
    BGE_MODEL_NAME,
    ECE_NUM_BINS,
    FALLBACK_VERIFIER_MODEL_NAME,
    LABEL_ID2STR,
    LANGS,
    MAX_BGE_LEN,
    MAX_VERIFIER_LEN,
    RERANKER_MODEL_NAME,
    SEED,
    VERIFIER_V2_MODEL_NAME,
    XFACT_TARGET_LANGS,
    CrossEncoderReranker,
    FastBM25Scorer,
    apply_per_language_temperature,
    assert_gpu_available,
    compute_ece,
    ensure_dirs,
    exists_or_build,
    fit_per_language_temperatures,
    free_gpu,
    get_precision_flags,
    get_torch_dtype,
    load_curated_kb,
    load_json,
    mount_drive_if_colab,
    normalize_text,
    permute_mnli_head_to_polyverity,
    reciprocal_rank_fusion,
    save_json,
    select_abstention_threshold,
    set_seed,
    softmax_np,
    strip_snippet_boilerplate,
    tokenize_claim_evidence,
    weighted_passage_pooling,
)


def _unicode_tokens(text: str) -> list[str]:
    return re.findall(r"\w+", normalize_text(text).lower(), flags=re.UNICODE)


def _clean_evidence_text(text: str) -> str:
    """Clean scraped date prefixes while keeping case and full punctuation for NLI."""
    s = normalize_text(text)
    s = re.sub(
        r"^(?:\d{1,2}\s+(?:de\s+)?[A-Za-zÀ-ÿ]+\.?(?:\s+de)?\s+\d{4}|"
        r"[A-Za-z]+\s+\d{1,2},\s*\d{4}|\d+\s+(?:day|days|hour|hours)\s+ago)\s*[—–-]\s*",
        "",
        s,
        flags=re.IGNORECASE,
    )
    return s.strip() or normalize_text(text)


# ---------------------------------------------------------------------------
# Stage A: Hybrid RRF + BAAI/bge-reranker-v2-m3 Cross-Encoder Reranking
# ---------------------------------------------------------------------------
def build_reranked_split(
    split_name: str,
    xnli_df: pd.DataFrame,
    xfact_df: pd.DataFrame,
    corpus_df: pd.DataFrame,
    faiss_index: Any,
    corpus_ids: np.ndarray,
    bm25_bundle: dict[str, Any],
    bge_model: Any,
    reranker: CrossEncoderReranker,
    out_path: Path,
    device: str,
    pool_k: int = 15,
) -> pd.DataFrame:
    """Run Hybrid RRF (BGE-M3 dense + BM25) top-15 -> bge-reranker-v2-m3 -> save top-5 parquet."""
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"[SKIP] Found existing reranked split: {out_path}")
        return pd.read_parquet(out_path)

    combined = pd.concat([xnli_df, xfact_df], ignore_index=True)
    claims = combined["claim"].astype(str).tolist()
    n_rows = len(claims)

    doc_text_map = dict(zip(corpus_df["doc_id"].astype(str), corpus_df["text"].astype(str)))
    doc_lang_map = dict(zip(corpus_df["doc_id"].astype(str), corpus_df["lang"].astype(str)))
    doc_id_to_pos = {str(did): idx for idx, did in enumerate(corpus_ids.tolist())}
    bm25_doc_ids = bm25_bundle["doc_ids"]

    print(f"[V2-RERANK] Encoding {n_rows:,} {split_name} claims with BGE-M3...")
    q_emb = bge_model.encode(
        claims,
        batch_size=128 if device == "cuda" else 16,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    dense_scores_mat, dense_idxs_mat = faiss_index.search(q_emb, 20)

    print(f"[V2-RERANK] Computing vectorized BM25 top-20 for {split_name}...")
    bm25_fast = FastBM25Scorer(bm25_bundle["bm25"])
    bm25_top20 = bm25_fast.topk_indices([_unicode_tokens(c) for c in claims], k=20)

    # Build fused candidate pool per query
    cand_pools: list[list[int]] = []
    dense_score_lookups: list[dict[int, float]] = []
    for i in range(n_rows):
        d_idxs = [int(j) for j in dense_idxs_mat[i] if int(j) >= 0]
        d_map = {int(j): float(dense_scores_mat[i][k]) for k, j in enumerate(dense_idxs_mat[i]) if int(j) >= 0}
        l_idxs = [doc_id_to_pos[str(bm25_doc_ids[j])] for j in bm25_top20[i] if str(bm25_doc_ids[j]) in doc_id_to_pos]
        fused = reciprocal_rank_fusion(d_idxs, l_idxs, top_k=pool_k)
        cand_pools.append(fused)
        dense_score_lookups.append(d_map)

    # Flatten (claim, candidate) pairs and score in large batches with bge-reranker-v2-m3
    flat_q: list[str] = []
    flat_p: list[str] = []
    offsets: list[tuple[int, int]] = []
    for i, pool in enumerate(cand_pools):
        start = len(flat_q)
        c_txt = claims[i]
        for pos in pool:
            did = str(corpus_ids[pos])
            flat_q.append(c_txt)
            flat_p.append(doc_text_map.get(did, ""))
        offsets.append((start, len(flat_q)))

    print(f"[V2-RERANK] Scoring {len(flat_q):,} (claim, passage) pairs with {RERANKER_MODEL_NAME}...")
    t0 = time.perf_counter()
    rerank_bs = 128 if (device == "cuda" and torch.cuda.get_device_properties(0).total_memory >= 18 * 1024**3) else 64
    raw_logits = reranker.score_pairs(flat_q, flat_p, batch_size=rerank_bs, normalize_sigmoid=False)
    sig_probs = (1.0 / (1.0 + np.exp(-np.clip(raw_logits, -30.0, 30.0)))).astype(np.float32)
    print(f"[V2-RERANK] Reranking finished in {time.perf_counter() - t0:.1f}s")

    out_rows: list[dict[str, Any]] = []
    for i, rec in enumerate(combined.itertuples(index=False)):
        s0, s1 = offsets[i]
        pool = cand_pools[i]
        pair_logits = raw_logits[s0:s1]
        pair_probs = sig_probs[s0:s1]
        order = np.argsort(-pair_logits)[:5]

        top_ids = [str(corpus_ids[pool[j]]) for j in order]
        top_texts = [doc_text_map.get(did, "") for did in top_ids]
        top_langs = [doc_lang_map.get(did, "en") for did in top_ids]
        top_rlogits = [float(pair_logits[j]) for j in order]
        top_rprobs = [float(pair_probs[j]) for j in order]
        top_dscores = [float(dense_score_lookups[i].get(pool[j], 0.0)) for j in order]

        out_rows.append(
            {
                "id": rec.id,
                "group_id": rec.group_id,
                "lang": rec.lang,
                "source": rec.source,
                "split": rec.split,
                "top5_doc_ids": json.dumps(top_ids),
                "top5_texts": json.dumps(top_texts, ensure_ascii=False),
                "top5_langs": json.dumps(top_langs),
                "top5_rerank_logits": json.dumps(top_rlogits),
                "top5_rerank_scores": json.dumps(top_rprobs),
                "top5_dense_scores": json.dumps(top_dscores),
            }
        )

    out_df = pd.DataFrame(out_rows)
    out_df.to_parquet(out_path, index=False)
    print(f"[V2-RERANK] Saved {out_path}")
    return out_df


def apply_blended_rerank(
    df: pd.DataFrame,
    alpha_dense: float,
) -> pd.DataFrame:
    """Re-order each row's cached top-5 passages using alpha_dense * dense + (1 - alpha_dense) * rerank_prob."""
    rows_out: list[dict[str, Any]] = []
    for rec in df.itertuples(index=False):
        ids = json.loads(rec.top5_doc_ids)
        txts = json.loads(rec.top5_texts)
        lgs = json.loads(rec.top5_langs)
        r_logits = json.loads(rec.top5_rerank_logits)
        r_probs = json.loads(rec.top5_rerank_scores)
        d_scores = json.loads(rec.top5_dense_scores)
        blended = [
            float(alpha_dense * float(d) + (1.0 - alpha_dense) * float(r))
            for d, r in zip(d_scores, r_probs)
        ]
        order = np.argsort(-np.asarray(blended, dtype=np.float64)).tolist()
        rows_out.append(
            {
                "id": rec.id,
                "group_id": rec.group_id,
                "lang": rec.lang,
                "source": rec.source,
                "split": rec.split,
                "top5_doc_ids": json.dumps([ids[k] for k in order]),
                "top5_texts": json.dumps([txts[k] for k in order], ensure_ascii=False),
                "top5_langs": json.dumps([lgs[k] for k in order]),
                "top5_rerank_logits": json.dumps([r_logits[k] for k in order]),
                "top5_rerank_scores": json.dumps([r_probs[k] for k in order]),
                "top5_dense_scores": json.dumps([d_scores[k] for k in order]),
                "top5_blended_scores": json.dumps([blended[k] for k in order]),
            }
        )
    return pd.DataFrame(rows_out)


def tune_dense_rerank_blend(
    paths: dict[str, Path],
    rerank_val: pd.DataFrame,
) -> float:
    """Grid-search dense vs cross-encoder blend weight on validation Recall@1 / MRR@5 (0 GPU cost)."""
    xnli_gold_df = pd.read_parquet(paths["xnli_gold_doc_map"])
    xfact_gold_df = pd.read_parquet(paths["xfact_gold_doc_map"])

    xnli_val_g = xnli_gold_df[xnli_gold_df["split"] == "val"]
    group_to_all_docs: dict[str, set[str]] = {}
    for row in xnli_val_g.itertuples(index=False):
        group_to_all_docs.setdefault(str(row.group_id), set()).add(str(row.gold_doc_id))
    xf_gold_map: dict[str, set[str]] = {
        str(row.id): set(json.loads(row.gold_doc_ids))
        for row in xfact_gold_df.itertuples(index=False)
    }

    parsed = []
    for rec in rerank_val.itertuples(index=False):
        is_xf = str(rec.source).startswith("xfact")
        gold = xf_gold_map.get(str(rec.id), set()) if is_xf else group_to_all_docs.get(str(rec.group_id), set())
        if not gold:
            continue
        parsed.append(
            (
                gold,
                json.loads(rec.top5_doc_ids),
                np.asarray(json.loads(rec.top5_dense_scores), dtype=np.float64),
                np.asarray(json.loads(rec.top5_rerank_scores), dtype=np.float64),
            )
        )

    best_alpha = 0.50
    best_key = (-1.0, -1.0)
    for alpha in (0.0, 0.20, 0.35, 0.50, 0.65, 0.75, 0.85, 0.92):
        r1_sum, mrr_sum = 0.0, 0.0
        for gold, ids, d_sc, r_sc in parsed:
            order = np.argsort(-(alpha * d_sc + (1.0 - alpha) * r_sc))
            if ids[int(order[0])] in gold:
                r1_sum += 1.0
            for rk, idx in enumerate(order[:5], start=1):
                if ids[int(idx)] in gold:
                    mrr_sum += 1.0 / rk
                    break
        n = max(1, len(parsed))
        key = (r1_sum / n, mrr_sum / n)
        if key > best_key:
            best_key = key
            best_alpha = alpha

    print(
        f"[V2-BLEND] Tuned val dense/reranker blend: alpha_dense={best_alpha:.2f} "
        f"(Val Recall@1={best_key[0]:.4f}, MRR@5={best_key[1]:.4f})"
    )
    return float(best_alpha)


def evaluate_reranker_gains(
    paths: dict[str, Path],
    ret_test_dense: pd.DataFrame,
    ret_test_reranked: pd.DataFrame,
    ret_test_blended: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compare global corpus Recall@1 / Recall@5 / MRR across Dense, Pure Reranker, and Blended Reranker."""
    xnli_gold_df = pd.read_parquet(paths["xnli_gold_doc_map"])
    xfact_gold_df = pd.read_parquet(paths["xfact_gold_doc_map"])

    xnli_test_g = xnli_gold_df[xnli_gold_df["split"] == "test"]
    # For XNLI global cross-lingual search, any of the 4 parallel language versions of the gold group is valid
    group_to_all_docs: dict[str, set[str]] = {}
    for row in xnli_test_g.itertuples(index=False):
        group_to_all_docs.setdefault(str(row.group_id), set()).add(str(row.gold_doc_id))

    xf_gold_map: dict[str, set[str]] = {
        str(row.id): set(json.loads(row.gold_doc_ids))
        for row in xfact_gold_df.itertuples(index=False)
    }

    def _metrics_for_frame(df: pd.DataFrame, label: str) -> list[dict[str, Any]]:
        rows_out = []
        ds_col = np.where(df["source"].str.startswith("xfact"), "X-FACT", "XNLI")
        for ds_name in ("XNLI", "X-FACT"):
            for lang in ["ALL"] + LANGS:
                mask = ds_col == ds_name
                if lang != "ALL":
                    mask &= df["lang"].to_numpy() == lang
                sub = df[mask]
                if len(sub) == 0:
                    continue
                r1, r5, mrr = [], [], []
                for rec in sub.itertuples(index=False):
                    gold = (
                        group_to_all_docs.get(str(rec.group_id), set())
                        if ds_name == "XNLI"
                        else xf_gold_map.get(str(rec.id), set())
                    )
                    if not gold:
                        continue
                    preds = json.loads(rec.top5_doc_ids)
                    r1.append(1.0 if (len(preds) >= 1 and preds[0] in gold) else 0.0)
                    r5.append(1.0 if any(p in gold for p in preds[:5]) else 0.0)
                    rr = 0.0
                    for rk, pid in enumerate(preds[:5], start=1):
                        if pid in gold:
                            rr = 1.0 / rk
                            break
                    mrr.append(rr)
                if r1:
                    rows_out.append(
                        {
                            "retriever": label,
                            "dataset": ds_name,
                            "lang": lang,
                            "recall@1": float(np.mean(r1)),
                            "recall@5": float(np.mean(r5)),
                            "mrr@5": float(np.mean(mrr)),
                            "n_queries": len(r1),
                        }
                    )
        return rows_out

    frames = (
        _metrics_for_frame(ret_test_dense, "BGE-M3 Dense (V1)")
        + _metrics_for_frame(ret_test_reranked, "Hybrid RRF + bge-reranker-v2-m3 (Pure)")
    )
    if ret_test_blended is not None:
        frames += _metrics_for_frame(ret_test_blended, "Hybrid RRF + Blended Dense+Reranker (V2)")
    res_df = pd.DataFrame(frames)
    res_df.to_csv(paths["results_dir"] / "v2_reranker_metrics.csv", index=False)
    print("\n[V2-RERANK] Global Corpus Retrieval Improvement (ALL languages):")
    print(res_df[res_df["lang"] == "ALL"].round(4).to_string(index=False))
    return res_df


# ---------------------------------------------------------------------------
# Stage C: Verifier V2 Training (MNLI-XNLI Base + Hard Negatives + FEVER + Clean X-FACT)
# ---------------------------------------------------------------------------
def _load_optional_fever_pairs(max_per_class: int = 2000) -> pd.DataFrame:
    """Best-effort loader for Parquet-native FEVER fact-checking pairs (graceful empty fallback)."""
    cols = ["claim", "evidence", "label", "lang", "source"]
    try:
        from datasets import load_dataset
    except ImportError:
        return pd.DataFrame(columns=cols)

    candidates = [
        ("maxzoech/fever", None),
        ("copenlu/fever_gold_evidence", None),
        ("tasksource/fever", None),
    ]
    lbl_map = {
        "supports": 0,
        "supported": 0,
        "refutes": 1,
        "refuted": 1,
        "not enough info": 2,
        "not_enough_info": 2,
        "nei": 2,
    }
    for repo_id, cfg in candidates:
        try:
            ds = load_dataset(repo_id, cfg, split="train") if cfg else load_dataset(repo_id, split="train")
            df = ds.to_pandas()
            c_col = next((c for c in ("claim", "hypothesis", "text") if c in df.columns), None)
            e_col = next((c for c in ("evidence", "premise", "context", "wikipedia_text") if c in df.columns), None)
            l_col = next((c for c in ("label", "verdict") if c in df.columns), None)
            if not (c_col and e_col and l_col):
                continue
            rows = []
            counts = {0: 0, 1: 0, 2: 0}
            for rec in df.itertuples(index=False):
                c_txt = normalize_text(getattr(rec, c_col))
                e_raw = getattr(rec, e_col)
                if isinstance(e_raw, (list, tuple, np.ndarray)):
                    e_txt = normalize_text(" ".join(str(x) for x in e_raw if x))
                else:
                    e_txt = normalize_text(e_raw)
                if not c_txt or not e_txt or len(e_txt) < 15:
                    continue
                l_raw = normalize_text(getattr(rec, l_col)).lower()
                mapped = lbl_map.get(l_raw)
                if mapped is None or counts[mapped] >= max_per_class:
                    continue
                counts[mapped] += 1
                rows.append({"claim": c_txt, "evidence": e_txt, "label": int(mapped), "lang": "en", "source": "fever"})
                if all(v >= max_per_class for v in counts.values()):
                    break
            if len(rows) >= 500:
                print(f"[V2-DATA] Loaded {len(rows):,} balanced FEVER rows from {repo_id}: {counts}")
                return pd.DataFrame(rows, columns=cols)
        except Exception as exc:
            print(f"[V2-DATA] Optional FEVER source '{repo_id}' unavailable ({exc}); trying next...")
    print("[V2-DATA] Proceeding without external FEVER augmentation (using XNLI + hard negatives + X-FACT + KB).")
    return pd.DataFrame(columns=cols)


def _build_v2_training_frames(
    paths: dict[str, Path],
    xnli_per_lang: int = 15_000,
    hard_neg_ratio: float = 0.20,
    cross_script_ratio: float = 0.25,
    use_fever: bool = True,
    alpha_dense: float = 0.50,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assemble Stage-1 (XNLI + cross-script pairs + gold-checked hard negatives + optional FEVER), Stage-2 (clean top1 X-FACT + replay), and blended reranked Val."""
    xnli_train = pd.read_parquet(paths["xnli_train"])
    xnli_val = pd.read_parquet(paths["xnli_val"])
    xf_train = pd.read_parquet(paths["xfact_train"])
    xf_val = pd.read_parquet(paths["xfact_val"])

    ret_train = pd.read_parquet(paths["retrieved_train"])
    rerank_val = apply_blended_rerank(pd.read_parquet(paths["reranked_val"]), alpha_dense=alpha_dense)
    xnli_gold_df = pd.read_parquet(paths["xnli_gold_doc_map"])

    # Map every XNLI group_id -> ALL 4 parallel-language gold_doc_ids so we NEVER mislabel a translation as NEI!
    group_gold_ids: dict[str, set[str]] = {}
    for row in xnli_gold_df.itertuples(index=False):
        group_gold_ids.setdefault(str(row.group_id), set()).add(str(row.gold_doc_id))

    # Map claim id -> list of (doc_id, text) retrieved passages for train
    train_ret_map: dict[str, list[tuple[str, str]]] = {}
    for row in ret_train.itertuples(index=False):
        try:
            dids = json.loads(row.top5_doc_ids)
            txts = json.loads(row.top5_texts)
            train_ret_map[str(row.id)] = [(str(d), str(t)) for d, t in zip(dids, txts) if t]
        except Exception:
            train_ret_map[str(row.id)] = []

    val_top1_map: dict[str, str] = {}
    for row in rerank_val.itertuples(index=False):
        try:
            txts = [t for t in json.loads(row.top5_texts) if t]
            val_top1_map[str(row.id)] = _clean_evidence_text(txts[0]) if txts else ""
        except Exception:
            val_top1_map[str(row.id)] = ""

    # 1) Larger aligned XNLI slice (15k/lang = 60k rows already on Drive)
    en_groups = xnli_train[xnli_train["lang"] == "en"]["group_id"].unique()[:xnli_per_lang]
    xnli_sub_full = xnli_train[xnli_train["group_id"].isin(en_groups)][
        ["group_id", "claim", "evidence", "label", "lang", "source"]
    ].copy()
    xnli_sub_full["evidence"] = xnli_sub_full["evidence"].map(_clean_evidence_text)

    # 1b) Cross-Script Pair Augmentation (25% of aligned XNLI rows):
    # Pair claim in language L1 with the exact parallel gold premise in a DIFFERENT script L2 != L1 (100% label-exact!).
    rng = np.random.default_rng(SEED)
    group_lang_ev: dict[str, dict[str, str]] = {}
    for rec in xnli_sub_full.itertuples(index=False):
        group_lang_ev.setdefault(str(rec.group_id), {})[str(rec.lang)] = str(rec.evidence)

    swapped_evs: list[str] = []
    n_cross_script = 0
    for rec in xnli_sub_full.itertuples(index=False):
        ev = str(rec.evidence)
        if rng.random() < cross_script_ratio:
            alt_map = group_lang_ev.get(str(rec.group_id), {})
            other_langs = [lg for lg in alt_map.keys() if lg != str(rec.lang)]
            if other_langs:
                pick_lg = other_langs[int(rng.integers(0, len(other_langs)))]
                ev = alt_map[pick_lg]
                n_cross_script += 1
        swapped_evs.append(ev)
    xnli_sub = xnli_sub_full[["claim", "evidence", "label", "lang", "source"]].copy()
    xnli_sub["evidence"] = swapped_evs
    print(f"[V2-DATA] Applied label-exact cross-script premise pairing to {n_cross_script:,}/{len(xnli_sub):,} XNLI rows.")

    # 2) Gold-Verified Retrieval Hard Negatives (strictly excludes all 4 parallel gold docs of the claim's group!)
    hard_neg_rows: list[dict[str, Any]] = []
    eligible_ids = set(train_ret_map.keys())
    xnli_elig = xnli_train[xnli_train["id"].astype(str).isin(eligible_ids)]
    target_hn = int(len(xnli_sub) * hard_neg_ratio)
    if len(xnli_elig) > 0 and target_hn > 0:
        sample_df = xnli_elig.sample(n=min(target_hn, len(xnli_elig)), random_state=SEED)
        for rec in sample_df.itertuples(index=False):
            gold_ids = group_gold_ids.get(str(rec.group_id), set())
            gold_norm = strip_snippet_boilerplate(rec.evidence)
            cands = train_ret_map.get(str(rec.id), [])
            wrong = [
                _clean_evidence_text(txt)
                for did, txt in cands
                if did not in gold_ids
                and strip_snippet_boilerplate(txt) != gold_norm
                and len(strip_snippet_boilerplate(txt)) > 12
            ]
            if wrong:
                hard_neg_rows.append(
                    {
                        "claim": normalize_text(rec.claim),
                        "evidence": wrong[int(rng.integers(0, len(wrong)))],
                        "label": 2,  # Not Enough Info
                        "lang": str(rec.lang),
                        "source": "hard_neg_retrieval",
                    }
                )
    hard_neg_df = pd.DataFrame(hard_neg_rows, columns=["claim", "evidence", "label", "lang", "source"])
    print(f"[V2-DATA] Generated {len(hard_neg_df):,} gold-verified retrieval hard-negative (NEI) training pairs.")

    # 3) Optional FEVER fact-checking augmentation
    fever_df = _load_optional_fever_pairs(max_per_class=2000) if use_fever else pd.DataFrame(
        columns=["claim", "evidence", "label", "lang", "source"]
    )

    stage1_df = (
        pd.concat([xnli_sub, hard_neg_df, fever_df], ignore_index=True)
        .sample(frac=1.0, random_state=SEED)
        .reset_index(drop=True)
    )

    # 4) Clean top-1 X-FACT train (matches top-1 inference!) + 3x Supports upsampling
    xf_clean = xf_train[["id", "claim", "evidence", "label", "lang", "source"]].copy()
    xf_evs: list[str] = []
    for rec in xf_clean.itertuples(index=False):
        cands = train_ret_map.get(str(rec.id), [])
        if cands:
            xf_evs.append(_clean_evidence_text(cands[0][1]))
        else:
            first_gold = str(rec.evidence).split(" ||| ")[0]
            xf_evs.append(_clean_evidence_text(first_gold))
    xf_clean["evidence"] = xf_evs
    xf_clean = xf_clean[["claim", "evidence", "label", "lang", "source"]]

    xf_supports = xf_clean[xf_clean["label"] == 0]
    xf_balanced = pd.concat([xf_clean, xf_supports, xf_supports], ignore_index=True) if len(xf_supports) > 0 else xf_clean

    # Replay XNLI (with cross-script pairs) + hard negatives + FEVER in Stage 2 (prevents catastrophic forgetting!)
    n_replay = min(len(xf_balanced) * 3, len(xnli_sub))
    replay_xnli = xnli_sub.sample(n=n_replay, random_state=SEED + 1)
    replay_hn = hard_neg_df.sample(n=min(len(xf_balanced), len(hard_neg_df)), random_state=SEED + 2) if len(hard_neg_df) else hard_neg_df
    replay_fever = fever_df.sample(n=min(len(xf_balanced), len(fever_df)), random_state=SEED + 3) if len(fever_df) else fever_df

    stage2_df = (
        pd.concat([xf_balanced, replay_xnli, replay_hn, replay_fever], ignore_index=True)
        .sample(frac=1.0, random_state=SEED)
        .reset_index(drop=True)
    )

    # 5) Blended Reranked top-1 Validation frame (matches deployment distribution!)
    val_all = pd.concat([xnli_val, xf_val], ignore_index=True)
    val_df = val_all[["id", "claim", "evidence", "label", "lang", "source"]].copy()
    val_df["evidence"] = [
        val_top1_map.get(str(rid)) or _clean_evidence_text(str(orig).split(" ||| ")[0])
        for rid, orig in zip(val_df["id"], val_df["evidence"])
    ]
    print(f"[V2-DATA] Stage 1 rows: {len(stage1_df):,} | Stage 2 rows: {len(stage2_df):,} | Blended Val rows: {len(val_df):,}")
    return stage1_df, stage2_df, val_df


class _V2Dataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: Any) -> None:
        self.encodings = tokenize_claim_evidence(
            tokenizer,
            df["claim"].astype(str).tolist(),
            df["evidence"].astype(str).tolist(),
            max_length=MAX_VERIFIER_LEN,
            padding=False,
        )
        self.labels = df["label"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


class _NaNGuard(TrainerCallback):
    def __init__(self) -> None:
        self.nan_triggered = False

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if not logs:
            return
        loss = logs.get("loss")
        if loss is not None and (math.isnan(float(loss)) or math.isinf(float(loss))):
            self.nan_triggered = True
            control.should_training_stop = True


class _SmoothedWeightedTrainer(Trainer):
    """Inverse-frequency class-weighted CrossEntropyLoss with label smoothing (never mutates inputs)."""

    def __init__(self, class_weights: torch.Tensor, label_smoothing: float = 0.05, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        **kwargs: Any,
    ) -> Any:
        labels = inputs["labels"]
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**model_inputs)
        logits = outputs.get("logits") if isinstance(outputs, dict) else outputs.logits
        weights = self.class_weights.to(device=logits.device, dtype=torch.float32)
        loss_fct = nn.CrossEntropyLoss(weight=weights, label_smoothing=self.label_smoothing)
        loss = loss_fct(logits.float().view(-1, 3), labels.long().view(-1))
        return (loss, outputs) if return_outputs else loss


def _compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def _class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.maximum(np.bincount(labels.astype(int), minlength=3).astype(np.float32), 1.0)
    w = counts.sum() / (3.0 * counts)
    w = np.clip(w / w.mean(), 0.5, 2.5)
    return torch.tensor(w, dtype=torch.float32)


def _train_stage(
    model_name_or_path: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    ckpt_dir: Path,
    precision_mode: str,
    epochs: int,
    lr: float,
    permute_mnli: bool = False,
) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path, num_labels=3, dtype=torch.float32
        )
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path, num_labels=3, torch_dtype=torch.float32
        )
    if permute_mnli:
        model = permute_mnli_head_to_polyverity(model)

    train_ds = _V2Dataset(train_df, tokenizer)
    val_ds = _V2Dataset(val_df, tokenizer)
    weights = _class_weights(train_df["label"].to_numpy())

    if precision_mode == "fp32":
        bs, grad_acc, use_bf16, use_fp16 = 8, 4, False, False
    elif precision_mode == "bf16":
        bs, grad_acc, use_bf16, use_fp16 = 16, 2, True, False
    else:
        bs, grad_acc, use_bf16, use_fp16 = 16, 2, False, True

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (bs * grad_acc)))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(0.08 * total_steps))
    eval_save_steps = min(500, max(100, steps_per_epoch // 2))

    args_kwargs: dict[str, Any] = {
        "output_dir": str(ckpt_dir),
        "learning_rate": lr,
        "num_train_epochs": epochs,
        "warmup_steps": warmup_steps,
        "per_device_train_batch_size": bs,
        "per_device_eval_batch_size": 64,
        "gradient_accumulation_steps": grad_acc,
        "weight_decay": 0.01,
        "logging_steps": 100,
        "save_steps": eval_save_steps,
        "eval_steps": eval_save_steps,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "seed": SEED,
        "report_to": "none",
        "dataloader_num_workers": 2,
    }
    try:
        t_args = TrainingArguments(eval_strategy="steps", save_strategy="steps", **args_kwargs)
    except TypeError:
        t_args = TrainingArguments(evaluation_strategy="steps", save_strategy="steps", **args_kwargs)

    trainer_params = inspect.signature(Trainer.__init__).parameters
    tok_kwarg = {"processing_class": tokenizer} if "processing_class" in trainer_params else {"tokenizer": tokenizer}
    nan_cb = _NaNGuard()

    trainer = _SmoothedWeightedTrainer(
        class_weights=weights,
        label_smoothing=0.05,
        model=model,
        args=t_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        **tok_kwarg,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=_compute_metrics,
        callbacks=[nan_cb],
    )
    print(f"[V2-TRAIN] src={model_name_or_path} | prec={precision_mode} | rows={len(train_df):,} | epochs={epochs} | lr={lr}")
    trainer.train()

    if nan_cb.nan_triggered:
        free_gpu(model, trainer)
        raise RuntimeError(f"NaN loss triggered in {precision_mode}")

    return trainer.model, tokenizer


def train_verifier_v2(
    paths: dict[str, Path],
    xnli_per_lang: int = 15_000,
    use_fever: bool = True,
    alpha_dense: float = 0.50,
    force: bool = False,
) -> None:
    """Train Verifier V2 (2-stage curriculum from MNLI-XNLI mDeBERTa-v3) to models/mdeberta_v2_best/."""
    target = paths["mdeberta_v2_dir"] / "config.json"
    if not force and target.exists() and target.stat().st_size > 0:
        print(f"[SKIP] Found existing Verifier V2 model: {paths['mdeberta_v2_dir']}")
        return

    stage1_df, stage2_df, val_df = _build_v2_training_frames(
        paths, xnli_per_lang=xnli_per_lang, use_fever=use_fever, alpha_dense=alpha_dense
    )
    prec = get_precision_flags()
    mode = "bf16" if prec["bf16"] else ("fp16" if prec["fp16"] else "fp32")

    s1_ckpt = paths["checkpoints_v2_dir"] / "stage1"
    s1_dir = paths["models_dir"] / "mdeberta_v2_stage1"
    s2_ckpt = paths["checkpoints_v2_dir"] / "stage2"
    s1_ckpt.mkdir(parents=True, exist_ok=True)
    s2_ckpt.mkdir(parents=True, exist_ok=True)

    # Stage 1
    if not force and (s1_dir / "config.json").exists():
        print(f"[SKIP] Found existing Stage 1 checkpoint: {s1_dir}")
    else:
        try:
            m1, tok1 = _train_stage(
                VERIFIER_V2_MODEL_NAME, stage1_df, val_df, s1_ckpt, mode, epochs=1, lr=1.2e-5, permute_mnli=True
            )
        except RuntimeError:
            print("[WARN] Stage 1 NaN in fp16; retrying in fp32...")
            m1, tok1 = _train_stage(
                VERIFIER_V2_MODEL_NAME, stage1_df, val_df, s1_ckpt / "fp32", "fp32", epochs=1, lr=1.2e-5, permute_mnli=True
            )
        m1.save_pretrained(s1_dir)
        tok1.save_pretrained(s1_dir)
        free_gpu(m1, tok1)

    # Stage 2
    try:
        m2, tok2 = _train_stage(
            str(s1_dir), stage2_df, val_df, s2_ckpt, mode, epochs=2, lr=1.0e-5, permute_mnli=False
        )
    except RuntimeError:
        print("[WARN] Stage 2 NaN in fp16; retrying in fp32...")
        try:
            m2, tok2 = _train_stage(
                str(s1_dir), stage2_df, val_df, s2_ckpt / "fp32", "fp32", epochs=2, lr=1.0e-5, permute_mnli=False
            )
        except RuntimeError:
            print(f"[WARN] Falling back to {FALLBACK_VERIFIER_MODEL_NAME}...")
            m2, tok2 = _train_stage(
                FALLBACK_VERIFIER_MODEL_NAME, stage2_df, val_df, s2_ckpt / "xlmr", mode, epochs=2, lr=1.5e-5, permute_mnli=False
            )

    m2.save_pretrained(paths["mdeberta_v2_dir"])
    tok2.save_pretrained(paths["mdeberta_v2_dir"])
    free_gpu(m2, tok2)
    print(f"[V2-TRAIN] Saved Verifier V2 to {paths['mdeberta_v2_dir']}")


# ---------------------------------------------------------------------------
# Stage D & E: Inference, Per-Language Calibration & Iterative Progression Report
# ---------------------------------------------------------------------------
def _predict_logits(
    model: Any,
    tokenizer: Any,
    claims: list[str],
    evidences: list[str],
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    dtype = get_torch_dtype() if device == "cuda" else torch.float32
    chunks: list[np.ndarray] = []
    for s in range(0, len(claims), batch_size):
        enc = tokenize_claim_evidence(
            tokenizer,
            claims[s : s + batch_size],
            evidences[s : s + batch_size],
            max_length=MAX_VERIFIER_LEN,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype, enabled=(device == "cuda")):
            chunks.append(model(**enc).logits.float().cpu().numpy())
    return np.vstack(chunks) if chunks else np.zeros((0, 3), dtype=np.float32)


def _predict_per_passage_logits(
    model: Any,
    tokenizer: Any,
    claims: list[str],
    ev_lists: list[list[str]],
    device: str,
    max_k: int = 3,
) -> np.ndarray:
    """Return raw logits array of shape (N, max_k, 3) with NaN for missing passages."""
    n = len(claims)
    out = np.full((n, max_k, 3), np.nan, dtype=np.float32)
    for k in range(max_k):
        idxs = [i for i, evs in enumerate(ev_lists) if len(evs) > k and evs[k]]
        if not idxs:
            continue
        k_logits = _predict_logits(
            model,
            tokenizer,
            [claims[i] for i in idxs],
            [_clean_evidence_text(ev_lists[i][k]) for i in idxs],
            device=device,
        )
        out[idxs, k, :] = k_logits
    return out


def _eval_row(
    stage_name: str,
    probs: np.ndarray,
    df: pd.DataFrame,
    tau: float,
) -> dict[str, Any]:
    y = df["label"].astype(int).to_numpy()
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    keep = confs >= tau
    ds = np.where(df["source"].str.startswith("xfact"), "X-FACT", "XNLI")
    xm = ds == "XNLI"
    xf = ds == "X-FACT"
    ru_xf = xf & (df["lang"].to_numpy() == "ru")

    ece_all, _ = compute_ece(probs, y, n_bins=ECE_NUM_BINS)

    # 4-language XNLI consistency
    grp = df.loc[xm, ["group_id", "lang"]].copy()
    grp["pred"] = preds[xm]
    full_g = grp.groupby("group_id")["lang"].nunique()
    full_g = set(full_g[full_g == 4].index)
    cons_4 = float(grp[grp["group_id"].isin(full_g)].groupby("group_id")["pred"].nunique().eq(1).mean()) if full_g else 0.0

    return {
        "stage": stage_name,
        "all_acc": float(accuracy_score(y, preds)),
        "all_macro_f1": float(f1_score(y, preds, average="macro", zero_division=0)),
        "xnli_acc": float(accuracy_score(y[xm], preds[xm])) if xm.any() else 0.0,
        "xnli_macro_f1": float(f1_score(y[xm], preds[xm], average="macro", zero_division=0)) if xm.any() else 0.0,
        "xfact_acc": float(accuracy_score(y[xf], preds[xf])) if xf.any() else 0.0,
        "xfact_macro_f1": float(f1_score(y[xf], preds[xf], average="macro", zero_division=0)) if xf.any() else 0.0,
        "xfact_ru_zeroshot_f1": float(f1_score(y[ru_xf], preds[ru_xf], average="macro", zero_division=0)) if ru_xf.any() else 0.0,
        "ece_15bin": float(ece_all),
        "tau": float(tau),
        "coverage_at_tau": float(keep.mean()),
        "selective_acc_at_tau": float(accuracy_score(y[keep], preds[keep])) if keep.any() else 0.0,
        "consistency_4lang": cons_4,
    }


def _plot_v2_progression(prog_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=300)
    stages = prog_df["stage"].tolist()
    x = np.arange(len(stages))
    w = 0.26

    axes[0].bar(x - w, prog_df["all_macro_f1"], width=w, label="Overall Macro-F1", color="#1F77B4")
    axes[0].bar(x, prog_df["xnli_macro_f1"], width=w, label="XNLI Macro-F1", color="#2CA02C")
    axes[0].bar(x + w, prog_df["xfact_macro_f1"], width=w, label="X-FACT Macro-F1", color="#E67E22")
    axes[0].set_title("Iterative Accuracy Progression (Macro-F1)", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stages, rotation=24, ha="right", fontsize=8)
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_ylabel("Macro-F1")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].plot(x, prog_df["consistency_4lang"] * 100.0, marker="o", linewidth=2.2, color="#1E8449", label="4-Lang Consistency (%)")
    axes[1].plot(x, prog_df["selective_acc_at_tau"] * 100.0, marker="s", linewidth=2.2, color="#2980B9", label="Selective Acc @ tau (%)")
    ax_ece = axes[1].twinx()
    ax_ece.plot(x, prog_df["ece_15bin"], marker="^", linestyle="--", linewidth=1.8, color="#C0392B", label="15-Bin ECE (lower better)")
    ax_ece.set_ylabel("15-Bin ECE", color="#C0392B")
    ax_ece.set_ylim(0.0, 0.30)

    axes[1].set_title("Cross-Lingual Consistency, Selective Accuracy & Calibration", fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(stages, rotation=24, ha="right", fontsize=8)
    axes[1].set_ylim(20.0, 100.0)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].grid(axis="y", alpha=0.3)

    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax_ece.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[V2-PLOT] Saved progression chart to {out_path}")


def main(
    force: bool = False,
    allow_cpu: bool = False,
    skip_train: bool = False,
    xnli_per_lang: int = 15_000,
    no_fever: bool = False,
) -> dict[str, Path]:
    mount_drive_if_colab()
    paths = ensure_dirs()
    set_seed(SEED)
    device = assert_gpu_available(allow_cpu=allow_cpu)

    import faiss
    from sentence_transformers import SentenceTransformer

    corpus_df = pd.read_parquet(paths["corpus"])
    xnli_val = pd.read_parquet(paths["xnli_val"])
    xnli_test = pd.read_parquet(paths["xnli_test"])
    xf_val = pd.read_parquet(paths["xfact_val"])
    xf_test = pd.read_parquet(paths["xfact_test"])
    ret_test_dense = pd.read_parquet(paths["retrieved_test"])

    # --- Stage A: Hybrid RRF + Cross-Encoder Reranking on Val & Test ---
    if force or not (paths["reranked_val"].exists() and paths["reranked_test"].exists()):
        faiss_index = faiss.read_index(str(paths["faiss_index"]))
        corpus_ids = np.load(paths["corpus_ids"], allow_pickle=True)
        with open(paths["bm25_pkl"], "rb") as f:
            bm25_bundle = pickle.load(f)

        bge_model = SentenceTransformer(
            BGE_MODEL_NAME,
            device=device,
            model_kwargs={"torch_dtype": get_torch_dtype() if device == "cuda" else torch.float32},
        )
        bge_model.max_seq_length = MAX_BGE_LEN
        reranker = CrossEncoderReranker(RERANKER_MODEL_NAME, device=device, lazy=False)

        rerank_val = build_reranked_split(
            "val", xnli_val, xf_val, corpus_df, faiss_index, corpus_ids, bm25_bundle,
            bge_model, reranker, paths["reranked_val"], device,
        )
        rerank_test = build_reranked_split(
            "test", xnli_test, xf_test, corpus_df, faiss_index, corpus_ids, bm25_bundle,
            bge_model, reranker, paths["reranked_test"], device,
        )
        reranker.unload()
        free_gpu(bge_model, faiss_index, bm25_bundle)
    else:
        rerank_val = pd.read_parquet(paths["reranked_val"])
        rerank_test = pd.read_parquet(paths["reranked_test"])

    # Tune dense vs cross-encoder blend weight on validation (0 GPU cost, reuses cached top-5 scores)
    alpha_dense = tune_dense_rerank_blend(paths, rerank_val)
    blended_val = apply_blended_rerank(rerank_val, alpha_dense=alpha_dense)
    blended_test = apply_blended_rerank(rerank_test, alpha_dense=alpha_dense)
    evaluate_reranker_gains(paths, ret_test_dense, rerank_test, ret_test_blended=blended_test)

    # --- Stage C: Train Verifier V2 (unless --skip-train) ---
    if not skip_train:
        train_verifier_v2(
            paths,
            xnli_per_lang=xnli_per_lang,
            use_fever=not no_fever,
            alpha_dense=alpha_dense,
            force=force,
        )

    # --- Stage B + D + E: Full Iterative Progression Evaluation ---
    full_val = pd.concat([xnli_val, xf_val], ignore_index=True)
    full_test = pd.concat([xnli_test, xf_test], ignore_index=True)

    dense_top3_map = {str(r.id): [t for t in json.loads(r.top5_texts)[:3] if t] for r in ret_test_dense.itertuples(index=False)}
    rerank_val_map = {str(r.id): [t for t in json.loads(r.top5_texts)[:3] if t] for r in blended_val.itertuples(index=False)}
    rerank_val_scores_map = {str(r.id): [float(x) for x in json.loads(r.top5_blended_scores)[:3]] for r in blended_val.itertuples(index=False)}
    rerank_test_map = {str(r.id): [t for t in json.loads(r.top5_texts)[:3] if t] for r in blended_test.itertuples(index=False)}
    rerank_test_scores_map = {str(r.id): [float(x) for x in json.loads(r.top5_blended_scores)[:3]] for r in blended_test.itertuples(index=False)}

    test_claims = full_test["claim"].astype(str).tolist()
    test_langs = full_test["lang"].astype(str).tolist()
    val_claims = full_val["claim"].astype(str).tolist()
    val_langs = full_val["lang"].astype(str).tolist()
    val_labels = full_val["label"].astype(int).to_numpy()

    dense_ev_lists = [dense_top3_map.get(str(i), [""]) for i in full_test["id"]]
    rerank_test_ev_lists = [rerank_test_map.get(str(i), [""]) for i in full_test["id"]]
    rerank_val_ev_lists = [rerank_val_map.get(str(i), [""]) for i in full_val["id"]]

    def _scores_mat(id_series: pd.Series, sc_map: dict[str, list[float]]) -> np.ndarray:
        mat = np.full((len(id_series), 3), np.nan, dtype=np.float64)
        for idx, rid in enumerate(id_series.astype(str)):
            vals = sc_map.get(rid, [])
            for k in range(min(3, len(vals))):
                mat[idx, k] = vals[k]
        return mat

    val_rscores = _scores_mat(full_val["id"], rerank_val_scores_map)
    test_rscores = _scores_mat(full_test["id"], rerank_test_scores_map)

    progression_rows: list[dict[str, Any]] = []

    # 1) Evaluate V1 model (baseline progression + Blended Reranker + Oracle Ceiling)
    v1_temp = float(load_json(paths["temperature_json"])["temperature"])
    v1_tau = float(load_json(paths["threshold_json"])["threshold"])
    v1_tok = AutoTokenizer.from_pretrained(paths["mdeberta_best_dir"])
    v1_model = AutoModelForSequenceClassification.from_pretrained(paths["mdeberta_best_dir"]).to(device)

    print("[V2-EVAL] Evaluating V1 (joined3, top1, +Blended Rerank top1, Oracle Gold)...")
    v1_j3_logits = _predict_logits(v1_model, v1_tok, test_claims, [" ||| ".join(e) for e in dense_ev_lists], device)
    progression_rows.append(_eval_row("1. V1 Dense joined3", softmax_np(v1_j3_logits, v1_temp), full_test, v1_tau))

    v1_t1_logits = _predict_logits(v1_model, v1_tok, test_claims, [_clean_evidence_text(e[0]) for e in dense_ev_lists], device)
    progression_rows.append(_eval_row("2. V1 Dense top1", softmax_np(v1_t1_logits, v1_temp), full_test, v1_tau))

    v1_val_rr_logits = _predict_logits(v1_model, v1_tok, val_claims, [_clean_evidence_text(e[0]) for e in rerank_val_ev_lists], device)
    v1_val_rr_probs = softmax_np(v1_val_rr_logits, v1_temp)

    v1_rr_logits = _predict_logits(v1_model, v1_tok, test_claims, [_clean_evidence_text(e[0]) for e in rerank_test_ev_lists], device)
    v1_rr_probs = softmax_np(v1_rr_logits, v1_temp)
    progression_rows.append(_eval_row("3. V1 + Blended Rerank top1", v1_rr_probs, full_test, v1_tau))

    gold_evs = [_clean_evidence_text(str(e).split(" ||| ")[0]) for e in full_test["evidence"]]
    v1_oracle_logits = _predict_logits(v1_model, v1_tok, test_claims, gold_evs, device)
    progression_rows.append(_eval_row("Diag: V1 Oracle Gold", softmax_np(v1_oracle_logits, v1_temp), full_test, v1_tau))
    free_gpu(v1_model, v1_tok)

    # 1b) Off-the-shelf MNLI-XNLI Zero-Shot Diagnostic (proves our 2-stage fine-tuning adds real gains!)
    print(f"[V2-EVAL] Evaluating zero-shot {VERIFIER_V2_MODEL_NAME} (head-permuted, before V2 fine-tuning)...")
    zs_tok = AutoTokenizer.from_pretrained(VERIFIER_V2_MODEL_NAME)
    zs_model = permute_mnli_head_to_polyverity(
        AutoModelForSequenceClassification.from_pretrained(VERIFIER_V2_MODEL_NAME)
    ).to(device)
    zs_val_logits = _predict_logits(zs_model, zs_tok, val_claims, [_clean_evidence_text(e[0]) for e in rerank_val_ev_lists], device)
    zs_temps = fit_per_language_temperatures(zs_val_logits, val_labels, val_langs)
    zs_val_probs = apply_per_language_temperature(zs_val_logits, val_langs, zs_temps)
    zs_thresh = select_abstention_threshold(zs_val_probs, val_labels, target_precision=ABSTENTION_TARGET_PRECISION)
    zs_test_logits = _predict_logits(zs_model, zs_tok, test_claims, [_clean_evidence_text(e[0]) for e in rerank_test_ev_lists], device)
    zs_test_probs = apply_per_language_temperature(zs_test_logits, test_langs, zs_temps)
    progression_rows.append(_eval_row("Diag: MNLI-XNLI Zero-Shot", zs_test_probs, full_test, zs_thresh["threshold"]))
    free_gpu(zs_model, zs_tok)

    # 2) Evaluate & Calibrate Verifier V2 (if trained)
    if (paths["mdeberta_v2_dir"] / "config.json").exists():
        v2_tok = AutoTokenizer.from_pretrained(paths["mdeberta_v2_dir"])
        v2_model = AutoModelForSequenceClassification.from_pretrained(paths["mdeberta_v2_dir"]).to(device)

        print("[V2-EVAL] Running Verifier V2 on blended reranked Validation (per-language LBFGS calibration)...")
        val_v2_per = _predict_per_passage_logits(v2_model, v2_tok, val_claims, rerank_val_ev_lists, device, max_k=3)
        val_top1_logits = val_v2_per[:, 0, :]

        # Per-language temperature scaling on validation top1 logits
        temps_top1 = fit_per_language_temperatures(val_top1_logits, val_labels, val_langs)
        val_top1_probs = apply_per_language_temperature(val_top1_logits, val_langs, temps_top1)
        thresh_top1 = select_abstention_threshold(val_top1_probs, val_labels, target_precision=ABSTENTION_TARGET_PRECISION)

        # Calibrated per-passage probs for weighted_top3 & recalibrated best3
        val_per_probs = np.full_like(val_v2_per, np.nan, dtype=np.float64)
        for k in range(3):
            valid_k = ~np.isnan(val_v2_per[:, k, 0])
            if valid_k.any():
                val_per_probs[valid_k, k, :] = apply_per_language_temperature(
                    val_v2_per[valid_k, k, :],
                    [val_langs[i] for i in np.where(valid_k)[0]],
                    temps_top1,
                )
        val_w3_probs = weighted_passage_pooling(val_per_probs, val_rscores, alpha=4.0)
        thresh_w3 = select_abstention_threshold(val_w3_probs, val_labels, target_precision=ABSTENTION_TARGET_PRECISION)

        # Recalibrate best3 by picking most confident passage logits on val and fitting per-language T on those logits
        val_max_conf_idx = np.nanargmax(np.nanmax(val_per_probs, axis=2), axis=1)
        val_best3_logits = val_v2_per[np.arange(len(full_val)), val_max_conf_idx]
        temps_best3 = fit_per_language_temperatures(val_best3_logits, val_labels, val_langs)
        val_best3_probs = apply_per_language_temperature(val_best3_logits, val_langs, temps_best3)
        thresh_best3 = select_abstention_threshold(val_best3_probs, val_labels, target_precision=ABSTENTION_TARGET_PRECISION)

        # Select best calibrated deployment mode on validation (highest Macro-F1 among modes with ECE <= 0.11)
        val_candidates = []
        for mode_name, vp, t_info, t_dict in [
            ("top1", val_top1_probs, thresh_top1, temps_top1),
            ("weighted_top3", val_w3_probs, thresh_w3, temps_top1),
            ("best3_recal", val_best3_probs, thresh_best3, temps_best3),
        ]:
            v_f1 = float(f1_score(val_labels, vp.argmax(1), average="macro", zero_division=0))
            v_ece, _ = compute_ece(vp, val_labels, n_bins=ECE_NUM_BINS)
            val_candidates.append((mode_name, v_f1, v_ece, t_info, t_dict))

        cal_ok = [c for c in val_candidates if c[2] <= 0.11] or val_candidates
        best_mode_name, best_vf1, best_vece, best_tinfo, best_tdict = sorted(cal_ok, key=lambda x: -x[1])[0]

        # Tune V1 + V2 calibrated ensemble weight on validation (ablation upper bound)
        val_best_v2_probs = {"top1": val_top1_probs, "weighted_top3": val_w3_probs, "best3_recal": val_best3_probs}[best_mode_name]
        best_w_v2, best_ens_vf1 = 0.80, -1.0
        for w_v2 in (0.60, 0.70, 0.75, 0.80, 0.85, 0.90):
            ens_vp = w_v2 * val_best_v2_probs + (1.0 - w_v2) * v1_val_rr_probs
            f1_e = float(f1_score(val_labels, ens_vp.argmax(1), average="macro", zero_division=0))
            if f1_e > best_ens_vf1:
                best_ens_vf1 = f1_e
                best_w_v2 = w_v2
        val_ens_probs = best_w_v2 * val_best_v2_probs + (1.0 - best_w_v2) * v1_val_rr_probs
        thresh_ens = select_abstention_threshold(val_ens_probs, val_labels, target_precision=ABSTENTION_TARGET_PRECISION)

        save_json(
            {
                "selected_mode": best_mode_name,
                "rerank_dense_weight": float(alpha_dense),
                "temperature": float(best_tdict["global"]),
                "per_lang_temperatures": best_tdict,
                "top1_temperatures": temps_top1,
                "best3_temperatures": temps_best3,
                "val_macro_f1": best_vf1,
                "val_ece": best_vece,
                "ensemble_v2_weight": float(best_w_v2),
            },
            paths["temperature_v2_json"],
        )
        save_json(
            {k: v for k, v in best_tinfo.items() if k != "curve"} | {"selected_mode": best_mode_name},
            paths["threshold_v2_json"],
        )
        print(
            f"[V2-CAL] Selected mode={best_mode_name} | alpha_dense={alpha_dense:.2f} | "
            f"Val Macro-F1={best_vf1:.4f} | Val ECE={best_vece:.4f} | Temps={best_tdict}"
        )

        # Run Verifier V2 on untouched Test set (Dense top1 + Blended Reranked top1/weighted3/best3 + Ensemble + Oracle)
        print("[V2-EVAL] Running Verifier V2 on untouched Test set (21,347 rows)...")
        test_v2_dense_logits = _predict_logits(v2_model, v2_tok, test_claims, [_clean_evidence_text(e[0]) for e in dense_ev_lists], device)
        test_v2_dense_cal = apply_per_language_temperature(test_v2_dense_logits, test_langs, temps_top1)

        test_v2_per = _predict_per_passage_logits(v2_model, v2_tok, test_claims, rerank_test_ev_lists, device, max_k=3)
        test_top1_logits = test_v2_per[:, 0, :]
        test_top1_uncal = softmax_np(test_top1_logits, 1.0)
        test_top1_cal = apply_per_language_temperature(test_top1_logits, test_langs, temps_top1)

        test_per_probs = np.full_like(test_v2_per, np.nan, dtype=np.float64)
        for k in range(3):
            valid_k = ~np.isnan(test_v2_per[:, k, 0])
            if valid_k.any():
                test_per_probs[valid_k, k, :] = apply_per_language_temperature(
                    test_v2_per[valid_k, k, :],
                    [test_langs[i] for i in np.where(valid_k)[0]],
                    temps_top1,
                )
        test_w3_cal = weighted_passage_pooling(test_per_probs, test_rscores, alpha=4.0)

        test_max_conf_idx = np.nanargmax(np.nanmax(test_per_probs, axis=2), axis=1)
        test_best3_logits = test_v2_per[np.arange(len(full_test)), test_max_conf_idx]
        test_best3_cal = apply_per_language_temperature(test_best3_logits, test_langs, temps_best3)

        best_test_probs = {
            "top1": test_top1_cal,
            "weighted_top3": test_w3_cal,
            "best3_recal": test_best3_cal,
        }[best_mode_name]
        test_ens_cal = best_w_v2 * best_test_probs + (1.0 - best_w_v2) * v1_rr_probs

        v2_oracle_logits = _predict_logits(v2_model, v2_tok, test_claims, gold_evs, device)
        v2_oracle_cal = apply_per_language_temperature(v2_oracle_logits, test_langs, temps_top1)

        progression_rows.append(_eval_row("4. V2 Dense top1", test_v2_dense_cal, full_test, thresh_top1["threshold"]))
        progression_rows.append(_eval_row("5. V2 + Blended Rerank top1", test_top1_cal, full_test, thresh_top1["threshold"]))
        progression_rows.append(_eval_row("6. V2 + Blended Rerank weighted3", test_w3_cal, full_test, thresh_w3["threshold"]))
        progression_rows.append(_eval_row("7. V2 + Blended Rerank best3_recal", test_best3_cal, full_test, thresh_best3["threshold"]))
        progression_rows.append(_eval_row(f"8. Calibrated V1+V2 Ensemble ({best_w_v2:.2f})", test_ens_cal, full_test, thresh_ens["threshold"]))
        progression_rows.append(_eval_row("Diag: V2 Oracle Gold", v2_oracle_cal, full_test, thresh_top1["threshold"]))

        # Per-language ECE before vs after per-language scaling
        y_te = full_test["label"].astype(int).to_numpy()
        ece_rows = []
        for scope_lbl, mask in [("ALL", np.ones(len(y_te), bool))] + [(lg, full_test["lang"].to_numpy() == lg) for lg in LANGS]:
            eb, _ = compute_ece(test_top1_uncal[mask], y_te[mask], n_bins=ECE_NUM_BINS)
            ea, _ = compute_ece(test_top1_cal[mask], y_te[mask], n_bins=ECE_NUM_BINS)
            ece_rows.append({"scope": scope_lbl, "ece_before": eb, "ece_after": ea, "temperature": temps_top1.get(scope_lbl, temps_top1["global"])})
        pd.DataFrame(ece_rows).to_csv(paths["results_dir"] / "v2_ece_per_lang.csv", index=False)

        # Per-class metrics for selected V2 mode
        ds_tags = np.where(full_test["source"].str.startswith("xfact"), "X-FACT", "XNLI")
        pc_rows = []
        for ds_name in ("XNLI", "X-FACT"):
            for lg in ["ALL"] + LANGS:
                m = ds_tags == ds_name
                if lg != "ALL":
                    m &= full_test["lang"].to_numpy() == lg
                if not m.any():
                    continue
                p, r, f, s = precision_recall_fscore_support(
                    y_te[m], best_test_probs[m].argmax(1), labels=[0, 1, 2], zero_division=0
                )
                for c in range(3):
                    pc_rows.append(
                        {"mode": f"v2_{best_mode_name}", "dataset": ds_name, "lang": lg, "class": LABEL_ID2STR[c],
                         "precision": float(p[c]), "recall": float(r[c]), "f1": float(f[c]), "support": int(s[c])}
                    )
        pd.DataFrame(pc_rows).to_csv(paths["results_dir"] / "v2_per_class_metrics.csv", index=False)
        free_gpu(v2_model, v2_tok)

    prog_df = pd.DataFrame(progression_rows)
    prog_df.to_csv(paths["results_dir"] / "v2_improvement_progression.csv", index=False)
    _plot_v2_progression(prog_df, paths["results_dir"] / "v2_progression_chart.png")

    pd.set_option("display.width", 220)
    print("\n================ V2 ITERATIVE IMPROVEMENT PROGRESSION ================")
    print(prog_df.round(4).to_string(index=False))
    print("\n[07] Complete.")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PolyVerity Step 07: Full V2 Accuracy Upgrade & Ablation")
    parser.add_argument("--force", action="store_true", help="Rebuild reranked caches and retrain V2 even if present")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU fallback for debugging")
    parser.add_argument("--skip-train", action="store_true", help="Run reranker + V1/Oracle diagnostics without training V2")
    parser.add_argument("--xnli-per-lang", type=int, default=15_000, help="XNLI rows per language for Stage 1 (default: 15000)")
    parser.add_argument("--no-fever", action="store_true", help="Skip optional FEVER Hugging Face download")
    args = parser.parse_args()
    main(
        force=args.force,
        allow_cpu=args.allow_cpu,
        skip_train=args.skip_train,
        xnli_per_lang=args.xnli_per_lang,
        no_fever=args.no_fever,
    )
