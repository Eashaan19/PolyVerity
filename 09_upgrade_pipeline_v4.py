"""09_upgrade_pipeline_v4.py — Single-Run, Non-Destructive V4 Accuracy Upgrade Pipeline (Target: 74%–76%+).

Shatters BOTH ceilings identified in V3 while keeping V1, V2, and V3 artifacts completely untouched:
  Stage A: Contrastive Domain-Adapted Dense Retriever (BGE-M3-V4 -> models/bge_m3_v4_best/)
    - Selective Top-12 layer unfreezing (layers 12-23 + pooler) with CLS pooling + L2 norm
    - Conflict-free batches (build_conflict_free_batches) eliminating XNLI multi-lang/multi-hyp collisions
    - Symmetric InfoNCE (tau=0.02) across all 80k XNLI pairs (all 3 classes) + 30% cross-script + 3x X-FACT
    - Val Recall@8 safety guard: saves weights ONLY when Val Recall@8 improves over Epoch 0 baseline.
  Stage B: V4 Corpus Index (index/bge_m3_v4.faiss) + 3-Way Hybrid RRF + Cross-Lingual Dedup (pool_k=16)
    - Fast bge-reranker-v2-m3 (max_length=256, bs=256 on L4/A100) -> Top-10 diverse passages cached to Drive.
  Stage C: Verifier V4 (MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 -> models/mdeberta_2mil7_v4_best/)
    - Standard (evidence, claim) order + dynamic label2id head permutation + 2-stage XNLI+X-FACT replay curriculum
    - Resumable Drive checkpoints + automatic Stage-1 fallback guard.
  Stage D: 3-Model Cross-Architecture Per-Passage Ensemble (V4-2mil7 + V2-mnli-xnli + V3-XLM-R-Large)
    - Enforces nei_ratio >= 0.85 so X-FACT NEI is protected; logs both leak-free V3-tuned and ensemble-tuned
      asymmetric decisive modes -> results/v4_*.csv & results/v4_progression_chart.png.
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

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    get_cosine_schedule_with_warmup,
)

import config as _pv_config

if not hasattr(_pv_config, "build_conflict_free_batches"):
    importlib.reload(_pv_config)

from config import (
    ABSTENTION_TARGET_PRECISION,
    BGE_MODEL_NAME,
    ECE_NUM_BINS,
    LABEL_ID2STR,
    LANGS,
    MAX_BGE_LEN,
    MAX_VERIFIER_LEN,
    RERANKER_MODEL_NAME,
    SEED,
    VERIFIER_V4_MODEL_NAME,
    CrossEncoderReranker,
    FastBM25Scorer,
    apply_per_language_temperature,
    assert_gpu_available,
    asymmetric_decisive_topk_aggregation,
    build_conflict_free_batches,
    compute_ece,
    deduplicate_candidate_indices,
    ensure_dirs,
    fit_per_language_temperatures,
    free_gpu,
    get_precision_flags,
    get_torch_dtype,
    load_json,
    mount_drive_if_colab,
    normalize_text,
    permute_mnli_head_to_polyverity,
    reciprocal_rank_fusion_multi,
    save_json,
    select_abstention_threshold,
    set_seed,
    softmax_np,
    strip_snippet_boilerplate,
    tokenize_evidence_claim,
)


def _unicode_tokens(text: str) -> list[str]:
    return re.findall(r"\w+", normalize_text(text).lower(), flags=re.UNICODE)


def _clean_evidence_text(text: str) -> str:
    """Strip leading scraped date stamps while preserving casing and punctuation for NLI."""
    s = normalize_text(text)
    s = re.sub(
        r"^(?:\d{1,2}\s+(?:de\s+)?[A-Za-zÀ-ÿ]+\.?(?:\s+de)?\s+\d{4}|"
        r"[A-Za-z]+\s+\d{1,2},\s*\d{4}|\d+\s+(?:day|days|hour|hours)\s+ago)\s*[—–-]\s*",
        "",
        s,
        flags=re.IGNORECASE,
    )
    return s.strip() or normalize_text(text)


def _encode_cls_l2(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: str,
    batch_size: int = 256,
    max_length: int = MAX_BGE_LEN,
    show_progress: bool = False,
) -> np.ndarray:
    """Encode texts with BGE-M3 CLS pooling + L2 normalization (matches native BGE-M3)."""
    model.eval()
    dtype = get_torch_dtype() if device == "cuda" else torch.float32
    chunks: list[np.ndarray] = []
    indices = range(0, len(texts), batch_size)
    if show_progress:
        try:
            from tqdm.auto import tqdm
            indices = tqdm(indices, desc="BGE-M3-V4 Encode", leave=False)
        except Exception:
            pass
    for start in indices:
        batch_txt = [normalize_text(t) for t in texts[start : start + batch_size]]
        enc = tokenizer(
            batch_txt,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype, enabled=(device == "cuda")):
            out = model(**enc)
            emb = F.normalize(out.last_hidden_state[:, 0].float(), p=2, dim=-1)
        chunks.append(emb.cpu().numpy().astype(np.float32))
    return np.vstack(chunks) if chunks else np.zeros((0, 1024), dtype=np.float32)


def _load_gold_sets_for_split(paths: dict[str, Path], df: pd.DataFrame) -> list[set[str]]:
    """Build gold_doc_id sets per query row (4 parallel XNLI translations or X-FACT gold snippets)."""
    xnli_gold_df = pd.read_parquet(paths["xnli_gold_doc_map"])
    xfact_gold_df = pd.read_parquet(paths["xfact_gold_doc_map"])

    group_to_all_docs: dict[str, set[str]] = {}
    for row in xnli_gold_df.itertuples(index=False):
        group_to_all_docs.setdefault(str(row.group_id), set()).add(str(row.gold_doc_id))
    xf_gold_map: dict[str, set[str]] = {
        str(row.id): set(json.loads(row.gold_doc_ids))
        for row in xfact_gold_df.itertuples(index=False)
    }

    gold_sets: list[set[str]] = []
    for rec in df.itertuples(index=False):
        is_xf = str(rec.source).startswith("xfact")
        g = xf_gold_map.get(str(rec.id), set()) if is_xf else group_to_all_docs.get(str(rec.group_id), set())
        gold_sets.append(g)
    return gold_sets


def _eval_retriever_val_sample(
    model: Any,
    tokenizer: Any,
    corpus_texts: list[str],
    doc_id_to_pos: dict[str, int],
    val_claims: list[str],
    val_gold_sets: list[set[str]],
    device: str,
) -> tuple[float, float, float]:
    """Encode full corpus + stratified Val sample and return (Recall@1, Recall@5, Recall@8)."""
    c_emb = _encode_cls_l2(model, tokenizer, corpus_texts, device, batch_size=256, max_length=256)
    q_emb = _encode_cls_l2(model, tokenizer, val_claims, device, batch_size=256, max_length=128)
    gold_pos_sets = [{doc_id_to_pos[d] for d in g if d in doc_id_to_pos} for g in val_gold_sets]

    c_t = torch.from_numpy(c_emb).to(device)
    r1_s, r5_s, r8_s, n_valid = 0.0, 0.0, 0.0, 0
    for s in range(0, len(q_emb), 256):
        q_t = torch.from_numpy(q_emb[s : s + 256]).to(device)
        sims = q_t @ c_t.T
        top8 = torch.topk(sims, k=min(8, c_t.shape[0]), dim=1).indices.cpu().tolist()
        for row_idxs, gpos in zip(top8, gold_pos_sets[s : s + 256]):
            if not gpos:
                continue
            r1_s += 1.0 if row_idxs[0] in gpos else 0.0
            r5_s += 1.0 if any(x in gpos for x in row_idxs[:5]) else 0.0
            r8_s += 1.0 if any(x in gpos for x in row_idxs[:8]) else 0.0
            n_valid += 1
    del c_t
    n = max(1, n_valid)
    return r1_s / n, r5_s / n, r8_s / n


# ---------------------------------------------------------------------------
# Stage A: Contrastive Domain-Adapted Dense Retriever (BGE-M3-V4)
# ---------------------------------------------------------------------------
def train_bge_m3_v4(
    paths: dict[str, Path],
    corpus_df: pd.DataFrame,
    xnli_val: pd.DataFrame,
    xf_val: pd.DataFrame,
    device: str,
    epochs: int = 2,
    lr: float = 2.0e-5,
    force: bool = False,
) -> None:
    """Contrastively fine-tune top-12 layers of BGE-M3 with conflict-free InfoNCE (CLS+L2)."""
    target = paths["bge_v4_dir"] / "config.json"
    meta_path = paths["bge_v4_dir"] / "v4_retriever_meta.json"
    if not force and target.exists() and target.stat().st_size > 0 and meta_path.exists():
        try:
            meta = load_json(meta_path)
            if (
                meta.get("backbone") == BGE_MODEL_NAME
                and int(meta.get("unfrozen_top_layers", 0)) == 12
                and meta.get("pooling") == "cls"
            ):
                print(f"[SKIP] Found up-to-date BGE-M3-V4 retriever: {paths['bge_v4_dir']}")
                return
        except Exception:
            pass

    xnli_train = pd.read_parquet(paths["xnli_train"])
    xnli_test = pd.read_parquet(paths["xnli_test"])
    xf_train = pd.read_parquet(paths["xfact_train"])

    assert len(set(xnli_train["group_id"].astype(str)) & set(xnli_val["group_id"].astype(str))) == 0, "Leakage: train overlaps val!"
    assert len(set(xnli_train["group_id"].astype(str)) & set(xnli_test["group_id"].astype(str))) == 0, "Leakage: train overlaps test!"

    # Build leak-free contrastive pairs with shared-premise group_keys (prevents false in-batch negatives!)
    en_prem_map: dict[str, str] = {}
    for rec in xnli_train[xnli_train["lang"] == "en"].itertuples(index=False):
        en_prem_map[str(rec.group_id)] = strip_snippet_boilerplate(rec.evidence)

    group_lang_ev: dict[str, dict[str, str]] = {}
    for rec in xnli_train.itertuples(index=False):
        group_lang_ev.setdefault(str(rec.group_id), {})[str(rec.lang)] = _clean_evidence_text(rec.evidence)

    rng = np.random.default_rng(SEED)
    pair_claims: list[str] = []
    pair_evidences: list[str] = []
    pair_group_keys: list[str] = []

    n_cross = 0
    for rec in xnli_train.itertuples(index=False):
        gid = str(rec.group_id)
        lg = str(rec.lang)
        ev = _clean_evidence_text(rec.evidence)
        if rng.random() < 0.30:
            alt_map = group_lang_ev.get(gid, {})
            other_langs = [x for x in alt_map.keys() if x != lg]
            if other_langs:
                ev = alt_map[other_langs[int(rng.integers(0, len(other_langs)))]]
                n_cross += 1
        gkey = en_prem_map.get(gid, gid)
        c_txt = normalize_text(rec.claim)
        if c_txt and ev:
            pair_claims.append(c_txt)
            pair_evidences.append(ev)
            pair_group_keys.append(gkey)

    # Upsample X-FACT train pairs 3x
    n_xf_added = 0
    for _ in range(3):
        for rec in xf_train.itertuples(index=False):
            c_txt = normalize_text(rec.claim)
            ev_raw = str(rec.evidence).split(" ||| ")[0]
            ev_txt = _clean_evidence_text(ev_raw)
            if c_txt and len(ev_txt) >= 12:
                pair_claims.append(c_txt)
                pair_evidences.append(ev_txt)
                pair_group_keys.append(str(rec.id))
                n_xf_added += 1

    print(
        f"[V4-RET] Contrastive train pairs: {len(pair_claims):,} "
        f"(XNLI all 3 classes w/ {n_cross:,} cross-script + {n_xf_added:,} X-FACT)"
    )

    # Prepare stratified 2,000-query Val sample for Recall@8 safety selection
    corpus_texts = corpus_df["text"].astype(str).tolist()
    doc_id_to_pos = {str(did): i for i, did in enumerate(corpus_df["doc_id"].astype(str))}
    val_xnli_sub = xnli_val.sample(n=min(1680, len(xnli_val)), random_state=SEED)
    val_eval_df = pd.concat([val_xnli_sub, xf_val], ignore_index=True)
    val_eval_claims = val_eval_df["claim"].astype(str).tolist()
    val_eval_gold = _load_gold_sets_for_split(paths, val_eval_df)

    # Load BAAI/bge-m3 and selectively unfreeze Top-12 layers (12-23 + pooler)
    tokenizer = AutoTokenizer.from_pretrained(BGE_MODEL_NAME)
    model = AutoModel.from_pretrained(BGE_MODEL_NAME, torch_dtype=torch.float32)

    for p in model.parameters():
        p.requires_grad = False
    trainable_params: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if any(f"encoder.layer.{i}." in name for i in range(12, 24)) or "pooler." in name:
            p.requires_grad = True
            trainable_params.append(p)
    assert len(trainable_params) > 0, "No trainable parameters selected in BGE-M3 top-12 layers!"

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()
    model.to(device)

    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[V4-RET] Trainable params: {n_trainable:,} / {n_total:,} ({100.0 * n_trainable / n_total:.1f}%)")

    prec = get_precision_flags()
    use_bf16 = prec["bf16"] and device == "cuda"
    use_fp16 = prec["fp16"] and device == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

    vram_gb = (
        float(torch.cuda.get_device_properties(0).total_memory) / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    if device == "cuda" and vram_gb >= 18.0:
        bs = 64
    elif device == "cuda":
        bs = 32
    else:
        bs = 16

    scaler = None
    if use_fp16:
        try:
            scaler = torch.amp.GradScaler("cuda")
        except Exception:
            scaler = torch.cuda.amp.GradScaler()

    batches_per_epoch = [
        build_conflict_free_batches(pair_group_keys, batch_size=bs, seed=SEED + ep)
        for ep in range(1, epochs + 1)
    ]
    total_steps = max(1, sum(len(b) for b in batches_per_epoch))
    warmup_steps = max(1, int(0.08 * total_steps))
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    # Epoch 0 baseline evaluation & initial safe save
    r1_0, r5_0, r8_0 = _eval_retriever_val_sample(
        model, tokenizer, corpus_texts, doc_id_to_pos, val_eval_claims, val_eval_gold, device
    )
    print(f"[V4-RET] Epoch 0 (Pretrained BGE-M3 Baseline) Val Sample -> R@1={r1_0:.4f} | R@5={r5_0:.4f} | R@8={r8_0:.4f}")
    best_r8 = r8_0
    epoch_logs = [{"epoch": 0, "recall@1": r1_0, "recall@5": r5_0, "recall@8": r8_0}]

    paths["bge_v4_dir"].mkdir(parents=True, exist_ok=True)
    model.save_pretrained(paths["bge_v4_dir"])
    tokenizer.save_pretrained(paths["bge_v4_dir"])

    tau_infonce = 0.02
    for ep, batches in enumerate(batches_per_epoch, start=1):
        model.train()
        running_loss = 0.0
        n_steps = 0
        t0 = time.perf_counter()

        for step_idx, b_idxs in enumerate(batches, start=1):
            q_txt = [pair_claims[i] for i in b_idxs]
            p_txt = [pair_evidences[i] for i in b_idxs]

            q_enc = tokenizer(q_txt, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            p_enc = tokenizer(p_txt, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=(use_bf16 or use_fp16)):
                q_emb = F.normalize(model(**q_enc).last_hidden_state[:, 0].float(), p=2, dim=-1)
                p_emb = F.normalize(model(**p_enc).last_hidden_state[:, 0].float(), p=2, dim=-1)
                logits = (q_emb @ p_emb.T) / tau_infonce
                labels = torch.arange(len(b_idxs), device=device)
                loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

            if not torch.isfinite(loss):
                continue

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
            scheduler.step()

            running_loss += float(loss.detach().cpu())
            n_steps += 1
            if step_idx % 200 == 0 or step_idx == len(batches):
                print(
                    f"[V4-RET] Epoch {ep}/{epochs} | Step {step_idx}/{len(batches)} | "
                    f"Loss={running_loss / max(1, n_steps):.4f} | LR={scheduler.get_last_lr()[0]:.2e} | "
                    f"{time.perf_counter() - t0:.0f}s"
                )

        r1, r5, r8 = _eval_retriever_val_sample(
            model, tokenizer, corpus_texts, doc_id_to_pos, val_eval_claims, val_eval_gold, device
        )
        epoch_logs.append({"epoch": ep, "recall@1": r1, "recall@5": r5, "recall@8": r8})
        print(f"[V4-RET] Epoch {ep} Val Sample -> R@1={r1:.4f} | R@5={r5:.4f} | R@8={r8:.4f} (best R@8={best_r8:.4f})")

        if r8 > best_r8:
            best_r8 = r8
            model.save_pretrained(paths["bge_v4_dir"])
            tokenizer.save_pretrained(paths["bge_v4_dir"])
            print(f"[V4-RET] New best BGE-M3-V4 checkpoint saved (Val R@8={best_r8:.4f})")

    save_json(
        {
            "backbone": BGE_MODEL_NAME,
            "unfrozen_top_layers": 12,
            "pooling": "cls",
            "batch_size": bs,
            "epochs": epochs,
            "tau": tau_infonce,
            "best_val_recall_at_8": float(best_r8),
            "epoch_logs": epoch_logs,
        },
        meta_path,
    )
    free_gpu(model, tokenizer, optimizer, scheduler)
    print(f"[V4-RET] Retriever stage complete -> {paths['bge_v4_dir']}")


# ---------------------------------------------------------------------------
# Stage B: V4 FAISS Index + 3-Way Hybrid RRF + Dedup + Reranking
# ---------------------------------------------------------------------------
def build_or_load_v4_faiss(
    paths: dict[str, Path],
    corpus_df: pd.DataFrame,
    bge_model: Any,
    bge_tok: Any,
    device: str,
    force: bool = False,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Build IndexFlatIP over corpus.parquet using BGE-M3-V4 CLS embeddings."""
    import faiss

    corpus_ids = np.load(paths["corpus_ids"], allow_pickle=True)
    idx_path = paths["faiss_index_v4"]

    if not force and idx_path.exists() and idx_path.stat().st_size > 0:
        faiss_idx = faiss.read_index(str(idx_path))
        if faiss_idx.ntotal == len(corpus_df):
            print(f"[SKIP] Found up-to-date V4 FAISS index: {idx_path} ({faiss_idx.ntotal:,} docs)")
            vecs = np.ascontiguousarray(faiss_idx.reconstruct_n(0, faiss_idx.ntotal), dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            return faiss_idx, vecs / np.maximum(norms, 1e-12), corpus_ids

    doc_text_map = dict(zip(corpus_df["doc_id"].astype(str), corpus_df["text"].astype(str)))
    ordered_texts = [doc_text_map.get(str(did), "") for did in corpus_ids.tolist()]

    print(f"[V4-INDEX] Encoding {len(ordered_texts):,} corpus passages with BGE-M3-V4...")
    t0 = time.perf_counter()
    vecs = _encode_cls_l2(
        bge_model, bge_tok, ordered_texts, device=device, batch_size=256, max_length=MAX_BGE_LEN, show_progress=True
    )
    vecs = np.ascontiguousarray(vecs, dtype=np.float32)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(idx_path))
    print(f"[V4-INDEX] Saved {idx_path} ({index.ntotal:,} vectors) in {time.perf_counter() - t0:.1f}s")
    return index, vecs, corpus_ids


def _batched_char_tfidf_topk(
    char_bundle: dict[str, Any] | None,
    claims: list[str],
    doc_id_to_pos: dict[str, int],
    k: int = 40,
    batch_size: int = 512,
) -> list[list[int]]:
    if char_bundle is None:
        return [[] for _ in claims]
    vec = char_bundle["vectorizer"]
    doc_mat = char_bundle["doc_matrix"]
    char_doc_ids = char_bundle["doc_ids"]
    pos_lut = np.asarray([doc_id_to_pos.get(str(d), -1) for d in char_doc_ids], dtype=np.int64)
    n_docs = doc_mat.shape[0]
    k_eff = min(k, n_docs)

    results: list[list[int]] = []
    for start in range(0, len(claims), batch_size):
        q_mat = vec.transform(claims[start : start + batch_size])
        sims = (q_mat @ doc_mat.T).toarray()
        for row in sims:
            if k_eff < n_docs:
                part = np.argpartition(-row, k_eff - 1)[:k_eff]
                order = part[np.argsort(-row[part])]
            else:
                order = np.argsort(-row)
            results.append([int(pos_lut[idx]) for idx in order if row[idx] > 0.0 and int(pos_lut[idx]) >= 0])
    return results


def _tune_dedup_threshold_on_val(
    raw_pools: list[list[int]],
    gold_sets: list[set[str]],
    corpus_ids: np.ndarray,
    unit_vecs: np.ndarray,
    norm_texts: list[str],
) -> float:
    print("[V4-DEDUP] Sweeping unsupervised cross-lingual cosine dedup threshold on Val RRF pools...")
    best_thr = 0.85
    best_key = (-1.0, -1.0, -1.0)
    for thr in (1.01, 0.92, 0.88, 0.85, 0.82, 0.78):
        r1_s, r5_s, r8_s, n_valid = 0.0, 0.0, 0.0, 0
        for pool, gold in zip(raw_pools, gold_sets):
            if not gold:
                continue
            deduped = deduplicate_candidate_indices(pool, unit_vecs, top_k=8, dedup_cosine=thr, norm_texts=norm_texts)
            dids = [str(corpus_ids[idx]) for idx in deduped]
            r1_s += 1.0 if (len(dids) >= 1 and dids[0] in gold) else 0.0
            r5_s += 1.0 if any(d in gold for d in dids[:5]) else 0.0
            r8_s += 1.0 if any(d in gold for d in dids[:8]) else 0.0
            n_valid += 1
        n = max(1, n_valid)
        r1, r5, r8 = r1_s / n, r5_s / n, r8_s / n
        tag = "OFF" if thr > 1.0 else f"{thr:.2f}"
        print(f"  dedup_cosine={tag:>4s} -> Val RRF Recall@1={r1:.4f} | Recall@5={r5:.4f} | Recall@8={r8:.4f}")
        key = (r8, r5, r1)
        if key > best_key:
            best_key = key
            best_thr = thr
    print(f"[V4-DEDUP] Selected dedup_cosine={best_thr:.2f} (Val R@8={best_key[0]:.4f})")
    return float(best_thr)


def build_v4_diverse_reranked_split(
    split_name: str,
    xnli_df: pd.DataFrame,
    xfact_df: pd.DataFrame,
    corpus_df: pd.DataFrame,
    faiss_index: Any,
    all_unit_vecs: np.ndarray,
    corpus_ids: np.ndarray,
    bm25_bundle: dict[str, Any],
    char_bundle: dict[str, Any] | None,
    bge_model: Any,
    bge_tok: Any,
    reranker: CrossEncoderReranker,
    out_path: Path,
    device: str,
    paths: dict[str, Path],
    dedup_cosine: float | None = None,
    pool_k: int = 16,
    save_k: int = 10,
) -> tuple[pd.DataFrame, float]:
    """Run BGE-M3-V4 3-way RRF -> cross-lingual dedup (pool_k=16) -> fast reranker -> Top-10 parquet."""
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"[SKIP] Found existing V4 reranked split: {out_path}")
        df_cached = pd.read_parquet(out_path)
        used_thr = float(df_cached["dedup_cosine"].iloc[0]) if "dedup_cosine" in df_cached.columns else (dedup_cosine or 0.85)
        return df_cached, used_thr

    combined = pd.concat([xnli_df, xfact_df], ignore_index=True)
    claims = combined["claim"].astype(str).tolist()
    n_rows = len(claims)

    doc_text_map = dict(zip(corpus_df["doc_id"].astype(str), corpus_df["text"].astype(str)))
    doc_lang_map = dict(zip(corpus_df["doc_id"].astype(str), corpus_df["lang"].astype(str)))
    doc_id_to_pos = {str(did): idx for idx, did in enumerate(corpus_ids.tolist())}
    norm_texts = [strip_snippet_boilerplate(doc_text_map.get(str(did), "")) for did in corpus_ids.tolist()]
    bm25_doc_ids = bm25_bundle["doc_ids"]

    print(f"[V4-RERANK] Encoding {n_rows:,} {split_name} claims with BGE-M3-V4...")
    q_emb = _encode_cls_l2(bge_model, bge_tok, claims, device=device, batch_size=256, max_length=MAX_BGE_LEN)
    _, dense_idxs_mat = faiss_index.search(q_emb, 60)

    print(f"[V4-RERANK] Computing BM25 top-40 & Char-TFIDF top-40 for {split_name}...")
    bm25_fast = FastBM25Scorer(bm25_bundle["bm25"])
    bm25_top40 = bm25_fast.topk_indices([_unicode_tokens(c) for c in claims], k=40)
    char_top40 = _batched_char_tfidf_topk(char_bundle, claims, doc_id_to_pos, k=40)

    raw_pools: list[list[int]] = []
    rrf_score_maps: list[dict[int, float]] = []
    for i in range(n_rows):
        d_idxs = [int(j) for j in dense_idxs_mat[i] if int(j) >= 0]
        b_idxs = [doc_id_to_pos[str(bm25_doc_ids[j])] for j in bm25_top40[i] if str(bm25_doc_ids[j]) in doc_id_to_pos]
        c_idxs = char_top40[i]
        fused, sc_map = reciprocal_rank_fusion_multi([d_idxs, b_idxs, c_idxs], weights=[1.0, 0.55, 0.55], top_k=80)
        raw_pools.append(fused)
        rrf_score_maps.append(sc_map)

    if dedup_cosine is None:
        val_gold_sets = _load_gold_sets_for_split(paths, combined)
        dedup_cosine = _tune_dedup_threshold_on_val(raw_pools, val_gold_sets, corpus_ids, all_unit_vecs, norm_texts)

    cand_pools = [
        deduplicate_candidate_indices(pool, all_unit_vecs, top_k=pool_k, dedup_cosine=dedup_cosine, norm_texts=norm_texts)
        for pool in raw_pools
    ]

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

    print(f"[V4-RERANK] Scoring {len(flat_q):,} diverse pairs (pool_k={pool_k}, dedup={dedup_cosine:.2f}, max_len=256)...")
    t0 = time.perf_counter()
    rerank_bs = 256 if (device == "cuda" and torch.cuda.get_device_properties(0).total_memory >= 18 * 1024**3) else 64
    raw_logits = reranker.score_pairs(flat_q, flat_p, batch_size=rerank_bs, max_length=256, normalize_sigmoid=False)
    sig_probs = (1.0 / (1.0 + np.exp(-np.clip(raw_logits, -30.0, 30.0)))).astype(np.float32)
    print(f"[V4-RERANK] Reranking finished in {time.perf_counter() - t0:.1f}s")

    out_rows: list[dict[str, Any]] = []
    for i, rec in enumerate(combined.itertuples(index=False)):
        s0, s1 = offsets[i]
        pool = cand_pools[i]
        pair_logits = raw_logits[s0:s1]
        pair_probs = sig_probs[s0:s1]

        pool_arr = np.asarray(pool, dtype=np.int64)
        exact_dense = (all_unit_vecs[pool_arr] @ q_emb[i]).astype(np.float32) if len(pool_arr) > 0 else np.zeros((0,), dtype=np.float32)
        rrf_vals = np.asarray([rrf_score_maps[i].get(pos, 0.0) for pos in pool], dtype=np.float32)
        rrf_norm = rrf_vals / max(float(rrf_vals.max()) if len(rrf_vals) else 1.0, 1e-6)

        prelim = 0.65 * exact_dense + 0.25 * pair_probs + 0.10 * rrf_norm
        order = np.argsort(-prelim)[:save_k]

        top_ids = [str(corpus_ids[pool[j]]) for j in order]
        out_rows.append(
            {
                "id": rec.id,
                "group_id": rec.group_id,
                "lang": rec.lang,
                "source": rec.source,
                "split": rec.split,
                "dedup_cosine": float(dedup_cosine),
                "top10_doc_ids": json.dumps(top_ids),
                "top10_texts": json.dumps([doc_text_map.get(did, "") for did in top_ids], ensure_ascii=False),
                "top10_langs": json.dumps([doc_lang_map.get(did, "en") for did in top_ids]),
                "top10_rerank_logits": json.dumps([float(pair_logits[j]) for j in order]),
                "top10_rerank_scores": json.dumps([float(pair_probs[j]) for j in order]),
                "top10_dense_scores": json.dumps([float(exact_dense[j]) for j in order]),
                "top10_rrf_scores": json.dumps([float(rrf_norm[j]) for j in order]),
            }
        )

    out_df = pd.DataFrame(out_rows)
    out_df.to_parquet(out_path, index=False)
    print(f"[V4-RERANK] Saved {out_path} ({len(out_df):,} rows)")
    return out_df, float(dedup_cosine)


def tune_v4_blend_weights(paths: dict[str, Path], rerank_val: pd.DataFrame) -> tuple[float, float, float]:
    """Grid-search (w_dense, w_rerank, w_rrf) on Val Top-10 diverse candidates (0 GPU cost)."""
    gold_sets = _load_gold_sets_for_split(paths, rerank_val)
    parsed = []
    for rec, gold in zip(rerank_val.itertuples(index=False), gold_sets):
        if not gold:
            continue
        parsed.append(
            (
                gold,
                json.loads(rec.top10_doc_ids),
                np.asarray(json.loads(rec.top10_dense_scores), dtype=np.float64),
                np.asarray(json.loads(rec.top10_rerank_scores), dtype=np.float64),
                np.asarray(json.loads(rec.top10_rrf_scores), dtype=np.float64),
            )
        )

    best_w = (0.75, 0.20, 0.05)
    best_key = (-1.0, -1.0)
    for w_d in (0.50, 0.65, 0.75, 0.85, 0.90):
        for w_rrf in (0.0, 0.05, 0.10, 0.15):
            w_r = round(1.0 - w_d - w_rrf, 4)
            if w_r < 0.0:
                continue
            r1_s, mrr_s = 0.0, 0.0
            for gold, ids, d_sc, r_sc, rrf_sc in parsed:
                sc = w_d * d_sc + w_r * r_sc + w_rrf * rrf_sc
                order = np.argsort(-sc)
                if ids[int(order[0])] in gold:
                    r1_s += 1.0
                for rk, idx in enumerate(order[:8], start=1):
                    if ids[int(idx)] in gold:
                        mrr_s += 1.0 / rk
                        break
            n = max(1, len(parsed))
            key = (r1_s / n, mrr_s / n)
            if key > best_key:
                best_key = key
                best_w = (float(w_d), float(w_r), float(w_rrf))

    print(
        f"[V4-BLEND] Tuned Val blend: w_dense={best_w[0]:.2f}, w_rerank={best_w[1]:.2f}, "
        f"w_rrf={best_w[2]:.2f} (Val R@1={best_key[0]:.4f}, MRR@8={best_key[1]:.4f})"
    )
    return best_w


def apply_v4_blended_rerank(df: pd.DataFrame, weights: tuple[float, float, float]) -> pd.DataFrame:
    w_d, w_r, w_rrf = weights
    rows_out: list[dict[str, Any]] = []
    for rec in df.itertuples(index=False):
        ids = json.loads(rec.top10_doc_ids)
        txts = json.loads(rec.top10_texts)
        lgs = json.loads(rec.top10_langs)
        r_logits = json.loads(rec.top10_rerank_logits)
        r_probs = json.loads(rec.top10_rerank_scores)
        d_scores = json.loads(rec.top10_dense_scores)
        rrf_scores = json.loads(rec.top10_rrf_scores)
        blended = [float(w_d * float(d) + w_r * float(r) + w_rrf * float(f)) for d, r, f in zip(d_scores, r_probs, rrf_scores)]
        order = np.argsort(-np.asarray(blended, dtype=np.float64)).tolist()
        rows_out.append(
            {
                "id": rec.id,
                "group_id": rec.group_id,
                "lang": rec.lang,
                "source": rec.source,
                "split": rec.split,
                "top10_doc_ids": json.dumps([ids[k] for k in order]),
                "top10_texts": json.dumps([txts[k] for k in order], ensure_ascii=False),
                "top10_langs": json.dumps([lgs[k] for k in order]),
                "top10_rerank_logits": json.dumps([r_logits[k] for k in order]),
                "top10_rerank_scores": json.dumps([r_probs[k] for k in order]),
                "top10_dense_scores": json.dumps([d_scores[k] for k in order]),
                "top10_rrf_scores": json.dumps([rrf_scores[k] for k in order]),
                "top10_blended_scores": json.dumps([blended[k] for k in order]),
            }
        )
    return pd.DataFrame(rows_out)


def evaluate_v4_retrieval(
    paths: dict[str, Path],
    ret_test_dense: pd.DataFrame,
    blended_v4_test: pd.DataFrame,
    v2_reranked_test: pd.DataFrame | None = None,
    v3_reranked_test: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compare Global Corpus Recall@1/5/8 and MRR@5/8 across V1, V2, V3, and V4."""
    gold_map_xnli: dict[str, set[str]] = {}
    xnli_gold_df = pd.read_parquet(paths["xnli_gold_doc_map"])
    for row in xnli_gold_df[xnli_gold_df["split"] == "test"].itertuples(index=False):
        gold_map_xnli.setdefault(str(row.group_id), set()).add(str(row.gold_doc_id))
    xfact_gold_df = pd.read_parquet(paths["xfact_gold_doc_map"])
    xf_gold_map: dict[str, set[str]] = {str(row.id): set(json.loads(row.gold_doc_ids)) for row in xfact_gold_df.itertuples(index=False)}

    def _eval_frame(df: pd.DataFrame, label: str, id_col: str) -> list[dict[str, Any]]:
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
                r1, r5, r8, mrr5, mrr8 = [], [], [], [], []
                for rec in sub.itertuples(index=False):
                    gold = gold_map_xnli.get(str(rec.group_id), set()) if ds_name == "XNLI" else xf_gold_map.get(str(rec.id), set())
                    if not gold:
                        continue
                    preds = json.loads(getattr(rec, id_col))
                    r1.append(1.0 if (len(preds) >= 1 and preds[0] in gold) else 0.0)
                    r5.append(1.0 if any(p in gold for p in preds[:5]) else 0.0)
                    r8.append(1.0 if any(p in gold for p in preds[:8]) else 0.0)
                    mrr5.append(next((1.0 / rk for rk, pid in enumerate(preds[:5], 1) if pid in gold), 0.0))
                    mrr8.append(next((1.0 / rk for rk, pid in enumerate(preds[:8], 1) if pid in gold), 0.0))
                if r1:
                    rows_out.append(
                        {
                            "retriever": label,
                            "dataset": ds_name,
                            "lang": lang,
                            "recall@1": float(np.mean(r1)),
                            "recall@5": float(np.mean(r5)),
                            "recall@8": float(np.mean(r8)),
                            "mrr@5": float(np.mean(mrr5)),
                            "mrr@8": float(np.mean(mrr8)),
                            "n_queries": len(r1),
                        }
                    )
        return rows_out

    frames = _eval_frame(ret_test_dense, "V1: BGE-M3 Dense (Top-5)", "top5_doc_ids")
    if v2_reranked_test is not None:
        frames += _eval_frame(v2_reranked_test, "V2: 2-Way RRF + Rerank (No Dedup, Top-5)", "top5_doc_ids")
    if v3_reranked_test is not None:
        frames += _eval_frame(v3_reranked_test, "V3: Off-the-Shelf BGE-M3 + 3-Way Dedup (Top-8)", "top10_doc_ids")
    frames += _eval_frame(blended_v4_test, "V4: Domain-Adapted BGE-M3-V4 + 3-Way Dedup (Top-8)", "top10_doc_ids")

    res_df = pd.DataFrame(frames)
    res_df.to_csv(paths["results_dir"] / "v4_reranker_metrics.csv", index=False)
    print("\n[V4-RERANK] Global Corpus Retrieval Progression (ALL languages):")
    print(res_df[res_df["lang"] == "ALL"].round(4).to_string(index=False))
    return res_df


# ---------------------------------------------------------------------------
# Stage C: Verifier V4 Training (mDeBERTa-v3-base-xnli-multilingual-nli-2mil7)
# ---------------------------------------------------------------------------
def _build_v4_training_frames(
    paths: dict[str, Path],
    val_df_raw: pd.DataFrame,
    blended_v4_val: pd.DataFrame,
    xnli_per_lang: int = 20_000,
    hard_neg_ratio: float = 0.05,
    cross_script_ratio: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    xnli_train = pd.read_parquet(paths["xnli_train"])
    xnli_val = pd.read_parquet(paths["xnli_val"])
    xnli_test = pd.read_parquet(paths["xnli_test"])
    xf_train = pd.read_parquet(paths["xfact_train"])
    ret_train = pd.read_parquet(paths["retrieved_train"])
    xnli_gold_df = pd.read_parquet(paths["xnli_gold_doc_map"])

    all_en_groups = xnli_train[xnli_train["lang"] == "en"]["group_id"].astype(str).unique()
    train_groups = all_en_groups[: min(xnli_per_lang, len(all_en_groups))]
    train_group_set = set(train_groups.tolist())

    assert len(train_group_set & set(xnli_val["group_id"].astype(str))) == 0, "Leakage: train overlaps val!"
    assert len(train_group_set & set(xnli_test["group_id"].astype(str))) == 0, "Leakage: train overlaps test!"

    group_gold_ids: dict[str, set[str]] = {}
    for row in xnli_gold_df.itertuples(index=False):
        group_gold_ids.setdefault(str(row.group_id), set()).add(str(row.gold_doc_id))

    train_ret_map: dict[str, list[tuple[str, str]]] = {}
    for row in ret_train.itertuples(index=False):
        try:
            dids = json.loads(row.top5_doc_ids)
            txts = json.loads(row.top5_texts)
            train_ret_map[str(row.id)] = [(str(d), str(t)) for d, t in zip(dids, txts) if t]
        except Exception:
            train_ret_map[str(row.id)] = []

    val_top1_map: dict[str, str] = {}
    for row in blended_v4_val.itertuples(index=False):
        try:
            txts = [t for t in json.loads(row.top10_texts) if t]
            val_top1_map[str(row.id)] = _clean_evidence_text(txts[0]) if txts else ""
        except Exception:
            val_top1_map[str(row.id)] = ""

    xnli_sub_full = xnli_train[xnli_train["group_id"].astype(str).isin(train_group_set)][
        ["id", "group_id", "claim", "evidence", "label", "lang", "source"]
    ].copy()
    xnli_sub_full["evidence"] = xnli_sub_full["evidence"].map(_clean_evidence_text)

    rng = np.random.default_rng(SEED)
    group_lang_ev: dict[str, dict[str, str]] = {}
    for rec in xnli_sub_full.itertuples(index=False):
        group_lang_ev.setdefault(str(rec.group_id), {})[str(rec.lang)] = str(rec.evidence)

    swapped_evs: list[str] = []
    n_cross = 0
    for rec in xnli_sub_full.itertuples(index=False):
        ev = str(rec.evidence)
        if rng.random() < cross_script_ratio:
            alt_map = group_lang_ev.get(str(rec.group_id), {})
            other_langs = [lg for lg in alt_map.keys() if lg != str(rec.lang)]
            if other_langs:
                ev = alt_map[other_langs[int(rng.integers(0, len(other_langs)))]]
                n_cross += 1
        swapped_evs.append(ev)

    xnli_sub = xnli_sub_full[["claim", "evidence", "label", "lang", "source"]].copy()
    xnli_sub["evidence"] = swapped_evs
    print(f"[V4-DATA] XNLI Stage 1: {len(xnli_sub):,} rows ({n_cross:,} cross-script paired)")

    hard_neg_rows: list[dict[str, Any]] = []
    eligible_ids = set(train_ret_map.keys())
    xnli_elig = xnli_sub_full[xnli_sub_full["id"].astype(str).isin(eligible_ids)]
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
                        "label": 2,
                        "lang": str(rec.lang),
                        "source": "hard_neg_retrieval",
                    }
                )
    hard_neg_df = pd.DataFrame(hard_neg_rows, columns=["claim", "evidence", "label", "lang", "source"])
    stage1_df = pd.concat([xnli_sub, hard_neg_df], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    xf_clean = xf_train[["id", "claim", "evidence", "label", "lang", "source"]].copy()
    xf_evs: list[str] = []
    for rec in xf_clean.itertuples(index=False):
        cands = train_ret_map.get(str(rec.id), [])
        xf_evs.append(_clean_evidence_text(cands[0][1]) if cands else _clean_evidence_text(str(rec.evidence).split(" ||| ")[0]))
    xf_clean["evidence"] = xf_evs
    xf_clean = xf_clean[["claim", "evidence", "label", "lang", "source"]]

    xf_supports = xf_clean[xf_clean["label"] == 0]
    xf_balanced = pd.concat([xf_clean, xf_supports, xf_supports], ignore_index=True) if len(xf_supports) > 0 else xf_clean
    replay_xnli = xnli_sub.sample(n=min(len(xf_balanced) * 5, len(xnli_sub)), random_state=SEED + 21)
    replay_hn = hard_neg_df.sample(n=min(max(1, len(xf_balanced) // 4), len(hard_neg_df)), random_state=SEED + 22) if len(hard_neg_df) else hard_neg_df
    stage2_df = pd.concat([xf_balanced, replay_xnli, replay_hn], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    val_df = val_df_raw[["id", "claim", "evidence", "label", "lang", "source"]].copy()
    val_df["evidence"] = [
        val_top1_map.get(str(rid)) or _clean_evidence_text(str(orig).split(" ||| ")[0])
        for rid, orig in zip(val_df["id"], val_df["evidence"])
    ]
    print(f"[V4-DATA] Stage 1: {len(stage1_df):,} | Stage 2: {len(stage2_df):,} | Val: {len(val_df):,}")
    return stage1_df, stage2_df, val_df


class _V4Dataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: Any) -> None:
        self.encodings = tokenize_evidence_claim(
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
        if logs and logs.get("loss") is not None:
            val = float(logs["loss"])
            if math.isnan(val) or math.isinf(val):
                self.nan_triggered = True
                control.should_training_stop = True


class _SmoothedWeightedTrainer(Trainer):
    def __init__(self, class_weights: torch.Tensor, label_smoothing: float = 0.05, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing

    def compute_loss(self, model: nn.Module, inputs: dict[str, Any], return_outputs: bool = False, **kwargs: Any) -> Any:
        labels = inputs["labels"]
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**model_inputs)
        logits = outputs.get("logits") if isinstance(outputs, dict) else outputs.logits
        weights = self.class_weights.to(device=logits.device, dtype=torch.float32)
        loss = nn.CrossEntropyLoss(weight=weights, label_smoothing=self.label_smoothing)(logits.float().view(-1, 3), labels.long().view(-1))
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


def _train_v4_verifier_stage(
    model_name_or_path: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    ckpt_dir: Path,
    precision_mode: str,
    epochs: int,
    lr: float,
    permute_mnli: bool = False,
) -> tuple[Any, Any, float]:
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path, num_labels=3, dtype=torch.float32)
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path, num_labels=3, torch_dtype=torch.float32)
    if permute_mnli:
        model = permute_mnli_head_to_polyverity(model)

    train_ds = _V4Dataset(train_df, tokenizer)
    val_ds = _V4Dataset(val_df, tokenizer)
    weights = _class_weights(train_df["label"].to_numpy())

    if precision_mode == "bf16":
        bs, grad_acc, use_bf16, use_fp16 = 16, 2, True, False
    elif precision_mode == "fp16":
        bs, grad_acc, use_bf16, use_fp16 = 16, 2, False, True
    else:
        bs, grad_acc, use_bf16, use_fp16 = 8, 4, False, False

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (bs * grad_acc)))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(0.08 * total_steps))
    eval_save_steps = min(500, max(150, steps_per_epoch // 3))

    args_kwargs: dict[str, Any] = {
        "output_dir": str(ckpt_dir),
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "num_train_epochs": epochs,
        "warmup_steps": warmup_steps,
        "per_device_train_batch_size": bs,
        "per_device_eval_batch_size": 64,
        "gradient_accumulation_steps": grad_acc,
        "max_grad_norm": 1.0,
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
    last_ckpt = None
    if Path(ckpt_dir).is_dir():
        from transformers.trainer_utils import get_last_checkpoint
        last_ckpt = get_last_checkpoint(str(ckpt_dir))
        if last_ckpt:
            print(f"[V4-TRAIN] Resuming from {last_ckpt}")
    print(f"[V4-TRAIN] src={model_name_or_path} | prec={precision_mode} | rows={len(train_df):,} | epochs={epochs} | lr={lr}")
    trainer.train(resume_from_checkpoint=last_ckpt)

    if nan_cb.nan_triggered:
        free_gpu(model, trainer)
        raise RuntimeError(f"NaN loss triggered in {precision_mode}")

    eval_out = trainer.evaluate()
    best_f1 = float(eval_out.get("eval_macro_f1", 0.0))
    print(f"[V4-TRAIN] Best Val Macro-F1={best_f1:.4f} | Acc={eval_out.get('eval_accuracy', 0.0):.4f}")
    return trainer.model, tokenizer, best_f1


def train_verifier_v4(
    paths: dict[str, Path],
    val_df_raw: pd.DataFrame,
    blended_v4_val: pd.DataFrame,
    backbone_name: str = VERIFIER_V4_MODEL_NAME,
    xnli_per_lang: int = 20_000,
    hard_neg_ratio: float = 0.05,
    force: bool = False,
) -> None:
    """Train Verifier V4 (mDeBERTa-v3-base-2mil7) with (evidence, claim) order + head swap."""
    target = paths["mdeberta_v4_dir"] / "config.json"
    meta_path = paths["mdeberta_v4_dir"] / "v4_meta.json"
    if not force and target.exists() and target.stat().st_size > 0 and meta_path.exists():
        try:
            meta = load_json(meta_path)
            if meta.get("backbone") == backbone_name and meta.get("nli_pair_order") == "evidence_claim":
                print(f"[SKIP] Found up-to-date Verifier V4 model ({backbone_name}): {paths['mdeberta_v4_dir']}")
                return
        except Exception:
            pass

    stage1_df, stage2_df, val_df = _build_v4_training_frames(
        paths, val_df_raw=val_df_raw, blended_v4_val=blended_v4_val,
        xnli_per_lang=xnli_per_lang, hard_neg_ratio=hard_neg_ratio,
    )
    prec = get_precision_flags()
    mode = "bf16" if prec["bf16"] else ("fp16" if prec["fp16"] else "fp32")

    s1_ckpt = paths["checkpoints_v4_dir"] / "stage1_v4"
    s1_dir = paths["models_dir"] / "mdeberta_2mil7_v4_stage1"
    s1_meta = s1_dir / "v4_meta.json"
    s2_ckpt = paths["checkpoints_v4_dir"] / "stage2_v4"
    s1_ckpt.mkdir(parents=True, exist_ok=True)
    s2_ckpt.mkdir(parents=True, exist_ok=True)

    s1_ok, s1_val_f1 = False, 0.0
    if not force and (s1_dir / "config.json").exists() and s1_meta.exists():
        try:
            m1_meta = load_json(s1_meta)
            s1_ok = m1_meta.get("backbone") == backbone_name and m1_meta.get("nli_pair_order") == "evidence_claim"
            s1_val_f1 = float(m1_meta.get("val_macro_f1", 0.0))
        except Exception:
            s1_ok = False

    if s1_ok:
        print(f"[SKIP] Found up-to-date V4 Stage 1 checkpoint (Val F1={s1_val_f1:.4f}): {s1_dir}")
    else:
        try:
            m1, tok1, s1_val_f1 = _train_v4_verifier_stage(
                backbone_name, stage1_df, val_df, s1_ckpt, mode, epochs=1, lr=1.0e-5, permute_mnli=True
            )
        except RuntimeError:
            print("[WARN] Stage 1 failed in mixed precision; retrying in fp32...")
            m1, tok1, s1_val_f1 = _train_v4_verifier_stage(
                backbone_name, stage1_df, val_df, s1_ckpt / "fp32", "fp32", epochs=1, lr=1.0e-5, permute_mnli=True
            )
        m1.save_pretrained(s1_dir)
        tok1.save_pretrained(s1_dir)
        save_json({"backbone": backbone_name, "nli_pair_order": "evidence_claim", "val_macro_f1": s1_val_f1}, s1_meta)
        free_gpu(m1, tok1)

    try:
        m2, tok2, s2_val_f1 = _train_v4_verifier_stage(
            str(s1_dir), stage2_df, val_df, s2_ckpt, mode, epochs=1, lr=6.0e-6, permute_mnli=False
        )
    except RuntimeError:
        print("[WARN] Stage 2 failed in mixed precision; retrying in fp32...")
        m2, tok2, s2_val_f1 = _train_v4_verifier_stage(
            str(s1_dir), stage2_df, val_df, s2_ckpt / "fp32", "fp32", epochs=1, lr=6.0e-6, permute_mnli=False
        )

    if s1_val_f1 > 0.0 and s2_val_f1 < (s1_val_f1 - 0.008):
        print(f"[V4-GUARD] Stage 2 Val F1 ({s2_val_f1:.4f}) dipped below Stage 1 ({s1_val_f1:.4f}); keeping Stage 1!")
        free_gpu(m2, tok2)
        m_best = AutoModelForSequenceClassification.from_pretrained(s1_dir)
        tok_best = AutoTokenizer.from_pretrained(s1_dir)
        final_f1, used_stage = s1_val_f1, "stage1"
    else:
        m_best, tok_best, final_f1, used_stage = m2, tok2, s2_val_f1, "stage2"

    m_best.save_pretrained(paths["mdeberta_v4_dir"])
    tok_best.save_pretrained(paths["mdeberta_v4_dir"])
    save_json(
        {
            "backbone": backbone_name,
            "nli_pair_order": "evidence_claim",
            "selected_stage": used_stage,
            "stage1_val_macro_f1": s1_val_f1,
            "stage2_val_macro_f1": s2_val_f1,
            "val_macro_f1": final_f1,
        },
        meta_path,
    )
    free_gpu(m_best, tok_best)
    print(f"[V4-TRAIN] Saved Verifier V4 ({backbone_name}, {used_stage}) to {paths['mdeberta_v4_dir']}")


# ---------------------------------------------------------------------------
# Stage D: Scoring, Clean Calibration, 3-Model Ensemble & Evaluation
# ---------------------------------------------------------------------------
def _predict_logits(model: Any, tokenizer: Any, claims: list[str], evidences: list[str], device: str, batch_size: int = 64) -> np.ndarray:
    model.eval()
    dtype = get_torch_dtype() if device == "cuda" else torch.float32
    chunks: list[np.ndarray] = []
    for s in range(0, len(claims), batch_size):
        enc = tokenize_evidence_claim(
            tokenizer, claims[s : s + batch_size], evidences[s : s + batch_size],
            max_length=MAX_VERIFIER_LEN, padding=True, return_tensors="pt",
        ).to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype, enabled=(device == "cuda")):
            chunks.append(model(**enc).logits.float().cpu().numpy())
    return np.vstack(chunks) if chunks else np.zeros((0, 3), dtype=np.float32)


def _predict_per_passage_logits(model: Any, tokenizer: Any, claims: list[str], ev_lists: list[list[str]], device: str, max_k: int = 8, batch_size: int = 64) -> np.ndarray:
    out = np.full((len(claims), max_k, 3), np.nan, dtype=np.float32)
    for k in range(max_k):
        idxs = [i for i, evs in enumerate(ev_lists) if len(evs) > k and evs[k]]
        if not idxs:
            continue
        out[idxs, k, :] = _predict_logits(
            model, tokenizer, [claims[i] for i in idxs], [_clean_evidence_text(ev_lists[i][k]) for i in idxs],
            device=device, batch_size=batch_size,
        )
    return out


def _calibrate_per_passage(per_k_logits: np.ndarray, langs: list[str], temps: dict[str, float]) -> np.ndarray:
    per_k_probs = np.full_like(per_k_logits, np.nan, dtype=np.float64)
    for k in range(per_k_logits.shape[1]):
        valid_k = ~np.isnan(per_k_logits[:, k, 0])
        if valid_k.any():
            per_k_probs[valid_k, k, :] = apply_per_language_temperature(
                per_k_logits[valid_k, k, :], [langs[i] for i in np.where(valid_k)[0]], temps
            )
    return per_k_probs


def _safe_top1(per8_probs: np.ndarray) -> np.ndarray:
    arr = np.asarray(per8_probs[:, 0, :], dtype=np.float64).copy()
    bad = np.isnan(arr).any(axis=-1)
    if bad.any():
        arr[bad] = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    return arr


def _fast_asym_preds(probs_arr: np.ndarray, scores_arr: np.ndarray, gamma_sup: float, gamma_ref: float, beta: float, nei_ratio: float, max_k: int) -> np.ndarray:
    p = probs_arr[:, :max_k, :]
    s = scores_arr[:, :max_k]
    valid = (~np.isnan(p).any(axis=-1)) & np.isfinite(s)
    w = np.clip(np.where(valid, s, 0.05), 0.05, 1.0)
    u = np.power(w, beta) if beta > 0.0 else np.ones_like(w)

    p0 = np.where(valid, p[:, :, 0], 0.0)
    p1 = np.where(valid, p[:, :, 1], 0.0)
    p2 = np.where(valid, p[:, :, 2], 0.0)

    sup_sc = np.where(valid & (p0 >= nei_ratio * p2), u * p0, -1.0)
    ref_sc = np.where(valid & (p1 >= nei_ratio * p2), u * p1, -1.0)
    best_sup = np.max(sup_sc, axis=1)
    best_ref = np.max(ref_sc, axis=1)

    g_sup = max(float(gamma_sup), 1e-6)
    g_ref = max(float(gamma_ref), 1e-6)
    sup_hit = best_sup >= g_sup
    ref_hit = best_ref >= g_ref

    preds = np.full(len(p), 2, dtype=np.int64)
    preds[sup_hit & (~ref_hit)] = 0
    preds[ref_hit & (~sup_hit)] = 1
    both = sup_hit & ref_hit
    preds[both] = np.where((best_sup[both] / g_sup) >= (best_ref[both] / g_ref), 0, 1)
    return preds


def _macro_f1_3class(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1_sum = 0.0
    for c in (0, 1, 2):
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        denom = 2.0 * tp + fp + fn
        f1_sum += (2.0 * tp / denom) if denom > 0.0 else 0.0
    return f1_sum / 3.0


def tune_asymmetric_decisive_params(cal_probs: np.ndarray, cal_scores: np.ndarray, cal_labels: np.ndarray, tag: str = "Val") -> dict[str, Any]:
    """Coarse-to-fine sweep with nei_ratio >= 0.85 guard so X-FACT NEI is protected."""
    t0 = time.perf_counter()
    best_cfg: dict[str, Any] = {
        "max_k": 8, "beta": 0.50, "nei_ratio": 0.95, "gamma_sup": 0.35, "gamma_ref": 0.28, "val_macro_f1": -1.0, "val_acc": -1.0
    }
    for max_k in (5, 8):
        k_eff = min(max_k, cal_probs.shape[1])
        for beta in (0.0, 0.25, 0.50, 0.75, 1.0):
            for nei_ratio in (0.85, 0.95, 1.05, 1.15):
                for g_sup in (0.25, 0.35, 0.45, 0.55, 0.65):
                    for g_ref in (0.20, 0.30, 0.40, 0.50, 0.60):
                        preds = _fast_asym_preds(cal_probs, cal_scores, g_sup, g_ref, beta, nei_ratio, k_eff)
                        f1 = _macro_f1_3class(cal_labels, preds)
                        if f1 > best_cfg["val_macro_f1"]:
                            best_cfg = {
                                "max_k": int(k_eff), "beta": float(beta), "nei_ratio": float(nei_ratio),
                                "gamma_sup": float(g_sup), "gamma_ref": float(g_ref),
                                "val_macro_f1": f1, "val_acc": float(np.mean(cal_labels == preds)),
                            }

    gs0, gr0 = best_cfg["gamma_sup"], best_cfg["gamma_ref"]
    for ds in (-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06):
        for dr in (-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06):
            gs = round(max(0.10, min(0.85, gs0 + ds)), 3)
            gr = round(max(0.10, min(0.85, gr0 + dr)), 3)
            preds = _fast_asym_preds(cal_probs, cal_scores, gs, gr, best_cfg["beta"], best_cfg["nei_ratio"], best_cfg["max_k"])
            f1 = _macro_f1_3class(cal_labels, preds)
            if f1 > best_cfg["val_macro_f1"]:
                best_cfg["gamma_sup"] = float(gs)
                best_cfg["gamma_ref"] = float(gr)
                best_cfg["val_macro_f1"] = f1
                best_cfg["val_acc"] = float(np.mean(cal_labels == preds))

    print(
        f"[V4-ASYM:{tag}] {time.perf_counter() - t0:.1f}s -> k={best_cfg['max_k']}, beta={best_cfg['beta']:.2f}, "
        f"nei_ratio={best_cfg['nei_ratio']:.2f}, g_sup={best_cfg['gamma_sup']:.3f}, g_ref={best_cfg['gamma_ref']:.3f} | "
        f"Val F1={best_cfg['val_macro_f1']:.4f}, Acc={best_cfg['val_acc']:.4f}"
    )
    return best_cfg


def _eval_row(stage_name: str, probs: np.ndarray, df: pd.DataFrame, tau: float) -> dict[str, Any]:
    y = df["label"].astype(int).to_numpy()
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    keep = confs >= tau
    ds = np.where(df["source"].str.startswith("xfact"), "X-FACT", "XNLI")
    xm = ds == "XNLI"
    xf = ds == "X-FACT"
    ru_xf = xf & (df["lang"].to_numpy() == "ru")
    ece_all, _ = compute_ece(probs, y, n_bins=ECE_NUM_BINS)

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


def _plot_v4_progression(prog_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(17.0, 5.8), dpi=300)
    stages = prog_df["stage"].tolist()
    x = np.arange(len(stages))
    w = 0.26

    axes[0].bar(x - w, prog_df["all_acc"], width=w, label="Overall Accuracy", color="#1F77B4")
    axes[0].bar(x, prog_df["xnli_macro_f1"], width=w, label="XNLI Macro-F1", color="#2CA02C")
    axes[0].bar(x + w, prog_df["xfact_macro_f1"], width=w, label="X-FACT Macro-F1", color="#E67E22")
    axes[0].axhline(0.70, color="#8E44AD", linestyle="--", linewidth=1.2, label="70% Barrier")
    axes[0].axhline(0.75, color="#C0392B", linestyle=":", linewidth=1.3, label="75% Stretch Target")
    axes[0].set_title("V1 -> V2 -> V3 -> V4 End-to-End Accuracy Progression", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stages, rotation=24, ha="right", fontsize=8)
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_ylabel("Score")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].plot(x, prog_df["consistency_4lang"] * 100.0, marker="o", linewidth=2.2, color="#1E8449", label="4-Lang Consistency (%)")
    axes[1].plot(x, prog_df["selective_acc_at_tau"] * 100.0, marker="s", linewidth=2.2, color="#2980B9", label="Selective Acc @ tau (%)")
    ax_ece = axes[1].twinx()
    ax_ece.plot(x, prog_df["ece_15bin"], marker="^", linestyle="--", linewidth=1.8, color="#C0392B", label="15-Bin ECE (lower better)")
    ax_ece.set_ylabel("15-Bin ECE", color="#C0392B")
    ax_ece.set_ylim(0.0, 0.25)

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
    print(f"[V4-PLOT] Saved V4 progression chart to {out_path}")


def main(
    force: bool = False,
    allow_cpu: bool = False,
    skip_train: bool = False,
    ret_epochs: int = 2,
    xnli_per_lang: int = 20_000,
    hard_neg_ratio: float = 0.05,
) -> dict[str, Path]:
    mount_drive_if_colab()
    paths = ensure_dirs()
    set_seed(SEED)
    device = assert_gpu_available(allow_cpu=allow_cpu)
    print(
        f"[V4-CFG] Contrastive BGE-M3-V4 (ret_epochs={ret_epochs}) + "
        f"{VERIFIER_V4_MODEL_NAME} + 3-Model Ensemble (V4+V2+V3)"
    )

    corpus_df = pd.read_parquet(paths["corpus"])
    xnli_val = pd.read_parquet(paths["xnli_val"])
    xnli_test = pd.read_parquet(paths["xnli_test"])
    xf_val = pd.read_parquet(paths["xfact_val"])
    xf_test = pd.read_parquet(paths["xfact_test"])
    ret_test_dense = pd.read_parquet(paths["retrieved_test"])
    v2_reranked_test = pd.read_parquet(paths["reranked_test"]) if paths["reranked_test"].exists() else None
    v3_reranked_test = pd.read_parquet(paths["reranked_v3_test"]) if paths["reranked_v3_test"].exists() else None

    val_df_raw = pd.concat([xnli_val, xf_val], ignore_index=True)
    full_test = pd.concat([xnli_test, xf_test], ignore_index=True)

    # --- Stage A: Contrastive Domain-Adapted BGE-M3-V4 Retriever ---
    if not skip_train:
        train_bge_m3_v4(paths, corpus_df, xnli_val, xf_val, device=device, epochs=ret_epochs, force=force)

    # --- Stage B: V4 FAISS Index + 3-Way Hybrid RRF + Dedup + Fast Reranking ---
    need_val = force or not paths["reranked_v4_val"].exists()
    need_test = force or not paths["reranked_v4_test"].exists()
    if need_val or need_test:
        ret_src = str(paths["bge_v4_dir"]) if (paths["bge_v4_dir"] / "config.json").exists() else BGE_MODEL_NAME
        bge_tok = AutoTokenizer.from_pretrained(ret_src)
        bge_model = AutoModel.from_pretrained(ret_src, torch_dtype=get_torch_dtype() if device == "cuda" else torch.float32).to(device)
        bge_model.eval()

        faiss_v4, unit_vecs_v4, corpus_ids = build_or_load_v4_faiss(paths, corpus_df, bge_model, bge_tok, device, force=force)
        with open(paths["bm25_pkl"], "rb") as f:
            bm25_bundle = pickle.load(f)
        char_bundle = joblib.load(paths["tfidf_char_retriever"]) if paths["tfidf_char_retriever"].exists() else None
        reranker = CrossEncoderReranker(RERANKER_MODEL_NAME, device=device, lazy=False)

        rerank_v4_val, best_dedup = build_v4_diverse_reranked_split(
            "val", xnli_val, xf_val, corpus_df, faiss_v4, unit_vecs_v4, corpus_ids,
            bm25_bundle, char_bundle, bge_model, bge_tok, reranker, paths["reranked_v4_val"], device, paths,
            dedup_cosine=None,
        )
        rerank_v4_test, _ = build_v4_diverse_reranked_split(
            "test", xnli_test, xf_test, corpus_df, faiss_v4, unit_vecs_v4, corpus_ids,
            bm25_bundle, char_bundle, bge_model, bge_tok, reranker, paths["reranked_v4_test"], device, paths,
            dedup_cosine=best_dedup,
        )
        reranker.unload()
        free_gpu(bge_model, bge_tok, faiss_v4, bm25_bundle, char_bundle, unit_vecs_v4)
    else:
        rerank_v4_val = pd.read_parquet(paths["reranked_v4_val"])
        rerank_v4_test = pd.read_parquet(paths["reranked_v4_test"])
        best_dedup = float(rerank_v4_val["dedup_cosine"].iloc[0]) if "dedup_cosine" in rerank_v4_val.columns else 0.85

    blend_weights = tune_v4_blend_weights(paths, rerank_v4_val)
    blended_v4_val = apply_v4_blended_rerank(rerank_v4_val, weights=blend_weights)
    blended_v4_test = apply_v4_blended_rerank(rerank_v4_test, weights=blend_weights)
    evaluate_v4_retrieval(
        paths, ret_test_dense, blended_v4_test,
        v2_reranked_test=v2_reranked_test, v3_reranked_test=v3_reranked_test,
    )

    # --- Stage C: Train Verifier V4 (mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) ---
    if not skip_train:
        train_verifier_v4(
            paths, val_df_raw=val_df_raw, blended_v4_val=blended_v4_val,
            xnli_per_lang=xnli_per_lang, hard_neg_ratio=hard_neg_ratio, force=force,
        )

    # --- Stage D: Score V4 Top-8 Passages Across V2, V3, V4 & Build 3-Model Ensemble ---
    val_ev_map = {str(r.id): [t for t in json.loads(r.top10_texts)[:8] if t] for r in blended_v4_val.itertuples(index=False)}
    val_sc_map = {str(r.id): [float(x) for x in json.loads(r.top10_blended_scores)[:8]] for r in blended_v4_val.itertuples(index=False)}
    test_ev_map = {str(r.id): [t for t in json.loads(r.top10_texts)[:8] if t] for r in blended_v4_test.itertuples(index=False)}
    test_sc_map = {str(r.id): [float(x) for x in json.loads(r.top10_blended_scores)[:8]] for r in blended_v4_test.itertuples(index=False)}

    val_claims = val_df_raw["claim"].astype(str).tolist()
    val_langs = val_df_raw["lang"].astype(str).tolist()
    val_labels = val_df_raw["label"].astype(int).to_numpy()
    val_ev_lists = [val_ev_map.get(str(i), [""]) for i in val_df_raw["id"]]

    test_claims = full_test["claim"].astype(str).tolist()
    test_langs = full_test["lang"].astype(str).tolist()
    test_ev_lists = [test_ev_map.get(str(i), [""]) for i in full_test["id"]]
    gold_evs = [_clean_evidence_text(str(e).split(" ||| ")[0]) for e in full_test["evidence"]]

    def _scores_mat(id_series: pd.Series, sc_map: dict[str, list[float]], max_k: int = 8) -> np.ndarray:
        mat = np.full((len(id_series), max_k), np.nan, dtype=np.float64)
        for idx, rid in enumerate(id_series.astype(str)):
            vals = sc_map.get(rid, [])
            for k in range(min(max_k, len(vals))):
                mat[idx, k] = vals[k]
        return mat

    val_rscores8 = _scores_mat(val_df_raw["id"], val_sc_map, max_k=8)
    test_rscores8 = _scores_mat(full_test["id"], test_sc_map, max_k=8)

    progression_rows: list[dict[str, Any]] = []
    v2_prog_path = paths["results_dir"] / "v2_improvement_progression.csv"
    v3_prog_path = paths["results_dir"] / "v3_improvement_progression.csv"
    if v2_prog_path.exists():
        p2 = pd.read_csv(v2_prog_path)
        for prefix, rename in [("1. V1 Dense joined3", None), ("7. V2 + Blended decisive_top5", "2. V2 Best (Sym Top-5, No Dedup)")]:
            hit = p2[p2["stage"].astype(str).str.startswith(prefix)]
            if len(hit) > 0:
                row_d = hit.iloc[0].to_dict()
                if rename:
                    row_d["stage"] = rename
                progression_rows.append(row_d)
    if v3_prog_path.exists():
        p3 = pd.read_csv(v3_prog_path)
        hit3 = p3[p3["stage"].astype(str).str.startswith("9. V3+V2 Cross-Arch Ens")]
        if len(hit3) > 0:
            row_d = hit3.iloc[0].to_dict()
            row_d["stage"] = "3. V3 Cross-Arch Ens (0.60) Asym"
            progression_rows.append(row_d)

    def _score_model_dir(tag: str, model_dir: Path, saved_temp_path: Path | None = None, batch_size: int = 64) -> dict[str, Any] | None:
        if not (model_dir / "config.json").exists():
            return None
        print(f"[V4-EVAL] Scoring {tag} ({model_dir.name}) on V4 Top-8 Val & Test passages...")
        tok = AutoTokenizer.from_pretrained(model_dir)
        mdl = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
        val_per8 = _predict_per_passage_logits(mdl, tok, val_claims, val_ev_lists, device, max_k=8, batch_size=batch_size)
        temps = (
            load_json(saved_temp_path).get("per_lang_temperatures")
            if (saved_temp_path is not None and saved_temp_path.exists())
            else None
        ) or fit_per_language_temperatures(val_per8[:, 0, :], val_labels, val_langs)
        val_per8_p = _calibrate_per_passage(val_per8, val_langs, temps)

        test_per8 = _predict_per_passage_logits(mdl, tok, test_claims, test_ev_lists, device, max_k=8, batch_size=batch_size)
        test_t1_uncal = softmax_np(test_per8[:, 0, :], 1.0)
        test_per8_p = _calibrate_per_passage(test_per8, test_langs, temps)

        oracle_logits = _predict_logits(mdl, tok, test_claims, gold_evs, device, batch_size=batch_size)
        oracle_p = apply_per_language_temperature(oracle_logits, test_langs, temps)
        free_gpu(mdl, tok)
        return {
            "val_per8_probs": val_per8_p,
            "test_per8_probs": test_per8_p,
            "test_t1_uncal": test_t1_uncal,
            "test_oracle_probs": oracle_p,
            "temps": temps,
        }

    res_v2 = _score_model_dir("V2 (mDeBERTa-mnli-xnli)", paths["mdeberta_v2_dir"], paths["temperature_v2_json"], batch_size=64)
    res_v3 = _score_model_dir("V3 (XLM-R-Large)", paths["xlmr_v3_dir"], None, batch_size=64)
    res_v4 = _score_model_dir("V4 (mDeBERTa-2mil7)", paths["mdeberta_v4_dir"], None, batch_size=64)

    best_deploy_probs: np.ndarray | None = None
    best_deploy_label = "v4_ensemble_asym"
    best_thresh_info: dict[str, Any] = {"threshold": 0.65}
    v3_asym_cfg: dict[str, Any] | None = None

    if res_v2 is not None:
        v2_asym = tune_asymmetric_decisive_params(res_v2["val_per8_probs"], val_rscores8, val_labels, tag="V2")
        _, v2_val_a = asymmetric_decisive_topk_aggregation(
            res_v2["val_per8_probs"], val_rscores8,
            gamma_sup=v2_asym["gamma_sup"], gamma_ref=v2_asym["gamma_ref"],
            beta=v2_asym["beta"], nei_ratio=v2_asym["nei_ratio"], max_k=v2_asym["max_k"],
        )
        v2_tau = select_abstention_threshold(v2_val_a, val_labels, target_precision=ABSTENTION_TARGET_PRECISION)
        _, v2_test_a = asymmetric_decisive_topk_aggregation(
            res_v2["test_per8_probs"], test_rscores8,
            gamma_sup=v2_asym["gamma_sup"], gamma_ref=v2_asym["gamma_ref"],
            beta=v2_asym["beta"], nei_ratio=v2_asym["nei_ratio"], max_k=v2_asym["max_k"],
        )
        progression_rows.append(_eval_row("4. V2 + V4 Ret (Asym Decisive)", v2_test_a, full_test, v2_tau["threshold"]))
        best_deploy_probs, best_deploy_label, best_thresh_info = v2_test_a, "v2_with_v4_ret_asym", v2_tau

    if res_v3 is not None:
        v3_asym_cfg = tune_asymmetric_decisive_params(res_v3["val_per8_probs"], val_rscores8, val_labels, tag="V3-Clean")
        _, v3_val_a = asymmetric_decisive_topk_aggregation(
            res_v3["val_per8_probs"], val_rscores8,
            gamma_sup=v3_asym_cfg["gamma_sup"], gamma_ref=v3_asym_cfg["gamma_ref"],
            beta=v3_asym_cfg["beta"], nei_ratio=v3_asym_cfg["nei_ratio"], max_k=v3_asym_cfg["max_k"],
        )
        v3_tau = select_abstention_threshold(v3_val_a, val_labels, target_precision=ABSTENTION_TARGET_PRECISION)
        _, v3_test_a = asymmetric_decisive_topk_aggregation(
            res_v3["test_per8_probs"], test_rscores8,
            gamma_sup=v3_asym_cfg["gamma_sup"], gamma_ref=v3_asym_cfg["gamma_ref"],
            beta=v3_asym_cfg["beta"], nei_ratio=v3_asym_cfg["nei_ratio"], max_k=v3_asym_cfg["max_k"],
        )
        progression_rows.append(_eval_row("5. V3 XLM-R + V4 Ret (Asym Decisive)", v3_test_a, full_test, v3_tau["threshold"]))

    if res_v4 is not None:
        v4_t1_val = _safe_top1(res_v4["val_per8_probs"])
        v4_t1_tau = select_abstention_threshold(v4_t1_val, val_labels, target_precision=ABSTENTION_TARGET_PRECISION)
        v4_t1_test = _safe_top1(res_v4["test_per8_probs"])

        v4_asym = tune_asymmetric_decisive_params(res_v4["val_per8_probs"], val_rscores8, val_labels, tag="V4-2mil7")
        _, v4_val_a = asymmetric_decisive_topk_aggregation(
            res_v4["val_per8_probs"], val_rscores8,
            gamma_sup=v4_asym["gamma_sup"], gamma_ref=v4_asym["gamma_ref"],
            beta=v4_asym["beta"], nei_ratio=v4_asym["nei_ratio"], max_k=v4_asym["max_k"],
        )
        v4_tau_a = select_abstention_threshold(v4_val_a, val_labels, target_precision=ABSTENTION_TARGET_PRECISION)
        _, v4_test_a = asymmetric_decisive_topk_aggregation(
            res_v4["test_per8_probs"], test_rscores8,
            gamma_sup=v4_asym["gamma_sup"], gamma_ref=v4_asym["gamma_ref"],
            beta=v4_asym["beta"], nei_ratio=v4_asym["nei_ratio"], max_k=v4_asym["max_k"],
        )
        progression_rows.append(_eval_row("6. V4 2mil7 + V4 Ret (top1)", v4_t1_test, full_test, v4_t1_tau["threshold"]))
        progression_rows.append(_eval_row("7. V4 2mil7 + V4 Ret (Asym Decisive)", v4_test_a, full_test, v4_tau_a["threshold"]))
        best_deploy_probs, best_deploy_label, best_thresh_info = v4_test_a, "v4_2mil7_asym", v4_tau_a

        # Per-language ECE for V4-2mil7 top1
        y_te = full_test["label"].astype(int).to_numpy()
        ece_rows = []
        for scope_lbl, mask in [("ALL", np.ones(len(y_te), bool))] + [(lg, full_test["lang"].to_numpy() == lg) for lg in LANGS]:
            eb, _ = compute_ece(res_v4["test_t1_uncal"][mask], y_te[mask], n_bins=ECE_NUM_BINS)
            ea, _ = compute_ece(v4_t1_test[mask], y_te[mask], n_bins=ECE_NUM_BINS)
            ece_rows.append({"scope": scope_lbl, "ece_before": eb, "ece_after": ea, "temperature": res_v4["temps"].get(scope_lbl, res_v4["temps"]["global"])})
        pd.DataFrame(ece_rows).to_csv(paths["results_dir"] / "v4_ece_per_lang.csv", index=False)

    # Build 3-Model (or 2-Model fallback) Cross-Architecture Per-Passage Ensemble
    avail = [(n, r, w) for n, r, w in [("V4", res_v4, 0.35), ("V2", res_v2, 0.35), ("V3", res_v3, 0.30)] if r is not None]
    if len(avail) >= 2:
        w_sum = sum(w for _, _, w in avail)
        norm_weights = {n: w / w_sum for n, _, w in avail}
        ens_val_per8 = sum((w / w_sum) * r["val_per8_probs"] for _, r, w in avail)
        ens_test_per8 = sum((w / w_sum) * r["test_per8_probs"] for _, r, w in avail)
        ens_oracle = sum((w / w_sum) * r["test_oracle_probs"] for _, r, w in avail)

        ens_t1_val = _safe_top1(ens_val_per8)
        ens_t1_tau = select_abstention_threshold(ens_t1_val, val_labels, target_precision=ABSTENTION_TARGET_PRECISION)
        ens_t1_test = _safe_top1(ens_test_per8)
        progression_rows.append(_eval_row("8. 3-Model Cross-Arch Ens (top1)", ens_t1_test, full_test, ens_t1_tau["threshold"]))

        # Mode A: Leak-free V3-tuned asymmetric thresholds applied to 3-model ensemble
        if v3_asym_cfg is not None:
            _, ens_val_c = asymmetric_decisive_topk_aggregation(
                ens_val_per8, val_rscores8,
                gamma_sup=v3_asym_cfg["gamma_sup"], gamma_ref=v3_asym_cfg["gamma_ref"],
                beta=v3_asym_cfg["beta"], nei_ratio=v3_asym_cfg["nei_ratio"], max_k=v3_asym_cfg["max_k"],
            )
            ens_tau_c = select_abstention_threshold(ens_val_c, val_labels, target_precision=ABSTENTION_TARGET_PRECISION)
            _, ens_test_c = asymmetric_decisive_topk_aggregation(
                ens_test_per8, test_rscores8,
                gamma_sup=v3_asym_cfg["gamma_sup"], gamma_ref=v3_asym_cfg["gamma_ref"],
                beta=v3_asym_cfg["beta"], nei_ratio=v3_asym_cfg["nei_ratio"], max_k=v3_asym_cfg["max_k"],
            )
            progression_rows.append(_eval_row("9. 3-Model Ens (V3-Clean Asym)", ens_test_c, full_test, ens_tau_c["threshold"]))

        # Mode B: Ensemble-tuned asymmetric thresholds on Val
        ens_asym_cfg = tune_asymmetric_decisive_params(ens_val_per8, val_rscores8, val_labels, tag="3Ens")
        _, ens_val_a = asymmetric_decisive_topk_aggregation(
            ens_val_per8, val_rscores8,
            gamma_sup=ens_asym_cfg["gamma_sup"], gamma_ref=ens_asym_cfg["gamma_ref"],
            beta=ens_asym_cfg["beta"], nei_ratio=ens_asym_cfg["nei_ratio"], max_k=ens_asym_cfg["max_k"],
        )
        ens_tau_a = select_abstention_threshold(ens_val_a, val_labels, target_precision=ABSTENTION_TARGET_PRECISION)
        _, ens_test_a = asymmetric_decisive_topk_aggregation(
            ens_test_per8, test_rscores8,
            gamma_sup=ens_asym_cfg["gamma_sup"], gamma_ref=ens_asym_cfg["gamma_ref"],
            beta=ens_asym_cfg["beta"], nei_ratio=ens_asym_cfg["nei_ratio"], max_k=ens_asym_cfg["max_k"],
        )
        progression_rows.append(_eval_row("10. 3-Model Ens (Ens-Tuned Asym)", ens_test_a, full_test, ens_tau_a["threshold"]))

        # Diagnostic blends (0.40/0.40/0.20 and V4+V2 50/50)
        y_tmp = full_test["label"].astype(int).to_numpy()
        if res_v4 is not None and res_v2 is not None and res_v3 is not None:
            for tag_w, w4, w2, w3 in [("40/40/20", 0.40, 0.40, 0.20), ("50/50/0", 0.50, 0.50, 0.00)]:
                d_test = w4 * res_v4["test_per8_probs"] + w2 * res_v2["test_per8_probs"] + w3 * res_v3["test_per8_probs"]
                _, d_pred_p = asymmetric_decisive_topk_aggregation(
                    d_test, test_rscores8,
                    gamma_sup=ens_asym_cfg["gamma_sup"], gamma_ref=ens_asym_cfg["gamma_ref"],
                    beta=ens_asym_cfg["beta"], nei_ratio=ens_asym_cfg["nei_ratio"], max_k=ens_asym_cfg["max_k"],
                )
                print(
                    f"[V4-ENS-DIAG] {tag_w} Test Acc={accuracy_score(y_tmp, d_pred_p.argmax(1)):.4f} | "
                    f"Macro-F1={f1_score(y_tmp, d_pred_p.argmax(1), average='macro'):.4f}"
                )

        best_deploy_probs = ens_test_a
        best_deploy_label = "v4_3model_ensemble_asym"
        best_thresh_info = ens_tau_a

        if res_v4 is not None:
            progression_rows.append(_eval_row("Diag: V4 2mil7 Oracle Gold", res_v4["test_oracle_probs"], full_test, ens_t1_tau["threshold"]))
        progression_rows.append(_eval_row("Diag: 3-Model Ens Oracle Gold", ens_oracle, full_test, ens_t1_tau["threshold"]))

        save_json(
            {
                "selected_mode": "3model_asymmetric_decisive_top8",
                "nli_pair_order": "evidence_claim",
                "retriever": str(paths["bge_v4_dir"]),
                "verifier_v4": VERIFIER_V4_MODEL_NAME,
                "dedup_cosine": float(best_dedup),
                "blend_weights": {"dense": blend_weights[0], "rerank": blend_weights[1], "rrf": blend_weights[2]},
                "ensemble_weights": norm_weights,
                "asymmetric_params": ens_asym_cfg,
                "v3_clean_asymmetric_params": v3_asym_cfg,
                "per_lang_temperatures": res_v4["temps"] if res_v4 is not None else (res_v3["temps"] if res_v3 else {}),
            },
            paths["temperature_v4_json"],
        )
        save_json(
            {k: v for k, v in best_thresh_info.items() if k != "curve"} | {"selected_mode": best_deploy_label},
            paths["threshold_v4_json"],
        )

    if best_deploy_probs is not None:
        y_te = full_test["label"].astype(int).to_numpy()
        ds_tags = np.where(full_test["source"].str.startswith("xfact"), "X-FACT", "XNLI")
        pc_rows = []
        for ds_name in ("XNLI", "X-FACT"):
            for lg in ["ALL"] + LANGS:
                m = ds_tags == ds_name
                if lg != "ALL":
                    m &= full_test["lang"].to_numpy() == lg
                if not m.any():
                    continue
                p, r, f, s = precision_recall_fscore_support(y_te[m], best_deploy_probs[m].argmax(1), labels=[0, 1, 2], zero_division=0)
                for c in range(3):
                    pc_rows.append(
                        {
                            "mode": best_deploy_label, "dataset": ds_name, "lang": lg, "class": LABEL_ID2STR[c],
                            "precision": float(p[c]), "recall": float(r[c]), "f1": float(f[c]), "support": int(s[c]),
                        }
                    )
        pc_df = pd.DataFrame(pc_rows)
        pc_df.to_csv(paths["results_dir"] / "v4_per_class_metrics.csv", index=False)
        print(f"\n================ V4 PER-CLASS PRECISION / RECALL / F1 ({best_deploy_label}, ALL langs) ================")
        print(pc_df[pc_df["lang"] == "ALL"].round(4).to_string(index=False))

    prog_df = pd.DataFrame(progression_rows)
    prog_df.to_csv(paths["results_dir"] / "v4_improvement_progression.csv", index=False)
    _plot_v4_progression(prog_df, paths["results_dir"] / "v4_progression_chart.png")

    pd.set_option("display.width", 240)
    print("\n================ V1 -> V2 -> V3 -> V4 ITERATIVE IMPROVEMENT PROGRESSION ================")
    print(prog_df.round(4).to_string(index=False))
    print("\n[09] Complete.")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PolyVerity Step 09: Single-Run V4 Accuracy Upgrade (Target: 74%-76%+)")
    parser.add_argument("--force", action="store_true", help="Retrain BGE-M3-V4, rebuild FAISS-V4/caches, and retrain Verifier V4")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU fallback for debugging")
    parser.add_argument("--skip-train", action="store_true", help="Evaluate existing checkpoints without training")
    parser.add_argument("--ret-epochs", type=int, default=2, help="Contrastive epochs for BGE-M3-V4 (default: 2)")
    parser.add_argument("--xnli-per-lang", type=int, default=20_000, help="XNLI rows/lang for Stage 1 (default: 20000)")
    parser.add_argument("--hard-neg-ratio", type=float, default=0.05, help="Hard-negative NEI ratio (default: 0.05)")
    args = parser.parse_args()
    main(
        force=args.force,
        allow_cpu=args.allow_cpu,
        skip_train=args.skip_train,
        ret_epochs=args.ret_epochs,
        xnli_per_lang=args.xnli_per_lang,
        hard_neg_ratio=args.hard_neg_ratio,
    )
