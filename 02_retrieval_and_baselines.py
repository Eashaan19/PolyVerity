"""02_retrieval_and_baselines.py — BGE-M3 FAISS index, BM25/char-TFIDF retrievers, 4x4 heatmap, and B1a/B1b."""

from __future__ import annotations

import argparse
import importlib
import json
import pickle
import re
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

import config as _pv_config

if not hasattr(_pv_config, "FastBM25Scorer") or not hasattr(_pv_config, "sync_curated_kb_index"):
    importlib.reload(_pv_config)

from config import (
    BGE_MODEL_NAME,
    LANGS,
    MAX_BGE_LEN,
    SEED,
    XFACT_TARGET_LANGS,
    XNLI_TRAIN_PER_LANG,
    FastBM25Scorer,
    assert_gpu_available,
    ensure_dirs,
    exists_or_build,
    free_gpu,
    get_torch_dtype,
    mount_drive_if_colab,
    normalize_text,
    set_seed,
    sync_curated_kb_index,
)

CHUNK_SIZE = 4096


def unicode_tokenize(text: str) -> list[str]:
    """Unicode-aware alphanumeric tokenization for BM25 lexical matching."""
    return re.findall(r"\w+", normalize_text(text).lower(), flags=re.UNICODE)


# ---------------------------------------------------------------------------
# Dense Cross-Lingual Corpus Indexing (sentence-transformers BAAI/bge-m3)
# ---------------------------------------------------------------------------
def build_bge_faiss_index(
    corpus_df: pd.DataFrame,
    faiss_path: Path,
    corpus_ids_path: Path,
    cache_dir: Path,
    device: str,
) -> tuple[Any, np.ndarray]:
    """Encode corpus.parquet in resumable chunks with BAAI/bge-m3 and index with FAISS IndexFlatIP."""
    import faiss
    from sentence_transformers import SentenceTransformer

    texts = corpus_df["text"].astype(str).tolist()
    doc_ids = corpus_df["doc_id"].astype(str).to_numpy()
    n_docs = len(texts)
    n_chunks = (n_docs + CHUNK_SIZE - 1) // CHUNK_SIZE

    model = SentenceTransformer(
        BGE_MODEL_NAME,
        device=device,
        model_kwargs={"torch_dtype": get_torch_dtype()},
    )
    model.max_seq_length = MAX_BGE_LEN

    chunk_arrays: list[np.ndarray] = []
    batch_size = 128 if device == "cuda" else 16

    for c_idx in range(n_chunks):
        chunk_file = cache_dir / f"corpus_chunk_{c_idx:05d}.npy"
        start = c_idx * CHUNK_SIZE
        end = min(start + CHUNK_SIZE, n_docs)

        if chunk_file.exists() and chunk_file.stat().st_size > 0:
            arr = np.load(chunk_file)
            if len(arr) == (end - start):
                chunk_arrays.append(arr)
                continue

        print(f"[BGE-M3] Encoding corpus chunk {c_idx + 1}/{n_chunks} ({start}:{end})...")
        emb = model.encode(
            texts[start:end],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        np.save(chunk_file, emb)
        chunk_arrays.append(emb)

    embeddings = np.vstack(chunk_arrays).astype(np.float32)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, str(faiss_path))
    np.save(corpus_ids_path, doc_ids)
    print(f"[FAISS] Built IndexFlatIP with {index.ntotal:,} vectors (dim={dim}).")

    free_gpu(model)
    return index, doc_ids


# ---------------------------------------------------------------------------
# Lexical Retrievers (rank_bm25 & TF-IDF char_wb)
# ---------------------------------------------------------------------------
def build_lexical_retrievers(
    corpus_df: pd.DataFrame,
    bm25_path: Path,
    tfidf_char_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build and persist BM25Okapi and TF-IDF char n-gram (3-5) retrievers over corpus.parquet."""
    from rank_bm25 import BM25Okapi

    texts = corpus_df["text"].astype(str).tolist()
    doc_ids = corpus_df["doc_id"].astype(str).tolist()
    doc_langs = corpus_df["lang"].astype(str).tolist()

    if bm25_path.exists() and bm25_path.stat().st_size > 0:
        with open(bm25_path, "rb") as f:
            bm25_bundle = pickle.load(f)
    else:
        print(f"[BM25] Tokenizing {len(texts):,} corpus passages...")
        tokenized = [unicode_tokenize(t) for t in texts]
        bm25 = BM25Okapi(tokenized)
        bm25_bundle = {
            "bm25": bm25,
            "doc_ids": doc_ids,
            "doc_langs": doc_langs,
        }
        with open(bm25_path, "wb") as f:
            pickle.dump(bm25_bundle, f)
        print(f"[BM25] Saved to {bm25_path}")

    if tfidf_char_path.exists() and tfidf_char_path.stat().st_size > 0:
        char_bundle = joblib.load(tfidf_char_path)
    else:
        print("[TF-IDF Char] Fitting char_wb (3-5) retriever matrix...")
        vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=200_000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        doc_matrix = vec.fit_transform(texts)
        char_bundle = {
            "vectorizer": vec,
            "doc_matrix": doc_matrix,
            "doc_ids": doc_ids,
            "doc_langs": doc_langs,
        }
        joblib.dump(char_bundle, tfidf_char_path, compress=3)
        print(f"[TF-IDF Char] Saved to {tfidf_char_path}")

    return bm25_bundle, char_bundle


# ---------------------------------------------------------------------------
# Retrieval Metrics & 4x4 Cross-Lingual Heatmap
# ---------------------------------------------------------------------------
def _compute_ranking_metrics(
    ranked_lists: list[list[str]],
    gold_sets: list[set[str]],
) -> dict[str, float]:
    r1, r5, mrr = [], [], []
    for preds, gold in zip(ranked_lists, gold_sets):
        if not gold:
            continue
        r1.append(1.0 if (len(preds) >= 1 and preds[0] in gold) else 0.0)
        r5.append(1.0 if any(p in gold for p in preds[:5]) else 0.0)
        rr = 0.0
        for rank_idx, pid in enumerate(preds[:10], start=1):
            if pid in gold:
                rr = 1.0 / rank_idx
                break
        mrr.append(rr)
    return {
        "recall@1": float(np.mean(r1)) if r1 else 0.0,
        "recall@5": float(np.mean(r5)) if r5 else 0.0,
        "mrr": float(np.mean(mrr)) if mrr else 0.0,
        "n_queries": int(len(r1)),
    }


def evaluate_retrieval_suite(
    corpus_df: pd.DataFrame,
    xnli_test: pd.DataFrame,
    xf_test: pd.DataFrame,
    xnli_gold_df: pd.DataFrame,
    xfact_gold_df: pd.DataFrame,
    bge_model: Any,
    bm25_bundle: dict[str, Any],
    char_bundle: dict[str, Any],
    faiss_index: Any,
    corpus_ids: np.ndarray,
    results_dir: Path,
    device: str,
) -> None:
    """Compute XNLI 4x4 cross-lingual retrieval heatmap (16 pairs) + X-FACT self-evidence metrics."""
    import faiss
    from rank_bm25 import BM25Okapi

    # Map group_id + lang -> gold_doc_id for XNLI test
    xnli_gold_test = xnli_gold_df[xnli_gold_df["split"] == "test"]
    group_lang_to_doc: dict[tuple[str, str], str] = {
        (row.group_id, row.lang): row.gold_doc_id for row in xnli_gold_test.itertuples(index=False)
    }

    # Pre-encode all XNLI test queries per language once
    # To evaluate cleanly without redundant duplicates across 3 hypotheses sharing a premise, keep unique (group_id, claim) per lang
    xnli_q_by_lang: dict[str, pd.DataFrame] = {}
    q_embs_by_lang: dict[str, np.ndarray] = {}
    batch_sz = 128 if device == "cuda" else 16

    for qlang in LANGS:
        sub = xnli_test[xnli_test["lang"] == qlang].copy()
        # Sample up to 1000 queries per language for fast BM25 evaluation across 16 pairs (all unique group_ids)
        sub = sub.iloc[:1000].reset_index(drop=True)
        xnli_q_by_lang[qlang] = sub
        q_embs_by_lang[qlang] = bge_model.encode(
            sub["claim"].astype(str).tolist(),
            batch_size=batch_sz,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)

    # Extract embeddings from FAISS index for language-filtered sub-indices
    all_vecs = faiss_index.reconstruct_n(0, faiss_index.ntotal)
    doc_id_to_pos = {did: idx for idx, did in enumerate(corpus_ids.tolist())}

    # Build language-specific sub-indices over XNLI test corpus passages for clean 4x4 cross-lingual eval
    records_4x4: list[dict[str, Any]] = []
    for dlang in LANGS:
        # Candidate passages: XNLI test passages in dlang
        cand_doc_ids = sorted(
            {doc_id for (gid, lg), doc_id in group_lang_to_doc.items() if lg == dlang}
        )
        cand_positions = [doc_id_to_pos[d] for d in cand_doc_ids]
        cand_texts = corpus_df.set_index("doc_id").loc[cand_doc_ids, "text"].tolist()

        # 1) Dense FAISS sub-index
        sub_vecs = np.ascontiguousarray(all_vecs[cand_positions], dtype=np.float32)
        sub_faiss = faiss.IndexFlatIP(sub_vecs.shape[1])
        sub_faiss.add(sub_vecs)

        # 2) BM25 sub-index (vectorized CSR)
        sub_bm25_fast = FastBM25Scorer(BM25Okapi([unicode_tokenize(t) for t in cand_texts]))

        # 3) Char TF-IDF sub-index
        char_vec = char_bundle["vectorizer"]
        sub_char_mat = char_vec.transform(cand_texts)

        for qlang in LANGS:
            q_df = xnli_q_by_lang[qlang]
            gold_sets = [
                {group_lang_to_doc[(gid, dlang)]} if (gid, dlang) in group_lang_to_doc else set()
                for gid in q_df["group_id"].tolist()
            ]

            # BGE-M3 ranking
            _, idxs_bge = sub_faiss.search(q_embs_by_lang[qlang], 10)
            bge_ranked = [[cand_doc_ids[i] for i in row if i >= 0] for row in idxs_bge]
            m_bge = _compute_ranking_metrics(bge_ranked, gold_sets)
            records_4x4.append({"retriever": "BGE-M3", "query_lang": qlang, "doc_lang": dlang, **m_bge})

            # BM25 ranking (vectorized CSR)
            q_toks = [unicode_tokenize(q_text) for q_text in q_df["claim"].tolist()]
            bm25_top_pos = sub_bm25_fast.topk_indices(q_toks, k=10)
            bm25_ranked = [[cand_doc_ids[i] for i in row] for row in bm25_top_pos]
            m_bm25 = _compute_ranking_metrics(bm25_ranked, gold_sets)
            records_4x4.append({"retriever": "BM25", "query_lang": qlang, "doc_lang": dlang, **m_bm25})

            # Char TF-IDF ranking
            q_char = char_vec.transform(q_df["claim"].tolist())
            sims = (q_char @ sub_char_mat.T).toarray()
            char_ranked = [
                [cand_doc_ids[i] for i in np.argsort(row)[::-1][:10]] for row in sims
            ]
            m_char = _compute_ranking_metrics(char_ranked, gold_sets)
            records_4x4.append({"retriever": "TFIDF-Char", "query_lang": qlang, "doc_lang": dlang, **m_char})

    df_4x4 = pd.DataFrame(records_4x4)
    df_4x4.to_csv(results_dir / "retrieval_4x4_metrics.csv", index=False)
    print(f"[RETRIEVAL] Saved 4x4 metrics to {results_dir / 'retrieval_4x4_metrics.csv'}")

    # Plot side-by-side 4x4 Recall@5 heatmap: BGE-M3 vs BM25
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
    for ax, ret_name in zip(axes, ["BGE-M3", "BM25"]):
        piv = (
            df_4x4[df_4x4["retriever"] == ret_name]
            .pivot(index="query_lang", columns="doc_lang", values="recall@5")
            .reindex(index=LANGS, columns=LANGS)
        )
        sns.heatmap(
            piv,
            annot=True,
            fmt=".3f",
            cmap="YlGnBu" if ret_name == "BGE-M3" else "OrRd",
            vmin=0.0,
            vmax=1.0,
            cbar=True,
            ax=ax,
        )
        ax.set_title(f"{ret_name} — XNLI 4x4 Recall@5", fontsize=11, fontweight="bold")
        ax.set_xlabel("Evidence Language")
        ax.set_ylabel("Claim Language")

    plt.tight_layout()
    plt.savefig(results_dir / "retrieval_4x4_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[RETRIEVAL] Saved 4x4 heatmap to {results_dir / 'retrieval_4x4_heatmap.png'}")

    # X-FACT self-evidence retrieval metrics (claim must retrieve one of its own evidence_1..5 snippets)
    xf_gold_map = {
        row.id: set(json.loads(row.gold_doc_ids))
        for row in xfact_gold_df.itertuples(index=False)
    }
    bm25_full_fast = FastBM25Scorer(bm25_bundle["bm25"])
    bm25_doc_ids = bm25_bundle["doc_ids"]
    char_vec = char_bundle["vectorizer"]
    char_mat = char_bundle["doc_matrix"]
    char_doc_ids = char_bundle["doc_ids"]

    xf_ret_rows: list[dict[str, Any]] = []
    for lang in XFACT_TARGET_LANGS:
        sub = xf_test[xf_test["lang"] == lang].reset_index(drop=True)
        if len(sub) == 0:
            continue
        gold_sets = [xf_gold_map.get(cid, set()) for cid in sub["id"].tolist()]
        claims = sub["claim"].astype(str).tolist()

        # BGE-M3 global corpus search
        q_emb = bge_model.encode(
            claims,
            batch_size=batch_sz,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        _, idxs = faiss_index.search(q_emb, 10)
        bge_preds = [[str(corpus_ids[i]) for i in row if i >= 0] for row in idxs]
        xf_ret_rows.append(
            {"retriever": "BGE-M3", "lang": lang, **_compute_ranking_metrics(bge_preds, gold_sets)}
        )

        # BM25 global corpus search (vectorized CSR)
        bm25_top = bm25_full_fast.topk_indices([unicode_tokenize(q) for q in claims], k=10)
        bm25_preds = [[bm25_doc_ids[i] for i in row] for row in bm25_top]
        xf_ret_rows.append(
            {"retriever": "BM25", "lang": lang, **_compute_ranking_metrics(bm25_preds, gold_sets)}
        )

        # Char TF-IDF global corpus search
        q_char = char_vec.transform(claims)
        sims = (q_char @ char_mat.T)
        char_preds = []
        for row_idx in range(sims.shape[0]):
            arr = sims.getrow(row_idx).toarray().ravel()
            top_i = np.argsort(arr)[::-1][:10]
            char_preds.append([char_doc_ids[i] for i in top_i])
        xf_ret_rows.append(
            {"retriever": "TFIDF-Char", "lang": lang, **_compute_ranking_metrics(char_preds, gold_sets)}
        )

    df_xf_ret = pd.DataFrame(xf_ret_rows)
    df_xf_ret.to_csv(results_dir / "xfact_retrieval_metrics.csv", index=False)
    print("\n[RETRIEVAL] X-FACT Self-Evidence Retrieval:")
    print(df_xf_ret.to_string(index=False))


# ---------------------------------------------------------------------------
# Pre-Retrieve Top-5 Evidence per Split + Train B1a / B1b Baselines
# ---------------------------------------------------------------------------
def build_split_retrieved_cache(
    split_name: str,
    xnli_df: pd.DataFrame,
    xfact_df: pd.DataFrame,
    corpus_df: pd.DataFrame,
    bge_model: Any,
    faiss_index: Any,
    corpus_ids: np.ndarray,
    bm25_bundle: dict[str, Any],
    out_path: Path,
    device: str,
    bm25_scorer: FastBM25Scorer | None = None,
) -> pd.DataFrame:
    """Save BGE-M3 top-5 (doc_ids, texts, langs, scores) and BM25 top-3 texts for a split."""
    if out_path.exists() and out_path.stat().st_size > 0:
        return pd.read_parquet(out_path)

    # For train split, slice XNLI_TRAIN_PER_LANG aligned groups for efficiency while keeping all xfact_train
    if split_name == "train":
        en_groups = xnli_df[xnli_df["lang"] == "en"]["group_id"].unique()[:XNLI_TRAIN_PER_LANG]
        xnli_sub = xnli_df[xnli_df["group_id"].isin(en_groups)].copy()
    else:
        xnli_sub = xnli_df.copy()

    combined = pd.concat([xnli_sub, xfact_df], ignore_index=True)
    claims = combined["claim"].astype(str).tolist()
    batch_sz = 128 if device == "cuda" else 16

    doc_text_map = dict(zip(corpus_df["doc_id"].astype(str), corpus_df["text"].astype(str)))
    doc_lang_map = dict(zip(corpus_df["doc_id"].astype(str), corpus_df["lang"].astype(str)))

    print(f"[RETRIEVE] Pre-retrieving BGE-M3 top-5 & BM25 top-3 for {split_name} ({len(combined):,} rows)...")
    q_emb = bge_model.encode(
        claims,
        batch_size=batch_sz,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    scores_mat, idxs_mat = faiss_index.search(q_emb, 5)

    bm25_scorer = bm25_scorer or FastBM25Scorer(bm25_bundle["bm25"])
    bm25_doc_ids = bm25_bundle["doc_ids"]
    print(f"[RETRIEVE] Computing vectorized BM25 top-3 for {split_name} ({len(claims):,} rows)...")
    tokenized_claims = [unicode_tokenize(c) for c in claims]
    bm25_top3_all = bm25_scorer.topk_indices(tokenized_claims, k=3)

    rows: list[dict[str, Any]] = []
    for i, rec in enumerate(combined.itertuples(index=False)):
        bge_ids = [str(corpus_ids[j]) for j in idxs_mat[i] if j >= 0]
        bge_scores = [float(scores_mat[i][k]) for k, j in enumerate(idxs_mat[i]) if j >= 0]
        bge_texts = [doc_text_map.get(did, "") for did in bge_ids]
        bge_langs = [doc_lang_map.get(did, "en") for did in bge_ids]

        # BM25 top-3 (precomputed vectorized CSR)
        bm25_texts = [doc_text_map.get(bm25_doc_ids[j], "") for j in bm25_top3_all[i]]

        rows.append(
            {
                "id": rec.id,
                "group_id": rec.group_id,
                "lang": rec.lang,
                "source": rec.source,
                "split": rec.split,
                "top5_doc_ids": json.dumps(bge_ids),
                "top5_texts": json.dumps(bge_texts, ensure_ascii=False),
                "top5_langs": json.dumps(bge_langs),
                "top5_scores": json.dumps(bge_scores),
                "bm25_top3_text": " ||| ".join(bm25_texts),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_parquet(out_path, index=False)
    print(f"[RETRIEVE] Saved {out_path}")
    return out_df


def train_classical_baselines(
    xnli_train: pd.DataFrame,
    xf_train: pd.DataFrame,
    ret_train: pd.DataFrame,
    b1a_path: Path,
    b1b_path: Path,
) -> None:
    """Train and save B1a (claim-only TF-IDF+LR) and B1b (claim + BM25 top-3 TF-IDF+LR)."""
    en_groups = xnli_train[xnli_train["lang"] == "en"]["group_id"].unique()[:XNLI_TRAIN_PER_LANG]
    xnli_sub = xnli_train[xnli_train["group_id"].isin(en_groups)].copy()
    train_df = pd.concat([xnli_sub, xf_train], ignore_index=True)

    ret_map = dict(zip(ret_train["id"].astype(str), ret_train["bm25_top3_text"].astype(str)))
    bm25_evid = [ret_map.get(rid, "") for rid in train_df["id"].astype(str)]
    y_train = train_df["label"].astype(int).to_numpy()

    def _make_clf() -> Pipeline:
        features = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=120_000, sublinear_tf=True)),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb", ngram_range=(3, 5), max_features=120_000, sublinear_tf=True
                    ),
                ),
            ]
        )
        return Pipeline(
            [
                ("tfidf", features),
                (
                    "lr",
                    LogisticRegression(
                        C=2.0,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=SEED,
                    ),
                ),
            ]
        )

    if not (b1a_path.exists() and b1a_path.stat().st_size > 0):
        print(f"[B1a] Training claim-only TF-IDF + LogisticRegression on {len(train_df):,} rows...")
        b1a = _make_clf()
        b1a.fit(train_df["claim"].astype(str).tolist(), y_train)
        joblib.dump(b1a, b1a_path, compress=3)
        print(f"[B1a] Saved to {b1a_path}")

    if not (b1b_path.exists() and b1b_path.stat().st_size > 0):
        print(f"[B1b] Training claim + BM25 top-3 TF-IDF + LogisticRegression on {len(train_df):,} rows...")
        combined_text = [
            f"{c} [SEP] {e}" for c, e in zip(train_df["claim"].astype(str).tolist(), bm25_evid)
        ]
        b1b = _make_clf()
        b1b.fit(combined_text, y_train)
        joblib.dump(b1b, b1b_path, compress=3)
        print(f"[B1b] Saved to {b1b_path}")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main(force: bool = False, allow_cpu: bool = False, sync_kb: bool = False) -> dict[str, Path]:
    mount_drive_if_colab()
    paths = ensure_dirs()
    set_seed(SEED)
    device = assert_gpu_available(allow_cpu=allow_cpu)

    if sync_kb:
        sync_curated_kb_index(paths=paths, device=device)
        print("[02] Curated KB sync complete.")
        return paths

    import faiss
    from sentence_transformers import SentenceTransformer

    corpus_df = pd.read_parquet(paths["corpus"])
    xnli_train = pd.read_parquet(paths["xnli_train"])
    xnli_val = pd.read_parquet(paths["xnli_val"])
    xnli_test = pd.read_parquet(paths["xnli_test"])
    xf_train = pd.read_parquet(paths["xfact_train"])
    xf_val = pd.read_parquet(paths["xfact_val"])
    xf_test = pd.read_parquet(paths["xfact_test"])
    xnli_gold_df = pd.read_parquet(paths["xnli_gold_doc_map"])
    xfact_gold_df = pd.read_parquet(paths["xfact_gold_doc_map"])

    # 1) Build or load FAISS IndexFlatIP with BGE-M3
    exists_or_build(
        [paths["faiss_index"], paths["corpus_ids"]],
        lambda: build_bge_faiss_index(
            corpus_df,
            paths["faiss_index"],
            paths["corpus_ids"],
            paths["query_cache_dir"],
            device=device,
        ),
        force=force,
        description="BGE-M3 FAISS index",
    )
    faiss_index = faiss.read_index(str(paths["faiss_index"]))
    corpus_ids = np.load(paths["corpus_ids"], allow_pickle=True)

    # 2) Build or load BM25 + Char TF-IDF retrievers
    bm25_bundle, char_bundle = build_lexical_retrievers(
        corpus_df, paths["bm25_pkl"], paths["tfidf_char_retriever"]
    )

    # 3) Load BGE-M3 once for retrieval eval & split pre-retrieval
    bge_model = SentenceTransformer(
        BGE_MODEL_NAME,
        device=device,
        model_kwargs={"torch_dtype": get_torch_dtype()},
    )
    bge_model.max_seq_length = MAX_BGE_LEN

    exists_or_build(
        [
            paths["results_dir"] / "retrieval_4x4_metrics.csv",
            paths["results_dir"] / "retrieval_4x4_heatmap.png",
            paths["results_dir"] / "xfact_retrieval_metrics.csv",
        ],
        lambda: evaluate_retrieval_suite(
            corpus_df=corpus_df,
            xnli_test=xnli_test,
            xf_test=xf_test,
            xnli_gold_df=xnli_gold_df,
            xfact_gold_df=xfact_gold_df,
            bge_model=bge_model,
            bm25_bundle=bm25_bundle,
            char_bundle=char_bundle,
            faiss_index=faiss_index,
            corpus_ids=corpus_ids,
            results_dir=paths["results_dir"],
            device=device,
        ),
        force=force,
        description="4x4 cross-lingual & X-FACT retrieval evaluation",
    )

    bm25_scorer = FastBM25Scorer(bm25_bundle["bm25"])
    ret_train = build_split_retrieved_cache(
        "train", xnli_train, xf_train, corpus_df, bge_model, faiss_index, corpus_ids, bm25_bundle, paths["retrieved_train"], device, bm25_scorer=bm25_scorer
    )
    build_split_retrieved_cache(
        "val", xnli_val, xf_val, corpus_df, bge_model, faiss_index, corpus_ids, bm25_bundle, paths["retrieved_val"], device, bm25_scorer=bm25_scorer
    )
    build_split_retrieved_cache(
        "test", xnli_test, xf_test, corpus_df, bge_model, faiss_index, corpus_ids, bm25_bundle, paths["retrieved_test"], device, bm25_scorer=bm25_scorer
    )

    free_gpu(bge_model)

    # 4) Train B1a and B1b classical baselines
    exists_or_build(
        [paths["tfidf_lr_claim"], paths["tfidf_lr_bm25"]],
        lambda: train_classical_baselines(
            xnli_train, xf_train, ret_train, paths["tfidf_lr_claim"], paths["tfidf_lr_bm25"]
        ),
        force=force,
        description="B1a & B1b classical baselines",
    )

    print("[02] Complete.")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PolyVerity Step 02: BGE-M3 Retrieval & Classical Baselines")
    parser.add_argument("--force", action="store_true", help="Force rebuild indices and baselines")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU fallback for debugging")
    parser.add_argument("--sync-kb", action="store_true", help="Incrementally sync curated KB passages into FAISS & corpus")
    args = parser.parse_args()
    main(force=args.force, allow_cpu=args.allow_cpu, sync_kb=args.sync_kb)
