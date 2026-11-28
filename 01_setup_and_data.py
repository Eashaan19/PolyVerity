"""01_setup_and_data.py — CPU-safe ingestion for utahnlp/x-fact and facebook/xnli into unified Parquet schemas."""

from __future__ import annotations

import argparse
import csv
import io
import json
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    LABEL_ID2STR,
    LANGS,
    SEED,
    XFACT_TARGET_LANGS,
    XNLI_LABEL_MAP,
    XNLI_SAVE_TRAIN_PER_LANG,
    assert_no_split_leakage,
    ensure_dirs,
    exists_or_build,
    map_xfact_label,
    mount_drive_if_colab,
    normalize_text,
    save_json,
    set_seed,
    validate_unified_df,
)

GITHUB_TSV_BASES = [
    "https://raw.githubusercontent.com/utahnlp/x-fact/master/data/x-fact",
    "https://raw.githubusercontent.com/utahnlp/x-fact/master/data",
    "https://raw.githubusercontent.com/utahnlp/x-fact/main/data/x-fact",
    "https://raw.githubusercontent.com/utahnlp/x-fact/main/data",
]

XFACT_RAW_FILES = {
    "train": "train.all.tsv",
    "validation": "dev.all.tsv",
    "test": "test.all.tsv",
    "ood": "ood.tsv",
    "zeroshot": "zeroshot.tsv",
}


# ---------------------------------------------------------------------------
# Resilient utahnlp/x-fact Loader (Parquet Revision + GitHub TSV Fallback)
# ---------------------------------------------------------------------------
def _extract_xfact_evidences(row: dict[str, Any]) -> list[str]:
    snippets: list[str] = []
    for k in range(1, 6):
        val = normalize_text(row.get(f"evidence_{k}", ""))
        if val and val.lower() not in ("nan", "none", "null"):
            snippets.append(val)
    return snippets


def _load_xfact_from_parquet() -> tuple[dict[str, pd.DataFrame], dict[str, list[str] | None]]:
    """Load utahnlp/x-fact from Hugging Face refs/convert/parquet without legacy .py scripts."""
    from datasets import load_dataset

    split_dfs: dict[str, pd.DataFrame] = {}
    label_names: dict[str, list[str] | None] = {}

    # Method 1: HF datasets revision="refs/convert/parquet"
    try:
        ds_dict = load_dataset("utahnlp/x-fact", "all_languages", revision="refs/convert/parquet")
        for split_name, ds in ds_dict.items():
            feat = ds.features.get("label")
            label_names[split_name] = list(feat.names) if hasattr(feat, "names") else None
            split_dfs[split_name] = ds.to_pandas()
        if split_dfs:
            print(f"[X-FACT] Loaded via HF refs/convert/parquet: {list(split_dfs.keys())}")
            return split_dfs, label_names
    except Exception as exc:
        print(f"[X-FACT] Primary HF Parquet revision call failed ({exc}); trying direct parquet glob...")

    # Method 2: Direct parquet builder over hf:// URI
    candidate_splits = ["train", "validation", "test", "ood", "zeroshot"]
    for split_name in candidate_splits:
        uri = f"hf://datasets/utahnlp/x-fact@refs/convert/parquet/all_languages/{split_name}/*.parquet"
        try:
            ds = load_dataset("parquet", data_files=uri, split="train")
            feat = ds.features.get("label")
            label_names[split_name] = list(feat.names) if hasattr(feat, "names") else None
            split_dfs[split_name] = ds.to_pandas()
        except Exception:
            continue

    if not split_dfs:
        raise RuntimeError("Could not load utahnlp/x-fact from Hugging Face Parquet branch.")
    print(f"[X-FACT] Loaded via direct hf:// parquet glob: {list(split_dfs.keys())}")
    return split_dfs, label_names


def _load_xfact_from_github_tsv() -> tuple[dict[str, pd.DataFrame], dict[str, list[str] | None]]:
    """Fallback loader downloading raw official X-FACT TSVs directly from GitHub."""
    split_dfs: dict[str, pd.DataFrame] = {}
    label_names: dict[str, list[str] | None] = {}

    chosen_base = None
    for base in GITHUB_TSV_BASES:
        test_url = f"{base}/{XFACT_RAW_FILES['train']}"
        try:
            with urllib.request.urlopen(test_url, timeout=20) as resp:
                if resp.status == 200:
                    chosen_base = base
                    break
        except Exception:
            continue

    if chosen_base is None:
        raise RuntimeError("All GitHub raw TSV URLs for utahnlp/x-fact failed.")

    print(f"[X-FACT] Downloading raw TSVs from fallback base: {chosen_base}")
    for split_name, fname in XFACT_RAW_FILES.items():
        url = f"{chosen_base}/{fname}"
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                raw_bytes = resp.read()
            df = pd.read_csv(
                io.BytesIO(raw_bytes),
                sep="\t",
                dtype=str,
                quoting=csv.QUOTE_NONE,
                on_bad_lines="skip",
                keep_default_na=False,
            )
            if "language" in df.columns:
                df = df[df["language"] != "language"].copy()
            split_dfs[split_name] = df
            label_names[split_name] = None
        except Exception as exc:
            print(f"[WARN] Could not download {url}: {exc}")

    if not split_dfs:
        raise RuntimeError("No X-FACT TSV splits could be downloaded from GitHub.")
    return split_dfs, label_names


def load_and_process_xfact() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, list[str]]]:
    """Load X-FACT for hi/ar/ru, inspect split coverage, and build unified train/val/test DataFrames."""
    try:
        raw_splits, label_names_map = _load_xfact_from_parquet()
    except Exception as exc:
        print(f"[X-FACT] Parquet loading failed ({exc}); falling back to official GitHub TSVs...")
        raw_splits, label_names_map = _load_xfact_from_github_tsv()

    # Inspect columns & per-language coverage across every split
    first_df = next(iter(raw_splits.values()))
    print(f"[X-FACT] Columns: {list(first_df.columns)}")
    lang_col = "language" if "language" in first_df.columns else "lang"

    coverage: dict[str, dict[str, int]] = {lang: {} for lang in XFACT_TARGET_LANGS}
    for split_name, df in raw_splits.items():
        if lang_col not in df.columns:
            continue
        counts = df[lang_col].astype(str).str.strip().value_counts().to_dict()
        for lang in XFACT_TARGET_LANGS:
            coverage[lang][split_name] = int(counts.get(lang, 0))

    print("\n[X-FACT] Per-Language Split Coverage:")
    cov_df = pd.DataFrame(coverage).T.fillna(0).astype(int)
    print(cov_df.to_string())

    eval_only_langs = [
        lang for lang in XFACT_TARGET_LANGS if coverage[lang].get("train", 0) == 0
    ]
    if eval_only_langs:
        print(f"[X-FACT] Marking languages with 0 train rows as evaluation-only: {eval_only_langs}")

    rows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    gold_evidences_by_id: dict[str, list[str]] = {}

    # Normalize split routing:
    # train -> train; validation/dev -> val; test/ood/zeroshot -> test
    for raw_split_name, df in raw_splits.items():
        feat_names = label_names_map.get(raw_split_name)
        target_split = (
            "train"
            if raw_split_name == "train"
            else "val"
            if raw_split_name in ("validation", "dev")
            else "test"
        )
        source_tag = (
            "xfact_zeroshot"
            if raw_split_name == "zeroshot"
            else "xfact_ood"
            if raw_split_name == "ood"
            else "xfact"
        )

        sub = df[df[lang_col].astype(str).str.strip().isin(XFACT_TARGET_LANGS)].copy()
        for row_idx, (_, rec) in enumerate(sub.iterrows()):
            lang = str(rec[lang_col]).strip()
            # Keep evaluation-only languages strictly out of train/val even if stray rows existed
            effective_split = "test" if (lang in eval_only_langs and target_split != "test") else target_split

            claim = normalize_text(rec.get("claim", ""))
            if not claim:
                continue

            mapped_label = map_xfact_label(rec.get("label"), feature_names=feat_names)
            if mapped_label is None:
                continue

            snippets = _extract_xfact_evidences(rec.to_dict())
            joined_evidence = " ||| ".join(snippets) if snippets else ""
            row_id = f"xfact_{raw_split_name}_{lang}_{row_idx:05d}"

            if snippets:
                gold_evidences_by_id[row_id] = snippets

            rows_by_split[effective_split].append(
                {
                    "id": row_id,
                    "group_id": row_id,
                    "lang": lang,
                    "claim": claim,
                    "evidence": joined_evidence,
                    "label": int(mapped_label),
                    "source": source_tag,
                    "split": effective_split,
                }
            )

    xf_train = pd.DataFrame(rows_by_split["train"])
    xf_val = pd.DataFrame(rows_by_split["val"])
    xf_test = pd.DataFrame(rows_by_split["test"])

    for split_lbl, frame in [("xfact_train", xf_train), ("xfact_val", xf_val), ("xfact_test", xf_test)]:
        validate_unified_df(frame, name=split_lbl)

    meta = {
        "xfact_coverage": coverage,
        "xfact_eval_only_langs": eval_only_langs,
    }
    return xf_train, xf_val, xf_test, meta, gold_evidences_by_id


# ---------------------------------------------------------------------------
# Aligned facebook/xnli Loader (premise -> evidence, hypothesis -> claim)
# ---------------------------------------------------------------------------
def load_and_process_xnli() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load XNLI for en/hi/ar/ru, align group_id across languages, and enforce directional NLI mapping."""
    from datasets import load_dataset

    lang_datasets = {}
    for lang in LANGS:
        print(f"[XNLI] Loading facebook/xnli ({lang})...")
        lang_datasets[lang] = load_dataset("facebook/xnli", lang)

    split_map = {"train": "train", "validation": "val", "test": "test"}
    for raw_split in split_map:
        lengths = {lang: len(lang_datasets[lang][raw_split]) for lang in LANGS}
        if len(set(lengths.values())) != 1:
            raise AssertionError(f"[XNLI] Length mismatch in split '{raw_split}': {lengths}")
        print(f"[XNLI] Split '{raw_split}' aligned length across all 4 langs: {next(iter(lengths.values()))}")

    # Deterministic group sampling on train (20k aligned groups saved; script 03 slices 5k/lang default)
    n_train_total = len(lang_datasets["en"]["train"])
    rng = np.random.default_rng(SEED)
    train_indices = np.sort(
        rng.choice(n_train_total, size=min(XNLI_SAVE_TRAIN_PER_LANG, n_train_total), replace=False)
    )

    split_frames: dict[str, pd.DataFrame] = {}
    for raw_split, unified_split in split_map.items():
        indices = train_indices if raw_split == "train" else range(len(lang_datasets["en"][raw_split]))
        records: list[dict[str, Any]] = []

        for lang in LANGS:
            ds_split = lang_datasets[lang][raw_split]
            if raw_split == "train":
                ds_split = ds_split.select(indices.tolist())

            premises = ds_split["premise"]
            hypotheses = ds_split["hypothesis"]
            labels = ds_split["label"]

            for pos, (prem, hyp, lbl) in enumerate(zip(premises, hypotheses, labels)):
                orig_idx = int(indices[pos]) if raw_split == "train" else pos
                group_id = f"xnli_{unified_split}_{orig_idx:06d}"
                claim = normalize_text(hyp)       # hypothesis -> claim
                evidence = normalize_text(prem)   # premise -> evidence
                if not claim or not evidence:
                    continue
                mapped_lbl = XNLI_LABEL_MAP[int(lbl)]
                records.append(
                    {
                        "id": f"{group_id}_{lang}",
                        "group_id": group_id,
                        "lang": lang,
                        "claim": claim,
                        "evidence": evidence,
                        "label": int(mapped_lbl),
                        "source": "xnli",
                        "split": unified_split,
                    }
                )

        df_out = pd.DataFrame(records)
        validate_unified_df(df_out, name=f"xnli_{unified_split}")
        split_frames[unified_split] = df_out

    # Zero group_id overlap + zero normalized English premise leakage check
    assert_no_split_leakage(split_frames["train"], split_frames["val"], split_frames["test"])

    en_train_prem = set(split_frames["train"].loc[split_frames["train"]["lang"] == "en", "evidence"])
    en_val_prem = set(split_frames["val"].loc[split_frames["val"]["lang"] == "en", "evidence"])
    en_test_prem = set(split_frames["test"].loc[split_frames["test"]["lang"] == "en", "evidence"])
    print(
        f"[XNLI] English premise overlap check: train∩val={len(en_train_prem & en_val_prem)}, "
        f"train∩test={len(en_train_prem & en_test_prem)}, val∩test={len(en_val_prem & en_test_prem)}"
    )

    return split_frames["train"], split_frames["val"], split_frames["test"]


# ---------------------------------------------------------------------------
# Deduplicated Evidence Corpus + Gold Doc Maps
# ---------------------------------------------------------------------------
def build_corpus_and_gold_maps(
    xnli_val: pd.DataFrame,
    xnli_test: pd.DataFrame,
    xf_train: pd.DataFrame,
    xf_val: pd.DataFrame,
    xf_test: pd.DataFrame,
    gold_evidences_by_id: dict[str, list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build deduplicated corpus.parquet and gold doc maps resolving XNLI premise multiplicity."""
    doc_lookup: dict[tuple[str, str], str] = {}
    corpus_rows: list[dict[str, str]] = []

    def _register_doc(lang: str, text: str, source: str) -> str:
        norm = normalize_text(text)
        key = (lang, norm)
        if key not in doc_lookup:
            doc_id = f"doc_{len(corpus_rows):06d}"
            doc_lookup[key] = doc_id
            corpus_rows.append(
                {
                    "doc_id": doc_id,
                    "lang": lang,
                    "text": norm,
                    "source": source,
                }
            )
        return doc_lookup[key]

    # 1) XNLI validation & test premises across all 4 languages
    xnli_gold_rows: list[dict[str, str]] = []
    for frame in (xnli_val, xnli_test):
        for rec in frame.itertuples(index=False):
            doc_id = _register_doc(rec.lang, rec.evidence, "xnli")
            xnli_gold_rows.append(
                {
                    "id": rec.id,
                    "group_id": rec.group_id,
                    "lang": rec.lang,
                    "split": rec.split,
                    "gold_doc_id": doc_id,
                }
            )

    # 2) Every individual X-FACT evidence_1..5 snippet across train/val/test
    xfact_gold_rows: list[dict[str, str]] = []
    for frame in (xf_train, xf_val, xf_test):
        for rec in frame.itertuples(index=False):
            snippets = gold_evidences_by_id.get(rec.id, [])
            doc_ids = [_register_doc(rec.lang, snip, rec.source) for snip in snippets if snip]
            xfact_gold_rows.append(
                {
                    "id": rec.id,
                    "lang": rec.lang,
                    "split": rec.split,
                    "gold_doc_ids": json.dumps(doc_ids),
                }
            )

    corpus_df = pd.DataFrame(corpus_rows)
    xnli_gold_df = pd.DataFrame(xnli_gold_rows)
    xfact_gold_df = pd.DataFrame(xfact_gold_rows)
    print(f"[CORPUS] Deduplicated corpus size: {len(corpus_df):,} documents")
    print(f"[CORPUS] Breakdown by lang & source:\n{corpus_df.groupby(['source', 'lang']).size()}")
    return corpus_df, xnli_gold_df, xfact_gold_df


# ---------------------------------------------------------------------------
# EDA Summary Table & Pitch Chart
# ---------------------------------------------------------------------------
def save_eda_outputs(
    frames: dict[str, pd.DataFrame],
    results_dir: Path,
) -> None:
    """Print class distributions per language/split and save summary CSV + PNG bar chart."""
    all_df = pd.concat(list(frames.values()), ignore_index=True)
    all_df["dataset"] = np.where(all_df["source"].str.startswith("xfact"), "X-FACT", "XNLI")
    all_df["label_name"] = all_df["label"].map(LABEL_ID2STR)

    summary = (
        all_df.groupby(["dataset", "split", "lang", "label_name"])
        .size()
        .reset_index(name="count")
        .sort_values(["dataset", "split", "lang", "label_name"])
    )
    summary_path = results_dir / "dataset_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\n[EDA] Dataset Summary saved to {summary_path}:")
    print(summary.to_string(index=False))

    # Plot 2-panel stacked bar chart: XNLI vs X-FACT class distribution by language & split
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    palette = {"Supports": "#2E8B57", "Refutes": "#C0392B", "Not Enough Info": "#2980B9"}

    for ax, ds_name in zip(axes, ["XNLI", "X-FACT"]):
        sub = all_df[all_df["dataset"] == ds_name]
        piv = (
            sub.groupby(["split", "lang", "label_name"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=["Supports", "Refutes", "Not Enough Info"], fill_value=0)
        )
        piv.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            color=[palette[c] for c in piv.columns],
            edgecolor="white",
            linewidth=0.5,
        )
        ax.set_title(f"{ds_name} Class Distribution by Split & Language", fontsize=11, fontweight="bold")
        ax.set_xlabel("(Split, Language)")
        ax.set_ylabel("Row Count")
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.legend(title="Unified Class", fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    chart_path = results_dir / "class_distribution.png"
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[EDA] Saved class distribution chart: {chart_path}")


# ---------------------------------------------------------------------------
# Entry Point (CPU-Safe: No GPU Assertion!)
# ---------------------------------------------------------------------------
def main(force: bool = False) -> dict[str, Path]:
    mount_drive_if_colab()
    paths = ensure_dirs()
    set_seed(SEED)
    print("[01] Running CPU-safe data ingestion & unified schema creation (no GPU required)...")

    targets = [
        paths["xfact_train"],
        paths["xfact_val"],
        paths["xfact_test"],
        paths["xnli_train"],
        paths["xnli_val"],
        paths["xnli_test"],
        paths["corpus"],
        paths["xnli_gold_doc_map"],
        paths["xfact_gold_doc_map"],
        paths["split_metadata"],
        paths["results_dir"] / "class_distribution.png",
    ]

    def _build() -> None:
        xf_train, xf_val, xf_test, xf_meta, gold_evidences = load_and_process_xfact()
        xn_train, xn_val, xn_test = load_and_process_xnli()
        corpus_df, xnli_gold_df, xfact_gold_df = build_corpus_and_gold_maps(
            xn_val, xn_test, xf_train, xf_val, xf_test, gold_evidences
        )

        xf_train.to_parquet(paths["xfact_train"], index=False)
        xf_val.to_parquet(paths["xfact_val"], index=False)
        xf_test.to_parquet(paths["xfact_test"], index=False)
        xn_train.to_parquet(paths["xnli_train"], index=False)
        xn_val.to_parquet(paths["xnli_val"], index=False)
        xn_test.to_parquet(paths["xnli_test"], index=False)
        corpus_df.to_parquet(paths["corpus"], index=False)
        xnli_gold_df.to_parquet(paths["xnli_gold_doc_map"], index=False)
        xfact_gold_df.to_parquet(paths["xfact_gold_doc_map"], index=False)

        meta = {
            **xf_meta,
            "xnli_saved_train_per_lang": int(len(xn_train) // len(LANGS)),
            "corpus_size": int(len(corpus_df)),
        }
        save_json(meta, paths["split_metadata"])

        save_eda_outputs(
            {
                "xfact_train": xf_train,
                "xfact_val": xf_val,
                "xfact_test": xf_test,
                "xnli_train": xn_train,
                "xnli_val": xn_val,
                "xnli_test": xn_test,
            },
            paths["results_dir"],
        )

    exists_or_build(targets, _build, force=force, description="01_setup_and_data artifacts")
    print("[01] Complete.")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PolyVerity Step 01: Setup & Unified Data Prep (CPU-safe)")
    parser.add_argument("--force", action="store_true", help="Rebuild datasets even if cached on Drive")
    args = parser.parse_args()
    main(force=args.force)
