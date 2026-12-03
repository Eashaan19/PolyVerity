"""Shared configuration, schema contracts, calibration math, script detection, and NLLB helper for PolyVerity."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Avoid Colab Secrets vault timeout hangs when HF_TOKEN is unset, and prevent transformers from
# downloading a duplicate ~2.3-2.5 GB safetensors auto-conversion file alongside pytorch_model.bin.
if not os.environ.get("HF_TOKEN"):
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

# ---------------------------------------------------------------------------
# Core Project Constants
# ---------------------------------------------------------------------------
PROJECT_NAME = "PolyVerity"
SEED = 42

LANGS: list[str] = ["en", "hi", "ar", "ru"]
XFACT_TARGET_LANGS: list[str] = ["hi", "ar", "ru"]
LANG_NAMES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "ar": "Arabic",
    "ru": "Russian",
}
NLLB_LANG_CODES: dict[str, str] = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "ar": "arb_Arab",
    "ru": "rus_Cyrl",
}

# Strict Unified 8-Column Parquet Contract
UNIFIED_COLUMNS: list[str] = [
    "id",
    "group_id",
    "lang",
    "claim",
    "evidence",
    "label",
    "source",
    "split",
]

# Unified 3-Class Mapping
LABEL_ID2STR: dict[int, str] = {
    0: "Supports",
    1: "Refutes",
    2: "Not Enough Info",
}
LABEL_STR2ID: dict[str, int] = {v: k for k, v in LABEL_ID2STR.items()}
ABSTAIN_LABEL = "Unverified / Low Confidence"
NO_EVIDENCE_LABEL = "No Relevant Evidence Found"
MIN_EVIDENCE_SIMILARITY = 0.60
EVIDENCE_DEDUP_COSINE = 0.88
EVIDENCE_DEDUP_JACCARD = 0.65
VALID_LABELS: set[int] = {0, 1, 2}

# facebook/xnli integer labels: 0=entailment, 1=neutral, 2=contradiction
XNLI_LABEL_MAP: dict[int, int] = {
    0: 0,  # entailment -> Supports
    1: 2,  # neutral -> Not Enough Info
    2: 1,  # contradiction -> Refutes
}

# utahnlp/x-fact 7-class string labels (normalized lowercase)
XFACT_LABEL_MAP: dict[str, int] = {
    "true": 0,
    "mostly true": 0,
    "false": 1,
    "mostly false": 1,
    "partly true/misleading": 2,
    "partly true": 2,
    "complicated/hard to categorize": 2,
    "complicated/hard to categorise": 2,
    "complicated": 2,
    "hard to categorize": 2,
    "other": 2,
    "unverifiable": 2,
}

# Models & Training Hyperparameters
BGE_MODEL_NAME = "BAAI/bge-m3"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
VERIFIER_MODEL_NAME = "microsoft/mdeberta-v3-base"
VERIFIER_V2_MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
VERIFIER_V2_ALT_MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
VERIFIER_V2_MODEL_CHOICES: dict[str, str] = {
    "mnli-xnli": VERIFIER_V2_MODEL_NAME,
    "2mil7": VERIFIER_V2_ALT_MODEL_NAME,
}
VERIFIER_V3_MODEL_NAME = "FacebookAI/xlm-roberta-large"
VERIFIER_V4_MODEL_NAME = VERIFIER_V2_ALT_MODEL_NAME
FALLBACK_VERIFIER_MODEL_NAME = "xlm-roberta-base"
NLLB_MODEL_NAME = "facebook/nllb-200-distilled-600M"

MAX_BGE_LEN = 512
MAX_RERANKER_LEN = 512
MAX_VERIFIER_LEN = 256
HYBRID_RRF_K = 60

# Data Balance & Cost Controls
XNLI_SAVE_TRAIN_PER_LANG = 20_000
XNLI_TRAIN_PER_LANG = 5_000  # Default balanced mix: 20k XNLI + ~3k X-FACT train
TWO_STAGE_TRAINING = False
TRANSLATE_TEST_CAP_PER_LANG = 500

# Calibration & Abstention
ABSTENTION_TARGET_PRECISION = 0.85
ECE_NUM_BINS = 15

# Default Google Drive Mount Root on Colab
COLAB_DRIVE_ROOT = Path("/content/drive/MyDrive/PolyVerity")


# ---------------------------------------------------------------------------
# Environment, Paths & Google Drive Auto-Creation
# ---------------------------------------------------------------------------
def is_colab() -> bool:
    """Return True when executing inside a Google Colab runtime."""
    try:
        import google.colab  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return Path("/content").exists() and os.environ.get("COLAB_RELEASE_TAG") is not None


def mount_drive_if_colab(mount_point: str = "/content/drive") -> bool:
    """Mount Google Drive if running inside Google Colab and not yet mounted."""
    if not is_colab():
        return False
    mp = Path(mount_point)
    if (mp / "MyDrive").exists():
        return True
    from google.colab import drive  # type: ignore

    drive.mount(mount_point, force_remount=False)
    return (mp / "MyDrive").exists()


def get_base_dir(base_dir: str | Path | None = None) -> Path:
    """Resolve the active PolyVerity root directory (Drive on Colab, env override, or local)."""
    if base_dir is not None:
        return Path(base_dir)
    env_root = os.environ.get("POLYVERITY_ROOT")
    if env_root:
        return Path(env_root)
    if Path("/content/drive/MyDrive").exists():
        return COLAB_DRIVE_ROOT
    return Path(__file__).resolve().parent


def get_paths(base_dir: str | Path | None = None) -> dict[str, Path]:
    """Return a dictionary of all canonical project and artifact paths."""
    root = get_base_dir(base_dir)
    data_dir = root / "data"
    index_dir = root / "index"
    query_cache_dir = index_dir / "query_cache"
    baselines_dir = root / "baselines"
    retrieved_dir = root / "retrieved"
    models_dir = root / "models"
    checkpoints_dir = models_dir / "checkpoints"
    checkpoints_v2_dir = models_dir / "checkpoints_v2"
    checkpoints_v3_dir = models_dir / "checkpoints_v3"
    checkpoints_v4_dir = models_dir / "checkpoints_v4"
    mdeberta_best_dir = models_dir / "mdeberta_best"
    mdeberta_v2_dir = models_dir / "mdeberta_v2_best"
    xlmr_v3_dir = models_dir / "xlmr_large_v3_best"
    bge_v4_dir = models_dir / "bge_m3_v4_best"
    mdeberta_v4_dir = models_dir / "mdeberta_2mil7_v4_best"
    translations_dir = root / "translations"
    results_dir = root / "results"

    return {
        "root": root,
        "data_dir": data_dir,
        "index_dir": index_dir,
        "query_cache_dir": query_cache_dir,
        "baselines_dir": baselines_dir,
        "retrieved_dir": retrieved_dir,
        "models_dir": models_dir,
        "checkpoints_dir": checkpoints_dir,
        "checkpoints_v2_dir": checkpoints_v2_dir,
        "checkpoints_v3_dir": checkpoints_v3_dir,
        "checkpoints_v4_dir": checkpoints_v4_dir,
        "mdeberta_best_dir": mdeberta_best_dir,
        "mdeberta_v2_dir": mdeberta_v2_dir,
        "xlmr_v3_dir": xlmr_v3_dir,
        "bge_v4_dir": bge_v4_dir,
        "mdeberta_v4_dir": mdeberta_v4_dir,
        "translations_dir": translations_dir,
        "results_dir": results_dir,
        # Canonical Files
        "xfact_train": data_dir / "xfact_train.parquet",
        "xfact_val": data_dir / "xfact_val.parquet",
        "xfact_test": data_dir / "xfact_test.parquet",
        "xnli_train": data_dir / "xnli_train.parquet",
        "xnli_val": data_dir / "xnli_val.parquet",
        "xnli_test": data_dir / "xnli_test.parquet",
        "corpus": data_dir / "corpus.parquet",
        "xnli_gold_doc_map": data_dir / "xnli_gold_doc_map.parquet",
        "xfact_gold_doc_map": data_dir / "xfact_gold_doc_map.parquet",
        "split_metadata": data_dir / "split_metadata.json",
        "faiss_index": index_dir / "bge_m3.faiss",
        "faiss_index_v4": index_dir / "bge_m3_v4.faiss",
        "corpus_ids": index_dir / "corpus_ids.npy",
        "bm25_pkl": baselines_dir / "bm25.pkl",
        "tfidf_char_retriever": baselines_dir / "tfidf_char_retriever.joblib",
        "tfidf_lr_claim": baselines_dir / "tfidf_lr_claim.joblib",
        "tfidf_lr_bm25": baselines_dir / "tfidf_lr_bm25.joblib",
        "retrieved_train": retrieved_dir / "train_top5.parquet",
        "retrieved_val": retrieved_dir / "val_top5.parquet",
        "retrieved_test": retrieved_dir / "test_top5.parquet",
        "reranked_val": retrieved_dir / "val_reranked_top5.parquet",
        "reranked_test": retrieved_dir / "test_reranked_top5.parquet",
        "reranked_cal_clean": retrieved_dir / "cal_clean_reranked_top5.parquet",
        "reranked_v3_val": retrieved_dir / "val_reranked_v3_top10.parquet",
        "reranked_v3_test": retrieved_dir / "test_reranked_v3_top10.parquet",
        "reranked_v4_val": retrieved_dir / "val_reranked_v4_top10.parquet",
        "reranked_v4_test": retrieved_dir / "test_reranked_v4_top10.parquet",
        "temperature_json": models_dir / "temperature.json",
        "threshold_json": models_dir / "threshold.json",
        "temperature_v2_json": models_dir / "temperature_v2.json",
        "threshold_v2_json": models_dir / "threshold_v2.json",
        "temperature_v3_json": models_dir / "temperature_v3.json",
        "threshold_v3_json": models_dir / "threshold_v3.json",
        "temperature_v4_json": models_dir / "temperature_v4.json",
        "threshold_v4_json": models_dir / "threshold_v4.json",
        "nllb_cache": translations_dir / "nllb_cache.parquet",
        "demo_cache": results_dir / "demo_cache.json",
        "curated_kb": Path(__file__).resolve().parent / "kb" / "curated_factual_passages.json",
    }


def ensure_dirs(base_dir: str | Path | None = None) -> dict[str, Path]:
    """Create the PolyVerity directory tree (including Google Drive on Colab) if missing."""
    paths = get_paths(base_dir)
    dir_keys = [
        "root",
        "data_dir",
        "index_dir",
        "query_cache_dir",
        "baselines_dir",
        "retrieved_dir",
        "models_dir",
        "checkpoints_dir",
        "checkpoints_v2_dir",
        "checkpoints_v3_dir",
        "checkpoints_v4_dir",
        "mdeberta_best_dir",
        "mdeberta_v2_dir",
        "xlmr_v3_dir",
        "bge_v4_dir",
        "mdeberta_v4_dir",
        "translations_dir",
        "results_dir",
    ]
    for key in dir_keys:
        paths[key].mkdir(parents=True, exist_ok=True)
    return paths


def exists_or_build(
    target_paths: Path | Sequence[Path],
    build_fn: Callable[[], Any],
    force: bool = False,
    description: str = "",
) -> bool:
    """Skip build_fn if all target_paths already exist and are non-empty; return True if built."""
    targets = [Path(target_paths)] if isinstance(target_paths, (str, Path)) else [Path(p) for p in target_paths]

    def _ready(p: Path) -> bool:
        if not p.exists():
            return False
        if p.is_dir():
            return any(p.iterdir())
        return p.stat().st_size > 0

    if not force and all(_ready(p) for p in targets):
        label = description or ", ".join(p.name for p in targets)
        print(f"[SKIP] Found existing artifact(s): {label}")
        return False

    label = description or ", ".join(p.name for p in targets)
    print(f"[BUILD] Generating: {label}")
    build_fn()
    return True


# ---------------------------------------------------------------------------
# Reproducibility & Hardware Helpers (Lazy torch imports for CPU-only safety)
# ---------------------------------------------------------------------------
def set_seed(seed: int = SEED) -> None:
    """Set Python, NumPy, and PyTorch (if installed) random seeds deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def assert_gpu_available(allow_cpu: bool = False) -> str:
    """Verify CUDA GPU availability for heavy stages (02-04); fail loudly if missing."""
    import torch

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = get_vram_gb()
        bf16_ok = torch.cuda.is_bf16_supported()
        print(f"[GPU] Using {name} | VRAM: {vram:.2f} GB | bf16 supported: {bf16_ok}")
        return "cuda"
    if allow_cpu:
        print("[WARN] CUDA GPU not detected; proceeding on CPU because allow_cpu=True.")
        return "cpu"
    raise RuntimeError(
        "CUDA GPU is required for this stage. In Google Colab: Runtime -> Change runtime type -> L4 GPU (or T4 GPU)."
    )


def get_vram_gb() -> float:
    """Return total VRAM (GB) of GPU 0, or 0.0 when running on CPU."""
    try:
        import torch

        if not torch.cuda.is_available():
            return 0.0
        props = torch.cuda.get_device_properties(0)
        return float(props.total_memory) / (1024**3)
    except ImportError:
        return 0.0


def get_precision_flags() -> dict[str, bool]:
    """Select native bf16 on L4/A100, fp16 on T4, or fp32 on CPU."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {"bf16": False, "fp16": False}
        bf16 = torch.cuda.get_device_capability(0)[0] >= 8
        return {"bf16": bf16, "fp16": not bf16}
    except ImportError:
        return {"bf16": False, "fp16": False}


def get_torch_dtype() -> Any:
    """Return torch.bfloat16 on bf16-capable GPUs, torch.float16 on T4, else torch.float32."""
    import torch

    flags = get_precision_flags()
    if flags["bf16"]:
        return torch.bfloat16
    if flags["fp16"]:
        return torch.float16
    return torch.float32


def free_gpu(*objs: Any) -> None:
    """Release model references, run garbage collection, and clear CUDA cache."""
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Text Normalization, Mixed-Script Language Detection & Schema Validation
# ---------------------------------------------------------------------------
def normalize_text(text: Any) -> str:
    """Collapse whitespace and normalize Unicode NFKC without stripping script punctuation."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    return re.sub(r"\s+", " ", s).strip()


def _char_script(ch: str) -> str | None:
    """Classify a single Unicode letter/mark into 'hi', 'ar', 'ru', 'en', or None."""
    cat = unicodedata.category(ch)
    if not cat or cat[0] not in ("L", "M"):
        return None
    cp = ord(ch)
    # Devanagari + Devanagari Extended
    if (0x0900 <= cp <= 0x097F) or (0xA8E0 <= cp <= 0xA8FF):
        return "hi"
    # Arabic + Arabic Supplement + Arabic Extended-A + Presentation Forms
    if (
        (0x0600 <= cp <= 0x06FF)
        or (0x0750 <= cp <= 0x077F)
        or (0x08A0 <= cp <= 0x08FF)
        or (0xFB50 <= cp <= 0xFDFF)
        or (0xFE70 <= cp <= 0xFEFF)
    ):
        return "ar"
    # Cyrillic + Cyrillic Supplement
    if 0x0400 <= cp <= 0x052F:
        return "ru"
    # Basic & Extended Latin letters
    if cat[0] == "L" and ((0x0041 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF)):
        return "en"
    return None


def detect_lang(text: str, non_latin_threshold: float = 0.15) -> str:
    """Detect en/hi/ar/ru by counting Unicode script block proportions across letters & marks.

    Selects the dominant non-Latin script ('hi', 'ar', or 'ru') whenever its share of
    script characters exceeds 15%, preventing mixed-script claims like 'WHO ने कहा...'
    or 'COVID-19 вакцина' from being misclassified as English.
    """
    if not text:
        return "en"

    counts = {"en": 0, "hi": 0, "ar": 0, "ru": 0}
    for ch in text:
        script = _char_script(ch)
        if script is not None:
            counts[script] += 1

    total = sum(counts.values())
    if total == 0:
        return "en"

    non_latin = {k: counts[k] for k in ("hi", "ar", "ru")}
    best_non_latin = max(non_latin, key=non_latin.get)
    if non_latin[best_non_latin] / total > non_latin_threshold:
        return best_non_latin
    return "en"


def map_xfact_label(raw_label: Any, feature_names: Sequence[str] | None = None) -> int | None:
    """Map an X-FACT ClassLabel integer or raw string label into unified {0, 1, 2}."""
    if raw_label is None or (isinstance(raw_label, float) and np.isnan(raw_label)):
        return None
    if isinstance(raw_label, (int, np.integer)):
        idx = int(raw_label)
        if feature_names is not None and 0 <= idx < len(feature_names):
            raw_label = feature_names[idx]
        else:
            return None
    norm = normalize_text(str(raw_label)).lower()
    return XFACT_LABEL_MAP.get(norm)


def validate_unified_df(df: pd.DataFrame, name: str = "dataset") -> pd.DataFrame:
    """Validate the strict 8-column Parquet schema, non-empty claims, languages, and labels."""
    if list(df.columns) != UNIFIED_COLUMNS:
        raise ValueError(
            f"[{name}] Schema mismatch: expected {UNIFIED_COLUMNS}, got {list(df.columns)}"
        )
    if len(df) == 0:
        raise ValueError(f"[{name}] DataFrame is empty.")

    claims = df["claim"].fillna("").astype(str).str.strip()
    empty_claims = int((claims == "").sum())
    if empty_claims > 0:
        raise ValueError(f"[{name}] Found {empty_claims} empty claim rows.")

    labels = set(pd.to_numeric(df["label"], errors="coerce").dropna().astype(int).unique())
    if not labels.issubset(VALID_LABELS) or df["label"].isna().any():
        raise ValueError(f"[{name}] Invalid labels found: {df['label'].unique().tolist()}")

    langs = set(df["lang"].dropna().astype(str).unique())
    if not langs.issubset(set(LANGS)) or df["lang"].isna().any():
        raise ValueError(f"[{name}] Unexpected languages found: {langs}")

    return df


def assert_no_split_leakage(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> None:
    """Assert zero group_id overlap across train, validation, and test splits."""
    tr_g = set(train_df["group_id"].astype(str))
    va_g = set(val_df["group_id"].astype(str))
    te_g = set(test_df["group_id"].astype(str))

    ov_tv = tr_g & va_g
    ov_tt = tr_g & te_g
    ov_vt = va_g & te_g
    if ov_tv or ov_tt or ov_vt:
        raise AssertionError(
            f"Split leakage detected! train∩val={len(ov_tv)}, train∩test={len(ov_tt)}, val∩test={len(ov_vt)}"
        )


def tokenize_claim_evidence(
    tokenizer: Any,
    claims: Sequence[str],
    evidences: Sequence[str],
    max_length: int = MAX_VERIFIER_LEN,
    padding: bool | str = False,
    return_tensors: str | None = None,
) -> Any:
    """Enforce one consistent directional NLI pair order: (claim, evidence).

    Truncates evidence first ('only_second') so the claim is preserved intact, falling back
    to 'longest_first' only if an unusually long claim prevents 'only_second' truncation.
    """
    claims_list = [normalize_text(c) for c in claims]
    evid_list = [normalize_text(e) for e in evidences]
    kwargs: dict[str, Any] = {
        "max_length": max_length,
        "padding": padding,
    }
    if return_tensors is not None:
        kwargs["return_tensors"] = return_tensors

    try:
        return tokenizer(claims_list, evid_list, truncation="only_second", **kwargs)
    except Exception:
        return tokenizer(claims_list, evid_list, truncation="longest_first", **kwargs)


def tokenize_evidence_claim(
    tokenizer: Any,
    claims: Sequence[str],
    evidences: Sequence[str],
    max_length: int = MAX_VERIFIER_LEN,
    padding: bool | str = False,
    return_tensors: str | None = None,
) -> Any:
    """Standard NLI premise-first pair order for V2: (evidence, claim) with truncation='only_first'.

    Truncates long evidence first so the claim (hypothesis) is preserved intact, matching the
    pretraining convention of MoritzLaurer/mDeBERTa-v3-base-mnli-xnli and 2mil7.
    """
    claims_list = [normalize_text(c) for c in claims]
    evid_list = [normalize_text(e) for e in evidences]
    kwargs: dict[str, Any] = {
        "max_length": max_length,
        "padding": padding,
    }
    if return_tensors is not None:
        kwargs["return_tensors"] = return_tensors

    try:
        return tokenizer(evid_list, claims_list, truncation="only_first", **kwargs)
    except Exception:
        return tokenizer(evid_list, claims_list, truncation="longest_first", **kwargs)


# ---------------------------------------------------------------------------
# Calibration (Temperature Scaling, 15-Bin ECE) & Abstention Math
# ---------------------------------------------------------------------------
def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable temperature-scaled softmax over the last axis."""
    arr = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    arr = arr - np.max(arr, axis=-1, keepdims=True)
    exp = np.exp(arr)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def compute_nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Compute mean cross-entropy (negative log-likelihood) for logits and integer labels."""
    probs = softmax_np(logits, temperature=temperature)
    y = np.asarray(labels, dtype=np.int64)
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def compute_ece(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = ECE_NUM_BINS
) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    accuracies = (predictions == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info: list[dict[str, float]] = []
    n = len(y)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
        else:
            avg_conf = float((lo + hi) / 2.0)
            avg_acc = 0.0
        bins_info.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": float(count),
                "avg_confidence": avg_conf,
                "avg_accuracy": avg_acc,
            }
        )

    return float(ece), bins_info


def fit_temperature_lbfgs(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on validation logits minimizing NLL via L-BFGS-B."""
    logits_arr = np.asarray(logits, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)

    def _objective(log_t: np.ndarray) -> float:
        temp = float(np.exp(np.clip(log_t[0], -5.0, 5.0)))
        return compute_nll(logits_arr, labels_arr, temperature=temp)

    res = minimize(_objective, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(-3.0, 3.5)])
    best_t = float(np.exp(res.x[0]))
    return max(0.05, min(best_t, 20.0))


def select_abstention_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    target_precision: float = ABSTENTION_TARGET_PRECISION,
    min_coverage: float = 0.25,
) -> dict[str, Any]:
    """Sweep confidence thresholds to choose tau achieving ~target_precision with max coverage."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    confidences = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    n = len(y)

    candidates = np.round(np.linspace(0.35, 0.98, 64), 4)
    curve: list[dict[str, float]] = []
    qualifying: list[dict[str, float]] = []

    for tau in candidates:
        keep = confidences >= tau
        cov = float(np.mean(keep))
        if int(np.sum(keep)) == 0:
            continue
        sel_acc = float(np.mean(preds[keep] == y[keep]))
        # Selective macro precision across classes predicted within kept subset
        class_precs = []
        for cls_id in (0, 1, 2):
            pred_cls = keep & (preds == cls_id)
            if int(np.sum(pred_cls)) > 0:
                class_precs.append(float(np.mean(y[pred_cls] == cls_id)))
        sel_macro_prec = float(np.mean(class_precs)) if class_precs else sel_acc
        row = {
            "threshold": float(tau),
            "coverage": cov,
            "selective_accuracy": sel_acc,
            "selective_macro_precision": sel_macro_prec,
            "kept_count": float(np.sum(keep)),
            "total_count": float(n),
        }
        curve.append(row)
        if sel_acc >= target_precision and cov >= min_coverage:
            qualifying.append(row)

    if qualifying:
        # Highest coverage (lowest threshold) that meets target_precision
        chosen = sorted(qualifying, key=lambda r: (-r["coverage"], r["threshold"]))[0]
    elif curve:
        # Fallback: threshold maximizing selective_accuracy while keeping >= min_coverage
        feasible = [r for r in curve if r["coverage"] >= min_coverage] or curve
        chosen = sorted(feasible, key=lambda r: (-r["selective_accuracy"], -r["coverage"]))[0]
    else:
        chosen = {
            "threshold": 0.50,
            "coverage": 1.0,
            "selective_accuracy": float(np.mean(preds == y)),
            "selective_macro_precision": float(np.mean(preds == y)),
            "kept_count": float(n),
            "total_count": float(n),
        }

    return {
        "threshold": float(chosen["threshold"]),
        "target_precision": float(target_precision),
        "val_coverage": float(chosen["coverage"]),
        "val_selective_accuracy": float(chosen["selective_accuracy"]),
        "val_selective_macro_precision": float(chosen["selective_macro_precision"]),
        "curve": curve,
    }


def apply_abstention(probs: np.ndarray, threshold: float) -> tuple[str, float, int]:
    """Return (verdict_label, max_confidence, raw_pred_id) with abstention below threshold."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    pred_id = int(np.argmax(p))
    conf = float(p[pred_id])
    if conf < float(threshold):
        return ABSTAIN_LABEL, conf, pred_id
    return LABEL_ID2STR[pred_id], conf, pred_id


# ---------------------------------------------------------------------------
# V2 Accuracy Upgrade Helpers: RRF Fusion, Cross-Encoder Reranker & Per-Lang T
# ---------------------------------------------------------------------------
def reciprocal_rank_fusion(
    dense_indices: Sequence[int],
    lexical_indices: Sequence[int],
    rrf_k: int = HYBRID_RRF_K,
    top_k: int = 20,
    dense_weight: float = 1.0,
    lexical_weight: float = 0.65,
) -> list[int]:
    """Fuse dense and lexical candidate index rankings using weighted Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    for rank, idx in enumerate(dense_indices, start=1):
        i = int(idx)
        if i >= 0:
            scores[i] = scores.get(i, 0.0) + dense_weight / (rrf_k + rank)
    for rank, idx in enumerate(lexical_indices, start=1):
        i = int(idx)
        if i >= 0:
            scores[i] = scores.get(i, 0.0) + lexical_weight / (rrf_k + rank)
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [idx for idx, _ in ordered[:top_k]]


def reciprocal_rank_fusion_multi(
    ranked_lists: Sequence[Sequence[int]],
    weights: Sequence[float] | None = None,
    rrf_k: int = HYBRID_RRF_K,
    top_k: int = 80,
) -> tuple[list[int], dict[int, float]]:
    """Fuse N candidate rankings (e.g., BGE-M3 dense + BM25 + Char-TFIDF) via weighted RRF."""
    w_list = list(weights) if weights is not None else [1.0] * len(ranked_lists)
    scores: dict[int, float] = {}
    for w, cand_list in zip(w_list, ranked_lists):
        if w <= 0.0:
            continue
        for rank, idx in enumerate(cand_list, start=1):
            i = int(idx)
            if i >= 0:
                scores[i] = scores.get(i, 0.0) + float(w) / (rrf_k + rank)
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    top_indices = [idx for idx, _ in ordered]
    top_scores = {idx: float(sc) for idx, sc in ordered}
    return top_indices, top_scores


def deduplicate_candidate_indices(
    cand_indices: Sequence[int],
    unit_vecs: np.ndarray | None,
    top_k: int = 24,
    dedup_cosine: float = 0.86,
    norm_texts: Sequence[str] | None = None,
) -> list[int]:
    """Greedy unsupervised cross-lingual deduplication over ranked candidate corpus indices.

    Eliminates 4-language parallel-translation crowding (en/hi/ar/ru copies of the same premise)
    using only FAISS unit-norm vectors and optional boilerplate-stripped text keys.
    Set dedup_cosine > 1.0 to disable vector deduplication cleanly for ablation.
    """
    selected: list[int] = []
    selected_vecs: list[np.ndarray] = []
    seen_ids: set[int] = set()
    seen_texts: set[str] = set()
    use_vec = unit_vecs is not None and dedup_cosine <= 1.0

    for raw_idx in cand_indices:
        idx = int(raw_idx)
        if idx < 0 or idx in seen_ids:
            continue
        if norm_texts is not None and 0 <= idx < len(norm_texts):
            t_key = norm_texts[idx]
            if t_key and t_key in seen_texts:
                continue
        else:
            t_key = ""

        if use_vec and 0 <= idx < len(unit_vecs):
            vec = unit_vecs[idx]
            if selected_vecs:
                sims = np.asarray(selected_vecs, dtype=np.float32) @ vec
                if float(np.max(sims)) >= dedup_cosine:
                    continue
            selected_vecs.append(vec)

        seen_ids.add(idx)
        if t_key:
            seen_texts.add(t_key)
        selected.append(idx)
        if len(selected) >= top_k:
            break
    return selected


def build_conflict_free_batches(
    group_keys: Sequence[str],
    batch_size: int,
    seed: int = SEED,
) -> list[list[int]]:
    """Pack sample indices into batches with zero duplicate group_keys inside any batch.

    Essential for contrastive InfoNCE fine-tuning on XNLI where 4 parallel languages and
    multiple hypotheses share the same underlying premise (preventing false in-batch negatives).
    """
    n = len(group_keys)
    if n == 0 or batch_size <= 0:
        return []
    rng = np.random.default_rng(seed)
    order = rng.permutation(n).tolist()

    buckets: dict[str, list[int]] = {}
    for idx in order:
        buckets.setdefault(str(group_keys[idx]), []).append(idx)

    key_list = sorted(buckets.keys(), key=lambda k: (-len(buckets[k]), k))
    n_batches = max(1, (n + batch_size - 1) // batch_size)
    max_mult = len(buckets[key_list[0]]) if key_list else 1
    n_batches = max(n_batches, max_mult)

    batches: list[list[int]] = [[] for _ in range(n_batches)]
    batch_keys: list[set[str]] = [set() for _ in range(n_batches)]
    cursor = 0

    for k in key_list:
        items = buckets[k]
        for idx in items:
            placed = False
            for offset in range(n_batches):
                b = (cursor + offset) % n_batches
                if len(batches[b]) < batch_size and k not in batch_keys[b]:
                    batches[b].append(idx)
                    batch_keys[b].add(k)
                    cursor = (b + 1) % n_batches
                    placed = True
                    break
            if not placed:
                batches.append([idx])
                batch_keys.append({k})
                n_batches += 1

    valid_batches = [b for b in batches if len(b) >= 2]
    b_perm = rng.permutation(len(valid_batches)).tolist()
    return [valid_batches[i] for i in b_perm]


def fit_per_language_temperatures(
    logits: np.ndarray,
    labels: np.ndarray,
    langs: Sequence[str],
    min_lang_samples: int = 30,
) -> dict[str, float]:
    """Fit a global scalar temperature plus per-language LBFGS temperatures on validation logits."""
    logits_arr = np.asarray(logits, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    lang_arr = np.asarray([str(x) for x in langs])

    global_t = fit_temperature_lbfgs(logits_arr, labels_arr)
    temps: dict[str, float] = {"global": float(global_t)}
    for lg in LANGS:
        mask = lang_arr == lg
        if int(np.sum(mask)) >= min_lang_samples:
            temps[lg] = float(fit_temperature_lbfgs(logits_arr[mask], labels_arr[mask]))
        else:
            temps[lg] = float(global_t)
    return temps


def apply_per_language_temperature(
    logits: np.ndarray,
    langs: Sequence[str],
    temps: dict[str, float],
) -> np.ndarray:
    """Apply per-language temperature scaling row-wise and return calibrated probabilities."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    default_t = float(temps.get("global", temps.get("temperature", 1.0)))
    t_vec = np.asarray(
        [max(float(temps.get(str(lg), default_t)), 1e-6) for lg in langs],
        dtype=np.float64,
    )[:, None]
    scaled = arr / t_vec
    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp = np.exp(scaled)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def weighted_passage_pooling(
    passage_probs: np.ndarray,
    passage_scores: np.ndarray,
    alpha: float = 4.0,
) -> np.ndarray:
    """Combine per-passage class probabilities weighted by softmax(alpha * relevance_score).

    passage_probs: shape (N, K, 3) with optional NaN slices for missing passages.
    passage_scores: shape (N, K) with relevance scores (NaN or -inf for missing passages).
    """
    probs = np.asarray(passage_probs, dtype=np.float64)
    scores = np.asarray(passage_scores, dtype=np.float64)
    valid = (~np.isnan(probs).any(axis=-1)) & np.isfinite(scores)

    masked_scores = np.where(valid, alpha * scores, -1e9)
    max_s = np.max(masked_scores, axis=1, keepdims=True)
    exp_w = np.where(valid, np.exp(masked_scores - max_s), 0.0)
    sum_w = np.sum(exp_w, axis=1, keepdims=True)
    # Guard rows where all passages were invalid
    weights = np.where(sum_w > 0, exp_w / np.where(sum_w > 0, sum_w, 1.0), 0.0)
    safe_probs = np.where(valid[:, :, None], probs, 0.0)
    pooled = np.sum(safe_probs * weights[:, :, None], axis=1)
    row_sums = pooled.sum(axis=1, keepdims=True)
    return np.where(row_sums > 0, pooled / np.where(row_sums > 0, row_sums, 1.0), 1.0 / 3.0)


def decisive_top5_aggregation(
    passage_probs: np.ndarray,
    passage_scores: np.ndarray,
    gamma: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Simple, viva-friendly Decisive Top-5 aggregation rule (no ML meta-model).

    For each claim with up to K calibrated passage probability vectors [Supports, Refutes, NEI]
    and retrieval/blended weights w_k in [0, 1]:
      - Compute weighted stance scores: sup_k = w_k * P_k(Supports), ref_k = w_k * P_k(Refutes).
      - Find best_sup = max_k sup_k and best_ref = max_k ref_k.
      - If max(best_sup, best_ref) >= gamma, predict the winning stance (Supports=0 or Refutes=1);
        otherwise predict Not Enough Info (2).

    Returns (preds, probs) where probs has shape (N, 3) and probs.argmax(axis=1) == preds.
    """
    probs_arr = np.asarray(passage_probs, dtype=np.float64)
    scores_arr = np.asarray(passage_scores, dtype=np.float64)
    n = probs_arr.shape[0]
    out_preds = np.full(n, 2, dtype=np.int64)
    out_probs = np.zeros((n, 3), dtype=np.float64)
    out_probs[:, 2] = 1.0

    for i in range(n):
        valid = (~np.isnan(probs_arr[i]).any(axis=-1)) & np.isfinite(scores_arr[i])
        if not np.any(valid):
            continue
        p_v = probs_arr[i, valid]
        w_v = np.clip(scores_arr[i, valid], 0.05, 1.0)

        sup_sc = w_v * p_v[:, 0]
        ref_sc = w_v * p_v[:, 1]
        k_sup = int(np.argmax(sup_sc))
        k_ref = int(np.argmax(ref_sc))
        best_sup = float(sup_sc[k_sup])
        best_ref = float(ref_sc[k_ref])
        winner_sc = max(best_sup, best_ref)

        if winner_sc >= gamma:
            winner = 0 if best_sup >= best_ref else 1
            k_win = k_sup if winner == 0 else k_ref
            vec = p_v[k_win].copy()
            # Ensure argmax strictly matches the decisive stance rule while preserving calibrated probabilities
            other = 1 - winner
            if vec[winner] <= max(vec[other], vec[2]):
                vec[other] = min(vec[other], vec[winner] - 1e-4)
                vec[2] = min(vec[2], vec[winner] - 1e-4)
                vec = np.clip(vec, 1e-6, 1.0)
            vec /= vec.sum()
            out_preds[i] = winner
            out_probs[i] = vec
        else:
            vec = p_v[0].copy()
            vec[2] = max(vec[2], 1.0 - winner_sc, max(vec[0], vec[1]) + 1e-4)
            vec = np.clip(vec, 1e-6, 1.0)
            vec /= vec.sum()
            out_preds[i] = 2
            out_probs[i] = vec

    return out_preds, out_probs


def asymmetric_decisive_topk_aggregation(
    passage_probs: np.ndarray,
    passage_scores: np.ndarray,
    gamma_sup: float = 0.35,
    gamma_ref: float = 0.25,
    beta: float = 0.50,
    nei_ratio: float = 1.0,
    max_k: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Viva-friendly Asymmetric Stance-Dominant Decisive Top-K aggregation (pure NumPy, 4 scalars).

    Fixes two V2 limitations:
      1. Retrieval similarity bias against Refutes: contradicting passages have lower cosine/reranker
         similarity than entailing passages, so separate (gamma_sup, gamma_ref) and dampened retrieval
         weights w_k**beta prevent Refutes from collapsing into NEI.
      2. NEI override guard: a passage may only vote for Supports/Refutes if P_k(stance) >= nei_ratio * P_k(NEI),
         preventing noisy high-similarity web snippets (e.g. X-FACT) from overriding NEI verdicts.

    Returns (preds, probs) where probs has shape (N, 3) and probs.argmax(axis=1) == preds.
    """
    probs_arr = np.asarray(passage_probs, dtype=np.float64)
    scores_arr = np.asarray(passage_scores, dtype=np.float64)
    if max_k is not None:
        probs_arr = probs_arr[:, :max_k, :]
        scores_arr = scores_arr[:, :max_k]

    n = probs_arr.shape[0]
    out_preds = np.full(n, 2, dtype=np.int64)
    out_probs = np.zeros((n, 3), dtype=np.float64)
    out_probs[:, 2] = 1.0

    g_sup = max(float(gamma_sup), 1e-6)
    g_ref = max(float(gamma_ref), 1e-6)
    beta_f = float(beta)
    nei_r = float(nei_ratio)

    for i in range(n):
        valid = (~np.isnan(probs_arr[i]).any(axis=-1)) & np.isfinite(scores_arr[i])
        if not np.any(valid):
            continue
        p_v = probs_arr[i, valid]
        w_v = np.clip(scores_arr[i, valid], 0.05, 1.0)
        u_v = np.power(w_v, beta_f) if beta_f > 0.0 else np.ones_like(w_v)

        sup_ok = p_v[:, 0] >= (nei_r * p_v[:, 2])
        ref_ok = p_v[:, 1] >= (nei_r * p_v[:, 2])

        sup_sc = np.where(sup_ok, u_v * p_v[:, 0], -1.0)
        ref_sc = np.where(ref_ok, u_v * p_v[:, 1], -1.0)

        k_sup = int(np.argmax(sup_sc))
        k_ref = int(np.argmax(ref_sc))
        best_sup = float(sup_sc[k_sup])
        best_ref = float(ref_sc[k_ref])

        sup_hit = best_sup >= g_sup
        ref_hit = best_ref >= g_ref

        if sup_hit or ref_hit:
            if sup_hit and ref_hit:
                winner = 0 if (best_sup / g_sup) >= (best_ref / g_ref) else 1
            else:
                winner = 0 if sup_hit else 1
            k_win = k_sup if winner == 0 else k_ref
            vec = p_v[k_win].copy()
            other = 1 - winner
            if vec[winner] <= max(vec[other], vec[2]):
                vec[other] = min(vec[other], vec[winner] - 1e-4)
                vec[2] = min(vec[2], vec[winner] - 1e-4)
                vec = np.clip(vec, 1e-6, 1.0)
            vec /= vec.sum()
            out_preds[i] = winner
            out_probs[i] = vec
        else:
            vec = p_v[0].copy()
            best_pos = max(0.0, best_sup, best_ref)
            vec[2] = max(vec[2], 1.0 - best_pos, max(vec[0], vec[1]) + 1e-4)
            vec = np.clip(vec, 1e-6, 1.0)
            vec /= vec.sum()
            out_preds[i] = 2
            out_probs[i] = vec

    return out_preds, out_probs


def permute_mnli_head_to_polyverity(model: Any) -> Any:
    """Read model.config.label2id and permute classifier head to [ent_idx, con_idx, neu_idx] -> [Supports, Refutes, NEI]."""
    label2id = getattr(model.config, "label2id", None) or {}
    if not label2id:
        id2label = getattr(model.config, "id2label", None) or {}
        label2id = {str(v): int(k) for k, v in id2label.items()}
    norm_l2i = {str(k).strip().lower(): int(v) for k, v in label2id.items()}

    ent_idx = next((idx for name, idx in norm_l2i.items() if "entail" in name), None)
    con_idx = next((idx for name, idx in norm_l2i.items() if "contradict" in name), None)
    neu_idx = next((idx for name, idx in norm_l2i.items() if "neutral" in name), None)

    if ent_idx is not None and con_idx is not None and neu_idx is not None:
        perm = [ent_idx, con_idx, neu_idx]
        if sorted(perm) == [0, 1, 2] and perm != [0, 1, 2]:
            head = getattr(model, "classifier", None)
            if head is not None and hasattr(head, "weight") and head.weight.shape[0] == 3:
                w = head.weight.data
                w_perm = w[perm].clone() if hasattr(w, "clone") else w[perm].copy()
                if hasattr(head.weight.data, "copy_"):
                    head.weight.data.copy_(w_perm)
                else:
                    head.weight.data = w_perm
                if getattr(head, "bias", None) is not None and head.bias.shape[0] == 3:
                    b = head.bias.data
                    b_perm = b[perm].clone() if hasattr(b, "clone") else b[perm].copy()
                    if hasattr(head.bias.data, "copy_"):
                        head.bias.data.copy_(b_perm)
                    else:
                        head.bias.data = b_perm
                print(
                    f"[V2] Permuted NLI classifier head using label2id={norm_l2i} "
                    f"with perm={perm} -> [0:Supports, 1:Refutes, 2:NEI]"
                )
    model.config.id2label = dict(LABEL_ID2STR)
    model.config.label2id = dict(LABEL_STR2ID)
    return model


class CrossEncoderReranker:
    """Lightweight Hugging Face cross-encoder reranker wrapper for BAAI/bge-reranker-v2-m3."""

    def __init__(
        self,
        model_name: str = RERANKER_MODEL_NAME,
        device: str | None = None,
        lazy: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.tokenizer: Any = None
        self.model: Any = None
        if not lazy:
            self.load()

    def load(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = get_torch_dtype() if self.device == "cuda" else torch.float32
        print(f"[RERANKER] Loading {self.model_name} on {self.device} ({dtype})...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, dtype=dtype
            ).to(self.device)
        except TypeError:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, torch_dtype=dtype
            ).to(self.device)
        self.model.eval()

    def unload(self) -> None:
        m, t = self.model, self.tokenizer
        self.model = None
        self.tokenizer = None
        free_gpu(m, t)

    def score_pairs(
        self,
        queries: str | Sequence[str],
        passages: Sequence[str],
        batch_size: int = 64,
        max_length: int = MAX_RERANKER_LEN,
        normalize_sigmoid: bool = True,
    ) -> np.ndarray:
        """Score (query, passage) pairs; accepts a single query string broadcast across passages or equal-length sequences."""
        p_list = [normalize_text(p) for p in passages]
        if not p_list:
            return np.zeros((0,), dtype=np.float32)
        if isinstance(queries, str):
            q_list = [normalize_text(queries)] * len(p_list)
        else:
            q_list = [normalize_text(q) for q in queries]
            if not q_list:
                return np.zeros((0,), dtype=np.float32)
        import torch

        self.load()
        all_scores: list[np.ndarray] = []

        for start in range(0, len(q_list), batch_size):
            enc = self.tokenizer(
                q_list[start : start + batch_size],
                p_list[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits.squeeze(-1).float().cpu().numpy()
            if logits.ndim == 0:
                logits = logits.reshape(1)
            all_scores.append(logits)

        raw = np.concatenate(all_scores, axis=0).astype(np.float32)
        if not normalize_sigmoid:
            return raw
        return (1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))).astype(np.float32)


class DenseBGEV4Encoder:
    """Contrastively adapted BGE-M3-V4 dense encoder using exact CLS + L2 pooling."""

    def __init__(
        self,
        model_dir: str | Path,
        device: str | None = None,
        dtype: Any | None = None,
        max_seq_length: int = MAX_BGE_LEN,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_dir = str(model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype if dtype is not None else (get_torch_dtype() if self.device == "cuda" else torch.float32)
        self.max_seq_length = int(max_seq_length)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        try:
            self.model = AutoModel.from_pretrained(self.model_dir, dtype=self.dtype).to(self.device)
        except TypeError:
            self.model = AutoModel.from_pretrained(self.model_dir, torch_dtype=self.dtype).to(self.device)
        self.model.eval()

    def encode(
        self,
        texts: Sequence[str] | str,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        """Encode text(s) with CLS pooling matching 09_upgrade_pipeline_v4._encode_cls_l2."""
        import torch
        import torch.nn.functional as F

        _ = (show_progress_bar, convert_to_numpy)
        text_list = [normalize_text(texts)] if isinstance(texts, str) else [normalize_text(t) for t in texts]
        if not text_list:
            return np.zeros((0, 1024), dtype=np.float32)

        all_vecs: list[np.ndarray] = []
        for start in range(0, len(text_list), batch_size):
            batch = text_list[start : start + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_seq_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                cls_vec = self.model(**enc).last_hidden_state[:, 0].float()
                if normalize_embeddings:
                    cls_vec = F.normalize(cls_vec, p=2, dim=-1)
            all_vecs.append(cls_vec.cpu().numpy().astype(np.float32))
        return np.vstack(all_vecs) if all_vecs else np.zeros((0, 1024), dtype=np.float32)


# ---------------------------------------------------------------------------
# Curated Multilingual Factual KB, Deduplication & Relevance Gate Helpers
# ---------------------------------------------------------------------------
_DATE_PREFIX_RE = re.compile(
    r"^(?:\d{1,2}\s+(?:de\s+)?[A-Za-zÀ-ÿ]+\.?(?:\s+de)?\s+\d{4}|"
    r"[A-Za-z]+\s+\d{1,2},\s*\d{4}|\d+\s+(?:day|days|hour|hours)\s+ago)\s*[—–-]\s*",
    flags=re.IGNORECASE,
)


def load_curated_kb(kb_path: str | Path | None = None) -> list[dict[str, str]]:
    """Load curated multilingual factual passages from kb/curated_factual_passages.json."""
    path = Path(kb_path) if kb_path is not None else get_paths()["curated_kb"]
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    entries: list[dict[str, str]] = []
    for item in raw:
        txt = normalize_text(item.get("text", ""))
        lang = str(item.get("lang", "")).strip()
        kb_id = str(item.get("kb_id", "")).strip()
        topic = str(item.get("topic", "")).strip()
        if txt and lang in LANGS:
            entries.append({"kb_id": kb_id, "topic": topic, "lang": lang, "text": txt})
    return entries


def strip_snippet_boilerplate(text: str) -> str:
    """Strip common leading search-snippet date stamps before duplicate comparison."""
    cleaned = normalize_text(text)
    cleaned = _DATE_PREFIX_RE.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def token_jaccard(a: str, b: str) -> float:
    """Compute Unicode word-token Jaccard similarity after boilerplate stripping."""
    ta = set(re.findall(r"\w+", strip_snippet_boilerplate(a), flags=re.UNICODE))
    tb = set(re.findall(r"\w+", strip_snippet_boilerplate(b), flags=re.UNICODE))
    if not ta or not tb:
        return 0.0
    return float(len(ta & tb) / len(ta | tb))


def select_diverse_evidences(
    scores_1d: Sequence[float],
    idxs_1d: Sequence[int],
    corpus_ids: Sequence[str],
    doc_text_map: dict[str, str],
    doc_lang_map: dict[str, str],
    faiss_index: Any | None = None,
    min_score: float = MIN_EVIDENCE_SIMILARITY,
    top_k: int = 3,
    dedup_cosine: float = EVIDENCE_DEDUP_COSINE,
    dedup_jaccard: float = EVIDENCE_DEDUP_JACCARD,
) -> tuple[list[dict[str, Any]], float]:
    """Filter retrieved passages by min_score and remove textual & cross-lingual vector duplicates."""
    best_raw_score = 0.0
    has_valid = False
    for sc, idx in zip(scores_1d, idxs_1d):
        if int(idx) >= 0:
            val = float(sc)
            if not has_valid or val > best_raw_score:
                best_raw_score = val
                has_valid = True

    selected: list[dict[str, Any]] = []
    selected_vecs: list[np.ndarray] = []
    seen_norm_texts: set[str] = set()
    can_reconstruct = faiss_index is not None and hasattr(faiss_index, "reconstruct")

    for sc, doc_idx in zip(scores_1d, idxs_1d):
        idx_int = int(doc_idx)
        score_val = float(sc)
        if idx_int < 0 or score_val < float(min_score):
            continue

        did = str(corpus_ids[idx_int])
        txt = doc_text_map.get(did, "")
        ev_lang = doc_lang_map.get(did, "en")
        if not txt:
            continue

        norm_txt = strip_snippet_boilerplate(txt)
        if norm_txt in seen_norm_texts:
            continue
        if any(token_jaccard(txt, prev["text"]) >= dedup_jaccard for prev in selected):
            continue

        cand_vec: np.ndarray | None = None
        if can_reconstruct:
            try:
                raw_v = np.asarray(faiss_index.reconstruct(idx_int), dtype=np.float32)
                norm_v = float(np.linalg.norm(raw_v))
                if norm_v > 0:
                    cand_vec = raw_v / norm_v
                if cand_vec is not None and any(
                    float(np.dot(cand_vec, prev_v)) >= dedup_cosine for prev_v in selected_vecs
                ):
                    continue
            except Exception:
                cand_vec = None

        seen_norm_texts.add(norm_txt)
        if cand_vec is not None:
            selected_vecs.append(cand_vec)
        selected.append(
            {
                "index": idx_int,
                "doc_id": did,
                "lang": ev_lang,
                "score": score_val,
                "text": txt,
            }
        )
        if len(selected) >= top_k:
            break

    return selected, (best_raw_score if has_valid else 0.0)


def sync_curated_kb_index(
    paths: dict[str, Path] | None = None,
    bge_model: Any | None = None,
    device: str | None = None,
    faiss_index_path: str | Path | None = None,
) -> int:
    """Idempotently append missing curated KB passages to corpus.parquet, FAISS, and bm25.pkl."""
    resolved = paths or get_paths()
    kb_entries = load_curated_kb(resolved.get("curated_kb"))
    if not kb_entries:
        return 0
    target_faiss_path = Path(faiss_index_path) if faiss_index_path is not None else resolved["faiss_index"]
    if (
        not resolved["corpus"].exists()
        or not target_faiss_path.exists()
        or not resolved["corpus_ids"].exists()
    ):
        return 0

    import faiss

    corpus_df = pd.read_parquet(resolved["corpus"])
    faiss_index = faiss.read_index(str(target_faiss_path))
    corpus_ids = np.load(resolved["corpus_ids"], allow_pickle=True).astype(str).tolist()

    existing_keys = set(zip(corpus_df["lang"].astype(str), corpus_df["text"].map(normalize_text)))
    missing = [
        e for e in kb_entries if (e["lang"], normalize_text(e["text"])) not in existing_keys
    ]
    if not missing and faiss_index.ntotal == len(corpus_df):
        return 0

    def _encode_with_model(texts_to_encode: list[str]) -> np.ndarray:
        owns_model = bge_model is None
        enc_model = bge_model
        if owns_model:
            import torch

            target_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            dtype = get_torch_dtype() if target_dev == "cuda" else torch.float32
            use_v4_enc = (
                "faiss_index_v4" in resolved
                and target_faiss_path == resolved["faiss_index_v4"]
                and (resolved["bge_v4_dir"] / "config.json").exists()
            )
            if use_v4_enc:
                enc_model = DenseBGEV4Encoder(resolved["bge_v4_dir"], device=target_dev, dtype=dtype)
            else:
                from sentence_transformers import SentenceTransformer

                enc_model = SentenceTransformer(
                    BGE_MODEL_NAME,
                    device=target_dev,
                    model_kwargs={"torch_dtype": dtype},
                )
                enc_model.max_seq_length = MAX_BGE_LEN
        try:
            return enc_model.encode(
                texts_to_encode,
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
        finally:
            if owns_model:
                free_gpu(enc_model)

    if not missing and faiss_index.ntotal < len(corpus_df):
        tail_texts = [normalize_text(t) for t in corpus_df["text"].iloc[faiss_index.ntotal :].astype(str).tolist()]
        if not tail_texts:
            return 0
        tail_vecs = _encode_with_model(tail_texts)
        faiss_index.add(tail_vecs)
        faiss.write_index(faiss_index, str(target_faiss_path))
        print(
            f"[KB] Synced {len(tail_texts)} tail passages into {target_faiss_path.name} "
            f"(total={faiss_index.ntotal:,})."
        )
        return len(tail_texts)

    existing_ids = set(corpus_df["doc_id"].astype(str))
    new_rows: list[dict[str, str]] = []
    for i, entry in enumerate(missing):
        base_id = entry["kb_id"] or f"kb_{entry['lang']}_{i:04d}"
        doc_id = base_id if base_id.startswith("kb_") else f"kb_{base_id}"
        while doc_id in existing_ids:
            doc_id = f"{doc_id}_{i}"
        existing_ids.add(doc_id)
        new_rows.append(
            {
                "doc_id": doc_id,
                "lang": entry["lang"],
                "text": normalize_text(entry["text"]),
                "source": "curated_kb",
            }
        )

    if not new_rows:
        return 0

    new_texts = [r["text"] for r in new_rows]
    new_vecs = _encode_with_model(new_texts)

    new_df = pd.DataFrame(new_rows, columns=["doc_id", "lang", "text", "source"])
    updated_corpus = pd.concat([corpus_df, new_df], ignore_index=True)
    updated_ids = np.asarray(corpus_ids + [r["doc_id"] for r in new_rows], dtype=object)

    faiss_index.add(new_vecs)
    faiss.write_index(faiss_index, str(target_faiss_path))
    np.save(resolved["corpus_ids"], updated_ids)
    updated_corpus.to_parquet(resolved["corpus"], index=False)

    if resolved["bm25_pkl"].exists():
        import pickle
        from rank_bm25 import BM25Okapi

        texts_all = updated_corpus["text"].astype(str).tolist()
        tokenized = [re.findall(r"\w+", normalize_text(t).lower(), flags=re.UNICODE) for t in texts_all]
        bm25_bundle = {
            "bm25": BM25Okapi(tokenized),
            "doc_ids": updated_corpus["doc_id"].astype(str).tolist(),
            "doc_langs": updated_corpus["lang"].astype(str).tolist(),
        }
        with open(resolved["bm25_pkl"], "wb") as f:
            pickle.dump(bm25_bundle, f)

    print(
        f"[KB] Added {len(new_rows)} curated factual passages to corpus & {target_faiss_path.name} "
        f"(total={faiss_index.ntotal:,})."
    )
    return len(new_rows)


# ---------------------------------------------------------------------------
# Vectorized Exact BM25 Scorer (scipy.sparse CSR)
# ---------------------------------------------------------------------------
class FastBM25Scorer:
    """Exact vectorized scipy.sparse CSR scorer wrapping a fitted rank_bm25.BM25Okapi object."""

    def __init__(self, bm25: Any) -> None:
        from scipy import sparse

        self.corpus_size = int(bm25.corpus_size)
        self.vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(bm25.idf.keys())}
        n_vocab = len(self.vocab)
        k1 = float(getattr(bm25, "k1", 1.5))
        b = float(getattr(bm25, "b", 0.75))
        avgdl = max(float(getattr(bm25, "avgdl", 1.0)) or 1.0, 1e-9)
        doc_len = bm25.doc_len
        idf = bm25.idf

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []

        for doc_idx, freqs in enumerate(bm25.doc_freqs):
            norm_d = k1 * (1.0 - b + b * (float(doc_len[doc_idx]) / avgdl))
            for tok, tf in freqs.items():
                if tf <= 0:
                    continue
                col = self.vocab.get(tok)
                if col is None:
                    continue
                idf_val = float(idf.get(tok, 0.0))
                if idf_val == 0.0:
                    continue
                w = idf_val * (float(tf) * (k1 + 1.0)) / (float(tf) + norm_d)
                rows.append(doc_idx)
                cols.append(col)
                vals.append(w)

        doc_term = sparse.csr_matrix(
            (
                np.asarray(vals, dtype=np.float32),
                (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
            ),
            shape=(self.corpus_size, n_vocab),
            dtype=np.float32,
        )
        self.term_doc = doc_term.T.tocsr()

    def score_batch(self, tokenized_queries: Sequence[Sequence[str]]) -> np.ndarray:
        """Return exact BM25 score matrix of shape (len(tokenized_queries), corpus_size)."""
        from scipy import sparse

        n_q = len(tokenized_queries)
        n_vocab = len(self.vocab)
        if n_q == 0 or self.corpus_size == 0 or n_vocab == 0:
            return np.zeros((n_q, self.corpus_size), dtype=np.float32)

        q_rows: list[int] = []
        q_cols: list[int] = []
        for i, toks in enumerate(tokenized_queries):
            for tok in toks:
                col = self.vocab.get(tok)
                if col is not None:
                    q_rows.append(i)
                    q_cols.append(col)

        if not q_rows:
            return np.zeros((n_q, self.corpus_size), dtype=np.float32)

        q_vals = np.ones(len(q_rows), dtype=np.float32)
        q_mat = sparse.csr_matrix(
            (q_vals, (np.asarray(q_rows, dtype=np.int32), np.asarray(q_cols, dtype=np.int32))),
            shape=(n_q, n_vocab),
            dtype=np.float32,
        )
        return (q_mat @ self.term_doc).toarray()

    def topk_indices(
        self,
        tokenized_queries: Sequence[Sequence[str]],
        k: int = 3,
        chunk_size: int = 512,
    ) -> list[list[int]]:
        """Return top-k document indices (descending BM25 score) for a batch of tokenized queries."""
        n_q = len(tokenized_queries)
        if n_q == 0 or self.corpus_size == 0 or k <= 0:
            return [[] for _ in range(n_q)]

        eff_k = min(int(k), self.corpus_size)
        results: list[list[int]] = []

        for start in range(0, n_q, chunk_size):
            batch_q = tokenized_queries[start : start + chunk_size]
            scores = self.score_batch(batch_q)
            if eff_k < self.corpus_size:
                part = np.argpartition(-scores, kth=eff_k - 1, axis=1)[:, :eff_k]
                row_idx = np.arange(scores.shape[0])[:, None]
                part_scores = scores[row_idx, part]
                order = np.argsort(-part_scores, axis=1, kind="mergesort")
                top_mat = part[row_idx, order]
            else:
                top_mat = np.argsort(-scores, axis=1, kind="mergesort")[:, :eff_k]
            results.extend(top_mat.tolist())

        return results


# ---------------------------------------------------------------------------
# Modern NLLB-200 Translation Helper (No pipeline("translation")!)
# ---------------------------------------------------------------------------
class NLLBTranslator:
    """Disk-cached NLLB-200 translator using AutoTokenizer + AutoModelForSeq2SeqLM."""

    def __init__(
        self,
        cache_path: str | Path | None = None,
        model_name: str = NLLB_MODEL_NAME,
        device: str | None = None,
        lazy: bool = True,
    ) -> None:
        paths = get_paths()
        self.cache_path = Path(cache_path) if cache_path is not None else paths["nllb_cache"]
        self.model_name = model_name
        self.device = device
        self.tokenizer: Any = None
        self.model: Any = None
        self._cache: dict[str, str] = {}
        self._dirty = False
        self._load_cache()
        if not lazy:
            self.load()

    @staticmethod
    def _make_key(text: str, src_code: str, tgt_code: str) -> str:
        payload = f"{src_code}||{tgt_code}||{text}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _load_cache(self) -> None:
        if self.cache_path.exists() and self.cache_path.stat().st_size > 0:
            try:
                df = pd.read_parquet(self.cache_path)
                self._cache = dict(zip(df["cache_key"].astype(str), df["translated_text"].astype(str)))
            except Exception as exc:
                print(f"[WARN] Could not read NLLB cache at {self.cache_path}: {exc}")

    def save_cache(self) -> None:
        if not self._dirty or not self._cache:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(
            {
                "cache_key": list(self._cache.keys()),
                "translated_text": list(self._cache.values()),
            }
        )
        df.to_parquet(self.cache_path, index=False)
        self._dirty = False

    def load(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = get_torch_dtype() if self.device == "cuda" else torch.float32
        print(f"[NLLB] Loading {self.model_name} on {self.device} ({dtype})...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        try:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, dtype=dtype).to(self.device)
        except TypeError:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, torch_dtype=dtype).to(self.device)
        self.model.eval()

    def unload(self) -> None:
        self.save_cache()
        m, t = self.model, self.tokenizer
        self.model = None
        self.tokenizer = None
        free_gpu(m, t)

    def translate_batch(
        self,
        texts: Sequence[str],
        src_lang: str,
        tgt_lang: str,
        batch_size: int = 16,
        max_new_tokens: int = 256,
        num_beams: int = 2,
        save_disk: bool = True,
    ) -> list[str]:
        """Translate a batch of texts between NLLB-supported languages with persistent caching."""
        if src_lang == tgt_lang:
            return [normalize_text(t) for t in texts]

        src_code = NLLB_LANG_CODES.get(src_lang, src_lang)
        tgt_code = NLLB_LANG_CODES.get(tgt_lang, tgt_lang)

        results: list[str] = [""] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        missing_keys: list[str] = []

        for idx, raw in enumerate(texts):
            norm = normalize_text(raw)
            if not norm:
                results[idx] = ""
                continue
            key = self._make_key(norm, src_code, tgt_code)
            if key in self._cache:
                results[idx] = self._cache[key]
            else:
                missing_indices.append(idx)
                missing_texts.append(norm)
                missing_keys.append(key)

        if missing_texts:
            import torch

            self.load()
            self.tokenizer.src_lang = src_code
            forced_bos_id = self.tokenizer.convert_tokens_to_ids(tgt_code)
            if forced_bos_id is None or forced_bos_id == self.tokenizer.unk_token_id:
                raise ValueError(f"Invalid NLLB target language token: {tgt_code}")

            decoded_all: list[str] = []
            for start in range(0, len(missing_texts), batch_size):
                chunk = missing_texts[start : start + batch_size]
                enc = self.tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=256,
                ).to(self.device)
                with torch.no_grad():
                    out_tokens = self.model.generate(
                        **enc,
                        forced_bos_token_id=forced_bos_id,
                        max_new_tokens=max_new_tokens,
                        num_beams=num_beams,
                    )
                decoded = self.tokenizer.batch_decode(out_tokens, skip_special_tokens=True)
                decoded_all.extend([normalize_text(d) for d in decoded])

            for idx, key, trans in zip(missing_indices, missing_keys, decoded_all):
                results[idx] = trans
                self._cache[key] = trans
                self._dirty = True
            if save_disk:
                self.save_cache()

        return results

    def translate(self, text: str, src_lang: str, tgt_lang: str, save_disk: bool = False) -> str:
        return self.translate_batch([text], src_lang=src_lang, tgt_lang=tgt_lang, batch_size=1, save_disk=save_disk)[0]


def save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
