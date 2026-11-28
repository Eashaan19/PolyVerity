# PolyVerity — Cross-Lingual Fact-Checking, Stance Detection & Adversarial Evidence Engine

**PolyVerity** verifies factual claims across **English (`en`, Latin)**, **Hindi (`hi`, Devanagari)**, **Arabic (`ar`, RTL)**, and **Russian (`ru`, Cyrillic)** by retrieving cross-lingual evidence directly in a shared dense embedding space (`BAAI/bge-m3` + `FAISS`), classifying claim–evidence stance (`Supports` / `Refutes` / `Not Enough Info`) with a fine-tuned **`microsoft/mdeberta-v3-base`** NLI verifier calibrated via LBFGS temperature scaling and precision-gated abstention (`"Unverified / Low Confidence"`), and localizing explanations via **`facebook/nllb-200-distilled-600M`**.

---

## Architecture & Systems Compared

All scripts enforce a strict 8-column Parquet contract (`id, group_id, lang, claim, evidence, label, source, split`) with unified 3-class labels (`0: Supports`, `1: Refutes`, `2: Not Enough Info`) and directional NLI pair ordering `(claim, evidence)` mapped from XNLI `premise -> evidence` and `hypothesis -> claim`.

| System | Pipeline | Purpose |
| :--- | :--- | :--- |
| **`B1a`** | TF-IDF + Logistic Regression (claim only) | Surface lexical claim-prior baseline |
| **`B1b`** | TF-IDF + Logistic Regression (claim + BM25 top-3) | Classical lexical retrieval + linear classifier baseline |
| **`B2a`** | `NLLB-200 -> en -> BM25 -> mDeBERTa + T` | Classical Translate-Test baseline (queries the English XNLI corpus subset fairly on XNLI; documents lexical failure on non-English X-FACT evidence) |
| **`B2b`** | `NLLB-200 -> en -> BGE-M3 -> mDeBERTa + T` | Controlled Translate-Test isolating NLLB translation drift & latency from BM25's weakness |
| **`Ours`** | Native `BGE-M3` cross-lingual RAG $\to$ fine-tuned `mDeBERTa` + $T$-scaling | End-to-end translation-free cross-lingual retrieval + calibrated verification |

---

## Empirical Results Summary (Google Colab Pro L4, `bf16`)

### 1. 5-System Matched Benchmark (`results/metrics_5systems_matched.csv`, `n = 3,256`: `2,000` aligned XNLI + `1,256` X-FACT)

| System | Pipeline | Accuracy | Macro-F1 | Macro-Prec | Macro-Rec | Mean Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`B1a`** | TF-IDF + LR (claim only) | 0.4745 | 0.4497 | 0.4547 | 0.4534 | **0.09 ms** |
| **`B1b`** | TF-IDF + LR (claim + BM25 top-3) | 0.4238 | 0.4094 | 0.4113 | 0.4122 | 0.82 ms |
| **`B2a`** | `NLLB -> en -> BM25 -> mDeBERTa + T` | 0.5240 | 0.5192 | **0.5704** | 0.5083 | 50.49 ms |
| **`B2b`** | `NLLB -> en -> BGE-M3 -> mDeBERTa + T` | 0.5295 | 0.5367 | 0.5304 | 0.5487 | 52.17 ms |
| **`Ours`** | **Native `BGE-M3` RAG $\to$ `mDeBERTa-v3 + T`** | **0.5421** | **0.5479** | 0.5434 | **0.5601** | 8.87 ms (**5.9× faster than `B2b`**) |

### 2. Full Untouched Test Set (`results/metrics_full_test.csv`, `n = 21,347`: `20,040` XNLI + `1,307` X-FACT)

- **`Ours`:** Accuracy **`0.5621`**, Macro-F1 **`0.5581`** vs. `B1a` (`0.4568` Acc / `0.4452` F1) and `B1b` (`0.3980` Acc / `0.3951` F1) — a **`+11.29` Macro-F1 point gain** over `B1a` and **`+16.30` points** over `B1b`.
- **Zero-Shot Russian (`ru`) X-FACT (`n = 442`, 0 Russian X-FACT training rows):** Accuracy improves from `0.3303` (`B1a`/`B1b`) to **`0.4027`** (`Ours`).

### 3. Key Diagnostic & Calibration Takeaways

- **4×4 Cross-Lingual Retrieval (`results/retrieval_4x4_metrics.csv`):** Across the 12 off-diagonal cross-script pairs (`query_lang != doc_lang`), `BM25` Recall@5 collapses to **1.23%** mean (`0.4%–3.7%`), while translation-free `BAAI/bge-m3` achieves **62.93%** mean Recall@5 (`54.7%–71.0%`, **51× over BM25**) and **93.7%–96.5%** Recall@5 on X-FACT self-evidence retrieval (`results/xfact_retrieval_metrics.csv`).
- **Calibration (`results/ece_summary.csv`, $T = 1.9986$):** LBFGS temperature scaling cuts 15-bin test ECE by **61.1%** (`0.2626` $\to$ **`0.1023`** overall; `0.2429` $\to$ **`0.0993`** on X-FACT).
- **Selective Abstention (`results/abstention_evaluation.csv`, $\tau = 0.77$):** Routing low-confidence claims to `"Unverified / Low Confidence"` lifts selective accuracy from **`56.21%` $\to$ `75.74%`** (Macro-F1 **`0.7303`** at `27.03%` coverage).
- **4-Language Consistency (`results/consistency_summary.csv`, `n = 500` aligned groups):** Simultaneous `en`/`hi`/`ar`/`ru` agreement rises **5.2×** over lexical `B1b` (`7.8%` $\to$ **`40.4%`** for `Ours`, pairwise agreement `38.0%` $\to$ **`63.7%`**; `B2b` reaches `53.2%` by collapsing all 4 inputs into English via NLLB at the cost of translation drift and 5.9× higher latency).

---

## Repository Layout

```text
PolyVerity/
├── .gitignore                        # Excludes data/, index/, models/, translations/, binary weights
├── requirements.txt                  # Colab-safe dependencies (no FlagEmbedding; preserves Colab CUDA torch)
├── README.md
├── config.py                         # Drive auto-dirs, schema validator, mixed-script detect_lang(), ECE/T-scaling, NLLB helper
├── 01_setup_and_data.py              # CPU-safe X-FACT (Parquet rev + GitHub TSV fallback) & XNLI loader + corpus.parquet
├── 02_retrieval_and_baselines.py     # GPU BGE-M3 + FAISS IndexFlatIP, BM25, char TF-IDF, 4x4 heatmap, B1a & B1b
├── 03_train_verifier.py              # GPU balanced mDeBERTa-v3 (L4 bf16 / T4 NaN guard), LBFGS T-scaling, threshold
├── 04_evaluate_and_stress_test.py    # GPU 5-system evaluation, CMs, 15-bin ECE, 4-lang consistency, failures.csv
├── 05_gradio_demo.py                 # Two-tab Gradio app (--stub local mode, --build-cache & live Colab share=True)
├── PolyVerity_Master.ipynb           # Thin rubric-ready end-to-end Colab notebook
├── docs/                             # Project briefs & evaluation rubric
├── results/                          # Saved metric CSVs, 300-DPI PNG charts, demo_cache.json
└── tests/
    └── test_smoke.py                 # Fast local CPU unit & --stub smoke tests
```

---

## Colab Pro (L4) & T4 Workflow

1. **Data Preparation on CPU (Save GPU Units):**
   - Start a Colab **CPU** runtime, mount Google Drive, and run `python 01_setup_and_data.py`.
   - `ensure_dirs()` automatically creates `/content/drive/MyDrive/PolyVerity/` and all required subdirectories (`data/`, `index/query_cache/`, `baselines/`, `retrieved/`, `models/checkpoints/`, `translations/`, `results/`).
2. **GPU Stages (`02`–`04`) on Colab Pro L4 (`bf16`) or T4 (`fp16`):**
   - Switch runtime to **L4 GPU (24 GB VRAM)** (recommended) or **T4 GPU (15 GB VRAM)**.
   - Open and run `PolyVerity_Master.ipynb` (`Runtime -> Run all`), or run sequentially:
     ```bash
     python 02_retrieval_and_baselines.py
     python 03_train_verifier.py
     python 04_evaluate_and_stress_test.py
     ```
   - Every stage uses `exists_or_build()` and Drive step checkpoints (`save_steps=500`) so disconnects never lose completed work.
3. **Build Real Demo Cache & Launch Gradio (`05_gradio_demo.py`):**
   ```bash
   python 05_gradio_demo.py --build-cache
   python 05_gradio_demo.py --share
   ```
   - On L4 (>=20 GB VRAM), `05_gradio_demo.py` eagerly loads `BGE-M3`, `mDeBERTa-v3`, and `NLLB-200` at startup; on smaller GPUs (T4), `NLLB-200` loads lazily on demand.

---

## Local Setup & Smoke Testing (Windows / OneDrive Warning)

> **OneDrive Note:** Avoid running `git init` or creating a Python `.venv` inside a OneDrive-synced folder (`OneDrive` file locks can corrupt `.git/index.lock` and `.venv` site-packages). Create your local `.venv` outside OneDrive:

```powershell
python -m venv "$env:LOCALAPPDATA\venvs\polyverity"
& "$env:LOCALAPPDATA\venvs\polyverity\Scripts\Activate.ps1"
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Run fast local CPU verification (works even in a lightweight Python environment with `numpy`/`pandas`/`scipy`/`scikit-learn` or inside the full venv):
```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python 05_gradio_demo.py --stub --self-test
# Optional interactive UI preview without GPU or model downloads:
python 05_gradio_demo.py --stub
```

---

## Citations & Acknowledgments

- **X-FACT:** Gupta, A., & Srikumar, V. (2021). *X-FACT: A New Benchmark Dataset for Multilingual Fact Checking*. ACL 2021 (`utahnlp/x-fact`).
- **XNLI:** Conneau, A., et al. (2018). *XNLI: Evaluating Cross-lingual Sentence Representations*. EMNLP 2018 (`facebook/xnli`).
- **BGE-M3:** Chen, J., et al. (2024). *BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings* (`BAAI/bge-m3`).
- **mDeBERTa-v3:** He, P., Gao, J., & Chen, W. (2023). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing* (`microsoft/mdeberta-v3-base`).
- **NLLB-200:** NLLB Team (2022). *No Language Left Behind: Scaling Human-Centered Machine Translation* (`facebook/nllb-200-distilled-600M`).

### AI-Use Disclosure
AI coding assistance was used for modular project scaffolding, boilerplate generation, error-handling hardening (Parquet/TSV fallbacks, L4 `bf16` / T4 `fp16` NaN-loss guards, NLLB cache helpers), and unit-test structure. All experimental design decisions, dataset splits, baselines, ablations, and qualitative error annotations were reviewed and verified by the project team.
