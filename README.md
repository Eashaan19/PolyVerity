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

### 3. Key Diagnostic, Evidence-Mode Ablation & Error Analysis Takeaways

- **4×4 Cross-Lingual Retrieval (`results/retrieval_4x4_metrics.csv`):** Across the 12 off-diagonal cross-script pairs (`query_lang != doc_lang`), `BM25` Recall@5 collapses to **1.23%** mean (`0.4%–3.7%`), while translation-free `BAAI/bge-m3` achieves **62.93%** mean Recall@5 (`54.7%–71.0%`, **51× over BM25**) and **93.7%–96.5%** Recall@5 on X-FACT self-evidence retrieval (`results/xfact_retrieval_metrics.csv`).
- **Evidence-Mode Ablation (`06_evidence_ablation.py`, `results/ablation_evidence_modes.csv`):** Switching inference from concatenated `joined3` (`0.5625` Acc / `0.5584` Macro-F1) to single-premise **`top1`** lifts full-test Macro-F1 to **`0.5804`** (`+2.20` pts) and boosts real-world X-FACT Macro-F1 by **`+5.75` pts** (`0.3495` $\to$ **`0.4071`**) while improving X-FACT ECE (`0.1015` $\to$ **`0.0818`**). Selecting the highest-confidence passage (`best3`) reaches **`0.5950`** Macro-F1 (`48.16%` 4-language consistency) at the cost of higher un-recalibrated ECE (`0.1643`).
- **Qualitative Error Audit (`results/failures.csv`, 100 manually tagged cases):** Among the 70 actual misclassifications (30 rows were correct verdicts inside inconsistent 4-language groups), **`43/70 (61.4%)`** are **`retrieval_miss`**, `9/70 (12.9%)` are `negation_or_nuance`, `8/70 (11.4%)` are `missing_info_as_contradiction` (`6/20 = 30%` of high-confidence errors), `5/70 (7.1%)` are `label_ambiguity`, and only **`5/70 (7.1%)`** are **`cross_script_drift`**. Per-class evaluation (`results/per_class_metrics.csv`) also isolates severe X-FACT `Supports` class scarcity (`0` Hindi test rows, `9` Arabic, `0` Russian training rows $\to$ `Supports` F1 `0.135` vs. Hindi `Refutes` F1 `0.701` and Arabic `NEI` F1 `0.728`).
- **Calibration (`results/ece_summary.csv`, $T = 1.9986$):** LBFGS temperature scaling cuts 15-bin test ECE by **61.1%** (`0.2626` $\to$ **`0.1023`** overall; `0.2429` $\to$ **`0.0993`** on X-FACT).
- **Selective Abstention (`results/abstention_evaluation.csv`, $\tau = 0.77$):** Routing low-confidence claims to `"Unverified / Low Confidence"` lifts selective accuracy from **`56.21%` $\to$ `75.74%`** (Macro-F1 **`0.7303`** at `27.03%` coverage).
- **4-Language Consistency (`results/consistency_summary.csv`, `n = 500` aligned groups):** Simultaneous `en`/`hi`/`ar`/`ru` agreement rises **5.2×** over lexical `B1b` (`7.8%` $\to$ **`40.4%`** for `Ours` `joined3`, **`41.3%`** `top1`, **`48.2%`** `best3`).

### 4. PolyVerity V2 Accuracy Upgrade (`07_upgrade_pipeline_v2.py`, Verified Full Test `n = 21,347`)

Directly targeting the bottlenecks diagnosed in `results/failures.csv` and `results/per_class_metrics.csv`, **`07_upgrade_pipeline_v2.py`** implements a non-destructive V2 upgrade (all V1 checkpoints and metrics remain preserved for side-by-side iterative progression):

1. **Hybrid RRF + Blended Cross-Encoder Reranking (`BAAI/bge-reranker-v2-m3`):** Fuses `BGE-M3` dense top-20 and vectorized `FastBM25Scorer` top-20 via Reciprocal Rank Fusion (`k = 60`), scores the top-15 with `BAAI/bge-reranker-v2-m3`, and tunes a dense+reranker blend on validation — improving **XNLI Recall@1 (`55.45%` $\to$ `57.50%`, `+2.05` pts)**, **XNLI Recall@5 (`67.76%` $\to$ `69.68%`, `+1.92` pts)**, and **X-FACT Recall@1/5 (`89.80%/95.25%` $\to$ `90.87%/95.71%`)**.
2. **NLI-Pretrained Backbone (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`) with Standard `(evidence, claim)` Pair Order & 2-Stage Curriculum:** Dynamically permutes the classifier head (`[ent_idx, con_idx, neu_idx]` $\to$ `[0: Supports, 1: Refutes, 2: Not Enough Info]`) and runs Stage 1 (`15k/lang` XNLI with **25% label-exact cross-script premise pairing** + **5% gold-verified retrieval hard-negative NEI** + FEVER) followed by Stage 2 (cleaned `top1` X-FACT with **3× `Supports` upsampling** + replay, inverse-frequency weights, and `0.05` label smoothing) $\to$ `models/mdeberta_v2_best/`.
3. **Per-Language Calibration (`en/hi/ar/ru`, $T \approx 2.02\text{--}2.10$) & Simple "Decisive Top-5" Aggregation:** Scores all Top-5 blended passages and picks the strongest non-NEI stance (`max_k w_k * P_k(Supports)` vs `Refutes`) if it clears validation-tuned $\gamma = 0.30$ (else `Not Enough Info`) — rescuing rank 2–5 retrieval hits with zero ML meta-models.

| Stage (`results/v2_improvement_progression.csv`, `n = 21,347`) | Overall Acc | Overall F1 | XNLI F1 | X-FACT F1 | 15-Bin ECE | Sel. Acc @ $\tau$ (Cov.) | 4-Lang Cons. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1. V1 Dense joined3` | 0.5584 | 0.5520 | 0.5479 | 0.3634 | 0.1053 | 0.7501 (27.0%) | 40.66% |
| `2. V1 Dense top1` | 0.5761 | 0.5735 | 0.5739 | **0.4398** | 0.1147 | 0.7336 (36.2%) | 42.22% |
| `3. V1 + Blended Rerank top1` | 0.5798 | 0.5756 | 0.5757 | 0.4384 | 0.1107 | 0.7368 (35.8%) | 42.55% |
| `Diag: Zero-Shot NLI` *(off-the-shelf, no V2 fine-tuning)* | 0.6172 | 0.6030 | 0.6331 | 0.1661 | 0.0969 | 0.7194 (57.4%) | 51.76% |
| `4. V2 Dense top1` | 0.6218 | 0.6176 | 0.6195 | 0.4286 | 0.0676 | 0.7675 (33.2%) | 55.49% |
| `5. V2 + Blended top1` | 0.6256 | 0.6185 | 0.6204 | 0.4211 | 0.0643 | **0.7708** (33.7%) | 56.13% |
| `6. V2 + Blended weighted3` | 0.6173 | 0.6075 | 0.6087 | 0.4203 | 0.0353 | 0.7498 (38.8%) | **63.71%** |
| **`7. V2 + Blended decisive_top5 (g=0.30)`** | **0.6711** | **0.6693** | **0.6790** | 0.3722 | 0.0554 | 0.7426 (**70.7%**) | 55.51% |
| **`8. Calibrated V1+V2 Ensemble (0.80)`** | **0.6711** | **0.6696** | **0.6791** | 0.3957 | **0.0332** | 0.7543 (66.1%) | 55.25% |
| `Diag: V2 Oracle Gold` *(vs V1 Oracle `0.7008` F1)* | 0.7884 | 0.7893 | 0.8080 | 0.4146 | 0.0931 | **0.9650** (37.5%) | 64.15% |

---

## Repository Layout

```text
PolyVerity/
├── .gitignore                        # Excludes data/, index/, models/, translations/, binary weights
├── requirements.txt                  # Colab-safe dependencies (no FlagEmbedding; preserves Colab CUDA torch)
├── README.md
├── config.py                         # Drive auto-dirs, schema validator, FastBM25Scorer, RRF, CrossEncoderReranker, per-lang T-scaling
├── 01_setup_and_data.py              # CPU-safe X-FACT (Parquet rev + GitHub TSV fallback) & XNLI loader + corpus.parquet
├── 02_retrieval_and_baselines.py     # GPU BGE-M3 + FAISS IndexFlatIP, BM25, char TF-IDF, 4x4 heatmap, B1a & B1b
├── 03_train_verifier.py              # GPU balanced mDeBERTa-v3 V1 (L4 bf16 / T4 NaN guard), LBFGS T-scaling, threshold
├── 04_evaluate_and_stress_test.py    # GPU 5-system evaluation, CMs, 15-bin ECE, 4-lang consistency, failures.csv
├── 05_gradio_demo.py                 # Two-tab Gradio app (auto V2+Reranker/V1, curated KB sync, 1-click pills, --stub mode)
├── 06_evidence_ablation.py           # V1 evidence-mode ablation (joined3 vs top1 vs best3) & per-class metrics
├── 07_upgrade_pipeline_v2.py         # Non-destructive V2 upgrade (Hybrid RRF + bge-reranker-v2-m3 + MNLI-XNLI V2 + per-lang T)
├── kb/
│   └── curated_factual_passages.json # 160 real factual passages (40 topics x en/hi/ar/ru) incrementally synced to FAISS
├── PolyVerity_Master.ipynb           # End-to-end Colab notebook with inline tables & charts
├── docs/                             # Project briefs, proposal & evaluation criteria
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
     python 06_evidence_ablation.py
     ```
   - Every stage uses `exists_or_build()` and Drive step checkpoints (`save_steps=500`) so disconnects never lose completed work.
3. **Run PolyVerity V2 Accuracy Upgrade (`07_upgrade_pipeline_v2.py`):**
   ```bash
   # Full V2 upgrade: Hybrid RRF + bge-reranker-v2-m3 + 2-stage Verifier V2 + per-lang calibration
   python 07_upgrade_pipeline_v2.py
   # Optional quick reranker-only evaluation (~5 min on L4, skips V2 training):
   python 07_upgrade_pipeline_v2.py --skip-train
   ```
   - Exports `results/v2_reranker_metrics.csv`, `results/v2_improvement_progression.csv`, `results/v2_progression_chart.png`, `results/v2_per_class_metrics.csv`, and `results/v2_ece_per_lang.csv`.
4. **Build Real Demo Cache & Launch Gradio (`05_gradio_demo.py`):**
   ```bash
   python 05_gradio_demo.py --build-cache
   python 05_gradio_demo.py --share
   ```
   - Automatically detects `models/mdeberta_v2_best/` + `BAAI/bge-reranker-v2-m3` if Step 07 has been run (or falls back cleanly to V1). On L4 (>=20 GB VRAM), `BGE-M3`, reranker, verifier, and `NLLB-200` load eagerly; on T4, `NLLB-200` and the reranker load lazily on demand.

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
