# PolyVerity — Presentation, Report & Viva Defense Brief

> **Grounded Strictly in Verified Artifacts:** Every metric in this brief comes directly from committed outputs in `results/` (`metrics_5systems_matched.csv`, `metrics_full_test.csv`, `retrieval_4x4_metrics.csv`, `xfact_retrieval_metrics.csv`, `ablation_evidence_modes.csv`, `ece_summary.csv`, `abstention_evaluation.csv`, `consistency_summary.csv`, `failures.csv`, `v2_*.csv`, `v4_*.csv`) and `dataset_summary.csv` on the untouched `n = 21,347` test set (`20,040` XNLI + `1,307` X-FACT).
>
> **Pending UI Finalization Note:** Because the Gradio frontend (`05_gradio_demo.py`) is currently being finalized, Section 4 includes `[INSERT UI SCREENSHOT]` placeholders and exact preset claims from `CURATED_DEMO_CLAIMS`. Once the UI is locked, swap in screenshots, confirm final button/pill labels, and note whether the live demo backend loads V2 or V4 checkpoints.

---

## Executive Snapshot ("Elevator Pitch")

- **What PolyVerity Does:** Verifies factual claims across **English (`en`, Latin)**, **Hindi (`hi`, Devanagari)**, **Arabic (`ar`, RTL)**, and **Russian (`ru`, Cyrillic)** by retrieving evidence directly across scripts without translating first (**Zero-Translation Cross-Lingual RAG**), predicting calibrated stance (**Supports / Refutes / Not Enough Info**), abstaining cleanly when evidence is missing (`< 0.60` similarity gate) or uncertain (`< τ`), and isolating **`NLLB-200`** strictly to post-verdict localization.
- **Core Empirical Progression (`V1 → V2 → V3 → V4`, Untouched `n = 21,347` Test Set):**
  - **Overall Accuracy:** **`55.84%`** (`V1`) $\to$ **`67.11%`** (`V2`) $\to$ **`70.11%`** (`V3`) $\to$ **`77.36%`** (`V4`, **+21.52 pts**)
  - **Overall Macro-F1:** **`0.5520`** (`V1`) $\to$ **`0.6693`** (`V2`) $\to$ **`0.6988`** (`V3`) $\to$ **`0.7742`** (`V4`, **+22.22 pts**)
  - **XNLI Retrieval Recall@8 / MRR@8:** **`67.76%` / `0.5994`** (`V1`) $\to$ **`90.38%` / `0.8057`** (`V4`, **+22.62 pts**)
  - **Dataset Ceiling Capture:** Captures **95.8% (`77.36% / 80.78%`)** of the **Oracle Gold Evidence Ceiling (`80.78%` Acc / `0.8086` F1)**
  - **Calibration (15-bin ECE):** Drops from **`0.2626`** (uncalibrated V1) $\to$ **`0.1023`** (`V1 + T`) $\to$ **`0.0554`** (`V2`) $\to$ **`0.0414`** (`V4 3-Model Ens`, **`0.0398`** with leak-free V3 params)
  - **4-Language Consistency (`n = 500` aligned groups):** Rises from **`7.8%`** (`B1b` BM25+LR) $\to$ **`40.66%`** (`V1`) $\to$ **`55.51%`** (`V2`) $\to$ **`65.81%`** (`V4`, **8.4× over `B1b`**)

---

## Slide-by-Slide Presentation Outline (Professor's 5-Part Structure)

### Part 1 — Motivation (1–2 Slides)
- **The Multilingual Misinformation Gap:** False health claims, scams, and political rumors circulate rapidly in non-English scripts (**Hindi**, **Arabic**, **Russian**), whereas authoritative fact-checks (WHO, NASA, NOAA, Reuters, international regulators) are disproportionately published in **English** or another script.
- **Why Naive Pipelines Break:**
  - *Lexical search (`BM25` / TF-IDF)* requires exact surface word overlap and collapses across scripts (**`1.23%` mean Recall@5** across the 12 cross-script language pairs).
  - *Translate-then-Verify (`NLLB-200 → EN → Search`)* adds heavy translation latency and compounds **Translation Drift + Retrieval Error**.
- **Zero-Shot Safety Hook (Russian Scams & Under-Resourced Languages):**
  - Real-world datasets reflect severe language imbalance: `utahnlp/x-fact` has **0 Russian training rows** (`0` `train`, `0` `val`, `442` zero-shot `test` rows) and **0 Hindi `Supports` test rows**.
  - A practical fact-checker must generalize **zero-shot** across unseen scripts (`V3 XLM-R + V4 Ret` reaches **`0.4130` Macro-F1** on zero-shot Russian X-FACT vs. `0.2967` in V1) *and* refuse to guess when indexed evidence is irrelevant (`< 0.60` cosine similarity gate).

---

### Part 2 — Solution Landscape & Innovation (1–2 Slides)
Compare **5 implemented systems** on the matched benchmark (`results/metrics_5systems_matched.csv`, `n = 3,256`: `2,000` aligned XNLI + `1,256` X-FACT) and explain why PolyVerity's architecture wins:

| System | Architecture | Matched Acc | Matched Macro-F1 | Latency / Claim | Critical Limitation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`B1a`** | TF-IDF + Logistic Regression (claim only) | 0.4745 | 0.4497 | 0.09 ms | Pure surface claim-prior memorization; zero evidence grounding (`0.3303` RU X-FACT acc). |
| **`B1b`** | TF-IDF + LR (`claim + BM25 top-3`) | 0.4238 | 0.4094 | 0.82 ms | Adding noisy lexical BM25 passages *hurts* accuracy (`-5.07` pts vs `B1a`); fails cross-script (`1.23%` 4×4 R@5). |
| **`B2a`** | `NLLB-200 → en → BM25 → mDeBERTa + T` | 0.5240 | 0.5192 | 50.49 ms | Slow translation bottleneck + BM25 still fails on non-English X-FACT evidence (`0.3204` X-FACT F1). |
| **`B2b`** | `NLLB-200 → en → BGE-M3 → mDeBERTa + T` | 0.5295 | 0.5367 | 52.17 ms | **Controlled Error-Compounding Baseline:** **5.9× slower** than V1 `Ours`, lower F1 (`0.5367` vs `0.5479`), lower XNLI English/total accuracy due to NLLB translation drift. |
| **`Ours` (`V1 → V4`)** | **Zero-Translation RAG (`BGE-M3` / `BGE-M3-V4` + Reranker + Calibrated NLI)** | **0.5421** (`V1` matched) $\to$ **0.7736** (`V4` full test) | **0.5479** (`V1` matched) $\to$ **0.7742** (`V4` full test) | **8.87 ms** (`V1`, **5.9× faster** than `B2b`) | **Error Isolation:** `NLLB-200` runs *only post-verdict* for user localization; never corrupts retrieval or stance inference. |

- **Two Core Innovations Highlighted for Viva:**
  1. **Error Isolation via Shared Vector Space:** Cross-lingual retrieval (`BGE-M3` + `FAISS`) + cross-encoder reranking (`bge-reranker-v2-m3`) keeps translation drift out of the verification loop.
  2. **4-Language Consistency Audit & Safety Controls:** Evaluates semantic agreement across all 4 scripts simultaneously (`65.81%` vs. `7.8%` `B1b`), backed by per-language LBFGS temperature scaling and an interpretable **Asymmetric Decisive Top-K** rule (no black-box meta-learner).

---

### Part 3 — Pain Areas & Iterative Engineering Fixes (`V1 → V2 → V3 → V4`) (2–3 Slides)
Frame the project as **four hypothesis-driven engineering iterations**, each motivated by measured failure modes rather than trial-and-error:

1. **V1 Diagnostic Baseline (`55.84%` Full-Test Acc / `0.5520` F1 — `01–04`, `06`):**
   - **Proved cross-lingual RAG works:** `BAAI/bge-m3` hit **`63.77%` mean Recall@5** (`54.7%–71.0%`) across the 12 cross-script `4×4` pairs vs. **`1.23%` for `BM25` (`51.7×` gain)**, and **`93.7%–96.5%` Recall@5** on X-FACT self-evidence.
   - **Diagnosed 4 exact bottlenecks via `06_evidence_ablation.py` & `results/failures.csv`:**
     - `joined3` concatenation diluted signal $\to$ switching to **`top1`** lifted Macro-F1 `+2.20` pts (`0.5584 → 0.5804`) and X-FACT F1 `+5.75` pts (`0.3495 → 0.4071`).
     - **`failures.csv` manual audit (`n = 100`):** Of the `70` actual misclassifications (`30` rows were correct verdicts inside inconsistent 4-lang groups), **`43/70 (61.4%)`** were **`retrieval_miss`**, `9/70 (12.9%)` `negation_or_nuance`, `8/70 (11.4%)` `missing_info_as_contradiction` (`6/20 = 30%` of high-confidence errors), `5/70 (7.1%)` `label_ambiguity`, and only `5/70 (7.1%)` `cross_script_drift`.
     - **NLI & Head Bugs Discovered:** V1 tokenized `(claim, evidence)` reversed from standard NLI `(evidence, claim)`, and generic `mdeberta-v3-base` lacked NLI inductive bias.

2. **V2 Upgrade (`67.11%` Full-Test Acc / `+11.27` pts — `07_upgrade_pipeline_v2.py`):**
   - **Hybrid RRF + Cross-Encoder Reranking:** Fused `BGE-M3` dense + vectorized `FastBM25Scorer` via RRF (`k=60`) and reranked with `BAAI/bge-reranker-v2-m3` (`XNLI R@5: 67.76% → 69.68%`; `X-FACT R@5: 95.25% → 95.71%`).
   - **NLI Backbone + Exact Pair Order + Dynamic Head Permutation:** Adopted `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` with `tokenize_evidence_claim()` `(evidence, claim)` ordering, `permute_mnli_head_to_polyverity()` (`[0, 2, 1] → [Supports, Refutes, NEI]`), 25% cross-script pairing, 5% hard-negative `NEI`, and 3× X-FACT `Supports` upsampling.
   - **Per-Language Calibration & Decisive Top-5:** LBFGS `T` per language (`en=2.02, hi=2.04, ar=2.10, ru=2.09`; ECE `0.2388 → 0.0643`) + simple thresholded `Decisive Top-5` (`g=0.30`) pushed accuracy to **`67.11%`** (matching a `0.80` V1+V2 ensemble).

3. **V3 Upgrade (`70.11%` Full-Test Acc / Breaking 70% — `08_upgrade_pipeline_v3.py`):**
   - **Pain Areas Found in V2:** (a) **4-Language Parallel Duplicate Crowding** (every XNLI premise exists 4× across `en/hi/ar/ru`, wasting Top-5 slots), (b) BM25-only hits got `0.0` dense scores in V2, and (c) **`Refutes` recall collapsed to `50.60%`** because contradicting passages naturally have lower cosine similarity than entailing passages.
   - **Fixes:** 3-Way Hybrid RRF (`dense + BM25 + Char-TFIDF`) + unsupervised FAISS cosine deduplication (`XNLI R@8 → 78.32%`), exact FAISS inner-product restoration, **`asymmetric_decisive_topk_aggregation()`** (`gamma_sup, gamma_ref, beta, nei_ratio`), and a **100% leak-free 24-layer `FacebookAI/xlm-roberta-large` verifier** $\to$ **`70.11%`** Acc.

4. **V4 Single-Run Breakthrough (`77.36%` Full-Test Acc / `+21.52` pts over V1 — `09_upgrade_pipeline_v4.py`):**
   - **Shattering the `~78%` Off-the-Shelf Retrieval Ceiling:** Contrastively fine-tuned the top-12 transformer layers of `BAAI/bge-m3` (`152.2M / 567.8M` params = `26.8%`; freezing embeddings & bottom 12 layers to protect 100-language alignment) using **CLS + L2 pooling**, `build_conflict_free_batches()` (zero same-premise collisions per batch), and symmetric InfoNCE ($\tau = 0.02$) over `87,106` pairs.
   - **Retrieval Surge:** `BGE-M3-V4` + 3-way RRF + auto-tuned dedup (`0.78`) vaulted **XNLI Recall@1 (`55.45% → 75.01%`)**, **Recall@8 (`67.76% → 90.38%`, `+22.62` pts)**, and **MRR@8 (`0.5994 → 0.8057`)**.
   - **Verifier V4 & 3-Model Cross-Architecture Ensemble (`0.35 V4 + 0.35 V2 + 0.30 V3`):** Fine-tuned `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (`75.42%` solo) and ensembled across architectures (`2mil7` + `mnli-xnli` + 24L `XLM-R-large`, with `nei_ratio >= 0.85` guard protecting X-FACT `NEI`) $\to$ **`77.36%` Acc / `0.7742` Macro-F1 / `0.0414` ECE / `82.17%` `Refutes` recall**. *(Ablation `[V4-ENS-DIAG]`: dropping 24L `XLM-R-large` to `50/50/0` drops test acc to `76.24%`, proving **`+1.12` pts** of genuine cross-architecture gain.)*

---

### Part 4 — Live Demo Playbook (1–2 Slides + Live Walkthrough Script)

> `[INSERT UI SCREENSHOT 1: Live Fact-Check View — Verdict, Calibrated Confidence Dial & Cross-Lingual Evidence]`
> `[INSERT UI SCREENSHOT 2: 4-Language Stress Test — PolyVerity Consistency vs. BM25 Script Flip]`
> `[INSERT UI SCREENSHOT 3: System & Metrics Drawer — Error Isolation & Live Thresholds]`

**Exact 90-Second Demo Script (Backed by `CURATED_DEMO_CLAIMS` in `05_gradio_demo.py`):**
1. **Cross-Lingual Wins (Show Script Independence + Zero Translation):**
   - Click **Hindi Mixed-Script (`WHO ने कहा...`)**: *"WHO ने कहा है कि रोज़ सुबह गर्म पानी पीने से COVID-19 वायरस पूरी तरह खत्म हो जाता है।"* $\to$ Retrieves English WHO/health refutation directly (`Refutes`), highlights `Raw → Calibrated` T-scaling readout and `HI Claim → EN Evidence · Zero Translation`.
   - Click **Russian Mixed-Script (`COVID-19 вакцина...`)**: *"COVID-19 вакцина содержит микрочипы..."* $\to$ `Refutes` across Cyrillic + Latin token mix.
   - Click **Arabic RTL (`المحيطات 71%`)**: *"تغطي المحيطات حوالي 71 بالمئة من سطح الأرض."* $\to$ Proper `dir="rtl"` typography, `Supports` backed by NOAA/multilingual evidence.
   - Click **English Space Myth (`Great Wall`)** or **Astronomy Fact (`Sirius`)** $\to$ Clean `Refutes` / `Supports`.
2. **Where It Fails / Safe Abstention Boundary (Honest Engineering Limits):**
   - Click **Out-of-Scope Gate (`Purple Penguins`)**: *"The purple penguins of Kepler-442b won three intergalactic chess championships last Tuesday."* $\to$ Triggers the **`< 0.60` Semantic Relevance Gate** (`No Relevant Evidence Found` rather than hallucinating or guessing).
   - *(If edge-case pill is included)* Show a noisy/ambiguous web-style claim hitting the `τ` confidence abstention cutoff (`Unverified / Low Confidence`).
3. **The Showstopper — Tab 2 (`4-Language Stress Test`):**
   - Run `"The Great Wall of China is clearly visible from the Moon with the naked eye."` across `EN` / `HI` / `AR` / `RU` simultaneously $\to$ **`PolyVerity` stays consistent across scripts**, whereas **`BM25` (`B1b`) flips verdicts** when leaving English.
4. **Tab 3 (`Translate`) + `System & Metrics` Drawer:**
   - Briefly show `NLLB-200` isolated in its own workspace with `"Fact-check this translation"` / `"Verify this translation →"` handoff, then open the **System & Metrics Drawer** for professor Q&A.

*Final-UI Checklists to Verify Before Demo:* Confirm exact button/pill labels against the finalized `05_gradio_demo.py`, check whether `cons_sub` (`8.4×` for V4) & `sel_acc` subtitles are updated, and confirm whether `LivePolyVerityEngine` serves V2 or V4 checkpoints.

---

### Part 5 — Results, Advanced Metrics, Score Justification & Future Work (2–3 Slides)

#### 1. Retrieval Progression Across `V1 → V4` (`results/v4_reranker_metrics.csv`, ALL Languages)
| Retriever Stage | XNLI R@1 | XNLI R@5 | XNLI R@8 | XNLI MRR@8 | X-FACT R@1 | X-FACT R@8 | X-FACT MRR@8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V1: BGE-M3 Dense (Top-5)` | 0.5545 | 0.6776 | 0.6776 | 0.5994 | 0.8980 | 0.9525 | 0.9196 |
| `V2: 2-Way RRF + Rerank (No Dedup, Top-5)` | 0.5352 | 0.6968 | 0.6968 | 0.5956 | 0.9018 | 0.9571 | 0.9249 |
| `V3: Off-the-Shelf BGE-M3 + 3-Way Dedup (Top-8)` | 0.5899 | 0.7544 | 0.7832 | 0.6595 | 0.9187 | 0.9640 | 0.9370 |
| **`V4: Domain-Adapted BGE-M3-V4 + 3-Way Dedup (Top-8)`** | **0.7501** | **0.8823** | **0.9038** | **0.8057** | **0.9195** | **0.9647** | **0.9381** |

- **4×4 Off-Diagonal Cross-Script Retrieval (`results/retrieval_4x4_metrics.csv`, `12` pairs `query_lang != doc_lang`):** Base `BGE-M3` achieves **`63.77%` mean Recall@5** (`54.7%–71.0%`) vs. **`1.23%` BM25** (**`51.7×`**) and **`1.40%` TFIDF-Char**.

#### 2. End-to-End Accuracy & Calibration Progression (`results/v4_improvement_progression.csv`, `n = 21,347`)
| Stage | Overall Acc | Overall F1 | XNLI Acc | X-FACT F1 | RU Zero-Shot F1 | 15-Bin ECE | Sel. Acc @ $\tau$ (Cov.) | 4-Lang Cons. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1. V1 Dense joined3` | 0.5584 | 0.5520 | 0.5593 | 0.3634 | 0.2967 | 0.1053 | 0.7501 (27.0% @ 0.77) | 40.66% |
| `2. V2 Best (Sym Top-5, No Dedup)` | 0.6711 | 0.6693 | 0.6840 | 0.3722 | 0.3513 | 0.0554 | 0.7426 (70.7% @ 0.68) | 55.51% |
| `3. V3 Cross-Arch Ens (0.60) Asym` | 0.7011 | 0.6988 | 0.7183 | 0.3047 | 0.3266 | 0.0745 | 0.7783 (71.1% @ 0.55) | 55.21% |
| `4. V2 + V4 Ret (Asym Decisive)` | 0.7551 | 0.7569 | 0.7716 | **0.4232** | 0.3806 | 0.0564 | 0.7551 (100.0% @ 0.35) | 60.50% |
| `5. V3 XLM-R + V4 Ret (Asym Decisive)` *(100% unseen on val & test)* | 0.7312 | 0.7321 | 0.7460 | 0.4046 | **0.4130** | 0.0417 | **0.8626** (41.7% @ 0.79) | 59.56% |
| `6. V4 2mil7 + V4 Ret (top1)` | 0.7506 | 0.7523 | 0.7696 | 0.3938 | 0.3706 | 0.0628 | 0.7509 (99.9% @ 0.35) | 57.33% |
| `7. V4 2mil7 + V4 Ret (Asym Decisive)` | 0.7542 | 0.7563 | 0.7745 | 0.3784 | 0.3815 | 0.0930 | 0.7542 (100.0% @ 0.35) | 61.62% |
| `8. 3-Model Cross-Arch Ens (top1)` | 0.7623 | 0.7644 | 0.7783 | 0.4164 | 0.3764 | 0.0544 | 0.7628 (99.9% @ 0.35) | 61.24% |
| `9. 3-Model Ens (V3-Clean Asym)` *(leak-free V3 params)* | 0.7674 | 0.7653 | 0.7881 | 0.3564 | 0.3471 | **0.0398** | 0.7676 (99.9% @ 0.35) | **65.89%** |
| **`10. 3-Model Ens (Ens-Tuned Asym)`** | **0.7736** | **0.7742** | **0.7930** | 0.3939 | 0.3866 | 0.0414 | 0.7736 (100.0% @ 0.35) | 65.81% |
| `Diag: V4 2mil7 Oracle Gold` | 0.7982 | 0.7989 | 0.8203 | 0.3865 | 0.3891 | 0.0234 | 0.7984 (100.0% @ 0.35) | 65.81% |
| `Diag: 3-Model Ens Oracle Gold` *(dataset ceiling)* | 0.8078 | 0.8086 | 0.8273 | 0.4138 | 0.3731 | 0.0940 | 0.8082 (99.9% @ 0.35) | 69.98% |

#### 3. V4 Per-Class Recovery & Per-Language Calibration
- **Class Balance Transformation (`results/v4_per_class_metrics.csv` vs. `results/v2_per_class_metrics.csv`):**
  - XNLI `Supports`: Prec `83.57%`, Rec `79.85%`, F1 **`0.8167`** (`n = 6,680`)
  - XNLI **`Refutes`**: Prec `81.90%`, Rec **`82.17%`** (up **`+31.57` pts** from V2's `50.60%`!), F1 **`0.8204`** (`n = 6,680`)
  - XNLI `Not Enough Info`: Prec `72.87%`, Rec `75.87%`, F1 **`0.7434`** (`n = 6,680`)
  - X-FACT `Refutes` F1 **`0.5990`** (`n = 651`); X-FACT `NEI` recall **`28.47%`** (up from `19.75%` in V2).
- **Calibration Trajectory (`results/ece_summary.csv`, `results/v2_ece_per_lang.csv`, `results/v4_ece_per_lang.csv`):**
  - V1 uncalibrated ECE `0.2626` $\to$ `0.1023` (`T = 1.999`).
  - V2 per-language `T` (`2.024–2.104`) $\to$ `0.0643` (`top1`).
  - V4 `2mil7` per-language `T` (`en=1.068, hi=1.043, ar=1.115, ru=1.085`) $\to$ `0.0628`, and **3-Model Ensemble lowers test ECE to `0.0398–0.0414`**.

#### 4. Score Justification: Why `77.36%` Overall & `~0.40` X-FACT F1 Is Strong (Dataset Ceiling Proof)
1. **Oracle Gold Ceiling Proof (`80.78%`):** Even if an Oracle hands the verifier the *exact ground-truth passage* 100% of the time (`Diag: 3-Model Ens Oracle Gold`), accuracy caps at **`80.78%` (`0.8086` F1)** on the combined test set (`82.73%` XNLI / `50.88%` X-FACT acc). PolyVerity V4 reaches **`77.36%` (`95.8%` of the dataset ceiling)** end-to-end from a 29,068-passage global corpus!
2. **X-FACT Benchmark Difficulty & Label Skew (`dataset_summary.csv`):**
   - Original X-FACT authors (`utahnlp/x-fact`) reported ~`40%` F1 because `evidence_1`–`evidence_5` are noisy Google search snippets (often meta-commentary or missing facts) rather than gold passages, and `train`/`val`/`test` are severely skewed (`hi` has **0** `Supports` test rows; `ar` has **9**; `ru` has **0** training rows).
   - Against that noisy `0.5088` Oracle X-FACT accuracy ceiling (`0.4138` F1), our `V2 + V4 Ret` achieves **`0.4232` X-FACT F1** and `3-Model Ens (top1)` reaches **`51.64%` X-FACT Acc / `0.4164` F1**.
3. **Visual Assets Ready for Slides (`results/`):**
   - `results/v4_progression_chart.png` (main headline `V1 → V4` progression plot)
   - `results/retrieval_4x4_heatmap.png` (`BGE-M3` vs. `BM25` vs. `TFIDF-Char` cross-script proof)
   - `results/reliability_diagram.png` & `results/risk_coverage_curve.png` (calibration + abstention)
   - `results/consistency_pairwise_heatmap.png` & `results/confusion_matrices_xnli.png` / `confusion_matrices_xfact.png`

---

## Limitations & Future Work (Required by Professor & Rubric)

- **Documented Limitations:**
  1. **X-FACT Search-Snippet Noise & Extreme Label Skew:** Snippets lack structured full-article context and `Supports` is severely under-represented in `hi`/`ar`/`ru`, bounding X-FACT Macro-F1 near `~0.42`.
  2. **XNLI `val` Upstream Overlap for NLI-Pretrained Models:** `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (V2) and `2mil7` (V4) were upstream-pretrained on XNLI-dev (`val`), though **never `xnli_test`**—which inflated `val` accuracy to `~90%` and caused `select_abstention_threshold` to pick `tau = 0.35` on V2/V4 rows. *(Mitigated scientifically by keeping `V3 FacebookAI/xlm-roberta-large` 100% unseen on both `val` and `test`, yielding leak-free `tau = 0.79 → 86.26%` selective acc, and reporting Row `9. 3-Model Ens (V3-Clean Asym)` at `76.74%` / `0.0398` ECE).*
  3. **Fixed Curated KB Scope & Un-Evaluated Adversarial Scripts:** Live UI real-world facts outside XNLI/X-FACT rely on the `160`-passage curated KB (`40` topics × `4` langs); unseen scripts or live breaking news require continuous web/API indexing.
  4. **3-Model Inference Footprint:** Serving the full V4 3-model ensemble has higher GPU memory/latency than single-model V2; lightweight single-checkpoint serving remains attractive for edge deployments.
- **Concrete Future Work:**
  - Wire `BGE-M3-V4` + `mDeBERTa-2mil7` directly into `05_gradio_demo.py` (with `V4` / `3-Model` toggle) or distill the 3-model V4 ensemble (`77.36%`) into a single 12-layer student (`mDeBERTa` / `XLM-R`) for fast single-model serving.
  - Replace static Google snippets with live trusted-domain retrieval (WHO, Wikipedia, fact-check APIs) + claim decomposition for multi-hop claims.
  - Fit temperature scaling & `tau` strictly on held-out non-XNLI-dev splits (e.g., X-FACT + FEVER) to keep calibration thresholds unbiased across NLI-pretrained models.

---

## Group Project Evaluation Rubric Coverage (`Group Project Evaluation Criteria_updated.docx`, 100 pts)

| Criterion | Weight | How PolyVerity Satisfies It |
| :--- | :---: | :--- |
| **1. Problem Understanding & Requirement Coverage** | 15 pts | Cross-lingual misinformation motivation across 4 scripts (`Latin`, `Devanagari`, `RTL Arabic`, `Cyrillic`); error-isolation hypothesis tested against `B1a`, `B1b`, `B2a`, `B2b`. |
| **2. Dataset Quality** | 15 pts | Strict 8-column Parquet schema (`UNIFIED_COLUMNS`), `assert_no_group_leakage()`, XNLI (`79,882` train / `9,960` val / `20,040` test) + X-FACT (`2,412` train / `321` val / `1,307` test, zero-shot `ru`), `top1` snippet cleaning & hard-negative mining. |
| **3. Model Selection & Technical Depth** | 15–20 pts* | Justified progression: `BGE-M3` (`51.7×` BM25) $\to$ contrastive top-12 `BGE-M3-V4` (InfoNCE + conflict-free batches) $\to$ `bge-reranker-v2-m3` $\to$ `(evidence, claim)` head-permuted `mDeBERTa-mnli-xnli` + leak-free 24L `XLM-RoBERTa-large` + `mDeBERTa-2mil7` ensemble + interpretable Asymmetric Decisive Top-K. |
| **4. Implementation Quality & Reproducibility** | 15–20 pts* | Modular `config.py` + sequential scripts `01–09`, deterministic `SEED=42`, Colab Drive resume/checkpoints, `bf16`/`fp16`/CPU guards, `--stub` mode, and `13/13` passing unit tests (`tests/test_smoke.py`). |
| **5. Evaluation, Metrics & Analysis** | 20 pts | Accuracy, Macro-F1, Precision/Recall, 15-bin per-language ECE, selective risk-coverage curves, 4-lang consistency, 100-row qualitative `failures.csv` audit, and `80.78%` Oracle Gold ceiling analysis. |
| **6. Demo & Communication** | 20 pts | Interactive 3-tab Gradio app (`05_gradio_demo.py`) demonstrating wins across all 4 scripts, `< 0.60` refusal gate, 4-language `Ours` vs `BM25` stress test, isolated `NLLB-200`, and System & Metrics drawer. |

*\*Note: Summary table in `Group Project Evaluation Criteria_updated.docx` lists `15/15/15/15/20/20`, while section headings list `15/15/20/20/20/20`; PolyVerity thoroughly addresses all criteria.*

---

## Likely Professor Viva Q&A (Concise Answers)

1. **"Why not just translate everything to English with NLLB-200 and use an English fact-checker?"**
   - *Answer:* We tested that exact hypothesis (`B2b`: `NLLB-200 → en → BGE-M3 → mDeBERTa + T`). On the matched benchmark (`n = 3,256`), `B2b` was **5.9× slower (`52.17 ms` vs. `8.87 ms`)**, achieved lower Macro-F1 (`0.5367` vs. `0.5479`), and compounded NLLB translation drift with retrieval errors. Keeping `NLLB-200` strictly post-verdict isolates translation error from factual verification.
2. **"How did you jump from 55.84% (V1) to 77.36% (V4) without changing test data or using black-box hacks?"**
   - *Answer:* Each step fixed a bottleneck revealed by `failures.csv`: **V2 (`67.11%`)** fixed NLI pair order `(evidence, claim)`, classifier head `[0,2,1]` permutation, hybrid RRF + reranking, and decisive top-5; **V3 (`70.11%`)** added 3-way RRF + semantic dedup to stop 4-language crowding, fixed V2's `0.0` BM25 dense score bug, and added 24L `XLM-R-large` + 4-scalar asymmetric aggregation (`Refutes` recall `50.6% → 82.2%`); **V4 (`77.36%`)** contrastively adapted the top-12 layers of `BGE-M3` (`XNLI R@8 67.8% → 90.4%`) and ensembled all 3 verifier architectures.
3. **"Did MoritzLaurer's XNLI-pretrained mDeBERTa leak into your test metrics?"**
   - *Answer:* No test leakage: neither `mnli-xnli` nor `2mil7` trained on `xnli_test` (`n = 20,040`). They *were* exposed upstream to XNLI-dev (`val`), which raised validation accuracy (`~90%`) and pushed their auto-tuned `tau` down to `0.35`. To prove generalization with **zero** `val` or `test` overlap, we separately trained leak-free `FacebookAI/xlm-roberta-large` (`V3`, `73.12%` with V4 Ret, **`86.26%` selective acc @ `tau=0.79`**) and reported **`3-Model Ens (V3-Clean Asym)`** using V3's unbiased hyperparameters (`76.74%` Acc, `0.0398` ECE).
4. **"Why is your X-FACT F1 (~0.40–0.42) lower than XNLI (~0.79)?"**
   - *Answer:* X-FACT is notoriously noisy—even our **Oracle Gold diagnostic (`Diag: 3-Model Ens Oracle Gold`)** caps at **`50.88%` X-FACT Acc / `0.4138` F1** (matching the original X-FACT paper's `~40%` F1) because `evidence_1`–`evidence_5` are raw Google search snippets and `Supports` has almost no labels in `hi`/`ar`/`ru`. Reaching `0.4232` F1 (`V2 + V4 Ret`) matches the dataset's intrinsic ceiling.
