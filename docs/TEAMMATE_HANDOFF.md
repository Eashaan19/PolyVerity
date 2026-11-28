# PolyVerity — Complete Teammate Handoff, T4 Runtime Guide & Next Steps

> **Share / Upload This File Directly to Claude:** Everything in this document gives you (and Claude) the full project context, what is already built and verified, exact Google Colab **Free T4 GPU (15 GB VRAM)** runtimes, headline numbers for slides/reports, and a step-by-step checklist of what remains.

- **GitHub Repository (`main` branch):** https://github.com/Eashaan19/PolyVerity.git
- **Latest Codebase Commit:** `8e2fbb2` (all scripts, 160-passage factual KB, completed Colab Pro L4 notebook, 8 high-DPI plots, 9 CSV/JSON result files, and 9/9 passing smoke tests are pushed)
- **Target Languages:** English (`en`, Latin), Hindi (`hi`, Devanagari), Arabic (`ar`, RTL), Russian (`ru`, Cyrillic — zero-shot on X-FACT)

---

## 1. Executive Status: What Is Done vs. What Remains

### Done (100% of Code, Model Training, Evaluation & KB Upgrade)
- **All 6 core Python modules** (`config.py`, `01_setup_and_data.py`–`05_gradio_demo.py`) are implemented, tested (`9/9` unit tests passing), and pushed.
- **Full GPU training & 5-system evaluation already ran cleanly** on Google Colab Pro (NVIDIA L4, `bf16`):
  - `BAAI/bge-m3` + `FAISS IndexFlatIP` cross-lingual evidence index built.
  - `B1a`, `B1b`, `B2a`, `B2b`, and `Ours` (`mDeBERTa-v3` + LBFGS $T$-scaling) evaluated across `21,347` test rows and `3,256` matched comparison rows.
  - All **9 metric CSV/JSON files** and **8 publication-ready 300-DPI PNG plots** are already saved in [`results/`](../results/) on GitHub.
- **Post-evaluation Retrieval & Demo Upgrade completed (no retraining needed):**
  - Added [`kb/curated_factual_passages.json`](../kb/curated_factual_passages.json) (**160 real-world factual passages**: `40` topics × `4` languages) so real claims (e.g., *Great Wall from the Moon*, *COVID-19 myths*, *WMO climate records*, *antibiotics vs. viruses*) retrieve factual evidence instead of random XNLI fiction lines.
  - Added **textual Jaccard (`>= 0.65`) + FAISS vector cosine (`>= 0.88`) deduplication** and incremental KB index syncing (`sync_curated_kb_index()`).
  - Added a **`0.60` minimum evidence similarity gate** (`MIN_EVIDENCE_SIMILARITY = 0.60`) in `05_gradio_demo.py`: if the best match scores `< 0.60`, NLI is skipped and the app displays **`No Relevant Evidence Found`**.

### Remaining (Wrap-Up, Qualitative Analysis & Presentation Deliverables)
1. **Refresh `results/demo_cache.json` (~2–3 min on Colab T4):** Run the final Demo cell once with shared Drive access so `demo_cache.json` reflects the 160-passage KB and 6 updated presets, then push `results/demo_cache.json`.
2. **Qualitative Error Annotation (`results/failures.csv`, ~30–45 min, no GPU):** Fill the empty `manual_error_tag` column across the 100 exported failure rows and summarize tag counts.
3. **Backup Screen Recording (~10 min on Colab T4):** Record a 2–3 minute video of the live two-tab Gradio demo (`.gradio.live` links expire when Colab disconnects).
4. **Final Report & Pitch Deck:** Assemble slides/report using the saved plots in `results/`, tables in `README.md`, and rubric checklist in Section 6 below.

---

## 2. Google Colab Runtime Guide (Normal / Free Colab Plan — T4 GPU, 15 GB VRAM)

All scripts are **hardware-adaptive** (`config.get_precision_flags()` auto-selects `fp16` on T4, `bf16` on L4/A100, and `fp32` on CPU) and **idempotent** (`exists_or_build()` skips any artifact already on Google Drive).

### Option A — Recommended: Use Shared Google Drive Artifacts (**~2–3 Minutes Total on Free T4**)

You do **not** need to retrain `mDeBERTa-v3` or re-encode the 30k corpus.

1. **Mount Eashaan's trained `PolyVerity/` Drive folder into your Google Drive:**
   - Open the shared Google Drive `PolyVerity` folder $\rightarrow$ **Organize $\rightarrow$ Add shortcut $\rightarrow$ My Drive** (keep the exact folder name `PolyVerity` at the root of `My Drive`, so `/content/drive/MyDrive/PolyVerity/` resolves identically).
2. **Open `PolyVerity_Master.ipynb` in Google Colab** and set **`Runtime -> Change runtime type -> T4 GPU`**.
3. **Run ONLY these 4 cells** (skip `step02`, `step03`, and `step04`, or let `exists_or_build()` auto-skip them):
   - **Cell 1 (Clone/Pull):** Clones `https://github.com/Eashaan19/PolyVerity.git` (~5 sec; press Enter at PAT prompt if repo is public, or paste a read-only PAT if private).
   - **Cell 2 (Install):** Installs `requirements.txt` while preserving Colab's CUDA PyTorch (~60–90 sec).
   - **Cell 3 (Setup):** Mounts Google Drive and prints `GPU: Tesla T4 | VRAM (GB): ~14.7–15.0 | Precision: {'bf16': False, 'fp16': True}` (~10 sec).
   - **Last Cell (Demo — `05_gradio_demo.py`):**
     - Detects `< 20 GB` VRAM on T4 and automatically loads `NLLB-200` **lazily** on demand (peak T4 VRAM stays around **4.5–5.5 GB / 15 GB** — zero OOM risk).
     - `sync_curated_kb_index()` detects missing entries from `kb/curated_factual_passages.json`, encodes only those 160 passages with `BGE-M3` (`fp16`), appends them to `corpus.parquet` + `bge_m3.faiss`, and updates `bm25.pkl` (**~3–5 sec**).
     - Automatically rebuilds `results/demo_cache.json` across the 6 presets (**~25–35 sec**) and launches the public `gradio.live` link.

---

### Option B — Local Laptop / Zero GPU Needed (**~2 Seconds**)

All empirical tables (`results/*.csv`) and 300-DPI charts (`results/*.png`) are already in GitHub, so you can do error analysis, slides, and UI layout work completely offline:

```powershell
# 1. Clone OUTSIDE OneDrive on Windows (e.g. C:\Projects\PolyVerity) to avoid .git/.venv locks
git clone https://github.com/Eashaan19/PolyVerity.git
cd PolyVerity

# 2. Optional virtual environment (outside OneDrive)
python -m venv "$env:LOCALAPPDATA\venvs\polyverity"
& "$env:LOCALAPPDATA\venvs\polyverity\Scripts\Activate.ps1"
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Verify all 9 unit tests + instant CPU UI preview (--stub mode)
python -m unittest discover -s tests -p "test_*.py" -v
python 05_gradio_demo.py --stub --self-test
python 05_gradio_demo.py --stub
```

---

### Option C — Full Re-Run From Scratch on a Free T4 GPU (Only If Rebuilding Without Shared Drive: **~70–95 Minutes Total**)

If you ever need to regenerate all artifacts from scratch on a free T4 account:

| Step | Script / Cell | Recommended Runtime | Estimated T4 Wall Time | Peak T4 VRAM | Notes & Disconnect Safety |
| :--- | :--- | :--- | :---: | :---: | :--- |
| Setup | Clone + `requirements.txt` | CPU or T4 | ~2 min | — | Preserves Colab CUDA PyTorch; skips `FlagEmbedding`. |
| Step `01` | `01_setup_and_data.py` | **CPU Runtime** (save T4 quota!) | ~3–5 min | 0 GB | Downloads X-FACT + XNLI, builds `corpus.parquet` (including 160 KB passages), saves `class_distribution.png`. |
| Step `02` | `02_retrieval_and_baselines.py` | **T4 GPU (`fp16`)** | ~18–25 min | ~2.5 GB | Chunked BGE-M3 FAISS indexing (resumable chunks in `index/query_cache/`), 4×4 eval, vectorized CSR BM25, `B1a`/`B1b`. |
| Step `03` | `03_train_verifier.py` | **T4 GPU (`fp16` + NaN guard)** | ~25–35 min (`fp16`) / ~50–65 min (if `fp32` fallback triggers) | ~6–8 GB | Trains `mdeberta-v3-base` (`22,412` rows, 3 epochs). Saves Drive checkpoints every `<= 500` steps. Auto-retries `fp32` (`bs=8, grad_accum=4`) or `xlm-roberta-base` if `fp16` hits NaN loss. |
| Step `04` | `04_evaluate_and_stress_test.py` | **T4 GPU (`fp16`)** | ~20–30 min | ~3.5 GB | Evaluates 5 systems (`21,347` full + `3,256` matched), caches `nllb_cache.parquet`, exports all CSVs/PNGs + `failures.csv`. |
| Step `05` | `05_gradio_demo.py --build-cache --share` | **T4 GPU (`fp16`, lazy NLLB)** | ~2–3 min | ~4.5–5.5 GB | Builds `demo_cache.json` + opens public Gradio URL. |

> **Free-Colab 90-Minute Session Tip:** Because free Colab disconnects after ~90 min idle (or ~4 hr max T4 sessions), run **Step `01` on a CPU runtime first**, then switch to **T4 GPU** for Steps `02`–`05`. If Colab disconnects mid-training, every step reads Drive checkpoints/artifacts and resumes cleanly on re-run.

---

## 3. Repository Architecture & Key Engineering Decisions Already Built In

```text
PolyVerity/
├── config.py                         # Shared schema, label maps, detect_lang(), FastBM25Scorer,
│                                     # calibration (LBFGS T, 15-bin ECE, abstention), NLLBTranslator,
│                                     # select_diverse_evidences(), sync_curated_kb_index()
├── 01_setup_and_data.py              # Dynamic HF Parquet discovery for X-FACT + TSV fallback; XNLI loader
├── 02_retrieval_and_baselines.py     # BGE-M3 FAISS IndexFlatIP, vectorized BM25, char TF-IDF, B1a/B1b, --sync-kb
├── 03_train_verifier.py              # Balanced mDeBERTa-v3 trainer, NaN guard, LBFGS T-scaling, tau selection
├── 04_evaluate_and_stress_test.py    # 5-system matched + full test eval, ECE, 4-lang consistency, failures.csv
├── 05_gradio_demo.py                 # Two-tab Gradio app (--stub, --build-cache, --share, 0.60 relevance gate)
├── kb/curated_factual_passages.json  # 160 multilingual factual passages (40 topics x en/hi/ar/ru)
├── PolyVerity_Master.ipynb           # Completed end-to-end Colab L4 notebook with inline tables & PNGs
├── docs/                             # Project briefs, 100-pt rubric, and this handoff guide
├── results/                          # All 9 CSV/JSON files & 8 high-DPI PNG charts
└── tests/test_smoke.py               # 9 fast CPU unit & stub smoke tests
```

### Critical Software & Design Pitfalls Already Solved
1. **Modern HF `datasets >= 4.0` compatibility:** `01_setup_and_data.py` dynamically inspects `utahnlp/x-fact@refs/convert/parquet` via `HfApi().list_repo_files()` and falls back to raw GitHub TSVs + stratified 10% `xfact_val` split if `dev` is absent.
2. **Dependency stability (`FlagEmbedding` avoided):** `BAAI/bge-m3` loads natively through `sentence-transformers` with `normalize_embeddings=True`, avoiding dependency conflicts with Colab's `transformers`/`peft`.
3. **Transformers v5 `Trainer` compatibility & T4 safety:** Fixed `WeightedVerifierTrainer.compute_loss` so `inputs["labels"]` is never mutated before eval, replaced removed `warmup_ratio` with `warmup_steps`, pinned `fp32` master weights on load, and kept `NaNGuardCallback` (`fp16 -> fp32 -> xlm-roberta-base`).
4. **Balanced training & directional NLI order:** Balanced `20,000` XNLI (`5k/lang`) + X-FACT train (~`2,412` rows) prevents 30:1 XNLI drowning; `tokenize_claim_evidence()` strictly enforces `(claim, evidence)` order (`premise -> evidence`, `hypothesis -> claim`) across `01`–`05`.
5. **Controlled Translate-Test (`B2a` vs `B2b`):** Separates BM25 lexical weakness (`B2a`: `NLLB -> en -> BM25`) from NLLB translation drift (`B2b`: `NLLB -> en -> BGE-M3`).
6. **Mixed-script language detection:** `detect_lang()` counts Unicode script-block proportions (`>15%` non-Latin threshold), correctly classifying `"WHO ने कहा..."` as `hi` and `"COVID-19 вакцина..."` as `ru`.
7. **Vectorized CSR BM25 (`FastBM25Scorer`):** Replaced a ~60-minute single-threaded `rank_bm25` Python loop with an exact `scipy.sparse` CSR matrix multiply (<5 seconds).
8. **Factual KB + Deduplication + `0.60` Relevance Gate:** Eliminates irrelevant XNLI fiction hits, removes duplicate/near-duplicate cross-lingual hits, and outputs `No Relevant Evidence Found` when best similarity `< 0.60`.

---

## 4. Empirical Results Summary (Ready for Report & Slides)

### A. 5-System Matched Benchmark (`results/metrics_5systems_matched.csv`, `n = 3,256`: `2,000` XNLI + `1,256` X-FACT)

| System | Pipeline | Accuracy | Macro-F1 | Macro-Prec | Macro-Rec | Mean Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`B1a`** | TF-IDF + LR (claim only) | 0.4745 | 0.4497 | 0.4547 | 0.4534 | **0.09 ms** |
| **`B1b`** | TF-IDF + LR (claim + BM25 top-3) | 0.4238 | 0.4094 | 0.4113 | 0.4122 | 0.82 ms |
| **`B2a`** | `NLLB -> en -> BM25 -> mDeBERTa + T` | 0.5240 | 0.5192 | **0.5704** | 0.5083 | 50.49 ms |
| **`B2b`** | `NLLB -> en -> BGE-M3 -> mDeBERTa + T` | 0.5295 | 0.5367 | 0.5304 | 0.5487 | 52.17 ms |
| **`Ours`** | **Native `BGE-M3` RAG $\to$ `mDeBERTa-v3 + T`** | **0.5421** | **0.5479** | 0.5434 | **0.5601** | 8.87 ms (**5.9× faster than `B2b`**) |

### B. Full Untouched Test Set (`results/metrics_full_test.csv`, `n = 21,347`: `20,040` XNLI + `1,307` X-FACT)
- **`Ours`:** Accuracy **`0.5621`**, Macro-F1 **`0.5581`** vs. `B1a` (`0.4568` Acc / `0.4452` F1) and `B1b` (`0.3980` Acc / `0.3951` F1) — **`+11.29` Macro-F1 over `B1a`**, **`+16.30` over `B1b`**.
- **XNLI Per-Language (`n = 5,010` each):** `en` (`0.6048` Acc / `0.5969` F1), `ru` (`0.5687` / `0.5605`), `hi` (`0.5419` / `0.5343`), `ar` (`0.5393` / `0.5283`).
- **Zero-Shot Russian (`ru`) X-FACT (`n = 442`, 0 Russian training rows):** Accuracy improves from `0.3303` (`B1a`/`B1b`) to **`0.4027`** (`Ours`).

### C. Retrieval, Calibration, Abstention & Cross-Lingual Consistency
- **4×4 Cross-Lingual Retrieval (`results/retrieval_4x4_metrics.csv`):** Off-diagonal (`query_lang != doc_lang`) mean Recall@5 is **62.93%** (`54.7%–71.0%`) for `BGE-M3` vs. **1.23%** (`0.4%–3.7%`) for `BM25` (**51× improvement**). X-FACT self-evidence Recall@5 is **96.5%** (`hi`), **95.2%** (`ar`), **93.7%** (`ru`).
- **Calibration (`results/ece_summary.csv`, $T = 1.9986$):** 15-bin ECE drops **61.1%** (`0.2626` $\to$ **`0.1023`** overall; `0.2429` $\to$ **`0.0993`** on X-FACT).
- **Selective Abstention (`results/abstention_evaluation.csv`, $\tau = 0.77$):** Abstaining below `0.77` raises selective accuracy from **`56.21%` $\to$ `75.74%`** (`0.7303` Macro-F1 at `27.03%` coverage).
- **4-Language Consistency (`results/consistency_summary.csv`, `n = 500` groups):** Simultaneous 4-language verdict agreement jumps **5.2×** over `B1b` (`7.8%` $\to$ **`40.4%`** for `Ours`, pairwise `38.0%` $\to$ **`63.7%`**). `B2b` gets `53.2%` agreement by collapsing all 4 claims into English via NLLB, at the cost of lower overall accuracy/F1 and 5.9× slower latency.

### D. Key Viva / Q&A Defense Points
1. **Why is X-FACT Macro-F1 (~0.35–0.39) lower than XNLI (~0.56–0.60)?** X-FACT evidences are noisy top-5 Google search snippets (not gold proofs), and `hi`/`ar` have severe class imbalance (very few `Supports` rows: `0` in `hi` test, `9` in `ar` test). Even the original ACL 2021 X-FACT paper's best baseline scored ~40% F1.
2. **Why did `B1b` (`TF-IDF + BM25`) score *lower* than claim-only `B1a`?** Concatenating noisy/cross-lingual BM25 snippets dilutes surface lexical signals in TF-IDF + LR — proving that naive RAG with lexical retrieval actually hurts without dense semantic retrieval and cross-encoder NLI.
3. **Why add `kb/curated_factual_passages.json` + the `0.60` gate without retraining?** XNLI corpus passages come from fiction/conversations, not encyclopedic facts. Adding 160 factual passages + duplicate filtering + a `0.60` similarity gate fixes real-world evidence grounding and prevents NLI hallucination on out-of-scope queries without invalidating our controlled `01`–`04` benchmark metrics.

---

## 5. Step-by-Step Checklist of Everything Remaining

### Task 1: Refresh `results/demo_cache.json` on Colab T4 (~2–3 min)
1. Mount Eashaan's shared `PolyVerity` Drive shortcut.
2. Open `PolyVerity_Master.ipynb` on **T4 GPU**, run Cell 1 (pull latest `main`), Cell 2 (install), Cell 3 (Drive setup), and the **last Demo cell** (`step05`).
3. Verify the 6 presets work cleanly in Gradio (especially **Preset 4: Great Wall**, **Preset 5: Antibiotics**, and **Preset 6: Out-of-scope `< 0.60` gate**), then copy `/content/drive/MyDrive/PolyVerity/results/demo_cache.json` into local `results/demo_cache.json` and push to `main`.

### Task 2: Manual Error Analysis on `results/failures.csv` (~30–45 min, No GPU)
1. Open [`results/failures.csv`](../results/failures.csv) (`100` rows: top `20` highest-confidence errors + `20` 4-language inconsistent XNLI groups × 4 langs).
2. Populate the `manual_error_tag` column using a consistent 5-tag taxonomy:
   - `retrieval_miss` (correct evidence not in top-3 retrieved)
   - `snippet_noise` (scraped web snippet incomplete / date-heavy / off-topic)
   - `label_ambiguity` (borderline *Not Enough Info* vs. *Refutes* / X-FACT 7-to-3 collapse)
   - `negation_or_nuance` (subtle negation, quantifier, or temporal mismatch)
   - `cross_script_drift` (verdict flipped in `hi`/`ar`/`ru` despite parallel XNLI meaning)
3. Summarize the counts/percentages in a small table + 2–3 concrete examples for the **Evaluation & Analysis** section of the report/slides, then commit & push `results/failures.csv`.

### Task 3: Record a Backup Demo Video (~10 min)
Record a 2–3 minute screen capture of the live Gradio app showing:
- **Tab 1:**
  1. Preset 1 (`hi` mixed-script *"WHO ने कहा... गर्म पानी..."*) $\rightarrow$ `REFUTES` + localized Hindi explanation + cross-lingual evidence.
  2. Preset 4 (*"The Great Wall of China is clearly visible from the Moon"*) $\rightarrow$ `REFUTES` + cross-lingual evidence (`en`/`hi`/`ar`/`ru` without translation).
  3. Preset 3 (`ar` RTL climate claim) $\rightarrow$ RTL UI rendering + `SUPPORTS`.
  4. Preset 6 (out-of-scope claim) $\rightarrow$ **`No Relevant Evidence Found`** (`< 0.60` gate).
- **Tab 2:** 4-Language Stress Test comparing `Ours` (consistent across `en`/`hi`/`ar`/`ru`) against `B1b` (flipping across scripts).

### Task 4: Build Pitch Deck & Report (Aligned to the 100-Point Rubric in [`docs/`](.))

| Rubric Section | Weight | What to Include & Which Files to Cite |
| :--- | :---: | :--- |
| **1. Problem Understanding** | 15 pts | Cross-lingual misinformation gap across non-Latin scripts (`hi`, `ar`, `ru`); why translate-first adds latency/drift and lexical BM25 fails across scripts. |
| **2. Dataset Quality** | 15 pts | `utahnlp/x-fact` + `facebook/xnli`; strict 8-column schema; zero `group_id`/premise leakage checks; balanced `5k/lang` sampling; embed `results/class_distribution.png` & `results/dataset_summary.csv`. |
| **3. Model Selection & Theory** | 15–20 pts | `BAAI/bge-m3` dense cross-lingual embeddings (`IndexFlatIP`), `mDeBERTa-v3-base` (`bf16`/`fp16` + NaN guard), LBFGS temperature scaling, precision-gated abstention, `NLLB-200`, and `160`-passage factual KB + `0.60` gate. |
| **4. Implementation & Reproducibility** | 15–20 pts | Modular `config.py` + `01`–`05` scripts, `PolyVerity_Master.ipynb` end-to-end execution, Drive checkpointing + `exists_or_build()`, fixed `SEED=42`, `tests/test_smoke.py` (`9/9` passing). |
| **5. Evaluation & Analysis** | 20 pts | 5-system table (`metrics_5systems_matched.csv`), full test (`metrics_full_test.csv`), `retrieval_4x4_heatmap.png` (51× BM25), `training_loss_f1_curves.png`, `confusion_matrices_xnli.png` & `_xfact.png`, `reliability_diagram.png` (-61.1% ECE), `risk_coverage_curve.png`, `consistency_pairwise_heatmap.png`, and annotated `failures.csv` error taxonomy. |
| **6. Demo & Communication** | 20 pts | Live two-tab Gradio demo (plus backup video), clear explanation of limitations (noisy X-FACT snippets, low `hi`/`ar` `Supports` coverage, translation drift in `B2b`, abstention coverage tradeoff), and clear team role split. |

---

## 6. Rules for Working Safely in Git
- **Never commit** `data/`, `index/`, `baselines/`, `retrieved/`, `models/`, `translations/`, `.venv/`, or any `.parquet` / `.faiss` / `.safetensors` / `.joblib` / `.pkl` files (`.gitignore` already blocks them).
- **Only commit** code (`*.py`, `*.ipynb`), `kb/*.json`, `docs/*`, `tests/*`, `README.md`, `requirements.txt`, and lightweight `results/*.{csv,png,json}`.
- Always run `python -m unittest discover -s tests -p "test_*.py" -v` before pushing changes.
