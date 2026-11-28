"""06_evidence_ablation.py — How should the verifier read the retrieved evidence?

Compares three ways of judging a claim against its BGE-M3 top-3 evidence on the
untouched test sets (XNLI + X-FACT), using the SAME trained mDeBERTa + temperature:

  joined3 : top-3 passages glued with " ||| " (what step 04 reported)
  top1    : the single most similar passage (what the demo now uses)
  best3   : judge each of the 3 passages separately, keep the most confident one

Writes to results/:
  ablation_evidence_modes.csv   accuracy / macro-F1 / ECE / abstention per mode, dataset, language
  per_class_metrics.csv         precision / recall / F1 / support per class (top1 + joined3)
  predictions_ours_test.parquet per-row calibrated probabilities for each mode (for later analysis)
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import (
    LABEL_ID2STR,
    LANGS,
    MAX_VERIFIER_LEN,
    compute_ece,
    ensure_dirs,
    load_json,
    set_seed,
    softmax_np,
    tokenize_claim_evidence,
)

MODES = ("joined3", "top1", "best3")


def _logits(model, tok, claims, evidences, device, batch_size=64):
    out = []
    model.eval()
    for s in range(0, len(claims), batch_size):
        enc = tokenize_claim_evidence(
            tok, claims[s : s + batch_size], evidences[s : s + batch_size],
            max_length=MAX_VERIFIER_LEN, padding=True, return_tensors="pt",
        ).to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            out.append(model(**enc).logits.float().cpu().numpy())
        if s % (batch_size * 50) == 0:
            print(f"    {s:>6}/{len(claims)}", flush=True)
    return np.vstack(out)


def _summary(y, probs, tau):
    pred = probs.argmax(1)
    conf = probs.max(1)
    keep = conf >= tau
    ece, _ = compute_ece(probs, y)
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "ece": ece,
        "coverage_at_tau": keep.mean(),
        "selective_accuracy_at_tau": accuracy_score(y[keep], pred[keep]) if keep.any() else float("nan"),
        "n": len(y),
    }


def main() -> None:
    set_seed()
    paths = ensure_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    T = float(load_json(paths["temperature_json"])["temperature"])
    tau = float(load_json(paths["threshold_json"])["threshold"])
    print(f"[06] device={device} T={T:.4f} tau={tau:.2f}")

    test = pd.concat(
        [pd.read_parquet(paths["xnli_test"]), pd.read_parquet(paths["xfact_test"])], ignore_index=True
    )
    ret = pd.read_parquet(paths["retrieved_test"])
    top3 = {str(r.id): [t for t in json.loads(r.top5_texts)[:3] if t] for r in ret.itertuples(index=False)}
    test["ev"] = [top3.get(str(i), []) for i in test["id"]]
    test = test[test["ev"].map(len) > 0].reset_index(drop=True)
    test["dataset"] = np.where(test["source"].str.startswith("xfact"), "X-FACT", "XNLI")
    claims = test["claim"].astype(str).tolist()
    y = test["label"].astype(int).to_numpy()
    print(f"[06] {len(test)} test rows with retrieved evidence")

    tok = AutoTokenizer.from_pretrained(paths["mdeberta_best_dir"])
    model = AutoModelForSequenceClassification.from_pretrained(paths["mdeberta_best_dir"]).to(device)

    probs = {}
    t0 = time.perf_counter()
    print("[06] joined3 ...")
    probs["joined3"] = softmax_np(_logits(model, tok, claims, [" ||| ".join(e) for e in test["ev"]], device), T)
    print("[06] each passage separately (top1 + best3) ...")
    per_pass = []
    for k in range(3):
        idx = [i for i, e in enumerate(test["ev"]) if len(e) > k]
        p = np.full((len(test), 3), np.nan)
        p[idx] = softmax_np(_logits(model, tok, [claims[i] for i in idx], [test["ev"][i][k] for i in idx], device), T)
        per_pass.append(p)
    probs["top1"] = per_pass[0]
    stack = np.stack(per_pass, 1)                         # rows x 3 passages x 3 classes
    best_k = np.nanargmax(np.nanmax(stack, axis=2), axis=1)
    probs["best3"] = stack[np.arange(len(test)), best_k]
    print(f"[06] inference done in {time.perf_counter() - t0:.0f}s")

    # --- ablation table ---------------------------------------------------
    rows = []
    for mode in MODES:
        for ds in ("ALL", "XNLI", "X-FACT"):
            for lang in ["ALL"] + LANGS:
                m = np.ones(len(test), bool)
                if ds != "ALL":
                    m &= test["dataset"].to_numpy() == ds
                if lang != "ALL":
                    m &= test["lang"].to_numpy() == lang
                if m.sum() == 0:
                    continue
                rows.append({"mode": mode, "dataset": ds, "lang": lang, **_summary(y[m], probs[mode][m], tau)})
    abl = pd.DataFrame(rows)

    # 4-language consistency on XNLI groups that are complete in all 4 languages
    xm = (test["dataset"] == "XNLI").to_numpy()
    grp = test.loc[xm, ["group_id", "lang"]].copy()
    full_groups = grp.groupby("group_id")["lang"].nunique()
    full_groups = set(full_groups[full_groups == 4].index)
    for mode in MODES:
        g = grp.assign(pred=probs[mode][xm].argmax(1))
        g = g[g["group_id"].isin(full_groups)]
        agree = g.groupby("group_id")["pred"].nunique().eq(1).mean()
        abl.loc[(abl["mode"] == mode) & (abl["dataset"] == "XNLI") & (abl["lang"] == "ALL"), "consistency_4lang"] = agree
    abl.to_csv(paths["results_dir"] / "ablation_evidence_modes.csv", index=False)

    # --- per-class table --------------------------------------------------
    pc = []
    for mode in ("top1", "joined3"):
        for ds in ("XNLI", "X-FACT"):
            for lang in ["ALL"] + LANGS:
                m = test["dataset"].to_numpy() == ds
                if lang != "ALL":
                    m &= test["lang"].to_numpy() == lang
                if m.sum() == 0:
                    continue
                p, r, f, s = precision_recall_fscore_support(
                    y[m], probs[mode][m].argmax(1), labels=[0, 1, 2], zero_division=0
                )
                for c in range(3):
                    pc.append({"mode": mode, "dataset": ds, "lang": lang, "class": LABEL_ID2STR[c],
                               "precision": p[c], "recall": r[c], "f1": f[c], "support": int(s[c])})
    pd.DataFrame(pc).to_csv(paths["results_dir"] / "per_class_metrics.csv", index=False)

    # --- per-row predictions ---------------------------------------------
    keep_cols = ["id", "group_id", "lang", "dataset", "label"]
    pred_df = test[keep_cols].copy()
    for mode in MODES:
        for c in range(3):
            pred_df[f"{mode}_p{c}"] = probs[mode][:, c]
    pred_df.to_parquet(paths["results_dir"] / "predictions_ours_test.parquet", index=False)

    pd.set_option("display.width", 200)
    print("\n=== ABLATION (ALL / XNLI / X-FACT, all languages) ===")
    print(abl[abl["lang"] == "ALL"].round(4).to_string(index=False))
    print("\n=== PER-CLASS, top1, all languages ===")
    pcd = pd.DataFrame(pc)
    print(pcd[(pcd["mode"] == "top1") & (pcd["lang"] == "ALL")].round(3).to_string(index=False))
    print("\n[06] saved ablation_evidence_modes.csv, per_class_metrics.csv, predictions_ours_test.parquet")


if __name__ == "__main__":
    main()
