"""03_train_verifier.py — Balanced mDeBERTa-v3 NLI training (L4 bf16 / T4 NaN guard), LBFGS scaling & abstention."""

from __future__ import annotations

import argparse
import inspect
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from config import (
    ABSTENTION_TARGET_PRECISION,
    FALLBACK_VERIFIER_MODEL_NAME,
    MAX_VERIFIER_LEN,
    SEED,
    TWO_STAGE_TRAINING,
    VERIFIER_MODEL_NAME,
    XNLI_TRAIN_PER_LANG,
    assert_gpu_available,
    compute_ece,
    compute_nll,
    ensure_dirs,
    exists_or_build,
    fit_temperature_lbfgs,
    free_gpu,
    get_precision_flags,
    mount_drive_if_colab,
    save_json,
    select_abstention_threshold,
    set_seed,
    softmax_np,
    tokenize_claim_evidence,
)


# ---------------------------------------------------------------------------
# Dataset Assembly (XNLI premise->evidence, X-FACT top-3 retrieved snippets)
# ---------------------------------------------------------------------------
def _extract_top3_evidence(ret_df: pd.DataFrame) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for row in ret_df.itertuples(index=False):
        try:
            texts = json.loads(row.top5_texts)[:3]
            mapping[str(row.id)] = " ||| ".join(t for t in texts if t)
        except Exception:
            mapping[str(row.id)] = ""
    return mapping


def prepare_verifier_frames(paths: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assemble balanced train and validation DataFrames with consistent (claim, evidence) inputs."""
    xnli_train = pd.read_parquet(paths["xnli_train"])
    xnli_val = pd.read_parquet(paths["xnli_val"])
    xf_train = pd.read_parquet(paths["xfact_train"])
    xf_val = pd.read_parquet(paths["xfact_val"])

    ret_train = pd.read_parquet(paths["retrieved_train"])
    ret_val = pd.read_parquet(paths["retrieved_val"])
    ret_train_map = _extract_top3_evidence(ret_train)
    ret_val_map = _extract_top3_evidence(ret_val)

    # Balanced XNLI slice: XNLI_TRAIN_PER_LANG (default 5,000) aligned groups -> 20k XNLI rows
    en_groups = xnli_train[xnli_train["lang"] == "en"]["group_id"].unique()[:XNLI_TRAIN_PER_LANG]
    xnli_train_bal = xnli_train[xnli_train["group_id"].isin(en_groups)].copy()

    # Replace X-FACT evidence with BGE-M3 top-3 retrieved snippets so training matches inference
    xf_train = xf_train.copy()
    xf_train["evidence"] = [
        ret_train_map.get(rid) or orig_ev
        for rid, orig_ev in zip(xf_train["id"].astype(str), xf_train["evidence"].astype(str))
    ]
    xf_val = xf_val.copy()
    xf_val["evidence"] = [
        ret_val_map.get(rid) or orig_ev
        for rid, orig_ev in zip(xf_val["id"].astype(str), xf_val["evidence"].astype(str))
    ]

    train_mixed = pd.concat([xnli_train_bal, xf_train], ignore_index=True).sample(
        frac=1.0, random_state=SEED
    ).reset_index(drop=True)
    val_mixed = pd.concat([xnli_val, xf_val], ignore_index=True).reset_index(drop=True)
    return train_mixed, val_mixed, xf_train


class VerifierTorchDataset(torch.utils.data.Dataset):
    """Map-style dataset enforcing (claim, evidence) tokenization order."""

    def __init__(self, df: pd.DataFrame, tokenizer: Any) -> None:
        enc = tokenize_claim_evidence(
            tokenizer,
            df["claim"].astype(str).tolist(),
            df["evidence"].astype(str).tolist(),
            max_length=MAX_VERIFIER_LEN,
            padding=False,
        )
        self.encodings = enc
        self.labels = df["label"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


# ---------------------------------------------------------------------------
# Class-Weighted Trainer + NaN-Loss Guard Callback
# ---------------------------------------------------------------------------
class NaNDetectedError(RuntimeError):
    """Raised when fp16 instability causes NaN/Inf training loss."""


class NaNGuardCallback(TrainerCallback):
    """Abort cleanly on NaN/Inf training loss so caller can retry in fp32 or fallback backbone."""

    def __init__(self) -> None:
        self.nan_triggered = False

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if not logs:
            return
        loss = logs.get("loss")
        if loss is not None and (math.isnan(float(loss)) or math.isinf(float(loss))):
            self.nan_triggered = True
            control.should_training_stop = True


class WeightedVerifierTrainer(Trainer):
    """Hugging Face Trainer with inverse-frequency class weights in CrossEntropyLoss."""

    def __init__(self, class_weights: torch.Tensor, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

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
        loss_fct = nn.CrossEntropyLoss(weight=weights)
        loss = loss_fct(logits.float().view(-1, 3), labels.long().view(-1))
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def _compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels.astype(int), minlength=3).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (3.0 * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def _find_latest_checkpoint(ckpt_dir: Path) -> str | None:
    if not ckpt_dir.exists():
        return None
    ckpts = sorted(
        [p for p in ckpt_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")],
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    return str(ckpts[-1]) if ckpts else None


def _run_trainer_once(
    model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    checkpoints_dir: Path,
    precision_mode: str,  # "bf16" | "fp16" | "fp32"
    epochs: int = 3,
    lr: float = 2e-5,
) -> tuple[Any, Any, list[dict[str, Any]], np.ndarray]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=3, dtype=torch.float32
        )
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=3, torch_dtype=torch.float32
        )

    train_ds = VerifierTorchDataset(train_df, tokenizer)
    val_ds = VerifierTorchDataset(val_df, tokenizer)
    class_weights = _compute_class_weights(train_df["label"].to_numpy())

    if precision_mode == "fp32":
        bs, grad_acc = 8, 4
        use_bf16, use_fp16 = False, False
    elif precision_mode == "bf16":
        bs, grad_acc = 16, 2
        use_bf16, use_fp16 = True, False
    else:
        bs, grad_acc = 16, 2
        use_bf16, use_fp16 = False, True

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (bs * grad_acc)))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(0.10 * total_steps))
    eval_save_steps = min(500, steps_per_epoch)

    args_kwargs: dict[str, Any] = {
        "output_dir": str(checkpoints_dir),
        "learning_rate": lr,
        "num_train_epochs": epochs,
        "warmup_steps": warmup_steps,
        "per_device_train_batch_size": bs,
        "per_device_eval_batch_size": 32,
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
    # Handle transformers >= 4.46 eval_strategy vs evaluation_strategy
    try:
        training_args = TrainingArguments(eval_strategy="steps", save_strategy="steps", **args_kwargs)
    except TypeError:
        training_args = TrainingArguments(evaluation_strategy="steps", save_strategy="steps", **args_kwargs)

    nan_cb = NaNGuardCallback()
    trainer_params = inspect.signature(Trainer.__init__).parameters
    tok_kwarg = (
        {"processing_class": tokenizer}
        if "processing_class" in trainer_params
        else {"tokenizer": tokenizer}
    )
    trainer = WeightedVerifierTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        **tok_kwarg,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[nan_cb],
    )

    resume_ckpt = _find_latest_checkpoint(checkpoints_dir)
    print(f"[TRAIN] model={model_name} | precision={precision_mode} | rows={len(train_df):,} | resume={resume_ckpt}")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    if nan_cb.nan_triggered:
        free_gpu(model, trainer)
        raise NaNDetectedError(f"NaN loss triggered for {model_name} in {precision_mode}")

    val_pred = trainer.predict(val_ds)
    history = list(trainer.state.log_history)
    return trainer.model, tokenizer, history, val_pred.predictions


# ---------------------------------------------------------------------------
# Plotting & Calibration
# ---------------------------------------------------------------------------
def save_training_and_calibration_plots(
    history: list[dict[str, Any]],
    risk_curve: list[dict[str, float]],
    chosen_threshold: float,
    results_dir: Path,
) -> None:
    """Save loss/F1 training curves and validation risk-coverage curve."""
    train_steps = [h["step"] for h in history if "loss" in h]
    train_loss = [h["loss"] for h in history if "loss" in h]
    eval_steps = [h["step"] for h in history if "eval_macro_f1" in h]
    eval_f1 = [h["eval_macro_f1"] for h in history if "eval_macro_f1" in h]
    eval_loss = [h["eval_loss"] for h in history if "eval_loss" in h]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)
    axes[0].plot(train_steps, train_loss, label="Train Loss", color="#1F77B4", linewidth=1.8)
    if eval_loss:
        axes[0].plot(eval_steps, eval_loss, label="Val Loss", color="#D62728", marker="o", linewidth=1.6)
    axes[0].set_title("Verifier Loss Curve", fontweight="bold")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    if eval_f1:
        axes[1].plot(eval_steps, eval_f1, label="Val Macro-F1", color="#2CA02C", marker="s", linewidth=2.0)
    axes[1].set_title("Validation Macro-F1 Progression", fontweight="bold")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(results_dir / "training_loss_f1_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Risk-coverage plot
    cov = [r["coverage"] for r in risk_curve]
    acc = [r["selective_accuracy"] for r in risk_curve]
    fig2, ax2 = plt.subplots(figsize=(7, 4.5), dpi=300)
    ax2.plot(cov, acc, color="#2980B9", linewidth=2.2, label="Selective Accuracy")
    ax2.axhline(ABSTENTION_TARGET_PRECISION, color="#E67E22", linestyle="--", label=f"Target ({ABSTENTION_TARGET_PRECISION:.0%})")
    chosen_pts = [r for r in risk_curve if abs(r["threshold"] - chosen_threshold) < 1e-4]
    if chosen_pts:
        ax2.scatter(
            [chosen_pts[0]["coverage"]],
            [chosen_pts[0]["selective_accuracy"]],
            color="#C0392B",
            s=80,
            zorder=5,
            label=f"Chosen tau={chosen_threshold:.2f} (cov={chosen_pts[0]['coverage']:.1%})",
        )
    ax2.set_title("Validation Risk-Coverage Curve (Abstention Threshold Selection)", fontweight="bold")
    ax2.set_xlabel("Coverage (Fraction Non-Abstained)")
    ax2.set_ylabel("Selective Accuracy")
    ax2.set_xlim(0.2, 1.02)
    ax2.set_ylim(0.4, 1.02)
    ax2.legend()
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "risk_coverage_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main(force: bool = False, allow_cpu: bool = False, two_stage: bool = TWO_STAGE_TRAINING) -> dict[str, Path]:
    mount_drive_if_colab()
    paths = ensure_dirs()
    set_seed(SEED)
    assert_gpu_available(allow_cpu=allow_cpu)

    targets = [
        paths["mdeberta_best_dir"] / "config.json",
        paths["temperature_json"],
        paths["threshold_json"],
        paths["results_dir"] / "training_loss_f1_curves.png",
        paths["results_dir"] / "risk_coverage_curve.png",
    ]

    def _build() -> None:
        train_df, val_df, xf_train_df = prepare_verifier_frames(paths)
        prec = get_precision_flags()
        initial_mode = "bf16" if prec["bf16"] else ("fp16" if prec["fp16"] else "fp32")

        # Optional 2-stage curriculum: XNLI warmup -> X-FACT + XNLI replay
        if two_stage:
            print("[03] TWO_STAGE_TRAINING=True: Stage 1 (XNLI) -> Stage 2 (X-FACT + replay)...")
            xnli_only = train_df[train_df["source"] == "xnli"].reset_index(drop=True)
            stage1_ckpt = paths["checkpoints_dir"] / "stage1"
            stage1_ckpt.mkdir(parents=True, exist_ok=True)
            m1, tok1, _, _ = _run_trainer_once(
                VERIFIER_MODEL_NAME, xnli_only, val_df, stage1_ckpt, initial_mode, epochs=2, lr=2e-5
            )
            stage1_dir = paths["models_dir"] / "stage1_best"
            m1.save_pretrained(stage1_dir)
            tok1.save_pretrained(stage1_dir)
            free_gpu(m1, tok1)

            replay = xnli_only.sample(n=min(len(xf_train_df) * 2, len(xnli_only)), random_state=SEED)
            stage2_df = pd.concat([xf_train_df, replay], ignore_index=True).sample(frac=1.0, random_state=SEED)
            model, tokenizer, history, val_logits = _run_trainer_once(
                str(stage1_dir), stage2_df, val_df, paths["checkpoints_dir"], initial_mode, epochs=2, lr=1.5e-5
            )
        else:
            # Single-stage balanced training with NaN guard (bf16/fp16 -> fp32 -> xlm-roberta-base)
            try:
                model, tokenizer, history, val_logits = _run_trainer_once(
                    VERIFIER_MODEL_NAME, train_df, val_df, paths["checkpoints_dir"], initial_mode
                )
            except NaNDetectedError:
                print("[WARN] fp16 NaN detected! Retrying mDeBERTa-v3 in fp32 (batch 8, grad_accum 4)...")
                fp32_ckpt = paths["checkpoints_dir"] / "fp32_retry"
                fp32_ckpt.mkdir(parents=True, exist_ok=True)
                try:
                    model, tokenizer, history, val_logits = _run_trainer_once(
                        VERIFIER_MODEL_NAME, train_df, val_df, fp32_ckpt, "fp32"
                    )
                except NaNDetectedError:
                    print(f"[WARN] fp32 retry unstable; falling back to {FALLBACK_VERIFIER_MODEL_NAME}...")
                    fb_ckpt = paths["checkpoints_dir"] / "xlmr_fallback"
                    fb_ckpt.mkdir(parents=True, exist_ok=True)
                    model, tokenizer, history, val_logits = _run_trainer_once(
                        FALLBACK_VERIFIER_MODEL_NAME, train_df, val_df, fb_ckpt, initial_mode
                    )

        # Save best model & tokenizer
        model.save_pretrained(paths["mdeberta_best_dir"])
        tokenizer.save_pretrained(paths["mdeberta_best_dir"])
        free_gpu(model, tokenizer)

        # Temperature scaling (LBFGS) + 15-bin ECE check
        val_labels = val_df["label"].astype(int).to_numpy()
        probs_before = softmax_np(val_logits, temperature=1.0)
        ece_before, _ = compute_ece(probs_before, val_labels)
        nll_before = compute_nll(val_logits, val_labels, temperature=1.0)

        temp_t = fit_temperature_lbfgs(val_logits, val_labels)
        probs_after = softmax_np(val_logits, temperature=temp_t)
        ece_after, _ = compute_ece(probs_after, val_labels)
        nll_after = compute_nll(val_logits, val_labels, temperature=temp_t)

        save_json(
            {
                "temperature": temp_t,
                "val_ece_before": ece_before,
                "val_ece_after": ece_after,
                "val_nll_before": nll_before,
                "val_nll_after": nll_after,
            },
            paths["temperature_json"],
        )
        print(
            f"[CALIBRATION] T={temp_t:.4f} | Val NLL: {nll_before:.4f} -> {nll_after:.4f} | "
            f"Val ECE: {ece_before:.4f} -> {ece_after:.4f}"
        )

        # Abstention threshold (~85% validation precision)
        thresh_info = select_abstention_threshold(
            probs_after, val_labels, target_precision=ABSTENTION_TARGET_PRECISION
        )
        save_json(
            {k: v for k, v in thresh_info.items() if k != "curve"},
            paths["threshold_json"],
        )
        print(
            f"[ABSTENTION] Selected tau={thresh_info['threshold']:.3f} | "
            f"Val Coverage={thresh_info['val_coverage']:.1%} | "
            f"Val Selective Acc={thresh_info['val_selective_accuracy']:.1%}"
        )

        save_training_and_calibration_plots(
            history, thresh_info["curve"], thresh_info["threshold"], paths["results_dir"]
        )

    exists_or_build(targets, _build, force=force, description="03_train_verifier model & calibration")
    print("[03] Complete.")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PolyVerity Step 03: Balanced mDeBERTa Verifier Training & Calibration")
    parser.add_argument("--force", action="store_true", help="Retrain model even if artifacts exist")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU fallback for debugging")
    parser.add_argument("--two-stage", action="store_true", default=TWO_STAGE_TRAINING, help="Enable 2-stage training")
    args = parser.parse_args()
    main(force=args.force, allow_cpu=args.allow_cpu, two_stage=args.two_stage)
