from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    from .label_schema import ID_TO_LABEL, LABEL_DEFINITIONS, LABEL_TO_ID, LABELS
except ImportError:
    from label_schema import ID_TO_LABEL, LABEL_DEFINITIONS, LABEL_TO_ID, LABELS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "r_soccer_labeled.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_DIR = PROJECT_ROOT / "models" / "distilbert-soccer-takemeter"


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_and_split(data_path: Path = DATA_PATH, seed: int = 42) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(data_path)
    needed = ["text", "label", "notes", "source_url", "thread_type", "post_title"]
    for column in needed:
        if column not in df.columns:
            df[column] = ""
    df = df[needed].dropna(subset=["text", "label"])
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["label"],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=seed,
    )
    return {
        "train": train_df.reset_index(drop=True),
        "validation": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }


class SoccerDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: Any, max_length: int = 192) -> None:
        self.texts = df["text"].tolist()
        self.labels = [LABEL_TO_ID[label] for label in df["label"].tolist()]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[index], dtype=torch.long),
        }


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def evaluate_model(model: Any, loader: DataLoader, device: torch.device) -> tuple[list[int], list[int], list[float]]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    confidences: list[float] = []
    with torch.no_grad():
        for batch in loader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            probs = torch.softmax(outputs.logits, dim=-1)
            conf, preds = torch.max(probs, dim=-1)
            y_true.extend(batch["labels"].tolist())
            y_pred.extend(preds.cpu().tolist())
            confidences.extend(conf.cpu().tolist())
    return y_true, y_pred, confidences


def local_zero_shot_baseline(text: str) -> tuple[str, float, str]:
    lower = text.lower()
    words = lower.split()
    scores = {
        "analysis": sum(cue in lower for cue in ["because", "press", "midfield", "tactical", "system", "role", "shape"]),
        "sourced_report": sum(
            cue in lower
            for cue in ["official", "reports", "according to", "romano", "ornstein", "announces", "deal", "bid", "injury"]
        ),
        "hot_take": sum(
            cue in lower
            for cue in ["fraud", "washed", "overrated", "underrated", "clear", "not close", "awful", "useless", "rigged"]
        ),
        "reaction": sum(cue in lower for cue in ["lol", "lmao", "wtf", "what a", "wow", "how", "bruh", "anulo mufa"]),
    }
    if len(words) < 10:
        scores["reaction"] += 2
    if len(words) > 35:
        scores["analysis"] += 1
    if any(symbol in text for symbol in ["€", "£", "$", "%"]):
        scores["sourced_report"] += 1
    label = max(scores, key=scores.get)
    total = sum(scores.values()) or 1
    confidence = max(0.34, min(0.88, 0.35 + (scores[label] / total) * 0.5))
    return label, confidence, f"local zero-shot cue scores={scores}"


def groq_zero_shot_baseline(text: str) -> tuple[str, float, str]:
    if os.getenv("TAKEMETER_USE_GROQ", "0") == "0" or not os.getenv("GROQ_API_KEY"):
        return local_zero_shot_baseline(text)

    from groq import Groq

    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    definitions = "\n".join(f"- {label}: {definition}" for label, definition in LABEL_DEFINITIONS.items())
    prompt = f"""You are classifying r/soccer posts/comments into exactly one label.

Labels:
{definitions}

Return only one label name: {', '.join(LABELS)}.

Text:
{text}
"""
    try:
        completion = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=20,
        )
        raw = completion.choices[0].message.content.strip()
        normalized = raw.strip().lower().strip("` .,:;\"'")
        label = normalized if normalized in LABEL_TO_ID else ""
        if not label:
            for candidate in LABELS:
                if candidate in normalized:
                    label = candidate
                    break
        if label not in LABEL_TO_ID:
            return local_zero_shot_baseline(text)
        return label, 0.5, raw
    except Exception as exc:
        label, confidence, reason = local_zero_shot_baseline(text)
        return label, confidence, f"Groq failed: {exc}; fallback={reason}"


def metrics_from_predictions(y_true_labels: list[str], y_pred_labels: list[str]) -> dict[str, Any]:
    report = classification_report(
        y_true_labels,
        y_pred_labels,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true_labels, y_pred_labels, labels=LABELS).tolist()
    return {
        "accuracy": float(accuracy_score(y_true_labels, y_pred_labels)),
        "classification_report": report,
        "confusion_matrix": matrix,
        "labels": LABELS,
    }


def save_confusion_matrix(matrix: list[list[int]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=25, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Fine-tuned Model Confusion Matrix")
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


@dataclass
class TrainingConfig:
    model_name: str = "distilbert-base-uncased"
    epochs: int = 3
    batch_size: int = 8
    learning_rate: float = 2e-5
    max_length: int = 192
    seed: int = 42


def train_and_evaluate(config: TrainingConfig) -> dict[str, Any]:
    seed_everything(config.seed)
    splits = load_and_split(seed=config.seed)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=len(LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )
    device = choose_device()
    model.to(device)

    train_loader = DataLoader(SoccerDataset(splits["train"], tokenizer, config.max_length), batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(SoccerDataset(splits["validation"], tokenizer, config.max_length), batch_size=config.batch_size)
    test_loader = DataLoader(SoccerDataset(splits["test"], tokenizer, config.max_length), batch_size=config.batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    history: list[dict[str, float]] = []
    for epoch in range(config.epochs):
        model.train()
        losses = []
        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        val_true, val_pred, _ = evaluate_model(model, val_loader, device)
        val_acc = accuracy_score(val_true, val_pred)
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "validation_accuracy": float(val_acc)})
        print(f"epoch={epoch + 1} train_loss={np.mean(losses):.4f} val_acc={val_acc:.3f}")

    test_true_ids, test_pred_ids, confidences = evaluate_model(model, test_loader, device)
    test_df = splits["test"].copy()
    test_true_labels = [ID_TO_LABEL[idx] for idx in test_true_ids]
    test_pred_labels = [ID_TO_LABEL[idx] for idx in test_pred_ids]

    baseline_labels = []
    baseline_confidences = []
    baseline_raw = []
    for text in test_df["text"].tolist():
        label, confidence, raw = groq_zero_shot_baseline(text)
        baseline_labels.append(label)
        baseline_confidences.append(confidence)
        baseline_raw.append(raw)

    fine_metrics = metrics_from_predictions(test_true_labels, test_pred_labels)
    baseline_metrics = metrics_from_predictions(test_true_labels, baseline_labels)

    predictions_df = test_df.copy()
    predictions_df["true_label"] = test_true_labels
    predictions_df["fine_tuned_prediction"] = test_pred_labels
    predictions_df["fine_tuned_confidence"] = [round(value, 4) for value in confidences]
    predictions_df["baseline_prediction"] = baseline_labels
    predictions_df["baseline_confidence"] = [round(value, 4) for value in baseline_confidences]
    predictions_df["baseline_raw"] = baseline_raw
    predictions_df.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    wrong = predictions_df[predictions_df["true_label"] != predictions_df["fine_tuned_prediction"]]
    sample_classifications = predictions_df.head(5)[
        ["text", "true_label", "fine_tuned_prediction", "fine_tuned_confidence"]
    ].to_dict(orient="records")

    calibration_bins = []
    for lower, upper in [(0.0, 0.45), (0.45, 0.60), (0.60, 0.80), (0.80, 1.01)]:
        mask = (predictions_df["fine_tuned_confidence"] >= lower) & (predictions_df["fine_tuned_confidence"] < upper)
        subset = predictions_df[mask]
        if len(subset):
            calibration_bins.append(
                {
                    "confidence_range": f"{lower:.2f}-{upper:.2f}",
                    "count": int(len(subset)),
                    "accuracy": float((subset["true_label"] == subset["fine_tuned_prediction"]).mean()),
                    "average_confidence": float(subset["fine_tuned_confidence"].mean()),
                }
            )

    results = {
        "dataset": {
            "total_examples": int(sum(len(split) for split in splits.values())),
            "split_sizes": {name: int(len(split)) for name, split in splits.items()},
            "label_distribution": pd.concat(splits.values())["label"].value_counts().to_dict(),
            "test_label_distribution": splits["test"]["label"].value_counts().to_dict(),
        },
        "training": {
            "base_model": config.model_name,
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "max_length": config.max_length,
            "device": str(device),
            "history": history,
        },
        "baseline": baseline_metrics,
        "fine_tuned": fine_metrics,
        "calibration_bins": calibration_bins,
        "wrong_predictions": wrong.head(10)[
            ["text", "true_label", "fine_tuned_prediction", "fine_tuned_confidence", "baseline_prediction"]
        ].to_dict(orient="records"),
        "sample_classifications": sample_classifications,
    }

    with (REPORTS_DIR / "evaluation_results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    save_confusion_matrix(fine_metrics["confusion_matrix"], REPORTS_DIR / "confusion_matrix.png")

    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    print(json.dumps({"baseline_accuracy": baseline_metrics["accuracy"], "fine_tuned_accuracy": fine_metrics["accuracy"]}, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate r/soccer TakeMeter.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--model-name", type=str, default="distilbert-base-uncased")
    args = parser.parse_args()
    train_and_evaluate(
        TrainingConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            model_name=args.model_name,
        )
    )


if __name__ == "__main__":
    main()
