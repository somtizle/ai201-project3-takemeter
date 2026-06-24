from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

try:
    from .label_schema import ID_TO_LABEL
    from .train_evaluate import REPORTS_DIR, groq_zero_shot_baseline, load_and_split, metrics_from_predictions
except ImportError:
    from label_schema import ID_TO_LABEL
    from train_evaluate import REPORTS_DIR, groq_zero_shot_baseline, load_and_split, metrics_from_predictions


def main() -> None:
    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY is not set. Export it before running this script.")

    os.environ["TAKEMETER_USE_GROQ"] = "1"
    splits = load_and_split(seed=42)
    test_df = splits["test"].copy()
    y_true = test_df["label"].tolist()

    baseline_labels: list[str] = []
    baseline_confidences: list[float] = []
    baseline_raw: list[str] = []
    for index, text in enumerate(test_df["text"].tolist(), start=1):
        label, confidence, raw = groq_zero_shot_baseline(text)
        if raw.startswith("Groq failed:") or raw.startswith("local zero-shot"):
            raise SystemExit(f"Groq baseline failed on row {index}: {raw}")
        baseline_labels.append(label)
        baseline_confidences.append(confidence)
        baseline_raw.append(raw)
        print(f"{index:02d}/{len(test_df)} {label}")

    baseline_metrics = metrics_from_predictions(y_true, baseline_labels)

    results_path = REPORTS_DIR / "evaluation_results.json"
    if results_path.exists():
        results = json.loads(results_path.read_text(encoding="utf-8"))
    else:
        results = {}
    results["baseline"] = baseline_metrics
    results["baseline_note"] = "Groq llama-3.3-70b-versatile zero-shot baseline, run with GROQ_API_KEY."
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    predictions_path = REPORTS_DIR / "test_predictions.csv"
    if predictions_path.exists():
        predictions = pd.read_csv(predictions_path)
    else:
        predictions = test_df.copy()
        predictions["true_label"] = [ID_TO_LABEL.get(label, label) if isinstance(label, int) else label for label in y_true]
    predictions["baseline_prediction"] = baseline_labels
    predictions["baseline_confidence"] = baseline_confidences
    predictions["baseline_raw"] = baseline_raw
    predictions.to_csv(predictions_path, index=False)

    print(json.dumps({"groq_baseline_accuracy": baseline_metrics["accuracy"]}, indent=2))


if __name__ == "__main__":
    main()
