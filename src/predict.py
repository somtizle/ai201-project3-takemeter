from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    from .label_schema import ID_TO_LABEL, LABEL_DEFINITIONS, LABELS
    from .train_evaluate import MODEL_DIR, choose_device, local_zero_shot_baseline
except ImportError:
    from label_schema import ID_TO_LABEL, LABEL_DEFINITIONS, LABELS
    from train_evaluate import MODEL_DIR, choose_device, local_zero_shot_baseline


def load_classifier(model_dir: Path = MODEL_DIR) -> tuple[Any | None, Any | None, torch.device]:
    if not model_dir.exists():
        return None, None, choose_device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = choose_device()
    model.to(device)
    model.eval()
    return tokenizer, model, device


def predict_label(text: str) -> dict[str, Any]:
    tokenizer, model, device = load_classifier()
    if tokenizer is None or model is None:
        label, confidence, reason = local_zero_shot_baseline(text)
        return {
            "label": label,
            "confidence": confidence,
            "source": "local baseline fallback",
            "reason": reason,
            "definitions": LABEL_DEFINITIONS,
        }

    encoded = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=192,
        return_tensors="pt",
    )
    with torch.no_grad():
        outputs = model(
            input_ids=encoded["input_ids"].to(device),
            attention_mask=encoded["attention_mask"].to(device),
        )
        probabilities = torch.softmax(outputs.logits, dim=-1).cpu().squeeze(0)
        confidence, pred = torch.max(probabilities, dim=-1)
    return {
        "label": ID_TO_LABEL[int(pred)],
        "confidence": float(confidence),
        "source": "fine-tuned model",
        "probabilities": {LABELS[index]: float(probabilities[index]) for index in range(len(LABELS))},
        "definitions": LABEL_DEFINITIONS,
    }
