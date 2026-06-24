from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from label_schema import LABELS, validate_label

REQUIRED_COLUMNS = {"text", "label"}


def validate_dataset(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("CSV is empty or missing a header row.")

        missing = REQUIRED_COLUMNS.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

        rows = list(reader)

    if len(rows) < 200:
        print(f"Warning: dataset has {len(rows)} rows; project requires at least 200.")

    counts: Counter[str] = Counter()
    empty_text_rows: list[int] = []
    for row_number, row in enumerate(rows, start=2):
        text = (row.get("text") or "").strip()
        label = (row.get("label") or "").strip()
        if not text:
            empty_text_rows.append(row_number)
        validate_label(label)
        counts[label] += 1

    if empty_text_rows:
        preview = ", ".join(str(row) for row in empty_text_rows[:10])
        raise ValueError(f"Rows with empty text: {preview}")

    print(f"Rows: {len(rows)}")
    print("Label distribution:")
    for label in LABELS:
        count = counts[label]
        pct = (count / len(rows) * 100) if rows else 0
        print(f"  {label}: {count} ({pct:.1f}%)")

    if rows:
        majority_label, majority_count = counts.most_common(1)[0]
        majority_pct = majority_count / len(rows)
        if majority_pct > 0.70:
            print(f"Warning: {majority_label} is {majority_pct:.1%} of the dataset.")

        for label in LABELS:
            pct = counts[label] / len(rows)
            if pct < 0.20:
                print(f"Warning: {label} is below the 20% target at {pct:.1%}.")

    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a TakeMeter labeled CSV.")
    parser.add_argument("csv_path", type=Path)
    args = parser.parse_args()
    validate_dataset(args.csv_path)


if __name__ == "__main__":
    main()
