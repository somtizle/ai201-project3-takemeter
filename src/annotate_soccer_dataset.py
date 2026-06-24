from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from label_schema import LABELS

SOURCE_CUES = [
    "official",
    "romano",
    "ornstein",
    "sky sports",
    "bbc",
    "guardian",
    "athletic",
    "fabrizio",
    "di marzio",
    "marca",
    "l'equipe",
    "lequipe",
    "bild",
    "kicker",
    "relevo",
    "mundo",
    "espn",
    "announces",
    "confirmed",
    "reports",
    "according to",
    "deal",
    "bid",
    "agreement",
    "sign",
    "joins",
    "contract",
    "injury",
    "squad",
    "lineup",
    "XI",
]

ANALYSIS_CUES = [
    "because",
    "the reason",
    "underlapping",
    "overlap",
    "press",
    "pressing",
    "midfield",
    "high line",
    "low block",
    "transition",
    "xg",
    "expected goals",
    "chance creation",
    "defensively",
    "tactically",
    "system",
    "role",
    "shape",
    "structure",
    "space",
    "channel",
    "build-up",
    "possession",
    "counter",
    "fullback",
    "winger",
    "double pivot",
    "compared",
    "if you look",
    "for years",
    "pattern",
]

HOT_TAKE_CUES = [
    "fraud",
    "washed",
    "overrated",
    "underrated",
    "clear",
    "miles better",
    "not close",
    "terrible",
    "awful",
    "useless",
    "bottler",
    "clown",
    "rigged",
    "finished",
    "disaster",
    "scapegoat",
    "red flags",
    "never",
    "always",
    "no way",
]

REACTION_CUES = [
    "lol",
    "lmao",
    "wtf",
    "haha",
    "what a",
    "how",
    "wow",
    "bruh",
    "insane",
    "crazy",
    "anulo mufa",
    "noooo",
    "ffs",
    "yikes",
]


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", text))


def count_cues(cues: list[str], text: str) -> int:
    lower = text.lower()
    hits = 0
    for cue in cues:
        cue_lower = cue.lower()
        if re.fullmatch(r"[a-z0-9']+", cue_lower):
            if re.search(rf"\b{re.escape(cue_lower)}\b", lower):
                hits += 1
        elif cue_lower in lower:
            hits += 1
    return hits


def infer_label(row: dict[str, str]) -> tuple[str, str]:
    text = row["text"].strip()
    lower = text.lower()
    words = word_count(text)
    thread_type = row.get("thread_type", "")
    source_url = row.get("source_url", "")

    scores = {
        "analysis": count_cues(ANALYSIS_CUES, text),
        "sourced_report": count_cues(SOURCE_CUES, text),
        "hot_take": count_cues(HOT_TAKE_CUES, text),
        "reaction": count_cues(REACTION_CUES, text),
    }

    if "submission" in thread_type:
        scores["sourced_report"] += 2
        if any(domain in source_url for domain in ["twitter.com", "x.com", "theguardian", "bbc", "espn", "skysports"]):
            scores["sourced_report"] += 1
    if words < 8:
        scores["reaction"] += 3
    elif words < 16:
        scores["reaction"] += 1
    if words >= 28:
        scores["analysis"] += 1
    if words >= 45:
        scores["analysis"] += 2
    if re.search(r"\b\d+([.,]\d+)?\b|€|£|\$|%", text):
        scores["sourced_report"] += 1
        scores["analysis"] += 1
    if "?" in text and words <= 12:
        scores["reaction"] += 1
    if re.search(r"\b(is|are|was|were|has been|have been)\b.*\b(best|worst|clear|fraud|finished|overrated|underrated)\b", lower):
        scores["hot_take"] += 2

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top_label, top_score = ranked[0]

    if top_score == 0:
        if "submission" in thread_type:
            return "sourced_report", "fallback: submission title functions as public report/update"
        if words <= 12:
            return "reaction", "fallback: short low-context comment"
        return "hot_take", "fallback: unsupported soccer opinion/comment"

    if ranked[0][1] == ranked[1][1]:
        if scores["sourced_report"] == top_score and "submission" in thread_type:
            return "sourced_report", f"tie broken toward sourced/reporting function; scores={scores}"
        if scores["analysis"] == top_score and words >= 28:
            return "analysis", f"tie broken by length and explanatory structure; scores={scores}"
        if scores["reaction"] == top_score and words < 16:
            return "reaction", f"tie broken by short reaction format; scores={scores}"
        return "hot_take", f"tie broken toward unsupported evaluative claim; scores={scores}"

    return top_label, f"rule-assisted prelabel; scores={scores}"


def annotate(raw_path: Path, output_path: Path, limit: int = 240) -> None:
    with raw_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    buckets = {label: [] for label in LABELS}
    for row in rows:
        label, note = infer_label(row)
        row["label"] = label
        row["notes"] = note
        buckets[label].append(row)

    per_label_target = limit // len(LABELS)
    selected: list[dict[str, str]] = []
    for label in LABELS:
        selected.extend(buckets[label][:per_label_target])

    remainder = limit - len(selected)
    if remainder > 0:
        selected_keys = {row.get("reddit_id", "") + row["text"] for row in selected}
        for row in rows:
            key = row.get("reddit_id", "") + row["text"]
            if key not in selected_keys:
                selected.append(row)
                selected_keys.add(key)
                remainder -= 1
                if remainder == 0:
                    break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["text", "label", "notes", "source_url", "thread_type", "reddit_id", "created_utc", "post_title"]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)

    print(f"Wrote {len(selected)} labeled rows to {output_path}")
    print(Counter(row["label"] for row in selected))


def main() -> None:
    parser = argparse.ArgumentParser(description="Rule-assisted annotation for r/soccer TakeMeter data.")
    parser.add_argument("--raw", type=Path, default=Path("data/r_soccer_raw.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/r_soccer_labeled.csv"))
    parser.add_argument("--limit", type=int, default=240)
    args = parser.parse_args()
    annotate(args.raw, args.output, args.limit)


if __name__ == "__main__":
    main()
