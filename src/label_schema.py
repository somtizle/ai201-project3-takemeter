LABELS = ["analysis", "sourced_report", "hot_take", "reaction"]

LABEL_DEFINITIONS = {
    "analysis": (
        "A post or comment that makes a reasoned soccer argument using specific "
        "evidence, tactical observation, statistical comparison, historical "
        "context, or causal explanation."
    ),
    "sourced_report": (
        "A post or comment that mainly reports a factual soccer update, transfer "
        "claim, lineup, injury, quote, or result while leaning on an identifiable "
        "source, link, journalist, official club statement, or broadcast information."
    ),
    "hot_take": (
        "A post or comment that makes a bold evaluative soccer claim about a player, "
        "club, manager, fanbase, league, referee, or trend without enough specific "
        "support to count as analysis."
    ),
    "reaction": (
        "A post or comment that mainly expresses an immediate emotional response, "
        "joke, meme, celebration, frustration, disbelief, or short live-match "
        "reaction without a broader argument."
    ),
}

LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}


def validate_label(label: str) -> str:
    if label not in LABEL_TO_ID:
        raise ValueError(f"Unknown label {label!r}. Expected one of {LABELS}.")
    return label
