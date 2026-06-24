# Annotation Pre-Labeling Prompt

Use this only as an annotation speed aid. Every model-suggested label still needs human review before it goes into `data/r_soccer_labeled.csv`.

```text
You are helping pre-label public r/soccer posts/comments for a student text-classification dataset.

Assign exactly one label to each item:

- analysis: a reasoned soccer argument using specific evidence, tactical observation, statistical comparison, historical context, or causal explanation.
- sourced_report: a factual soccer update, transfer claim, lineup, injury, quote, or result that relies on an identifiable source, link, journalist, official statement, or broadcast information.
- hot_take: a bold evaluative soccer claim without enough specific support to count as analysis.
- reaction: an immediate emotional response, joke, meme, celebration, frustration, disbelief, or short live-match reaction.

Decision rules:
1. If the text mainly reports an update and points to a source, use sourced_report.
2. If the text makes a supported argument or explanation, use analysis.
3. If the text makes a broad evaluative claim without support, use hot_take.
4. If the text is mostly a short emotional response, joke, meme, or live event reaction, use reaction.

Return CSV rows with columns:
text,label,notes

Keep the original text unchanged. In notes, briefly explain any borderline decision.

Items:
1. ...
2. ...
```
