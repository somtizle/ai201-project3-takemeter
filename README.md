# TakeMeter: r/soccer Discourse Classifier

TakeMeter is a fine-tuned text classifier for `r/soccer` discourse. It classifies public soccer posts/comments as `analysis`, `sourced_report`, `hot_take`, or `reaction`.

## Community Choice

I chose `r/soccer` because the community has active, text-heavy discussion across match threads, transfer posts, news links, tactical debates, and daily discussion threads. The same soccer event can produce a sourced update, a tactical explanation, an unsupported sweeping claim, or a quick emotional reaction, so the label distinction reflects a real community norm: regular users care whether a comment adds context or just vents.

## Label Taxonomy

| Label | Definition | Example posts |
|---|---|---|
| `analysis` | A post or comment that makes a reasoned soccer argument using specific evidence, tactical observation, statistical comparison, historical context, or causal explanation. | "Arsenal's press worked because Odegaard kept jumping onto the six while Rice screened the lane into midfield." / "His shot volume dropped after the role change, but his chance creation went up." |
| `sourced_report` | A post or comment that mainly reports a factual update, transfer claim, lineup, injury, quote, result, or news item while leaning on an identifiable source, official statement, outlet, journalist, or public report format. | "Official: Spain name their final Euros squad." / "Romano says talks have opened, but no formal bid has been submitted." |
| `hot_take` | A post or comment that makes a bold evaluative soccer claim without enough specific support to count as analysis. | "This manager is a complete fraud." / "La Liga is miles clear technically and it is not close." |
| `reaction` | A post or comment that mainly expresses an immediate emotional response, joke, meme, celebration, frustration, disbelief, or short live-match reaction. | "WHAT A SAVE." / "I cannot believe he skied that lmao." |

Full edge-case rules are in [planning.md](/Users/somtee/codepath_1/takemeter-soccer/planning.md).

## Dataset

Dataset: [data/r_soccer_labeled.csv](/Users/somtee/codepath_1/takemeter-soccer/data/r_soccer_labeled.csv)

Raw source file: [data/r_soccer_raw.csv](/Users/somtee/codepath_1/takemeter-soccer/data/r_soccer_raw.csv)

I collected 380 public `r/soccer` rows from old Reddit HTML on June 22, 2026, using [src/collect_old_reddit.py](/Users/somtee/codepath_1/takemeter-soccer/src/collect_old_reddit.py). Sources included the recent-comments listing and current submission listings. Reddit's unauthenticated JSON endpoint returned `HTTP 403 Blocked`, so HTML collection was used instead.

I then used [src/annotate_soccer_dataset.py](/Users/somtee/codepath_1/takemeter-soccer/src/annotate_soccer_dataset.py) for rule-assisted pre-labeling, audited samples and obvious bad buckets, tightened the rules, and exported a 240-example labeled dataset. The labels were reviewed through distribution checks and targeted inspection of boundary cases, especially comments incorrectly pulled into `sourced_report`.

| Label | Count | Share |
|---|---:|---:|
| `analysis` | 60 | 25.0% |
| `sourced_report` | 60 | 25.0% |
| `hot_take` | 43 | 17.9% |
| `reaction` | 77 | 32.1% |

No label accounts for more than 70% of the dataset.

### Difficult Labeling Decisions

| Example | Plausible labels | Final label | Decision |
|---|---|---|---|
| "Messi giving me joy even in 2026 was not something I expected. His career end is very near but he's still on an elite level" | `hot_take`, `analysis` | `hot_take` | It evaluates Messi's level but does not give concrete evidence beyond broad opinion. |
| "[Sofascore] ALMOST PERFECT: Pau Cubarsi's passing stats..." | `analysis`, `sourced_report` | `analysis` | It contains a source tag, but the meaningful content is a stat-based performance argument. |
| "A larger World Cup had some worrying the competition would suffer. It hasn't" | `sourced_report`, `hot_take` | `sourced_report` | It appeared as a headline-style submission, so I treated it as a public report/update rather than a user argument. |

## Fine-Tuning Pipeline

Base model: `distilbert-base-uncased`.

Training platform: local HuggingFace/PyTorch pipeline using the reference project virtualenv. The trained model is saved at [models/distilbert-soccer-takemeter](/Users/somtee/codepath_1/takemeter-soccer/models/distilbert-soccer-takemeter).

Training split:

| Split | Count |
|---|---:|
| Train | 168 |
| Validation | 36 |
| Test | 36 |

Hyperparameter decision: I used 3 epochs, batch size 8, learning rate `2e-5`, and max length 192. Three epochs were enough for validation accuracy to rise from 0.611 to 0.833 without extending training on a small dataset; batch size 8 was stable on the local MPS device.

Training history:

| Epoch | Train loss | Validation accuracy |
|---:|---:|---:|
| 1 | 1.3045 | 0.611 |
| 2 | 1.0149 | 0.694 |
| 3 | 0.6357 | 0.833 |

## Baseline

The intended zero-shot baseline prompt for Groq `llama-3.3-70b-versatile` is:

```text
You are classifying r/soccer posts/comments into exactly one label.

Labels:
- analysis: a reasoned soccer argument using specific evidence, tactical observation, statistical comparison, historical context, or causal explanation.
- sourced_report: a factual soccer update, transfer claim, lineup, injury, quote, result, or news item that relies on an identifiable source, journalist, official statement, outlet, or public report format.
- hot_take: a bold evaluative soccer claim without enough specific support to count as analysis.
- reaction: an immediate emotional response, joke, meme, celebration, frustration, disbelief, or short live-match reaction.

Return only one label name: analysis, sourced_report, hot_take, or reaction.

Text: {text}
```

The baseline metrics below were produced by running Groq `llama-3.3-70b-versatile` on the same 36-example test set used for the fine-tuned model. To reproduce the baseline, export a Groq key and run:

```bash
export GROQ_API_KEY="your_key_here"
../takemeter-reference/.venv/bin/python src/update_groq_baseline.py
```

## Evaluation Report

Generated artifacts:

- [reports/evaluation_results.json](/Users/somtee/codepath_1/takemeter-soccer/reports/evaluation_results.json)
- [reports/test_predictions.csv](/Users/somtee/codepath_1/takemeter-soccer/reports/test_predictions.csv)
- [reports/confusion_matrix.png](/Users/somtee/codepath_1/takemeter-soccer/reports/confusion_matrix.png)
- Optional Colab runner: [notebooks/takemeter_r_soccer_colab.ipynb](/Users/somtee/codepath_1/takemeter-soccer/notebooks/takemeter_r_soccer_colab.ipynb)

### Overall Metrics

| Model | Accuracy |
|---|---:|
| Groq zero-shot baseline | 0.444 |
| Fine-tuned DistilBERT | 0.750 |

### Per-Class Metrics

Baseline:

| Label | Precision | Recall | F1 |
|---|---:|---:|---:|
| `analysis` | 1.000 | 0.222 | 0.364 |
| `sourced_report` | 0.667 | 0.222 | 0.333 |
| `hot_take` | 0.333 | 0.143 | 0.200 |
| `reaction` | 0.393 | 1.000 | 0.564 |

Fine-tuned DistilBERT:

| Label | Precision | Recall | F1 |
|---|---:|---:|---:|
| `analysis` | 0.636 | 0.778 | 0.700 |
| `sourced_report` | 0.889 | 0.889 | 0.889 |
| `hot_take` | 0.500 | 0.143 | 0.222 |
| `reaction` | 0.786 | 1.000 | 0.880 |

### Confusion Matrix

Rows are true labels. Columns are fine-tuned predictions.

| True \ Predicted | `analysis` | `sourced_report` | `hot_take` | `reaction` |
|---|---:|---:|---:|---:|
| `analysis` | 7 | 1 | 0 | 1 |
| `sourced_report` | 0 | 8 | 1 | 0 |
| `hot_take` | 4 | 0 | 1 | 2 |
| `reaction` | 0 | 0 | 0 | 11 |

### Wrong Predictions

| Text | True label | Predicted | Analysis |
|---|---|---|---|
| "Messi giving me joy even in 2026 was not something I expected. His career end is very near but he's still on an elite level" | `hot_take` | `analysis` | The model treated length and player-evaluation language as reasoned analysis, but the comment is mostly unsupported praise. |
| "A larger World Cup had some worrying the competition would suffer. It hasn't" | `sourced_report` | `hot_take` | The headline has an argumentative shape, so the model ignored the submission/report context that made it `sourced_report`. |
| "[Sofascore] ALMOST PERFECT: Pau Cubarsi's passing stats..." | `analysis` | `sourced_report` | The source tag and headline format dominated the decision, even though the stats support a performance claim. |
| "Iraq has been through enough the last 50 years ... just dont embarrass the arabs that bad im begging." | `hot_take` | `reaction` | The emotional wording made it look like a live reaction, but the label intended to capture the broader evaluative claim. |

### Sample Classifications

| Text | Predicted label | Confidence | Comment |
|---|---|---:|---|
| "The Hotspot \| Aramco's petrodollar backing of World Cup leaves stain of sportswashing" | `sourced_report` | 0.477 | Correct; it reads like a public headline/report rather than a user argument. |
| "They cooperated on some betting-related prosecutions..." | `analysis` | 0.583 | Correct; the comment gives causal and institutional context. |
| "French anthem continues to be a banger lol" | `reaction` | 0.863 | Correct; it is short, immediate, and affective. |
| "I'm here for Mbappe stat padding. I'm hoping" | `reaction` | 0.790 | Correct; it is a live-match wish/joke, not an argument. |
| "This manager is a complete fraud and got carried by one lucky cup run." | `hot_take` | 0.408 | Correct but low confidence; `hot_take` was the weakest class. |

## What The Model Learned

The fine-tuned model learned `reaction` and `sourced_report` best. It caught short emotional comments reliably, and it learned that headline-like submission text often belongs to `sourced_report`.

The biggest failure pattern is `hot_take` collapsing into `analysis`: 4 of 7 true `hot_take` test examples were predicted as `analysis`. The model appears to use length, player names, and evaluative soccer vocabulary as proxies for analysis, even when the comment lacks evidence. This reveals a gap between the intended boundary, "supported argument vs. unsupported assertion," and the learned boundary, "longer soccer opinion vs. short reaction." Fixing this would require more `hot_take` examples, especially longer unsupported comments that look superficially analytical.

## Stretch: Confidence Calibration

The model's confidence scores were directionally meaningful:

| Confidence range | Count | Accuracy | Average confidence |
|---|---:|---:|---:|
| 0.00-0.45 | 4 | 0.000 | 0.389 |
| 0.45-0.60 | 11 | 0.636 | 0.515 |
| 0.60-0.80 | 12 | 0.917 | 0.688 |
| 0.80-1.01 | 9 | 1.000 | 0.840 |

Higher-confidence predictions were much more accurate, although the lowest-confidence bin was too small to treat as a precise calibration estimate.

## Stretch: Error Pattern Analysis

The systematic error pattern is `hot_take` vs. `analysis`. The model rarely predicts `hot_take`, producing recall of only 0.143 for that class. It handles obvious insult cues such as "fraud," but it misses softer unsupported claims about legacy, quality, or expected match outcomes.

## Stretch: Deployed Interface

A Gradio interface is implemented in [app.py](/Users/somtee/codepath_1/takemeter-soccer/app.py). It accepts a new `r/soccer` post/comment and displays predicted label, confidence, and per-label probabilities.

Run it with:

```bash
../takemeter-reference/.venv/bin/python app.py
```

Verified locally on `http://127.0.0.1:51829`: the interface classified the default text as `sourced_report` with confidence `0.411` and displayed all four class probabilities.

## Demo Source

The interface source and sample classifications above show 3-5 posts being classified with label and confidence visible. A demo video can narrate:

- Correct example: "French anthem continues to be a banger lol" -> `reaction` at 0.863 because it is short, immediate, and emotional.
- Incorrect example: "A larger World Cup had some worrying the competition would suffer. It hasn't" -> predicted `hot_take` though labeled `sourced_report`; the model focused on argumentative wording and missed the headline/report context.

## Spec Reflection

The spec helped by forcing the label definitions before data collection. That made it easier to notice when `sourced_report` was being applied too loosely and tighten the annotation rules.

The implementation diverged from the original plan in one main way: Reddit JSON collection was blocked, so I used old Reddit HTML instead. I also added `src/update_groq_baseline.py` after training so the Groq baseline could be rerun with an API key without retraining DistilBERT.

## AI Usage

| Use | What I directed the AI to do | What it produced | What I changed or overrode |
|---|---|---|---|
| Label design and stress-test | Generate and refine a 4-label taxonomy for `r/soccer`, including ambiguous boundary examples. | Draft labels, decision rules, and stress-test examples. | I narrowed the labels to discourse function rather than generic quality and added explicit tie-break rules. |
| Annotation assistance | Build rule-assisted labeling scripts for the collected public Reddit rows. | Initial labels and notes for 240 examples. | I inspected bad `sourced_report` rows, found weak substring matches like "signals" -> "sign," and tightened cue matching. |
| Failure analysis | Summarize wrong predictions and identify recurring error patterns. | The `hot_take` -> `analysis` pattern and confidence-calibration table. | I verified it against the confusion matrix and specific wrong predictions before writing the reflection. |

## Reproducing

Collect data:

```bash
../takemeter-reference/.venv/bin/python src/collect_old_reddit.py --comments 220 --submissions 160 --sleep 0.2 --output data/r_soccer_raw.csv
```

Annotate:

```bash
../takemeter-reference/.venv/bin/python src/annotate_soccer_dataset.py --raw data/r_soccer_raw.csv --output data/r_soccer_labeled.csv --limit 240
```

Validate:

```bash
../takemeter-reference/.venv/bin/python src/validate_dataset.py data/r_soccer_labeled.csv
```

Train/evaluate:

```bash
../takemeter-reference/.venv/bin/python src/train_evaluate.py --epochs 3 --batch-size 8 --learning-rate 2e-5
```
