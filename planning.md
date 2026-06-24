# TakeMeter Planning: r/soccer Discourse Quality

## Project Focus

I chose `r/soccer`, a large public Reddit community where users discuss match events, tactics, transfer rumors, refereeing, player form, club politics, and breaking news. It is a good fit for TakeMeter because the same topic can produce very different kinds of discourse: a detailed tactical explanation, a sourced news update, a sweeping unsupported claim, or a live-match emotional reaction.

The distinction matters in this community because regular users often evaluate comments by whether they add context, cite trustworthy reporting, or simply vent in the moment. A classifier for these discourse types could help analyze thread quality, compare match-thread vs. discussion-thread behavior, or surface posts that are more useful than pure noise.

## Label Taxonomy

Each example must receive exactly one label.

### `analysis`

A post or comment that makes a reasoned soccer argument using specific evidence, tactical observation, statistical comparison, historical context, or causal explanation.

Clear examples:

- "Arsenal's press worked because Odegaard kept jumping onto the six while Rice screened the lane into midfield, so United had to keep playing long."
- "Calling him finished ignores the role change; his shot volume dropped after the manager moved him wider, but his chance creation went up."

Boundary note: a comment can be opinionated and still be `analysis` if the support would still make sense after removing the emotional phrasing.

### `sourced_report`

A post or comment that mainly reports a factual soccer update, transfer claim, lineup, injury, quote, or result while leaning on an identifiable source, link, journalist, official club statement, or broadcast information.

Clear examples:

- "Romano says Chelsea have opened talks with the player's agents, but no formal bid has been submitted yet."
- "Official: Spain name their final squad for the Euros. Cubarsi and Llorente are the notable omissions."

Boundary note: if the user uses a report as evidence inside their own argument, label the example `analysis` instead. If the user only reacts to the report, label the reaction rather than the source.

### `hot_take`

A post or comment that makes a bold evaluative soccer claim about a player, club, manager, fanbase, league, referee, or trend without enough specific support to count as analysis.

Clear examples:

- "This manager is a complete fraud and got carried by one lucky cup run."
- "La Liga is miles clear of the Premier League technically and it is not close."

Boundary note: a hot take may be correct or interesting. The label is about unsupported assertion, not whether I agree with it.

### `reaction`

A post or comment that mainly expresses an immediate emotional response, joke, meme, celebration, frustration, disbelief, or short live-match reaction without a broader argument.

Clear examples:

- "WHAT A SAVE."
- "I cannot believe he skied that lmao."

Boundary note: if the comment turns the emotion into a broader unsupported claim, label it `hot_take`. If it stays tied to the immediate moment, label it `reaction`.

## Decision Rules

1. If the text mainly reports an update and points to a source, use `sourced_report`.
2. If the text makes a supported argument or explanation, use `analysis`.
3. If the text makes a broad evaluative claim without support, use `hot_take`.
4. If the text is mostly a short emotional response, joke, meme, or live event reaction, use `reaction`.

When two labels seem plausible, prioritize the label that describes the text's function in the thread. For example, a comment under a transfer post that says "Tier 1 source, this is probably happening" is `sourced_report`; a comment saying "terrible signing, their recruitment is clueless" is `hot_take`; a comment explaining wage structure and squad fit is `analysis`.

## Hard Edge Cases

### Evidence wrapped in inflammatory language

Ambiguous example: "Ten Hag is a fraud; United's midfield has been wide open for two years and every away game follows the same pattern."

Could be `hot_take` because "fraud" is inflammatory, but it also gives a recurring tactical reason. Decision: label as `analysis` if the specific explanation is the center of the comment. Label as `hot_take` if the evidence is only decorative or vague.

### Source plus opinion

Ambiguous example: "Ornstein reporting personal terms are agreed. Great move, he is exactly the profile they need."

Could be `sourced_report` because it references a trusted reporter, or `analysis`/`hot_take` because it adds an evaluation. Decision: label based on the main purpose. If most of the text reports the update, use `sourced_report`. If most of the text argues why the fit works, use `analysis`. If it only says "great move" without support, keep `sourced_report` because the factual update is doing the work.

### Live-match frustration that becomes a broad claim

Ambiguous example: "This ref has lost control. Every big match turns into this because VAR is useless."

Could be `reaction` because it is tied to a live event, or `hot_take` because it generalizes about VAR. Decision: label as `reaction` when the comment is mostly about the immediate event; label as `hot_take` when it makes a broader unsupported claim about a person, team, league, or system.

### Joke with an implied take

Ambiguous example: "Spurs defending set pieces like they have never met each other before."

Could be `reaction` because it is a joke, or `hot_take` because it criticizes the team. Decision: label as `reaction` if the joke is short and event-bound. Label as `hot_take` only if the comment becomes a broader claim about the team's quality or coaching.

## Data Collection Plan

I will collect at least 200 public `r/soccer` examples from visible posts and comments. The target distribution is roughly balanced:

- `analysis`: 50-60 examples
- `sourced_report`: 45-55 examples
- `hot_take`: 45-55 examples
- `reaction`: 45-55 examples

Planned sources inside `r/soccer`:

- Match threads and post-match threads for `reaction`, `hot_take`, and some tactical `analysis`.
- Daily discussion threads for `hot_take` and reflective `analysis`.
- Transfer/news posts for `sourced_report` and source-based discussion.
- Serious discussion or tactics-heavy posts for additional `analysis`.

If a label is underrepresented after 200 examples, I will collect from thread types where that label naturally appears instead of stretching definitions. For example, if `analysis` is low, I will sample post-match tactical discussions and longer comments; if `sourced_report` is low, I will sample official/transfer/news posts.

All collected examples will go into one CSV at `data/r_soccer_labeled.csv` with at least these columns:

- `text`
- `label`
- `notes`
- `source_url`
- `thread_type`

The Colab notebook will handle the 70% / 15% / 15% train/validation/test split.

## Annotation Process

I will read each example manually and assign exactly one label using the decision rules above. I may use an LLM to pre-label batches, but only as a speed aid; every label must be reviewed and corrected by me before it enters the final CSV. Any examples that give me pause will get a short note in the `notes` column so I can discuss them in the README.

I will watch label balance during annotation. No single label should exceed 70% of the dataset, and the target is at least 20% per label.

## Evaluation Metrics

I will report overall accuracy because the task uses mutually exclusive labels and each test example has exactly one correct answer. Accuracy alone is not enough because a model could perform well overall while failing one important class, especially if the dataset becomes imbalanced.

I will also report per-class precision, recall, and F1. Per-class F1 is the most useful single metric here because the cost of confusion differs by label: if the model mistakes `analysis` for `hot_take`, it is missing the exact discourse-quality distinction the project is trying to measure. I will include a confusion matrix to see which label boundaries fail most often.

## Definition of Success

For this classifier to be genuinely useful as a lightweight community analysis tool, I would want:

- Fine-tuned model accuracy of at least 0.70 on the test set.
- Per-class F1 of at least 0.60 for every label.
- Fine-tuned accuracy at least 0.08 higher than the zero-shot Groq baseline, or a clear explanation of why the baseline remains stronger.

"Good enough" for a real deployment would not mean automated moderation. It would mean the model can summarize discourse patterns across many comments while still requiring human review for individual judgments.

## AI Tool Plan

### Label Stress-Testing

I will give an AI tool the four label definitions and ask it to generate 5-10 borderline `r/soccer` examples, especially source-plus-opinion, tactical criticism with insults, and live-match reactions that generalize into broad claims. If I cannot classify those examples cleanly, I will tighten the definitions before labeling the dataset.

### Annotation Assistance

I may ask an LLM to pre-label batches of unlabeled examples using the label definitions above. If I do, I will add a note in the README explaining the workflow and will disclose that each pre-label was manually reviewed. I will not accept model labels without reading the example myself.

### Failure Analysis

After fine-tuning, I will collect the fine-tuned model's wrong predictions and ask an AI tool to identify possible error patterns, such as sarcasm, short posts, source mentions, or `analysis` vs. `hot_take` confusion. I will verify any suggested pattern by rereading the misclassified examples before including it in the README.

## Label Stress-Test Results

Before collecting the full dataset, I tested the taxonomy against borderline example-style `r/soccer` comments. These are not dataset rows; they are boundary checks for the definitions.

| Stress-test example | Plausible labels | Decision | Reason |
|---|---|---|---|
| "Romano says the deal is close, but this still feels like agent noise to me." | `sourced_report`, `hot_take` | `sourced_report` | The source-based update is the main function; the skepticism is brief. |
| "Pep gets called a genius for spending 100m on fullbacks every summer." | `hot_take`, `reaction` | `hot_take` | It is a broad evaluative claim, not only a live-event reaction. |
| "Liverpool are leaving Trent isolated because the right winger is pressing inside and nobody is covering the channel." | `analysis`, `hot_take` | `analysis` | It gives a concrete tactical cause. |
| "Never a pen, game is gone." | `reaction`, `hot_take` | `reaction` | It is short and tied to an immediate refereeing decision. |
| "Official: Inter announce Barella has extended until 2029." | `sourced_report`, `reaction` | `sourced_report` | It reports a factual club update. |
| "This league is rigged, same clubs get every decision." | `hot_take`, `reaction` | `hot_take` | It generalizes beyond the immediate incident without support. |
| "He scored, but his first touch killed three counters before that." | `analysis`, `hot_take` | `analysis` | It makes a specific performance observation rather than a bare claim. |
| "LMAO Chelsea." | `reaction`, `hot_take` | `reaction` | It is a joke/emotional response with no developed claim. |

## Stretch Feature Notes

I added three stretch targets after the core plan:

- Confidence calibration: bucket fine-tuned test predictions by confidence and compare average confidence to accuracy.
- Error pattern analysis: use the confusion matrix and wrong-prediction list to identify a recurring label-boundary failure.
- Deployed interface: build a Gradio app that loads the saved model and returns label, confidence, and per-label probabilities for new text.
