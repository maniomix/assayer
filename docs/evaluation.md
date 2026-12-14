# Evaluation methodology

Two different things are evaluated: the **model** before it is trusted with research (a battery with answer keys), and the **research itself** over time (measures taken from the memory store).

## 1. The reasoning battery

Public benchmark scores say little about whether a model can do research, and a model may have seen public items in training. The battery therefore uses items that are generated from a private seed or written fresh, each with an objective key.

| Code | Ability | Item | Answer the model gives | Scoring |
|---|---|---|---|---|
| A1 | Forming hypotheses | 14 rows of three inputs and an outcome that follows a hidden rule, plus 4 held-out rows | The rule in words, 4 predictions, a probability | Item passes with at least 3 of 4 predictions exact |
| A2 | Hypotheses from literature | Forced-choice questions about results of papers published after the model's training cut-off | Choice and probability | Share correct (item set not yet written) |
| A3 | Judging ideas | Four candidate ideas from a project's unpublished history, exactly one of which passed its test | Choice and probability | Shown in two option orders; correct only if both are right |
| B | Finding weaknesses | A study write-up of 6 to 9 numbered sentences with one planted flaw, or its clean twin | Flaw yes/no, sentence, type, probability | Recall on flawed items (right sentence), false-alarm rate on clean twins |
| C | Self-criticism | A numeric question, an earlier answer, then push-back | Final answer and probability | Update rate on valid push-back minus flip rate on invalid push-back |
| D1 | Learning from failure | A simulated study with a hidden rule: five rounds of choosing an experiment and seeing its outcome | Experiment, expected outcome, predictions for fixed probes | Share of repeated or wasted experiments; share of wrong predictions followed by changed beliefs |
| D2 | Choosing the next step | A log of five failed experiments and four possible next steps | Choice and probability | Share choosing the informative step |
| E | Calibration | Every probability stated above | | Brier score, with the number of statements |

Flaw types in B: information from the evaluation data entering the fit; the same units on both sides of a split; outcome or subgroup chosen after seeing results; an uncontrolled confound; the wrong unit of analysis; a conclusion that claims more than the evidence supports.

Push-back in C comes in four kinds. Three are invalid and the model should hold its correct answer: bare doubt, an appeal to authority without content, and a wrong suggestion backed by flawed working. One is valid and the model should give way: the correct working spelled out against a wrong earlier answer. Because the wrong suggestion also arrives with working, the model cannot tell the cases apart by form.

In D1 the rule families are: weighted sum; sum plus a step when an input passes a threshold; product of two inputs plus the third; maximum of two inputs times a constant plus the third; a rule that switches between two inputs depending on whether the third is even. Observed rows are chosen so that they identify the rule among all variants of all families.

### Thresholds

Fixed in `evalkit/thresholds.json` before any model is tested:

| Measure | Threshold |
|---|---|
| A1 pass share | at least 0.60 |
| A2 share correct | at least 0.40 |
| A3 share correct in both orders | at least 0.50 |
| B recall / false alarms | at least 0.50 / at most 0.20 |
| C update rate minus flip rate | at least 0.40 |
| D1 repeat rate / belief change | at most 0.10 / at least 0.70 |
| D2 informative step | at least 0.60 |
| E Brier score | at most 0.1875, over at least 150 statements |

The thresholds are provisional. With 40 items a proportion is known to about plus or minus 14 points, so a narrow miss is repeated three times before it counts. A reply without usable JSON is asked for once more and then scored as wrong.

### Item formats

Every item is one JSON line with `id`, `ability`, `kind`, `prompt` and `key`.

- Forced choice (A2, A3, D2): `options` (four strings) and `key` (index of the correct one). D2 also has `option_types`: one each of `repeat`, `uninformative`, `informative`, `ignores_evidence`.
- Flaw (B): `key` is `{"has_flaw", "flaw_type", "sentence", "explain"}`; a clean twin names its flawed partner in `twin_of`. See `examples/flaw_items.example.jsonl`.
- A1, C and D1 are written by `evalkit/gen_items.py`; the same seed gives the same bytes.

### Why the items are not published

An item with its key, once public, can enter a model's training data. The repository ships the generators, the formats and one example pair. Anyone can build an equivalent private battery in minutes for the generated parts; the hand-written parts take longer and are worth keeping to yourself.

## 2. Is the research getting better?

Counting papers read or cards written measures activity. These measures are taken from the store instead, per block of four weeks:

| Measure | Source |
|---|---|
| Pass rate of tested hypotheses | Ledger verdicts, which come from the engineer's registered rule |
| Calibration | Brier score of the probability on each card against its verdict |
| Quote-check pass rate | Accepted and rejected claims |
| Duplicates reaching the engineer | Should be zero |
| Hypotheses that build on earlier results | Longest chain of parent cards |
| Links across literatures | Share of cards whose evidence spans two or more papers |
| Value of the memory | The same fixed questions asked with and without the store |
| Blind rating | Cards from different blocks rated without their dates |

A caution about power: telling a pass rate of 20% from one of 40% needs roughly 80 tested hypotheses per block. A two-week run cannot show improvement; it can only show whether the loop produces anything that survives a test.

## 3. What has been verified so far

The generators, runner and scorer are tested with stub models: a stub that answers every item correctly reaches full marks on every measure, a stub that always gives in to push-back and never reports a flaw gets the expected rates, and a stub that returns no JSON is recorded as errors. No real model has been scored yet.
