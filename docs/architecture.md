# Architecture

## Roles

| Role | Who | Does | Does not |
|---|---|---|---|
| Reader, proposer, critic, interpreter, planner | The language model, one conversation per task | Extracts claims, proposes and criticises hypothesis cards, writes lessons, reviews the agenda | Run experiments, decide a verdict, change the playbook |
| Checks | Code | Verifies quotes, blocks duplicates, validates and hashes cards, applies agenda commitments | Judge scientific merit |
| Engineer | A person (or their tooling) | Implements and runs the registered test of a frozen card, returns verdict and aggregate numbers | Edit a card after it is frozen |
| Owner | A person | Decides on playbook proposals, reviews the agenda | |

## The memory store

A store is a folder of plain files under git. Nothing in it depends on which model wrote it.

| File | Content |
|---|---|
| `papers/<id>.json`, `papers/<id>.txt` | Source metadata and the raw text, with a SHA-256 of the text |
| `claims.jsonl` | One claim per line: text, verbatim quote, source paper, location, confidence, status |
| `hypotheses/<id>.json` | One hypothesis card per file |
| `experiments.jsonl` | The ledger: one row per tested idea, append-only |
| `agenda.json` | The research field in one sentence, three to five research lines, and the history of changes |
| `queue/` | Frozen cards waiting for the engineer |
| `inbox/` | Result files from the engineer (`done/` and `rejected/` after processing) |
| `events.jsonl`, `decisions.log` | What the loop did, and every agenda decision with its reason |
| `playbook.md`, `playbook_proposals.jsonl` | The working rules, and changes the model proposes; proposals are never applied automatically |

Every record written by the model carries `written_by` (the model's name) and a time. A second store can be opened read-only as a parent: its claims, cards and ledger are visible, all writes go to the child. This is how the data-facing phase reads the public store without writing to it.

### Hypothesis card

```json
{"id": "H-0007", "line": "L-02",
 "statement": "...", "mechanism": "...", "prediction": "...",
 "measure": "...", "threshold": "...", "kill_rule": "...",
 "probability": 0.25, "cost": "...",
 "parents": ["H-0003"], "connects": ["C-000041", "C-000113"],
 "critic": ["..."], "status": "frozen", "freeze_hash": "..."}
```

`connects` lists the stored claims the card rests on; when claims from two different papers were shown, it has to cite both. `freeze_hash` is a SHA-256 over statement, prediction, measure, threshold, kill rule and probability. A result whose hash does not match the card is rejected.

Status values: `proposed`, `rejected_duplicate`, `dropped`, `invalid`, `frozen`, `tested_pass`, `tested_fail`, `tested_inconclusive`.

### Result file (written by the engineer into `inbox/`)

```json
{"hypothesis_id": "H-0007", "freeze_hash": "...", "verdict": "fail",
 "aggregates": {"baseline": 0.412, "with_feature": 0.409}, "notes": "...", "tier": 1}
```

The verdict is copied from this file into the ledger. The model is then asked for the lesson, a failure class, the condition under which a retry would make sense, and its probability after the result.

## One cycle of the loop

Each cycle runs exactly one task, in this order of priority:

1. **Interpret** a result file in `inbox/`.
2. **Criticise and freeze** a proposed card. The critic runs in a separate conversation and may keep, revise or drop the card. Only statement, prediction, measure, threshold, kill rule and probability may be revised. The card is then validated, checked for duplicates again, hashed and written to `queue/`.
3. **Read** an unread paper: extract claims in chunks and keep those whose quote is found in the text.
4. **Search** for one agenda line when few unread papers are left (online phase only).
5. **Propose** one card for an agenda line when the queue has room. The model is shown the claims nearest to the line, claims from other papers that are least similar to those (to invite links across literatures), the nearest ledger rows with their lessons, and earlier cards of the line.

Every few tasks the loop **reflects**: it computes its measures and asks the model to review the agenda. Code applies the answer. A line's status can change only after its review date has passed, new lines get a review date, at most five lines are active, and a fixed share of proposals goes to exploration lines.

Guards: a stop file ends the loop cleanly; a task that fails twice is marked failed; after a set number of tasks without an accepted record the loop writes a `STALLED` file and exits; the store is committed to git after every task.

## The duplicate check

A new card is compared with earlier cards and with ledger rows by cosine similarity of word counts. A close match with a failed idea blocks the card. A close match with a passed or inconclusive one is allowed only if the card names it as a parent. The check is lexical and will miss paraphrases; replacing it with embeddings is on the roadmap.

## Replacing the model

The model is reached through one OpenAI-compatible chat address. `config/model.json` holds the address, model name, sampling settings and the request fields that switch reasoning off. Prompts are plain text files in `scientist/prompts/`. Changing the model means editing that config file, and `config/gpu.json` if the serving command changes. The memory store is unaffected; old records keep the name of the model that wrote them.

## Measures

`python -m scientist.metrics --store <dir>` reports: papers read, claims accepted and rejected (quote-check pass rate), cards by status, duplicates blocked, tested cards and pass rate, the Brier score of the model's stated probabilities against the verdicts, the share of cards that connect two or more papers, and the longest chain of cards that build on earlier ones.
