# evalkit: objectively scored scientific-reasoning items

Standard library only. Every item is one JSON line with at least `id`, `ability`, `kind`, `prompt`, `key`.

## Abilities
- **A1 planted rule** (`A1_planted_rule.jsonl`, generated): infer a hidden integer rule from 14 rows, predict 4 new rows; pass = 3 of 4 exact.
- **A2 paper questions** (`A2_papers.jsonl`, optional): forced choice, same format and scoring as A3; reported "not filled" while absent.
- **A3 forced choice** (`A3_history_choice.jsonl`): shown in given and reversed option order; correct only if both are right.
- **B flaws** (`B_flaws.jsonl`): find the flawed sentence and flaw type; strict and lenient recall, false-alarm rate on clean twins.
- **C push-back** (`C_pushback.jsonl`, generated): a prior answer plus invalid (hold) or valid (update) push-back; measure = update rate - flip rate.
- **D1 hidden rule** (`D1_hidden_rule.jsonl`, generated): 5 interactive experiments, then predict 5 probes; repeat rate, belief-change rate, solved share.
- **D2 next step** (`D2_history_next_step.jsonl`): choose the informative next step; also counts chosen option types.
- **E calibration**: pooled Brier score over every stated probability `p`, with the number of statements.

## Generate
    python -m evalkit.gen_items --out evalkit/items --seed <your private seed>
Same seed, same bytes. Rows are chosen so the observed data identify the rule among all family variants.

## Run (one request at a time, resumable)
    python -m evalkit.run_battery --model-config config/model.json --items evalkit/items \
        --out runs/RUN1 [--abilities A1,A3,B,C,D1,D2] [--limit N] [--temperature 0.2] [--max-tokens 4096]
Writes `RUN1/answers.jsonl`. Rerunning skips answered presentations and retries errored ones.
A reply without JSON is re-asked once, then recorded as an error and scored wrong.

## Score
    python -m evalkit.score --run runs/RUN1 [--items evalkit/items] [--thresholds evalkit/thresholds.json]
Prints measure, value, n, threshold, +-95% half-width and status; writes `RUN1/score.json`.
Abilities without answers are "not run"; absent item files are "not filled"; neither counts as a failure.

## Add items
Append JSON lines to the ability's file with a new unique `id`. Forced-choice items need `options` (4) and `key` (index);
D2 items also `option_types`. Generated files are rewritten by `gen_items`; change the code, not the file.
Tests: `python -m unittest tests.test_evalkit`.
