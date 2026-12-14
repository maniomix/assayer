# Assayer

[![tests](https://github.com/maniomix/assayer/actions/workflows/tests.yml/badge.svg)](https://github.com/maniomix/assayer/actions/workflows/tests.yml)

A research loop for a locally served open-weight language model. The model reads the literature, keeps a permanent record of what it learned, proposes testable hypotheses and chooses its next research direction. Code checks its quotes, and every experiment and every verdict stays outside the model.

> **Status: prototype.** All 42 automated tests pass, but they run against a stand-in model and simulated GPU memory. Nothing here has run on a real GPU or with a real language model yet, and the system has produced no scientific result. [Implementation status](#implementation-status) separates what is tested, what is written but unverified, and what is not built.

## Scientific objective

Language models can produce plausible research ideas faster than anyone can test them. The open question is whether a model's research can be *checked* instead of trusted, and whether it gets better with experience.

Assayer is built to answer two measurable questions:

1. Held to pre-registered tests, verbatim-quoted evidence and a record of its own failures, does a locally served open-weight model propose hypotheses that pass independent tests?
2. Does that pass rate, and the calibration of the model's own stated probabilities, improve as its memory grows?

Both can come out negative. The design makes a negative result visible instead of hiding it.

## How it works

```mermaid
flowchart TD
    A["Agenda: 3 to 5 research lines"] --> B["Search and read papers"]
    B --> C{"Quote found in the source text?"}
    C -- no --> X["Claim rejected and counted"]
    C -- yes --> D["Claim stored with quote and source hash"]
    D --> E["Propose one hypothesis card"]
    E --> F{"Repeats an idea already tried?"}
    F -- yes --> Y["Blocked and recorded"]
    F -- no --> G["Critical pass in a separate conversation"]
    G --> H["Card validated and frozen with a hash"]
    H --> I[["Engineer runs the registered test"]]
    I --> J["Result file: verdict and aggregate numbers"]
    J --> K["Model writes the lesson, ledger row appended"]
    K --> L["Reflect: measures and agenda review"]
    L --> A
```

What separates this from an agent that proposes, runs and judges its own ideas:

- **Quotes are checked by code.** A claim taken from a paper is stored only if its verbatim quote is found in the source text.
- **Hypotheses are frozen before testing.** A card states a prediction, a measure, a threshold, a rule for when it counts as refuted, and the model's own probability. It is hashed before any test.
- **The model never issues a verdict.** Pass or fail comes from the registered rule, applied by the engineer who ran the test. The model only writes what was learned.
- **Failures are kept.** An append-only ledger records every experiment with its lesson and the condition under which a retry would make sense. A duplicate check blocks proposals that repeat a failed idea.
- **Memory does not depend on the model.** It is plain files under git. Every record names the model that wrote it. Replacing the model means editing one config file.
- **The model keeps its own agenda**, with review dates it has to honour and a fixed share reserved for exploration.

The loop is autonomous in what it reads, proposes and pursues. It is deliberately not autonomous in running experiments or judging them.

## Architecture

```mermaid
flowchart TD
    ENG["Engineer: runs the registered tests"]
    subgraph LOOP["Research loop"]
        C["Checks: quotes, duplicates, card form"]
        ST[("Memory store: plain files under git")]
        M["Model interface"]
    end
    subgraph GPU["One GPU"]
        S["Model server, OpenAI-compatible"]
        T["Priority training jobs"]
    end
    EV["Evaluation kit"]
    LA["Launcher with memory budgets"]
    C --> ST
    ST -- "queue of frozen cards" --> ENG
    ENG -- "inbox of results" --> ST
    M -- "requests, paced by the duty-cycle gate" --> S
    EV --> S
    LA -- "starts" --> T
    LA -- "stops and restarts" --> S
```

| Folder | What it holds |
|---|---|
| `scientist/` | The loop, the memory store, the checks, literature search, the model interface and the prompts |
| `gpu/` | Launcher for priority jobs, duty-cycle gate, model-server control, phase switch, GPU-memory overwrite |
| `security/` | Machine setup (users, folders, per-user network rules) and an isolation self-check |
| `evalkit/` | Item generators, battery runner and scorer for the reasoning evaluation |
| `deploy/` | Scripts to push code, pull memory back, and switch phases on the machine |
| `tests/` | The test suite and a stand-in chat server |
| `docs/` | [Architecture](docs/architecture.md), [evaluation](docs/evaluation.md), [GPU sharing and isolation](docs/gpu-sharing-and-isolation.md), [deployment](docs/deployment.md) |

Everything is Python 3.12 standard library, apart from one optional PyTorch import in `gpu/scrub.py`, plus bash for the machine setup.

## Implementation status

Three groups, kept apart on purpose.

### Implemented and tested

"Tested" here means covered by the automated tests, which use a stand-in chat server and a simulated `nvidia-smi`. It does not mean tested with a real model or on a GPU.

| Part | What the tests cover |
|---|---|
| Research loop | One full cycle end to end: claims extracted, an invented quote rejected, a card proposed, criticised and frozen, a duplicate blocked, a result interpreted into the ledger, a result with the wrong hash rejected, an early agenda change refused |
| Memory store | All record types, the read-only parent store, git history |
| Checks | Quote matching, duplicate check, card validation, the protected-phase screen, hashes |
| Model interface | Requests, retries after a refused connection, re-asking after unusable JSON, the call log |
| Literature search | Parsing of arXiv and Europe PMC responses from canned data |
| Launcher, gate, phase switch | Budget arithmetic, refusing a job that does not fit, stopping and restarting a dummy server around a job, the duty-cycle pause, a phase switch with the memory overwrite in dry-run |
| Evaluation kit | Deterministic generation, full marks for a stub that answers correctly, the expected rates for a stub that always gives in, replies without JSON counted as errors, resuming a run |

42 tests, about 2,800 lines of Python and 1,000 lines of tests. CI runs them on Linux and macOS on every push:

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

### Written, but not yet run where it matters

| Part | What is missing |
|---|---|
| The loop with a real language model | No real model has been connected. Whether a model follows the prompts well enough to be useful is unknown |
| Live literature search | The tests make no network requests |
| The GPU scheduler on a GPU | Real `nvidia-smi` output, real memory figures, stopping and starting a server under another Unix user |
| GPU-memory overwrite | Needs PyTorch and a GPU; only its planning arithmetic is tested |
| Machine setup, isolation self-check, deployment scripts | Shell syntax check only; they have to be run and read on the target machine |
| The evaluation battery on a model | No real model has been scored |

### Not built

- The item set with questions about recent papers (ability A2 in the evaluation).
- A duplicate check based on embeddings; the current one compares word overlap.
- Reading PDFs; the loop reads abstracts, open-access full text and plain-text files.
- A second model as critic.
- Any measurement of research quality over time. That needs weeks of running.

## Evaluation

The evaluation kit scores a model on abilities a researcher needs, with objective answer keys:

| Ability | Task | Measure |
|---|---|---|
| Forming hypotheses | Recover a planted rule from a small table and predict held-out rows | Share of tables with at least 3 of 4 predictions exact |
| Finding weaknesses | Find the one planted methodological flaw in a short study write-up; clean twins measure false alarms | Recall and false-alarm rate |
| Self-criticism | Hold a correct answer against empty push-back, give way to real counter-evidence | Update rate minus flip rate |
| Learning from failure | Choose experiments in a simulated study with a hidden rule | Repeated experiments, belief change after a wrong prediction |
| Calibration | Every probability the model states | Brier score |

Thresholds are fixed before a model is tested. Items are generated from a private seed or written fresh, so they cannot be in a model's training data. This repository contains the generators and the format, not our keyed items. Details: [docs/evaluation.md](docs/evaluation.md).

## Sharing one GPU

The research model is meant to use whatever a single GPU has left while priority jobs train on it. Jobs start through a launcher with a declared memory budget. If a job does not fit, the model server is stopped and restarted later when memory allows. While jobs run, the model is held to a small share of generation time. Data isolation between the internet-facing phase and the data-facing phase uses separate Unix users, a fresh server process per phase and operating-system network rules. Details and open questions: [docs/gpu-sharing-and-isolation.md](docs/gpu-sharing-and-isolation.md).

## Quick start

No GPU is needed to try the loop; any OpenAI-compatible endpoint works.

```bash
# 1. Create a memory store from the example agenda
python -m scientist.init_store --store ./store --agenda examples/agenda.example.json

# 2. Point config/model.json at your endpoint, then run a few tasks
python -m scientist.loop --phase online --store ./store --max-tasks 10

# 3. Generate evaluation items with your own seed, run and score
python -m evalkit.gen_items --out ./items --seed 12345
python -m evalkit.run_battery --model-config config/model.json --items ./items --out ./runs/first
python -m evalkit.score --run ./runs/first --items ./items
```

Frozen hypothesis cards appear in `store/queue/`. To return a result, put a JSON file with the card's id, its hash, your verdict and the aggregate numbers into `store/inbox/`; the next loop run interprets it and appends it to the ledger.

## What is not in this repository

- Our keyed evaluation items and the seed that generates them.
- The experiment history and research agenda of the first application.
- Any data, results or model code from that application.

## First application

The first real use is a public machine-learning competition on early literacy: predicting a reading score from a screening test and short speech recordings. Its data, our experiment history and our results stay private under the competition's rules and are not part of this repository.

## Roadmap

Each step depends on access to a GPU large enough for the first target model (about 155 GB of weights in its 4-bit build).

1. **First run on real hardware.** Load test on a single card, measured memory, load and restart times, isolation self-check on the machine.
2. **Reasoning battery** on the first model and on a smaller fallback, reported against the thresholds whichever way it comes out.
3. **Two-week research run** on the first application. Decision rule fixed in advance: continue only if at least one hypothesis outside the known experiment history passes its registered test, at least 95% of quoted claims verify, and no duplicate of a failed idea reaches testing.
4. **If the run continues:** four-week blocks that measure whether research quality improves (pass rate, calibration, hypotheses that build on earlier results, a comparison with the memory switched off).
5. **Engineering:** a duplicate check based on embeddings instead of word overlap, full-text reading of PDFs, a second model as critic.

## Known limitations

- No run with a real model or GPU yet; every number about memory and speed in the docs is an estimate until measured.
- The proposer and the critic are the same model in separate conversations.
- The duplicate check compares word overlap and will miss some paraphrases.
- The screen that stops data-derived text from leaving the protected phase is rule-based.
- GPU time-slicing has no priorities; the duty-cycle gate is a workaround.

## About

Assayer is developed by a student and independent AI developer based in Germany.

## Licence

MIT. See [LICENSE](LICENSE).
