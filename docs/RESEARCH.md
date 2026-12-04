# Research results and open acceptance criteria

The project studies whether a process can preserve useful private state, learn from delayed evidence, and improve its next decisions under a fixed resource budget. The experiments below cover different tasks and gates.

## Runtime and continued learning

**GPU recovery.** A paired Qwen3.5-2B engineering run injected a process exit after a first answer became durable, after verified feedback arrived, and after a learning update was published but before settlement. The runs matched on 100 first answers, 20 releases and updates, and the private adapter, optimizer, and RNG state. This experiment covered 20 learning cycles per branch and three specified failure points.

**Neural adaptation.** The targeted table audit went from 162/384 to 194/384 with a public mapping and retrieval disabled, a paired gain of 8.33 percentage points with a 95% interval of [2.08, 15.10]. In a separate three-seed sequence experiment, masking the terminal value in an auxiliary learning input yielded 35/144 correct transfer numbers versus 42/144 with the full input. Both arms reached the 18/24 protocol threshold in zero of 60 protocols.

**Paid rules.** The latest workload uses three independent histories with 100 scheduled learning cycles, 500 first answers, and 20 protocols each. Eight strategies produced 24 sealed trajectories. The structured model tracks consistent bilinear hypotheses for arithmetic operators and updates its private state on verified receipts. The active rule and retrieval arms could buy feedback in the same legal windows under the same purchase cap.

| Metric | Active rule model | Active step retrieval |
| --- | ---: | ---: |
| Correct symbol first answers | 1,046/1,500 | 941/1,500 |
| Cross-family numeric accuracy | 141/144 | 141/144 |
| Protocols attaining 18/24 | 52/60 | 39/60 |
| Feedback-cost sum at first attainment, with censoring | 196 | 244 |
| Actual feedback purchases | 220 | 245 |

The first-answer difference is +7.00 percentage points. The censored first-attainment cost fell by 19.67%, and actual purchases fell by 10.20%. All three histories favored the rule strategy for first answers. The exact two-sided sign-flip p value is 0.25 with three independent histories. The [paired results](../research/paid-rule-study/comparisons.json) and [independent audit](../research/paid-rule-study/independent.json) provide the full scores.

## Long-horizon document duties

The v2 trial uses real generated DOCX files in a controlled two-project environment with deadlines, rule revisions, and delayed receipts. The main target is a gain of at least five percentage points in independently confirmed 128-step on-time qualified delivery over the strongest same-budget fixed or rule strategy. The lower bound of the paired 95% interval must be positive.

- In eight independent 128-step histories, the deadline-aware model delivered 200/256 obligations on time. The public queue planner delivered 229/256 and the strongest deadline rule delivered 232/256.
- In the paired consistency trial, structured records passed 2/48 cases, ordinary notes passed 4/48, and the public authority rule passed 48/48. A passing case requires correct changes in both worlds and preservation of unrelated files and valid history.
- In a matched-draft self-assessment study, own-instance Brier was 0.01767, public-difficulty Brier was 0.02289, and swapped-instance Brier was 0.01372. The v2 target requires a Brier improvement of at least 0.02 over public difficulty plus independent evidence that the signal belongs to the instance. Using own rather than public predictions improved on-time delivery by 0.39 percentage points in one study, while swapped predictions produced the same total.

The 512-step confirmation follows passage of the 128-step gates. The open-parameter phase evaluates fixed and model-selected updates under the same duties, with initial and adapted weights crossed with retrieval on and off. An old-skill retention claim requires a paired interval lower bound above minus three percentage points. These remain open acceptance criteria.
