# Continue one checkpoint under two reward conditions

This is continued training from our existing Qwen2.5-0.5B-Instruct + SFT + GRPO
adapter, not a base-model reproduction of the paper. The original adapter stays
unchanged. Each condition starts in a separate process with fresh policy and
frozen reference copies of that same adapter, a fresh optimizer and the same seed.

## Inspect before running

From the repository root, print the commands and checkpoint/data/source hashes:

```sh
PYTHONPATH=search_r1/src .venv/bin/python -m search_r1.compare_rewards \
  --output-dir search_r1/experiments/reward_comparison_seed42
```

The default is a dry run and creates no output directory. Add `--execute` to run
both conditions sequentially. Use a new directory for every run; existing output
paths are refused. Training is not automatically launched by the reward demo.

Defaults: six training steps, four rollouts per group, seed 42, three total actions
per rollout, 128 new tokens per action, temperature 1. No top-k/top-p filtering is
used for sampling; dropout is disabled during rollout and probability recomputation.
The three-action cap accommodates two searches followed by one answer; it is not
a distinct search-call cap. Existing prompt text still describes unlimited search,
so the loop's bounded budget is an explicit local adaptation.

## What changes between conditions

- `outcome`: normalized exact match against accepted final-answer aliases.
- `outcome_format`: `(1 - 0.2) * correctness + 0.2 * format_valid`.

Only the reward mode and output path differ. The retrieval bonus is disabled.
The local strict format validator checks structured span ownership and alternating
think/action/observation turns. It is not an exact Appendix C implementation and
cannot evaluate reasoning quality. Retrieved observations remain masked out of
policy and KL targets in both conditions.

`train_grpo.py` now exposes `--adapter`, `--reward-mode`, `--format-weight`,
`--train-data`, `--eval-data` and required `--output-dir`. Relative paths for its
arguments resolve under `search_r1/`; the comparison launcher passes absolute paths.
It reloads the tokenizer saved alongside the starting adapter. Model base defaults
to the original Qwen model; the upstream base revision is not pinned by the legacy
adapter metadata. Adapter/tokenizer hashes detect local checkpoint changes.

## Fresh evaluation and outputs

Six new synthetic worlds supply training questions; four other worlds supply
held-out evaluation questions. Evaluation worlds are excluded from updates and
from the historical warm-start recipe. The loader rejects shared example IDs,
questions and corpus worlds across train/eval, and legacy training-exposed eval
questions. These checks do not prove absence of arbitrary paraphrase contamination.
The data shares a question template intentionally: this tests entity generalization,
not generalization to new reasoning patterns.

Each condition evaluates the starting checkpoint and final adapter greedily on
exactly the same evaluation set. It saves:

- `rollouts.jsonl`: full training traces, reward, correctness and format diagnostics.
- `train_meta.json`: config, input hashes, update/tie history, initial/final evaluation
  with full traces, accuracy, valid-format rate, searches and termination failures.
- `adapter/`: the resulting LoRA adapter and tokenizer.

The parent directory contains `plan.json` and, after both runs complete,
`comparison.json`. Tied-reward groups skip updates and are recorded. Six steps
means six sampled groups, not necessarily six optimizer updates. The reported
budget is matched attempted training, not matched successful updates.

Four evaluation questions give coarse feasibility results, not statistically
credible evidence of a paper finding. Repeat with several seeds and larger,
reviewed data before interpreting improvements. Existing three "holdout" questions
remain training-exposed legacy artifacts and are not used by these new runs.

## Observed run: `reward_comparison_seed42` (2026-12-18)

Both conditions started from `experiments/grpo/adapter` (`seed=42`, `steps=6`,
`group_size=4`, `max_actions=3`, `format_weight=0.2`).

| Condition | Non-tied updates | Eval accuracy (init → final) | Format valid (init → final) | Mean searches (init → final) | Budget-exhausted rate (init → final) |
| --- | --- | --- | --- | --- | --- |
| `outcome` | 4 / 6 | 0.75 → 0.50 | 0.75 → 0.50 | 2.25 → 2.50 | 0.25 → 0.50 |
| `outcome_format` | 6 / 6 | 0.75 → 0.50 | 0.75 → 0.50 | 2.25 → 2.50 | 0.25 → 0.50 |

Takeaways:

- **What `outcome_format` caught:** in step 2 `g2`, the policy got the right answer (`Soren`) after attempting to emit its own `<information>` tag and skipping `<think>` on the final turn — `outcome_format` scored it `0.8` rather than `1.0`.
- **Why eval did not improve:** the starting checkpoint already knew the protocol via SFT (`0.75` initial valid rate). Both conditions regressed on `reward_eval_0` the same way: after retrieving `Cavren`, the model issued a redundant third search (`<search>Cavren</search>`) and hit `max_actions=3` (`budget_exhausted`).
- **Rule of thumb:** unconditional `+0.2` format reward is cold-start scaffolding for base models that cannot yet emit valid tags; once protocol syntax is learned, it risks rewarding tidy early guesses on all-wrong groups and cannot fix over-searching.

## Observed run: `outcome_dr_grpo` (2026-12-19)

Same starting adapter, seed, data, steps, group size and `max_actions=3` as the
`outcome` run above; only the loss changes (`--loss-mode dr_grpo`):

- advantages are `r - mean(r)`, without dividing by the group std;
- the policy loss is `sum(per-token terms) / norm_len` with a fixed
  `norm_len = max_actions * max_new_tokens = 384`, instead of a per-sequence mean.

```bash
PYTHONPATH=src python -m search_r1.train_grpo \
  --adapter experiments/grpo/adapter --steps 6 --group-size 4 --max-actions 3 \
  --seed 42 --reward-mode outcome --loss-mode dr_grpo \
  --output-dir experiments/reward_comparison_seed42/outcome_dr_grpo
```

| Condition | Non-tied updates | Eval accuracy (init → final) | Correct train rollouts | Mean words, wrong rollouts | Mean words, right rollouts |
| --- | --- | --- | --- | --- | --- |
| `outcome` (GRPO) | 4 / 6 | 0.75 → 0.50 | 6 / 24 | 77 | 79 |
| `outcome_dr_grpo` | 4 / 6 | 0.75 → 0.50 | 7 / 24 | 91 | 79 |

Takeaways:

- **Sanity check passed:** step 1 is sampled before any update, and both runs
  drew rewards `[1, 1, 0, 1]`. The advantages differ only as intended:
  `[+0.58, +0.58, -1.73, +0.58]` under GRPO vs `[+0.25, +0.25, -0.75, +0.25]`
  under Dr. GRPO.
- **No measurable effect:** identical eval accuracy and update count. Wrong
  rollouts got longer, not shorter, but the runs sample different rollouts from
  step 2 onward and four small updates (`lr=5e-6`) cannot plausibly move
  generation length, so this is noise.
- **Why this setup is a weak test of Dr. GRPO:** the length bias matters when
  wrong answers vary a lot in length. Here most wrong rollouts are budget
  exhaustion (three searches), so they are similar in length. A fair test needs
  more steps, more eval questions, several seeds, and ideally a model whose
  wrong answers differ in length.
- **What is verified:** the mechanism itself, by unit tests in
  `tests/test_grpo.py` (per-token gradient ignores length; advantages keep
  reward magnitude).

## Toy check: when does the length fix matter? (2026-12-19)

`scripts/dr_grpo_toy.py` replaces the model with a tiny policy that, after `s`
searches, either searches again (40 tokens) or answers (10 tokens). Answering
after two or more searches is right with probability 0.9, an earlier guess with
0.1, and searching on the last turn exhausts the budget. Only the first token of
each turn is a decision; the rest is gradient-free filler that still counts in
the length. Training uses the real `group_advantages` and `clipped_surrogate`.
30 seeds, groups of 8, 300 steps; final numbers are the last-20-step average.

```bash
PYTHONPATH=src python scripts/dr_grpo_toy.py                     # 5 turns
PYTHONPATH=src python scripts/dr_grpo_toy.py --max-actions 3 \
  --out experiments/dr_grpo_toy_3turns                           # 3 turns
```

| Turns | Mode | Accuracy | Ran out of turns | Searches | Tokens |
| --- | --- | --- | --- | --- | --- |
| 5 | GRPO | 0.88 | 0.00 | 2.13 | 95 |
| 5 | Dr. GRPO | 0.89 | 0.00 | 2.31 | 102 |
| 3 | GRPO | 0.88 | 0.01 | 1.99 | 89 |
| 3 | Dr. GRPO | 0.88 | 0.00 | 1.98 | 89 |

Charts: `experiments/dr_grpo_toy/curves.png`, `experiments/dr_grpo_toy_3turns/curves.png`.

Takeaways:

- **The prediction failed.** Expected: GRPO tolerates over-searching because long
  wrong rollouts are punished less per token. Observed: same accuracy, and with
  5 turns GRPO searches *less* than Dr. GRPO.
- **Why:** GRPO's length bias has two sides. Long wrong answers get less blame per
  token, but short right answers also get more credit per token. Here wrong
  answers are mostly short early guesses, while right answers come in 2-search
  and 3-search versions that the reward treats equally; GRPO's per-token credit
  favours the shorter one, acting as an implicit "don't waste searches" penalty.
  Dr. GRPO is neutral about length when the reward is, so it drifts to ~2.3 searches.
- **With 3 turns there is no room to differ:** the last turn is answer-or-exhaust,
  and both modes learn it identically.
- **Rule of thumb:** Dr. GRPO makes training unbiased about length rather than
  better. GRPO's bias hurts when wrong answers are long and length can grow
  freely (e.g. padded reasoning); in a budget-capped search agent it can even
  help slightly. This toy has binary rewards, so it does not exercise the
  std-scaling half of Dr. GRPO.


## Observed run: `outcome_dynamic` (2026-12-19)

Dynamic sampling (DAPO), adapted to one question per step: when a group of four
attempts all score the same, redraw a fresh group for the same question, up to
`--max-resamples 3` extra times. Everything else matches the `outcome` run
(same adapter, seed 42, 6 steps, group size 4, `max_actions=3`, GRPO loss).

```bash
PYTHONPATH=src python -m search_r1.train_grpo \
  --adapter experiments/grpo/adapter --steps 6 --group-size 4 --max-actions 3 \
  --seed 42 --reward-mode outcome --max-resamples 3 \
  --output-dir experiments/reward_comparison_seed42/outcome_dynamic
```

| Condition | Non-tied updates | Groups drawn (draws per step) | Rollouts per update | Eval accuracy (init → final) | Format valid (init → final) | Budget-exhausted rate (init → final) |
| --- | --- | --- | --- | --- | --- | --- |
| `outcome` | 4 / 6 | 6 (1,1,1,1,1,1) | 6.0 | 0.75 → 0.50 | 0.75 → 0.50 | 0.25 → 0.50 |
| `outcome_dynamic` | 6 / 6 | 11 (1,2,1,4,1,2) | 7.3 | 0.75 → 0.50 | 0.75 → 0.75 | 0.25 → 0.25 |

Takeaways:

- **Sanity check passed:** step 1 drew the same rewards `[1, 1, 0, 1]` as the
  `outcome` run, since only ties trigger the new behaviour.
- **Ties that redraws fixed:** steps 2 and 6 tied on the first draw (`[0,0,0,0]`)
  and the second draw gave `[1,0,1,0]`. Both were skipped steps in the baseline.
  Step 4 needed four draws, a question the model rarely gets right: 16 rollouts
  for one update. This is the cost option A pays on hard questions.
- **Cost:** 44 rollouts instead of 24 (1.8x) for 6 updates instead of 4, i.e.
  7.3 rollouts per update instead of 6.0. The cheap ties were cheap; the hard
  one was not.
- **Eval:** accuracy is unchanged at 0.50, but this run kept format validity at
  0.75 and did not regress on budget exhaustion (0.25), unlike the baseline
  (0.50). Do not read much into it: four eval questions is one question of
  difference, and the run has two more updates than the baseline, so it is not
  matched on update count.
- **Open question:** option B (move on to a different question instead of
  redrawing the same one) would have avoided the step-4 cost; compare once there
  is a second hard question to test it on.
