# Search-R1 learning lab

A small, understandable reimplementation of the ideas in
[Search-R1](https://arxiv.org/abs/2503.09516), built to study post-training: how an
agent that searches before it answers is trained with reinforcement learning, what
the reward really measures, and which published fixes help in a tiny setting.

Everything here is a learning project. It trains a 0.5B model for minutes on a
laptop, on a synthetic world of a few documents. **It does not reproduce the
paper's benchmark results**, and none of the saved runs is evidence that one method
beats another (see [What the results can and cannot show](#what-the-results-can-and-cannot-show)).

## What it does

A policy (Qwen2.5-0.5B-Instruct with a LoRA adapter) answers multi-hop questions
about invented facts, such as *"What city is the inventor of the Luma compass
from?"*. It can write `<search>query</search>`, read the engine's
`<information>` reply, search again, and finally write `<answer>...</answer>`.
The names are invented so memory cannot answer the question.

```text
 prompt ──> model writes ──> environment replies ──> model writes ──> ... ──> answer
              (policy)         (search engine)          (policy)

 reward:   did the final answer match the gold answer?        -> reward.py
 masking:  which tokens did the model write (train) vs the    -> ownership.py
           engine write (never train)?
 learning: compare attempts to the same question as a group   -> grpo.py
           and push the model toward the better ones
```

## What has been built

| Stage | What it is | Where |
| --- | --- | --- |
| 1. Environment | Immutable corpus, deterministic lexical retrieval, bounded rollout loop (search / answer / malformed / empty result / budget exhausted) | `corpus.py`, `index.py`, `retrieve.py`, `protocol.py`, `rollout.py` |
| 2. Provenance | Every span of a trajectory is labelled `prompt`, `policy` or `environment` | `trajectory.py` |
| 3. Masking | Spans become tokens with owners; only policy tokens enter the loss (a position trains only when the *next* token is the model's) | `ownership.py` |
| 4. Reward | Exact match on the last `<answer>`, plus an optional format-validity bonus | `reward.py`, `eval_set.py` |
| 5. Warm start | Short LoRA SFT on scripted traces so the model emits the protocol tags | `sft_data.py`, `train_sft.py` |
| 6. GRPO | Clipped group-relative policy optimisation on interleaved rollouts, with a KL penalty to a frozen reference | `grpo.py`, `train_grpo.py` |
| 7. Variants | Dr. GRPO loss (`--loss-mode dr_grpo`), dynamic sampling of tied groups (`--max-resamples`), format reward (`--reward-mode outcome_format`) | `grpo.py`, `train_grpo.py` |
| 8. Comparison | Matched runs from one saved adapter, same seed and data | `compare_rewards.py`, `docs/matched_reward_runs.md` |
| 9. Toy check | A simulated search agent that isolates the Dr. GRPO length effect | `scripts/dr_grpo_toy.py` |

## Folder structure

```text
search_r1/
  src/search_r1/
    corpus.py            immutable document store (the synthetic world)
    index.py             inverted index over a corpus
    retrieve.py          deterministic lexical retrieval (exact word match, no stemming)
    protocol.py          tag format, prompt, query/answer extraction, rendering hits
    trajectory.py        Span / Trajectory with an owner on every span
    policy.py            Policy interface (scripted and model policies share it)
    scripted_policy.py   scripted policy for the Luma world (no model needed)
    rollout.py           bounded loop: policy action <-> environment observation
    ownership.py         spans -> tokens with ownership; masked loss helpers
    reward.py            exact-match outcome reward, format validity, reward conditions
    eval_set.py          frozen eval examples; gold kept out of the prompt
    experiment.py        shared run contracts: splits, hashes, evaluation
    model_policy.py      HuggingFace causal-LM policy with stop strings
    sft_data.py          ownership-masked SFT examples from scripted rollouts
    train_sft.py         LoRA SFT warm start
    grpo.py              advantages, clipped surrogate (GRPO / Dr. GRPO), KL, tie check
    train_grpo.py        the GRPO training loop and its flags
    compare_rewards.py   plan / run matched reward conditions from one adapter
    preflight.py         CPU-only foundation check of retrieval and scripted traces
  scripts/
    dr_grpo_toy.py           toy agent for the Dr. GRPO length effect
    inspect_scripted_rollout.py, run_model_rollout.py   look at one rollout
    visualize_token_mask.py, export_mask_snapshot.py    masking reports
    plot_training_curves.py                             SFT / GRPO curves
  tests/                 70 tests: protocol, retrieval, masking, reward, GRPO maths, SFT data
  data/                  small JSONL fixtures: Luma world, reward train/eval sets, holdout
  experiments/           run outputs: configs, metrics, rollouts, plots (see below)
  docs/
    mind_map.md                    how the pieces connect
    roadmap.md                     milestone plan (written early; partly out of date)
    worked_trajectory.md           one trajectory worked by hand
    empirical_study.md             plan for the reward-design follow-up paper
    matched_reward_runs.md         the matched runs, results and takeaways
    domain_search_experiments.md   proposed fintech / healthcare tasks
    slides/                        talk deck (build_deck.js -> learning_to_train_an_agent.pptx)
  configs/               reserved for versioned run settings; empty so far
```

## How to run

From the repository root, with the repo's virtual environment. The deterministic
parts need only the standard library; model and training paths need the ML
dependencies and a cached Qwen checkpoint.

```sh
# Tests (CPU only, ~10 s)
cd search_r1 && PYTHONPATH=src ../.venv/bin/python -m pytest tests -q

# Retrieval and scripted traces, no model
PYTHONPATH=src ../.venv/bin/python -m search_r1.preflight --output experiments/scripted/preflight.json

# Warm-start SFT (writes experiments/sft_warmstart/)
PYTHONPATH=src ../.venv/bin/python -m search_r1.train_sft

# GRPO from a saved adapter. Output directory must be new; existing paths are refused.
PYTHONPATH=src ../.venv/bin/python -m search_r1.train_grpo \
  --adapter experiments/grpo/adapter --steps 6 --group-size 4 --max-actions 3 \
  --seed 42 --reward-mode outcome --output-dir experiments/my_run

#   Dr. GRPO loss:                 add  --loss-mode dr_grpo
#   Redraw groups that tie:        add  --max-resamples 3
#   Format-validity bonus:         use  --reward-mode outcome_format --format-weight 0.2

# Matched outcome vs outcome+format runs (dry run by default; --execute to run)
PYTHONPATH=src ../.venv/bin/python -m search_r1.compare_rewards \
  --output-dir experiments/reward_comparison_seed42

# Toy Dr. GRPO check (no model)
PYTHONPATH=src ../.venv/bin/python scripts/dr_grpo_toy.py --max-actions 5
```

Training runs write `train_meta.json` (settings and per-step history),
`initial_evaluation.json`, a `rollouts.jsonl` log of every generated attempt, and an
adapter, so a run can be audited after the fact.

## Experiments so far

All runs continue from the same saved adapter, seed 42, six steps, groups of four,
`max_actions=3`, and are evaluated on four held-out questions
(`data/reward_eval.jsonl`). Details, commands and takeaways are in
[`docs/matched_reward_runs.md`](docs/matched_reward_runs.md).

| Run (`experiments/reward_comparison_seed42/`) | What changes | Steps that updated | Eval accuracy |
| --- | --- | --- | --- |
| `outcome` | baseline: final-answer reward, GRPO loss | 4 / 6 | 0.75 to 0.50 |
| `outcome_format` | adds a format-validity bonus (ungated) | 6 / 6 | 0.75 to 0.50 |
| `outcome_dr_grpo` | removes length and std normalisation | 4 / 6 | 0.75 to 0.50 |
| `outcome_dynamic` | redraws a tied group (up to 3 times) | 6 / 6 | 0.75 to 0.50 |
| `dr_grpo_toy` (30 seeds) | simulated agent, 5 turns | n/a | 0.88 (GRPO) vs 0.89 (Dr. GRPO); searches per attempt 2.13 vs 2.31 |

## What was learned

Six lessons came out of the project, most of them from predictions I wrote down and
then checked against the code. They are told as a story in the blog post and the
deck listed below.

1. **Turns are not documents.** `max_actions` counts model turns and `top_k` counts
   documents per search. With three turns an agent can search twice and then
   answer; spending the last turn on a third search scores zero.
2. **The scorer is literal, and only the outcome counts.** `Orin.` scores 0 against
   `Orin`. A final-answer reward cannot tell skill from luck, and credit for
   earlier steps arrives all at once.
3. **Train only what the model wrote.** Retrieved text is masked out of the loss;
   otherwise the model learns to write its own evidence.
4. **Groups that tie teach nothing.** If every attempt scores the same, every
   advantage is zero. Redrawing a tied group made 6 of 6 steps update instead of
   4 of 6, at the cost of 44 rollouts instead of 24.
5. **A format bonus did not help here.** The model already wrote valid tags
   three times in four; its real failure was over-searching.
6. **Dr. GRPO did not help here.** Removing the length bias is correct in
   principle; in this setting it also removed a side effect that discouraged
   wasteful searches.

## What the results can and cannot show

- Four evaluation questions, one seed, six steps: accuracy moving from 0.75 to 0.50
  is a one-question difference. No run here shows one method beating another.
- The SFT and GRPO training data overlap the older `eval_holdout` questions, so
  results on those are debugging demonstrations, not held-out evidence. The
  `reward_train` and `reward_eval` sets are kept separate.
- The model starts already knowing the tag format, so format-reward results do not
  say what a format bonus does from scratch.
- Dynamic sampling here is a simple variant: it redraws the same question. DAPO's
  version filters tied groups across a batch. The comparison with `outcome` is not
  matched on the number of rollouts.
- The toy agent has binary rewards, so it does not test Dr. GRPO's removal of
  reward-spread (std) scaling.

## Blog and slides

- Blog post (draft, not published): `rajathpatel23.github.io/content/posts/six-things-i-got-wrong-training-a-search-agent.md`.
- Talk deck: `docs/slides/learning_to_train_an_agent.pptx`, rebuilt with
  `NODE_PATH=<pptxgenjs install> node docs/slides/build_deck.js`.

## Sources

- [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516) (Jin et al., 2025); reading version [v3](https://arxiv.org/html/2503.09516v3), Sections 3.1 to 3.4 and 5.4. Authors' code: [PeterGriffinJin/Search-R1](https://github.com/PeterGriffinJin/Search-R1); record the exact upstream commit before copying details.
- [An Empirical Study on Reinforcement Learning for Reasoning-Search Interleaved LLM Agents](https://arxiv.org/abs/2505.15117) (Jin et al., 2025): the format reward. Plan in [`docs/empirical_study.md`](docs/empirical_study.md).
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476) (Yu et al., 2025): dynamic sampling.
- [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783) (Liu et al., 2025): Dr. GRPO.
- [DeepSeekMath](https://arxiv.org/abs/2402.03300) (Shao et al., 2024): where GRPO was introduced.

The Search-R1 paper trains a policy to interleave generation and retrieval, masks
retrieved tokens in the policy and KL losses, and uses a final-answer exact-match
reward without a format reward; PPO is its default in the main experiments. Those
are the paper's choices. Everything above is our own small adaptation.

## Working agreement

- Distinguish paper choices, our adaptations, and untested hypotheses.
- For each concept connect: question, mechanism, implementation, test, observation.
- Write a prediction down before running an experiment, and report it when it fails.
- Start with deterministic fixtures; keep the evaluation split fixed.
- Record configs, seeds, model and tokenizer revisions, corpus hash, and code revision for model runs.
