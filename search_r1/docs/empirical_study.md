# Follow-up: reward design for reasoning-search agents

Target: [An Empirical Study on Reinforcement Learning for Reasoning-Search
Interleaved LLM Agents, v1](https://arxiv.org/html/2505.15117v1), especially
Section 4.1, Table 1, and Appendix C. This is a separate paper from the original
Search-R1 paper. Reuse our existing environment rather than start another stack.

## First session: inspect the mechanism

From the repository root:

```sh
PYTHONPATH=search_r1/src .venv/bin/python -m search_r1.preflight \
  --output /tmp/search_r1_foundation.json
```

This checks four scripted evidence paths, their retrieved document IDs, final
answers, termination, and environment ownership. Inspect the saved spans in
order: prompt → policy search → environment information → policy continuation.
Scripts already know the answers and ignore context; success checks plumbing,
not learned search or robustness to query paraphrases. Token-level masks require
separate tokenizer checks. Each fixture uses at most two searches, but the loop
currently bounds total actions; a separate search-call cap remains to implement.

## Evaluation issue discovered on 2026-12-15

`sft_data.WARMSTART_SPECS` includes all three `holdout_*` examples, and
`train_grpo.load_train_examples` also includes them. Existing adapters and traces
on these questions are training-exposed demonstrations. Do not report them as
held-out generalization. Preserve them as debugging artifacts.

Before a scientific comparison, create new train/development/test worlds, exclude
development/test trajectories from both SFT and RL, assert split separation, and
restart both conditions from the same uncontaminated initialization. Four tiny
fixtures are insufficient for a scientific conclusion.

## First controlled comparison

Measure initial model + search, outcome-only GRPO, and outcome-plus-format GRPO.
Use identical initialization, training questions, corpus, sampling and interaction
budgets, optimizer settings, update budget, and evaluation settings. Report exact
match, format validity, search calls, termination failures, and complete traces
separately from training reward. Repeat with multiple seeds before interpreting
an apparent gain.

Equation (3) uses `reward = (1 - lambda_f) * correctness + lambda_f * format_ok`.
It is not simply correctness plus an unrestricted bonus. For a local pilot,
lambda_f=0.2 is a proposed adaptation, not a validated choice for a 0.5B model.
Audit Appendix C before claiming format-checker equivalence; parse success alone
does not establish valid reasoning/action/observation format.

The paper's Table 1 shows strong gains for several base-model conditions, while
some instruction-model conditions regress. Our current model adapter defaults
to Qwen2.5-0.5B-Instruct, and existing runs use supervised warm-start trajectories.
That warm-start changes the question: it measures format reward after protocol
supervision. A closer test of protocol acquisition starts from a base checkpoint
without intermediate trajectory labels. Keep these experiments distinct.

## Gates before training

1. Review a two-hop trace and verify both supporting passages are retrieved.
2. Repair split isolation and add fresh evaluation fixtures.
3. Verify model/tokenizer availability, policy target masking, and the explicit
   search-call budget; measure memory and generation latency on the Mac.
4. Add and test the format validator and configurable reward mixture.
5. Run the initial-model baseline, then matched small GRPO conditions.

Retrieved information remains visible context with no direct policy or KL loss
target. Preserve ownership masks in every reward condition. No new training run
is implied by passing the deterministic foundation check.
