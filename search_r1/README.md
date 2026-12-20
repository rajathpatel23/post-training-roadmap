# Search-R1 learning lab

Build a small, understandable reimplementation to study post-training, retrieval masking, and reward design. All project code, configuration, data, experiments, and documentation live here.

Status: deterministic retrieval/rollouts, ownership masking, model adapters,
SFT, and educational GRPO are implemented. Existing “holdout” questions appear
in both SFT and GRPO training; saved results are debugging demonstrations, not
held-out evidence.

For the follow-up paper and first reproducible foundation check, see the
[empirical-study plan](docs/empirical_study.md).

## Start here

1. Read the [mind map](docs/mind_map.md).
2. Follow the [milestones](docs/roadmap.md), beginning with a hand-worked trajectory.
3. Implement one component at a time and explain its behavior before adding the next.

## Sources and reproduction scope

- [Search-R1 paper, pinned reading version v3](https://arxiv.org/html/2503.09516v3), especially Sections 3.1–3.4 and 5.4.
- [Authors' implementation](https://github.com/PeterGriffinJin/Search-R1). Before copying implementation details, record the exact upstream commit; its current main branch includes later work.

The paper includes authors from UIUC, UMass Amherst, and Google Cloud AI Research. It trains a policy to interleave generation and retrieval, masks retrieved tokens in policy and KL losses, and uses final-answer exact-match reward without an extra format reward. It supports PPO and GRPO; PPO is the default in the reported main experiments. These are reference choices, not functionality already present here.

Our proposed first version uses a tiny fixed corpus and scripted policy to inspect control flow. A later small-model GRPO experiment is an educational adaptation. Reproducing the paper's benchmark results is a separate milestone requiring aligned models, data, retrieval, and compute.

## Layout

```text
search_r1/
  docs/                  mind map, roadmap, design decisions
  configs/               versioned experiment settings
  data/                  fixtures first; versioned dataset manifests later
  src/search_r1/         implementation added milestone by milestone
  tests/                 protocol, mask, reward, and optimizer checks
  experiments/           run manifests, metrics, and failure analyses
```

The deterministic foundation check uses the Python standard library. Model and
training paths require the repository's ML dependencies and cached checkpoints.

## Working agreement

- Distinguish paper choices, our adaptations, and untested hypotheses.
- For each concept connect: question → mechanism → implementation → test → observation.
- Start with deterministic fixtures; keep the evaluation split fixed.
- Record configs, seeds, model/tokenizer revisions, corpus hash, and code revision for model runs.
- Choose model size and training backend after confirming available hardware and budget.

## Reward-design follow-up

The reward conditions (outcome, outcome+format, outcome+format+retrieval) are
pinned by a CPU-only case table in `tests/test_format_reward.py`:

```sh
cd search_r1 && PYTHONPATH=src ../.venv/bin/python -m pytest -v tests/test_format_reward.py
```

This compares reward signals on scripted traces; it does not train a model.
See [specific fintech and healthcare experiments](docs/domain_search_experiments.md)
for the research sources, proposed tasks, and controlled evaluation design.

To compare continued GRPO training from the same saved adapter, see
[matched reward runs](docs/matched_reward_runs.md). The launcher prints a dry-run
plan by default; `--execute` runs both conditions into separate new directories.
