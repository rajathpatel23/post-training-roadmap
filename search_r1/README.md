# Search-R1 learning lab

Build a small, understandable reimplementation to study post-training, retrieval masking, and reward design. All project code, configuration, data, experiments, and documentation live here.

Status: planning scaffold only; no model, retriever, or trainer implemented yet.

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

Directories other than docs are initially empty. No extra dependencies are needed for this scaffold. Keep personal explanations in your own words; the docs here are project planning materials.

## Working agreement

- Distinguish paper choices, our adaptations, and untested hypotheses.
- For each concept connect: question → mechanism → implementation → test → observation.
- Start with deterministic fixtures; keep the evaluation split fixed.
- Record configs, seeds, model/tokenizer revisions, corpus hash, and code revision for model runs.
- Choose model size and training backend after confirming available hardware and budget.
