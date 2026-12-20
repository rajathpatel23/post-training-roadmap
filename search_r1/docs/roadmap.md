# Implementation roadmap

Each milestone ends with an inspectable artifact. Progress by these gates rather than by a fixed calendar.

## 0. Trace one example by hand — next step

Use an explicitly synthetic world so memorized facts cannot solve the task:

```text
Question: What city is the inventor of the Luma compass from?
Document A: The Luma compass was invented by Mira Vale.
Document B: Mira Vale is from Orin.
Gold answer: Orin
```

Write a possible transcript with two searches. Mark each span as policy or environment. Assign an outcome reward, then mark the positions eligible for policy loss. Compare with a wrong answer and with a transcript that answers correctly without searching.

Deliverable: `docs/worked_trajectory.md`, written together during the first implementation session. Explain why a correct final answer alone cannot prove that search was used well.

## 1. Deterministic search environment — done

Implement a small immutable corpus, deterministic lexical retrieval, a scripted policy, and a bounded rollout loop. Define search, answer, malformed-action, empty-result, and budget-exhaustion behavior. Use structured events internally and render protocol text at the boundary.

Deliverable: a CPU-only command that produces and saves a complete two-search trajectory. Verify termination, ordering, and observation provenance. This checks infrastructure; a scripted policy is not learning.

Done: `src/search_r1/{corpus,index,retrieve,protocol,trajectory,scripted_policy,rollout}.py`, tests for happy path + empty/malformed/budget, artifact `experiments/scripted/luma_scripted_trajectory.json`.

## 2. Token ownership and masking — core done

Add a tokenizer adapter and store token IDs with aligned ownership labels. Handle tags split across tokens, inserted wrappers, padding, truncation, and the one-position shift between logits and next-token targets. Specify end-of-sequence ownership explicitly.

Gate: inspect a printed token/mask table. With independent per-position logits, excluded positions must contribute zero direct policy/KL loss gradient. Changing their per-position loss values must leave the reduced objective unchanged; changing their context may affect later policy predictions. Reject empty eligible-token batches rather than dividing by zero.

Deliverable: tested mask construction and a small illustrative loss calculation, before any model training.

Core done: Qwen offset-mapping ownership (`ownership.py`), printed table, shifted loss mask, `masked_mean_loss` ignores excluded positions. Deferred to batching: padding/truncation; EOS ownership still to pin explicitly.

## 3. Reward and evaluation contract — scorer done

Implement final-answer extraction and normalized exact match against accepted aliases. Specify multiple-answer-tag and missing-answer behavior; test adversarial formatting and answers appearing only in retrieved text. Pin the upstream scorer before claiming equivalence; our initial scorer is a documented local choice.

Scorer done: `reward.py` with last-`<answer>` extraction, light normalization, aliases, diagnostics separate from reward.

Held-out freeze done: `data/holdout_corpus.jsonl` + `data/eval_holdout.jsonl` (3 questions, entities disjoint from Luma/Orin). `eval_set.py` builds prompts from the question only; gold stays evaluator metadata. Remaining diagnostics (generated/retrieved token counts, evidence support) can deepen at model-rollout time.

Gate: manually inspect positive, negative, malformed, and unsupported-but-correct examples.

## 4. Model rollouts and baselines — started

Choose a checkpoint and backend after a hardware check. Reuse the environment with an actual model adapter. First compare no retrieval, fixed retrieval, and prompted multi-turn retrieval with the same model and evaluation questions.

Gate: save representative traces and establish whether the model can follow the protocol and whether the task has enough successful and failed rollouts to provide a learning signal.

Started: `HFModelPolicy` + `run_model_rollout` on MPS with `Qwen2.5-0.5B-Instruct`, stop on `</search>`/`</answer>`. Base smoke: ignored protocol tags, rethink loop, reward 0.

SFT warm-start done: ownership-masked LoRA on 4 scripted trajectories (`train_sft.py`, adapter at `experiments/sft_warmstart/adapter`). Post-SFT Luma smoke: emits tags, calls search, terminates with `<answer>`, but answered `Mira Vale` (reward 0) — protocol learned, hop-2 answer not yet reliable. Ready for GRPO / more SFT / query ablation.

## 5. First policy update

Use GRPO as our proposed first optimizer for a small educational run. Explicitly distinguish the frozen reference policy from the behavior policy that sampled the trajectories. Implement grouped rewards and advantages, zero-variance handling, clipped probability ratios, masked KL, and loss reduction. Validate the objective on tiny tensors before connecting it to a model.

Gate: a finite update with logged gradient norms, reward spread, clipping statistics, KL, and token counts. Recompute current-policy probabilities against the actual interleaved context. Training completion alone does not demonstrate improvement.

## 6. Controlled experiments

| Experiment | Change | Question |
| --- | --- | --- |
| Masking | Include observation targets in loss | Does incorrectly assigning observation tokens to the policy destabilize learning? |
| Reward | Add a small search cost | Does efficiency improve at the expense of necessary retrieval? |
| Retrieval | Introduce controlled distractors | Does the policy use evidence robustly? |
| Budget | Vary allowed search calls | How does the policy adapt to constrained interaction? |

Keep model initialization, questions, corpus, retrieval settings, evaluation limits, and sampling settings fixed within each comparison, except for the named variable. Use multiple seeds when drawing conclusions; report uncertainty and example failures. Track answer accuracy, grounding diagnostics, and cost separately.

## 7. Paper-aligned reproduction

Only after the small system works: pin a paper version and upstream commit, map every local module to its reference counterpart, audit scorer and mask conventions, select the matching dataset and retriever setup, and budget a scaled run. Record every remaining difference before comparing benchmark numbers.

## Decision log

| Decision | Current position | Revisit when |
| --- | --- | --- |
| Project location | Everything under `search_r1/` | User requests a change |
| First environment | Fixed synthetic corpus | Rollout and mask gates pass |
| First policy | Scripted | Protocol behavior is inspectable |
| First training algorithm | GRPO, proposed adaptation | Optimizer implementation begins |
| Model and hardware | Unselected | Model rollout milestone begins |
| Full benchmark reproduction | Later milestone | Educational implementation is validated |
