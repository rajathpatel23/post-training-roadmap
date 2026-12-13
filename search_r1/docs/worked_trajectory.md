# Worked trajectory

Milestone 0. These transcripts are invented examples for a closed synthetic world. They are not traces from a trained model.

## World

```text
Question: What city is the inventor of the Luma compass from?
Document A: The Luma compass was invented by Mira Vale.
Document B: Mira Vale is from the city of Orin.
Gold answer: Orin
```

The prompt, including the question, is written by the dataset. It is visible context. It is not a policy-loss target.

Protocol tags:

| Span | Owner | Visible to later tokens | Own tokens in policy loss |
| --- | --- | --- | --- |
| Prompt and question | dataset | yes | no |
| `<think> ... </think>` | policy | yes | yes |
| `<search> ... </search>` | policy | yes | yes |
| `<information> ... </information>` | environment | yes | no |
| `<answer> ... </answer>` | policy | yes | yes |

Reward is exact match between the extracted `<answer>` text and the gold answer: `1` on a match, `0` otherwise.

A direct update changes the probability of a token the policy sampled. The sign comes from the trajectory advantage. A positive advantage raises that probability. A negative advantage lowers it. Retrieved tokens stay visible and receive no direct update.

## Transcript 1: two searches, correct answer, reward 1

```text
<think>I need the inventor of the Luma compass, then that person's city.</think>
<search>Luma compass inventor</search>
<information>Document A: The Luma compass was invented by Mira Vale.</information>
<think>The inventor is Mira Vale. I still need Mira Vale's city.</think>
<search>Mira Vale city</search>
<information>Document B: Mira Vale is from the city of Orin.</information>
<think>Mira Vale is from Orin, so the city is Orin.</think>
<answer>Orin</answer>
```

## Transcript 2: two searches, wrong answer, reward 0

```text
<think>I need the inventor of the Luma compass, then that person's city.</think>
<search>Luma compass inventor</search>
<information>Document A: The Luma compass was invented by Mira Vale.</information>
<think>The inventor is Mira Vale. I still need Mira Vale's city.</think>
<search>Mira Vale city</search>
<information>Document B: Mira Vale is from the city of Orin.</information>
<think>The documents mention Mira Vale, so I will answer with the inventor's name.</think>
<answer>Mira Vale</answer>
```

The searches returned the useful documents. The extracted answer is `Mira Vale`. If this trajectory's advantage is negative, every policy token in it is lowered, including the useful query token `Luma`. The `Mira` inside `<information>` is not updated. The `Mira` and `Vale` inside `<answer>` are updated.

## Transcript 3: correct answer, no search, reward 1

```text
<think>The question asks for a city. I will guess Orin.</think>
<answer>Orin</answer>
```

## What reward 1 does not prove

Exact match checks the extracted answer. Transcript 1 and transcript 3 can both receive reward 1. One used two searches. The other guessed `Orin` and never emitted `</search>`.

In one GRPO group, a reward of 1 can sit above the group mean on both trajectories. Both then receive a positive advantage, and the guess is reinforced along with the searched answer.

A correct final answer therefore shows that the extracted string matched the gold answer. Search quality, evidence use, and whether search happened at all have to be inspected on the trajectory itself, or measured with separate diagnostics.
