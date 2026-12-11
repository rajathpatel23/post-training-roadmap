# Search-R1 mind map

This is the initial question map. Branches become evidence-backed as we implement and run experiments.

```mermaid
mindmap
  root((Learning to search))
    Post-training
      Policy versus environment
      Sample trajectories
      Score final answers
      Estimate advantages
      Update policy
    Search interaction
      Generate a query
      Retrieve observations
      Resume generation
      Stop or search again
      Handle invalid actions and budgets
    Masking
      Record token ownership
      Keep observations visible
      Select policy loss positions
      Select KL positions
      Align shifted token targets
      Normalize over selected tokens
    Rewards
      Extract final answer
      Normalize and compare aliases
      Diagnose sparse rewards
      Separate correctness from grounding
      Test incentives and exploits
    Evaluation
      No search baseline
      Fixed retrieval baseline
      Untrained search baseline
      Trained search policy
      Accuracy and search cost
      Evidence and failure analysis
```

## Central connection: ownership → loss → behavior

Our design will label each trajectory span by its producer, then preserve those labels through tokenization. This avoids inferring ownership just from text that happens to contain a tag.

| Span | Producer | Visible as context | Selected for policy loss |
| --- | --- | --- | --- |
| Question and instructions | Dataset / environment | Yes | No |
| Generated reasoning or query | Policy | Yes | Yes |
| Inserted search response and its wrapper | Environment | Yes | No |
| Generated answer | Policy | Yes | Yes |
| Padding | Collator | No | No |

Proposed implementation contract: attention masks determine visibility; loss masks determine which target positions contribute to optimization. Excluding an observation's own target loss does not prevent later generated tokens from conditioning on it or backpropagating through its contextual representations.

## Questions we should be able to answer ourselves

- How does a final-answer reward influence an earlier query without differentiating through search?
- Why can a correct answer have poor evidence support?
- What happens when every rollout in a GRPO group gets the same reward?
- What changes if loss is averaged over the full transcript instead of policy tokens?
- How do we distinguish better retrieval from better use of the same evidence?
- What incentive does a search penalty introduce, and when might it discourage necessary searches?

For each answer, add a concrete trajectory or experimental result. Keep proposed search penalties and grounding rewards separate from the initial reference reward.
