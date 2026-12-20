# Domain search experiments

Research checked 2026-12-16. These are proposed offline experiments, not measured
business gains. Use synthetic case records alongside versioned public sources.

## Run the reward mechanism first

```sh
cd search_r1 && PYTHONPATH=src ../.venv/bin/python -m pytest -v tests/test_format_reward.py
```

The case table in that test scores fixed trajectories under outcome-only, outcome+format, and
outcome+format+retrieval conditions. It performs no RL update. The local strict
format checker requires alternating policy think/search, environment observation,
then policy think/answer. It validates syntax, ownership and sequence, not reasoning
quality. It is not an exact Appendix C port. Outcome extraction uses only policy
text. Existing tokenizer masks remain required when connecting to GRPO.

The retrieval bonus is gated on incorrect final answer and valid format, as in
Equation 4. It is an answer-substring proxy, not a measure of evidence support.
The table intentionally includes a useful bridge passage that earns no retrieval
bonus. Defaults are lambda_f=.2 and lambda_r=.1; they are illustrative settings.

## Fintech: dispute evidence gap finder

**Question:** For a digital-product-not-received dispute on synthetic transaction
T-104, what evidence is present, and what should an analyst request next?

Stripe's public evidence guide distinguishes physical goods, digital goods and
services. For digital goods it describes delivery/activation terms, notification
emails, account activity demonstrating download/activation/access, and dated usage
information. Its list is non-exhaustive, not a universal mandatory checklist.
[Primary source](https://docs.stripe.com/disputes/visual-evidence#product-not-received).

Synthetic case: invoice links T-104 to order O-88; an email says a download link
was sent; the supplied records contain no activation/access log. The correct
output identifies the email as notification evidence and requests account activity
records; it does not assert receipt or predict a dispute win.

Adaptive search path:

1. Search dispute reason and product type in the versioned evidence guide.
2. Search the invoice for the order/account identifiers.
3. Search notification and account-activity records for those identifiers.
4. If delivery/access evidence is absent from the supplied collection, report that
   scope and request the relevant record rather than repeatedly searching.

Why learned search might help: the next source depends on the product type and
on identifiers discovered during earlier searches. Single-shot retrieval may
retrieve the general policy but miss the linked case evidence. This is a hypothesis.

Proposed tools: `search_policy(reason, product_type)`, `search_records(case_id,
record_type, query)`, and a final structured report with evidence IDs and gaps.
Format reward checks executable arguments and output schema. Outcome reward
checks the gap set, case-ID consistency and supporting record IDs against a
synthetic ground truth manifest. Do not reward merely retrieving the word
"delivered" or producing a persuasive narrative.

## Healthcare: coverage documentation gap finder

**Question:** Does a synthetic packet document the conservative-care branch of
one specified epidural-injection coverage policy, and which supporting evidence
is missing?

CMS LCD L39240 has a conservative-care criterion involving pain duration, a
four-week conservative-care trial or documented intolerance, and an exception
for specified acute herpes-zoster cases. It also includes other clinical and
procedural criteria. [Primary policy](https://www.cms.gov/medicare-coverage-database/view/lcd.aspx?lcdid=39240).

Synthetic case: a referral says physical therapy failed, but the available notes
only establish two weeks of therapy and document no intolerance or applicable
exception. The target output is "the supplied packet does not document this
branch; request treatment dates/response or applicable exception evidence".
It is not an overall coverage determination or treatment recommendation.

Adaptive search path:

1. Resolve jurisdiction, service date and policy version before searching criteria.
2. Retrieve the relevant criterion and its alternative branches.
3. Search synthetic referral, therapy timeline and clinical notes for each branch.
4. Return documented/not documented/unknown for the criterion with evidence IDs.

This is a coverage-documentation exercise. LCDs are not interchangeable with all
payer prior-authorization policies. For a separate prior-authorization product,
use the actual payer policy. CMS describes coverage-requirement discovery as a
workflow for identifying applicable rules and documentation requirements, which
supports the relevance of that separate task, not equivalence to this LCD.
[CMS workflow context](https://www.cms.gov/initiatives/burden-reduction/overview/interoperability/frequently-asked-questions/improving-prior-authorization-processes).

Outcome scoring must recognize exceptions, policy dates and uncertainty. A result
containing "four weeks" is inadequate if it comes from the wrong policy version
or ignores documented intolerance. Format reward checks tool calls and report
schema, not clinical correctness. Gold labels require review by a qualified domain
reviewer before any use beyond a synthetic engineering exercise.

## Experiment that can reject the RL hypothesis

Begin with fintech: less domain adjudication is needed for a small evidence-gap
benchmark. Create 100 synthetic cases across digital/physical/service categories
and complete/missing/contradictory records, with 60/20/20 train/dev/test cases.
Keep all records from one case and template family in one split. Pin the public
source snapshots, URLs, retrieval date, document hash and policy metadata.

Compare the same small model and search corpus using (a) one-shot RAG,
(b) a deterministic checklist workflow, (c) prompted adaptive search, and only
then (d) GRPO outcome-only versus (e) matched GRPO outcome+format. Hold budgets
and initialization fixed; use fresh, uncontaminated adapters and multiple seeds.
The existing Search-R1 holdout fixtures were used in training and cannot serve
as a new evaluation set.

Measure exact gap-set accuracy, evidence-ID precision/recall, unsupported claims,
valid calls, unnecessary queries, latency and peak memory. Report counts and
uncertainty: 20 test cases only establish feasibility. Include wrong-case records,
irrelevant answer strings, missing documents and changed policy dates as challenge
cases. Success means better evidence-backed outputs within a fixed search budget.
If a checklist performs equally well at lower cost, prefer it; RL is only justified
if adaptive behavior improves measured results on branching cases.

No domain corpus has been ingested or domain model trained by the reward demo.
Next implementation gate: one executable synthetic dispute case with local search,
a record manifest, and an independently scored evidence-gap report.
