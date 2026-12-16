# AI-assisted interview playbook (Adyen, ~60 min)

## Modes (Cursor / similar)

| Mode | Use when | Do not use when |
|------|----------|-----------------|
| **Ask** | Understand code, locate bugs, compare tradeoffs | You need edits applied |
| **Plan** | Multi-file design, ranking + index + API shape | Single obvious one-line fix |
| **Agent** | Implement the agreed plan, write tests, run them | You have not stated the plan out loud yet |

Rule: **narrate → ask interviewer → then Agent**. Never let Agent invent the product decision.

## Minute map

| Min | You do | AI does |
|-----|--------|---------|
| 0–5 | Restate goal, users, latency budget, success metric | Nothing yet |
| 5–20 | Bug hunt: run tests, read failing paths | Ask mode: "why does test X fail?" |
| 20–35 | Design extension on whiteboard/voice; get buy-in | Plan mode: outline files + tests |
| 35–55 | Implement one slice | Agent: implement + tests only for agreed slice |
| 55–60 | Summarize tradeoffs, what you would do next | Nothing |

## Clarifying questions (say these early)

1. Who searches — internal risk ops, merchant portal, or checkout?
2. Latency SLO — e.g. p99 < 50ms for autocomplete?
3. Corpus size — 10k, 1M, 50M merchants?
4. Freshness — new merchant searchable in 1s, 1min, or 1h?
5. Ranking — volume, country, exact match, recency?
6. Typos — required in v1 or later?
7. Auth / tenancy — global index or per-company?

## Buy-in script (use before coding)

"I want to fix the trie root mutation and case normalization first so tests pass. Then add volume-aware ranking in `ranker.py` with unit tests. Autocorrect and OpenSearch can wait unless you want them in scope. Does that match what you want?"

## What good narration sounds like

- "I'm running the tests to see the contract."
- "This failure looks like the root is moving — same bug as a trie walk storing into self.root."
- "For scale I'd keep Postgres as source of truth and a search index as the read path; refresh via async indexer on merchant upsert."
- "I'm asking the agent to implement only ranking + tests, not a new service."

## Merchant search system (default design to defend)

```
API (GET /merchants/search?q=&country=&limit=)
  -> Query service (validate, auth, cache)
      -> Search index (prefix / inverted / OpenSearch)
      -> Ranker (exact > prefix > volume > country)
  <- results

Source of truth: Merchant DB (Postgres)
Indexer: consumes merchant CDC / upsert events, rebuilds docs
Cache: optional Redis for hot prefixes (short TTL)
Metrics: latency histogram, empty-result rate, click/select rate
```

### Data structures (in-process / interview codebase)

- Trie or prefix map for autocomplete
- Doc store id -> merchant
- Optional fuzzy layer (edit distance / n-grams) for typos

### At Adyen scale (say out loud)

- In-memory trie is fine for a coding exercise and small corpuses
- Production: OpenSearch/Elasticsearch or similar, prefix + fuzzy queries
- Ranking: function score (volume, country match, exact boost)
- Refresh: near-real-time indexer, not synchronous on every API read
- Cache hot queries carefully — merchant renames must invalidate

## Part 3 implementation checklist

- [ ] Interviewer agreed on the slice
- [ ] Test written or extended first (or with the change)
- [ ] Agent prompt names files and non-goals
- [ ] You read every diff before accepting
- [ ] You can explain each changed line without the AI
