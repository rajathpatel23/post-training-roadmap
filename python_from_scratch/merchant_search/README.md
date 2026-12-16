# Merchant search — AI-assisted interview dry run

## 60-minute shape (recruiter)

1. **Find bugs** in an existing prefix search (~15–20 min)
2. **Design extension** and get interviewer buy-in (~15–20 min)
3. **Implement** with AI assist + tests (~20–25 min)

## How you run this dry run

```bash
cd python_from_scratch/merchant_search
python -m pytest test_search.py -q
```

Expect failures. Fix bugs first. Then design ranking/autocomplete. Then implement one agreed change.
