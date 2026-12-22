# Release, Rollback & ANN Hygiene Checklist

## 1. Pre-Flight & Live Release Eval
```bash
# Verify lint and unit tests pass
make lint && make test

# Run live golden-set eval against the candidate Collection
make eval-live CONFIG=configs/<domain>.yaml GOLDEN_SET=src/evals/golden_set.jsonl BASELINE=src/evals/baseline.json
```

**Hard Gates (must all pass before promotion):**
- `f1_at_8` drop vs. `baseline.json` <= `0.02`
- `citation_valid_rate` >= `0.95`
- `injection_leaks` == `0`

## 2. Atomic Promotion
```bash
curl -sS -X POST "http://localhost:8000/v1/indexes/<VERSION_ID>/promote" \
  -H "Authorization: Bearer ${API_KEY}"
```

## 3. Post-Promotion Smoke Test
```bash
curl -sS -X POST "http://localhost:8000/v1/query" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"domain_name": "<domain>", "message": "<known_in_domain_question>"}'
```

## 4. Instant Rollback
```bash
curl -sS -X POST "http://localhost:8000/v1/indexes/<PRIOR_VERSION_ID>/rollback" \
  -H "Authorization: Bearer ${API_KEY}"
```

## 5. Agent Retrieval ANN Cost Hygiene ($0 Idle Serving)
```bash
# Create optional ScaNN ANN index (min_replica_count=1, max_replica_count=1)
make ann-up CONFIG=configs/<domain>.yaml

# Delete ONLY the ANN index when idle (keeps Collection + Data Objects intact; falls back to Exact KNN)
make ann-down CONFIG=configs/<domain>.yaml
```
