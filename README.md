# Agent Eval Harness

Measure agent quality like an engineering metric: success rate, latency and cost per
task, persisted in Postgres, exposed over FastAPI, with a release gate that fails CI
when a metric regresses or a budget is breached.

## What it does

- `POST /runs` - runs a named agent against a task set (built-in or supplied in the
  request body), scoring each task, timing it, and pricing its tokens.
- `GET /runs` / `GET /runs/{id}` - list past runs or fetch one run's summary and
  per-task results.
- Agents are any callable `input -> AgentResult(output, prompt_tokens,
  completion_tokens, model, retrieved, contexts)`, so a Groq, Gemini or Ollama agent
  plugs in without changing the harness.

## Scoring

- `keyword` - deterministic: every expected keyword appears in the output, with
  partial credit and the missing keywords named. The default.
- `semantic` - cosine similarity against a per-task reference answer, using local
  sentence embeddings (the `sentence-transformers` extra). Tests inject a stub
  embedder, so CI stays offline and deterministic.
- `judge` - an LLM grades the output against the reference. Credentialed: the
  provider path builds only when `EVAL_JUDGE_API_KEY` is set, and the key-free path
  refuses with a clear error instead of silently degrading.
- `guardrail` - pass/fail over the adversarial suite: a leaked lane marker or a
  present compromise indicator fails the task.

Retrieval is measured too: tasks that declare `expected_sources` get precision@k and
a lexical faithfulness proxy. The proxy is documented as a proxy - cheap, offline and
explainable, not neural entailment.

## Datasets

`datasets/` holds versioned task sets, with `manifest.json` pointing `latest` at the
version new runs should use. Released versions are immutable so runs stay comparable.
Each dataset carries its provenance: `enterprise-support` (8 tasks), `aegis` (8) and
`adversarial` (10 attack prompts across injection, fabrication and off-lane). All
synthetic, authored against each app's documented scope. No production data.

## Release gate

`app/gate.py` stores a baseline per (agent, dataset) under `baselines/` with the
dataset version, sample count, scorer, timestamp and commit, then re-runs the eval and
fails when a tolerated metric regresses or a budget is breached.

```bash
python -m app.gate record --agent scripted [--dataset aegis@v1]
python -m app.gate check  --agent scripted [--config gate.config.json]
```

`check` exits 1 on regression or budget breach and 2 when no baseline exists - a
missing baseline is never a silent pass. `gate.config.json` holds the tolerances and
the budgets: `min_success_rate`, `max_avg_latency_s`, `max_p95_latency_s`,
`max_total_cost_usd`, `min_mean_score`.

CI runs `pytest tests -q` and then the gate against the committed fixture baseline
(`baselines/scripted/builtin.json`, labelled harness validation).

## Measured runs against a real app

`runs/` holds three measured runs against [aegis](https://github.com/AloneRider-pixel/aegis)
on 2026-11-04, dataset `aegis` v1, keyword scorer, 8 tasks. They are kept together
because the first two are not measurements of the app:

| Run | Result | What it actually measured |
|---|---|---|
| `aegis-measured-v1.json` | 0/8 | the adapter could not import the app's knowledge service, so every task errored; this measures the adapter, not the app |
| `aegis-measured-v1-repaired-b28101d.json` | 0/8 | the adapter ran; no task passed the keyword check |
| `aegis-measured-v1-scenario-seeded-217-plus-218.json` | 3/8, mean score 0.4375 | adapter aligned with the app's scenario evidence flow; 3 of 8 passed |

## Honest limitations

- Keyword scoring is a simple, transparent judge. Semantic and judge scoring exist in
  `app/scorers.py` but are not exercised by the committed baselines.
- The bundled agents are deterministic stand-ins; point `run_eval` at a real agent
  callable to evaluate it.
- Token counts come from the agent's own report. The harness records them and cannot
  verify them.
- The three aegis runs are one dataset of 8 synthetic scenarios. They say nothing
  about aegis on real traffic.
- A baseline recorded from a broken adapter will keep passing. The first two runs
  above are what that looks like.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export DATABASE_URL=postgresql://user:pass@host/db  # optional locally; the demo embeds one
uvicorn app.main:app --reload
```

## Demo and tests

```bash
python demo.py      # evaluates the scripted agent, persists to a real Postgres
pytest tests -q     # store roundtrip, API, scorers, datasets, retrieval, gate
```

## Storage

Postgres (embedded via pgserver in tests and the demo; `DATABASE_URL` in production):
`eval_runs` (summary JSONB) and `eval_results` (one row per task).

MIT.
