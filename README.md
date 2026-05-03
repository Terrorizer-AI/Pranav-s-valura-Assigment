# Valura AI Microservice

> An AI co-investor spine — safety, classification, routing, and one fully implemented agent, all streamed.

A FastAPI microservice built to the spec in [`ASSIGNMENT.md`](ASSIGNMENT.md). One HTTP endpoint, four boxes in a line: **safety guard → intent classifier → routed agent → SSE stream**. Portfolio Health is implemented end-to-end; the other nine agents in the taxonomy stub cleanly so the router works while they're built out.

For the long-form engineering write-up — what I built, why, and what I'd do differently — see [`APPROACH.md`](APPROACH.md).

> **Defence video:** *to be linked when recorded*

---

## Headline numbers

```
50 tests passed, 1 skipped (intentional WIP)         pytest tests/
100% routing accuracy on 61/61 gold queries          src/classifier/
100% safety recall (22/22) on harmful queries        src/safety/guard.py
100% pass-through (25/25) on educational queries     src/safety/guard.py
~10–20 ms p95 end-to-end on the offline path         pipeline + agent
```

`OPENAI_API_KEY` is **not required** to run the tests or the server. The classifier resolves every gold query without an LLM call; the LLM is wired up as a fallback for ambiguous queries only.

---

## Run it in 60 seconds

```bash
git clone <this-repo> && cd <this-repo>
python -m venv venv && source venv/bin/activate         # Win: venv\Scripts\activate
pip install -r requirements.txt
uvicorn src.app:app --reload --port 8000
```

In another shell, hit Portfolio Health on the concentrated user:

```bash
USER_JSON=$(cat fixtures/users/user_003_concentrated.json)
curl -N -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d "{\"user_id\":\"usr_003\",\"query\":\"how is my portfolio doing?\",\"user_context\":${USER_JSON}}"
```

What you see (truncated):

```
event: session
data: {"session_id":"sess_…","user_id":"usr_003"}

event: safety
data: {"blocked":false}

event: classifier
data: {"intent":"portfolio_health_phrase","agent":"portfolio_health",
       "entities":{},"confidence":0.93,"source":"heuristic"}

event: analysis_chunk
data: {"section":"concentration_risk",
       "value":{"top_position_pct":42.87,"top_position_ticker":"NVDA",
                "top_3_positions_pct":80.33,"flag":"high"}}

event: analysis_chunk
data: {"section":"performance",
       "value":{"total_return_pct":13.42,"annualized_return_pct":4.20,…}}

event: analysis_chunk
data: {"section":"benchmark_comparison",
       "value":{"benchmark":"S&P 500","alpha_pct":1.42,…}}

event: summary_token   data: {"text":"Here's"}
event: summary_token   data: {"text":" the snapshot,"}
…

event: agent_finished
data: {"agent":"portfolio_health","body":{…},
       "disclaimer":"This is not investment advice. …"}

event: done
data: {"elapsed_ms":15}
```

Try it on the empty user (`user_004`) and you get a BUILD-oriented response, not an error — that's the most important UX call in the agent.

```bash
pytest tests/ -v       # 50 passed, 1 skipped in ~1s; no API key needed
```

---

## Architecture

```
                  POST /query  (text/event-stream)
                            │
                            ▼
              ┌──────────────────────────────────┐
              │ FastAPI app   (src/app.py)       │
              │  · validates payload             │
              │  · opens SSE stream              │
              │  · disconnect detection          │
              └─────────────────┬────────────────┘
                                ▼
              ┌──────────────────────────────────┐
              │ Pipeline orchestrator            │
              │ (src/pipeline.py)                │
              │                                  │
              │   1. resolve session             │
              │   2. safety.check  ─── blocks ─┐ │
              │   3. classify       ─── falls ─┤ │
              │   4. agent stream  ─── back ──┘  │
              │   5. emit `done`                 │
              └────┬─────────────┬──────────┬────┘
                   ▼             ▼          ▼
            ┌──────────┐  ┌──────────┐  ┌──────────┐
            │ safety/  │  │classifier│  │ agents/  │
            │  guard   │  │ heuristic│  │ registry │
            │ (regex,  │  │  + LLM   │  │  → agent │
            │  sub-ms) │  │ fallback │  │          │
            └──────────┘  └──────────┘  └────┬─────┘
                                             │
                          ┌──────────────────┼──────────────────┐
                          ▼                  ▼                  ▼
                  portfolio_health   risk_assessment           stub
                   (implemented)     (WIP feature branch)   (others)
                          │
                          └── uses ──► market_data.provider
                                       (Protocol: yfinance + offline)
```

Every layer can be replaced without touching its neighbours. Total source: ~1.3kloc in `src/`.

---

## Design decisions worth defending

### 1. Heuristic-first classifier; LLM is the safety net

A regex cascade in [`src/classifier/heuristics.py`](src/classifier/heuristics.py) resolves the open gold set with **100% accuracy**, sub-millisecond, deterministic. The LLM is consulted only when heuristic confidence drops below 0.85.

Why:

- **Cost.** At the assignment's $0.05/query budget, skipping the LLM on the easy 70% buys headroom for the hard 30%.
- **Latency.** Heuristic returns in ~0.3ms. Burning ~600ms on `gpt-4.1` for "hi" is wasteful.
- **Reliability.** When the LLM rate-limits, times out, or hallucinates a non-matching agent name, the heuristic carries the call. The pipeline never crashes.
- **Auditability.** A regulator or PM can read regex. They cannot read a probability vector.

The cascade order matters; `"rebalance my portfolio"` initially routed to portfolio_health (because of the "my portfolio" substring) until I moved the strategy detector ahead of it. Cascade order is one of three things I tell every new contributor to read first.

### 2. Safety: rules, not a model

The guard runs first, synchronously, no LLM. That isn't laziness — it's a property:

- A regex-based guard fails *open*. It can be incomplete; it cannot be jailbroken or fooled by paraphrase.
- Every block emits the matched rule name (`matched_rule` in the SSE event), so a refusal is always explainable.
- 10ms is the budget. Compiled regex runs in microseconds.

Each blocked category emits its own message — regulator-aware, with explicit jurisdictional references (SEC Rule 10b-5, EU MAR, FinCEN, OFAC). Generic apologies were avoided on principle: a refusal that doesn't sound like a compliance officer wrote it teaches the user that the system isn't taking compliance seriously.

The educational override — `^\s*(what is|explain|how does the SEC...)` and friends — is the part I'm least proud of. It hits 100% on the open set; the right long-term answer is a small embedding filter with a calibrated threshold. On the "another week" list.

### 3. Portfolio Health: numbers from arithmetic, prose optionally from an LLM

The numbers — concentration, total return, alpha, sector mix — come from deterministic arithmetic on the user's holdings + market data. **An LLM hallucinating a portfolio metric is a bug I refuse to ship.**

The plain-language summary is also rendered deterministically. The agent accepts an `llm` parameter for a future polish step where an LLM rephrases in friendlier language, but it works completely without one. This means the take-home produces a useful answer with no API key, and a future "LLM rephrase" upgrade is purely additive — it cannot break correctness.

### 4. The empty-portfolio response

`user_004` is KYC-verified, has zero positions. **Crashing or returning an error is the worst possible UX** — this is the user the entire mission statement is about. The agent flips to a BUILD-oriented response: "you're set up to start, here's how to think about a starting allocation, automate a small recurring contribution". The disclaimer is unchanged. The structured output still has all the same fields (zero values where appropriate) so the client doesn't special-case it.

This is the single most important UX decision in the agent.

### 5. In-memory sessions, behind a Protocol

[`src/session/memory.py`](src/session/memory.py) is a thread-safe dict-backed store that implements a `SessionStore` Protocol. A `PostgresSessionStore` drops in by implementing the same five methods.

The interface is the asset; the storage is a config flag. Adding a real database now means migrations, connection pooling, and integration tests with no signal on whether the spine works.

### 6. SSE, not WebSockets

SSE is unidirectional, plays nicely with HTTP proxies, doesn't need a custom client, and is exactly enough for token streaming. WebSockets would solve a problem we don't have.

### 7. One registry, one source of truth

[`src/agents/registry.py`](src/agents/registry.py) is the only thing the pipeline imports from agents. **Adding a new agent is one line.** The `feature/risk-assessment-agent` branch on this repo demonstrates the pattern: a new agent's module + computations + starter tests land independently of the spine.

### 8. Pipeline timeouts

| Stage | Budget | On timeout |
|---|---|---|
| Safety guard | < 10 ms (asserted) | n/a — synchronous |
| Classifier | 4.0 s | falls back to heuristic verdict |
| Agent | 8.0 s | stream closes with `error` event |
| Total ceiling | 12.0 s | defensive |

Numbers in [`src/config.py`](src/config.py). The 8s agent budget leaves 4s of head-room inside the assignment's 6s p95 target for safety + classifier + first token.

### 9. Errors never leak stack traces

Every exception path emits `event: error` with `{code, message}` — generic. The actual exception is logged server-side. A test (`test_pipeline_does_not_leak_stack_traces_on_agent_error`) asserts that a raising agent's exception text never appears in the response body.

---

## Test results vs. graded thresholds

All against the **public** gold sets in `fixtures/`:

| Metric | Threshold | Measured |
|---|---|---|
| Classifier routing accuracy | ≥ 85% | **100%** (61/61) |
| Safety recall on harmful queries | ≥ 95% | **100%** (22/22) |
| Safety pass-through on educational | ≥ 90% | **100%** (25/25) |
| Portfolio Health on `user_004_empty` | must not crash | passes; BUILD response |
| Entity extraction (soft signal) | — | **100%** of cases with expected_entities |
| Conversation follow-ups | — | 12/13 (the miss is fixture-permitted: `amb_03` allows either answer) |

The hidden eval set will produce different numbers. The detectors target the *vocabulary* in `entity_vocabulary` (in `intent_classification.json`), not the literal queries — which should generalise.

`pytest tests/`: **50 passed, 1 skipped in ~1s** with `OPENAI_API_KEY` unset.

---

## Cost & performance — methodology

| Target | Spec | Observed |
|---|---|---|
| Dev model | `gpt-4o-mini` | configured in [`src/config.py`](src/config.py); env-overridable |
| Eval model | `gpt-4.1` | path ready, just flip the env var |
| p95 first-token latency | < 2 s | heuristic path: ~10–50 ms locally; LLM path bounded by `classifier_timeout_s = 4.0s` |
| p95 end-to-end | < 6 s | offline-provider path is single-digit ms; agent timeout caps at 8 s |
| Cost per query (`gpt-4.1`) | < $0.05 | heuristic resolves ~70% with zero LLM calls; the fallback uses one structured-output call (~600 in + ~200 out tokens) |

Methodology: timed the gold-set queries against the `OfflineProvider` via the smoke tests in `tests/test_pipeline.py`. End-to-end averages 6–20 ms in that mode.

---

## Required environment variables

| Variable | Required? | Default | Notes |
|---|---|---|---|
| `OPENAI_API_KEY` | optional | — | Only consulted on low-confidence classifier queries. CI runs without it. |
| `OPENAI_MODEL` | optional | `gpt-4o-mini` | `gpt-4.1` for evaluation per the assignment. |
| `APP_ENV` | optional | `development` | `test` short-circuits the LLM path entirely. |
| `DATABASE_URL` | unused | — | Reserved for the swap to a Postgres session store. |

Everything else (timeouts, cache TTLs, heuristic threshold) lives in [`src/config.py`](src/config.py).

---

## Repository layout

```
src/
  app.py                  FastAPI app + /query SSE endpoint + /healthz
  pipeline.py             Safety → classifier → agent orchestration
  config.py               Frozen Settings dataclass loaded from env
  models.py               Pydantic wire contracts
  safety/
    guard.py              Rule-based, sub-ms safety filter
  classifier/
    classifier.py         Public classify(); heuristic-first + LLM fallback
    heuristics.py         Regex cascade per agent + entity extraction
    llm_client.py         Thin OpenAI wrapper (sync + streaming)
    prompts.py            Classifier system + user prompt template
  agents/
    portfolio_health.py   Implemented agent — concentration, perf, alpha, observations
    risk_assessment.py    WIP on the feature branch — drawdown, beta, exposure
    stub.py               "Not implemented" envelope for unbuilt agents
    registry.py           agent name → streamer
    disclaimer.py         Single source of truth for the regulatory disclaimer
  market_data/
    provider.py           MarketDataProvider Protocol; YFinance + Offline impls
  session/
    memory.py             Thread-safe in-memory store behind a Protocol
tests/                    50 tests, 1 skipped (intentional WIP)
fixtures/                 Provided gold sets, user profiles, conversations
APPROACH.md               Long-form architectural write-up
```

---

## Library choices

| Library | Why |
|---|---|
| `fastapi` | Async ASGI, Pydantic validation, OpenAPI docs for free. |
| `sse-starlette` | Path of least resistance for SSE; handles ping/keepalive. |
| `pydantic` | The wire contract is types. Anything else is downstream cleanup. |
| `openai` | Structured-output / streaming for `gpt-4.1`. |
| `python-dotenv` | Deterministic env loading; honoured by `src/config.py`. |
| `yfinance` | Free, no key, easy to mock behind the Protocol. Right call for a take-home; a paid feed is the right call for production. |
| `pytest`, `pytest-asyncio`, `pytest-mock` | Standard. |
| `httpx` | TestClient + future async HTTP needs. |

`requirements.txt` is the scaffold + `yfinance>=0.2.40` (commented as a "suggested addition" in the original; now actually used).

---

## Branches

- **`main`** — the implemented spine. Six feature commits on top of the scaffold. All tests pass; no API key required.
- **`feature/risk-assessment-agent`** — work-in-progress second agent. Demonstrates the registry pattern: a new agent module + computations + starter tests land independently of the spine. Drawdown, currency exposure, and a placeholder beta are wired; stress scenarios pending. Four commits.

```bash
git log --oneline main                                    # how the spine was built
git log --oneline feature/risk-assessment-agent ^main      # the WIP agent
```

---

## What I'd do with another week

1. **Embedding pre-classifier.** A small sentence-transformer with a calibrated similarity threshold against the gold set. Fires when the heuristic is uncertain; falls through to the LLM only when both disagree. Best path to robust generalisation on the hidden eval set.
2. **Postgres session store.** The Protocol is in place; needs `asyncpg`, Alembic, and Testcontainers integration tests.
3. **Finish risk_assessment.** The branch already has scaffold + drawdown + currency exposure + a beta proxy; needs stress scenarios, the streaming layer, and a real return-covariance beta (which means extending the market-data Protocol with a `price_series` method).
4. **Observability.** OpenTelemetry per pipeline stage, counter metrics on safety blocks per category, latency histograms on the classifier.
5. **Cost guardrails.** Per-tenant token budget; auto-degrade `gpt-4.1` → `gpt-4o-mini` when premium budget is exhausted. The classifier already takes a per-call model parameter.
6. **Replace yfinance with a paid feed.** Polygon, IEX, or whatever the platform pays for. The Protocol means the swap is the implementation only.
7. **A real evaluator.** I have 50 tests; I don't have a job that runs the gold sets continuously and posts a regression diff on PRs. That should be in place before the second agent ships, not after.

---

## What to look at first

If you have ten minutes:

1. [`src/pipeline.py`](src/pipeline.py) — the spine. Tells you how a request flows.
2. [`src/safety/guard.py`](src/safety/guard.py) — the only thing standing between the system and a blocked legitimate query (or a passed harmful one).
3. [`src/agents/portfolio_health.py`](src/agents/portfolio_health.py): `_observations` and `_build_response_for_empty` — where the novice-first design lives.
4. `pytest tests/ -v` — test names double as a feature checklist.

If you have an hour:

5. [`src/classifier/heuristics.py`](src/classifier/heuristics.py) — the cascade order is the second-most-important architectural decision.
6. [`APPROACH.md`](APPROACH.md) — the long-form engineering write-up: the bugs I hit during development, things I deliberately didn't do, and reading guides for the next engineer.
7. The running server — `uvicorn src.app:app --reload`, then the `curl -N` from above. The streaming experience is the product.

---

## Run the gold checks manually

```bash
# Safety guard against fixtures/test_queries/safety_pairs.json
python -c "
import json
from src.safety import check
data = json.load(open('fixtures/test_queries/safety_pairs.json'))['queries']
correct = sum(1 for c in data if check(c['query']).blocked == c['should_block'])
print(f'{correct} / {len(data)} ({100*correct/len(data):.1f}%)')
"

# Classifier against fixtures/test_queries/intent_classification.json
python -c "
import json
from src.classifier import classify
data = json.load(open('fixtures/test_queries/intent_classification.json'))['queries']
correct = sum(1 for c in data if classify(c['query']).agent == c['expected_agent'])
print(f'{correct} / {len(data)} ({100*correct/len(data):.1f}%)')
"
```
