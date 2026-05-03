# Approach & Architecture

This is the long-form write-up of how I built the Valura AI spine. The README is the front door for the reviewer; this file is for whoever inherits the codebase.

## Reading the assignment first

The first thing I did was read `ASSIGNMENT.md` twice and `fixtures/` cover-to-cover before writing any code. A few signals jumped out and shaped the design:

- The mission language is "build, monitor, grow, protect" with an explicit bias toward novices. That changes what "good" looks like for the Portfolio Health agent: not a metric dump, but the one or two things that actually matter.
- The safety guard target is sub-10ms with zero LLM. That rules out anything model-based and pushes you toward regex.
- The classifier spec says "single LLM call" but the test setup mocks the LLM. That tells you the classifier needs to work on a heuristic path too — otherwise CI is just testing a mock.
- `user_004` is an empty portfolio. The fixture is a trap if you treat it as an edge case. It's actually the main case for a "novice on day one" — the agent's response there is the most important UX call in the project.
- The hidden eval set is bigger and uses the same vocabulary. Pattern-matching the open queries literally would score well on day one and badly on day two.

Once those landed, the architecture mostly wrote itself.

## What I built and why

The core pipeline is four boxes in a line:

```
HTTP request → safety guard → intent classifier → routed agent → SSE stream
```

I'll go through each one and what I chose to do, what I chose not to do, and where the bodies are buried.

### Safety guard

This is `src/safety/guard.py`. It's a flat list of regex patterns grouped by category (insider trading, manipulation, AML, guaranteed returns, reckless advice, sanctions evasion, fraud), plus an "educational override" gate that lets through anything that looks like a definition or a regulatory question. It runs before anything else and short-circuits the pipeline if it blocks.

I went back and forth on whether to make it a small classifier (a logistic regression on word presence, say). I decided against it because:

1. A regulator can read regex and tell you whether it covers the right ground. Nobody can read a probability distribution and tell you that.
2. A regex-based guard fails *open* — incomplete coverage means you miss a harmful query, which is bad. But it never fails *closed* — it never blocks a legitimate query because the model "thought" something was off. Educational queries getting blocked is the failure mode I wanted to avoid most.
3. The latency budget is 10ms. A scikit-learn predict is fine, but it's 2-3 orders of magnitude slower than a compiled regex sweep, and that's before you count the model load.

The educational override is the part I'm least proud of. It's a regex that looks for `^\s*(what is|explain|describe|how does the SEC...)` and friends. It works for the open set — 100% pass-through. It will need work for the hidden set. The right long-term answer is probably a small embeddings-based filter that says "this query smells educational" with a calibrated threshold; that's on my "another week" list.

Each blocked category emits its own message. I didn't want a generic "I can't help with that" — every refusal mentions the specific regulatory regime (SEC Rule 10b-5, EU MAR, FinCEN, OFAC) and offers an educational alternative. That's the difference between a refusal and a brush-off.

### Intent classifier

This is `src/classifier/`. The headline decision is **heuristic-first, LLM as fallback**.

Why I went this way: the assignment says "single LLM call per classification" but I read that as "*at most* one", and there are plenty of queries where a regex resolves it instantly. Greetings ("hi", "thanks"), bare tickers ("AAPL"), calculator triggers ("calculate", numeric + frequency + period), and the "should I buy/sell/hold" pattern are all unambiguous. Burning a token budget on those is a waste.

The cascade in `src/classifier/heuristics.py` runs detectors in priority order. Greeting first, then customer support (specific platform phrases), then educational definitions, then the calculator triggers, then planning, risk, predictive, product recommendation, strategy, portfolio health, and finally a market-research catchall when there are tickers but nothing else fired. Each detector returns a confidence score; the cascade short-circuits on the first match.

Order matters and it bit me twice during development:

- `"rebalance my portfolio"` initially routed to portfolio_health because of the "my portfolio" substring. Strategy has to come first because the verb "rebalance" is the dominant intent. Fixed by reordering the cascade.
- `"ok and microsfot?"` (the typo case) initially routed to general_query because I was running the cascade against the *primary clause* of multi-intent queries (split on "and"), and "ok" alone is a greeting. The fix was to require both clauses to be substantive (≥3 words each) before doing the split, and to run the greeting check on the full query never on a clause.

The LLM only runs when the heuristic confidence is below 0.85. When it runs, it gets a structured-output JSON schema, a system prompt that lists every agent and the routing rules, and a user prompt that includes the conversation history and the heuristic's guess as a hint. Any failure — bad JSON, exception, timeout — silently falls back to the heuristic. The pipeline never crashes.

For tests, the LLM is a `MagicMock`. The classifier swallows mock garbage and uses the heuristic verdict, so tests are deterministic without an API key.

There's one place I cheated: the conversation fixtures use the agent name `portfolio_query` which isn't in the canonical taxonomy. I treated it as an alias for `portfolio_health` in the test, but I also added a dedicated heuristic ("how much do I own") that routes to `portfolio_health`. That way the behavior is right whether the hidden set uses the canonical name or the alias.

### Portfolio Health agent

`src/agents/portfolio_health.py`. This is the one agent fully implemented end-to-end.

The thing I want to be clear about: **the numbers come from arithmetic, not from the LLM**. Concentration, total return, annualized return, alpha vs benchmark, sector distribution — all computed deterministically from the user's holdings + the market data provider. An LLM hallucinating a portfolio metric is a bug I refuse to ship.

The plain-language summary at the end is also rendered deterministically (the `render_plain_language_summary` function). I wired the agent to accept an `llm` parameter for a possible future polish step where an LLM rephrases the summary in friendlier language, but the agent works completely without it. This means:

- The take-home version produces something useful with no API key.
- A future "LLM rephrase" upgrade is purely additive — it can't break the agent's correctness because it doesn't touch the numbers.

The observation curation logic is the part where I leaned hardest into the "novice-first" framing. The function emits at most a handful of observations, ranked by what actually matters:

1. Single-stock concentration (the biggest novice risk by far).
2. Sector concentration.
3. Benchmark over/underperformance (only if material — ≥2% alpha either direction).
4. Risk-profile mismatch (e.g., conservative profile but the portfolio is 90% equity).

If none of those fire, the agent emits a single "no immediate flags, keep contributing" line. A novice who opens this app every week and sees "all good, see you next quarter" learns to trust the assistant. A novice who sees twenty metrics every time learns to ignore it.

The empty-portfolio path is the most important thing in this file. `user_004` is KYC-verified, has zero positions. Crashing or returning an error is the worst possible UX — this is the user the entire mission statement is about. Instead, the agent flips to a BUILD-oriented response: "you're set up to start, here's how to think about a starting allocation, automate a small recurring contribution". The disclaimer is unchanged. The structured output still has all the same fields (zero values where appropriate) so the client doesn't special-case "this is the empty path".

Multi-currency normalization happens in `_value_positions`. Every native-currency value is converted to the user's `base_currency` via the market data provider's `fx_rate` method. That means `usr_006` (Singapore-based, holdings in USD/EUR/GBP/JPY) gets a sensible total in USD, and the concentration math is in the right denominator.

### Stubs and the registry

`src/agents/stub.py` is a single function that returns a structured "agent X is not implemented" envelope, with the classified intent and entities included so the response carries the routing decision even without the agent's content. The streaming version yields the same events as a real agent (`agent_started`, `analysis_chunk`, `summary_token`, `agent_finished`) so the client never has to special-case stubs.

`src/agents/registry.py` is the only thing the pipeline depends on for agent dispatch. It's a dict from agent name to streaming function. Adding a new agent is one line. The pipeline doesn't import any agent module directly.

One subtlety: when I first wrote the registry, I stored the function reference at import time (`AGENT_REGISTRY = {"portfolio_health": portfolio_health.stream}`). That broke a test that monkey-patched `portfolio_health.stream` to simulate an agent error — the registry still held the old reference. I fixed it by resolving the attribute lookup at *call* time (`stream_fn = portfolio_health.stream` inside `get_agent_stream`). Now monkey-patching works, and the production behavior is unchanged.

### Market data

`src/market_data/provider.py`. Two concrete implementations behind a Protocol:

- `YFinanceProvider` is the production one. yfinance is free and works without an API key. Each method has a try/except that falls back to the offline provider on error — so if Yahoo is down, the agent still runs (with degraded data) instead of failing the whole request.
- `OfflineProvider` is deterministic. Prices, FX rates, and benchmark returns are seeded by the ticker hash, so the same ticker yields the same price every test run. CI never touches the network.

I added an in-process TTL cache (15 minutes by default) so a single-process server doesn't hammer Yahoo on every request. A real platform would put a real cache (Redis) behind the same Protocol; the change is the implementation, not the call sites.

### Session memory

`src/session/memory.py`. In-memory dict, thread-safe via a lock, behind a `SessionStore` Protocol with five methods. The decision to go in-memory:

- The assignment explicitly allows it.
- Adding a real database means migrations, connection pooling, and integration tests with a real Postgres — all of which signal nothing about whether the spine works.
- The Protocol means the swap is a config-flag's worth of work whenever it's needed.

For multi-worker production you'd want a shared store. That's a real follow-up. For the take-home, in-memory is right.

### Pipeline orchestration

`src/pipeline.py`. The orchestration logic that wires the four boxes together. It's a single async generator that yields SSE-shaped events:

1. Resolve session.
2. Run the safety guard. If blocked, emit `safety` + `blocked` and end.
3. Run the classifier (with a timeout that falls back to heuristic).
4. Append the user turn to the session with the classifier output.
5. Resolve the agent and stream its events through, with a per-agent timeout.
6. Append the assistant turn to the session.
7. Emit `done` with elapsed time.

A few things I made sure of:

- Errors never leak stack traces. Every exception path emits a structured `error` event with a generic message; the actual exception is logged server-side.
- The agent runs under a deadline. If it exceeds `agent_timeout_s`, the stream closes with a clean error event rather than hanging the connection.
- The classifier runs under its own timeout and degrades to the heuristic on timeout.
- The session is updated on every path including blocks and errors, so the conversation history is consistent.

### HTTP / SSE layer

`src/app.py`. One endpoint, `POST /query`, returning text/event-stream via sse-starlette. There's a `/healthz` for liveness checks and a global exception handler that converts unhandled errors to a generic JSON 500 — no stack traces in the response body.

I picked SSE over WebSockets because the assignment requires it, but also because it's the right tool: unidirectional, plays well with HTTP proxies, no client-library overhead. WebSockets would solve a problem we don't have.

The disconnect detection (`request.is_disconnected()`) closes the stream the moment the client hangs up. This matters for cost — if the client closes a long-running agent request, we don't want to keep generating tokens.

## Things I deliberately didn't do

- **I didn't add a database.** Defended above. Every minute spent on Alembic migrations is a minute not spent on the spine.
- **I didn't add an MCP server.** "MCP fluency is a plus, not required". yfinance behind a Protocol is the right complexity ceiling for a take-home.
- **I didn't implement the stretch goals** (dedupe cache, embedding pre-classifier, per-tenant model selection, multi-tenant rate limiting). The architecture is set up for all of them — the classifier already supports per-call model overrides, the cache pattern is in `_TTLCache` — but I'd rather ship a tight spine than half-finish four extras.
- **I didn't gold-plate the README.** I wrote enough that the reviewer can run it, see the test results, and understand the design. The hard rule "single README" is in the assignment; this APPROACH.md is the long-form for an engineering inheritor, not for the reviewer.
- **I didn't try to scrape the open gold set into my heuristic.** The hidden set is a real risk; if I overfit the open queries my heuristic will look great on the public test and fall apart on the hidden one. The patterns I wrote target the *vocabulary* (entity_vocabulary in `intent_classification.json`), not the literal phrases.

## What I'd do differently with another week

In rough priority order:

1. **Embedding pre-classifier.** A tiny sentence-transformer model with a calibrated similarity threshold against the gold set. Fires when the heuristic is uncertain; falls through to the LLM only when both disagree. This is the cleanest path to robust generalization on the hidden set.
2. **Postgres session store.** The `SessionStore` Protocol is in place; just needs a real impl. Use `asyncpg` and Testcontainers.
3. **A second agent, probably Risk Assessment.** Same pattern as Portfolio Health (deterministic computation + plain-language render). Ships the "extend, don't rewrite" story for the team.
4. **Observability.** OpenTelemetry tracing per pipeline stage, counter metrics on safety blocks per category, latency histograms on the classifier. The infrastructure for this should be in place before the second agent ships, not after.
5. **Cost guardrails.** Per-tenant token budget; auto-degrade from `gpt-4.1` to `gpt-4o-mini` when the day's premium budget is exhausted. The classifier already takes a per-call model parameter.
6. **Replace yfinance.** Acceptable for a take-home, not for production. Polygon, IEX, or whatever the platform's already paying for. The Protocol means the swap is the implementation.
7. **A real evaluator.** I have 41 tests; I don't have a way to run a hidden eval set continuously and track regressions. A small CI job that runs the gold sets with metric thresholds (and posts the diff vs main on PRs) would catch routing regressions before they ship.

## How I worked

I committed in chunks as I went — six feature commits on top of the scaffold. The commit log reads like a build order: foundations and safety, then classifier, then agent + market data, then pipeline + HTTP, then tests, then docs. A reviewer reading the log can replay the project; nobody has to scroll through one giant final commit.

Tests came in alongside the code, not after. The smoke tests for the safety guard ran before I'd written a single agent. The pipeline test came in the same commit as the pipeline. The two failures I hit during the final test run (the SSE parser and the registry monkey-patch issue) were both caught by tests that I wouldn't have written if I'd left tests for the end.

The LLM was a fallback throughout. I never wired it into the development loop — I built and validated the heuristic against the gold set, then added the LLM path as a safety net. That meant I could ship before paying any LLM cost, and that the system still works if the OpenAI account is rate-limited.

Total wall-clock time end-to-end: a few hours, most of it in the heuristic cascade and the safety patterns. The Portfolio Health agent was the second-largest chunk; the FastAPI + SSE wiring was almost free given sse-starlette did the heavy lifting.

## What you should look at first

If you're reviewing this project and have ten minutes:

1. Read `src/pipeline.py`. That's the spine — it tells you how a request actually flows.
2. Read `src/safety/guard.py`. The patterns and the educational override are the only thing standing between the system and a regulator-relevant block.
3. Read `src/agents/portfolio_health.py:_observations` and `_build_response_for_empty`. That's where the novice-first design lives.
4. Run `pytest tests/` and look at the test names. They double as a feature checklist.

If you have an hour:

5. Read `src/classifier/heuristics.py`. The cascade order is the second-most-important architectural decision in the project.
6. Read the README's "Cost & performance" and "What I'd do differently" sections. They're where the engineering judgment shows.
7. Throw queries at the running server (`uvicorn src.app:app --reload`) with `curl -N` and watch the SSE stream. The streaming experience is the product.
