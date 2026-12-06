# Interview & Resume Prep

## Resume Bullets

- Architected a multi-agent research assistant using **LangGraph**, **Django REST Framework**, **Celery**, and **PostgreSQL**, decomposing topics into parallel web searches (`Send`) and atomic claim extraction before report synthesis.
- Reduced end-to-end report generation latency by `[X]%` (to `[X]s`) by parallelizing section-level drafting and per-section fact-checking with `Runnable.batch` while isolating each section to only its cited evidence.
- Built a sentence-level verification and surgical patch loop (`reviser` + `output_guard`) with human-in-the-loop `interrupt()` checkpoints, cutting ungrounded claims by `[X]%` on a 20-case evaluation suite (`eval/cases.json`).
- Productionized the API with optional token auth and owner-scoped isolation, Redis-backed atomic review/retry locks, topic-level report caching, per-IP/per-user throttling, thread-safe token/cost accounting, Docker Compose, and GitHub Actions CI.

## 60-Second Pitch

> "I built an Agentic Research Assistant using LangGraph, Django, Celery, and Postgres. When a user submits a topic, an input guardrail filters out prompt injections and off-limits requests before spending any search budget. An orchestrator splits the topic into 4 to 6 research questions, fans out parallel Tavily searches, and an analyst extracts atomic claims bound to exact source URLs. Instead of letting the writer see raw web pages, it drafts sections in parallel from only those claims. Then a parallel fact-checker compares each sentence against its cited source, and a surgical reviser patches only the flagged sentences—refusing deletions and bounding retries. Finally, an output guardrail rebuilds the References list in code and pauses at a LangGraph `interrupt()` backed by Postgres checkpoints so a human can approve or reject with feedback via the REST API or demo UI."

---

## Likely Interview Questions

### 1. Why LangGraph instead of a plain Python loop or another framework?
LangGraph gives us a typed shared state (`AppState`), native fan-out/fan-in (`Send` with an `operator.add` reducer on `sources`), cyclic edges for the `fact_checker -> reviser` loop, and first-class `interrupt()`/`Command(resume=...)` persistence backed by `PostgresSaver`. That makes pausing for human review across separate Celery worker invocations straightforward without building a custom state machine.

### 2. How do `interrupt()` and Postgres checkpoints work across Celery tasks?
`run_research` invokes the graph with a `thread_id` in `configurable`. When execution reaches `human_gate`, `interrupt()` checkpoints the full `AppState` to Postgres (`langgraph-checkpoint-postgres`) and exits cleanly. Later, `POST /api/research/<id>/review/` enqueues `resume_research`, which calls `graph.invoke(Command(resume=...), config)`. LangGraph loads the checkpoint for that `thread_id`, replays `human_gate` from the top (which is why everything above `interrupt()` must be side-effect free), and routes either to `END` or back to `writer`.

### 3. How are citations kept honest from search to final report?
Three layers: (1) `analyst` binds each claim to a `source_url` and drops any claim whose URL wasn't retrieved for that subtask; (2) `writer` only sees claims (never raw web text) and cites `[n]`; (3) `output_guard` strips any model-written References section and rebuilds `## References` in Python from the actual `[n]` numbers cited in the body, warning if any `[n]` is out of range.

### 4. How do the input, source, and output guardrails work?
- **Input (`input_guard`)**: Enforces length (5–300 chars) and regex `INJECTION_PATTERNS` before calling `topic_llm` to reject chit-chat, commands, or unsafe topics.
- **Source (`tools.py`)**: Whitespace-normalizes and caps scraped snippets at 1,500 chars, skips pages matching `INJECTION_PATTERNS`, and wraps content in `<source>` tags treated as untrusted data.
- **Output (`output_guard`)**: Strips URLs before running email/phone PII regexes (so digits in URLs don't trigger false positives), validates citation indices, surfaces unresolved fact-check issues as warnings, and rebuilds References in code.

### 5. Why surgical patches (`_apply_patch`) instead of regenerating the whole draft?
Regenerating the entire report on every fact-check failure is slower, more expensive, and risks introducing new hallucinations in sentences that were already accurate. `_apply_patch` matches flagged sentences by words (ignoring `[n]` markers and trailing periods), replaces all occurrences, refuses empty replacements (no silent deletions), and caps rounds at `MAX_REWRITES = 2` (ending early if nothing applies).

### 6. How is the fact-checker evaluated?
`eval/cases.json` contains 20 hand-written cases covering changed numbers, dropped/changed time frames, changed scope, uncited facts, facts not in source, and valid paraphrases that must *not* be flagged. `eval/run_checker_eval.py` imports `check_sections` directly and reports precision, recall, and per-type recall to `eval/RESULTS.md`. It is kept out of CI because it requires a live `OPENAI_API_KEY`.

### 7. How do locks keep the review and retry endpoints from resuming twice?
Both `POST /review/` and `POST /retry/` use Redis `cache.add(key, 1, 300)` as an atomic check-and-set lock (`review_lock:{thread_id}` and `retry_lock:{thread_id}`). Concurrent requests receive `409 Conflict`. While `review_lock` is held, `research_status()` also reports `running` instead of `awaiting_review`. The Celery task releases the lock in a `finally` block.

### 8. How do optional authentication, ownership scoping, and throttling work?
When `REQUIRE_AUTH=true`, `OptionalAuthPermission` enforces DRF `TokenAuthentication` on every endpoint, `ResearchRun.owner` is set to `request.user`, and queries filter by `owner=request.user`—returning `404` (not `403`) for another user's `thread_id` to avoid leaking existence. `GET /api/research/` also returns `404` when `REQUIRE_AUTH=false`. `POST /api/research/` applies `ResearchStartAnonThrottle` (`5/hour`) for anonymous requests and `ResearchStartUserThrottle` (`20/hour`) for authenticated users.

### 9. How are token usage and estimated cost tracked?
`UsageCallback` (a thread-safe `BaseCallbackHandler` using `threading.Lock`) is passed via `config["callbacks"]` into every `graph.invoke`, so it captures token counts across parallel `batch` calls too. After each task, `_sync_run` atomically increments `prompt_tokens`, `completion_tokens`, and `estimated_cost_usd` on `ResearchRun` using Django `F()` expressions.

### 10. How did you cut latency, and what trade-off did that introduce?
`writer` drafts the executive summary and each subtask section in parallel via `llm.batch`, and `fact_checker` splits the draft on `## ` headings and checks each section in parallel via `checker_llm.batch` (sending only the evidence for the `[n]` sources that section cites, with `return_exceptions=True`). The trade-off is that sections are checked independently, so cross-section contradictions are no longer caught.

### 11. How does topic report caching work, and why do cache hits still count toward the throttle?
`topic_cache_key` hashes the lowercased, whitespace-collapsed topic with SHA-256. When a run becomes `approved`, `_sync_run` caches `{report, warnings}` for `REPORT_CACHE_TTL` (default 24h). On `POST /api/research/`, a cache hit returns `200` with `from_cache: true` without enqueueing a Celery task (unless `"refresh": true` is passed). DRF evaluates throttles before `post()`, so cache hits still count toward rate limits and protect the endpoint from abuse.

### 12. How does the retry endpoint handle failures before vs after the first checkpoint?
`retry_research` inspects `get_graph().get_state(thread_config(thread_id))`. If a checkpoint exists (`snap.values` or `snap.next` is non-empty), it calls `graph.invoke(None, config)` to resume from the last saved node. If it failed before the first node wrote a checkpoint, it restarts from `{"topic": run.topic}`.

### 13. Why is `ResearchRun` a mirror while LangGraph checkpoints remain the source of truth?
LangGraph's `PostgresSaver` owns the graph execution state, interrupts, and resume history. `ResearchRun` mirrors `status`, `error` (class name only), `topic`, `owner`, and `usage` so Django can list a user's runs, enforce ownership, and aggregate token costs via ORM queries without deserializing checkpoint blobs.

### 14. What are the main limitations of this system?
- `fact_checker` is an LLM comparing against 1,500-char snippets, not full web pages or ground truth.
- Cross-section contradictions are not checked after parallelizing `fact_checker`.
- `reviser` stops after `MAX_REWRITES = 2` rounds; remaining issues become warnings at `human_gate`.

### 15. What would you do next?
Run `eval/run_checker_eval.py` and `scripts/benchmark.py --save` against real APIs to establish baseline precision/recall and latency numbers, add a lightweight cross-section consistency pass over just the section summaries, and stream node progress over SSE/WebSockets instead of 3-second polling.
