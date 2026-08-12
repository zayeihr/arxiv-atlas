# Agent MS — The Build Journey

A narrative of how this service came together: what we built, what broke, how we
worked around it, and *why* each decision was made. Written for someone new to the
project (and to SWE) so the reasoning is as visible as the result. It's the sibling
of Topic MS's journey doc — where that one *owns* the taxonomy, this one is the
*brain* that decides how the taxonomy should change.

---

## What this service is

Agent MS keeps a topic taxonomy healthy over time. Topic MS invents a taxonomy (cold
start) and owns the data; but taxonomies **drift** — two topics converge until
they're really one, or a topic swells until it's secretly three topics wearing a
trench coat. Agent MS is the agent that spots those cases, reasons about them with
Claude, and files **merge** / **split** proposals for a human to approve or reject.
Nothing it decides touches the real taxonomy until a person clicks Approve.

The single most important design fact: **Agent MS has no database of its own.** Every
fact about the taxonomy is fetched live from Topic MS over HTTP; every write is a
proposal handed back to Topic MS. Agent MS is pure orchestration and reasoning — a
stateless brain bolted onto Topic MS's memory.

The build grew in arcs, mirroring the topic-ms doc: first the **reasoning graph**
(discover candidates → reason → propose), then the **HTTP surface** that lets a human
and a dashboard drive it, then the **operator experience** (batch approvals, a review
UI). As before, this reads as much a story of blockers and design forks as of
features.

---

## Arc 0 — The shape decision: why a graph, and why LangGraph

Before any code, the core question: this is a multi-step reasoning job (look up
candidates, gate them cheaply, sample articles, ask Claude, file a proposal) that
fans out over *many* candidates at once. Two honest options:

- **A plain async loop** — simple, but every candidate marches through the same
  hardcoded sequence, and adding a gate or a branch means threading more `if`s
  through one long function.
- **A state graph (LangGraph)** — nodes and edges, with conditional routing and
  native fan-out. More machinery up front, but the control flow *is* the diagram,
  and concurrent candidates are a first-class feature rather than something you
  bolt on with `asyncio.gather` and hope.

We chose **LangGraph**, and the payoff shows up in [app/graph.py](app/graph.py): the
orchestrator does only the cheap, code-only discovery and gating, then fans out via
`Send` to one **merge subgraph** per similar pair and one **split subgraph** per
oversized topic. Each subgraph owns the expensive work (memory check, article
sampling, the Claude call) and writes exactly one `CandidateResult` back into a
shared `results` channel.

```
ORCHESTRATOR ──(Send)──> MERGE subgraph   (one per similar pair)
             └─(Send)──> SPLIT subgraph   (one per oversized topic)
```

**Rationale for the split of labor:** keep the orchestrator honest — it only ever does
work that's free (arithmetic on counts, set logic). Anything that costs a network
round-trip or a Bedrock call lives inside a subgraph, gated behind a cheap check. That
way a pass over 100 topics doesn't fire 100 Claude calls; it fires them only for the
handful that clear the gates.

### The reducer detail that makes fan-out safe

Because subgraphs run **concurrently** via `Send`, several of them try to append to
`results` (and `tool_log`) at the same time. LangGraph's default channel behavior is
last-write-wins — which would silently *drop* all but one subgraph's outcome. The fix,
in [app/state.py](app/state.py), is to type those fields as
`Annotated[list[...], operator.add]` so LangGraph *merges* concurrent updates instead
of overwriting them. This is subtle and easy to get wrong: without the reducer the
graph runs fine, tests on a single candidate pass, and you only notice results
vanishing under real fan-out. We annotated them from the start precisely because the
bug is invisible until load.

---

## Arc 1 — The reasoning graph

### The HTTP client: deliberately boring

[app/tools.py](app/tools.py) is one thin async httpx wrapper per Topic MS endpoint —
`get_distribution`, `get_similar`, `get_sample_articles`, `get_intra_topic_coherence`,
`create_proposal`, `list_proposals`, `check_merge_history`, `approve_proposal`,
`reject_proposal`. Each unwraps the `{"data": ...}` envelope and returns plain
dicts/lists. **Rationale:** this is the one place that knows Topic MS's wire format, so
the graph never sees an envelope or a raw `httpx.Response`. Keeping it dumb keeps the
interesting logic testable without a network.

One decision that looks trivial but wasn't: the **timeouts**. Read/discovery calls get
a generous 30s (`_TIMEOUT`), but *approve* gets a completely different ceiling —
`_RESOLVE_TIMEOUT = httpx.Timeout(300.0, connect=10.0)`, with the read timeout
effectively "wait as long as it takes." **Why:** approving a proposal is a heavy write
on Topic MS's side — it creates the new topic(s), deletes the old, and **reclassifies
every affected article, one Bedrock call each**. A split of a large topic legitimately
runs for minutes. A 30s timeout would make correct approvals look like failures. But
`connect` stays short (10s) so we still fail fast against an *unreachable* Topic MS —
we wait a long time for slow work, not for a dead host.

### Two gates in code, expensive reasoning behind them

The orchestrator ([graph.py](app/graph.py) `orchestrator`) discovers two kinds of
candidate and gates each one *before* spending anything:

- **Merge candidates:** `get_similar(threshold=0.85)` — topic pairs whose embeddings
  are cosine-similar above `MERGE_SIMILARITY_THRESHOLD`. High similarity is *necessary
  but not sufficient*; it's just what earns a pair the right to be reasoned about.
- **Split candidates (Gate 1, pure code):** a topic is split-eligible only if its
  article count is **at/above the 90th percentile AND ≥ `SPLIT_ABSOLUTE_FLOOR`**
  (`_split_candidates`). The percentile catches "unusually large *for this taxonomy*";
  the absolute floor stops a tiny corpus (where the 90th percentile might be 12
  articles) from proposing splits of topics that are simply the biggest of a small
  bunch. Both must hold. The `"unclassified"` bucket is explicitly excluded — it isn't
  a real topic and must never be "split."

**Why a nearest-rank percentile specifically:** we compute
`rank = ceil(P/100 * N)` and take the value at that 1-indexed rank, rather than
interpolating. On a small, lumpy set of counts, interpolation invents a threshold
that no real topic sits near; nearest-rank always lands on an actual observed count,
which is easier to reason about and defend.

### The de-conflict problem: no topic operated on twice

A genuinely nasty edge case surfaced from thinking about what happens *after*
approval. Suppose topic `X` is in a high-similarity merge pair `(X, A)` **and** it's
also the biggest topic, so it's a split candidate. If we propose both, and a human
approves the merge (which **deletes** `X`), the split proposal now points at a topic
that no longer exists — Topic MS either errors or, worse, creates a bad overlapping
topic.

This is the *exact* class of bug Topic MS's own journey hit ("the count went the wrong
way: double-merge"). We'd rather it never reach a proposal. So `_dedupe_candidates`
enforces **each topic takes part in at most one operation per pass**:

- Merge pairs are kept **greedily in Topic MS's order** (highest similarity first); a
  pair is dropped if either topic was already claimed.
- A split is dropped if its topic was claimed by a kept merge — you can't split
  something a merge is about to delete.

Crucially, **every drop is logged**, and the orchestrator's `tool_log` records both
the raw count and the kept count (`"3 pair(s) above threshold; 2 kept after
de-conflicting"`). This is the topic-ms lesson "no silent caps" applied preventively:
truncation that isn't logged reads as "we considered everything" when we didn't.

**Rationale for greedy-by-similarity:** when two merges collide on a shared topic, the
higher-similarity pair is the better bet, and Topic MS already returns pairs
highest-first — so "keep the first one that claims a topic" *is* "keep the most
confident merge" for free, no re-sorting.

### The merge subgraph: memory first, then money

The merge subgraph ([graph.py](app/graph.py), `merge_check_history` →
`merge_sample` → `merge_reason` → `merge_propose`/`merge_reject`) is ordered around a
single principle: **the cheapest disqualifier runs first.**

1. **`merge_check_history` — memory before anything.** Before sampling a single
   article or calling Claude, we ask Topic MS: was this exact pair *already rejected*
   in a prior proposal? If yes, we short-circuit straight to `merge_skip` — no
   sampling, no Claude, no new proposal. **Why this matters:** without it, every pass
   would re-propose the same rejected merge forever, and a human would re-reject it
   forever. This is the durable-memory idea from Topic MS's Arc 3 ("the agent
   re-proposed the same merge ~8×") — except here it's enforced *on the agent side,
   before proposing*, which is exactly the "real cure" that doc identified. The
   rejection record on Topic MS is never deleted, which is what makes it a reliable
   memory to check against.
2. **`merge_sample`** fetches ~10 real articles per side.
3. **`merge_reason`** asks Claude (structured output, `MergeVerdict`) whether the two
   topics are *genuinely the same topic* — with an explicit instruction that **similar
   labels are NOT sufficient; the article content must overlap**. It weighs each
   topic's existing description alongside the sampled articles, and if it merges them,
   writes a **fresh** description rather than concatenating the two old ones.
4. On yes → `merge_propose` files a `merge` proposal; on no → `merge_reject` logs the
   reasoning and files nothing.

**Why "content, not labels" is hammered so hard:** this is the precise failure Topic
MS's Arc 3 documented — "Apple (fruit)" and "Apple (company)" have near-identical
labels and high embedding similarity but must never merge. High similarity got the
pair *into* the subgraph; Claude reading actual article content is what keeps a bad
merge *out*. The test `test_merge_rejected_when_claude_disagrees` pins exactly this
case.

### The split subgraph: a second gate that saves Claude calls

The split subgraph adds **Gate 2** before reasoning: `split_coherence` fetches the
topic's intra-topic coherence, and `split_after_coherence` only proceeds to sampling
if coherence is **measurable AND below `SPLIT_COHERENCE_THRESHOLD` (0.55)**. A tight
(coherent) topic doesn't need splitting; an *unmeasurable* one (fewer than 2 embedded
articles) can't be reasoned about, so it's skipped with a distinct, honest reason
rather than guessed at.

Only topics that are both big (Gate 1) *and* internally incoherent (Gate 2) reach
Claude, which is asked (`SplitVerdict`) to find **2–4 stable sub-themes** — and to
return `stable_split=False` if the articles are "a single fuzzy blob with no clean
split." **Rationale:** this is the same discipline as the merge side — two cheap gates
in code, then one expensive judgement, and Claude is given explicit permission to say
"no." A split that isn't stable is worse than no split.

### Structured output instead of prompt-parsing

Both reasoning nodes use `_get_llm().with_structured_output(Model)` with pydantic
models (`MergeVerdict`, `SplitVerdict`, `SubTheme`). **Why:** the alternative — asking
Claude for JSON and parsing the string — is exactly the fragile pattern that bites
under throttling and model drift. Structured output makes the *shape* a contract the
SDK enforces, so a node either gets a valid `MergeVerdict` or raises; the graph never
has to defensively parse.

A field worth calling out: `proposedTopics` carries **label + description per new
topic**, not just labels. This is a direct inheritance of Topic MS's Arc 3 lesson
("proposedLabels → proposedTopics: descriptions had nowhere to live"). Because the
description is what Topic MS *embeds* for future matching, each new topic must carry
its own generated description — so Claude writes one in `merged_description` /
`SubTheme.description`, and the graph forwards it verbatim. The tests
(`test_merge_proposed_when_claude_agrees`, `test_split_proposed_when_incoherent_and_stable`)
assert `proposed_topics` shape *and* assert `"proposed_labels" not in kwargs`, so the
old broken shape can never quietly come back.

### The Bedrock auth onion — the same three layers, forewarned

Topic MS's journey catalogued three distinct Bedrock auth failures. Because we'd read
that doc, Agent MS was built to avoid all three from the first commit — the comments in
[graph.py](app/graph.py) and [settings.py](app/configs/settings.py) are essentially
scar tissue transplanted from Topic MS:

1. **Bearer token, not access/secret pair.** The `ABSK…` token is a Bedrock API key.
   `ChatBedrockConverse` + botocore consume `AWS_BEARER_TOKEN_BEDROCK` directly; we
   never split it on `+`.
2. **Versioned model ID.** `BEDROCK_MODEL_ID` is a full inference-profile id
   (`us.anthropic.claude-opus-4-8`), not a bare short name that Bedrock rejects.
3. **`.env` loads into the Settings object, not `os.environ`.** This is the one that
   *looks* fixed but isn't: pydantic-settings reads `.env` into the `Settings`
   instance, but **botocore reads the token from `os.environ`** — two different
   places. So `_get_llm()` explicitly bridges it:
   `os.environ["AWS_BEARER_TOKEN_BEDROCK"] = AWS_BEARER_TOKEN_BEDROCK` (only if not
   already set in the real environment, so a real env var always wins). Without this,
   the client builds fine and then dies at first call with "could not resolve
   credentials" — exactly Topic MS's layer 3.

`_get_llm()` is `@lru_cache(maxsize=1)` so the client is built once and reused across
every subgraph invocation in a pass. And **no sampling params** (temperature/top_p)
are set — current Claude models on Bedrock reject them, and adaptive thinking handles
reasoning depth. All of this is "understand before changing working code" applied in
advance: we paid the understanding cost once, in Topic MS, and spent it here.

### The offline test story

The whole graph is tested with **zero network and zero Bedrock**
([tests/test_graph.py](tests/test_graph.py)). Every tool and the LLM factory are
patched in the `app.graph` namespace (because that's where the graph imported them),
and `_fake_llm` mirrors the real `_get_llm().with_structured_output(M).ainvoke()`
chain so a fake verdict flows through the real routing. The tests exercise the actual
gating and aggregation, not a mock of it:

- healthy taxonomy → no results, no proposals;
- previously-rejected merge → `skipped` with **no sampling, no Claude, no proposal**
  (asserts the memory gate runs before any spend);
- Claude agrees / disagrees → proposed / rejected;
- big-but-coherent → skipped without Claude; big-and-incoherent-and-stable → proposed;
- `_dedupe_candidates` and `_split_candidates` unit-tested in isolation.

There's also [smoke_test.py](smoke_test.py): an offline wiring check that patches the
two discovery calls to empty and confirms the graph compiles and reaches the healthy
summary — a fast "does it even assemble" gate separate from the behavioral tests.

**Rationale:** the expensive, flaky dependencies (Topic MS, Bedrock) are exactly the
things you don't want in a unit test. Patching at the import site keeps the *logic*
under test fully offline, so a green suite means the gating and routing are correct
regardless of what the network is doing.

---

## Arc 2 — The HTTP surface (from script to service)

The graph started life as [app/run.py](app/run.py): a `main()` that builds the graph,
runs `ainvoke({})` once, and prints a human-readable report — pairs/topics evaluated,
proposals created, and every skip *with its reason*. This is what a scheduler (cron,
Airflow, a manual trigger) calls. It's the honest minimum: one pass, one report.

But a pass makes many sequential Bedrock calls and takes tens of seconds — far longer
than an HTTP request should hang open. So Arc 2 wrapped it in the **fire-and-forget**
pattern, the same shape Topic MS used for cold start:

- `POST /v1/passes` → [passes_v1.py](app/controllers/passes_v1.py) returns **202** with
  a `run_id` immediately; the pass runs in the background.
- `GET /v1/passes/{run_id}` → polls status (`running` / `completed` / `failed`), and
  once done returns the same summary text plus the structured `results`.

The background machinery is [pass_service.py](app/services/pass_service.py): an
in-memory `_runs` registry keyed by `run_id`, and an `asyncio.create_task` that runs
the pass and records the outcome (including a captured `error` string on failure, so a
crash surfaces to the poller instead of vanishing into a task nobody awaited).

**Known, deliberately-accepted caveat:** the registry is **process-local and not
durable** — a restart loses in-flight runs, and in a multi-replica deployment a poll
could hit a replica that never saw the run. The module docstring says so explicitly and
points at "durable run history is the job of the Mongo-persistence work." This is the
same honest deferral Topic MS made ("job status is in-memory… a real task queue like
Celery/ARQ would fix that"). We chose to ship the useful thing and *document* the sharp
edge rather than gold-plate a maintenance job that a human triggers by hand.

### Resolving proposals: mapping Topic MS's one-shot 404

[proposal_service.py](app/services/proposal_service.py) forwards approve/reject to
Topic MS. Agent MS holds no taxonomy state, so approving is literally one call to Topic
MS's approve endpoint (which does the create-delete-reclassify). The one bit of real
logic: Topic MS **404s if the proposal isn't currently `pending`** — and "unknown id"
vs "already resolved" are indistinguishable from the outside. We catch that specific
`httpx.HTTPStatusError`, and *only* a 404, and translate it into a clean FastAPI
`HTTPException` with a message that names both possibilities; any non-404 error
re-raises untouched. The tests
([test_proposals.py](tests/test_proposals.py)) pin exactly this: 404 → clean 404 with
"no longer pending" in the detail; 500 → propagates.

**Rationale:** the caller deserves a 404 that means "there's nothing pending to act
on," not the generic 400 the raw httpx error handler would emit. But we're careful to
map *only* the one status we understand — swallowing all errors into 404 would hide a
real Topic MS outage behind a misleading "not found."

---

## Arc 3 — The operator experience

A working API isn't a usable system. Arc 3 is about the humans who actually run this.

### Batch approvals — because approving is slow

Approving one proposal triggers Topic MS's minutes-long reclassify. Approving a queue
of them one-at-a-time-and-wait is miserable. So
[batch_service.py](app/services/batch_service.py) +
`POST /v1/proposals/batch-approve` let a reviewer submit many ids at once; the service
approves them **sequentially in the background** and tracks per-proposal status
(`pending → approving → approved/failed`), which the dashboard polls via
`GET /v1/proposals/batch/{batch_id}`.

Two decisions carry the weight here:

- **Sequential, not parallel — on purpose.** Topic MS's approve is
  delete-then-reclassify, and concurrent approvals risk operating on
  overlapping/just-deleted topics — the very double-operation hazard `_dedupe_candidates`
  guards against within a pass, now guarded again at approval time. This is documented
  right in [Batch.py](app/models/Batch.py). One at a time is the safe order.
- **A failed item doesn't kill the batch.** `_execute_batch` catches a clean upstream
  `HTTPException` (e.g. a 404 not-pending) *and* any unexpected `Exception`
  separately, marks that one item `failed` with its error, and **keeps going**. The
  failure is retained so the reviewer can retry just that proposal. The tests
  ([test_batch.py](tests/test_batch.py)) prove all three paths: all-approved, a middle
  failure that doesn't stop the rest, and an unexpected error still marked failed.

Same durability caveat as passes, same honest docstring: process-local, lost on
restart, "acceptable for a manually-driven review action."

### Two review UIs, for two audiences

- **A zero-dependency server-rendered page** at `GET /review`
  ([review.py](app/controllers/review.py)) — a single self-contained HTML string, no
  framework, no build step. It lists pending proposals as cards with Approve/Reject
  buttons, and **the human never sees or types a proposal id**: each card carries its
  own. Two details betray real care: it derives its API base from
  `window.location.pathname` so it works whether served at `/review` locally or
  `/template/review` behind an ingress; and it HTML-escapes every interpolated field
  (`esc()`) so a topic label with a `<` in it can't break the page. **Why ship this at
  all when there's a dashboard?** It's the fallback that works with nothing installed
  but a browser — the "prove the API is usable as its own client" artifact, echoing
  Topic MS's "testing an API as its own client."
- **A Streamlit operator dashboard** ([dashboard/app.py](dashboard/app.py)) — the rich
  one, driving *both* services from one page: cold start / import / push articles on
  Topic MS, trigger-and-poll a pass on Agent MS, and a full review tab with
  before→after rendering, per-card samples, checkbox batch selection, and live batch
  status.

The dashboard is where the messiest real-world lessons live:

- **Streamlit reruns the whole script on every click.** Naively, ticking a checkbox
  would re-fetch the pending queue over HTTP every time and freeze the UI for that
  round-trip. So `_pending_proposals` and `_topic_sample` are `@st.cache_data` with
  short TTLs; reruns are network-free, and we `.clear()` the cache explicitly when we
  *want* a refresh (after approve/reject/batch-submit). This is a genuine gotcha that
  only shows up when you actually click around a live board.
- **A client timeout is not a server failure.** `_call` prefixes read-timeout errors
  with `"TIMEOUT:"` so callers can tell "we stopped waiting" apart from "the server
  said no." `_resolve_proposal` leans on this: if an approve times out client-side, the
  reclassify has *very likely still succeeded server-side*, so instead of crying
  failure we tell the user "still processing" and refresh — a resolved proposal drops
  off the pending list on its own. This directly mirrors the topic-ms theme of not
  treating a slow-but-successful operation as an error.
- **`sourceTopics` snapshot, with a fallback.** A merge *deletes* its source topics on
  approve, and there's no `GET /topics/{id}` — so for a *resolved* proposal you can
  never look up what it changed. `_render_old_topic` prefers the label/description
  snapshot Topic MS freezes onto the proposal at creation time (`sourceTopics`), and
  falls back to previewing by sample article titles only for older proposals that
  predate that field. This is Topic MS's Arc 3 `sourceTopics` fix consumed from the
  client side — the snapshot exists precisely so the reviewer sees *what* they're
  approving, not just opaque UUIDs.
- **One HTTP helper, consistent errors.** Every call goes through `_call` →
  `_unwrap` → `_result`, so a Topic MS error and an Agent MS error render the same way
  and the server's own message is surfaced when it has one.

One deliberate *omission*: the dashboard does **not** expose Topic MS's
`POST /v1/topics/embeddings`. A comment says why — it's a backend/testing operation,
not an operator action. Choosing what *not* to put on the board is part of the design.

---

## Config: what Agent MS owns vs. what it borrows

A small but real boundary decision lives in
[constants.py](app/configs/constants.py) / [settings.py](app/configs/settings.py):
the **taxonomy thresholds belong to Agent MS, not Topic MS.**
`MERGE_SIMILARITY_THRESHOLD` (0.85), `SPLIT_PERCENTILE` (90),
`SPLIT_COHERENCE_THRESHOLD` (0.55) are hardcoded constants — they're policy the agent
enforces, and Topic MS neither knows nor cares about them.

`SPLIT_ABSOLUTE_FLOOR` is the exception: it's an **env var** (default 80) so it can be
retuned without a redeploy. **Rationale:** the floor is the one threshold most likely
to need tuning against a live corpus as it grows — making it an env var means an
operator can nudge it in response to real data without a code change and deploy cycle.
The other thresholds are stabler policy, so they stay in code where they're
version-controlled and reviewed.

---

## Recurring themes

- **Cheapest disqualifier first.** Every subgraph is ordered so the free check
  (memory, then a code gate) runs before the paid one (sampling, then Claude). A pass
  over a big taxonomy stays cheap because most candidates die at a gate.
- **Similarity gets you in the door; content decides.** High embedding similarity only
  earns a pair a Claude call; the actual article content — not the labels — is what
  approves or kills a merge. This is the "Apple fruit vs. Apple company" lesson, built
  in from the start.
- **No topic operated on twice per pass.** Merges delete topics, so overlapping
  candidates are de-conflicted *before* they become proposals — and every drop is
  logged, never silent.
- **Propose, never mutate.** Agent MS files proposals; only a human approval (forwarded
  to Topic MS) ever changes the taxonomy. The whole service is safe to run
  speculatively.
- **A client timeout is not a server failure.** A slow approve has probably succeeded;
  the UI says "still processing" and refreshes rather than reporting a false failure.
- **Inherit the other service's scars.** The Bedrock auth onion, the
  `proposedTopics`-with-descriptions shape, the durable-rejection memory, the
  `sourceTopics` snapshot — all were solved painfully in Topic MS first. Reading that
  journey meant Agent MS avoided each one before it could bite.
- **Ship the useful thing; document the sharp edge.** In-memory run/batch registries
  aren't durable, and the docstrings say exactly that and point at the future fix —
  rather than either pretending they're durable or over-building a task queue for a
  human-triggered job.
