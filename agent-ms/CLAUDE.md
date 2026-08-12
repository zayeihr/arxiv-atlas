# Agent-MS

LangGraph agent service that maintains a topic taxonomy owned by **Topic-MS**.
Agent-MS holds no taxonomy state of its own — it reads Topic-MS over HTTP,
asks Claude (via Bedrock) to reason about merges/splits/coverage-gaps, and
POSTs *proposals* back. A human (or policy) approves them; Topic-MS does the
actual DB writes on approve.

## Layout

- `app/graph.py` — the LangGraph orchestrator. All the LLM reasoning nodes and
  their **prompts live here as inline string literals** (there is no separate
  prompts module). Nodes: merge check, split check, coverage-gap/new_topic.
- `app/tools.py` — the **only** Topic-MS HTTP client. Each function maps to
  exactly one Topic-MS endpoint; docstrings here are the accurate contract
  reference (see the openapi caveat below).
- `app/scheduling.py` — cadence only (when each check runs), not proposal shape.
- `app/state.py` — `OrchestratorState`, `ProposedTopic` TypedDict, etc.
- `app/models/Proposal.py` — only the approve/reject *response* DTO
  (`ProposalResolution`). The proposal *body* is assembled as a raw dict in
  `app/tools.py:create_proposal`, not a model.

## Running

Standard `.venv` (venv layout — `.venv/Scripts/python.exe` on Windows):

```bash
.venv/Scripts/python.exe -m pytest -q
```

## The Topic-MS proposal contract (source of truth: `app/tools.py`)

`create_proposal` POSTs `/v1/proposals` with:

| field | merge | split | new_topic |
|---|---|---|---|
| `type` | "merge" | "split" | "new_topic" |
| `topicIds` | the two topics | the one topic | `[]` (empty) |
| `proposedTopics` | 1 `{label,description}` | 1 per sub-theme | 1+ |
| `justification` | reviewer-facing reasoning | ← | ← |
| `articleIds` | — (omit) | — (omit) | the low-confidence article ids |

**`articleIds` (new_topic only):** the low-confidence articles that triggered
the coverage-gap check. On approve, Topic-MS **reclassifies exactly these**
against the newly created topic — articles that now match it lose their
`claude_fallback` (low-confidence) flag; the rest keep it. Merge/split omit it:
Topic-MS derives their article set from `topicIds` server-side (merge moves +
rescores, split reclassifies).

### Why we send the whole fetched cluster, not Claude's `supporting_article_ids`

`CoverageGapVerdict.ProposedNewTopic` has a `supporting_article_ids` field, but
`_summarize_articles` (`app/graph.py`) does **not** put article ids in the
prompt — only title + summary. So any ids Claude returns are ungrounded
guesses. `coverage_gap_check` therefore forwards **every** id from the
`get_low_confidence_articles` fetch (`app/graph.py`, `article_ids = [a["id"]
...]`). Reclassifying an article that doesn't fit the new topic is a safe
no-op — it just stays flagged — so over-sending is harmless and correct.

If you ever want model-selected ids instead, you must FIRST add ids to the
prompt in `_summarize_articles`, then read `supporting_article_ids` through.

## Topic-MS endpoints Agent-MS uses (all under `/v1`)

`GET /topics/distribution`, `GET /topics/similar`, `GET /topics/{id}/sample`,
`GET /topics/{id}/coherence`, `GET /articles/low-confidence[?since=]`,
`GET|PUT /agent-schedule`, `POST /proposals`, `GET /proposals`,
`POST /proposals/{id}/approve`, `POST /proposals/{id}/reject`.

## `topic-ms-openapi.json` — keep it regenerated, not hand-edited

The vendored spec at the repo root is a generated artifact. It was previously
stale (missing `/v1/articles/low-confidence` + `/v1/agent-schedule`, and its
proposal schema used `proposedLabels` strings with `type` limited to
merge/split). It has been regenerated from the live Topic-MS app and now
matches the real contract (`proposedTopics` objects, `type` includes
`new_topic`, `articleIds` present).

Regenerate it (rather than hand-editing) whenever Topic-MS's API changes, from
the topic-ms repo:

```bash
DEPLOYMENT_ENV=TESTING SERVICE_NAME="Topic MS" python -c \
  "import json; from app.main import app; \
   json.dump(app.openapi(), open('../agent-ms/topic-ms-openapi.json','w'), indent=2)"
```

`app/tools.py` docstrings remain the authoritative day-to-day reference.

## Related: Topic-MS-side behavior (context for why the above matters)

On approve, Topic-MS keeps each article's stored classification cosine
(`confidence`) fresh with the topic it actually sits on:
- **split / new_topic** → re-runs the live classifier (`reclassify_articles`),
  re-stamping `classifiedBy`/`confidence`/`classifiedAt`.
- **merge** → direct-moves articles onto the merged topic (guaranteed
  membership) then recomputes their cosine against it
  (`recompute_confidence_against_topic`). NOTE: that recompute uses the Cohere
  embed-v4 vectors, a *different* scale from the live Atlas/Voyage
  `$vectorSearch` score — so the merged `confidence` is not directly comparable
  to a freshly-classified one, and the `CONFIDENCE_THRESHOLD` (Voyage-tuned) is
  deliberately NOT re-applied to flip the flag on merge.
