# arXiv Atlas

A self-maintaining topic map of arXiv. Ingests new submissions in chosen categories,
embeds abstracts, and clusters them into a taxonomy that updates as the literature
moves — so instead of a flat chronological feed you see which areas are active, what's
new inside each, and when a genuinely new cluster forms.

Built for research reading groups. Serves weekly digests to Singapore Youth AI and the
Duke AI Safety Initiative via Discord.

**Architecture:** FastAPI ingestion service, RabbitMQ task queue, embedding-based
clustering with an LLM fallback for edge cases, MongoDB persistence, containerised and
deployed with observability instrumentation.

## Why

arXiv publishes hundreds of ML papers a day. A chronological listing tells you what
came out; it doesn't tell you where the field is moving. Sorting by date treats a
fifteenth incremental paper on a saturated benchmark exactly like the first paper of a
new subfield.

The useful question isn't "what's new today" but "what's *concentrating*" — which areas
are absorbing submissions, which have quietly split into three distinct conversations,
and which papers don't fit anywhere yet. That last group is the interesting one, and a
feed structurally cannot show it to you.

So the taxonomy isn't fixed. It's a live object that gets revised as the corpus argues
with it.

## How it works

```
     arXiv API                            ┌─────────── agent-ms ───────────┐
   (new submissions)                      │  reads the taxonomy, proposes  │
         │                                │  changes, mutates nothing      │
         ▼                                └────────────────────────────────┘
   ┌───────────┐    RabbitMQ    ┌──────────┐          ▲              │
   │  ingest   │ ─────────────> │ topic-ms │ ─────────┘   proposals  │
   └───────────┘  q.articles-   │          │ <───────────────────────┘
                   for-topic    └──────────┘             (human approves)
                                     │
                              MongoDB Atlas
                          papers + taxonomy + proposals
                                     │
                                     ▼
                            weekly Discord digest
```

1. **Ingest.** New submissions in the tracked categories are fetched and published onto
   `q.articles-for-topic`.
2. **Classify** (`topic-ms`). Each paper's abstract is matched against the current
   taxonomy using MongoDB Atlas `$vectorSearch` over an auto-embedding index (Voyage
   `voyage-4-large`, 1024-dim, cosine). A match is accepted only if it clears
   `CONFIDENCE_THRESHOLD` (0.73).
3. **Fall back.** Below that threshold, Claude on AWS Bedrock picks from the full topic
   list. If it still doesn't fit, the paper is **flagged low-confidence rather than
   force-fit** — see the design notes; this is the mechanism that lets new areas appear.
4. **Cold start.** With an empty taxonomy, the categories are induced from the corpus
   itself: embed the papers, cluster them, label each cluster with Claude.
5. **Maintain** (`agent-ms`). On a self-scheduled cadence, a LangGraph `StateGraph`
   finds candidate revisions and fans out via `Send` to one subgraph per candidate:

   ```
   ORCHESTRATOR ──(Send)──> MERGE subgraph    (one per over-similar topic pair)
                ├─(Send)──> SPLIT subgraph    (one per oversized topic)
                └─(Send)──> COVERAGE GAP      (over the low-confidence pool)
   ```

6. **Approve.** Each subgraph files a *proposal*. A human accepts or rejects it in the
   dashboard, and only then does `topic-ms` write — recreating memberships and
   rescoring affected papers.
7. **Digest.** The week's papers, grouped by the current taxonomy and led by whatever
   actually moved, go out to Discord.

The two services split along one line — **who owns the data**:

| Service | Role | State |
| --- | --- | --- |
| [`topic-ms`](topic-ms/) | Owns papers, topics, and proposals. Classifies incoming submissions and performs every write. | MongoDB Atlas + RabbitMQ |
| [`agent-ms`](agent-ms/) | Decides how the taxonomy *should* change. Reasons about merges, splits, and coverage gaps. | **None** — stateless |

Steps 1 and 7 are the parts still being built out: the ingest fetcher currently sits
outside this repo (`topic-ms/app/services/article_push.py` is a harness that replays
real papers onto the same queue), and Discord delivery is not wired up yet. Steps 2–6
are the implemented core.

## Running it

```bash
cp .env.template .env                      # fill this in — the only file you edit
cp topic-ms/.env.template topic-ms/.env    # pointers; no editing needed
cp agent-ms/.env.template agent-ms/.env    # pointers; no editing needed
docker compose up
```

| | |
| --- | --- |
| `topic-ms` API + docs | http://localhost:8000/docs |
| `agent-ms` API + docs | http://localhost:8001/docs |
| Proposal review dashboard | http://localhost:8501 |
| RabbitMQ management UI | http://localhost:15672 (guest/guest) |

Run one maintenance pass by hand:

```bash
docker compose exec agent-ms python -m app.run
```

**MongoDB is not a container here, on purpose.** Classification depends on Atlas
`$vectorSearch` with server-side auto-embedding — an Atlas feature, not something the
`mongo` server image provides — so point `MONGODB_URI` at a real cluster.
[`topic-ms/atlas_articles_vector_index.json`](topic-ms/atlas_articles_vector_index.json)
is the index definition to create there. Everything else runs locally.

### Configuration

Real values live in exactly one place: the root [`.env`](.env.template). Each service
still has its own `.env`, but it holds only pointers —
`MONGODB_URI=${ATLAS_MONGODB_URI}` — so a shared value like the Bedrock token or the
broker password has no second copy to drift out of sync.

Both resolution paths agree on that one file. For a bare-metal run,
`app/configs/settings.py` loads the root `.env` into the environment before pydantic
reads the service file, so python-dotenv expands the `${...}`. Under Compose, Compose
expands the very same pointers from the same root `.env` while reading `env_file`, and
the containers receive resolved values — never the `ATLAS_*` globals, and never a baked
`.env`, which is excluded by each service's `.dockerignore`.

Precedence is highest-first: a real environment variable (k8s ConfigMap/Secret, Compose
`environment:`) beats the root `.env`, which beats the field default in `settings.py`.
That ordering is what leaves the k8s manifests authoritative in a cluster.

A global you haven't filled in yet is safe rather than silently destructive: an
unresolved `${...}` would otherwise interpolate to an empty string and *outrank* the
default in `settings.py`, so `_reconcile_pointers()` detects those, keeps the default,
and warns at startup naming exactly what's still blank.

Tests and offline checks need no network or credentials:

```bash
cd agent-ms && python -m pytest && python smoke_test.py
```

Kubernetes manifests live under each service's `k8s/` directory, proven against a local
minikube cluster with cross-pod discovery via CoreDNS and a single Ingress fronting all
three containers. Each service also needs a `k8s/secret.yaml` you create yourself —
`topic-ms` wants `MONGODB_URI`, `RABBITMQ_USER`, `RABBITMQ_PASS` and
`AWS_BEARER_TOKEN_BEDROCK`; `agent-ms` wants only `AWS_BEARER_TOKEN_BEDROCK`. Use
`stringData` and raw values; the API server base64-encodes them on admission.

> This is a public copy of an internal project. Deployment identifiers — broker host,
> CORS origins, and the CI template project, GitOps repo path, runner tag and image
> prefix in `.gitlab-ci.yml` — are placeholders, so that pipeline is not runnable as
> committed and must never be copied back over the internal original. `.env`,
> `k8s/secret.yaml` and `k8s/secret.example.yaml` are all gitignored.

## Design notes

The hard part isn't clustering papers. It's keeping a taxonomy **stable enough to be a
reference and loose enough to admit something new** — the two goals pull in opposite
directions. A taxonomy that revises freely renames your categories out from under you
every week; one that never revises silently stops describing the corpus.

Four things resolve that tension.

**New clusters enter through a different door than revisions.** A paper that matches
nothing well is not filed under its least-bad topic. It goes into a low-confidence pool
and *stays there*. The pool is the system's admission that the taxonomy is incomplete,
held as data instead of smeared across existing categories. When it grows large and
coherent enough to look like a real area rather than noise, the coverage-gap subgraph
proposes it as a new topic and reclassifies exactly those papers against it — the ones
that now fit lose the flag, the rest keep waiting. Novelty accumulates before it gets
named, which is why one unusual paper can't create a category but twenty related ones
can.

**Every structural change needs two independent signals, and the free one runs first.**
Splits are gated on size *then* content: a topic must exceed both the 90th percentile of
the distribution and an absolute floor (`SPLIT_ABSOLUTE_FLOOR`, env-tunable so it can be
retuned without a redeploy), and only then is a sample drawn to score internal coherence
against `SPLIT_COHERENCE_THRESHOLD` (0.55). Merges are gated on cosine similarity ≥ 0.85
*then* on Claude reading actual abstracts from both topics. Similarity only earns a pair
a hearing; the papers decide. Otherwise "Apple the fruit" merges with "Apple the
company." The ordering is also what keeps cost sane — the orchestrator does only free
work (percentile arithmetic, set logic), and every paid call sits behind a cheap
disqualifier, so a pass over a large taxonomy doesn't become one Bedrock call per topic.

**Rejections are remembered, which is what actually prevents thrash.** Before proposing
a merge, `check_merge_history` asks for previously *rejected* proposals covering the same
pair. Without this, the loop is stable but useless: two topics sit at 0.86 cosine, a
reviewer rejects the merge because the papers genuinely differ, and the next pass
proposes it again — forever, because the embeddings haven't changed. An empty result *is*
the memory check passing, not an error. A human "no" is durable.

**`agent-ms` cannot mutate the taxonomy.** It has no database, and no write path — it
reads `topic-ms` over HTTP and POSTs proposals. Every pass is therefore safe to run
speculatively, and the taxonomy only ever moves through a reviewed diff. The cadence
between passes is itself derived from review behaviour: the scheduler reasons over
approval rate and time-to-decision for its *own* proposal type and picks the next
interval within 1–48 hours, so a check whose proposals keep getting rejected backs off
instead of hammering a reviewer with the same judgement call.

## Build journals

The most detailed docs here are the two narrative journals — what broke and why each
decision went the way it did, not just what shipped. The Bedrock auth onion, the
RabbitMQ poison-message loop, the UUID-in-BSON encoding trap, and why the clustering
choices were settled against real vectors instead of theory.

- [`topic-ms/JOURNEY.md`](topic-ms/JOURNEY.md)
- [`agent-ms/JOURNEY.md`](agent-ms/JOURNEY.md)
