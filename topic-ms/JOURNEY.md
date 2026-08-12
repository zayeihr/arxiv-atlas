# Topic MS — The Build Journey

A narrative of how this service came together: what we built, what broke, how we
worked around it, and *why* each decision was made. Written for someone new to the
project (and to SWE) so the reasoning is as visible as the result.

---

## What this service is

Topic MS classifies incoming news articles into topics. Two databases live in one
MongoDB Atlas cluster: `internTopicDB` (the topic taxonomy) and `internArticleDB`
(the canonical articles). Articles flow in over RabbitMQ; the service decides which
topic each belongs to and records that decision. Separately, a "cold start" process
can *invent* the whole topic taxonomy from scratch by clustering the articles
themselves.

The project grew in two big arcs: first getting **classification** working
(article in → topic assigned), then building **cold start** (no topics yet →
discover them from the data). Almost every step involved hitting a wall and
reasoning our way around it, so this reads as much as a story of blockers as of
features.

---

## Arc 1 — Classification

### The first wall: a crash on startup

The service kept dying with a pydantic `ValidationError`: something expected a UUID
but got a MongoDB `ObjectId` on the `_id` field. The cause was a single stray
document in the `topics` collection with an `ObjectId` id, which crashed
`Topic.find_all()` the moment it tried to parse everything through the Beanie model.

**Workaround / fix:** two-pronged. We deleted the poisoned document, and — more
durably — wrote the classifier to query through **raw Motor**
(`Topic.get_motor_collection()`) instead of the Beanie model. Raw Motor doesn't try
to validate every field into the model, so one malformed doc can't take down the
whole query. Rationale: defense in depth — don't let a single bad row be able to
crash classification.

### Building the classifier

The classifier uses **MongoDB Atlas Vector Search with auto-embedding**. This was a
pleasant surprise: instead of running an embedding model ourselves, we hand Atlas a
plain text string and it embeds it server-side (Voyage `voyage-4-large`, 1024-dim,
cosine) and returns the nearest topics. The classifier runs a `$vectorSearch`
against the topic index, takes the top match, and — crucially — only accepts it if
its similarity score clears a `CONFIDENCE_THRESHOLD`. Below that, it returns "no
confident topic" rather than forcing a bad guess.

### The UUID-in-BSON puzzle

A subtle bug: raw Motor (without a UUID codec configured) hands UUIDs back as raw
**bytes** rather than UUID objects, so `str(id)` produced `b'\x01\x18...'` instead of
a clean `0118-...` string. Worse, the same representation mismatch meant an
`update_one` filtering on a UUID `_id` could silently match **zero** documents.

**Fix:** decode explicitly (`UUID(bytes=raw)`), and for the cross-database writes,
configure a `CodecOptions(uuid_representation=STANDARD)` on the article collection so
filters actually match. Rationale: we spent real time understanding *why* — the
difference between `json_encoders` (Python→JSON, only affects API output) and
`CodecOptions` (Python↔BSON, affects whether Mongo reads/writes match). Only the
latter fixes `_id` matching. This distinction mattered enough that the user
deliberately slowed down to understand it before touching working code.

### "Design A": update in place, don't duplicate

Architectural decision: when an article is classified, do we copy it somewhere new,
or update the existing article? We chose **update in place** — set `topicId` on the
article that already lives in `internArticleDB.articles`, matched by `_id`. A
`matched_count == 0` warning log is the built-in safety net that catches the silent
UUID-mismatch failure mode above. Upsert was deliberately deferred as a one-parameter
change for later. Rationale: avoid half-populated duplicate documents; keep one
source of truth per article.

### RabbitMQ and the infinite-loop trap

The consumer receives article messages over RabbitMQ (CloudAMQP, `aio_pika`). The
original handler wrapped each message in `message.process(requeue=True)` — meaning
*any* failure put the message straight back on the queue to be retried forever. A
malformed ("poison") message would loop endlessly, and a classification that dumped
to the Claude fallback while auth was broken produced a literal flood of identical
tracebacks.

**Investigation before fixing:** we checked the actual broker via its management API
and found the dead-letter infrastructure *already existed* — `q.articles-for-topic`
was configured with `x-dead-letter-exchange` → `q.articles-for-topic.error`. (An
earlier passive-declare check had misleadingly shown no args; the management API was
the source of truth. Worth remembering: verify against the authoritative source, not
the first probe that's convenient.)

**The fix:** the dead-letter queue existed but nothing *used* it, because a message
only dead-letters when rejected with `requeue=FALSE`. We rewrote `_on_message` to
distinguish failure types:
- **Poison** (bad JSON, missing keys) → reject without requeue → dead-lettered.
  Retrying will never fix bad data.
- **Transient** (network/Claude blip) → requeue **once**; if it already failed once
  (`message.redelivered`), dead-letter it so it can't loop forever.

Rationale: the two failures deserve opposite treatment, and RabbitMQ's built-in
`redelivered` flag gives "exactly one retry" for free without tracking state.

### The Claude fallback and three layers of auth pain

When vector search isn't confident, we fall back to asking **Claude** (via AWS
Bedrock) to pick the best topic from the full list — reasoning over real candidates
instead of guessing. Getting Bedrock auth working was a three-layer onion, each layer
a distinct blocker:

1. The code split the bearer token on `+` into access/secret keys — but the
   `ABSK...` token is a **Bedrock API key (bearer token)**, not an access/secret
   pair. Passing both raised "Cannot specify both api_key and AWS credentials."
2. Once auth worked, the **model ID was wrong** — `us.anthropic.claude-sonnet-4-5`
   was rejected; Bedrock needs the full versioned `...-20250929-v1:0`.
3. Under uvicorn it then failed with "could not resolve credentials from session":
   pydantic-settings loads `.env` into the settings *object*, **not** into
   `os.environ`, so the SDK's env auto-detection found nothing.

**Fix:** pass `api_key=settings.AWS_BEARER_TOKEN_BEDROCK` explicitly to the client,
and use the versioned model ID. Rationale / lesson: each error looked like the same
"auth is broken" but was a different root cause; we tested each fix with a live call
rather than assuming.

---

## Arc 2 — Cold Start (discovering topics from scratch)

Cold start solves the chicken-and-egg problem: classification needs topics to exist,
but what if you have thousands of articles and *no* topics yet? Answer: cluster the
articles by similarity, and each cluster becomes a topic.

### The embeddings dead-end (and pivot)

The plan (per the project guide) was to read article embeddings straight out of an
Atlas auto-embedding index — the same mechanism topics use. We built the index... then
discovered, by testing three ways, that **Atlas autoEmbed never hands the raw vector
back**. It stores the embedding *inside* the search index to answer queries, but
there's no `$meta` field, no document field, nothing — you can search *with* it but
never *retrieve* it. HDBSCAN needs the actual numbers, so this was a dead end.

We pivoted through several options, each with an honest cost:
- **Voyage direct** — needs an API key the project didn't have.
- **Titan via Bedrock** — worked, reused the auth we'd just fixed, but a different
  model than the topic index (fine, since clustering only compares articles to each
  other, never to topics).
- Ultimately settled on **Cohere embed-v4 via Bedrock** at the user's request —
  same bearer token, region-prefixed inference-profile model id
  (`us.cohere.embed-v4:0`; the bare id rejects on-demand invocation), 1536-dim,
  batched natively for speed.

Rationale for "different embedder than topics is OK": a key realization — the cold
start clusters articles against *each other* and then creates brand-new topics that
Atlas re-embeds on its own. So the article vectors only need to be internally
consistent, freeing us from matching the topic index's model.

### The Windows wall (that resolved itself)

HDBSCAN wouldn't even import: `An Application Control policy has blocked this file` on
numpy's `_bounded_integers` DLL. This was a corporate **WDAC/AppLocker** policy
blocking pip-installed native extensions — not a code bug. We documented the exact
files and the directory to allow-list for IT. The next session it had cleared on its
own (policy update / AV scan / reboot), and HDBSCAN ran. Lesson: distinguish
"environment blocker" from "code blocker" early, and don't code around something that
isn't your bug.

### The clustering saga: HDBSCAN vs KMeans

This was the longest reasoning thread. HDBSCAN was the guide's recommendation, but on
this data it failed repeatedly, and we proved *why* empirically rather than guessing:

- **HDBSCAN clusters by density** — it finds tight clumps separated by empty gaps and
  labels everything else "noise" (`-1`). But **news articles form a continuum**:
  China-economy blends into China-policy blends into China-diplomacy with no gaps. So
  HDBSCAN either dumped ~40–78% of articles into "noise," or lumped everything into
  one giant blob. On the full 5000, `min_cluster_size=3` put **4701 of 5000 in one
  cluster**; `min_cluster_size=10` left **78% as noise**. No setting won.
- **Iterating HDBSCAN** on the leftover noise (the user's idea — genuinely worth
  testing) also failed: round 1 found good clusters, but every later round just
  re-formed a mega-blob, and it never reached 100% coverage (always ~15–37 articles
  stuck as irreducible noise). We measured this across multiple runs.
- **PCA before clustering** was necessary regardless: 1536-dim vectors defeat
  distance-based clustering (the "curse of dimensionality" — everything looks
  equidistant), so we reduce to ~20 principal components first. This alone turned a
  360-article blob into balanced clusters.
- **Silhouette auto-k** (let the data pick the number of clusters by best separation)
  was tested and rejected: on continuum data it always collapses to ~13 broad topics
  and never expands, no matter the ceiling. Wrong objective for "rich coverage."

**Conclusion, backed by data:** KMeans is the right fit. It assigns *every* article
to a cluster (no noise, matching the goal that every article gets a topic) and
produces balanced, sensibly-sized clusters. The "you must pick k" downside became the
next design question.

### Choosing k: from hardcoded to sqrt-scaling

First we tied k to an articles-per-topic ratio (`k = n / 15`). The user rightly
pushed back — that just hardcodes k in disguise (5000 → 333 always) and, worse, is
**linear**: 500k articles would mean 33,000 topics. We switched to **square-root
scaling**: `k = 2.121 * sqrt(n)`, tuned so 5000 articles → ~150 topics.
- 500 → 47, 5,000 → 150, 50,000 → 474, 500,000 → 1,500.

Rationale: k should grow with the corpus but **sub-linearly**, so it neither starves
a small corpus nor explodes on a huge one. 150 was chosen deliberately slightly
over-segmented, because the roadmap has downstream agents that will merge/split
topics — and **merging is easier than splitting**, so starting granular is safer.

### Labeling and persistence

Each cluster is named by **Claude**, few-shot prompted with the existing topics so
the output matches the house style (Title Case label, one-sentence "Coverage of…"
description). Then Stage 4 persists: **wipe** the existing topics, create the new ones
(which triggers Atlas to embed them like any manual topic), and stamp each article's
`topicId`. The wipe deliberately happens **after** all the expensive
embedding+clustering+labeling succeeds — so a mid-run crash can never leave you with a
wiped-but-empty taxonomy. This ordering repeatedly saved the taxonomy during the
Bedrock failures below. Wipe-by-default was chosen because this became an API the
frontend triggers to *regenerate* the whole taxonomy.

### Bedrock's flakiness and the resilience work

Running against all 5000 articles surfaced Bedrock's rate/availability limits — and
they arrived as a parade of *different* exceptions: `ThrottlingException`, then
`ServiceUnavailableException`, then `InternalServerException`. Catching them one at a
time was whack-a-mole.

**Fixes, in order of how much they mattered:**
1. **Retry on the whole transient family** with exponential backoff, plus a small
   pause between batches — instead of naming errors individually.
2. **Checkpoint embeddings to disk** (`cold_start_embeddings.json`, keyed by article
   id, saved after every batch). This was the real win: a crash at batch 50 of 53 no
   longer throws away the first 49 — a rerun resumes from cache and only embeds
   what's missing. It also makes reruns near-instant (the user's "why was that so
   fast?" moment), and it self-sufficiently embeds from scratch when the cache is
   empty. The cache is just a JSON file in the project (gitignored — large and
   regenerable), keyed by id, so newly-added articles get embedded while existing
   ones are reused.
3. Same backoff added to the Claude labeling calls (the next likely throttle point
   at ~150 calls).
4. **Progress logging** so the multi-minute run shows `[embed] batch 30/53 (56%)`
   and `[label] 45/150 (30%)` instead of looking frozen.

### The one-button API

Finally, wrapped it for a frontend. The constraint: the job takes ~15–20 minutes, far
longer than an HTTP request can stay open. So the pattern is **fire-and-forget**:
- `POST /v1/topics/cold-start` launches the job as a background task and returns
  *instantly* with `{"status": "started"}`. It auto-retries the whole job up to 5×
  (resuming from the embedding cache each time) and guards against double-clicks.
- `GET /v1/topics/cold-start` reports live status (`running` / `done` /
  `topics_created` / `failed`) for the frontend to poll.
- The destructive POST is **auth-protected** via the app's existing
  `get_protected_dependency()` — a no-op in dev/testing, required token in prod, so a
  stray request can't wipe the taxonomy.

We verified it end-to-end through Swagger UI (no frontend needed): POST returned
`started`, GET progressed `running → done` with `topics_created: 150`, and MongoDB
confirmed 150 fresh topics. A first lesson in testing an API as its own client.

**Known "someday" caveats (not blocking):** the job status is in-memory and won't
survive a server restart mid-run (a real task queue like Celery/ARQ would fix that);
the embedding cache matches by id, so an *edited* summary reuses its old vector until
the cache is deleted.

---

## Arc 3 — The proposal review queue (agent-driven taxonomy maintenance)

Cold start *invents* a taxonomy; it drifts over time. Arc 3 is the machinery for
an external **agent-ms** to propose fixes — merge two near-duplicate topics, or
split one incoherent topic into several — and for a **human to approve or reject**
each before anything in the real taxonomy changes. Topic MS owns the store and
the executor; agent-ms is the brain. Almost all of this arc was building the
contract, then discovering the ways it could go wrong on real data.

### The contract, and the read side agent-ms sees

Topic MS exposes read endpoints the agent reasons over — `/topics/distribution`
(article counts, to spot over-large topics worth splitting), `/topics/similar`
(pairwise cosine similarity of topic embeddings, to find merge candidates),
`/topics/{id}/sample` (real article content), and `/topics/{id}/coherence` (how
tight a topic is, gating splits). All of this lives in `taxonomy_service.py`,
centralized so the controllers stay thin. A `Proposal` document is the unit of
review: `type`, the `topicIds` being changed, and what to create.

### proposedLabels → proposedTopics: descriptions had nowhere to live

The first real design flaw surfaced from a question in agent-ms: the schema
stored `proposedLabels: list[str]` — only the *names* of the new topics. But a
`Topic` requires a `description` (and it's what gets embedded for future
matching), so on approve the endpoint was faking each new topic's description by
reusing the proposal's `justification` — the same string for every sub-topic of
a split. There was simply no field for the generated descriptions.

**Fix:** replace `proposedLabels` with `proposedTopics: list[{label,
description}]`, so each new topic carries its own description, embedded properly
on approve. `justification` went back to meaning "why the agent proposed this,"
for the human. We also added `description` to the `/topics/similar` output so the
agent reasons over existing descriptions, not just labels. Lesson: a breaking
change to a shared contract is cheapest to make *before* the other side depends
on it — agent-ms hadn't wired up the write path yet.

### One stale record shouldn't 500 the whole list

Right after that schema change, `GET /proposals` started 500ing. The cause: 34
proposals already in Mongo used the *old* shape (`proposedLabels`, no
`proposedTopics`), and Beanie's `.find().to_list()` validates the whole batch —
so a single legacy doc took down the entire endpoint.

**Two-part fix, echoing Arc 1's "one bad row shouldn't crash the query":**
(1) rewrote the list endpoint to iterate the **raw Motor cursor and validate
per-document**, skipping + logging anything that fails — a durable guard against
*any* future schema drift, not just this one. (2) A one-off migration backfilled
the 34 legacy docs into the new shape (each old label → `{label, description:
""}`), so the real content wasn't lost. We deliberately migrated rather than
deleted, because many of those proposals were genuine agent output, not junk.

### Empty strings don't embed

Approving one of those migrated proposals then 500'd inside Bedrock:
`ValidationException: Invalid parameter combination`. The migrated docs had
`description: ""`, and **Cohere rejects an empty string**. We *verified* this
rather than assuming — `embed_text("")` raised, `embed_text("hello world")`
worked. (A safety check had rightly blocked a too-broad delete until we'd proven
the actual cause.) Since these were throwaway-description legacy records, we
deleted the 31 *pending* ones that could hit the bug and left the 3 already
resolved (approve 404s on those before it ever embeds).

### The count went the wrong way: two bugs in the merge path

The headline symptom: approving merges *increased* the topic count when a merge
should shrink it by N−1. We traced it against the live DB and found the initial
hypothesis (reclassification spawning topics) was **false** — `classify_article`
only ever returns an existing id or `None`, and there were 0 stale topicIds. The
real causes were two:

1. **Double-merge.** One topic (`387d1535`) was an input in *two* approved
   merges. The second ran after the first had already deleted it: the delete
   silently no-op'd on the gone input, but the merged topic was still created —
   net 0 instead of −1. **Fix:** a stale-input guard that verifies every
   `topicId` still exists *before* creating anything, and 409s otherwise.
2. **Empty merged topics.** Even a correct merge re-vector-searched the old
   articles, which could scatter them onto *other* nearby topics, leaving the
   freshly created merged topic with zero articles — a real doc padding the
   count but absent from `/distribution`. **Fix:** a merge now assigns the old
   members *directly* onto the new topic (`assign_articles_to_topic`) instead of
   reclassifying — "these belong together" is the whole point of a merge — so it
   shrinks the taxonomy by exactly N−1 and the merged topic is never empty.
   (Split still reclassifies, because a split genuinely needs to redistribute.)

We then cleaned up the 2 empty topics the old code had left, and the actual
Topic count matched `/distribution` again.

### The queue was full of duplicates the guard now caught

With the guard live, an approve returned **409** — correctly. It turned out the
queue was saturated with overlapping proposals (the agent had re-proposed the
same "Chinese Leadership Diplomatic Engagements" merge ~8×), because nothing had
ever been approved/rejected, so `check_merge_history` had no memory to suppress
against. Once approvals started, the leftovers referencing already-merged topics
were dead on arrival. We swept them: **auto-rejected** the 9 pending proposals
whose inputs no longer existed (non-destructively, with a traceable note), so
only genuinely approvable proposals remained. The real cure is agent-ms calling
`check_merge_history` *before* proposing — which now has rejected records to
check against.

### sourceTopics: freezing what a proposal affects

A reviewer looking at a proposal saw only `topicIds` (UUIDs) — and there's no
`GET /topics/{id}`, and approve *deletes* the source topics, so no live lookup
could work for resolved proposals. **Fix:** a server-populated `sourceTopics`
snapshot (`{id, label, description}` per input topic), captured at creation time.
Made optional/default-empty so old proposals still read without 500ing; a missing
topic becomes an `(unknown)` placeholder rather than failing the request.

### The UUID-in-BSON puzzle, again

`check_merge_history` (`?status=rejected&topicIds=<a>,<b>`) then 500'd —
`cannot encode native uuid.UUID with UuidRepresentation.UNSPECIFIED`. The same
raw-Motor-has-no-codec issue from Arc 1, resurfacing: the per-document validation
rewrite made the list query run through the raw collection, which can't encode
native UUIDs into the `$all` filter. **Fix:** encode each incoming id as
`Binary.from_uuid(UUID(i), STANDARD)` — matching exactly how Beanie stores them
(subtype 4). We chose the surgical in-query fix over reconfiguring the global
client, to avoid changing UUID encoding for every other query. Verified with a
reject→query round-trip: a wrong representation would have returned 200 but
silently matched nothing — the worse, invisible failure.

### A note on the running server

A recurring practical snag this arc: several fixes "didn't work" on first test
because uvicorn was serving stale code — the edits were correct but not reloaded.
We learned to verify logic in-process (calling the endpoint function directly)
when the live server hadn't picked up a change yet, and to flag "restart the
server" explicitly.

---

## Recurring themes

- **Verify against the authoritative source.** The dead-letter config looked absent
  on a passive probe but existed per the management API; embeddings looked retrievable
  per the plan but weren't, per live tests.
- **Distinguish environment blockers from code blockers.** The WDAC DLL block and the
  Bedrock outages weren't bugs to code around — they were external, and treating them
  as such (document for IT; retry+checkpoint) was the right call.
- **Prove clustering claims with data, not vibes.** Every "HDBSCAN vs KMeans vs
  iterate vs auto-k" decision was settled by running it on real vectors and reading
  the sizes/noise, not by theory.
- **Order destructive steps last.** Wiping topics only after the fragile work
  succeeds meant no failed run ever destroyed the taxonomy.
- **Understand before changing working code.** Repeatedly, the choice was to slow
  down and understand (the UUID/BSON distinction, what `json_encoders` does, what
  "adaptive k" really means) rather than risk breaking something that worked.
- **Prove the cause before deleting data.** Arc 3's empty-string and count-inflation
  bugs were both diagnosed by *testing the hypothesis* (does `embed_text("")` really
  raise? are there really 0 stale topicIds?) before touching the database — and a
  safety check that blocked a too-broad delete was right to.
- **A wrong result that returns 200 is worse than a 500.** The UUID-encoding fix was
  verified with a round-trip precisely because a mis-encoded `$all` filter would have
  silently matched nothing instead of erroring — the failure you don't see is the
  dangerous one.
