"""Streamlit operator dashboard for the topic-taxonomy system.

One page that drives BOTH backend services over HTTP:

* Topic MS  (:8000) — cold start, import topics, push articles, embeddings.
* Agent MS  (:8001) — trigger a maintenance pass, and review (approve/reject)
  the merge/split proposals it creates.

Streamlit is just an HTTP client here; it holds no state of its own. Run it
against already-running services:

    streamlit run dashboard/app.py

Base URLs default to localhost and can be overridden in the sidebar or via the
TOPIC_MS_URL / AGENT_MS_URL environment variables.
"""

import os
from datetime import datetime, timezone

import requests
import streamlit as st

DEFAULT_TOPIC_MS = os.environ.get("TOPIC_MS_URL", "http://localhost:8000")


def _fmt_ts(value, fallback: str = "") -> str:
    """Render an ISO-8601 timestamp in the viewer's LOCAL timezone as a
    human-legible 'DD Mon YYYY, HH:MM'.

    The backend stores/returns these as UTC, and a Mongo round trip strips the
    offset (see app.utils.helpers.parse_utc), so a value may arrive offset-less
    even though it's always actually UTC. Treat a naive value as UTC, then
    convert to the machine's local timezone via astimezone() so the operator
    sees times in their own clock, not UTC.

    Falls back to `fallback` when value is null, or to the raw string if it
    doesn't parse as ISO (so a malformed value is shown, not swallowed).
    """
    if not value:
        return fallback
    try:
        parsed = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return str(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone().strftime("%d %b %Y, %H:%M")
DEFAULT_AGENT_MS = os.environ.get("AGENT_MS_URL", "http://localhost:8001")

TIMEOUT = 60  # seconds; topic-ms aggregations can be slow
# Approving a proposal triggers a heavy server-side reclassify (one Bedrock call
# per article) that can run for minutes, so resolution gets a much longer wait.
RESOLVE_TIMEOUT = 300


st.set_page_config(page_title="Taxonomy Operator", layout="wide")


# --------------------------------------------------------------------------- #
# HTTP helpers — every call goes through here so errors render consistently.
# --------------------------------------------------------------------------- #
def _call(method: str, base: str, path: str, timeout: int = TIMEOUT, **kwargs):
    """Make a request; return (ok, payload_or_error_str).

    On a client-side read timeout, the error string is prefixed with "TIMEOUT:"
    so callers can tell "we stopped waiting" apart from "the server said no" —
    a slow approve may well have succeeded server-side after we gave up.
    """
    url = f"{base.rstrip('/')}{path}"
    try:
        resp = requests.request(method, url, timeout=timeout, **kwargs)
    except requests.Timeout:
        return False, f"TIMEOUT: no response from {url} within {timeout}s"
    except requests.RequestException as exc:
        return False, f"Could not reach {url}: {exc}"
    if not resp.ok:
        # Surface the server's message if there is one.
        try:
            detail = resp.json()
        except ValueError:
            detail = resp.text
        return False, f"HTTP {resp.status_code}: {detail}"
    try:
        return True, resp.json()
    except ValueError:
        return True, resp.text


def _unwrap(payload):
    """Both services wrap responses in {'data': ...}; peel that if present."""
    if isinstance(payload, dict) and "data" in payload:
        return payload["data"]
    return payload


def _result(ok: bool, payload):
    """Render a call outcome inline."""
    if ok:
        st.success("Done.")
        st.json(_unwrap(payload))
    else:
        st.error(payload)


@st.cache_data(ttl=120, show_spinner=False)
def _topic_sample(base: str, topic_id: str, n: int = 5) -> tuple[list[str], str | None]:
    """Fetch a topic's sample article titles for preview. Returns (titles, error).

    Cached so re-rendering the review list (e.g. after a rerun) doesn't re-hit
    Topic MS for every card each time.
    """
    ok, payload = _call(
        "GET", base, f"/v1/topics/{topic_id}/sample", params={"n": n}
    )
    if not ok:
        return [], str(payload)
    articles = _unwrap(payload) or []
    return [a.get("title", "(untitled)") for a in articles], None


@st.cache_data(ttl=60, show_spinner=False)
def _all_topics(base: str) -> tuple[list, str | None]:
    """Fetch the full taxonomy list for the browse tab. Returns (topics, error).

    GET /v1/topics -> [{id, label, description, articleCount}], sorted by label.
    Cached so Streamlit's per-click reruns don't re-fetch the whole list each
    time the operator selects a different topic.
    """
    ok, payload = _call("GET", base, "/v1/topics")
    if not ok:
        return [], str(payload)
    return _unwrap(payload) or [], None


@st.cache_data(ttl=60, show_spinner=False)
def _topic_articles(
    base: str, topic_id: str, limit: int, offset: int
) -> tuple[dict | None, str | None]:
    """Fetch one page of a topic's FULL article set. Returns (page, error).

    GET /v1/topics/{id}/articles?limit=&offset= -> {items, total, limit, offset}.
    Distinct from /sample (a truncated random sample); this is the complete,
    paginated set for display. Cached per (topic, limit, offset) so paging back
    and forth is network-free within the TTL.
    """
    ok, payload = _call(
        "GET",
        base,
        f"/v1/topics/{topic_id}/articles",
        params={"limit": limit, "offset": offset},
    )
    if not ok:
        return None, str(payload)
    return _unwrap(payload) or {}, None


@st.cache_data(ttl=30, show_spinner=False)
def _pending_proposals(agent_base: str) -> tuple[list, str | None]:
    """Fetch pending proposals, cached so widget clicks don't re-hit the network.

    Streamlit reruns the whole script on every click; without caching, ticking a
    checkbox would re-fetch over HTTP each time and freeze the UI for that round
    trip. The cache makes reruns network-free; clear it to force a refresh.
    """
    ok, payload = _call("GET", agent_base, "/v1/proposals", params={"status": "pending"})
    if not ok:
        return [], str(payload)
    return _unwrap(payload) or [], None


def _resolve_proposal(agent_base: str, pid: str, action: str):
    """Approve/reject a proposal, tolerating the slow server-side reclassify.

    Approving runs a long reclassification, so we wait with RESOLVE_TIMEOUT. If
    we still time out, the operation has very likely SUCCEEDED server-side — so
    we don't cry failure: we tell the user it's still processing and refresh the
    queue (a resolved proposal drops off the pending list on its own).
    """
    verb = "Approving" if action == "approve" else "Rejecting"
    with st.spinner(f"{verb}… this can take a few minutes for large topics."):
        ok, res = _call(
            "POST",
            agent_base,
            f"/v1/proposals/{pid}/{action}",
            timeout=RESOLVE_TIMEOUT,
        )
    if ok:
        st.success(
            "Approved — taxonomy updated." if action == "approve" else "Rejected."
        )
        _pending_proposals.clear()
        st.rerun()
    elif isinstance(res, str) and res.startswith("TIMEOUT:"):
        _pending_proposals.clear()
        st.warning(
            "Still processing on the server (this can outlast the request). "
            "Refreshing the queue — if it succeeded, this proposal will be gone."
        )
        st.rerun()
    else:
        st.error(res)


def _render_batch_status(agent_base: str):
    """If a batch is in flight, show its per-proposal status and a poll button."""
    batch_id = st.session_state.get("batch_id")
    if not batch_id:
        return

    ok, payload = _call("GET", agent_base, f"/v1/proposals/batch/{batch_id}")
    if not ok:
        st.warning(f"Batch {batch_id}: {payload}")
        return

    data = _unwrap(payload)
    items = data.get("items", [])
    # auto_rejected is a resolved outcome (stale proposal cleaned up), not a
    # pending item — count it alongside approved/failed toward "resolved".
    resolved_states = ("approved", "auto_rejected", "failed")
    done = sum(1 for it in items if it["status"] in resolved_states)
    st.markdown(f"**Approval batch** ({done}/{len(items)} resolved)")

    for it in items:
        status_i = it["status"]
        line = f"`{it['proposal_id']}` — **{status_i}**"
        if status_i == "approved":
            st.success(line)
        elif status_i == "auto_rejected":
            # Not an error — the proposal was stale (a source topic was already
            # merged/split away) so it was cleaned out of the queue for you.
            st.info(f"{line} — no longer applicable, auto-cleared from the queue")
        elif status_i == "failed":
            st.error(f"{line} — {it.get('error', '')}")
        else:  # pending / approving
            st.info(line)

    if data.get("status") == "running":
        st.caption("Still approving in the background…")
        if st.button("Refresh batch status", key="batch_refresh"):
            st.rerun()
    else:
        approved = sum(1 for it in items if it["status"] == "approved")
        cleared = sum(1 for it in items if it["status"] == "auto_rejected")
        failed = sum(1 for it in items if it["status"] == "failed")
        summary = f"Batch complete — {approved} approved"
        if cleared:
            summary += f", {cleared} stale auto-cleared"
        if failed:
            summary += f", {failed} failed (still in the queue to retry)"
        st.caption(summary + ".")
        if st.button("Dismiss batch", key="batch_dismiss"):
            del st.session_state["batch_id"]
            st.rerun()
    st.divider()


def _render_schedule(topic_base: str):
    """Fetch and render the six agent-schedule timestamps as three check rows.

    Reads GET /v1/agent-schedule off Topic MS (it owns the singleton) and shows
    each check's next/last timestamps, or "never run yet" / "not scheduled yet"
    when a field is null.
    """
    ok, payload = _call("GET", topic_base, "/v1/agent-schedule")
    if not ok:
        st.error(payload)
        return
    schedule = _unwrap(payload) or {}

    # (display label, next-field, last-field) for each independent check.
    rows = [
        ("Merge", "nextMergeCheckAt", "lastMergeCheckAt"),
        ("Split", "nextSplitCheckAt", "lastSplitCheckAt"),
        ("Coverage-gap", "nextCoverageGapCheckAt", "lastCoverageGapCheckAt"),
    ]
    for label, next_key, last_key in rows:
        next_at = schedule.get(next_key)
        last_at = schedule.get(last_key)
        with st.container(border=True):
            st.markdown(f"**{label}**")
            c1, c2 = st.columns(2)
            with c1:
                st.caption("Next check")
                st.write(_fmt_ts(next_at, "not scheduled yet"))
            with c2:
                st.caption("Last ran")
                st.write(_fmt_ts(last_at, "never run yet"))


def _render_heartbeat_results(results: list):
    """Render the three per-check dicts POST /v1/heartbeat returns."""
    for r in results:
        label = r.get("label", "?")
        with st.container(border=True):
            if not r.get("ran"):
                st.info(f"**{label}** — not due yet")
                if r.get("reason"):
                    st.caption(r["reason"])
                continue
            st.success(f"**{label}** — ran")
            interval = r.get("interval_hours")
            if interval is not None:
                st.caption(
                    f"Next check in {interval:.1f}h ({_fmt_ts(r.get('next_check_at'))})"
                )
            # The justification is the payoff: it proves the interval is reasoned,
            # not a fixed cron.
            st.markdown(f"*Claude's reasoning:* {r.get('justification', '')}")
            st.caption(
                f"Candidates evaluated: {r.get('candidates_evaluated')} · "
                f"Proposals created: {r.get('proposals_created')}"
            )


def _render_old_topic(base: str, topic_id: str, snapshot: dict | None = None):
    """Show one existing (pre-merge/pre-split) topic.

    Prefers the label/description snapshot stored on the proposal (Topic MS's
    ``sourceTopics``); falls back to previewing the topic by its sample article
    titles for older proposals that predate that field.
    """
    if snapshot and snapshot.get("label"):
        st.markdown(f"**{snapshot['label']}**")
        if snapshot.get("description"):
            st.caption(snapshot["description"])
        st.caption(f"`{topic_id}`")
        return

    # Fallback: no stored label — preview by sample article titles.
    st.markdown(f"`{topic_id}`")
    titles, err = _topic_sample(base, topic_id)
    if err:
        st.caption(f"(could not load sample: {err})")
    elif not titles:
        st.caption("(no sample articles)")
    else:
        for title in titles:
            st.caption(f"- {title}")


# --------------------------------------------------------------------------- #
# Sidebar — service URLs.
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Services")
    topic_ms = st.text_input("Topic MS URL", DEFAULT_TOPIC_MS)
    agent_ms = st.text_input("Agent MS URL", DEFAULT_AGENT_MS)
    st.caption("The dashboard calls both services directly over HTTP.")

st.title("Taxonomy Operator Dashboard")

topics_tab, browse_tab, passes_tab, review_tab, scheduler_tab = st.tabs(
    [
        "Topics (Topic MS)",
        "Browse taxonomy",
        "Run a pass (Agent MS)",
        "Review proposals",
        "Scheduler",
    ]
)


# --------------------------------------------------------------------------- #
# Tab 1 — Topic MS data operations.
# --------------------------------------------------------------------------- #
with topics_tab:
    st.subheader("Cold start")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Start cold start", use_container_width=True):
            _result(*_call("POST", topic_ms, "/v1/topics/cold-start"))
    with c2:
        if st.button("Check cold-start status", use_container_width=True):
            _result(*_call("GET", topic_ms, "/v1/topics/cold-start"))

    st.divider()
    st.subheader("Import topics")
    upload = st.file_uploader("Topics file", type=None, key="import_file")
    if st.button("Import", disabled=upload is None):
        files = {"file": (upload.name, upload.getvalue())}
        _result(*_call("POST", topic_ms, "/v1/topics/import", files=files))

    st.divider()
    st.subheader("Push articles")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Push articles", use_container_width=True):
            _result(*_call("POST", topic_ms, "/v1/topics/push-articles"))
    with c2:
        if st.button("Check push status", use_container_width=True):
            _result(*_call("GET", topic_ms, "/v1/topics/push-articles"))

    # NOTE: embeddings generation (POST /v1/topics/embeddings) is intentionally
    # NOT exposed here — it is a backend/testing operation, not an operator action.


# --------------------------------------------------------------------------- #
# Tab 2 — browse the taxonomy: pick a topic (by label), read its articles.
# --------------------------------------------------------------------------- #
_ARTICLES_PER_PAGE = 25

with browse_tab:
    st.subheader("Browse topics and their articles")
    st.caption(
        "Pick a topic on the left to read the articles classified onto it on "
        "the right. This reads Topic MS directly and makes no changes."
    )

    bc1, _ = st.columns([1, 4])
    with bc1:
        if st.button("Refresh topics", key="refresh_topics"):
            _all_topics.clear()
            _topic_articles.clear()
            st.rerun()

    topics, err = _all_topics(topic_ms)
    if err:
        st.error(err)
    elif not topics:
        st.info("No topics yet. Import topics and push articles from the first tab.")
    else:
        list_col, detail_col = st.columns([2, 3])

        with list_col:
            st.markdown(f"**{len(topics)} topics**")
            # Label the radio by label+count; keep the id out of the visible text
            # (operator picks by meaning, not uuid) but carry it via index.
            def _topic_label(i: int) -> str:
                t = topics[i]
                return f"{t.get('label', '(unlabelled)')}  ·  {t.get('articleCount', 0)}"

            selected_idx = st.radio(
                "Topics",
                options=range(len(topics)),
                format_func=_topic_label,
                label_visibility="collapsed",
                key="browse_topic_idx",
            )

        with detail_col:
            topic = topics[selected_idx]
            topic_id = topic.get("id")
            st.markdown(f"### {topic.get('label', '(unlabelled)')}")
            if topic.get("description"):
                st.caption(topic["description"])
            st.caption(f"`{topic_id}`")
            st.divider()

            # Pagination — reset to page 0 whenever the selected topic changes.
            page_key = f"browse_page_{topic_id}"
            page = st.session_state.get(page_key, 0)
            offset = page * _ARTICLES_PER_PAGE

            article_page, aerr = _topic_articles(
                topic_ms, topic_id, _ARTICLES_PER_PAGE, offset
            )
            if aerr:
                st.error(aerr)
            else:
                items = article_page.get("items", [])
                total = article_page.get("total", len(items))
                if not items:
                    st.info("No articles classified onto this topic.")
                else:
                    start = offset + 1
                    end = offset + len(items)
                    st.caption(f"Showing {start}–{end} of {total}")
                    for a in items:
                        with st.container(border=True):
                            # translatedTitle is the English headline; title is the
                            # original language (often Chinese). Prefer the former,
                            # fall back to the original if the translation is absent.
                            headline = a.get("translatedTitle") or a.get("title")
                            st.markdown(f"**{headline or '(untitled)'}**")
                            original = a.get("title")
                            if original and original != headline:
                                st.caption(original)
                            conf = a.get("confidence")
                            if conf is not None:
                                st.caption(
                                    f"confidence {conf:.2f} · "
                                    f"{a.get('classifiedBy') or 'unknown'}"
                                )
                            else:
                                st.caption("not yet classified")
                            if a.get("summarizedText"):
                                st.write(a["summarizedText"])

                    # Prev / next pager.
                    total_pages = (total + _ARTICLES_PER_PAGE - 1) // _ARTICLES_PER_PAGE
                    pcol1, pcol2, pcol3 = st.columns([1, 2, 1])
                    with pcol1:
                        if st.button(
                            "← Prev", key=f"prev_{topic_id}", disabled=page <= 0
                        ):
                            st.session_state[page_key] = page - 1
                            st.rerun()
                    with pcol2:
                        st.caption(f"Page {page + 1} of {max(total_pages, 1)}")
                    with pcol3:
                        if st.button(
                            "Next →",
                            key=f"next_{topic_id}",
                            disabled=end >= total,
                        ):
                            st.session_state[page_key] = page + 1
                            st.rerun()


# --------------------------------------------------------------------------- #
# Tab 3 — trigger an Agent MS pass and poll it.
# --------------------------------------------------------------------------- #
with passes_tab:
    st.subheader("Trigger a taxonomy-maintenance pass")
    st.caption(
        "A pass discovers merge/split candidates, reasons over them with Claude, "
        "and creates pending proposals. It runs in the background — poll below."
    )

    if st.button("Start a pass"):
        ok, payload = _call("POST", agent_ms, "/v1/passes")
        if ok:
            run_id = _unwrap(payload).get("run_id")
            st.session_state["run_id"] = run_id
            st.success(f"Pass started: {run_id}")
        else:
            st.error(payload)

    run_id = st.session_state.get("run_id")
    if run_id:
        st.text_input("Run id", run_id, disabled=True, key="run_id_display")
        if st.button("Check pass status"):
            ok, payload = _call("GET", agent_ms, f"/v1/passes/{run_id}")
            if not ok:
                st.error(payload)
            else:
                data = _unwrap(payload)
                status = data.get("status")
                if status == "running":
                    st.info("Still running… check again in a few seconds.")
                elif status == "completed":
                    st.success("Pass complete.")
                    st.code(data.get("summary", ""), language="text")
                    with st.expander("Raw results"):
                        st.json(data.get("results", []))
                else:  # failed
                    st.error(f"Pass failed: {data.get('error')}")


# --------------------------------------------------------------------------- #
# Tab 4 — the approval queue.
# --------------------------------------------------------------------------- #
with review_tab:
    st.subheader("Pending proposals")

    # Live status of an in-flight background approval batch (if any).
    _render_batch_status(agent_ms)

    if st.button("Refresh proposals", key="refresh_pending"):
        _pending_proposals.clear()
        st.rerun()

    proposals, err = _pending_proposals(agent_ms)
    if err:
        st.error(err)
    else:
        if not proposals:
            st.info("Nothing pending. The taxonomy is up to date.")
        st.caption(f"{len(proposals)} pending")

        # Collect ids ticked for batch approval this render.
        selected: list[str] = []

        # Batch control bar — submit the ticked proposals to the background queue.
        if proposals:
            bc1, bc2 = st.columns([1, 4])
            with bc1:
                submit_batch = st.button("Approve selected", type="primary")
            with bc2:
                st.caption(
                    "Tick proposals below, then Approve selected — they queue and "
                    "approve in the background. You don't wait between them."
                )
        else:
            submit_batch = False

        for p in proposals:
            pid = p.get("_id") or p.get("id")
            ptype = p.get("type", "?")
            old_ids = p.get("topicIds", [])
            new_topics = p.get("proposedTopics", [])
            # Topic MS snapshots the pre-merge/pre-split topics' labels here at
            # creation time (id -> {label, description}); may be absent on older
            # proposals, in which case _render_old_topic falls back to samples.
            source_topics = {
                s.get("id"): s for s in p.get("sourceTopics", []) if s.get("id")
            }
            with st.container(border=True):
                st.markdown(f"**`{ptype.upper()}`** · id `{pid}`")

                # Before -> after. For a merge, several old topics collapse into
                # one new one; for a split, one old topic fans into several.
                before_col, arrow_col, after_col = st.columns([5, 1, 5])

                with before_col:
                    n_old = len(old_ids)
                    if ptype == "merge":
                        st.markdown(f"**Merging {n_old} topics:**")
                    elif ptype == "new_topic":
                        # No source topic — a coverage gap generates a brand-new one.
                        st.markdown("**Generating a new topic:**")
                        st.caption(
                            "No source topic — created from low-confidence articles "
                            "that had no good home."
                        )
                    else:  # split
                        st.markdown("**Splitting this topic:**")
                    for topic_id in old_ids:
                        _render_old_topic(
                            topic_ms, topic_id, source_topics.get(topic_id)
                        )

                with arrow_col:
                    st.markdown("<br>→", unsafe_allow_html=True)

                with after_col:
                    if ptype == "merge":
                        st.markdown("**Into the new topic:**")
                    else:  # split or new_topic
                        st.markdown(f"**Into {len(new_topics)} new topic(s):**")
                    for t in new_topics:
                        st.markdown(f"**{t.get('label', '')}**")
                        if t.get("description"):
                            st.caption(t["description"])

                st.markdown(f"*Why:* {p.get('justification', '')}")

                if st.checkbox("Select for batch approval", key=f"select_{pid}"):
                    selected.append(pid)

                c1, c2, _ = st.columns([1, 1, 4])
                with c1:
                    if st.button("Approve", key=f"approve_{pid}"):
                        _resolve_proposal(agent_ms, pid, "approve")
                with c2:
                    if st.button("Reject", key=f"reject_{pid}"):
                        _resolve_proposal(agent_ms, pid, "reject")

        # Submit the ticked proposals as one background batch.
        if submit_batch:
            if not selected:
                st.warning("No proposals selected.")
            else:
                ok, payload = _call(
                    "POST",
                    agent_ms,
                    "/v1/proposals/batch-approve",
                    json={"proposal_ids": selected},
                )
                if ok:
                    st.session_state["batch_id"] = _unwrap(payload)["batch_id"]
                    st.success(f"Queued {len(selected)} proposals for approval.")
                    _pending_proposals.clear()
                    st.rerun()
                else:
                    st.error(payload)


# --------------------------------------------------------------------------- #
# Tab 5 — the self-scheduling heartbeat.
# --------------------------------------------------------------------------- #
with scheduler_tab:
    st.subheader("Self-scheduling heartbeat")
    st.caption(
        "Merge, split, and coverage-gap each schedule themselves independently. "
        "The heartbeat runs any check that's due, then asks Claude when that "
        "check should next run. Running it here does the same work as "
        "`python -m app.heartbeat`, no terminal needed."
    )

    if st.button("Run heartbeat now", type="primary"):
        ok, payload = _call("POST", agent_ms, "/v1/heartbeat")
        if ok:
            # Stash the results so they survive the rerun the schedule refresh
            # would otherwise wipe.
            st.session_state["heartbeat_results"] = _unwrap(payload) or []
        else:
            st.error(payload)

    st.markdown("#### Current schedule")
    # Re-fetched on every render, so it reflects the latest next/last timestamps
    # immediately after a heartbeat run (no manual page refresh needed).
    _render_schedule(topic_ms)

    results = st.session_state.get("heartbeat_results")
    if results is not None:
        st.divider()
        st.markdown("#### Last heartbeat run")
        _render_heartbeat_results(results)
