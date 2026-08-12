"""A tiny server-rendered review page for approving/rejecting proposals.

    GET /review  -> an HTML page listing pending proposals with Approve/Reject
                    buttons per card.

This is a self-contained page (no framework, no build step): it fetches the
pending queue and wires each button to the existing approve/reject endpoints.
The human never sees or types a proposal id — each card carries its own.

Fetch URLs are derived from the page's own location so this works whether the
app is served at "/review" locally or "/template/review" behind an ingress.
"""

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter()

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Proposal Review — Agent MS</title>
  <style>
    :root { color-scheme: light dark; }
    body { font-family: system-ui, sans-serif; max-width: 820px; margin: 2rem auto;
           padding: 0 1rem; line-height: 1.5; }
    h1 { margin-bottom: .25rem; }
    .sub { color: #888; margin-top: 0; }
    .bar { display: flex; gap: .5rem; align-items: center; margin: 1rem 0; }
    button { font: inherit; padding: .4rem .9rem; border-radius: 6px;
             border: 1px solid #8884; cursor: pointer; }
    button:disabled { opacity: .5; cursor: default; }
    .card { border: 1px solid #8884; border-radius: 10px; padding: 1rem 1.2rem;
            margin: .9rem 0; }
    .kind { display: inline-block; font-size: .72rem; font-weight: 700;
            letter-spacing: .04em; text-transform: uppercase; padding: .15rem .5rem;
            border-radius: 999px; background: #6b8cff22; color: #6b8cff; }
    .kind.split { background: #ff9a6b22; color: #ff9a6b; }
    .kind.new_topic { background: #3faf6b22; color: #3faf6b; }
    .label { font-weight: 600; margin: .5rem 0 .2rem; }
    .desc { color: #aaa; font-size: .92rem; margin: 0 0 .3rem; }
    .why { font-size: .88rem; color: #999; margin: .5rem 0 .8rem;
           border-left: 3px solid #8884; padding-left: .7rem; }
    .actions { display: flex; gap: .5rem; }
    .approve { border-color: #3faf6b; color: #3faf6b; }
    .reject  { border-color: #e5534b; color: #e5534b; }
    .empty, .error { color: #888; padding: 2rem 0; }
    .error { color: #e5534b; }
  </style>
</head>
<body>
  <h1>Proposal Review</h1>
  <p class="sub">Approve applies the merge/split to the taxonomy. Reject leaves it unchanged.</p>
  <div class="bar">
    <button id="refresh">Refresh</button>
    <span id="count"></span>
  </div>
  <div id="list"><p class="empty">Loading…</p></div>

  <script>
    // Derive the API base from this page's path so it works with or without
    // an ingress prefix (e.g. "/template/review" -> "/template").
    const API_BASE = window.location.pathname.replace(/\\/review\\/?$/, "");
    const listEl = document.getElementById("list");
    const countEl = document.getElementById("count");

    const esc = (s) => String(s ?? "").replace(/[&<>"']/g,
      (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

    async function load() {
      listEl.innerHTML = '<p class="empty">Loading…</p>';
      countEl.textContent = "";
      try {
        const res = await fetch(`${API_BASE}/v1/proposals?status=pending`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const body = await res.json();
        render(body.data || []);
      } catch (e) {
        listEl.innerHTML = `<p class="error">Could not load proposals: ${esc(e.message)}</p>`;
      }
    }

    function render(proposals) {
      countEl.textContent = `${proposals.length} pending`;
      if (proposals.length === 0) {
        listEl.innerHTML = '<p class="empty">Nothing pending. The taxonomy is up to date. 🎉</p>';
        return;
      }
      listEl.innerHTML = "";
      for (const p of proposals) {
        const id = p._id ?? p.id;
        const topics = (p.proposedTopics || [])
          .map((t) => `<div class="label">${esc(t.label)}</div>` +
                      `<p class="desc">${esc(t.description)}</p>`)
          .join("");
        const card = document.createElement("div");
        card.className = "card";
        card.innerHTML =
          `<span class="kind ${esc(p.type)}">${esc(String(p.type ?? "").replace(/_/g, " "))}</span>` +
          topics +
          `<p class="why"><strong>Why:</strong> ${esc(p.justification)}</p>` +
          `<div class="actions">` +
            `<button class="approve" data-id="${esc(id)}" data-action="approve">Approve</button>` +
            `<button class="reject" data-id="${esc(id)}" data-action="reject">Reject</button>` +
          `</div>`;
        listEl.appendChild(card);
      }
    }

    async function resolve(btn) {
      const { id, action } = btn.dataset;
      const card = btn.closest(".card");
      card.querySelectorAll("button").forEach((b) => (b.disabled = true));
      try {
        const res = await fetch(`${API_BASE}/v1/proposals/${id}/${action}`, { method: "POST" });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        card.style.opacity = "0.4";
        card.querySelector(".actions").innerHTML =
          `<em>${action === "approve" ? "Approved ✓" : "Rejected ✕"}</em>`;
        const n = (parseInt(countEl.textContent) || 1) - 1;
        countEl.textContent = `${n} pending`;
      } catch (e) {
        alert(`Could not ${action}: ${e.message}`);
        card.querySelectorAll("button").forEach((b) => (b.disabled = false));
      }
    }

    listEl.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-action]");
      if (btn) resolve(btn);
    });
    document.getElementById("refresh").addEventListener("click", load);
    load();
  </script>
</body>
</html>
"""


@router.get("/review", include_in_schema=False, response_class=HTMLResponse)
async def review_page() -> HTMLResponse:
    """Serve the human review page for pending proposals."""
    return HTMLResponse(content=_PAGE)
