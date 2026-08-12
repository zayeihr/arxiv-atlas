"""Import topics from an uploaded Excel sheet into internTopicDB.

Expects an .xlsx with a header row containing "label" and "description"
columns (case-insensitive, any order). Each remaining row becomes a Topic;
inserting it triggers Atlas to auto-embed the topic, same as manual creation.
"""

import io
import logging
from datetime import datetime

from openpyxl import load_workbook

from app.models.Topic import Topic
from app.services.embeddings import embed_text

logger = logging.getLogger(__name__)

_LABEL_KEYS = {"label", "topic", "name"}
_DESC_KEYS = {"description", "desc"}


def _parse_rows(file_bytes: bytes) -> list[dict]:
    """Parse the xlsx bytes into [{label, description}, ...].

    Raises ValueError on a missing/blank file, no header, or absent columns
    so the endpoint can return a clean 400 instead of a 500.
    """
    try:
        wb = load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
    except Exception as e:
        raise ValueError(f"Not a readable .xlsx file: {e}") from e

    ws = wb.active
    rows = ws.iter_rows(values_only=True)

    header = next(rows, None)
    if not header:
        raise ValueError("Sheet is empty")

    # Map header names -> column index (case-insensitive, trims whitespace).
    col: dict[str, int] = {}
    for i, name in enumerate(header):
        if not name:
            continue
        key = str(name).strip().lower()
        if key in _LABEL_KEYS and "label" not in col:
            col["label"] = i
        elif key in _DESC_KEYS and "description" not in col:
            col["description"] = i

    if "label" not in col or "description" not in col:
        raise ValueError(
            "Sheet must have 'label' and 'description' columns "
            f"(found headers: {[h for h in header if h]})"
        )

    parsed: list[dict] = []
    for row in rows:
        label = row[col["label"]] if col["label"] < len(row) else None
        desc = row[col["description"]] if col["description"] < len(row) else None
        label = str(label).strip() if label is not None else ""
        desc = str(desc).strip() if desc is not None else ""
        if not label:
            continue  # skip blank rows
        parsed.append({"label": label, "description": desc})

    return parsed


async def import_topics_from_excel(file_bytes: bytes) -> dict:
    """Parse an uploaded xlsx and upsert each row as a Topic, keyed by label.

    - New label -> insert a new Topic (id/createdAt/modifiedAt auto-generated).
    - Existing label -> update its description (and bump modifiedAt) if changed.

    Appends/updates; does NOT wipe. Returns a summary. Raises ValueError for a
    bad file/columns.
    """
    rows = _parse_rows(file_bytes)
    if not rows:
        raise ValueError("No topic rows found (need a 'label' in each row)")

    # Existing topics keyed by label, so we update instead of duplicating.
    existing = {t.label: t for t in await Topic.find_all().to_list()}

    created = 0
    updated = 0
    unchanged = 0
    for r in rows:
        topic = existing.get(r["label"])
        if topic is None:
            # Insert triggers Atlas to auto-embed; id/timestamps auto-generated.
            new = Topic(
                label=r["label"],
                description=r["description"],
                embedding=await embed_text(r["description"]),
            )
            await new.insert()
            existing[r["label"]] = new  # guard against dup labels within the sheet
            created += 1
        elif topic.description != r["description"]:
            topic.description = r["description"]
            topic.embedding = await embed_text(r["description"])
            topic.modifiedAt = datetime.now()  # not auto-set on update
            await topic.save()
            updated += 1
        else:
            unchanged += 1

    logger.info(
        f"Topic import: {created} created, {updated} updated, {unchanged} unchanged"
    )
    return {"created": created, "updated": updated, "unchanged": unchanged}
