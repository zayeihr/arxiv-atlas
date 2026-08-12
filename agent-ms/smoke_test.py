import asyncio
from unittest.mock import AsyncMock, patch

from app import graph


async def main():
    with (
        patch.object(graph, "get_similar", AsyncMock(return_value=[])),
        patch.object(graph, "get_distribution", AsyncMock(return_value={})),
        # Coverage-gap runs every pass; patch it too or this offline wiring
        # check would attempt a real HTTP call.
        patch.object(graph, "get_low_confidence_articles", AsyncMock(return_value=[])),
    ):
        state = await graph.build_graph().ainvoke({})
    print(state.get("summary"))


asyncio.run(main())
