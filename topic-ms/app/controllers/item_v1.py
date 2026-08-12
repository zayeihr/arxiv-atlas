from fastapi import APIRouter, Depends

from app.models.Api import ApiResponse
from app.models.Item import ItemRequest, ItemResponse, ItemToken
from app.services.item_service import create_item, get_items
from app.utils.auth_util import retrieve_cookie_or_auth_header_token

router = APIRouter()

PROTECTED = Depends(retrieve_cookie_or_auth_header_token)


@router.post("/items")
async def create_item_endpoint(item: ItemRequest) -> ItemResponse:
    return await create_item(item)


@router.get("/items")
async def get_items_endpoint() -> ApiResponse[list[ItemResponse]]:
    return ApiResponse(data=await get_items())


@router.get("/tokens", dependencies=[PROTECTED])
def get_tokens_endpoint() -> ApiResponse[ItemToken]:
    from app.configs.contextvars import request as ctx_request

    try:
        access_token = ctx_request.value.state.access_token
    except Exception:
        access_token = None

    try:
        refresh_token = ctx_request.value.state.refresh_token
    except Exception:
        refresh_token = None

    token: ItemToken = {"access_token": access_token, "refresh_token": refresh_token}

    return ApiResponse(data=token)
