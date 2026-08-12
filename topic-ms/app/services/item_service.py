from app.models.Item import Item, ItemRequest, ItemResponse
from app.utils.helpers import override_decorator_on_test_env_wrapper
from app.utils.logger_util import logger_wraps


def _to_response(item: Item) -> ItemResponse:
    return ItemResponse(
        id=str(item.id),
        name=item.name,
        description=item.description,
    )


@override_decorator_on_test_env_wrapper(logger_wraps)
async def create_item(item: ItemRequest) -> ItemResponse:
    new_item = Item(**item.model_dump())
    await new_item.insert()
    return _to_response(new_item)


@override_decorator_on_test_env_wrapper(logger_wraps)
async def get_items() -> list[ItemResponse]:
    items = await Item.find_all().to_list()
    return [_to_response(item) for item in items]
