from app.models.Item import ItemRequest, ItemResponse
from app.utils.helpers import override_decorator_on_test_env_wrapper
from app.utils.logger_util import logger_wraps

# In-memory state variables
items = []
item_id_counter = 1


@override_decorator_on_test_env_wrapper(logger_wraps)
def create_item(item: ItemRequest) -> ItemResponse:
    global item_id_counter
    new_item = ItemResponse(id=item_id_counter, **item.model_dump())
    items.append(new_item)
    item_id_counter += 1
    return new_item


@override_decorator_on_test_env_wrapper(logger_wraps)
def get_items() -> list[ItemResponse]:
    return items


def reset_state():
    """Resets the in-memory items and counter (used for testing)."""
    global items, item_id_counter
    items.clear()
    item_id_counter = 1
