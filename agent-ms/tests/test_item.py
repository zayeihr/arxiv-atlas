import pytest

from app.models.Item import ItemRequest, ItemResponse
from app.services.item_service import create_item, get_items, reset_state


@pytest.fixture(autouse=True)
def _setup_and_teardown():
    """Fixture to reset the state before each test."""
    reset_state()


def test_create_item():
    item_data = ItemRequest(name="Test Item", description="A test item description")
    new_item = create_item(item_data)

    assert isinstance(new_item, ItemResponse)
    assert new_item.name == item_data.name
    assert new_item.description == item_data.description
    assert new_item.id == 1


def test_get_items():
    item1 = ItemRequest(name="Item 1", description="Description 1")
    item2 = ItemRequest(name="Item 2", description="Description 2")

    create_item(item1)
    create_item(item2)
    items_list = get_items()

    assert isinstance(items_list, list)
    assert len(items_list) == 2
    assert items_list[0].name == item1.name
    assert items_list[1].name == item2.name
