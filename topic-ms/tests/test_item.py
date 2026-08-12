from app.models.Item import ItemRequest, ItemResponse
from app.services.item_service import create_item, get_items


async def test_create_item():
    item_data = ItemRequest(name="Test Item", description="A test item description")
    new_item = await create_item(item_data)

    assert isinstance(new_item, ItemResponse)
    assert new_item.name == item_data.name
    assert new_item.description == item_data.description
    assert new_item.id


async def test_get_items():
    item1 = ItemRequest(name="Item 1", description="Description 1")
    item2 = ItemRequest(name="Item 2", description="Description 2")

    await create_item(item1)
    await create_item(item2)
    items_list = await get_items()

    assert isinstance(items_list, list)
    assert len(items_list) == 2
    assert items_list[0].name == item1.name
    assert items_list[1].name == item2.name
