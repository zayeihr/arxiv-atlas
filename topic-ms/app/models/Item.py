from beanie import Document
from pydantic import BaseModel


class Item(Document):
    name: str
    description: str

    class Settings:
        name = "items"


class ItemRequest(BaseModel):
    name: str
    description: str


class ItemResponse(BaseModel):
    id: str
    name: str
    description: str


class ItemToken(BaseModel):
    access_token: str
    refresh_token: str
