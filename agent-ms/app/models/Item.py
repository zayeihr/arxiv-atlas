from pydantic import BaseModel


class ItemRequest(BaseModel):
    name: str
    description: str


class ItemResponse(BaseModel):
    id: int
    name: str
    description: str


class ItemToken(BaseModel):
    access_token: str
    refresh_token: str
