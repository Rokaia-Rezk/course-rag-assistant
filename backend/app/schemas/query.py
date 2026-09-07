from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question about the course material.")


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
