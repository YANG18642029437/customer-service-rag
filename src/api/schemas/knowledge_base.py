from pydantic import BaseModel


class IndexBuildResponse(BaseModel):
    document_count: int
    chunk_count: int
