from pydantic import BaseModel
from typing import List
from typing import Optional


class IngestRequest(BaseModel):
    path: str


class AskRequest(BaseModel):
    question: str
    top_k: int = 5
    domain: Optional[str] = None

class SourceItem(BaseModel):
    score: float
    source: str
    chunk_index: int
    text_preview: str


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceItem]

    # ✅ upgraded output format
    safety_steps: List[str]
    emergency_contacts_suggestion: List[str]
    llm_used: str  # "groq" | "retrieval"
