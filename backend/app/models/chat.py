from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"


class ConversationMessage(BaseModel):
    role: MessageRole
    content: str
    timestamp: datetime


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    conversation_id: str | None = None
    # tenant_id is intentionally absent — it comes from the validated JWT only


class Citation(BaseModel):
    index: int
    source_url: str
    doc_title: str
    source_type: str  # blob | sql | sharepoint | email
    page_num: int | None = None


class VisualizationSpec(BaseModel):
    type: Literal["bar", "line", "pie", "scatter", "table"]
    echarts_option: dict  # ECharts option object passed through to the frontend


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    citations: list[Citation]
    visualization_spec: VisualizationSpec | None = None
    calculation_steps: list[str] | None = None
    follow_up_questions: list[str] = Field(default_factory=list)


class StreamEvent(BaseModel):
    event: Literal["token", "structured", "error"]
    data: str
