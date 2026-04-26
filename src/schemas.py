from pydantic import (
    BaseModel,
    Field,           # ← for Field(...)
    field_validator, # ← for @field_validator
    model_validator, # ← for @model_validator (if used)
    ConfigDict,      # ← for model config (if used)
)
from typing import Union, List, Optional, Literal, Any
from datetime import datetime


class EmbeddingsRequest(BaseModel):
    input: Union[str, List[str]] = Field(..., description="Text to embed")
    model: Optional[str] = Field(default=None, description="Ollama model name override")
    encoding_format: Literal["float", "base64"] = Field(default="float")
    options: Optional[dict] = Field(default=None, description="Ollama-specific options")
    
    @field_validator('input')
    @classmethod
    def input_not_empty(cls, v):
        if isinstance(v, list) and not v:
            raise ValueError('input list cannot be empty')
        if isinstance(v, str) and not v.strip():
            raise ValueError('input string cannot be empty')
        return v


class EmbeddingObject(BaseModel):
    object: str = "embedding"
    embedding: List[float]
    index: int


class EmbeddingsResponse(BaseModel):
    object: str = "list"
    data: List[EmbeddingObject]
    model: str
    usage: dict  # {prompt_tokens: int, total_tokens: int}


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: Optional[str] = None
    tool_calls: Optional[List[dict]] = None
    tool_call_id: Optional[str] = None


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(..., min_length=1)
    model: Optional[str] = Field(default=None)
    temperature: Optional[float] = Field(default=0.7, ge=0, le=2)
    max_tokens: Optional[int] = Field(default=None, gt=0)
    top_p: Optional[float] = Field(default=1.0, ge=0, le=1)
    stream: bool = False
    tools: Optional[List[dict]] = None  # Ollama tool definitions
    options: Optional[dict] = None  # Ollama-specific runtime options


class ChoiceMessage(BaseModel):
    role: str
    content: str
    tool_calls: Optional[List[dict]] = None


class Choice(BaseModel):
    index: int
    message: ChoiceMessage
    finish_reason: Optional[str] = None


class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int  # unix timestamp
    model: str
    choices: List[Choice]
    usage: dict  # {prompt_tokens, completion_tokens, total_tokens}
    # Ollama-specific fields (optional)
    total_duration: Optional[int] = None  # nanoseconds
    load_duration: Optional[int] = None
    prompt_eval_count: Optional[int] = None
    prompt_eval_duration: Optional[int] = None
    eval_count: Optional[int] = None
    eval_duration: Optional[int] = None


class ErrorResponse(BaseModel):
    error: dict


class OllamaModelInfo(BaseModel):
    """Response from /api/tags endpoint."""
    name: str
    model: str
    modified_at: str
    size: int
    digest: str
    details: dict