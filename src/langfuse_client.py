"""
Langfuse observability client - Python equivalent of the TypeScript module.
Pattern: trace → generation → scores → flush
"""

import os
import json
import logging
from typing import Optional, Any, Callable, Awaitable, TypeVar, Literal
from datetime import datetime
from contextlib import asynccontextmanager

from langfuse import Langfuse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

T = TypeVar('T')


# ── Types ─────────────────────────────────────────────────────────────────────

class LangfuseContext(BaseModel):
    """Context wrapper for Langfuse client with privacy controls."""
    enabled: bool = False
    client: Optional[Langfuse] = None
    capture_inputs: bool = False
    capture_outputs: bool = False
    
    class Config:
        arbitrary_types_allowed = True
    
    def flush(self):
        """Flush buffered events to Langfuse (non-blocking in prod)."""
        if self.enabled and self.client:
            try:
                self.client.flush()
            except Exception as e:
                logger.warning(f"[Langfuse] Flush error (non-fatal): {e}")


class LangfuseTraceOptions(BaseModel):
    """Options for creating a trace + generation."""
    trace_id: str
    user_id: str
    session_id: Optional[str] = None
    endpoint: str
    endpoint_type: Literal['chat', 'fim', 'embedding', 'summarize']
    model: str
    provider: Literal['openrouter', 'mistral', 'openai', 'anthropic', 'ollama']
    input: Optional[Any] = None
    output: Optional[Any] = None
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    language: Optional[str] = None
    routing_sort: Optional[Literal['latency', 'throughput', 'price']] = None
    extra_metadata: Optional[dict] = None


class ContextStats(BaseModel):
    """Context budget stats for tracking compaction loops."""
    system: Optional[int] = None
    tools: Optional[int] = None
    history: Optional[int] = None
    current: Optional[int] = None
    percent_used: Optional[float] = Field(None, ge=0, le=1)
    compactions_so_far: Optional[int] = None
    last_compaction_reason: Optional[str] = None
    last_compaction_at: Optional[int] = None  # unix ms


# ── Disabled no-op context ────────────────────────────────────────────────────

DISABLED = LangfuseContext(
    enabled=False,
    client=None,
    capture_inputs=False,
    capture_outputs=False
)


# ── Factory ───────────────────────────────────────────────────────────────────

def create_langfuse_context(
    secret_key: Optional[str] = None,
    public_key: Optional[str] = None,
    host: Optional[str] = None,
    capture_inputs: Optional[bool] = None,
    capture_outputs: Optional[bool] = None,
) -> LangfuseContext:
    """
    Factory: build LangfuseContext from config.
    Returns DISABLED if not configured.
    """
    secret_key = secret_key or os.getenv("LANGFUSE_SECRET_KEY")
    if not secret_key:
        return DISABLED
    
    try:
        client = Langfuse(
            secret_key=secret_key,
            public_key=public_key or os.getenv("LANGFUSE_PUBLIC_KEY"),
            host=host or os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
            flush_at=50,
            flush_interval=0,  # Manual flush for control
        )
        
        return LangfuseContext(
            enabled=True,
            client=client,
            capture_inputs=capture_inputs if capture_inputs is not None 
                        else os.getenv("LANGFUSE_CAPTURE_INPUTS", "false").lower() == "true",
            capture_outputs=capture_outputs if capture_outputs is not None 
                         else os.getenv("LANGFUSE_CAPTURE_OUTPUTS", "true").lower() != "false",
        )
    except Exception as e:
        logger.warning(f"[Langfuse] Init failed (non-fatal): {e}")
        return DISABLED


# ── Score helper ──────────────────────────────────────────────────────────────

def score_trace(
    lf: LangfuseContext,
    trace_id: str,
    name: str,
    value: float,
    comment: Optional[str] = None
):
    """Emit a per-trace numeric score. Fire-and-forget."""
    if not lf.enabled or not lf.client:
        return
    try:
        lf.client.score(
            trace_id=trace_id,
            name=name,
            value=value,
            comment=comment
        )
    except Exception as e:
        logger.warning(f"[Langfuse] score error (non-fatal): {e}")


def parse_context_stats(header: Optional[str]) -> Optional[ContextStats]:
    """Parse x-context-stats header (JSON)."""
    if not header:
        return None
    try:
        data = json.loads(header)
        if isinstance(data, dict):
            return ContextStats(**data)
    except (json.JSONDecodeError, Exception) as e:
        logger.warning(f"[Langfuse] Invalid context-stats header: {e}")
    return None


def score_context_stats(
    lf: LangfuseContext,
    trace_id: str,
    stats: Optional[ContextStats]
):
    """Emit context health metrics for auto-compaction loop detection."""
    if not stats:
        return
    
    if stats.percent_used is not None:
        score_trace(lf, trace_id, "context_percent_used", stats.percent_used,
                   f"{round(stats.percent_used * 100)}%")
        score_trace(lf, trace_id, "context_exceeded_warning", 
                   1 if stats.percent_used >= 0.80 else 0,
                   "above 80%" if stats.percent_used >= 0.80 else "below 80%")
    
    if stats.compactions_so_far is not None:
        score_trace(lf, trace_id, "compaction_count", stats.compactions_so_far,
                   stats.last_compaction_reason or "none")
    
    if stats.last_compaction_at is not None:
        age_sec = (datetime.now().timestamp() * 1000 - stats.last_compaction_at) / 1000
        score_trace(lf, trace_id, "had_recent_compaction", 
                   1 if age_sec < 60 else 0,
                   f"last compaction {round(age_sec)}s ago")


# ── Core tracing functions ────────────────────────────────────────────────────

def start_generation(
    lf: LangfuseContext,
    opts: LangfuseTraceOptions
) -> Optional[tuple]:
    """
    Create Langfuse trace + generation.
    Returns (trace, generation) or None if disabled.
    
    Order per Langfuse docs:
    1. trace.update({input}) BEFORE generation
    2. trace.generation({...}) with input
    """
    if not lf.enabled or not lf.client:
        return None
    
    # Step 1: Create trace
    trace = lf.client.trace(
        id=opts.trace_id,
        name=opts.endpoint_type,
        user_id=opts.user_id,
        session_id=opts.session_id,
        input=opts.input if lf.capture_inputs else None,
        metadata={
            "endpoint": opts.endpoint,
            "provider": opts.provider,
            **( {"routing_sort": opts.routing_sort} if opts.routing_sort else {} ),
            **(opts.extra_metadata or {}),
        },
    )
    
    # Sync input to trace level for UI
    trace.update(input=opts.input if lf.capture_inputs else None)
    
    # Step 2: Create generation as child
    generation = trace.generation(
        name=f"{opts.provider}/{opts.endpoint_type}",
        model=opts.model,
        start_time=datetime.now(),
        input=opts.input if lf.capture_inputs else None,
        model_parameters={
            **({"max_tokens": opts.max_tokens} if opts.max_tokens else {}),
            **({"temperature": opts.temperature} if opts.temperature else {}),
            **({"language": opts.language} if opts.language else {}),
        },
    )
    
    return trace, generation


def end_generation(
    trace: Any,
    generation: Any,
    lf: Optional[LangfuseContext] = None,
    output: Optional[Any] = None,
    usage: Optional[dict] = None,
    error: Optional[str] = None,
):
    """
    Finalize generation + trace.
    
    Order:
    1. generation.update({output})
    2. trace.update({output}) for UI
    3. generation.end({usage})
    4. trace.update({})
    """
    if error:
        generation.update(status_message=error, level="ERROR")
        generation.end()
        trace.update({})
    else:
        # Respect capture_outputs setting
        output_to_log = output if not lf or lf.capture_outputs else None
        
        generation.update(output=output_to_log)
        trace.update(output=output_to_log)
        generation.end(usage=usage if usage else None)
        trace.update({})


async def track_llm_generation(
    lf: LangfuseContext,
    opts: LangfuseTraceOptions,
    fn: Callable[[], Awaitable[T]],
    extract_output: Optional[Callable[[T], Any]] = None,
    extract_usage: Optional[Callable[[T], dict]] = None,
) -> T:
    """
    Convenience wrapper for async LLM calls with automatic tracing.
    
    Usage:
        result = await track_llm_generation(
            lf, opts, 
            lambda: call_llm_api(...),
            extract_output=lambda r: r.choices[0].message,
            extract_usage=lambda r: {"input": r.usage.prompt_tokens, "output": r.usage.completion_tokens}
        )
    """
    if not lf.enabled:
        return await fn()
    
    started = start_generation(lf, opts)
    if not started:
        return await fn()
    
    trace, generation = started
    
    try:
        result = await fn()
        
        end_generation(
            trace=trace,
            generation=generation,
            lf=lf,
            output=extract_output(result) if extract_output else result,
            usage=extract_usage(result) if extract_usage else None,
        )
        return result
        
    except Exception as e:
        end_generation(
            trace=trace,
            generation=generation,
            lf=lf,
            error=str(e) if isinstance(e, Exception) else repr(e),
        )
        raise