"""
FastAPI app with Ollama + Langfuse tracing.
Fully local, no external API dependencies.
"""

import os
import uuid
import time
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException, Depends, BackgroundTasks
from fastapi.responses import JSONResponse

from src.schemas import (
    EmbeddingsRequest, EmbeddingsResponse,
    ChatRequest, ChatResponse, ErrorResponse,
    OllamaModelInfo
)
from src.langfuse_client import (
    create_langfuse_context, track_llm_generation, 
    score_trace, parse_context_stats, score_context_stats,
    LangfuseTraceOptions, ContextStats, LangfuseContext
)
from src.cache import CacheManager
from src.middleware import quota_middleware, usage_tracker
from src.ollama_client import OllamaClient, OllamaConfig

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


# ── Lifespan: init/shutdown ───────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize resources on startup, cleanup on shutdown."""
    
    # Init Ollama client
    ollama_config = OllamaConfig(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        chat_model=os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:1b"),
    )
    app.state.ollama = OllamaClient(ollama_config)
    
    # Init cache
    app.state.cache = CacheManager(
        l1_ttl=int(os.getenv("CACHE_TTL_L1", 30)),
        l2_ttl=int(os.getenv("CACHE_TTL_L2", 21600)),
        l2_path="./.cache" if os.getenv("ENVIRONMENT") != "production" else None,
    )
    
    # Init Langfuse
    app.state.langfuse = create_langfuse_context()
    if app.state.langfuse.enabled:
        logger.info(f"✓ Langfuse enabled: {os.getenv('LANGFUSE_HOST', 'cloud')}")
    else:
        logger.info("⚠ Langfuse disabled (no credentials)")
    
    logger.info(f"✓ Ollama: {ollama_config.base_url}")
    logger.info(f"✓ Embedding model: {ollama_config.embedding_model}")
    logger.info(f"✓ Chat model: {ollama_config.chat_model}")
    
    yield
    
    # Cleanup
    await app.state.ollama.close()
    if app.state.langfuse.enabled:
        app.state.langfuse.flush()
    logger.info("✓ App shutdown complete")


# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Langfuse + Ollama Demo",
    description="Local LLM observability demo with Ollama and Langfuse",
    version="1.0.0",
    lifespan=lifespan,
)

app.middleware("http")(quota_middleware)


# ── Health + Info endpoints ───────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Basic health check."""
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "ollama": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    }


@app.get("/v2/models")
async def list_models():
    """List available Ollama models."""
    models = await app.state.ollama.list_models()
    return {
        "object": "list",
        "data": [
            {
                "id": m.get("name"),
                "object": "model",
                "created": int(time.mktime(time.strptime(m.get("modified_at", ""), "%Y-%m-%dT%H:%M:%S.%fZ"))),
                "owned_by": "ollama",
            }
            for m in models
        ],
    }


# ── POST /v2/embeddings ───────────────────────────────────────────────────────

@app.post("/v2/embeddings", response_model=EmbeddingsResponse)
async def embeddings_handler(
    request: EmbeddingsRequest,
    req: Request,
    background_tasks: BackgroundTasks,
):
    """
    Generate embeddings using local Ollama + Langfuse tracing.
    """
    user_id = req.headers.get("x-user-id", "anonymous")
    trace_id = str(uuid.uuid4())
    
    # Resolve model
    model = request.model or os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    
    # Cache key
    input_text = request.input if isinstance(request.input, str) else "|".join(request.input)
    cache_key = f"{model}:{input_text[:100]}"
    
    # 1. Check cache
    cached = await app.state.cache.get("embeddings", cache_key, model)
    if cached:
        logger.info(f"[Embeddings] Cache hit")
        if cached.get("usage"):
            usage_tracker.set_usage(
                req.state.request_id,
                cached["usage"].get("prompt_tokens", 0),
                0
            )
        return cached
    
    # 2. Cache miss: call Ollama with tracing
    lf: LangfuseContext = app.state.langfuse
    ollama = app.state.ollama
    
    input_count = len(request.input) if isinstance(request.input, list) else 1
    
    async def call_ollama_embeddings():
        """Call local Ollama for embeddings."""
        return await ollama.create_embeddings(
            input=request.input,
            model=model,
            encoding_format=request.encoding_format,
            options=request.options,
        )
    
    try:
        result = await track_llm_generation(
            lf,
            LangfuseTraceOptions(
                trace_id=trace_id,
                user_id=user_id,
                endpoint="/v2/embeddings",
                endpoint_type="embedding",
                model=model,
                provider="ollama",
                input={"input_count": input_count} if lf.capture_inputs else None,
                extract_output=lambda r: {
                    "input_count": input_count,
                    "status": "ok",
                    "vector_count": len(r.get("data", [])),
                    "embedding_dim": len(r["data"][0]["embedding"]) if r.get("data") else 0,
                },
                extract_usage=lambda r: r.get("usage", {}),
            ),
            call_ollama_embeddings,
        )
        
        # 3. Emit metrics
        has_data = 1 if result.get("data") and len(result["data"]) > 0 else 0
        score_trace(lf, trace_id, "has_output", has_data,
                   f"{len(result.get('data', []))} vectors" if has_data else "empty")
        
        # 4. Record quota usage
        usage = result.get("usage", {})
        usage_tracker.set_usage(
            req.state.request_id,
            usage.get("prompt_tokens", 0),
            0,
        )
        
        # 5. Async cache write (background task)
        background_tasks.add_task(
            app.state.cache.set, "embeddings", cache_key, model, result
        )
        
        # 6. Flush Langfuse
        lf.flush()
        
        return result
        
    except Exception as e:
        logger.error(f"[Embeddings] Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ollama error: {str(e)}")


# ── POST /v2/chat ─────────────────────────────────────────────────────────────

@app.post("/v2/chat", response_model=ChatResponse)
async def chat_handler(
    request: ChatRequest,
    req: Request,
    background_tasks: BackgroundTasks,
):
    """
    Chat completion using local Ollama + Langfuse tracing.
    """
    user_id = req.headers.get("x-user-id", "anonymous")
    trace_id = str(uuid.uuid4())
    
    # Parse context stats header
    context_stats = parse_context_stats(req.headers.get("x-context-stats"))
    
    # Resolve model
    model = request.model or os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:1b")
    
    lf: LangfuseContext = app.state.langfuse
    ollama = app.state.ollama
    
    # Convert Pydantic messages to dict for Ollama
    messages_dict = [m.model_dump(exclude_none=True) for m in request.messages]
    
    async def call_ollama_chat():
        """Call local Ollama for chat completion."""
        return await ollama.create_chat_completion(
            messages=messages_dict,
            model=model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            top_p=request.top_p,
            stream=False,
            tools=request.tools,
            options=request.options,
        )
    
    try:
        result = await track_llm_generation(
            lf,
            LangfuseTraceOptions(
                trace_id=trace_id,
                user_id=user_id,
                endpoint="/v2/chat",
                endpoint_type="chat",
                model=model,
                provider="ollama",
                input=[{"role": m.role, "content": m.content[:200]} for m in request.messages] if lf.capture_inputs else None,
                extract_output=lambda r: {
                    "role": r["choices"][0]["message"]["role"],
                    "content": r["choices"][0]["message"]["content"][:300],
                },
                extract_usage=lambda r: r.get("usage", {}),
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                extra_metadata={"context_stats": context_stats.model_dump() if context_stats else None},
            ),
            call_ollama_chat,
        )
        
        # Emit context health scores
        score_context_stats(lf, trace_id, context_stats)
        
        # Emit tool usage score
        has_tools = 1 if result.get("choices", [{}])[0].get("message", {}).get("tool_calls") else 0
        score_trace(lf, trace_id, "has_tool_calls", has_tools)
        
        # Record quota usage
        usage = result.get("usage", {})
        usage_tracker.set_usage(
            req.state.request_id,
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
        )
        
        # Flush Langfuse
        lf.flush()
        
        return result
        
    except Exception as e:
        logger.error(f"[Chat] Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ollama error: {str(e)}")


# ── Error handler ─────────────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(req: Request, exc: Exception):
    logger.error(f"[Error] {req.method} {req.url}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": {"message": "Internal server error", "type": "server_error"}},
    )