# Langfuse Tracing Demo

A FastAPI project demonstrating how to integrate Langfuse for LLM observability, 
mirroring the Cloudflare Workers pattern from the original TypeScript code.

## Features

- Langfuse tracing for `/v2/embeddings` and `/v2/chat` endpoints
- Multi-layer caching (L1 memory + L2 file)
- Privacy controls: `captureInputs` / `captureOutputs` flags
- Metric scoring: `has_output`, `context_percent_used`, `has_tool_calls`
- Quota tracking middleware
- Graceful degradation when Langfuse is disabled

## Quick Start

### 1. Clone & Setup
```bash
git clone <repo>
cd langfuse-demo
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt