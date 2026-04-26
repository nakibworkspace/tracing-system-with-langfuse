"""
Usage tracking middleware - records token usage for quota enforcement.
"""

from fastapi import Request, Response
from typing import Optional


class UsageTracker:
    """Track LLM token usage per request."""
    
    def __init__(self):
        self.usage: dict = {}  # request_id -> {input_tokens, output_tokens}
    
    def set_usage(self, request_id: str, input_tokens: int, output_tokens: int):
        self.usage[request_id] = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }
    
    def get_usage(self, request_id: str) -> Optional[dict]:
        return self.usage.get(request_id)
    
    def clear_usage(self, request_id: str):
        self.usage.pop(request_id, None)


# Global tracker instance
usage_tracker = UsageTracker()


async def quota_middleware(request: Request, call_next):
    """
    Middleware to track usage and enforce quotas.
    In production, this would check user quotas before/after request.
    """
    # Generate request ID if not present
    request_id = request.headers.get("x-request-id") or f"req_{id(request)}"
    
    # Store in request state for handlers to use
    request.state.request_id = request_id
    request.state.usage_tracker = usage_tracker
    
    # Execute request
    response: Response = await call_next(request)
    
    # After response: could deduct quota, log usage, etc.
    usage = usage_tracker.get_usage(request_id)
    if usage:
        print(f"[Quota] Request {request_id}: {usage['total_tokens']} tokens used")
        # In prod: await quota_service.deduct(user_id, usage['total_tokens'])
        usage_tracker.clear_usage(request_id)
    
    return response