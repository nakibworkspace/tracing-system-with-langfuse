"""
Simple multi-layer cache: L1 (memory) → L2 (optional file/disk).
Mirrors the CF Workers pattern but simplified for demo.
"""

import time
import hashlib
import json
import os
from typing import Optional, Any
from collections import OrderedDict


class LRUCache:
    """Simple in-memory LRU cache with TTL."""
    
    def __init__(self, max_size: int = 1000):
        self.cache: OrderedDict = OrderedDict()
        self.ttls: dict = {}  # key -> expiry timestamp
        self.max_size = max_size
    
    def get(self, key: str) -> Optional[Any]:
        if key not in self.cache:
            return None
        
        # Check TTL
        if key in self.ttls and time.time() > self.ttls[key]:
            self.delete(key)
            return None
        
        # Move to end (most recently used)
        self.cache.move_to_end(key)
        return self.cache[key]
    
    def set(self, key: str, value: Any, ttl_seconds: int):
        if key in self.cache:
            self.cache.move_to_end(key)
        else:
            if len(self.cache) >= self.max_size:
                # Evict oldest
                oldest = next(iter(self.cache))
                self.delete(oldest)
        
        self.cache[key] = value
        self.ttls[key] = time.time() + ttl_seconds
    
    def delete(self, key: str):
        self.cache.pop(key, None)
        self.ttls.pop(key, None)
    
    def clear(self):
        self.cache.clear()
        self.ttls.clear()


class CacheManager:
    """Multi-layer cache manager (L1 memory + L2 optional file)."""
    
    def __init__(self, l1_ttl: int = 30, l2_ttl: int = 21600, l2_path: Optional[str] = None):
        self.l1 = LRUCache(max_size=500)
        self.l1_ttl = l1_ttl
        self.l2_ttl = l2_ttl
        self.l2_path = l2_path
        os.makedirs(l2_path, exist_ok=True) if l2_path else None
    
    def _make_key(self, category: str, key: str, model: str) -> str:
        """Create unique cache key with hash."""
        raw = f"{category}:{model}:{key}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]
    
    def _l2_path(self, hashed_key: str) -> Optional[str]:
        if not self.l2_path:
            return None
        return os.path.join(self.l2_path, f"{hashed_key}.json")
    
    async def get(self, category: str, key: str, model: str) -> Optional[Any]:
        """Get from cache: L1 → L2 cascade."""
        hashed = self._make_key(category, key, model)
        
        # Try L1 first
        cached = self.l1.get(hashed)
        if cached:
            print(f"[Cache] L1 hit: {category}:{key[:20]}...")
            return cached
        
        # Try L2
        l2_file = self._l2_path(hashed)
        if l2_file and os.path.exists(l2_file):
            try:
                with open(l2_file, 'r') as f:
                    data = json.load(f)
                    # Check L2 TTL
                    if time.time() < data.get('_expiry', 0):
                        # Promote to L1
                        self.l1.set(hashed, data['value'], self.l1_ttl)
                        print(f"[Cache] L2 hit: {category}:{key[:20]}...")
                        return data['value']
                    else:
                        os.remove(l2_file)  # Expired
            except Exception as e:
                print(f"[Cache] L2 read error: {e}")
        
        return None
    
    async def set(self, category: str, key: str, model: str, value: Any):
        """Set in cache: L1 + L2 (fire-and-forget style)."""
        hashed = self._make_key(category, key, model)
        
        # Always set L1
        self.l1.set(hashed, value, self.l1_ttl)
        
        # Set L2 if configured
        l2_file = self._l2_path(hashed)
        if l2_file:
            try:
                data = {'value': value, '_expiry': time.time() + self.l2_ttl}
                with open(l2_file, 'w') as f:
                    json.dump(data, f)
            except Exception as e:
                print(f"[Cache] L2 write error: {e}")