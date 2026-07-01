"""
Caches computed recommendations so repeat requests for the same user don't
re-run the full 3-stage funnel. This is the single detail that turns a model
demo into something that behaves like a real low-latency service.
"""
import json
import os
from typing import Optional

import redis


class RecommendationCache:
    def __init__(self):
        host = os.getenv("REDIS_HOST", "localhost")
        port = int(os.getenv("REDIS_PORT", 6379))
        self.ttl = int(os.getenv("REDIS_TTL_SECONDS", 3600))
        self.client = redis.Redis(host=host, port=port, decode_responses=True)

    def _key(self, user_idx: int, k: int) -> str:
        return f"rec:user:{user_idx}:k:{k}"

    def get(self, user_idx: int, k: int) -> Optional[list]:
        try:
            raw = self.client.get(self._key(user_idx, k))
            return json.loads(raw) if raw else None
        except redis.exceptions.ConnectionError:
            return None  # fail open — API still works without cache, just slower

    def set(self, user_idx: int, k: int, items: list) -> None:
        try:
            self.client.setex(self._key(user_idx, k), self.ttl, json.dumps(items))
        except redis.exceptions.ConnectionError:
            pass
