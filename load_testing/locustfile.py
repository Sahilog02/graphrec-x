"""
Load-tests the /recommend endpoint to produce real p50/p95/p99 latency numbers.

Usage:
    locust -f load_testing/locustfile.py --host http://localhost:8000
Then open http://localhost:8089, set users/spawn rate, and run.

For a headless run with numbers printed to stdout:
    locust -f load_testing/locustfile.py --host http://localhost:8000 \
        --users 50 --spawn-rate 5 --run-time 1m --headless
"""
import random

from locust import HttpUser, task, between


class RecommendationUser(HttpUser):
    wait_time = between(0.1, 1.0)
    # Adjust this range to match how many users exist in your processed dataset.
    max_user_idx = 5000

    @task(9)
    def get_recommendations(self):
        user_idx = random.randint(0, self.max_user_idx)
        self.client.get(f"/recommend/{user_idx}?k=10", name="/recommend/[user_idx]")

    @task(1)
    def health_check(self):
        self.client.get("/health")
