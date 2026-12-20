import os

API_URL = os.environ.get(
    "HN_API_URL",
    "http://localhost:8000",
).rstrip("/")

API_TIMEOUT_SECONDS = 90
