import os

API_URL = os.environ.get(
    "HN_API_URL",
    "https://hn-api-978873921974.europe-west1.run.app",
).rstrip("/")

API_TIMEOUT_SECONDS = 90
