import requests

from frontend.config import API_TIMEOUT_SECONDS, API_URL


def ask(question: str, k: int = 25) -> dict:
    """Ask the deployed Hacker News API."""
    response = requests.post(
        f"{API_URL}/ask",
        json={"question": question, "k": k},
        timeout=API_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()
