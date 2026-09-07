import os

import requests

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")


def ask_question(question: str, timeout: int = 180) -> dict:
    """POST the question to the backend /query endpoint. Raises on network/HTTP errors."""
    response = requests.post(
        f"{API_BASE_URL}/query",
        json={"question": question},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def check_health() -> bool:
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except requests.RequestException:
        return False
