import os
import requests
from dotenv import load_dotenv


load_dotenv()

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen3:4b-instruct"
)


class LLMServiceError(Exception):
    pass

def generate_answer(messages: list[dict]) -> str:
    """Generate an answer using a local Ollama model."""

    try:
        response = requests.post(
            f"{OLLAMA_URL.rstrip('/')}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_ctx": 4096
                }
            },
            timeout=180
        )

        response.raise_for_status()

        data = response.json()
        answer = data["message"]["content"].strip()

        if not answer:
            raise LLMServiceError(
                "The local model returned an empty answer."
            )

        return answer

    except requests.exceptions.ConnectionError as error:
        raise LLMServiceError(
            "Cannot connect to Ollama. Start Ollama first."
        ) from error

    except requests.exceptions.Timeout as error:
        raise LLMServiceError(
            "The local model timed out."
        ) from error

    except (requests.exceptions.RequestException,
            KeyError, ValueError) as error:
        raise LLMServiceError(
            f"Local model request failed: {error}"
        ) from error
