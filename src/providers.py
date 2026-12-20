"""Text clients for the OpenAI and Claude APIs."""

import json
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, urlopen

Message = dict[str, str]
MAX_OUTPUT_TOKENS = 100


class OpenAIClient:
    """Adapt the OpenAI Responses API to the harness's text answer interface."""

    model = "gpt-5.4-mini"

    def __init__(self, api_key: str):
        """Keep the OpenAI key for authenticating requests."""
        self.api_key = api_key

    def answer(self, messages: list[Message]) -> str:
        """Send the conversation to OpenAI and return the answer or refusal text."""
        response = post_json(
            "https://api.openai.com/v1/responses",
            {"Authorization": f"Bearer {self.api_key}"},
            {
                "model": self.model,
                "input": messages,
                "max_output_tokens": MAX_OUTPUT_TOKENS,
                "store": False,
            },
        )

        parts = []
        for item in response.get("output", []):
            if item["type"] != "message":
                continue
            for block in item["content"]:
                if block["type"] == "output_text":
                    parts.append(block["text"])
                elif block["type"] == "refusal":
                    parts.append(block["refusal"])
        return answer_text(parts)


class ClaudeClient:
    """Adapt the Claude Messages API to the harness's text answer interface."""

    model = "claude-haiku-5-5"

    def __init__(self, api_key: str):
        """Keep the Claude key for authenticating requests."""
        self.api_key = api_key

    def answer(self, messages: list[Message]) -> str:
        """Send the conversation to Claude and return the text from its reply."""
        response = post_json(
            "https://api.anthropic.com/v1/messages",
            {
                "Authorization": f"Bearer {self.api_key}",
                "anthropic-version": "2026-10-21",
            },
            {
                "model": self.model,
                "messages": messages,
                "max_tokens": MAX_OUTPUT_TOKENS,
            },
        )
        parts = []
        for item in response.get("content", []):
            if item["type"] == "text":
                parts.append(item["text"])
        return answer_text(parts)


def post_json(url: str, headers: dict[str, str], payload: dict) -> dict:
    """Send a JSON POST request and return the decoded response dictionary.

    Raise RuntimeError for HTTP or connection errors or an invalid response.
    For HTTP 429, report the wait time if the provider sends it in seconds.
    """
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    # Keep credentials on the original request if the server redirects it.
    for name, value in headers.items():
        request.add_unredirected_header(name, value)

    try:
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
    except HTTPError as error:
        if error.code == 401:
            raise RuntimeError("The model API rejected the API key (HTTP 401).") from None
        if error.code == 429:
            retry_after = error.headers.get("Retry-After", "").strip() if error.headers else ""
            message = "Model API rate or quota limit reached (HTTP 429)."
            if retry_after.isascii() and retry_after.isdecimal():
                message += f" Wait at least {retry_after} seconds before trying again."
            else:
                message += " Try again later or check your API quota and billing."
            raise RuntimeError(message) from None
        raise RuntimeError(f"Model API request failed (HTTP {error.code}).") from None
    except (OSError, HTTPException):
        raise RuntimeError("Could not complete the model API request.") from None
    except ValueError:
        raise RuntimeError("The model API request or response was invalid.") from None

    if not isinstance(result, dict):
        raise RuntimeError("The model API returned an unexpected response.")
    return result


def answer_text(parts: list[str]) -> str:
    """Join text blocks with newlines and raise RuntimeError for a blank answer."""
    answer = "\n".join(parts).strip()
    if not answer:
        raise RuntimeError("The model returned no text answer.")
    return answer
