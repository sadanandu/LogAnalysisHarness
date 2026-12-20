"""Run two rounds of Q&A with the selected model."""

import sys
import warnings
from collections.abc import Callable
from getpass import GetPassWarning, getpass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

from providers import ClaudeClient, Message, ModelReply, OpenAIClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLIENTS = {"openai": OpenAIClient, "claude": ClaudeClient}
ROUNDS = 2


def run_qna(answer: Callable[[list[Message]], ModelReply]) -> None:
    """Run two rounds of Q&A and print token usage for each reply.

    Pass the conversation so far to the supplied answer function each round
    so the model can respond to follow-up questions.
    """
    messages: list[Message] = []
    for round_number in range(1, ROUNDS + 1):
        question = ""
        while not question:
            question = input(f"Question {round_number}/{ROUNDS}: ").strip()

        messages.append({"role": "user", "content": question})
        reply = answer(messages)
        if reply.text:
            print(f"Answer: {reply.text}")
        print(
            f"Input tokens: {format_token_count(reply.input_tokens)} | "
            f"Output tokens: {format_token_count(reply.output_tokens)} | "
            f"Total tokens: {format_token_count(reply.total_tokens)}\n"
        )
        if not reply.text:
            raise RuntimeError("The model returned no text answer.")
        messages.append({"role": "assistant", "content": reply.text})


def format_token_count(count: Optional[int]) -> str:
    """Show a reported token count or mark it unavailable when omitted."""
    return "unavailable" if count is None else str(count)


def get_api_key(key_file: Path) -> str:
    """Prompt for a key without echoing it in the terminal.

    Save a newly entered key to the provider's key file, or load the saved
    key when the user presses Enter at the prompt.
    """
    saved_key_exists = key_file.is_file()
    prompt = "API key (Enter to reuse saved key): " if saved_key_exists else "API key: "
    with warnings.catch_warnings():
        warnings.simplefilter("error", GetPassWarning)
        api_key = getpass(prompt).strip()

    if api_key:
        save_api_key(key_file, api_key)
        return api_key
    if saved_key_exists:
        api_key = key_file.read_text(encoding="utf-8").strip()
        if api_key:
            return api_key
    raise RuntimeError("Enter an API key to continue.")


def save_api_key(key_file: Path, api_key: str) -> None:
    """Create the provider folder if needed and replace its key file atomically.

    Write the new key to a temporary file with owner-only read and write
    permissions before moving it into place.
    """
    key_file.parent.mkdir(mode=0o700, exist_ok=True)
    # Replace the saved key only after the new file is complete.
    with TemporaryDirectory(dir=key_file.parent, prefix=".api_key-") as temp_dir:
        temp_key_file = Path(temp_dir) / ".api_key"
        temp_key_file.touch(mode=0o600)
        temp_key_file.write_text(api_key + "\n", encoding="utf-8")
        temp_key_file.replace(key_file)


def main() -> int:
    """Select a provider, load its key, and run the Q&A session.

    Return 0 after both rounds or 1 if the session is interrupted or fails.
    """
    try:
        while True:
            provider = input("Provider (openai or claude): ").strip().lower()
            if provider in CLIENTS:
                break
            print("Choose openai or claude.")

        api_key = get_api_key(PROJECT_ROOT / provider / ".api_key")
        client = CLIENTS[provider](api_key)
        print(f"Model: {client.model}")
        run_qna(client.answer)
    except GetPassWarning:
        print("Run this command in a terminal to enter your key securely.", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nSession ended.", file=sys.stderr)
        return 1
    except (OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
