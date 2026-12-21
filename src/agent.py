"""Run an interactive Q&A session with the selected model."""

import sys
import warnings
from collections.abc import Callable
from contextlib import closing
from getpass import GetPassWarning, getpass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NoReturn, Optional

from providers import APIKeyRejectedError, AnswerStream, ClaudeClient, Message, OpenAIClient, TokenUsage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLIENTS = {"openai": OpenAIClient, "claude": ClaudeClient}


def run_qna(stream_answer: Callable[[list[Message]], AnswerStream]) -> NoReturn:
    """Prompt for questions until interrupted or the API rejects the key.

    Start with the system prompt and keep completed exchanges for follow-ups.
    """
    system_prompt = Path(__file__).resolve().with_name("SYSTEM_PROMPT").read_text(encoding="utf-8")
    messages: list[Message] = [{"role": "system", "content": system_prompt}]
    round_number = 1
    while True:
        question = input(f"Question {round_number}: ").strip()
        if not question:
            continue

        user_message = {"role": "user", "content": question}
        answer_parts: list[str] = []
        try:
            try:
                with closing(stream_answer(messages + [user_message])) as stream:
                    for event in stream:
                        if isinstance(event, TokenUsage):
                            usage = event
                            break
                        prefix = "Answer: " if not answer_parts else ""
                        print(prefix + event, end="", flush=True)
                        answer_parts.append(event)
                    else:
                        raise RuntimeError("The model stream ended before the response finished.")
            finally:
                if answer_parts:
                    print(flush=True)
        except APIKeyRejectedError:
            raise
        except RuntimeError as error:
            print(f"Error: {error}", file=sys.stderr)
            continue
        except Exception as error:
            print(f"Error: Could not get a model reply ({type(error).__name__}).", file=sys.stderr)
            continue
        print(
            f"Input tokens: {format_token_count(usage.input_tokens)} | "
            f"Output tokens: {format_token_count(usage.output_tokens)} | "
            f"Total tokens: {format_token_count(usage.total_tokens)}\n"
        )
        answer_text = "".join(answer_parts).strip()
        if not answer_text:
            print("Error: The model returned no text answer.", file=sys.stderr)
            continue
        messages.extend([user_message, {"role": "assistant", "content": answer_text}])
        round_number += 1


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

    Return 1 when input ends, the session is interrupted, or a fatal error occurs.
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
        run_qna(client.stream_answer)
    except GetPassWarning:
        print("Run this command in a terminal to enter your key securely.", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nSession ended.", file=sys.stderr)
        return 1
    except (OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
