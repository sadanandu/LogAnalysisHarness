"""Run an interactive Q&A session with the selected model."""

import argparse
import json
import re
import stat
import sys
import warnings
from ast import literal_eval
from contextlib import ExitStack, closing, nullcontext
from dataclasses import asdict, dataclass, field
from getpass import GetPassWarning, getpass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NoReturn, Optional, Protocol, TextIO

from file_sandbox import SRTWorker
from phoenix_tracer import configure_tracing, mark_failed, set_span_value, trace_span
from providers import APIKeyRejectedError, AnswerStream, ClaudeClient, Message, OpenAIClient, TokenUsage
from session_store import Exchange, append_turn, harness_home, open_session_file
from tool_dispatch import ReadFile
from tools import open_log_source

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLIENTS = {"openai": OpenAIClient, "claude": ClaudeClient}
READ_CALL_PREFIX = "Tool call: read("
TOOL_OUTPUT_PREFIX = "Tool output: "
ABSOLUTE_PATH = re.compile(
    r"""
    (?<![^\s(\[<{=:"'`])
    (?:
        (?P<url>[a-zA-Z][a-zA-Z\d+.-]*://[^\s"'`<>]+)
        | (?P<quote>['"`])(?P<quoted>/[^\r\n]*?)(?P=quote)
        | (?P<unclosed>['"`]/)
        | (?P<bare>/(?:\\[ \t]|[^\s"'`])*)
    )
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class ModelSettings:
    provider: str
    model: str
    api_key: str = field(repr=False)


def _read_call_path(event: str) -> Optional[str]:
    """Extract the path from a provider's formatted read call."""
    call = event.strip()
    if not call.startswith(READ_CALL_PREFIX) or not call.endswith(")"):
        return None
    try:
        arguments = literal_eval(call[len(READ_CALL_PREFIX):-1])
    except (ValueError, SyntaxError, RecursionError):
        return None
    if isinstance(arguments, dict):
        path = arguments.get("path")
        if isinstance(path, str) and path:
            return path
    return None


def _read_finished(event: str) -> bool:
    """Recognize end of file or an error in a serialized read result."""
    try:
        result = json.loads(event[len(TOOL_OUTPUT_PREFIX):])
    except json.JSONDecodeError:
        return False
    return isinstance(result, dict) and ("error" in result or result.get("next_offset") is None)


def _select_log_input(question: str, launch_dir: Path) -> tuple[Path, str]:
    """Select one POSIX path from the question and describe its scope to the model."""
    paths = set()
    for match in ABSOLUTE_PATH.finditer(question):
        if match["url"] is not None:
            continue
        if match["unclosed"] is not None:
            raise RuntimeError("Close the quotes around the absolute log path.")
        path = match["quoted"] or match["bare"]
        if ".." in path.split("/") or "\0" in path:
            raise RuntimeError("Use an absolute log path without parent traversal.")
        if match["bare"] is not None:
            path = re.sub(r"\\([ \t])", r"\1", path.rstrip(".,;:!?)]}>"))
        paths.add(Path(path))
    if len(paths) > 1:
        raise RuntimeError("Use one absolute log path per question. Give the shared directory for multiple files.")
    if not paths:
        return launch_dir, "File paths for this question are relative to the launch directory."

    source = paths.pop()
    try:
        with open_log_source(source) as (_, info):
            directory = stat.S_ISDIR(info.st_mode)
    except OSError as error:
        raise RuntimeError("Select an existing absolute log file or directory without symbolic links.") from error
    except ValueError as error:
        raise RuntimeError(str(error)) from error
    if directory:
        return source, "The absolute path in this question names the log directory. Use paths relative to it."
    return source, "The absolute path in this question names a single file. Read it using only its basename."


class StreamAnswer(Protocol):
    def __call__(self, messages: list[Message], *, read_file: ReadFile) -> AnswerStream:
        ...


def run_qna(
    stream_answer: StreamAnswer,
    session_file: TextIO,
    exchanges: list[Exchange],
    launch_dir: Path,
) -> NoReturn:
    """Prompt for questions until interrupted or the API rejects the key.

    Start with the system prompt and keep completed exchanges for follow-ups.
    """
    system_prompt = Path(__file__).resolve().with_name("SYSTEM_PROMPT").read_text(encoding="utf-8")
    messages: list[Message] = []
    for question, response in exchanges:
        messages.extend([{"role": "user", "content": question}, {"role": "assistant", "content": response}])
    round_number = len(exchanges) + 1
    while True:
        question = input(f"Question {round_number}: ").strip()
        if not question:
            continue

        user_message = {"role": "user", "content": question}
        answer_parts: list[str] = []
        visible_answer_parts: list[str] = []
        reading_path = None
        after_read_status = False
        line_open = False
        answer_started = False
        answer_text = None
        next_exchange: list[Message] = []
        status = "failed"
        with trace_span("AGENT: Q&A turn", "AGENT", {"harness.turn.number": round_number}, input_value=question) as span:
            try:
                with trace_span("CHAIN: Select log input", "CHAIN") as selection_span:
                    source, scope = _select_log_input(question, launch_dir)
                    set_span_value(selection_span, "output", {"source": str(source), "scope": scope})
                with trace_span(
                    "CHAIN: Load context",
                    "CHAIN",
                    {"harness.context.message_count": len(messages) + 2},
                    input_value={"previous_message_count": len(messages) + 1, "question": question},
                ) as context_span:
                    request_messages = [
                        {"role": "system", "content": system_prompt + "\n\n" + scope},
                        *messages,
                        user_message,
                    ]
                    set_span_value(context_span, "output", request_messages)
                try:
                    with closing(SRTWorker(source)) as worker, closing(
                        stream_answer(request_messages, read_file=worker.read)
                    ) as stream:
                        for event in stream:
                            # events received from the provider are either TokenUsage objects or strings
                            # strings are either "Thinking...\n", "\nTool call: read(...)", or "\nTool output: {...}"
                            # TokenUsage objects are received at the end of the stream and contain the input and output token counts

                            if isinstance(event, TokenUsage):
                                usage = event
                                break
                            answer_parts.append(event)
                            #This is to handle text being shown on terminal when reading file. A bit unreadbale
                            #but I will find a better way later TODO
                            if event.startswith(TOOL_OUTPUT_PREFIX):
                                if reading_path is not None and _read_finished(event):
                                    reading_path = None
                                continue

                            path = _read_call_path(event)
                            if path is not None:
                                if path != reading_path:
                                    if line_open:
                                        print()
                                    display_path = path if path.isprintable() else repr(path)
                                    print(f"Reading file: {display_path}", flush=True)
                                    after_read_status = True
                                    line_open = False
                                reading_path = path
                                continue

                            if after_read_status:
                                event = event.lstrip("\n")
                            if not event:
                                continue

                            reading_path = None
                            after_read_status = False
                            prefix = "" if answer_started else "Answer: "
                            print(prefix + event, end="", flush=True)
                            if span is not None and event not in ("Thinking...\n", "Maximum tokens reached.\n"):
                                visible_answer_parts.append(event)
                            answer_started = True
                            line_open = not event.endswith("\n")
                        else:
                            raise RuntimeError("The model stream ended before the response finished.")
                finally:
                    if line_open:
                        print(flush=True)
                answer_text = "".join(answer_parts).strip() or None
                if answer_text is not None:
                    with trace_span(
                        "CHAIN: Update context", "CHAIN", input_value={"question": question, "response": answer_text}
                    ) as context_span:
                        next_exchange = [user_message, {"role": "assistant", "content": answer_text}]
                        set_span_value(context_span, "output", next_exchange)
                    status = "completed"
            except KeyboardInterrupt:
                status = "interrupted"
                raise
            except APIKeyRejectedError:
                raise
            except RuntimeError as error:
                print(f"Error: {error}", file=sys.stderr)
                continue
            except Exception as error:
                print(f"Error: Could not get a model reply ({type(error).__name__}): {error}", file=sys.stderr)
                continue
            finally:
                try:
                    with trace_span(
                        "CHAIN: Save session",
                        "CHAIN",
                        {"harness.session.record_status": status},
                        input_value={"question": question, "response": answer_text, "status": status},
                    ) as save_span:
                        append_turn(session_file, question, answer_text, status)
                        set_span_value(save_span, "output", {"saved": True})
                except KeyboardInterrupt:
                    status = "interrupted"
                    raise
                except Exception:
                    status = "failed"
                    raise
                finally:
                    if span is not None:
                        set_span_value(span, "output", "".join(visible_answer_parts).strip() or None)
                        span.set_attribute("harness.turn.outcome", status)
                        if status == "failed":
                            mark_failed(span)
            messages.extend(next_exchange)
        print(
            f"Input tokens: {format_token_count(usage.input_tokens)} | "
            f"Output tokens: {format_token_count(usage.output_tokens)} | "
            f"Total tokens: {format_token_count(usage.total_tokens)}\n"
        )
        if answer_text is None:
            print("Error: The model returned no text answer.", file=sys.stderr)
            continue
        round_number += 1


def format_token_count(count: Optional[int]) -> str:
    """Show a reported token count or mark it unavailable when omitted."""
    return "unavailable" if count is None else str(count)


def get_api_key(legacy_key_file: Path) -> str:
    """Read a key without echoing it, with optional reuse of a legacy project key."""
    has_legacy_key = legacy_key_file.is_file()
    prompt = "API key (Enter to import the old project key): " if has_legacy_key else "API key: "
    with warnings.catch_warnings():
        warnings.simplefilter("error", GetPassWarning)
        api_key = getpass(prompt).strip()

    if not api_key and has_legacy_key:
        api_key = legacy_key_file.read_text(encoding="utf-8").strip()
    if not api_key:
        raise RuntimeError("Enter an API key to continue.")
    return api_key


def load_model_settings(config_file: Path) -> Optional[ModelSettings]:
    """Load saved provider credentials, or return None before first setup."""
    try:
        data = json.loads(config_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError:
        data = None

    if isinstance(data, dict):
        provider, model, api_key = data.get("provider"), data.get("model"), data.get("api_key")
        if (
            isinstance(provider, str) and provider in CLIENTS
            and isinstance(model, str) and model.strip()
            and isinstance(api_key, str) and api_key.strip()
        ):
            return ModelSettings(provider, model.strip(), api_key.strip())
    raise RuntimeError(f"Invalid model settings in {config_file}. Run with --configure to replace them.")


def configure_model(config_file: Path) -> ModelSettings:
    """Prompt for a provider and key, then save the selected model and credentials."""
    while True:
        provider = input("Provider (openai or claude): ").strip().lower()
        if provider in CLIENTS:
            break
        print("Choose openai or claude.")

    api_key = get_api_key(PROJECT_ROOT / provider / ".api_key")
    settings = ModelSettings(provider, CLIENTS[provider].model, api_key)
    config_file.parent.mkdir(mode=0o700, exist_ok=True)
    with TemporaryDirectory(dir=config_file.parent, prefix=".config-") as temp_dir:
        temp_file = Path(temp_dir) / "config.json"
        temp_file.touch(mode=0o600)
        temp_file.write_text(json.dumps(asdict(settings)) + "\n", encoding="utf-8")
        temp_file.replace(config_file)
    return settings


def main(argv: Optional[list[str]] = None) -> int:
    """Load the model settings and run a new or resumed Q&A session.

    Return 1 when input ends, the session is interrupted, or a fatal error occurs.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, metavar="SESSION_FILE",
                        help="resume an older transcript for the current working directory")
    parser.add_argument("--configure", action="store_true",
                        help="choose a new provider and API key before starting the session")
    parser.add_argument("--trace", action="store_true",
                        help="send spans, including their inputs and outputs, to Phoenix")
    args = parser.parse_args(argv)
    try:
        launch_dir = Path.cwd()
        config_file = harness_home() / "config.json"
        settings = None if args.configure else load_model_settings(config_file)
        if settings is None:
            settings = configure_model(config_file)
        tracing = configure_tracing(settings.provider, settings.model) if args.trace else nullcontext()
        with tracing, ExitStack() as resources:
            with trace_span(
                "CHAIN: Load session", "CHAIN", input_value={"resume": str(args.resume) if args.resume else None}
            ) as span:
                session_file, exchanges = resources.enter_context(open_session_file(args.resume))
                if span is not None:
                    set_span_value(span, "output", {
                        "session_file": Path(session_file.name).name,
                        "restored_turns": len(exchanges),
                    })
                    span.set_attribute("harness.session.restored_turns", len(exchanges))
            print(f"Session file: {session_file.name}")
            print(f"Restored {len(exchanges)} completed exchange(s).")
            client = CLIENTS[settings.provider](settings.api_key)
            client.model = settings.model
            print(f"Model: {client.model}")
            run_qna(client.stream_answer, session_file, exchanges, launch_dir)
    except APIKeyRejectedError as error:
        print(f"Error: {error} Run with --configure to update the saved key.", file=sys.stderr)
        return 1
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
