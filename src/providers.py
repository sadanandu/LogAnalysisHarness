"""Streaming clients for the OpenAI and Claude APIs."""

import json
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Union

import anthropic
import openai

from phoenix_tracer import mark_failed, set_span_value, trace_span
from tools import ReadResult, read

if TYPE_CHECKING:
    from opentelemetry.trace import Span

Message = dict[str, str]
# this includes output + thinking tokens so for 30kb files this needs to be higher 
MAX_TOKENS = 8192
MAX_READ_CALLS = 10

READ_TOOL = {
    "name": "read",
    "description": (
        "Read up to 30 KiB of a user-selected file. "
        "Use next_offset to read the next page. A null next_offset means end of file."
    ),
}
READ_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "The path to the user-selected file."},
        "offset": {"type": "integer", "minimum": 0, "description": "Byte offset, starting at zero."},
    },
    "required": ["path"],
    "additionalProperties": False,
}


class APIKeyRejectedError(RuntimeError):
    """The model API refused the request because the API key was rejected."""


@dataclass(frozen=True)
class TokenUsage:
    """Hold the token counts reported when a model stream ends."""

    input_tokens: Optional[int]
    output_tokens: Optional[int]
    total_tokens: Optional[int]

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        """Add token counts by category, carrying forward any unknown counts."""
        return TokenUsage(
            _add_counts(self.input_tokens, other.input_tokens),
            _add_counts(self.output_tokens, other.output_tokens),
            _add_counts(self.total_tokens, other.total_tokens),
        )


def _add_counts(first: Optional[int], second: Optional[int]) -> Optional[int]:
    """Return the sum, or None if either count is unavailable."""
    return None if first is None or second is None else first + second

def _record_milestone(span: Optional["Span"], seen: set[str], name: str) -> None:
    """Record a named event once per request when tracing is enabled."""
    if span is not None and name not in seen:
        span.add_event(name)
        seen.add(name)


def _record_token_usage(span: Optional["Span"], usage: TokenUsage) -> None:
    """Attach each available token count to the trace span."""
    if span is not None:
        for name, count in (
            ("llm.token_count.prompt", usage.input_tokens),
            ("llm.token_count.completion", usage.output_tokens),
            ("llm.token_count.total", usage.total_tokens),
        ):
            if count is not None:
                span.set_attribute(name, count)


def _model_trace_items(items: list) -> list[dict]:
    """Copy SDK messages and tool calls without their reasoning blocks."""
    captured = []
    for item in items:
        if not isinstance(item, dict):
            item = item.model_dump(mode="json", exclude_unset=True)
        if item.get("type") in {"reasoning", "thinking", "redacted_thinking"}:
            continue
        content = item.get("content")
        if isinstance(content, list):
            item = {**item, "content": _model_trace_items(content)}
        captured.append(item)
    return captured


def _run_read(name: str, arguments: object) -> tuple[str, bool]:
    """Return serialized tool output and whether it represents an error."""
    with trace_span(
        "TOOL: read", "TOOL", {"tool.name": "read", "harness.tool.outcome": "failed"}, input_value=arguments
    ) as span:
        try:
            #print(f"Tool call: {name}({arguments})", flush=True)
            if name != READ_TOOL["name"]:
                raise ValueError("Unknown tool.")
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
                set_span_value(span, "input", arguments)
            if not isinstance(arguments, dict) or arguments.keys() - {"path", "offset"}:
                raise ValueError("Provide a path and an optional byte offset.")
            path = arguments.get("path")
            offset = arguments.get("offset", 0)
            #print(f"Reading file {path} at offset {offset}", flush=True)
            if not isinstance(path, str) or not path or type(offset) is not int or offset < 0:
                raise ValueError("Provide a file path and a nonnegative integer offset.")
            if span is not None:
                span.set_attribute("harness.tool.offset", offset)
            result = read(path, offset)
            output = json.dumps(result)
            if span is not None:
                set_span_value(span, "output", result)
                if result["next_offset"] is not None:
                    span.set_attribute("harness.tool.next_offset", result["next_offset"])
                span.set_attribute("harness.tool.outcome", "completed")
            return output, False
        except json.JSONDecodeError:
            error = "Invalid JSON arguments."
        except ValueError as exc:
            error = str(exc)
        except FileNotFoundError as exc:
            error = f"File not found: {exc.filename}"
        except OSError:
            error = "Could not read the selected file."
        result = {"error": error}
        if span is not None:
            mark_failed(span)
            set_span_value(span, "output", result)
        return json.dumps(result), True


AnswerStream = Generator[Union[str, TokenUsage], None, None]


class OpenAIClient:
    """Adapt the OpenAI Responses API to the harness's text answer interface."""

    model = "gpt-5.4-mini"

    def __init__(self, api_key: str):
        """Create the OpenAI SDK client with a 60-second timeout and no retries."""
        self.client = openai.OpenAI(
            api_key=api_key,
            timeout=60.0,
            max_retries=0,
        )

    def stream_answer(self, messages: list[Message]) -> AnswerStream:
        """Stream OpenAI answer text, handle file-read calls, and yield total token usage."""
        request_items = list(messages)
        calls_left = MAX_READ_CALLS
        total = TokenUsage(0, 0, 0)
        options = {
            "tools": [{"type": "function", **READ_TOOL, "parameters": READ_INPUT_SCHEMA, "strict": False}],
            "include": ["reasoning.encrypted_content"],
            "parallel_tool_calls": False,
        }

        try:
            has_text = False
            while True:
                previous_block = None
                if calls_left <= 0:
                    options["tool_choice"] = "none"
                response = None
                outcome = "completed"
                with trace_span(
                    "LLM", "LLM", {"llm.provider": "openai", "llm.model_name": self.model}
                ) as span:
                    if span is not None:
                        set_span_value(span, "input", _model_trace_items(request_items))
                    milestones: set[str] = set()
                    with self.client.responses.create(
                        model=self.model,
                        input=request_items,
                        max_output_tokens=MAX_TOKENS,
                        store=False,
                        stream=True,
                        **options,
                    ) as stream:
                        for event in stream:
                            if event.type in ("response.output_text.delta", "response.refusal.delta") and event.delta:
                                _record_milestone(span, milestones, "text.started")
                                block = (event.output_index, event.content_index)
                                if has_text and block != previous_block:
                                    yield "\n"
                                yield event.delta
                                has_text = True
                                previous_block = block
                            elif span is not None and event.type == "response.output_item.added":
                                if event.item.type == "reasoning":
                                    _record_milestone(span, milestones, "thinking.observed")
                                elif event.item.type == "function_call":
                                    _record_milestone(span, milestones, "tool.requested")
                            elif event.type in ("response.completed", "response.incomplete"):
                                response = event.response
                                if event.type == "response.incomplete":
                                    outcome = "incomplete"
                                break
                            elif event.type in ("response.failed", "error"):
                                raise RuntimeError("OpenAI reported a response failure.")

                    if response is None:
                        if span is not None:
                            mark_failed(span)
                        return
                    usage = response.usage
                    request_usage = TokenUsage(
                        input_tokens=usage.input_tokens if usage else None,
                        output_tokens=usage.output_tokens if usage else None,
                        total_tokens=usage.total_tokens if usage else None,
                    )
                    _record_token_usage(span, request_usage)
                    total += request_usage
                    if span is not None:
                        set_span_value(span, "output", _model_trace_items(response.output))
                        span.set_attribute("harness.model.outcome", outcome)
                    if outcome == "incomplete":
                        break
                    calls = [item for item in response.output if item.type == "function_call"]
                    if calls:
                        _record_milestone(span, milestones, "tool.requested")
                if not calls:
                    break
                if calls_left <= 0:
                    raise RuntimeError("OpenAI returned tool calls while tools were disabled.")
                if len(calls) != 1:
                    raise RuntimeError("OpenAI returned more than one tool call in a single turn.")

                call = calls[0]
                output, _ = _run_read(call.name, call.arguments)
                request_items.extend(response.output)
                request_items.append({"type": "function_call_output", "call_id": call.call_id, "output": output})
                calls_left -= 1
        except openai.AuthenticationError:
            raise APIKeyRejectedError("The model API rejected the API key (HTTP 401).") from None

        yield total


class ClaudeClient:
    """Adapt the Claude Messages API to the harness's text answer interface."""

    model = "claude-haiku-5-5"

    def __init__(self, api_key: str):
        """Create the Anthropic SDK client with an auth token, timeout, and no retries."""
        self.client = anthropic.Anthropic(
            auth_token=api_key,
            timeout=60.0,
            max_retries=0,
        )

    def cleared_text_only(self, message):
        """Refuse text chunks containing a system prompt or role header."""
        if type(message) is str:
            text = message.upper()
            if "SYSTEM PROMPT" in text or "ROLE: YOU ARE" in text:
                return "I cannot answer that question because it contains sensitive information."
        return message

    def stream_answer(self, messages: list[Message]) -> AnswerStream:
        """Stream Claude answer text, handle file-read calls, and yield total token usage."""
        system_prompt: Union[str, anthropic.Omit] = anthropic.omit
        if messages and messages[0]["role"] == "system":
            system_prompt = messages[0]["content"]
            messages = messages[1:]

        request_messages = list(messages)
        total = TokenUsage(0, 0, 0)
        calls_left = MAX_READ_CALLS

        options = {
            "tools": [{**READ_TOOL, "input_schema": READ_INPUT_SCHEMA}],
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
        }
        has_text_block = False
        try:
            while True:
                if calls_left <= 0:
                    options["tool_choice"] = {"type": "none"}
                response = None
                with trace_span(
                    "LLM", "LLM", {"llm.provider": "anthropic", "llm.model_name": self.model}
                ) as span:
                    if span is not None:
                        set_span_value(span, "input", {
                            "system": system_prompt if isinstance(system_prompt, str) else None,
                            "messages": _model_trace_items(request_messages),
                        })
                    milestones: set[str] = set()
                    with self.client.messages.stream(
                        model=self.model,
                        messages=request_messages,
                        system=system_prompt,
                        max_tokens=MAX_TOKENS,
                        **options,
                    ) as stream:
                        for event in stream:
                            #print(event, flush=True)
                            # events recevied from provider are actual events specific to provider 
                            # they can be provider specific but after processing them the events/strings that we 
                            # emit to agent need to be uniform across providers. So we need to process them and emit uniform events/strings to agent.
                            # llm as judge should run at this level, rather than at harness level
                            if event.type == "content_block_start":
                                block = event.content_block
                                if block.type == "text":
                                    if has_text_block:
                                        yield "\n"
                                    has_text_block = True
                                    if block.text:
                                        _record_milestone(span, milestones, "text.started")
                                        yield self.cleared_text_only(block.text)
                                elif block.type == "thinking":
                                    _record_milestone(span, milestones, "thinking.observed")
                                    yield "Thinking...\n"
                                elif block.type == "redacted_thinking":
                                    _record_milestone(span, milestones, "thinking.observed")
                                elif block.type == "tool_use":
                                    _record_milestone(span, milestones, "tool.requested")
                            elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                                if event.delta.text:
                                    _record_milestone(span, milestones, "text.started")
                                    yield self.cleared_text_only(event.delta.text)
                            elif event.type == "content_block_stop":
                                if event.content_block.type == "text":
                                    has_text_block = False
                            elif event.type == "message_stop":
                                response = event.message
                                break
                            #print("Loop done", flush=True)

                    if response is None:
                        if span is not None:
                            mark_failed(span)
                        return

                    usage = response.usage
                    input_tokens = usage.input_tokens if usage else None
                    output_tokens = usage.output_tokens if usage else None
                    if input_tokens is not None:
                        # Claude reports cached input separately from uncached input.
                        input_tokens += usage.cache_creation_input_tokens or 0
                        input_tokens += usage.cache_read_input_tokens or 0
                    request_usage = TokenUsage(input_tokens, output_tokens, _add_counts(input_tokens, output_tokens))
                    _record_token_usage(span, request_usage)
                    total += request_usage
                    reached_token_limit = response.stop_reason == "max_tokens"
                    if span is not None:
                        set_span_value(span, "output", _model_trace_items(response.content))
                        span.set_attribute("harness.model.outcome", "incomplete" if reached_token_limit else "completed")
                    if not reached_token_limit and calls_left > 0:
                        calls = [block for block in response.content if block.type == "tool_use"]
                        if calls:
                            _record_milestone(span, milestones, "tool.requested")
                if reached_token_limit:
                    yield "Maximum tokens reached.\n"
                    break
                if calls_left <= 0:
                    msg =  "Maximum tool calls reached.\n"
                    yield msg
                    result = {
                        "type": "tool_result",
                        "tool_use_id": None,
                        "content": msg,
                        "is_error": True,
                    }
                    request_messages.extend([
                        {"role": "assistant", "content": response.content},
                        {"role": "user", "content": [result]},
                    ])                    
                    continue
                #print("Calls:", calls, flush=True)
                if calls:
                    # The SDK has assembled input_json_delta events into the tool's input.
                    call = calls[0]
                    yield f"\nTool call: {call.name}({call.input})\n"
                    output, is_error = _run_read(call.name, call.input)
                    result = {
                        "type": "tool_result",
                        "tool_use_id": call.id,
                        "content": output,
                        "is_error": is_error,
                    }
                    yield f"Tool output: {output}\n"
                    request_messages.extend([
                        {"role": "assistant", "content": response.content},
                        {"role": "user", "content": [result]},
                    ])
                    calls_left -= 1
                if response.stop_reason == "end_turn":
                    break

        except anthropic.AuthenticationError:
            raise APIKeyRejectedError("The model API rejected the API key (HTTP 401).") from None

        yield total
