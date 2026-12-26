"""Streaming clients for the OpenAI and Claude APIs."""

from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Union

import anthropic
import openai

from phoenix_tracer import mark_failed, set_span_value, trace_span
from tool_dispatch import FILE_TOOLS, READ_INPUT_SCHEMA, READ_TOOL, ObserveToolResult, ReadFile, SearchLogs, ToolTurn

if TYPE_CHECKING:
    from opentelemetry.trace import Span

Message = dict[str, str]
# this includes output + thinking tokens so for 30kb files this needs to be higher 
MAX_TOKENS = 8192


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


AnswerStream = Generator[Union[str, TokenUsage], None, None]


class OpenAIClient:
    """Adapt the OpenAI Responses API to the harness's text answer interface."""

    model = "gpt-5.4-mini"

    def __init__(self, api_key: str, *, read_file: Optional[ReadFile] = None):
        """Create the OpenAI SDK client with a 60-second timeout and no retries."""
        self.read_file = read_file
        self.client = openai.OpenAI(
            api_key=api_key,
            timeout=60.0,
            max_retries=0,
        )

    def stream_answer(
        self, messages: list[Message], *, read_file: Optional[ReadFile] = None,
        search_logs: Optional[SearchLogs] = None, on_tool_result: Optional[ObserveToolResult] = None,
    ) -> AnswerStream:
        """Stream OpenAI answer text, handle file-read calls, and yield total token usage."""
        request_items = list(messages)
        tools = ToolTurn(self.read_file if read_file is None else read_file,
                         search_logs=search_logs, on_tool_result=on_tool_result)
        total = TokenUsage(0, 0, 0)
        options = {
            "tools": [{"type": "function", **tool, "parameters": schema, "strict": False} for tool, schema in (FILE_TOOLS if search_logs else FILE_TOOLS[:1])],
            "include": ["reasoning.encrypted_content"],
            "parallel_tool_calls": False,
        }

        try:
            has_text = False
            while True:
                previous_block = None
                if tools.exhausted:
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
                if len(calls) != 1:
                    raise RuntimeError("OpenAI returned more than one tool call in a single turn.")

                call = calls[0]
                output, _ = tools.run(call.name, call.arguments)
                request_items.extend(response.output)
                request_items.append({"type": "function_call_output", "call_id": call.call_id, "output": output})
        except openai.AuthenticationError:
            raise APIKeyRejectedError("The model API rejected the API key (HTTP 401).") from None

        yield total


class ClaudeClient:
    """Adapt the Claude Messages API to the harness's text answer interface."""

    model = "claude-haiku-5-5"

    def __init__(self, api_key: str, *, read_file: Optional[ReadFile] = None):
        """Create the Anthropic SDK client with an auth token, timeout, and no retries."""
        self.read_file = read_file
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

    def stream_answer(
        self, messages: list[Message], *, read_file: Optional[ReadFile] = None,
        search_logs: Optional[SearchLogs] = None, on_tool_result: Optional[ObserveToolResult] = None,
    ) -> AnswerStream:
        """Stream Claude answer text, handle file-read calls, and yield total token usage."""
        system_prompt: Union[str, anthropic.Omit] = anthropic.omit
        if messages and messages[0]["role"] == "system":
            system_prompt = messages[0]["content"]
            messages = messages[1:]

        request_messages = list(messages)
        total = TokenUsage(0, 0, 0)
        tools = ToolTurn(self.read_file if read_file is None else read_file,
                         search_logs=search_logs, on_tool_result=on_tool_result)

        options = {
            "tools": [{**tool, "input_schema": schema} for tool, schema in (FILE_TOOLS if search_logs else FILE_TOOLS[:1])],
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
        }
        has_text_block = False
        try:
            while True:
                if tools.exhausted:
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
                    if not reached_token_limit:
                        calls = [block for block in response.content if block.type == "tool_use"]
                        if calls:
                            _record_milestone(span, milestones, "tool.requested")
                if reached_token_limit:
                    yield "Maximum tokens reached.\n"
                    break
                if calls:
                    if len(calls) != 1:
                        raise RuntimeError("Claude returned more than one tool call in a single turn.")
                    # The SDK has assembled input_json_delta events into the tool's input.
                    call = calls[0]
                    yield f"\nTool call: {call.name}({call.input})\n"
                    output, is_error = tools.run(call.name, call.input)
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
                if not calls:
                    break

        except anthropic.AuthenticationError:
            raise APIKeyRejectedError("The model API rejected the API key (HTTP 401).") from None

        yield total
