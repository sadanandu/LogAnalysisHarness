"""Streaming clients for the OpenAI and Claude APIs."""

import json
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import Optional, Union

import anthropic
import openai

from tools import ReadResult, read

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
        return TokenUsage(
            _add_counts(self.input_tokens, other.input_tokens),
            _add_counts(self.output_tokens, other.output_tokens),
            _add_counts(self.total_tokens, other.total_tokens),
        )


def _add_counts(first: Optional[int], second: Optional[int]) -> Optional[int]:
    return None if first is None or second is None else first + second


def _run_read(name: str, arguments: object) -> tuple[str, bool]:
    """Return serialized tool output and whether it represents an error."""
    try:
        #print(f"Tool call: {name}({arguments})", flush=True)
        if name != READ_TOOL["name"]:
            raise ValueError("Unknown tool.")
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not isinstance(arguments, dict) or arguments.keys() - {"path", "offset"}:
            raise ValueError("Provide a path and an optional byte offset.")
        path = arguments.get("path")
        offset = arguments.get("offset", 0)
        #print(f"Reading file {path} at offset {offset}", flush=True)
        if not isinstance(path, str) or not path or type(offset) is not int or offset < 0:
            raise ValueError("Provide a file path and a nonnegative integer offset.")
        try:
            #print(f"Calling read({path}, {offset})", flush=True)
            #print(read)
            return json.dumps(read(path, offset)), False
        except Exception as error:
            print(f"Error reading file {path} at offset {offset}: {error}", flush=True)
    except json.JSONDecodeError:
        error = "Invalid JSON arguments."
    except ValueError as exc:
        error = str(exc)
    except OSError:
        error = "Could not read the selected file."
    return json.dumps({"error": error}), True


AnswerStream = Generator[Union[str, TokenUsage], None, None]


class OpenAIClient:
    """Adapt the OpenAI Responses API to the harness's text answer interface."""

    model = "gpt-5.4-mini"

    def __init__(self, api_key: str):
        self.client = openai.OpenAI(
            api_key=api_key,
            timeout=60.0,
            max_retries=0,
        )

    def stream_answer(self, messages: list[Message]) -> AnswerStream:
        """Stream the answer and run read calls through the caller's file reader."""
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
                incomplete = False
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
                            block = (event.output_index, event.content_index)
                            if has_text and block != previous_block:
                                yield "\n"
                            yield event.delta
                            has_text = True
                            previous_block = block
                        elif event.type in ("response.completed", "response.incomplete"):
                            response = event.response
                            incomplete = event.type == "response.incomplete"
                            break
                        elif event.type in ("response.failed", "error"):
                            raise RuntimeError("OpenAI reported a response failure.")

                if response is None:
                    return
                usage = response.usage
                total += TokenUsage(
                    input_tokens=usage.input_tokens if usage else None,
                    output_tokens=usage.output_tokens if usage else None,
                    total_tokens=usage.total_tokens if usage else None,
                )
                if incomplete:
                    break
                calls = [item for item in response.output if item.type == "function_call"]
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
        self.client = anthropic.Anthropic(
            auth_token=api_key,
            timeout=60.0,
            max_retries=0,
        )

    def cleared_text_only(self, message):
        if type(message) is str:
            for each in ("SYSTEM PROMPT", "ROLE"):
                if each in message.upper():
                    return "I cannot answer that question because it contains sensitive information."
        return message

    def stream_answer(self, messages: list[Message]) -> AnswerStream:
        """Stream the answer and run read calls through the caller's file reader."""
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
                with self.client.messages.stream(
                    model=self.model,
                    messages=request_messages,
                    system=system_prompt,
                    max_tokens=MAX_TOKENS,
                    **options,
                ) as stream:
                    for event in stream:
                        #print(event, flush=True)

                        if event.type == "content_block_start":
                            block = event.content_block
                            if block.type == "text":
                                if has_text_block:
                                    yield "\n"
                                has_text_block = True
                                if block.text:
                                    yield self.cleared_text_only(block.text)
                            elif block.type == "thinking":
                                yield "Thinking...\n"
                        elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                            if event.delta.text:
                                yield self.cleared_text_only(event.delta.text)
                        elif event.type == "content_block_stop":
                            if event.content_block.type == "text":
                                has_text_block = False
                        elif event.type == "message_stop":
                            response = event.message
                            break
                        #print("Loop done", flush=True)

                if response is None:
                    return
                
                usage = response.usage
                input_tokens = usage.input_tokens if usage else None
                output_tokens = usage.output_tokens if usage else None
    
                if input_tokens is not None:
                    # Claude reports cached input separately from uncached input.
                    input_tokens += usage.cache_creation_input_tokens or 0
                    input_tokens += usage.cache_read_input_tokens or 0
                total += TokenUsage(input_tokens, output_tokens, _add_counts(input_tokens, output_tokens))
                if response.stop_reason == "max_tokens":
                    yield "Maximum tokens reached.\n"
                    break
                if calls_left <= 0:
                    raise RuntimeError("Claude returned tool calls while tools were disabled.")
                #Handling tool calls
                calls = [block for block in response.content if block.type == "tool_use"]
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
