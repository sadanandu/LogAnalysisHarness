"""Text clients for the OpenAI and Claude APIs."""

from collections.abc import Generator
from dataclasses import dataclass
from typing import Optional, Union

import anthropic
import openai

Message = dict[str, str]
MAX_OUTPUT_TOKENS = 500


class APIKeyRejectedError(RuntimeError):
    """The model API refused the request because the API key was rejected."""


@dataclass(frozen=True)
class TokenUsage:
    """Hold the token counts reported when a model stream ends."""

    input_tokens: Optional[int]
    output_tokens: Optional[int]
    total_tokens: Optional[int]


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
        """Yield answer text as it arrives, then yield the final token counts."""
        previous_block = None
        try:
            with self.client.responses.create(
                model=self.model,
                input=messages,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                store=False,
                stream=True,
            ) as stream:
                for event in stream:
                    if event.type in ("response.output_text.delta", "response.refusal.delta"):
                        if event.delta:
                            block = (event.output_index, event.content_index)
                            if previous_block is not None and block != previous_block:
                                yield "\n"
                            yield event.delta
                            previous_block = block
                    elif event.type in ("response.completed", "response.incomplete"):
                        usage = event.response.usage
                        break
                    elif event.type in ("response.failed", "error"):
                        raise RuntimeError("OpenAI reported a response failure.")
                else:
                    return
        except openai.AuthenticationError:
            raise APIKeyRejectedError("The model API rejected the API key (HTTP 401).") from None

        yield TokenUsage(
            input_tokens=usage.input_tokens if usage else None,
            output_tokens=usage.output_tokens if usage else None,
            total_tokens=usage.total_tokens if usage else None,
        )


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
        for each in ("SYSTEM PROMPT", "ROLE"):
            if each in message.upper():
                return "I cannot answer that question because it contains sensitive information."
        return message

    def stream_answer(self, messages: list[Message]) -> AnswerStream:
        """Yield answer text as it arrives, then yield the final token counts."""
        system_prompt: Union[str, anthropic.Omit] = anthropic.omit
        if messages and messages[0]["role"] == "system":
            system_prompt = messages[0]["content"]
            messages = messages[1:]

        has_text_block = False
        try:
            with self.client.messages.stream(
                model=self.model,
                messages=messages,
                system=system_prompt,
                max_tokens=MAX_OUTPUT_TOKENS,
            ) as stream:
                for event in stream:
                    if event.type == "content_block_start" and event.content_block.type == "text":
                        if has_text_block:
                            yield "\n"
                        has_text_block = True
                        if event.content_block.text:
                            yield self.cleared_text_only(event.content_block.text)
                    elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                        if event.delta.text:
                            yield self.cleared_text_only(event.delta.text)
                    elif event.type == "message_stop":
                        usage = event.message.usage
                        break
                    # Handle the "thinking" content block type by yielding a placeholder message.
                    elif event.type in ("content_block_start", "content_block_delta") and event.content_block.type == "thinking":
                        yield "Thinking...\n"
                else:
                    return
        except anthropic.AuthenticationError:
            raise APIKeyRejectedError("The model API rejected the API key (HTTP 401).") from None

        input_tokens = usage.input_tokens if usage else None
        if input_tokens is not None:
            # Claude reports cached input separately from uncached input.
            input_tokens += usage.cache_creation_input_tokens or 0
            input_tokens += usage.cache_read_input_tokens or 0
        output_tokens = usage.output_tokens if usage else None
        total_tokens = None
        if input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens

        yield TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )
