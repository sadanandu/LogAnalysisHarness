"""Define file tools and apply the harness's per-turn execution budget."""

import json
from collections.abc import Callable
from typing import Optional

from file_sandbox import FileWorkerError
from phoenix_tracer import mark_failed, set_span_value, trace_span
from tools import MAX_OFFSET, MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, ReadResult, path_parts, validate_offset


MAX_TOOL_CALLS = 10
READ_TOOL = {
    "name": "read",
    "description": (
        "Read up to 30 KiB from a file in the approved log directory. "
        "Use next_offset to read the next page. A null next_offset means end of file."
    ),
}
READ_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "File path relative to the approved log directory."},
        "offset": {"type": "integer", "minimum": 0, "maximum": MAX_OFFSET, "description": "Byte offset, starting at zero."},
    },
    "required": ["path"],
    "additionalProperties": False,
}
ReadFile = Callable[[str, int], ReadResult]


class ToolTurn:
    """Count and execute tool calls for one answer, independent of the provider."""

    def __init__(self, read_file: Optional[ReadFile] = None):
        self.read_file = read_file
        self.calls = 0

    @property
    def exhausted(self) -> bool:
        return self.calls >= MAX_TOOL_CALLS

    def run(self, name: str, arguments: object) -> tuple[str, bool]:
        if self.exhausted:
            raise RuntimeError("The model returned tool calls while tools were disabled.")
        self.calls += 1
        with trace_span("TOOL: read", "TOOL", {
            "tool.name": "read", "harness.tool.call_count": self.calls, "harness.tool.outcome": "failed"
        }) as span:
            try:
                if name != READ_TOOL["name"]:
                    raise ValueError("Unknown tool.")
                if isinstance(arguments, str):
                    if len(arguments) > MAX_REQUEST_BYTES or len(arguments.encode("utf-8")) > MAX_REQUEST_BYTES:
                        raise ValueError("File tool arguments exceed their byte limit.")
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict) or arguments.keys() - {"path", "offset"}:
                    raise ValueError("Provide a path and an optional byte offset.")
                path, offset = arguments.get("path"), arguments.get("offset", 0)
                path_parts(path)
                validate_offset(offset)
                set_span_value(span, "input", {"path": path, "offset": offset})
                if self.read_file is None:
                    raise FileWorkerError("The SRT file worker is unavailable for this session.")
                result = self.read_file(path, offset)
                output = json.dumps(result, separators=(",", ":"))
                if len(output) > MAX_RESPONSE_BYTES:
                    raise FileWorkerError("File tool output exceeds its byte limit.")
                if span is not None:
                    set_span_value(span, "output", result)
                    span.set_attribute("harness.tool.offset", offset)
                    span.set_attribute("harness.tool.result_bytes", len(output))
                    span.set_attribute("harness.tool.truncated", result["next_offset"] is not None)
                    if result["next_offset"] is not None:
                        span.set_attribute("harness.tool.next_offset", result["next_offset"])
                    span.set_attribute("harness.tool.outcome", "completed")
                return output, False
            except (json.JSONDecodeError, UnicodeError, RecursionError):
                error = "Invalid JSON arguments."
            except (ValueError, FileWorkerError) as exc:
                error = str(exc)
            result = {"error": error}
            if span is not None:
                mark_failed(span)
                set_span_value(span, "output", result)
            return json.dumps(result), True
