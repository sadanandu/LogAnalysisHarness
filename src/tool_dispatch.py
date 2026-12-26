"""Define file tools and apply the harness's per-turn execution budget."""

import json
from collections.abc import Callable
from typing import Optional

from file_sandbox import FileWorkerError
from phoenix_tracer import mark_failed, set_span_value, trace_span
from tools import (
    MAX_OFFSET, MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, SEARCH_MAX_RESPONSE_BYTES, ReadResult, SearchResult,
    path_parts, search_pattern, validate_offset,
)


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
        "offset": {
            "type": "integer", "minimum": 0, "maximum": MAX_OFFSET,
            "description": (
                "Exact zero-based byte offset. To follow up on a search hit, copy its offset unchanged. "
                "To start at an earlier line, use an earlier search hit."
            ),
        },
    },
    "required": ["path"],
    "additionalProperties": False,
}
SEARCH_TOOL = {
    "name": "search_logs",
    "description": (
        "Find log lines matching a case-sensitive Python regular expression. Search a file or recurse over a directory. "
        "Use '.' to discover evidence anywhere in the approved log directory. Each hit has a path, line number, "
        "byte offset for read, and an excerpt. If complete is false, narrow the path or pattern to continue."
    ),
}
SEARCH_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "Nonempty, single-line Python regular expression."},
        "path": {"type": "string", "description": "Root-relative file or directory path, or '.' for the root."},
    },
    "required": ["query", "path"],
    "additionalProperties": False,
}
FILE_TOOLS = ((READ_TOOL, READ_INPUT_SCHEMA), (SEARCH_TOOL, SEARCH_INPUT_SCHEMA))
ReadFile = Callable[[str, int], ReadResult]
SearchLogs = Callable[[str, str], SearchResult]
ObserveToolResult = Callable[[str, object, str, bool], None]


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("File tool arguments contain duplicate keys.")
    return obj


class ToolTurn:
    """Count and execute tool calls for one answer, independent of the provider."""

    def __init__(
        self, read_file: Optional[ReadFile] = None, *, search_logs: Optional[SearchLogs] = None,
        on_tool_result: Optional[ObserveToolResult] = None,
    ):
        self.read_file = read_file
        self.search_logs = search_logs
        self.on_tool_result = on_tool_result
        self.calls = 0

    @property
    def exhausted(self) -> bool:
        return self.calls >= MAX_TOOL_CALLS

    def run(self, name: str, arguments: object) -> tuple[str, bool]:
        if self.exhausted:
            raise RuntimeError("The model returned tool calls while tools were disabled.")
        self.calls += 1
        output, failed = self._run(name, arguments)
        if self.on_tool_result is not None:
            self.on_tool_result(name, arguments, output, failed)
        return output, failed

    def _run(self, name: str, arguments: object) -> tuple[str, bool]:
        searching = name == SEARCH_TOOL["name"]
        with trace_span(f"TOOL: {name}", "TOOL", {
            "tool.name": name, "harness.tool.call_count": self.calls, "harness.tool.outcome": "failed"
        }) as span:
            try:
                if name not in (READ_TOOL["name"], SEARCH_TOOL["name"]):
                    raise ValueError("Unknown tool.")
                if isinstance(arguments, str):
                    if len(arguments) > MAX_REQUEST_BYTES or len(arguments.encode("utf-8")) > MAX_REQUEST_BYTES:
                        raise ValueError("File tool arguments exceed their byte limit.")
                    arguments = json.loads(arguments, object_pairs_hook=_unique_keys)
                if searching:
                    if not isinstance(arguments, dict) or arguments.keys() != {"query", "path"}:
                        raise ValueError("Provide a search query and a root-relative path.")
                    path, query = arguments["path"], arguments["query"]
                    path_parts(path, allow_directory=True)
                    search_pattern(query)
                    set_span_value(span, "input", {"query": query, "path": path})
                    if self.search_logs is None:
                        raise FileWorkerError("The SRT file worker is unavailable for this session.")
                    result = self.search_logs(query, path)
                    limit = SEARCH_MAX_RESPONSE_BYTES
                else:
                    if not isinstance(arguments, dict) or arguments.keys() - {"path", "offset"}:
                        raise ValueError("Provide a path and an optional byte offset.")
                    path, offset = arguments.get("path"), arguments.get("offset", 0)
                    path_parts(path)
                    validate_offset(offset)
                    set_span_value(span, "input", {"path": path, "offset": offset})
                    if self.read_file is None:
                        raise FileWorkerError("The SRT file worker is unavailable for this session.")
                    result = self.read_file(path, offset)
                    limit = MAX_RESPONSE_BYTES

                output = json.dumps(result, separators=(",", ":"))
                if len(output) > limit:
                    raise FileWorkerError("File tool output exceeds its byte limit.")
                if span is not None:
                    set_span_value(span, "output", result)
                    span.set_attribute("harness.tool.result_bytes", len(output))
                    if searching:
                        span.set_attribute("harness.tool.truncated", not result["complete"])
                    else:
                        span.set_attribute("harness.tool.offset", offset)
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
