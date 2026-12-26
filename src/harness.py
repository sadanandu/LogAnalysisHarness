"""Own the approved log root, sandbox worker, and tools for a session."""

import re
import stat
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from file_sandbox import ROOT_CHANGED, FileWorkerError, SRTWorker
from session_store import Exchange, open_session_file
from tool_registry import ToolHandler, ToolRegistry
from tools import ReadResult, SearchResult, open_log_source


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
class SessionLogRoot:
    path: Path
    identity: tuple[int, int]

    def check(self) -> None:
        try:
            with open_log_source(self.path) as (_, info):
                if (info.st_dev, info.st_ino) == self.identity:
                    return
        except (OSError, ValueError):
            pass
        raise RuntimeError(ROOT_CHANGED)


@contextmanager
def _pin_log_root(path: Path) -> Iterator[SessionLogRoot]:
    with ExitStack() as stack:
        try:
            _, info = stack.enter_context(open_log_source(path))
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError("The log root must be a directory.")
        except (OSError, ValueError):
            raise RuntimeError("Use --logs-root with an existing directory outside protected paths and without symlinks.") from None
        # Keep the inode pinned even if another process removes the directory.
        yield SessionLogRoot(path, (info.st_dev, info.st_ino))


def _relative_question(question: str, root: Path, *, strict: bool = True) -> str:
    """Translate pasted log paths without changing the session's approved root."""
    def replace(match: re.Match) -> str:
        if match["url"] is not None:
            return match[0]
        if match["unclosed"] is not None:
            if strict:
                raise RuntimeError("Close the quotes around the absolute log path.")
            return "[log path]"
        path = match["quoted"] or match["bare"]
        bare = path.rstrip(".,;:!?)]}>") if match["bare"] is not None else path
        suffix = path[len(bare):]
        path = re.sub(r"\\([ \t])", r"\1", bare)
        if ".." in path.split("/") or "\0" in path:
            if strict:
                raise RuntimeError("Use a root-relative log path without parent traversal.")
            return "[log path]"
        try:
            relative = str(Path(path).relative_to(root))
        except ValueError:
            if strict:
                raise RuntimeError("Use a root-relative log path or restart with --logs-root for a different bundle.") from None
            return "[outside log root]"
        quote = match["quote"] or ""
        if not quote and any(character.isspace() for character in relative):
            quote = '"'
        return f"{quote}{relative}{quote}{suffix}"

    return ABSOLUTE_PATH.sub(replace, question).replace(str(root), ".")


class SessionHarness:
    """Route all validated file tool calls to this session's worker."""

    def __init__(self, log_root: SessionLogRoot, worker: SRTWorker):
        self._root = log_root
        self._worker = worker
        self.tools = ToolRegistry({"read": self._read, "search_logs": self._search})
        self.on_search: Optional[Callable[[str], None]] = None
        self.worker_error: Optional[str] = None

    def open_transcript(self, resume: Optional[Path]):
        return open_session_file(resume, logs_root=self._root.path)

    def prepare_question(self, question: str) -> str:
        self._root.check()
        return _relative_question(question, self._root.path)

    def restore_history(self, exchanges: list[Exchange]) -> list[Exchange]:
        return [
            (_relative_question(question, self._root.path, strict=False), self.redact(response))
            for question, response in exchanges
        ]

    def redact(self, text: str) -> str:
        return text.replace(str(self._root.path), ".")

    def _request(self, operation: ToolHandler, *args):
        try:
            return operation(*args)
        except FileWorkerError as error:
            self.worker_error = str(error)
            raise

    def _read(self, path: str, offset: int) -> ReadResult:
        result = self._request(self._worker.read, path, offset)
        return {**result, "text": self.redact(result["text"])}

    def _search(self, query: str, path: str) -> SearchResult:
        if self.on_search is not None:
            self.on_search(path)
        result = self._request(self._worker.search_logs, query, path)
        return {
            **result,
            "matches": [{**hit, "excerpt": self.redact(hit["excerpt"])} for hit in result["matches"]],
        }


@contextmanager
def open_harness(logs_root: Optional[Path] = None) -> Iterator[SessionHarness]:
    """Validate and pin the root and keep one lazy worker for the session."""
    launch_dir = Path.cwd().resolve()
    source = Path(".") if logs_root is None else logs_root.expanduser()
    while source.parts[:1] == ("..",):
        launch_dir = launch_dir.parent
        source = Path(*source.parts[1:])
    with _pin_log_root(launch_dir / source) as log_root:
        with closing(SRTWorker(log_root.path, identity=log_root.identity)) as worker:
            yield SessionHarness(log_root, worker)
