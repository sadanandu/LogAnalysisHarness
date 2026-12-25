"""Free, offline checks: a scripted fake model drives the real Claude loop.

    python3 -m unittest discover -v -s tests/harness
"""

import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as Obj

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from providers import ClaudeClient, _run_read  # noqa: E402


def say(text):
    block = Obj(type="text", text="")
    message = Obj(content=[block], stop_reason="end_turn", usage=None)
    return [
        Obj(type="content_block_start", content_block=block),
        Obj(type="content_block_delta", delta=Obj(type="text_delta", text=text)),
        Obj(type="content_block_stop", content_block=block),
        Obj(type="message_stop", message=message),
    ]


def call_read(path, offset):
    block = Obj(type="tool_use", id="t1", name="read", input={"path": path, "offset": offset})
    return [Obj(type="message_stop", message=Obj(content=[block], stop_reason="tool_use", usage=None))]


def play(script):
    """Return the scripted harness's text events without trailing newlines."""
    client = ClaudeClient("fake-key")
    print(len(script), "scripted replies")
    replies = list(script)

    def stream(**_):
        return nullcontext(replies.pop(0) if replies else ())

    client.client = Obj(messages=Obj(stream=stream))
    events = client.stream_answer([{"role": "user", "content": "hi"}])
    return [event.rstrip("\n") for event in events if isinstance(event, str)]


class HarnessTests(unittest.TestCase):
    def test_missing_file_returns_an_error_to_the_model(self):
        output, is_error = _run_read("read", {"path": "/no/such/file.log"})
        self.assertTrue(is_error)
        self.assertIn("error", json.loads(output))

    def test_answer_may_contain_the_word_role(self):
        self.assertIn("The role was not granted.", play([say("The role was not granted.")]))

    def test_model_can_answer_after_using_all_ten_reads(self):
        with tempfile.NamedTemporaryFile() as log:
            events = play([call_read(log.name, 0)] * 10 + [say("Maximum tool calls reached.\n")])
        self.assertIn("Maximum tool calls reached.", events)


if __name__ == "__main__":
    unittest.main()
