"""Script both adapters without model or sandbox calls."""

import json
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from file_sandbox import FileWorkerError  # noqa: E402
from providers import ClaudeClient, OpenAIClient, TokenUsage  # noqa: E402
from tool_dispatch import MAX_TOOL_CALLS, ToolTurn  # noqa: E402


READ_RESPONSE = {"header": "file", "text": "test log contents", "footer": "end", "next_offset": None}
CLAUDE_USAGE = Obj(input_tokens=2, output_tokens=3, cache_creation_input_tokens=None, cache_read_input_tokens=None)
OPENAI_USAGE = Obj(input_tokens=2, output_tokens=3, total_tokens=5)
MESSAGES = [{"role": "user", "content": "hi"}]


def say(text):
    block = Obj(type="text", text="")
    message = Obj(content=[block], stop_reason="end_turn", usage=CLAUDE_USAGE)
    return [
        Obj(type="content_block_start", content_block=block),
        Obj(type="content_block_delta", delta=Obj(type="text_delta", text=text)),
        Obj(type="content_block_stop", content_block=block),
        Obj(type="message_stop", message=message),
    ]


def call_read(path, offset, *, stop_reason="tool_use"):
    tool = Obj(type="tool_use", id="t1", name="read", input={"path": path, "offset": offset})
    thought = Obj(type="thinking", thinking="preserve thinking", signature="test signature")
    message = Obj(content=[thought, tool], stop_reason=stop_reason, usage=CLAUDE_USAGE)
    return [Obj(type="message_stop", message=message)]


def openai_response(output, *, text=None):
    events = []
    if text:
        events.append(Obj(type="response.output_text.delta", delta=text, output_index=0, content_index=0))
    events.append(Obj(type="response.completed", response=Obj(output=output, usage=OPENAI_USAGE)))
    return events


def play(client, script, **turn_options):
    """Run a provider script and record stable copies of its outgoing requests."""
    requests = []
    replies = iter(script)

    def stream(**options):
        key = "input" if isinstance(client, OpenAIClient) else "messages"
        requests.append({**options, key: list(options[key])})
        return nullcontext(next(replies))

    client.client = Obj(messages=Obj(stream=stream), responses=Obj(create=stream))
    return list(client.stream_answer(MESSAGES, **turn_options)), requests


class HarnessTests(unittest.TestCase):
    def test_missing_file_returns_an_error_to_the_model(self):
        worker = Mock(side_effect=ValueError("File not found in the approved log directory."))
        output, is_error = ToolTurn(worker).run("read", {"path": "missing.log"})
        self.assertTrue(is_error)
        self.assertIn("error", json.loads(output))
        worker.assert_called_once_with("missing.log", 0)

    def test_failed_worker_does_not_fall_back_to_host_read(self):
        host_file = Path(__file__).name
        worker = Mock(side_effect=FileWorkerError("The SRT worker timed out."))
        output, is_error = ToolTurn(worker).run("read", {"path": host_file})
        self.assertTrue(is_error)
        self.assertEqual(json.loads(output), {"error": "The SRT worker timed out."})
        worker.assert_called_once_with(host_file, 0)

    def test_invalid_paths_do_not_reach_the_worker(self):
        worker = Mock()
        for path in ("/other/run.log", "../run.log", "jobs/../run.log", "test\0.log"):
            with self.subTest(path=path):
                self.assertTrue(ToolTurn(worker).run("read", {"path": path})[1])
        worker.assert_not_called()

    def test_answer_may_contain_the_word_role(self):
        events, _ = play(ClaudeClient("fake-key"), [say("The role was not granted.")])
        self.assertIn("The role was not granted.", events)

    def test_claude_reads_via_worker_and_preserves_signed_thinking(self):
        worker = Mock(return_value=READ_RESPONSE)
        tool_response = call_read("jobs/run.log", 3)
        events, requests = play(ClaudeClient("fake-key", read_file=worker), [tool_response, say("Done.")])
        worker.assert_called_once_with("jobs/run.log", 3)
        self.assertIn("Done.", events)
        self.assertEqual(events[-1], TokenUsage(4, 6, 10))
        self.assertIs(requests[1]["messages"][-2]["content"], tool_response[0].message.content)
        self.assertEqual(json.loads(requests[1]["messages"][-1]["content"][0]["content"]), READ_RESPONSE)

    def test_openai_reads_via_worker_and_preserves_reasoning_item(self):
        worker = Mock(return_value=READ_RESPONSE)
        tool = Obj(type="function_call", name="read", arguments='{"path":"jobs/run.log","offset":3}', call_id="call_1")
        reasoning = Obj(type="reasoning", encrypted_content="signed response content")
        events, requests = play(OpenAIClient("fake-key", read_file=worker), [
            openai_response([reasoning, tool]), openai_response([], text="Done.")
        ])
        worker.assert_called_once_with("jobs/run.log", 3)
        self.assertEqual(events, ["Done.", TokenUsage(4, 6, 10)])
        self.assertIs(requests[1]["input"][1], reasoning)
        self.assertIs(requests[1]["input"][2], tool)
        self.assertEqual(json.loads(requests[1]["input"][3]["output"]), READ_RESPONSE)

    def test_claude_truncated_tool_call_reports_usage_without_execution(self):
        worker = Mock(return_value=READ_RESPONSE)
        events, requests = play(ClaudeClient("fake-key", read_file=worker), [call_read("run.log", 0, stop_reason="max_tokens")])
        self.assertEqual(events, ["Maximum tokens reached.\n", TokenUsage(2, 3, 5)])
        self.assertEqual(len(requests), 1)
        worker.assert_not_called()

    def test_turn_callback_overrides_default_for_both_providers(self):
        call = Obj(type="function_call", name="read", arguments='{"path":"run.log"}', call_id="call_1")
        for provider, request, final in (
            (ClaudeClient, call_read("run.log", 0), say("Done.")),
            (OpenAIClient, openai_response([call]), openai_response([], text="Done.")),
        ):
            with self.subTest(provider=provider):
                default = Mock(return_value=READ_RESPONSE)
                selected = Mock(return_value=READ_RESPONSE)
                client = provider("fake-key", read_file=default)
                play(client, [request, final], read_file=selected)
                selected.assert_called_once_with("run.log", 0)
                default.assert_not_called()
                play(client, [request, final])
                default.assert_called_once_with("run.log", 0)

    def test_both_providers_can_answer_after_using_the_tool_budget(self):
        call = Obj(type="function_call", name="read", arguments='{"path":"run.log"}', call_id="call_1")
        for provider, request, final, disabled in (
            (ClaudeClient, call_read("run.log", 0), say("Finished."), {"type": "none"}),
            (OpenAIClient, openai_response([call]), openai_response([], text="Finished."), "none"),
        ):
            with self.subTest(provider=provider):
                worker = Mock(return_value=READ_RESPONSE)
                events, requests = play(provider("fake-key", read_file=worker), [request] * MAX_TOOL_CALLS + [final])
                self.assertIn("Finished.", events)
                self.assertEqual(requests[-1]["tool_choice"], disabled)
                self.assertEqual(worker.call_count, MAX_TOOL_CALLS)


if __name__ == "__main__":
    unittest.main()
