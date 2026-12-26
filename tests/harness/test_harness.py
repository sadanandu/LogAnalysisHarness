"""Script both adapters without model or sandbox calls."""

import json
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import agent  # noqa: E402
from harness import open_harness  # noqa: E402
from file_sandbox import FileWorkerError  # noqa: E402
from providers import ClaudeClient, OpenAIClient, TokenUsage  # noqa: E402
from tool_dispatch import MAX_TOOL_CALLS, ToolTurn  # noqa: E402
from tool_registry import ToolRegistry  # noqa: E402
from tools import LogDirectory, _mount_identity, open_log_source, read  # noqa: E402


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


def attach_script(client, script):
    """Attach a fake SDK stream and record stable copies of outgoing requests."""
    requests = []
    replies = iter(script)

    def stream(**options):
        key = "input" if isinstance(client, OpenAIClient) else "messages"
        requests.append({**options, key: list(options[key])})
        return nullcontext(next(replies))

    client.client = Obj(messages=Obj(stream=stream), responses=Obj(create=stream))
    return requests


def play(client, script):
    requests = attach_script(client, script)
    return list(client.stream_answer(MESSAGES)), requests


def call_tool(provider, name, arguments, request_id):
    if provider is ClaudeClient:
        tool = Obj(type="tool_use", id=request_id, name=name, input=arguments)
        message = Obj(content=[tool], stop_reason="tool_use", usage=CLAUDE_USAGE)
        return [Obj(type="message_stop", message=message)]
    tool = Obj(type="function_call", name=name, arguments=json.dumps(arguments), call_id=request_id)
    return openai_response([tool])


def tool_result(provider, request):
    if provider is ClaudeClient:
        result = request["messages"][-1]["content"][0]
        return result["tool_use_id"], json.loads(result["content"]), result["is_error"]
    result = request["input"][-1]
    output = json.loads(result["output"])
    return result["call_id"], output, "error" in output


def final_reply(provider, answer):
    return say(answer) if provider is ClaudeClient else openai_response([], text=answer)



class HarnessTests(unittest.TestCase):
    def test_missing_file_returns_an_error_to_the_model(self):
        worker = Mock(side_effect=ValueError("File not found in the approved log directory."))
        output, is_error = ToolTurn(ToolRegistry({"read": worker})).run("read", {"path": "missing.log"})
        self.assertTrue(is_error)
        self.assertIn("error", json.loads(output))
        worker.assert_called_once_with("missing.log", 0)

    def test_failed_worker_does_not_fall_back_to_host_read(self):
        host_file = Path(__file__).name
        worker = Mock(side_effect=FileWorkerError("The SRT worker timed out."))
        output, is_error = ToolTurn(ToolRegistry({"read": worker})).run("read", {"path": host_file})
        self.assertTrue(is_error)
        self.assertEqual(json.loads(output), {"error": "The SRT worker timed out."})
        worker.assert_called_once_with(host_file, 0)

    def test_invalid_paths_do_not_reach_the_worker(self):
        worker = Mock()
        for path in ("/other/run.log", "../run.log", "jobs/../run.log", "test\0.log"):
            with self.subTest(path=path):
                self.assertTrue(ToolTurn(ToolRegistry({"read": worker})).run("read", {"path": path})[1])
        worker.assert_not_called()

    def test_answer_may_contain_the_word_role(self):
        events, _ = play(ClaudeClient("fake-key"), [say("The role was not granted.")])
        self.assertIn("The role was not granted.", events)

    def test_claude_reads_via_worker_and_preserves_signed_thinking(self):
        worker = Mock(return_value=READ_RESPONSE)
        tool_response = call_read("jobs/run.log", 3)
        events, requests = play(ClaudeClient("fake-key", tools=ToolRegistry({"read": worker})), [tool_response, say("Done.")])
        worker.assert_called_once_with("jobs/run.log", 3)
        self.assertIn("Done.", events)
        self.assertEqual(events[-1], TokenUsage(4, 6, 10))
        self.assertIs(requests[1]["messages"][-2]["content"], tool_response[0].message.content)
        self.assertEqual(json.loads(requests[1]["messages"][-1]["content"][0]["content"]), READ_RESPONSE)

    def test_openai_reads_via_worker_and_preserves_reasoning_item(self):
        worker = Mock(return_value=READ_RESPONSE)
        tool = Obj(type="function_call", name="read", arguments='{"path":"jobs/run.log","offset":3}', call_id="call_1")
        reasoning = Obj(type="reasoning", encrypted_content="signed response content")
        events, requests = play(OpenAIClient("fake-key", tools=ToolRegistry({"read": worker})), [
            openai_response([reasoning, tool]), openai_response([], text="Done.")
        ])
        worker.assert_called_once_with("jobs/run.log", 3)
        self.assertEqual(events, ["Done.", TokenUsage(4, 6, 10)])
        self.assertIs(requests[1]["input"][1], reasoning)
        self.assertIs(requests[1]["input"][2], tool)
        self.assertEqual(json.loads(requests[1]["input"][3]["output"]), READ_RESPONSE)

    def test_claude_truncated_tool_call_reports_usage_without_execution(self):
        worker = Mock(return_value=READ_RESPONSE)
        events, requests = play(ClaudeClient("fake-key", tools=ToolRegistry({"read": worker})), [call_read("run.log", 0, stop_reason="max_tokens")])
        self.assertEqual(events, ["Maximum tokens reached.\n", TokenUsage(2, 3, 5)])
        self.assertEqual(len(requests), 1)
        worker.assert_not_called()

    def test_providers_read_tool_definitions_once_and_reuse_them_across_turns(self):
        for provider in (ClaudeClient, OpenAIClient):
            with self.subTest(provider=provider):
                read_file = Mock(return_value=READ_RESPONSE)
                registry = ToolRegistry({"read": read_file})
                with patch.object(registry, "definitions", wraps=registry.definitions) as definitions:
                    client = provider("fake-key", tools=registry)
                    request = call_tool(provider, "read", {"path": "run.log"}, "call_1")
                    for _ in range(2):
                        _, requests = play(client, [request, final_reply(provider, "Done.")])
                        self.assertEqual([tool["name"] for tool in requests[0]["tools"]], ["read"])
                        self.assertIs(requests[0]["tools"], requests[1]["tools"])
                    definitions.assert_called_once_with()
                self.assertEqual(read_file.call_count, 2)

    def test_both_providers_can_answer_after_using_the_tool_budget(self):
        call = Obj(type="function_call", name="read", arguments='{"path":"run.log"}', call_id="call_1")
        for provider, request, final, disabled in (
            (ClaudeClient, call_read("run.log", 0), say("Finished."), {"type": "none"}),
            (OpenAIClient, openai_response([call]), openai_response([], text="Finished."), "none"),
        ):
            with self.subTest(provider=provider):
                worker = Mock(return_value=READ_RESPONSE)
                events, requests = play(provider("fake-key", tools=ToolRegistry({"read": worker})), [request] * MAX_TOOL_CALLS + [final])
                self.assertIn("Finished.", events)
                self.assertEqual(requests[-1]["tool_choice"], disabled)
                self.assertEqual(worker.call_count, MAX_TOOL_CALLS)


class SearchHarnessTests(unittest.TestCase):
    def test_search_validation_precedes_the_worker_and_enforces_exact_argument_shape(self):
        worker = Mock()
        turn = ToolTurn(ToolRegistry({"search_logs": worker}))
        for arguments in (
            {"path": "."}, {"query": "hit"}, {"query": "hit", "path": ".", "offset": 0},
            {"query": 3, "path": "."}, {"query": "hit", "path": 3},
            {"query": "hit", "path": "logs/../run"}, {"query": "hit", "path": "/outside"},
            {"query": "[", "path": "."}, '{"query":"hit","path":".","path":"run"}',
        ):
            with self.subTest(arguments=arguments):
                output, failed = turn.run("search_logs", arguments)
                self.assertTrue(failed)
                self.assertIn("error", json.loads(output))
        worker.assert_not_called()

    def test_shared_search_and_read_budget_and_token_total(self):
        for provider, disabled in ((ClaudeClient, {"type": "none"}), (OpenAIClient, "none")):
            with self.subTest(provider=provider.__name__):
                search = Mock(return_value={"matches": [], "complete": True, "skipped": {}, "incomplete_reasons": []})
                read_file = Mock(return_value=READ_RESPONSE)
                requests = [
                    call_tool(provider, "search_logs" if i % 2 else "read",
                              {"path": ".", "query": "error"} if i % 2 else {"path": "run"}, f"call_{i}")
                    for i in range(MAX_TOOL_CALLS)
                ]
                client = provider("fake-key", tools=ToolRegistry({"read": read_file, "search_logs": search}))
                events, model_requests = play(client, [*requests, final_reply(provider, "Done.")])
                self.assertEqual(model_requests[-1]["tool_choice"], disabled)
                self.assertEqual(read_file.call_count + search.call_count, MAX_TOOL_CALLS)
                self.assertEqual(read_file.call_count, MAX_TOOL_CALLS // 2)
                self.assertEqual(events[-1], TokenUsage(22, 33, 55))
                self.assertIn("Done.", events)

    def test_worker_error_and_invalid_request_reach_both_providers_without_fallback(self):
        for provider in (ClaudeClient, OpenAIClient):
            with self.subTest(provider=provider.__name__):
                search = Mock(side_effect=FileWorkerError("The SRT worker timed out."))
                read_file = Mock()
                script = [
                    call_tool(provider, "search_logs", {"path": ".", "query": "error"}, "failed_search"),
                    call_tool(provider, "search_logs", {"path": "/outside", "query": "error"}, "invalid_search"),
                    final_reply(provider, "The search could not complete."),
                ]
                client = provider("fake-key", tools=ToolRegistry({"read": read_file, "search_logs": search}))
                events, requests = play(client, script)
                self.assertEqual(tool_result(provider, requests[1]),
                                 ("failed_search", {"error": "The SRT worker timed out."}, True))
                request_id, output, is_error = tool_result(provider, requests[2])
                self.assertEqual(request_id, "invalid_search")
                self.assertTrue(is_error)
                self.assertIn("error", output)
                search.assert_called_once_with("error", ".")
                read_file.assert_not_called()
                self.assertIn("The search could not complete.", events)

    def test_folder_only_restore_uses_search_then_targeted_read_and_keeps_provider_transcripts(self):
        from tools import search_logs

        prefix = "09:00:01 unrelated R-900 started café\n".encode()
        spool = "rman_duplicate_spool_1"
        execution = "nested/execute_200_dbaasapi.log.1"
        answer = (
            f"R-123 failed at 09:00:10 in {spool} and succeeded after retry "
            f"at 09:02:14 in {execution}."
        )
        for provider in (ClaudeClient, OpenAIClient):
            with self.subTest(provider=provider.__name__), tempfile.TemporaryDirectory() as bundle:
                root_path = Path(bundle).resolve()
                (root_path / "nested").mkdir()
                (root_path / spool).write_bytes(prefix + b"09:00:10 R-123 failed\nprimary evidence marker\n")
                (root_path / execution).write_text("09:02:14 R-123 retry completed\n", encoding="utf-8")
                (root_path / "prepare_100_dbaasapi.log").write_text("09:00:00 R-123 started\n", encoding="utf-8")
                (root_path / "single_pass_summary_fake.txt").write_text("The restore never completed.\n", encoding="utf-8")
                transcript = StringIO()
                terminal = StringIO()
                script = [
                    call_tool(provider, "search_logs", {"path": ".", "query": r"^\d\d:\d\d:\d\d"}, "discover"),
                    call_tool(provider, "search_logs", {"path": ".", "query": "R-123"}, "correlate"),
                    call_tool(provider, "read", {"path": spool, "offset": len(prefix)}, "context"),
                    final_reply(provider, answer),
                ]
                with open_log_source(root_path) as (fd, info):
                    root = LogDirectory(fd, _mount_identity(fd, info, require_read_only=False), require_read_only_mount=False)
                    worker = Mock()
                    worker.search_logs.side_effect = lambda query, path: search_logs(root, query, path)
                    worker.read.side_effect = lambda path, offset: read(root, path, offset)
                    with (
                        patch("harness.SRTWorker", return_value=worker),
                        patch("builtins.input", side_effect=[f"{root_path} analyze what happened to the adb restore here", EOFError]),
                        redirect_stdout(terminal),
                    ):
                        with open_harness(root_path) as session:
                            client = provider("fake-key", tools=session.tools)
                            requests = attach_script(client, script)
                            with self.assertRaises(EOFError):
                                agent.run_qna(client.stream_answer, transcript, [], session)

                self.assertEqual([call[0] for call in worker.method_calls], ["search_logs", "search_logs", "read", "close"])
                worker.read.assert_called_once_with(spool, len(prefix))
                self.assertEqual({tool["name"] for tool in requests[0]["tools"]}, {"read", "search_logs"})
                self.assertNotIn(str(root_path), str(requests[0]))
                discovery = tool_result(provider, requests[1])
                self.assertEqual((discovery[0], discovery[2]), ("discover", False))
                self.assertIn("R-900", str(discovery[1]))
                request_id, correlation, failed = tool_result(provider, requests[2])
                self.assertEqual(request_id, "correlate")
                self.assertFalse(failed)
                self.assertNotIn("R-900", str(correlation))
                self.assertEqual({hit["path"] for hit in correlation["matches"]},
                                 {spool, execution, "prepare_100_dbaasapi.log"})
                self.assertIn((spool, len(prefix)), [(hit["path"], hit["offset"]) for hit in correlation["matches"]])
                request_id, context, failed = tool_result(provider, requests[3])
                self.assertEqual(request_id, "context")
                self.assertFalse(failed)
                self.assertIn("primary evidence marker", context["text"])
                progress = terminal.getvalue()
                self.assertRegex(progress, r"(?i)searching")
                self.assertNotIn("primary evidence marker", progress)
                self.assertNotIn("R-900", progress)
                self.assertNotIn(str(root_path), progress)
                self.assertIn("Input tokens: 8", progress)
                saved = json.loads(transcript.getvalue())["response"]
                self.assertIn(answer, saved)
                if provider is ClaudeClient:
                    self.assertIn("Tool call: search_logs", saved)
                    self.assertIn("Tool output:", saved)
                    self.assertIn("primary evidence marker", saved)
                else:
                    self.assertEqual(saved, answer)


if __name__ == "__main__":
    unittest.main()
