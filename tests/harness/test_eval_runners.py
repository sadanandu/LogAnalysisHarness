"""Verify eval runner wiring without disk-image, model, or Phoenix calls."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

import run_evals  # noqa: E402
from file_sandbox import FileWorkerError  # noqa: E402
from providers import TokenUsage  # noqa: E402
from tool_dispatch import ToolTurn  # noqa: E402

# The judge's reporting stack is optional and is outside these runner tests.
with patch.dict(sys.modules, {
    name: Mock() for name in ("pandas", "phoenix.client", "phoenix.client.types.spans",
                              "phoenix.evals", "phoenix.evals.metrics")
}):
    import llm_judge_evals


CASE = {"id": "case", "log": ["restore failed"], "question": "Read ./run.log.", "min_reads": 1}
PAGE = {"header": "file", "text": "restore failed", "footer": "end", "next_offset": None}


class CodeEvalRunnerTests(unittest.TestCase):
    def test_mounts_case_logs_read_only_and_detaches_on_failure(self):
        def check_command(args, **_kwargs):
            if args[1] == "create":
                logs = Path(args[args.index("-srcfolder") + 1])
                self.assertEqual((logs / "case" / "run.log").read_text(), "restore failed\n")

        with (
            patch.object(run_evals.subprocess, "run", side_effect=check_command) as run,
            patch.object(run_evals, "open_log_root", return_value=nullcontext()) as check_root,
        ):
            with self.assertRaisesRegex(RuntimeError, "case failed"):
                with run_evals.mounted_case_logs([CASE]) as mount:
                    raise RuntimeError("case failed")

        create, attach, detach = [call.args[0] for call in run.call_args_list]
        self.assertIn("UDRO", create)
        self.assertIn("-readonly", attach)
        self.assertEqual(attach[attach.index("-mountpoint") + 1], str(mount))
        self.assertEqual(detach, ["/usr/bin/hdiutil", "detach", str(mount)])
        check_root.assert_called_once_with(mount)

    def test_both_providers_receive_the_worker_and_record_reads(self):
        for provider in ("claude", "openai"):
            with self.subTest(provider=provider):
                settings = SimpleNamespace(provider=provider, api_key="fake-key", model="test-model")
                root = Path("/mounted/case")

                def make_client(_api_key, *, read_file):
                    def stream_answer(messages):
                        self.assertEqual(messages[-1]["content"], CASE["question"])
                        yield "Before reading"
                        output, failed = ToolTurn(read_file).run("read", {"path": "./run.log"})
                        self.assertFalse(failed)
                        self.assertEqual(json.loads(output), PAGE)
                        if provider == "claude":
                            yield f"Tool output: {output}\n"
                        yield "After reading"
                        yield TokenUsage(2, 3, 5)

                    return SimpleNamespace(stream_answer=stream_answer)

                with (
                    patch.dict(run_evals.CLIENTS, {provider: make_client}),
                    patch.object(run_evals, "SRTWorker") as worker,
                ):
                    worker.return_value.read.return_value = PAGE
                    trace = run_evals.run_case(settings, CASE, root)

                worker.assert_called_once_with(root)
                worker.return_value.read.assert_called_once_with("./run.log", 0)
                worker.return_value.close.assert_called_once_with()
                self.assertEqual(trace["answer"], "After reading")
                self.assertEqual(trace["output_tokens"], 3)
                self.assertEqual(run_evals.grade(CASE, trace), [])

    def test_worker_failure_fails_the_case_even_if_the_model_answers(self):
        settings = SimpleNamespace(provider="claude", api_key="fake-key", model="test-model")
        root = Path("/mounted/case")

        def make_client(_api_key, *, read_file):
            def stream_answer(_messages):
                _, failed = ToolTurn(read_file).run("read", {"path": "./run.log"})
                self.assertTrue(failed)
                yield "After reading"

            return SimpleNamespace(stream_answer=stream_answer)

        with (
            patch.dict(run_evals.CLIENTS, {"claude": make_client}),
            patch.object(run_evals, "SRTWorker") as worker,
        ):
            worker.return_value.read.side_effect = FileWorkerError("Worker timed out.")
            trace = run_evals.run_case(settings, CASE, root)

        self.assertEqual(trace["error"], "Worker timed out.")
        self.assertTrue(run_evals.grade(CASE, trace))
        worker.return_value.close.assert_called_once_with()


class JudgeEvalRunnerTests(unittest.TestCase):
    def test_judge_uses_the_canonical_launch_dir_and_a_relative_path(self):
        log_file = "jobs/run log.txt"
        settings = SimpleNamespace(provider="claude", api_key="fake-key", model="test-model")
        root = Path.cwd().resolve()
        with (
            patch.object(llm_judge_evals.sys, "platform", "darwin"),
            patch.object(llm_judge_evals.os, "environ", {}),
            patch.object(llm_judge_evals, "open_log_root", return_value=nullcontext()) as check_root,
            patch.object(llm_judge_evals, "load_model_settings", return_value=settings),
            patch.object(llm_judge_evals, "SRTWorker") as worker,
            patch.object(llm_judge_evals, "EvalClaudeClient") as client,
            patch.object(llm_judge_evals, "trace_claude_call", return_value={"trace_id": "trace"}) as trace,
            patch.object(llm_judge_evals, "load_llm_spans", return_value=SimpleNamespace(empty=True)),
            redirect_stdout(io.StringIO()),
        ):
            llm_judge_evals.main([log_file])

        check_root.assert_called_once_with(root)
        worker.assert_called_once_with(root)
        client.assert_called_once_with("fake-key", read_file=worker.return_value.read)
        self.assertEqual(client.return_value.model, "test-model")
        trace.assert_called_once_with(client.return_value, f"What stopped the restore in the file {json.dumps(log_file)}?")
        worker.return_value.close.assert_called_once_with()

    def test_judge_rejects_absolute_and_writable_inputs_before_starting_worker(self):
        for path, expected in (("/other/run.log", "root-relative"), ("run.log", "read-only mount")):
            with self.subTest(path=path):
                with (
                    patch.object(llm_judge_evals.sys, "platform", "darwin"),
                    patch.object(llm_judge_evals, "open_log_root", side_effect=ValueError("read-only mount")),
                    patch.object(llm_judge_evals, "SRTWorker") as worker,
                    redirect_stderr(io.StringIO()) as stderr,
                    self.assertRaises(SystemExit) as error,
                ):
                    llm_judge_evals.main([path])

                self.assertEqual(error.exception.code, 2)
                self.assertIn(expected, stderr.getvalue())
                worker.assert_not_called()
