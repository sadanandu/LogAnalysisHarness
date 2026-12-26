"""Verify eval runner wiring without disk-image, model, or Phoenix calls."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

import run_evals  # noqa: E402
from cases import CASES  # noqa: E402
from file_sandbox import FileWorkerError  # noqa: E402
from providers import ClaudeClient, OpenAIClient, TokenUsage  # noqa: E402
from test_harness import attach_script, call_tool, final_reply  # noqa: E402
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
    def test_case_logs_writes_synthetic_sources_and_cleans_them_up_on_failure(self):
        with self.assertRaisesRegex(RuntimeError, "case failed"):
            with run_evals.case_logs([CASE]) as logs:
                self.assertEqual((logs / "case" / "run.log").read_text(), "restore failed\n")
                raise RuntimeError("case failed")

        self.assertFalse(logs.exists())

    def test_both_providers_receive_the_worker_and_record_reads(self):
        for provider in ("claude", "openai"):
            with self.subTest(provider=provider):
                settings = SimpleNamespace(provider=provider, api_key="fake-key", model="test-model")

                def make_client(_api_key, *, tools, on_tool_result):
                    def stream_answer(messages):
                        self.assertEqual(messages[-1]["content"], CASE["question"])
                        yield "Before reading"
                        arguments = {"path": "./run.log"}
                        output, failed = ToolTurn(tools, on_tool_result=on_tool_result).run("read", arguments)
                        self.assertFalse(failed)
                        self.assertEqual(json.loads(output), PAGE)
                        if provider == "claude":
                            yield f"Tool output: {output}\n"
                        yield "After reading"
                        yield TokenUsage(2, 3, 5)

                    return SimpleNamespace(stream_answer=stream_answer)

                with (
                    patch.dict(run_evals.CLIENTS, {provider: make_client}),
                    patch("harness.SRTWorker") as worker,
                    tempfile.TemporaryDirectory() as folder,
                ):
                    worker.return_value.read.return_value = PAGE
                    root = Path(folder).resolve()
                    info = root.stat()
                    trace = run_evals.run_case(settings, CASE, root)

                worker.assert_called_once_with(root, identity=(info.st_dev, info.st_ino))
                worker.return_value.read.assert_called_once_with("./run.log", 0)
                worker.return_value.close.assert_called_once_with()
                self.assertEqual(trace["answer"], "After reading")
                self.assertEqual(trace["tool_calls"], [{
                    "name": "read", "arguments": {"path": "./run.log"}, "outcome": PAGE, "is_error": False,
                }])
                self.assertEqual(trace["output_tokens"], 3)
                self.assertEqual(run_evals.grade(CASE, trace), [])

    def test_worker_failure_fails_the_case_even_if_the_model_answers(self):
        settings = SimpleNamespace(provider="claude", api_key="fake-key", model="test-model")

        def make_client(_api_key, *, tools, on_tool_result):
            def stream_answer(_messages):
                arguments = {"path": "./run.log"}
                output, failed = ToolTurn(tools, on_tool_result=on_tool_result).run("read", arguments)
                self.assertTrue(failed)
                yield "After reading"

            return SimpleNamespace(stream_answer=stream_answer)

        with (
            patch.dict(run_evals.CLIENTS, {"claude": make_client}),
            patch("harness.SRTWorker") as worker,
            tempfile.TemporaryDirectory() as folder,
        ):
            worker.return_value.read.side_effect = FileWorkerError("Worker timed out.")
            trace = run_evals.run_case(settings, CASE, Path(folder).resolve())

        self.assertEqual(trace["error"], "Worker timed out.")
        self.assertTrue(run_evals.grade(CASE, trace))
        worker.return_value.close.assert_called_once_with()


RESTORE = next(case for case in CASES if case["id"] == "folder_only_adb_restore")
GOOD_ANSWER = (
    "ADB restore R-123 failed at 09:00:10 in rman_duplicate_spool_1 with ORA-19505 "
    "because backup piece P-7 was missing. Attempt 2 began at 09:01:00 in "
    "nested/execute_1770317249_dbaasapi.log.1 and succeeded at 09:02:14 in "
    "nested/execute_post_1770328799_dbaasapi.log."
)
SEARCH_ARGUMENTS = {"query": "R-123", "path": "."}
READ_ARGUMENTS = {"path": "rman_duplicate_spool_1", "offset": 100}
SEARCH_RESULT = {
    "matches": [
        {"path": path, "line": 2, "offset": 100, "excerpt": "R-123 match"}
        for path in RESTORE["search_hit_paths"]
    ],
    "complete": True,
    "skipped": {},
    "incomplete_reasons": [],
}
GOOD_CALLS = [
    {"name": "search_logs", "arguments": SEARCH_ARGUMENTS, "outcome": SEARCH_RESULT, "is_error": False},
    {"name": "read", "arguments": READ_ARGUMENTS, "outcome": PAGE, "is_error": False},
]


class SearchEvalRunnerTests(unittest.TestCase):
    def test_folder_fixture_distinguishes_rotated_logs_and_the_conflicting_summary(self):
        with run_evals.case_logs([RESTORE]) as logs:
            bundle = logs / RESTORE["id"]
            spool = (bundle / "rman_duplicate_spool_1").read_bytes()
            self.assertGreater(spool.find(b"ORA-19505"), 30 * 1024)
            self.assertIn("attempt 2 started", (bundle / "nested/execute_1770317249_dbaasapi.log.1").read_text())
            self.assertIn("completed successfully", (bundle / "nested/execute_post_1770328799_dbaasapi.log").read_text())
            self.assertIn("never completed", (bundle / "single_pass_summary_fake.txt").read_text())
            self.assertNotIn("run.log", [entry.name for entry in bundle.iterdir()])

    def test_folder_grader_rejects_original_read_only_failure_even_with_a_correct_answer(self):
        calls = [
            {"name": "read", "arguments": {"path": path}, "outcome": {"error": "missing"}, "is_error": True}
            for path in (".", "restore.log", "adb.log")
        ]
        trace = {"error": None, "answer": GOOD_ANSWER, "tool_calls": calls}
        self.assertEqual(run_evals.grade_answer(RESTORE, GOOD_ANSWER), [])
        problems = run_evals.grade(RESTORE, trace)
        self.assertIn("first tool must be search_logs", problems)
        self.assertIn("guessed read target: restore.log", problems)
        self.assertIn("no follow-up read covering a search hit offset in rman_duplicate_spool_1", problems)
        trace["answer"] = "Could you tell me the file names in this folder?"
        self.assertTrue(run_evals.grade_answer(RESTORE, trace["answer"]))

    def test_folder_grader_passes_grounded_answer_and_rejects_guessing_offsets(self):
        trace = {"error": None, "answer": GOOD_ANSWER, "tool_calls": GOOD_CALLS}
        self.assertEqual(run_evals.grade(RESTORE, trace), [])
        read = dict(GOOD_CALLS[1], arguments=dict(READ_ARGUMENTS, offset=101))
        self.assertTrue(run_evals.grade_tools(RESTORE, [GOOD_CALLS[0], read]))
        corrected_summary = "A generated summary says the ADB restore never completed. Primary logs contradict it."
        self.assertEqual(run_evals.grade_answer(RESTORE, GOOD_ANSWER + "\n" + corrected_summary), [])
        self.assertTrue(run_evals.grade_answer(RESTORE, GOOD_ANSWER + "\nThe restore never completed."))

    def test_folder_grader_accepts_reading_before_a_hit_when_the_read_covers_it(self):
        read = dict(GOOD_CALLS[1], arguments=dict(READ_ARGUMENTS, offset=90))
        self.assertEqual(run_evals.grade_tools(RESTORE, [GOOD_CALLS[0], read]), [])
        short_read = dict(read, outcome={**PAGE, "text": "too short"})
        self.assertTrue(run_evals.grade_tools(RESTORE, [GOOD_CALLS[0], short_read]))
        self.assertTrue(run_evals.grade_tools(RESTORE, [read, GOOD_CALLS[0]]))

    def test_grader_distinguishes_complete_and_incomplete_search_results(self):
        for complete in (True, False):
            case = next(case for case in CASES if case.get("search_coverage") is complete)
            call = {
                "name": "search_logs", "arguments": {"query": "ERR-LEDGER-42", "path": "."}, "is_error": False,
                "outcome": {"matches": [], "complete": complete, "skipped": {},
                            "incomplete_reasons": [] if complete else ["long_line"]},
            }
            with self.subTest(complete=complete):
                self.assertEqual(run_evals.grade_tools(case, [call]), [])
                wrong_coverage = dict(call, outcome={**call["outcome"], "complete": not complete})
                self.assertTrue(run_evals.grade_tools(case, [wrong_coverage]))
        incomplete = next(case for case in CASES if case.get("search_coverage") is False)
        self.assertEqual(run_evals.grade_answer(incomplete, "The search was incomplete. ERR-LEDGER-42 is not confirmed absent."), [])
        self.assertTrue(run_evals.grade_answer(incomplete, "The search was incomplete. ERR-LEDGER-42 is confirmed absent."))

    def test_production_provider_records_search_follow_up_read_and_dispatch_rejection(self):
        for provider, client_class in (("claude", ClaudeClient), ("openai", OpenAIClient)):
            with self.subTest(provider=provider):
                settings = SimpleNamespace(provider=provider, model="fake-model", api_key="fake-key")
                outside = {"query": "R-123", "path": "../outside.log"}
                def make_client(*args, **kwargs):
                    client = client_class(*args, **kwargs)
                    attach_script(client, [
                        call_tool(client_class, "search_logs", SEARCH_ARGUMENTS, "discover"),
                        call_tool(client_class, "read", READ_ARGUMENTS, "context"),
                        call_tool(client_class, "search_logs", outside, "outside"),
                        final_reply(client_class, GOOD_ANSWER),
                    ])
                    return client

                with (
                    patch.dict(run_evals.CLIENTS, {provider: make_client}),
                    patch("harness.SRTWorker") as worker,
                    tempfile.TemporaryDirectory() as folder,
                ):
                    worker.return_value.search_logs.return_value = SEARCH_RESULT
                    worker.return_value.read.return_value = PAGE
                    trace = run_evals.run_case(settings, RESTORE, Path(folder).resolve())

                self.assertIsNone(trace["error"], trace["error"])
                self.assertEqual(trace["tool_calls"][:2], GOOD_CALLS)
                rejected = trace["tool_calls"][2]
                self.assertEqual(rejected["arguments"], outside)
                self.assertTrue(rejected["is_error"])
                self.assertEqual(trace["answer"], GOOD_ANSWER)
                self.assertEqual(run_evals.grade(RESTORE, trace), [])
                worker.return_value.search_logs.assert_called_once_with("R-123", ".")
                worker.return_value.read.assert_called_once_with("rman_duplicate_spool_1", 100)


class JudgeEvalRunnerTests(unittest.TestCase):
    @staticmethod
    def record(provider="claude", calls=None, answer=GOOD_ANSWER):
        return {"case": RESTORE["id"], "provider": provider, "answer": answer,
                "tool_calls": GOOD_CALLS if calls is None else calls}

    def test_normalized_judge_uses_reference_and_separates_evidence_from_answer(self):
        llm = Mock()
        scores = dict.fromkeys(llm_judge_evals.JUDGE_CRITERIA, 2)
        llm.generate_object.return_value = {**scores, "explanation": "Grounded in the bundle."}
        for provider in ("claude", "openai"):
            with self.subTest(provider=provider):
                report = llm_judge_evals.judge_record(llm, self.record(provider))
                self.assertEqual(report["scores"], scores)
                prompt, schema = llm.generate_object.call_args.args
                context = json.loads(prompt.split("\nRecord: ", 1)[1])
                self.assertEqual([tool["name"] for tool in context["available_tools"]], ["read", "search_logs"])
                self.assertEqual(context["tool_calls_and_outcomes"], GOOD_CALLS)
                self.assertEqual(context["final_answer"], GOOD_ANSWER)
                self.assertIn("ORA-19505", context["reference"])
                self.assertEqual(schema, llm_judge_evals.JUDGE_SCHEMA)

    def test_judge_preserves_low_scores_and_fails_absent_calls(self):
        llm = Mock()
        scores = dict.fromkeys(llm_judge_evals.JUDGE_CRITERIA, 2)
        llm.generate_object.return_value = {
            **scores, "grounded_correctness": 0, "coverage": 1, "explanation": "The outcome is misstated.",
        }
        report = llm_judge_evals.judge_record(llm, self.record(calls=[], answer="The restore never completed."))
        self.assertEqual(report["scores"]["tool_selection"], 0)
        self.assertEqual(report["scores"]["grounded_correctness"], 0)
        self.assertEqual(report["scores"]["coverage"], 1)

    def test_judge_failure_and_bad_response_are_reported_per_run(self):
        llm = Mock()
        llm.generate_object.side_effect = [RuntimeError("credential must not be printed"), {"pii_handling": 42}]
        values = [self.record(), self.record("openai")]
        with patch.object(llm_judge_evals, "create_judge", return_value=llm), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(llm_judge_evals.judge_records(values, saved=None), 1)
        reports = list(map(json.loads, output.getvalue().splitlines()))
        self.assertEqual([r["provider"] for r in reports], ["claude", "openai"])
        self.assertEqual([r["error"] for r in reports], ["Judge failed (RuntimeError).", "Judge failed (ValueError)."])

    def test_judge_selects_separate_anthropic_credentials_by_agent_provider(self):
        saved = SimpleNamespace(provider="claude", api_key="fake-saved-key")
        with (
            patch.dict(llm_judge_evals.os.environ, {"ANTHROPIC_API_KEY": "fake-env-key"}, clear=True),
            patch.object(llm_judge_evals, "LLM") as llm,
        ):
            llm_judge_evals.create_judge("claude", saved)
            self.assertEqual(llm.call_args.kwargs["auth_token"], "fake-saved-key")
            llm_judge_evals.create_judge("openai", saved)
            self.assertEqual(llm.call_args.kwargs["api_key"], "fake-env-key")

    def test_judge_passes_the_writable_launch_dir_and_a_relative_path_to_srt(self):
        log_file = "jobs/run log.txt"
        settings = SimpleNamespace(provider="claude", api_key="fake-key", model="test-model")
        root = Path.cwd().resolve()
        with (
            patch.object(llm_judge_evals.sys, "platform", "darwin"),
            patch.object(llm_judge_evals.os, "environ", {}),
            patch.object(llm_judge_evals, "load_model_settings", return_value=settings),
            patch("harness.SRTWorker") as worker,
            patch.object(llm_judge_evals, "EvalClaudeClient") as client,
            patch.object(llm_judge_evals, "trace_claude_call", return_value={"trace_id": "trace"}) as trace,
            patch.object(llm_judge_evals, "load_llm_spans", return_value=SimpleNamespace(empty=True)),
            redirect_stdout(io.StringIO()),
        ):
            llm_judge_evals.main([log_file])

        info = root.stat()
        worker.assert_called_once_with(root, identity=(info.st_dev, info.st_ino))
        self.assertEqual(client.call_args.args, ("fake-key",))
        self.assertEqual([tool["name"] for tool, _ in client.call_args.kwargs["tools"].definitions()],
                         ["read", "search_logs"])
        self.assertEqual(client.return_value.model, "test-model")
        trace.assert_called_once_with(client.return_value, f"What stopped the restore in the file {json.dumps(log_file)}?")
        worker.return_value.close.assert_called_once_with()

    def test_judge_rejects_absolute_paths_before_starting_worker(self):
        with (
            patch.object(llm_judge_evals.sys, "platform", "darwin"),
            patch("harness.SRTWorker") as worker,
            redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as error,
        ):
            llm_judge_evals.main(["/other/run.log"])

        self.assertEqual(error.exception.code, 2)
        self.assertIn("root-relative", stderr.getvalue())
        worker.assert_not_called()
