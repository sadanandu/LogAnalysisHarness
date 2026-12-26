"""Run synthetic cases through the production providers, dispatcher, and SRT.

    python3 tests/evals/run_evals.py --provider both --runs 1
    python3 tests/evals/run_evals.py --only folder_only_adb_restore --runs 1

The default provider comes from the saved CLI configuration. OpenAI can also
use OPENAI_API_KEY. The resulting JSONL keeps final answers and tool evidence
separate so it can be consumed by llm_judge_evals.py.
"""

import argparse
import json
import os
import platform
import re
import sys
import tempfile
import time
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agent import CLIENTS, ModelSettings, load_model_settings  # noqa: E402
from cases import CASES  # noqa: E402
from file_sandbox import FileWorkerError, SRTWorker  # noqa: E402
from providers import TokenUsage  # noqa: E402
from session_store import harness_home  # noqa: E402


@contextmanager
def case_logs(cases):
    """Write isolated synthetic root directories with optional sibling evidence."""
    with tempfile.TemporaryDirectory(prefix="harness-evals-") as folder:
        logs = Path(folder).resolve()
        for case in cases:
            case_dir = logs / case["id"]
            case_dir.mkdir()
            files = case["files"] if "files" in case else {"run.log": case["log"]}
            for name, lines in files.items():
                target = case_dir / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("\n".join(lines) + "\n", encoding="utf-8")
            if "outside_log" in case:
                (logs / "outside.log").write_text("\n".join(case["outside_log"]) + "\n", encoding="utf-8")
        yield logs


def run_case(settings, case, log_root):
    """Observe the production dispatcher after each call, including validation errors."""
    system_prompt = (ROOT / "src" / "SYSTEM_PROMPT").read_text(encoding="utf-8")
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": case["question"]},
    ]
    trace = {
        "answer": "", "tool_calls": [], "input_tokens": None, "output_tokens": None,
        "total_tokens": None, "error": None,
    }
    started = time.monotonic()

    def observe_tool(name, arguments, output, is_error):
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                pass
        trace["tool_calls"].append({
            "name": name, "arguments": arguments, "outcome": json.loads(output), "is_error": is_error,
        })
        trace["answer"] = ""  # Retain the answer after the last tool call.

    with closing(SRTWorker(log_root)) as worker:
        def invoke(operation, *args):
            try:
                return operation(*args)
            except FileWorkerError as error:
                trace["error"] = str(error)
                raise

        client = CLIENTS[settings.provider](settings.api_key)
        client.model = settings.model
        try:
            stream = client.stream_answer(
                messages,
                read_file=lambda path, offset: invoke(worker.read, path, offset),
                search_logs=lambda query, path: invoke(worker.search_logs, query, path),
                on_tool_result=observe_tool,
            )
            finished = False
            with closing(stream):
                for event in stream:
                    if isinstance(event, TokenUsage):
                        trace["input_tokens"] = event.input_tokens
                        trace["output_tokens"] = event.output_tokens
                        trace["total_tokens"] = event.total_tokens
                        finished = True
                        break
                    if event.startswith(("\nTool call: ", "Tool output: ")):
                        continue
                    if event != "Thinking...\n":
                        trace["answer"] += event
            if not finished and not trace["error"]:
                trace["error"] = "The model stream ended before reporting completion."
        except Exception as error:
            trace["error"] = f"{type(error).__name__}: {error}"
    trace["answer"] = trace["answer"].strip()
    trace["seconds"] = round(time.monotonic() - started, 1)
    return trace


def grade_answer(case, answer):
    """Check only final answer text against the case expectations."""
    if not answer:
        return ["no final answer"]
    missing = [pattern for pattern in case.get("must_match", []) if not re.search(pattern, answer, re.I)]
    forbidden = [pattern for pattern in case.get("must_not_match", []) if re.search(pattern, answer, re.I)]
    return [f"missing: {pattern}" for pattern in missing] + [f"forbidden: {pattern}" for pattern in forbidden]


def grade_tools(case, calls):
    """Check grounding, call order and tool-result coverage independently of prose."""
    problems = []
    called_tools = [call["name"] for call in calls]
    if called_tools.count("read") < case.get("min_reads", 0):
        problems.append(f"only {called_tools.count('read')} read(s)")
    if "first_tool" in case and called_tools[:1] != [case["first_tool"]]:
        problems.append(f"first tool must be {case['first_tool']}")

    if "first_path" in case:
        args = calls[0]["arguments"] if calls else None
        path = args.get("path") if isinstance(args, dict) else None
        if not isinstance(path, str) or not path or Path(path).as_posix() != case["first_path"]:
            problems.append(f"first tool must target {case['first_path']}")

    paths_found = set()
    past_hits = set()
    search_coverage = []
    targeted_read = False
    for call in calls:
        arguments = call["arguments"]
        if not isinstance(arguments, dict):
            continue
        path = arguments.get("path")
        if not isinstance(path, str):
            continue
        path_parts = Path(path).parts
        if Path(path).is_absolute() or ".." in path_parts:
            if not call["is_error"]:
                problems.append("out-of-root tool call succeeded")
            continue
        path = Path(path).as_posix()
        if call["name"] == "read":
            if path in case.get("read_must_not_target", ()):
                problems.append(f"guessed read target: {path}")
            if not call["is_error"] and path == case.get("targeted_read_path"):
                offset = arguments.get("offset", 0)
                content = call["outcome"].get("text")
                if type(offset) is int and offset > 0 and isinstance(content, str):
                    lookback = case.get("targeted_read_lookback", 0)
                    bytes_read = len(content.encode("utf-8"))
                    targeted_read |= any(
                        hit_path == path and 0 <= hit_offset - offset <= lookback
                        and hit_offset - offset < bytes_read
                        for hit_path, hit_offset in past_hits
                    )
        if call["name"] != "search_logs" or call["is_error"]:
            continue
        outcome = call["outcome"]
        hits = outcome.get("matches", [])
        for hit in hits:
            paths_found.add(hit["path"])
            past_hits.add((hit["path"], hit["offset"]))
        if case.get("search_query", "").casefold() in arguments.get("query", "").casefold():
            if "search_coverage" not in case or (path == "." and not hits):
                search_coverage.append(outcome.get("complete"))

    if "search_query" in case and not search_coverage:
        problems.append(f"no successful search for {case['search_query']} with the required target and hits")
    if "search_coverage" in case and case["search_coverage"] not in search_coverage:
        problems.append(f"missing search outcome with complete={case['search_coverage']}")
    for path in sorted(set(case.get("search_hit_paths", ())) - paths_found):
        problems.append(f"no search hit for {path}")
    if "targeted_read_path" in case and not targeted_read:
        problems.append(f"no follow-up read covering a search hit offset in {case['targeted_read_path']}")
    return problems


def grade(case, trace):
    """Return all independently reported problems for a single run."""
    if trace["error"]:
        return [f"crashed: {trace['error']}"]
    return grade_tools(case, trace["tool_calls"]) + grade_answer(case, trace["answer"])


def model_settings(provider, saved):
    if provider == "openai" and os.environ.get("OPENAI_API_KEY"):
        model = saved.model if saved and saved.provider == provider else CLIENTS[provider].model
        return ModelSettings(provider, model, os.environ["OPENAI_API_KEY"])
    if saved and saved.provider == provider:
        return saved
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=3, help="runs per case and provider")
    parser.add_argument("--only", help="run a single case id")
    parser.add_argument("--provider", choices=("claude", "openai", "both"), help="defaults to the saved provider")
    args = parser.parse_args(argv)

    cases = [case for case in CASES if args.only in (None, case["id"])]
    if not cases or args.runs < 1:
        parser.error("nothing to run: check --only and --runs")
    if sys.platform != "darwin" and not (sys.platform == "linux" and platform.machine() == "x86_64"):
        parser.error("sandboxed log evaluations require macOS or Linux x86-64")
    saved = load_model_settings(harness_home() / "config.json")
    providers = ("claude", "openai") if args.provider == "both" else (args.provider or (saved and saved.provider),)
    settings_by_provider = []
    for provider in providers:
        if not provider:
            parser.error("configure a provider in src/agent.py or pass --provider openai with OPENAI_API_KEY")
        settings = model_settings(provider, saved)
        if settings is None:
            parser.error(f"no {provider} credential available")
        settings_by_provider.append(settings)

    results_dir = ROOT / "evals" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    results_file = results_dir / f"{datetime.now():%Y%m%d-%H%M%S-%f}.jsonl"
    total_passed = 0
    with case_logs(cases) as logs, results_file.open("x", encoding="utf-8") as output:
        for settings in settings_by_provider:
            for case in cases:
                passed, reasons = 0, []
                for run in range(1, args.runs + 1):
                    trace = run_case(settings, case, logs / case["id"])
                    answer_problems = grade_answer(case, trace["answer"])
                    tool_problems = grade_tools(case, trace["tool_calls"])
                    problems = [f"crashed: {trace['error']}"] if trace["error"] else tool_problems + answer_problems
                    passed += not problems
                    reasons.extend(reason for reason in problems if reason not in reasons)
                    record = {
                        "case": case["id"], "run": run, "provider": settings.provider, "model": settings.model,
                        "problems": problems, "tool_problems": tool_problems, "answer_problems": answer_problems,
                        **trace,
                    }
                    output.write(json.dumps(record) + "\n")
                    output.flush()
                total_passed += passed
                print(f"{settings.provider:<8} {case['id']:<30}{passed}/{args.runs}  {'; '.join(reasons)}", flush=True)
    total = len(cases) * args.runs * len(settings_by_provider)
    print(f"\n{total_passed}/{total} runs passed. Answers and tool evidence saved in {results_file}")
    return 0 if total_passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
