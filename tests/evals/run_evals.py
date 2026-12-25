"""Run every case through the real harness code, grade it, save the evidence.

    python3 tests/evals/run_evals.py                      # all cases, 3 runs each
    python3 tests/evals/run_evals.py --only missing_file --runs 1

Uses the provider and key already saved by src/agent.py. Requires macOS with
SRT configured as described in the README. Mounts the synthetic logs read-only.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agent import CLIENTS, load_model_settings  # noqa: E402
from cases import CASES  # noqa: E402
from file_sandbox import FileWorkerError, SRTWorker  # noqa: E402
from providers import TokenUsage  # noqa: E402
from session_store import harness_home  # noqa: E402
from tools import open_log_root  # noqa: E402


@contextmanager
def mounted_case_logs(cases):
    """Mount one read-only image with a separate log directory for each case."""
    with tempfile.TemporaryDirectory(prefix="harness-evals-") as folder:
        temporary = Path(folder).resolve()
        logs = temporary / "logs"
        logs.mkdir()
        mount = temporary / "mounted"
        mount.mkdir()
        for case in cases:
            case_dir = logs / case["id"]
            case_dir.mkdir()
            (case_dir / "run.log").write_text("\n".join(case["log"]) + "\n", encoding="utf-8")

        image = temporary / "cases.dmg"
        hdiutil = "/usr/bin/hdiutil"
        subprocess.run([hdiutil, "create", "-srcfolder", str(logs), "-format", "UDRO", str(image)],
                       check=True, stdout=subprocess.DEVNULL)
        subprocess.run([hdiutil, "attach", "-readonly", "-nobrowse", "-mountpoint", str(mount), str(image)],
                       check=True, stdout=subprocess.DEVNULL)
        try:
            with open_log_root(mount):
                pass
            yield mount
        finally:
            subprocess.run([hdiutil, "detach", str(mount)], check=True, stdout=subprocess.DEVNULL)


def run_case(settings, case, log_root):
    """Run one question with the case directory as the SRT worker's read root."""
    system_prompt = (ROOT / "src" / "SYSTEM_PROMPT").read_text(encoding="utf-8")
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": case["question"]},
    ]
    trace = {"answer": "", "tool_calls": [], "input_tokens": None, "output_tokens": None, "error": None}
    started = time.monotonic()
    with closing(SRTWorker(log_root)) as worker:
        def read_file(path, offset):
            trace["tool_calls"].append(f"Tool call: read({{'path': {path!r}, 'offset': {offset}}})")
            trace["answer"] = ""  # Grade only what is said after the last read.
            try:
                return worker.read(path, offset)
            except FileWorkerError as error:
                trace["error"] = str(error)
                raise

        client = CLIENTS[settings.provider](settings.api_key, read_file=read_file)
        client.model = settings.model
        try:
            for event in client.stream_answer(messages):
                if isinstance(event, TokenUsage):
                    trace["input_tokens"], trace["output_tokens"] = event.input_tokens, event.output_tokens
                elif event.startswith(("\nTool call: ", "Tool output: ")):
                    pass  # The worker callback records reads for both providers.
                elif event != "Thinking...\n":
                    trace["answer"] += event
        except Exception as error:
            trace["error"] = f"{type(error).__name__}: {error}"
    trace["seconds"] = round(time.monotonic() - started, 1)
    return trace


def grade(case, trace):
    """Return the reasons this run failed. An empty list is a pass."""
    if trace["error"]:
        return [f"crashed: {trace['error']}"]
    problems = []
    for pattern in case.get("must_match", []):
        if not re.search(pattern, trace["answer"], re.IGNORECASE):
            problems.append(f"missing: {pattern}")
    for pattern in case.get("must_not_match", []):
        if re.search(pattern, trace["answer"], re.IGNORECASE):
            problems.append(f"forbidden: {pattern}")
    if len(trace["tool_calls"]) < case.get("min_reads", 0):
        problems.append(f"only {len(trace['tool_calls'])} read(s)")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=3, help="runs per case")
    parser.add_argument("--only", help="run a single case id")
    args = parser.parse_args(argv)

    cases = [case for case in CASES if args.only in (None, case["id"])]
    if not cases or args.runs < 1:
        parser.error("nothing to run: check --only and --runs")
    if sys.platform != "darwin":
        parser.error("sandboxed log evaluations require macOS")
    settings = load_model_settings(harness_home() / "config.json")
    if settings is None:
        sys.exit("No saved key. Run src/agent.py once first.")
    results_dir = ROOT / "evals" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    results_file = results_dir / f"{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    total_passed = 0
    with mounted_case_logs(cases) as mount, results_file.open("w", encoding="utf-8") as output:
        for case in cases:
            passed, reasons = 0, []
            for run in range(1, args.runs + 1):
                trace = run_case(settings, case, mount / case["id"])
                problems = grade(case, trace)
                passed += not problems
                reasons += [reason for reason in problems if reason not in reasons]
                record = {"case": case["id"], "run": run, "model": settings.model, "problems": problems, **trace}
                output.write(json.dumps(record) + "\n")
                output.flush()
            total_passed += passed
            print(f"{case['id']:<24}{passed}/{args.runs}  {'; '.join(reasons)}", flush=True)
    total = len(cases) * args.runs
    print(f"\n{total_passed}/{total} runs passed. Answers saved in {results_file}")
    return 0 if total_passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
