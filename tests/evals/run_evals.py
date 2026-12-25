"""Run every case through the real harness code, grade it, save the evidence.

    python3 tests/evals/run_evals.py                      # all cases, 3 runs each
    python3 tests/evals/run_evals.py --only missing_file --runs 1

Uses the provider and key already saved by src/agent.py.
"""

import argparse
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agent import CLIENTS, load_model_settings  # noqa: E402
from cases import CASES  # noqa: E402
from providers import TokenUsage  # noqa: E402
from session_store import harness_home  # noqa: E402


def run_case(client, case):
    """Run one question in a clean folder. Return a trace of what happened."""
    system_prompt = (ROOT / "src" / "SYSTEM_PROMPT").read_text(encoding="utf-8")
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": case["question"]},
    ]
    trace = {"answer": "", "tool_calls": [], "input_tokens": None, "output_tokens": None, "error": None}
    started = time.monotonic()
    original_dir = os.getcwd()
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "run.log").write_text("\n".join(case["log"]) + "\n", encoding="utf-8")
        os.chdir(folder)
        try:
            for event in client.stream_answer(messages):
                if isinstance(event, TokenUsage):
                    trace["input_tokens"], trace["output_tokens"] = event.input_tokens, event.output_tokens
                elif event.startswith("\nTool call: "):
                    trace["tool_calls"].append(event.strip())
                    trace["answer"] = ""  # grade only what is said after the last read
                elif event.startswith("Tool output: "):
                    pass  # This is the log itself. Grading it would make every case pass.
                elif event != "Thinking...\n":
                    trace["answer"] += event
        except Exception as error:
            trace["error"] = f"{type(error).__name__}: {error}"
        finally:
            os.chdir(original_dir)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=3, help="runs per case")
    parser.add_argument("--only", help="run a single case id")
    args = parser.parse_args()

    cases = [case for case in CASES if args.only in (None, case["id"])]
    if not cases or args.runs < 1:
        parser.error("nothing to run: check --only and --runs")
    settings = load_model_settings(harness_home() / "config.json")
    if settings is None:
        sys.exit("No saved key. Run src/agent.py once first.")
    client = CLIENTS[settings.provider](settings.api_key)
    client.model = settings.model

    results_dir = ROOT / "evals" / "results"
    os.makedirs(results_dir, exist_ok=True)
    results_file = results_dir / f"{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    total_passed = 0
    with results_file.open("w", encoding="utf-8") as output:
        for case in cases:
            passed, reasons = 0, []
            for run in range(1, args.runs + 1):
                trace = run_case(client, case)
                problems = grade(case, trace)
                passed += not problems
                reasons += [reason for reason in problems if reason not in reasons]
                record = {"case": case["id"], "run": run, "model": client.model, "problems": problems, **trace}
                output.write(json.dumps(record) + "\n")
                output.flush()
            total_passed += passed
            print(f"{case['id']:<24}{passed}/{args.runs}  {'; '.join(reasons)}", flush=True)
    total = len(cases) * args.runs
    print(f"\n{total_passed}/{total} runs passed. Answers saved in {results_file}")
    return 0 if total_passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
