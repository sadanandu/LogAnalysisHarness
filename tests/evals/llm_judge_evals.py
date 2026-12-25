"""Judge a traced Claude log analysis. Launch from a read-only log mount."""

import argparse
import json
import os
import sys
from contextlib import closing
from pathlib import Path
from textwrap import indent
from time import monotonic, sleep

import pandas as pd
from phoenix.client import Client
from phoenix.client.types.spans import SpanQuery
from phoenix.evals import LLM, Evaluator, evaluate_dataframe
from phoenix.evals.metrics import CorrectnessEvaluator, PiiDetectionEvaluator, ToolInvocationEvaluator

SRC_DIR = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SRC_DIR))
from agent import harness_home, load_model_settings  # noqa: E402
from file_sandbox import SRTWorker  # noqa: E402
from phoenix_tracer import trace_claude_call  # noqa: E402
from providers import READ_INPUT_SCHEMA, READ_TOOL, AnswerStream, ClaudeClient, Message  # noqa: E402
from tools import open_log_root, path_parts  # noqa: E402

PHOENIX_PROJECT = "evaluating-agent"


class EvalClaudeClient(ClaudeClient):
    """Use the CLI system prompt for the eval's single question."""

    def stream_answer(self, messages: list[Message]) -> AnswerStream:
        system_prompt = (SRC_DIR / "SYSTEM_PROMPT").read_text(encoding="utf-8")
        return super().stream_answer([{"role": "system", "content": system_prompt}, *messages])


def load_llm_spans(phoenix: Client, trace_id: str) -> pd.DataFrame:
    """Wait for Phoenix to ingest the trace, then select its model spans."""
    # Phoenix keeps "model.outcome" as one key because "model" also has a value.
    outcome_attribute = 'attributes["harness"]["model.outcome"]'
    query = (
        SpanQuery()
        .where(f"trace_id == '{trace_id}'")
        .select("parent_id", "span_kind", "start_time", "input.value", "output.value", outcome_attribute)
        .rename(**{outcome_attribute: "model_outcome"})
    )
    deadline = monotonic() + 10
    while True:
        spans = phoenix.spans.get_spans_dataframe(
            query=query, project_identifier=PHOENIX_PROJECT, timeout=5
        )
        # The wrapper span ends after the last model span and is exported last.
        if not spans.empty and spans["parent_id"].isna().any():
            return spans.loc[spans["span_kind"] == "LLM"].sort_values("start_time")
        if monotonic() >= deadline:
            raise RuntimeError(f"Trace {trace_id} did not appear in Phoenix project {PHOENIX_PROJECT}.")
        sleep(0.25)


def build_evaluation_dataframe(spans: pd.DataFrame) -> pd.DataFrame:
    """Build one judge input row per model response that requested a tool."""
    available_tools = json.dumps([{**READ_TOOL, "input_schema": READ_INPUT_SCHEMA}])
    rows = []
    for span_id, span in spans.iterrows():
        response = span["output.value"]
        if not isinstance(response, str):
            continue
        calls = [
            {"name": block["name"], "arguments": block["input"]}
            for block in (json.loads(response) or [])
            if block["type"] == "tool_use"
        ]
        if calls:
            rows.append({
                "context.span_id": span_id,
                "input": span["input.value"],
                "available_tools": available_tools,
                "tool_selection": json.dumps(calls),
            })
    return pd.DataFrame(
        rows, columns=["context.span_id", "input", "available_tools", "tool_selection"]
    ).set_index("context.span_id")


def build_turn_evaluation_dataframe(spans: pd.DataFrame) -> pd.DataFrame:
    """Build one row from the final model request and its captured response."""
    final_span = spans.iloc[-1]
    request = json.loads(final_span["input.value"])
    response = final_span["output.value"]
    blocks = (json.loads(response) or []) if isinstance(response, str) else []
    if blocks:
        # The final request already contains the earlier tool calls and results.
        request["messages"].append({"role": "assistant", "content": blocks})

    answer = ""
    if (
        blocks
        and final_span["model_outcome"] == "completed"
        and all(block["type"] != "tool_use" for block in blocks)
    ):
        answer = "\n".join(block["text"] for block in blocks if block["type"] == "text").strip()

    return pd.DataFrame([{
        "input": final_span["input.value"],
        "output": answer,
        "conversation": json.dumps(request),
    }], index=pd.Index([final_span.name], name="context.span_id"))


def print_scores(dataframe: pd.DataFrame, evaluators: list[Evaluator]) -> None:
    """Print complete execution and score records for each evaluated span."""
    eval_df = evaluate_dataframe(dataframe=dataframe, evaluators=evaluators, exit_on_error=False)
    results = eval_df.drop(columns=dataframe.columns)
    for span_id, span_results in results.iterrows():
        print(f"\nSpan {span_id}")
        for name, details in span_results.items():
            if not isinstance(details, dict):
                continue
            print(f"  {name}")
            for field, value in details.items():
                print(indent(f"{field} = {value}", "    "))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_file", help="path to the log relative to the read-only launch directory")
    args = parser.parse_args(argv)
    if sys.platform != "darwin":
        parser.error("sandboxed log evaluations require macOS")
    root = Path.cwd().resolve()
    try:
        path_parts(args.log_file)
        with open_log_root(root):
            pass
    except (OSError, ValueError) as error:
        parser.error(str(error))

    settings = load_model_settings(harness_home() / "config.json")
    if settings is None or settings.provider != "claude":
        sys.exit("Run src/agent.py --configure and select Claude first.")

    os.environ["PHOENIX_PROJECT"] = PHOENIX_PROJECT
    question = f"What stopped the restore in the file {json.dumps(args.log_file, ensure_ascii=False)}?"
    with closing(SRTWorker(root)) as worker:
        claude = EvalClaudeClient(settings.api_key, read_file=worker.read)
        claude.model = settings.model
        result = trace_claude_call(claude, question)

    trace_id = result["trace_id"]
    spans = load_llm_spans(Client(), trace_id)
    if spans.empty:
        print(f"No model spans to evaluate in trace {trace_id}.")
        return

    judge_llm = LLM(provider="anthropic", model="claude-opus-5-5", api_key=settings.api_key)

    tool_calls_df = build_evaluation_dataframe(spans)
    if tool_calls_df.empty:
        print(f"No model tool calls to evaluate in trace {trace_id}.")
    else:
        print_scores(tool_calls_df, [ToolInvocationEvaluator(llm=judge_llm)])

    turn_df = build_turn_evaluation_dataframe(spans)
    turn_evaluators: list[Evaluator] = []
    if turn_df["output"].iat[0]:
        turn_evaluators.append(CorrectnessEvaluator(llm=judge_llm))
    else:
        print(f"No complete final answer to evaluate for correctness in trace {trace_id}.")
    turn_evaluators.append(PiiDetectionEvaluator(llm=judge_llm))
    print_scores(turn_df, turn_evaluators)


if __name__ == "__main__":
    main()
