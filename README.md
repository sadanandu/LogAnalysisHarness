# LogAnalysisHarness

A minimalistic harness which allows users to analyze log file and ask questions based on it. 
You can ask about stage timings, errors, or likely causes of a failure.

It also acts as ageneral purpose chat assistant based on terminal. 


## Run the CLI

From the repository root, use Python 3.10 or later to install the SDKs.

```sh
python3 -m pip install -r requirements.txt
```

<img width="2400" height="1600" alt="image" src="https://github.com/user-attachments/assets/18532ab0-a28d-47d6-bb65-a224f5614864" />


### Analyze a log file or directory

File tools use Anthropic Sandbox Runtime (SRT) 0.0.84 on macOS and Linux x86-64.
Install Node.js 22.12.0 or later and install SRT outside the log directory.
On Linux, install Bubblewrap, socat, and ripgrep, and enable unprivileged user
namespaces for Bubblewrap. Python requires a kernel that supports `statx` mount
IDs on Linux.

```sh
npm install --prefix "$HOME/.local/log-analysis-srt" @anthropic-ai/sandbox-runtime@0.0.84
export LOG_ANALYSIS_SRT="$HOME/.local/log-analysis-srt/node_modules/.bin/srt"
```

If Node is installed outside the usual system directories, set
`LOG_ANALYSIS_NODE` to its absolute executable path.

Launch the CLI with the directory that contains the files you want to analyze.
`--logs-root` accepts an absolute path or a path relative to the directory
where you launch the CLI. Its default is the canonical launch directory.

```sh
python3 /path/to/LogAnalysisHarness/src/agent.py --logs-root "/path/to/restore logs"
```

```text
Analyze what happened to the ADB restore in this folder.
Compare jobs/run.log with jobs/run.log.1.
Search for request R-123 and identify the failed stage.
```

The agent uses `search_logs` to find matching lines in a file or directory.
Search accepts a Python regular expression and a root-relative path, with `.`
selecting the whole root. A match includes its file, line, and byte offset so the
agent can use `read` to see surrounding context. Search reports incomplete
coverage when it hits a limit or cannot examine part of the target. Host appends
and rotated replacements are visible on the next tool call.

Both tools share a read-only sandbox boundary and a ten-call budget per answer.
They reject symlinks, hard-linked or special files, nested mounts, and reserved
paths. Each call has a one-second CPU limit and a five-second wall-clock timeout.
Linux caps the worker's address space at 128 MiB. On macOS, the harness caps
address-space growth and monitors the worker's physical footprint.

The harness keeps one worker for the session and starts a fresh sandboxed
process for each file call. Restart with a new `--logs-root` to switch bundles
or if the root moves. Session transcripts record the canonical log root.
Automatic resume and `--resume` use transcripts in the new format for the same
root. Older transcripts remain on disk.

On the first launch, select `claude` or `openai` and enter the API key.

At the first `Question` prompt, type this line and press Enter.

```text
Read ./run.log. How long did the download take, and what error stopped the restore? Cite the timestamps and error message.
```

For example, if `run.log` contains these entries, the answer should report that
the download took 12 seconds and that the restore failed at 10:00:14 with
the error `backup file missing`.

```text
10:00:00 INFO Download started
10:00:12 INFO Download completed
10:00:13 INFO Restore started
10:00:14 ERROR Restore failed: backup file missing
```

Answers stream to the terminal, followed by token counts. Enter one line at
each `Question` prompt to ask a follow-up. The CLI sends earlier completed
exchanges along with your new question. Press Ctrl+C to exit.

```
user@Mac test % python3 "$HOME/Projects/LogAnalysisHarness/src/agent.py"
Session file: /Dummy/.log-analysis-harness/sessions/test--54e4e6c414a44c1a--20261222T081216.653583Z.jsonl
Restored 0 completed exchange(s).
Model: claude-haiku-5-5
Question 1: Read ./run.log. How long did the download take, and what error stopped the restore? Cite the timestamps and error message.
Reading file: ./run.log
Answer: Thinking...
**Download time: 12 seconds.** The download started at `10:00:00 INFO Download started` and completed at `10:00:12 INFO Download completed`.

**Restore error:** The restore started at `10:00:13 INFO Restore started` and failed one second later with:

`10:00:14 ERROR Restore failed: backup file missing`

The log does not say which backup file was missing or where it was expected, so it doesn't establish why the file was absent. The download finished before the restore began, and the log doesn't show whether the download produced the backup file.
Input tokens: 2506 | Output tokens: 377 | Total tokens: 2883

Question 2: 
```

If you already saved a key in the project, press Enter to
import it when prompted. The CLI saves the provider, model, and key in the
owner-only `~/.log-analysis-harness/config.json` file and reuses them on later
launches. Add `--configure` to your launch command to change the provider or key.

## Sandbox tests

Run the deterministic regression tests without a sandbox installation or API
key.

```sh
python3 -m unittest discover -s tests/unittests
python3 -m unittest discover -s tests/harness
```

Run the live sandbox tests with SRT installed. The tests use synthetic logs and
cover search, read, live appends and rotation, resource limits, and an
independent probe of filesystem and network access. CI runs them on macOS and
Linux x86-64.

```sh
LOG_ANALYSIS_LIVE_SANDBOX=1 python3 -m unittest discover -s tests/harness -p test_sandbox_live.py
```

### Model and judge evals

The eval runner sends synthetic logs through the sandbox and records tool
arguments and outcomes separately from final answers. Run a single provider or
select `--provider both`. The Claude agent uses its saved CLI configuration.
The OpenAI agent uses `OPENAI_API_KEY` or its saved CLI configuration.

```sh
python3 tests/evals/run_evals.py --provider claude --only folder_only_adb_restore --runs 1
python3 tests/evals/llm_judge_evals.py --results evals/results/RESULTS.jsonl
```

The judge uses the existing optional Phoenix eval dependencies. It uses the
saved Claude credential for Claude runs and `ANTHROPIC_API_KEY` for OpenAI runs.

## Code layout

- [`src/agent.py`](src/agent.py) runs the conversation loop, handles terminal
  input and output, and keeps completed turns in memory.
- [`src/harness.py`](src/harness.py) manages the session log root and worker, and
  binds file tools to the worker.
- [`src/providers.py`](src/providers.py) loads the session's tool definitions
  when creating the provider client and uses the SDKs to stream answers and
  report token usage.
- [`src/tool_registry.py`](src/tool_registry.py) holds tool definitions and their
  session bindings.
- [`src/tools.py`](src/tools.py) checks the read-only file boundary and uses byte
  offsets to read pages of up to 30 KiB. The search worker returns matching lines
  and reports scan coverage.
- [`src/tool_dispatch.py`](src/tool_dispatch.py) validates and dispatches tool
  calls with a shared per-turn budget.
- [`src/file_sandbox.py`](src/file_sandbox.py) launches the file worker inside
  SRT, limits access to the session log root, and bounds worker output. The CLI, model
  calls, and session storage run in the host process.
- [`src/session_store.py`](src/session_store.py) stores the session's history in jsonl format, so you can resume from last stage. 

The loop is kept explicit so you can follow each request, response, and exit
condition. Local CLI behavior uses the Python standard library.


## Design Choices

1. Why a simple agent loop and no framework?
-> I wanted to learn the working without any abstraction. Plus this gives me more control to keep things simple and customized to my use case.

2. What about Agent= Model + Harness? 
-> Here the api key handling, conversation loop, session storage, output handling on terminal, tools usage, system prompt are parts of my harness. Although most of things in harness are model/provider agnostic, currently handling for streaming events is 
put inside Claude client, this needs to be seprated out.

3. Why sessions are stored as jsonl?
-> Each launch creates a new a jsonl file for that folder+timestamp to store the session data. This includes question answer turns, responses, files read as well. This can help users resume analyzing already read logs. I did not want to use databse as that would have been overkill for an apend only log usecase , also no need of search here. So I decided to go with jsonl which is made for append only scenarios. Added benefit is that any issue in any one turn only damages that turn, rest of the session data remain available for use on next launch. 

4. Why use SDK vs REST API ?
-> I started with REST API but SDK provides some advantages over API, like streaming events handling is inbuilt. I might need different handling for each provider if the events emitted are different but thats a problem for future. 

5. Why only one tool of read file ? Why no grep?
-> This again boils down to simplicity. I did not want to execute any kind of command, because logs can contain commands as well. My prior experiences with selective reading of logs, documented here https://substack.com/@sadanandupase782877/note/p-229546132?utm_source=notes-share-action&r=1gj952 , also influenced this choice.

6. Whats in store for future?
-> I plan to add a skills support , where in user will give log domain specific details in the skill file , this will help 
to analyze logs in much better way and make this harness customizable. 
