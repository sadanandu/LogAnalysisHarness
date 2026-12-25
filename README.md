# LogAnalysisHarness

A minimalistic harness which allows users to analyze log file and ask questions based on it. 
You can ask about stage timings, errors, or likely causes of a failure.

It also acts as ageneral purpose chat assistant based on terminal. 


## Run the CLI

From the repository root, use Python 3.10 or later to install the SDKs.

```sh
python3 -m pip install -r requirements.txt
```

### Analyze a log file or directory

On macOS, file reads use Anthropic Sandbox Runtime (SRT) 0.0.84. Install Node.js
22.12.0 or later in a standard macOS or Homebrew executable directory. Install
SRT in a trusted location outside the log directory.

```sh
npm install --prefix "$HOME/.local/log-analysis-srt" @anthropic-ai/sandbox-runtime@0.0.84
export LOG_ANALYSIS_SRT="$HOME/.local/log-analysis-srt/node_modules/.bin/srt"
```

On x86-64 or ARM64 Linux, file reads use Bubblewrap 0.10 or later with user
namespaces enabled. The worker starts from an empty read-only root, mounts the
selected logs at `/logs`, and has no host network access. It loads the required
Python runtime files separately. It requires `ldd` and a kernel with `statx`
mount ID support.

Launch the agent from any directory and enter the absolute log path in your
question. Quote paths that contain spaces or punctuation. You can select one
file or directory per question. Relative paths use the launch directory.

```sh
python3 /path/to/LogAnalysisHarness/src/agent.py
```

```text
In "/path/to/restore logs", compare jobs/run.log with jobs/run.log.1.
Read /path/to/restore-logs/run.log and identify the failed stage.
```

On macOS, SRT grants read access to the selected live path and denies writes
through the sandbox policy. The source stays on its existing mount, and a
host append is visible on the next read. On Linux, the worker reads from a
read-only bind mount. Both workers reject symlinks, special files, and reads
across nested mounts.

Each read gets a fresh sandboxed process with a one-second CPU limit, a
five-second read timeout, and at most 256 KiB per worker response. Linux enforces
a 128 MiB address-space limit. On macOS, the kernel caps address-space growth
at 128 MiB above the worker's startup size. The harness also monitors total
physical footprint and terminates a worker when it detects usage above 128 MiB.

Sessions are stored by launch directory. Each question chooses its own file
scope, and the sandbox starts only when the model calls the file tool.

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

Run the live sandbox tests on a machine with SRT or Bubblewrap configured.
They use synthetic logs to verify live appends, read-only access, blocked
host access and networking, and CPU, memory, and output limits. The macOS
containment test binds a local loopback listener. CI runs the macOS live
suite on pull requests and on pushes to its configured branches.

```sh
LOG_ANALYSIS_LIVE_SANDBOX=1 python3 -m unittest discover -s tests/harness -p test_sandbox_live.py
```

## Code layout

- [`src/agent.py`](src/agent.py) runs the conversation loop, handles terminal
  input and output, and keeps completed turns in memory.
- [`src/providers.py`](src/providers.py) uses the OpenAI and Anthropic SDKs to
  stream answer text and report token usage through a common interface.
- [`src/tools.py`](src/tools.py) checks the read-only file boundary and uses byte
  offsets to read pages of up to 30 KiB.
- [`src/tool_dispatch.py`](src/tool_dispatch.py) validates and dispatches tool
  calls with a shared per-turn budget.
- [`src/file_sandbox.py`](src/file_sandbox.py) launches the file worker, scopes
  access to the current question, and bounds worker output. The CLI, model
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
