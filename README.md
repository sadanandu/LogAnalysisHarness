# LogAnalysisHarness

A minimalistic harness which allows users to analyze log file and ask questions based on it. 
You can ask about stage timings, errors, or likely causes of a failure.

It also acts as ageneral purpose chat assistant based on terminal. 


## Run the CLI

From the repository root, use Python 3.9 or later to install the SDKs.

```sh
python3 -m pip install -r requirements.txt
```

### Analyze a log file

Suppose your log is `~/logs/restore-test/run.log` and you cloned the repository
to `~/Projects/LogAnalysisHarness`. Go to the folder containing the log and
launch the CLI using the path to `agent.py`.

```sh
cd "$HOME/logs/restore-test"
python3 "$HOME/Projects/LogAnalysisHarness/src/agent.py"
```

Replace both paths with your own. The CLI uses the folder you launch from to
resolve relative log paths and find your previous conversation for that folder.

On the first launch, choose `claude` and enter your API key. OpenAI support is
currently untested. If you already saved a key in the project, press Enter to
import it when prompted. The CLI saves the provider, model, and key in the
owner-only `~/.log-analysis-harness/config.json` file and reuses them on later
launches. Add `--configure` to your launch command to change the provider or key.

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

## Code layout

- [`src/agent.py`](src/agent.py) runs the conversation loop, handles terminal
  input and output, and keeps completed turns in memory.
- [`src/providers.py`](src/providers.py) uses the OpenAI and Anthropic SDKs to
  stream answer text and report token usage through a common interface.
- [`src/tools.py`](src/tools.py) provides a simple tool to read files, upto 30kb in one go. 
- [`src/session_store.py`](src/session_store.py) stores the session's history in jsonl format, so you can resume from last stage. 

The loop is kept explicit so you can follow each request, response, and exit
condition. Local CLI behavior uses the Python standard library.
