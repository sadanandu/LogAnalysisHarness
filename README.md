# LogAnalysisHarness

A small Python CLI for learning how an agent loop works through log-analysis
Q&A. Enter a question and any relevant log text at the terminal prompt. You can
ask about stage timings, errors, or likely causes of a failure.

## Run the CLI

From the repository root, use Python 3.9 or later to install the SDKs and run the demo.

```sh
python3 -m pip install -r requirements.txt
python3 src/agent.py
```

1. On the first launch, choose `openai` or `claude` and enter the provider API
   key. If you already saved a key in the project, press Enter to import it.
   The CLI saves the provider, model, and key in the owner-only
   `~/.log-analysis-harness/config.json` file and reuses them on later launches.
   Run `python3 src/agent.py --configure` to change the provider or key.
2. Enter one line of text at each `Question` prompt. The CLI sends that text and
   earlier completed exchanges to the selected model, so you can ask follow-up
   questions. Answers stream to the terminal, followed by token counts.
3. Press Ctrl+C to exit. End of input or an HTTP 401 response also ends the
   session. Other request errors return you to the question prompt.

## Code layout

- [`src/agent.py`](src/agent.py) runs the conversation loop, handles terminal
  input and output, and keeps completed turns in memory.
- [`src/providers.py`](src/providers.py) uses the OpenAI and Anthropic SDKs to
  stream answer text and report token usage through a common interface.

The loop is kept explicit so you can follow each request, response, and exit
condition. Local CLI behavior uses the Python standard library.
