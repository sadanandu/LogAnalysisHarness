# LogAnalysisHarness


A simple harness allowing users to analyze logs using LLM

### Run the Q&A demo

From the repository root, use Python 3.9 or later to install the SDKs and run the demo.

```sh
python3 -m pip install -r requirements.txt
python3 src/agent.py
```

Choose `openai` or `claude`, enter the provider API key, then ask questions.
Follow-up questions can refer to earlier answers. The demo sends the
conversation to the selected model API and uses no tools or log files.
Reply text appears as it arrives. The input, output, and total token counts
appear when the reply finishes.
Press Ctrl+C to end the session. The session also ends if input closes or
the provider rejects the API key (HTTP 401). Other request errors return
you to the question prompt.

The key is hidden as you type and saved locally in `openai/.api_key` or
`claude/.api_key`. Press Enter at the key prompt to reuse a saved key.

### What does this harness do ?
The harness helps users analyze logs using LLM models. 

User needs to give below things as input to analyze logs :
- Log folder/file
- A skill.md file explaining how to analyze the given log, explaning the log structure like various steps involved mentioned in the log, markers to look for in the log files.

Harness can then help user answer questions like where the process in log is spending time, whats the root cause of failure in the log (if any).

### Will this harness work for my logs which are from different domain and different structure?
Yes, the harness is domain agnostic. It can help analyze different logs , as long as a skill specific to the log and its domain is plugged into harness.


### Will the harness send full logs to the LLM model? As that would be very costly.
No, harness will only send extracted facts from log files to the model. Moreover the PII from the logs will be redacted before sending to model. 


- generic log analysis harness
- Users can plug in their own log structure which will be used by harness to search logs
- 2 pass system , first pass will extract facts, second will analyze it. 
- 1st pass is domain agnostic, only focusing on log structure like stage start time, stage end time, etc. or eventual status, success or failure 
- 2nd pass is domain dependent here we need a skill to be plugged in by user for deducing root cause from facts file. 
- limited tools, like sed,grep log files
- In built guardrails , limited context windows, no web search, no external tool calls , no execution.
- Knowledge base to be built for each type of log types with frequent errors observed. 



