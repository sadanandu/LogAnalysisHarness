# LogAnalysisHarness

## Purpose

Build a small Python harness for analyzing logs with an LLM. The goal is to learn how an agent loop works by making its steps easy to follow in the code.

## How it works

The user provides a local log file or folder and a skill that explains the log format and how to interpret it.

1. Extract common facts such as stage start and end times, errors, and final status.
2. Use the supplied skill to interpret those facts and answer questions about timing or likely causes of failure.

Keep model input small. Send extracted log facts with personal information redacted.

## Coding guidelines

- Keep the agent loop explicit so readers can see how it chooses an action, handles the result, and decides when to stop.
- Prefer clear names, small functions, and straightforward control flow.
- Use the Python standard library by default and keep external dependencies to a minimum.
