# Budget-Constrained ReAct Agent

## Architecture Overview
This project uses a single-agent planning loop powered by Gemini through LangChain. The loop picks one action at a time, runs exactly one of three tools, evaluates progress, and either replans or finishes. A hard budget enforcer wraps all LLM calls and stops execution immediately when call or cost limits are hit.

## Planning Loop
I chose a ReAct-style loop because it is minimal and transparent: each step is an explicit plan, tool action, and reflection checkpoint. This makes budgeting and graceful stopping easy to enforce in code. The biggest weakness is that weak plans from a small model can still produce suboptimal tool choices, so outcomes can degrade on ambiguous tasks.

## Schema Design
State passed between the loop, tools, and model is a small JSON object: task, step index, last observation, blocked actions, tool definitions, and required output schema. The model responds with JSON containing `action`, `input`, and optional `final`. Tool outputs are normalized as strings/JSON snippets and appended to a step trace used for reporting partial completion and replanning reasons.

## Prompt Strategy
The system/user prompt structure enforces JSON-only responses and a fixed tool vocabulary (`web_search`, `code_exec`, `read_file`, `final`). Each iteration includes prior observation and blocked retries so the model is nudged away from blind loops. Budget awareness is enforced in runtime code before and after every model call, rather than relying only on prompt instructions.

## Failure Modes
One observed failure mode is repeated retries of the same failing file path or near-identical web queries. The reflection gate marks those as "no progress" and blocks exact repeats; this forces the next step to replan with a different action or input.

## Future Work
A current limitation is heuristic reflection logic that may miss semantically redundant actions. With more time, I would add a tiny verifier pass (or stricter action deduping with semantic similarity) while keeping the same hard budget guarantees.
