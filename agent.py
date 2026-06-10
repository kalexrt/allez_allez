import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from duckduckgo_search import DDGS
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from prompt import AGENT_SYSTEM_PROMPT


class BudgetExceeded(Exception):
    pass


@dataclass
class Budget:
    max_calls: int = 10
    max_cost: float = 0.20
    price_per_1k_tokens: float = 0.01
    calls: int = 0
    cost: float = 0.0
    tokens: int = 0

    def check(self):
        if self.calls >= self.max_calls or self.cost >= self.max_cost:
            raise BudgetExceeded(
                f"Budget hit: calls={self.calls}/{self.max_calls}, cost=${self.cost:.4f}/${self.max_cost:.2f}"
            )

    def add_llm_usage(self, usage: dict | None):
        self.calls += 1
        u = usage or {}
        t = int(u.get("input_tokens", 0)) + int(u.get("output_tokens", 0))
        self.tokens += t
        self.cost += (t / 1000.0) * self.price_per_1k_tokens
        self.check()


@dataclass
class AgentState:
    task: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    last_obs: str = ""
    blocked: set[tuple[str, str]] = field(default_factory=set)


class Agent:
    def __init__(self, model: str = "gemini-3.5-flash"):
        self.llm = ChatGoogleGenerativeAI(model=model, temperature=0)
        self.system_prompt = AGENT_SYSTEM_PROMPT
        self.ddgs = DDGS(timeout=8)

    def _json(self, text: str) -> dict:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", text, re.S)
            if not m:
                return {"action": "final", "final": f"Could not parse JSON: {text[:200]}"}
            return json.loads(m.group(0))

    def _usage(self, msg) -> dict:
        u = getattr(msg, "usage_metadata", None)
        if isinstance(u, dict):
            return {
                "input_tokens": u.get("input_tokens", 0),
                "output_tokens": u.get("output_tokens", 0),
            }
        rm = getattr(msg, "response_metadata", {}) or {}
        um = rm.get("usage_metadata") or rm.get("token_usage") or {}
        return {
            "input_tokens": um.get("input_tokens", 0),
            "output_tokens": um.get("output_tokens", 0),
        }

    def _timeout(self, fn, seconds: int):
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(fn)
            try:
                return fut.result(timeout=seconds)
            except FutureTimeout as e:
                raise TimeoutError("tool_timeout") from e

    def _tool_web(self, q: str) -> str:
        t0 = time.time()
        rows = list(self.ddgs.text(q, max_results=4))
        return json.dumps({"results": rows, "seconds": round(time.time() - t0, 2)})[:3000]

    def _tool_exec(self, code: str) -> str:
        p = subprocess.run(["python", "-c", code], capture_output=True, text=True, timeout=6)
        return json.dumps({"rc": p.returncode, "stdout": p.stdout[:1200], "stderr": p.stderr[:1200]})

    def _tool_read(self, p: str) -> str:
        root = Path(".").resolve()
        fp = Path(p).resolve()
        if not str(fp).startswith(str(root)):
            raise ValueError("path outside workspace")
        return fp.read_text(encoding="utf-8")[:3000]

    def _call_tool(self, name: str, arg: str) -> str:
        if name == "web_search":
            return self._timeout(lambda: self._tool_web(arg), 8)
        if name == "code_exec":
            return self._timeout(lambda: self._tool_exec(arg), 7)
        if name == "read_file":
            return self._timeout(lambda: self._tool_read(arg), 4)
        raise ValueError(f"unknown tool: {name}")

    def _reflect(self, state: AgentState, action: str, arg: str, obs: str) -> tuple[bool, str]:
        k = (action, arg.strip())
        if k in state.blocked:
            return False, "retry_of_blocked_action"
        if obs.strip() == state.last_obs.strip():
            return False, "same_observation"
        if "tool_timeout" in obs:
            return False, "timeout"
        if "path outside workspace" in obs or "No such file" in obs:
            return False, "file_access_failure"
        if '"stderr"' in obs and '"stdout": ""' in obs:
            return False, "tool_error_no_output"
        return True, "progress"

    def run(self, task: str, max_steps: int = 20) -> dict:
        b = Budget()
        s = AgentState(task=task)
        stop_reason, final = "finished", ""
        done = False
        try:
            for i in range(max_steps):
                b.check()
                prompt = {
                    "task": s.task,
                    "step": i + 1,
                    "last_observation": s.last_obs[:500],
                    "blocked_actions": list(s.blocked),
                    "tools": {
                        "web_search": "search web text",
                        "code_exec": "execute python code",
                        "read_file": "read local file",
                    },
                    "format": {
                        "action": "web_search|code_exec|read_file|final",
                        "input": "string",
                        "final": "string",
                    },
                    "rules": "Return JSON only. After each tool call, reflect if progress was made. If no progress, choose a different action/input.",
                }
                msg = self.llm.invoke([
                    SystemMessage(content=self.system_prompt),
                    HumanMessage(content=json.dumps(prompt)),
                ])
                b.add_llm_usage(self._usage(msg))
                plan = self._json(msg.content if isinstance(msg.content, str) else str(msg.content))
                action, arg = plan.get("action", "final"), str(plan.get("input", ""))
                if action == "final":
                    final, done = plan.get("final", "Done"), True
                    break
                if (action, arg.strip()) in s.blocked:
                    s.steps.append(
                        {
                            "step": i + 1,
                            "action": action,
                            "input": arg,
                            "observation": "Skipped blocked action",
                            "progress": False,
                            "reason": "blocked_retry",
                        }
                    )
                    continue
                try:
                    obs = self._call_tool(action, arg)
                except subprocess.TimeoutExpired:
                    obs = json.dumps({"error": "tool_timeout"})
                except TimeoutError:
                    obs = json.dumps({"error": "tool_timeout"})
                except (ValueError, OSError) as e:
                    obs = json.dumps({"error": str(e)})
                ok, reason = self._reflect(s, action, arg, obs)
                s.steps.append(
                    {
                        "step": i + 1,
                        "action": action,
                        "input": arg,
                        "observation": obs[:1200],
                        "progress": ok,
                        "reason": reason,
                    }
                )
                if not ok:
                    s.blocked.add((action, arg.strip()))
                s.last_obs = obs
            if not done and not final:
                stop_reason, final = "max_steps", "Stopped: max steps reached."
        except BudgetExceeded as e:
            stop_reason = "budget_limit"
            final = f"Stopped immediately due to budget: {e}"
        return {
            "task": task,
            "final": final,
            "stop_reason": stop_reason,
            "calls": b.calls,
            "tokens": b.tokens,
            "cost": round(b.cost, 6),
            "steps": s.steps,
            "completed_up_to": [f"{x['step']}:{x['action']}:{x['reason']}" for x in s.steps],
        }
