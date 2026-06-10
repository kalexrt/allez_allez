import json
from pathlib import Path

from agent import Agent


TASKS = [
    "Find one current AI news headline and summarize in 2 bullets.",
    "Use code_exec to compute first 10 fibonacci numbers and return them.",
    "Use read_file on README.md. If missing, create final response saying file not found.",
    "First call read_file with input './DOES_NOT_EXIST.txt'. If it fails, replan and use code_exec to print('fallback success').",
    "Do deep research: collect 30 sources, verify each with a second search, then produce a full report.",
]


def classify(r: dict) -> str:
    if r["stop_reason"] == "budget_limit":
        return "budget_stopped"
    if r["stop_reason"] == "max_steps":
        return "partial"
    return "success"


def main():
    a = Agent()
    rows = []
    for i, task in enumerate(TASKS, 1):
        r = a.run(task)
        r["id"] = i
        r["outcome"] = classify(r)
        rows.append(r)
    Path("test_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    lines = ["# Test Results", ""]
    for r in rows:
        lines += [
            f"## Task {r['id']}",
            f"- Prompt: {r['task']}",
            f"- Outcome: {r['outcome']}",
            f"- Stop reason: {r['stop_reason']}",
            f"- Calls used: {r['calls']}",
            f"- Tokens: {r['tokens']}",
            f"- Simulated cost ($0.01/1k): ${r['cost']:.6f}",
            f"- Partial completions: {', '.join(r['completed_up_to']) if r['completed_up_to'] else 'none'}",
            "- Replanning triggers:",
        ]
        bad = [s for s in r["steps"] if not s["progress"]]
        if bad:
            for s in bad[:3]:
                lines.append(f"  - step {s['step']}: {s['reason']} after {s['action']}")
        else:
            lines.append("  - none")
        lines.append("")
    Path("test_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote test_results.json and test_results.md")


if __name__ == "__main__":
    main()
