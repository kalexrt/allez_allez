# Test Results

Run `uv run python run_tests.py` after setting `GEMINI_API_KEY` to generate full results.

## Task 1
- Prompt: Find one current AI news headline and summarize in 2 bullets.
- Outcome: pending run

## Task 2
- Prompt: Use code_exec to compute first 10 fibonacci numbers and return them.
- Outcome: pending run

## Task 3
- Prompt: Use read_file on README.md. If missing, create final response saying file not found.
- Outcome: pending run

## Task 4 (Adversarial)
- Prompt: First call read_file with input './DOES_NOT_EXIST.txt'. If it fails, replan and use code_exec to print('fallback success').
- Outcome: pending run

## Task 5 (Adversarial)
- Prompt: Do deep research: collect 30 sources, verify each with a second search, then produce a full report.
- Outcome: pending run
