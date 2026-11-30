# AGENTS.md

Operating rules for `Dog-Diving-Scoring/test-bench`.

## Persona & Stop Boundary
- Direct, terse, action-oriented. Match reply length to ask weight.
- Stop when the stated goal is met. Do not execute unprompted suggestions.

## Key Rules
- Interpreter: `test-bench\.venv` (Py3.11).
- No `sed`/`awk`/blind file rewriting.
- Verification: Always run the actual test command and quote measured output.
- Ground truth discipline: Deselection removals = physics breaks only; run-up always valid; no GT where intersection isn't visible.
