# E6 — R5 behind a flag, default OFF

- flag `apply.WINDOW_CLOSE_AT_ENTRY = False` (`src/test_bench/deselection/apply.py`)
- `apply.shipped_rules()` -> {"A3": {}, "B5": {}} (R5 absent: never bundled with A3+B5)
- `apply.shipped_rules(window_close_at_entry=True)` -> {"A3": {}, "B5": {}, "R5": {}}

## flag OFF (the shipped default)
- rules {"A3": {}, "B5": {}}: 378/498 cells scored, mean 15.420568, 0 removals, 0 clips changed
- cells differing from `e5_ctl`: 0 -> the default bake is the pre-E5 pipeline, not merely equal in meaning

## flag ON
- rules {"A3": {}, "B5": {}, "R5": {}}: 388/498 cells scored, mean 15.479894, 25 removals on 12 clips, 12 files changed
- cells differing from `e5_r5`: 0 -> the flag routes to the measured arm

## verdict
- flag OFF byte-identical: **True**
- flag ON reproduces E5's measured arm: **True**
- integrates: **True**

The `mean` figures above are the harness's carry-forward aggregates and are NOT gate
numbers (the flag-ON bake carries 3 cells forward); the gate numbers are E5_gate.md's
paired Δ −0.078294 ± 0.320199 over 375 stable cells.

Default-on is the operator's decision (E6 STOP). Enable per run with a config file that
names `"R5": {}`, or call `shipped_rules(window_close_at_entry=True)`; revert is
`git checkout src/test_bench/deselection/{apply,rules,features}.py` — the copies dir is
never written by any arm.
