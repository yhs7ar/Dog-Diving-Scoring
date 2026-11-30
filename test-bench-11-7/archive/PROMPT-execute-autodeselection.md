# PROMPT — execute the automatic-deselection plan

You are executing an already-written plan. Do not redesign it, do not rewrite it, do not
skip to the end. Work one milestone at a time and stop at every gate.

## Repo and environment (verify, don't assume)
- Repo: `C:\Users\harri\Documents\GitHub\Dog-Diving-Scoring\test-bench-11-7`
- Interpreter for everything: `../test-bench/.venv/Scripts/python.exe` (py3.11, torch-cpu,
  numpy, matplotlib, cv2). The system `python` has **no torch** — `import test_bench.manifest`
  fails under it, so never use it.
- Shell is git-bash. POSIX syntax; native tools need `C:/...` forward-slash paths. No
  `sed`/`cat`/`awk`/heredoc-to-file patching — edits go through `patch`/`write_file` or a
  Python script. Never `git commit` or `git push`.
- Read first, in this order: `PLAN-autodeselection.md` (the plan you are executing),
  `ROADMAP-v2.md` §4 + §5, `ROADMAP-v2.progress.md`, `out/audit_deselection.py`,
  `src/test_bench/analyze.py`, `src/test_bench/suite.py`, `src/dog_diving/trajectory.py`
  (`_point_from_record` / `assemble`).

## The contract you must not break
- Deselection is **baked into `analyzed-clips/<clip>/detections.json`** as `accepted:false`.
  `trajectory.assemble` drops those rows and every consumer inherits it. **No scoring-time
  filter may be added** — not to `suite.py`, not to `scoring/*`, not to `trajectory.py`.
- The pre-bake stage runs **before** `build_trajectory`: in `cli_run.cmd_process` right after
  `detections.json` is written, and via a new `prebake` subcommand for batch use.
- `deselected:true` is the technician's. Never clear it, never flip it to `accepted:true`, never
  add it to a row the process rejected. Auto decisions get their own keys
  (`auto: {verdict, rule, feature, config_id}`) so they are distinguishable and strippable.
- `out/backup_manual_work.py` runs before the first write to a real clip dir. All experiments
  run on copies under `out/prebake/copies/`; `analyzed-clips/` is written only in D5+.
- **A rejection is never suppressed to protect a score.** If the surviving points cannot support a
  fit, the clip reports `few_points`/`no_fit` and produces **no score** — that is the required
  behaviour when the basis is garbage, and it is the operator's decision. Do not add a
  "keep at least 4 points" floor guard, do not re-accept a rejected point to reach four, do not
  skip a rule on clips with few detections. The anti-gaming work happens in the *measurement*,
  not in the rules: an unscored cell carries its baseline value forward (§7.1 of the plan).
- Every rule is one physics/geometry sentence in the style of the plan's tables. No clip_id
  may appear in any module or test — add the grep test that fails on `\d{6}_camera`.
- One knob per A/B, against the current best (not just against baseline). Rejected changes are
  reverted or left behind a commented, default-off config flag.

## Anchors already measured — do not re-litigate, do verify
Before D0, re-run these read-only checks and confirm you reproduce them; if you do not, **stop
and report** instead of improvising.
- 83-clip suite: baseline `traj_1_2`/`last_n` = mean **15.42** in, median 9.879, max 97.52,
  acc 90.83%, pixel 18.95 px. 1,227 detected rows, 1,052 accepted, 175 manual deselections.
- Raw re-detect on 66 clips is a strict superset: 1,493 rows, **721/721 old rows identical**,
  772 raw-only; **all 69 manual deselections in those 66 clips reappear in it**.
- Manual deselections: 131 legit_stationary / 48 legit_motion / 30 detector_noise / 21
  legit_near_path / 11 null; 211 of 241 are camera0; `kp_conf` medians 0.95 vs 0.97 (useless).
- Keep-gate: **C1** (time bracket ≤8 frames, 20 px) keeps 78 raw-only rows and admits 1/175
  deselections; **C2** (in-span arc, 20 px) keeps 120 but admits 33/175. C2 ships OFF at 5 px.
- B5.new collapses 41 clusters / rejects 518 raw-only rows / touches 0 accepted points.
  B5.accepted removes 109 accepted points and drives 190453_camera0 from 4→3 — that is allowed;
  the flag stays off only because 190401_camera0 (best 0.1 in) scores on a 61-point blob, and
  losing a score for a clip that good is an automatic gate failure.

## Milestones, in order, each ending in a stop
Run D0 → D6 as specified in the plan. After **each** milestone, stop and report:

1. what changed (files, config id) — 2. what was measured (numbers, CSV path) — 3. gate met?
(pass/fail against the exact threshold in the plan) — 4. the revert command — 5. what's next.

Gates that matter most:
- **D0**: the 83 clips copied to `out/prebake/copies/<run_id>/`; re-scoring the copy reproduces
  the baseline cell-for-cell (same 498 errors, sha of the results JSON aside from run_id).
  Also record wall-clock for a full suite run — the plan must not exceed the 30-minute cap.
- **D1**: features for 100% of 1,227 old rows + 772 raw-only; `detections.json` unchanged (sha).
- **D2**: on the 58 train clips only — B rules reject ≥60% of the 179 phase-error deselections
  while removing ≤2% of accepted points; train `mean_cf` strictly down; clips that lose their
  score are listed with the rule that emptied them. **Holdout untouched.**
- **D3**: C1 alone first; kept-new ≥45 on the 47 train clips with raw; the five biggest M5
  camera1 wins must not regress past baseline; C2 only if it adds ≥10 keeps *and* is positive.
- **D4**: full 83-suite **and** holdout, reported once, per n_points (4/6/8/12/20/all):
  mean **and** median **and** max, accuracy, pixel error, `n_scored`, and the list of unscored
  cells with the rule that emptied each. The gate number is **`mean_cf`** — the fixed-498-cell
  mean with unscored cells carrying their baseline value forward — so refusing a score never
  improves the result. **Automatic fail:** any clip whose baseline best was ≤5 in loses its score.
  §4 acceptance: `mean_cf` and median strictly down; max not worse by >10%; no clip currently ≤2 in
  may exceed 15 in; the 17 clips with no raw file must be **byte-identical** (control group).
- **D5**: pipeline integration behind a default-off flag; flag off ⇒ byte-identical output on
  all 83 clips; flag on ⇒ reproduces D4 to the digit; human-override + restore round-trip tests
  pass; `suite.clip_provenance` now carries the prebake hash.
- **D6**: holdout reproduced from a clean copy a second time; `ROADMAP-v2.progress.md` entry per
  milestone; requirement to ship default-on is **asked**, never assumed.

## When something contradicts the plan
Stop and report: the measurement, the plan's anchor, and which you believe. Do not silently
retune a threshold, do not move a rule from C2 into C1, do not enable `B5.accepted`, do not
"improve" the baseline definition. A failed gate is a legitimate, reportable outcome — record
it, revert, and hand the decision back.

## Model tier
Pro/quality tier for D2–D5 (rule logic, geometry, metric math, gate analysis) and for anything
touching `app_gui.py`. Mechanical scaffolding (CSV writers, config boilerplate, file copies,
report rendering) may go to a faster tier, but the gate analysis and the final numbers must be
produced and checked on the quality tier. State which tier did each milestone in the report.
