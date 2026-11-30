"""M2 (T1/T2) — recency/confidence weight-sweep analysis.

Reads the M2 run (8 schemes x 6 n_points, method traj_1_2, selection last_n),
reports per-scheme mean/median/max (overall, i.e. all n_points x clips, matching
the 15.42-in baseline definition), then the per-scheme best-config error on the
persisted holdout split, and applies ROADMAP-v2 §4.3 acceptance vs the
``uniform`` scheme (the unweighted traj_1_2 baseline).

Clip error for the no-regress rule = the clip's minimum score_error_in across
n_points for that scheme (ROADMAP-v2 §1A "best err_in").
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    REPO / "analyzed-clips" / "results" / "2026-11-24T18-57-48.json")
SPLIT = REPO / "out" / "holdout_split.json"

BASELINE_LABEL = "uniform (baseline)"


def main() -> None:
    run = json.loads(RUN.read_text())
    split = json.loads(SPLIT.read_text())
    train, holdout = set(split["train"]), set(split["holdout"])
    methods = run["config"]["methods"]

    # labels in method order, deduped preserving order
    labels = []
    for m in methods:
        if m["label"] not in labels:
            labels.append(m["label"])
    label_of_method = {i: m["label"] for i, m in enumerate(methods)}

    rows = run["rows"]

    # per clip: {label: [errors across n_points]}
    per_clip: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        cid = row["clip_id"]
        per_clip[cid] = {lab: [] for lab in labels}
        for i, r in enumerate(row["runs"]):
            e = r.get("score_error_in")
            if e is None:
                continue
            per_clip[cid][label_of_method[i]].append(e)

    def cells(lab: str) -> list[float]:
        out = []
        for cid in per_clip:
            out.extend(per_clip[cid][lab])
        return out

    def best(cid_list, lab: str) -> list[float]:
        out = []
        for cid in cid_list:
            if per_clip[cid][lab]:
                out.append(min(per_clip[cid][lab]))
        return out

    def rowstr(vals):
        if not vals:
            return "   n/a"
        return (f"mean={st.mean(vals):7.2f}  med={st.median(vals):7.2f}  "
                f"max={max(vals):8.2f}  n={len(vals)}")

    all_ids = list(per_clip)
    base_overall = cells(BASELINE_LABEL)
    base_mean = st.mean(base_overall) if base_overall else float("nan")

    print(f"=== M2 weight sweep (run {RUN.name}) — overall, all n_points x {len(all_ids)} clips ===")
    print(f"{'scheme':26s} {'mean':>8s} {'median':>8s} {'max':>9s}  {'delta':>7s}")
    for lab in labels:
        v = cells(lab)
        if not v:
            continue
        d = st.mean(v) - base_mean
        print(f"{lab:26s} {st.mean(v):8.2f} {st.median(v):8.2f} {max(v):9.2f}  {d:+7.2f}")

    print("\n=== best-config error (min over n_points), per scheme ===")
    print(f"{'scheme':26s} all      | holdout  | train")
    for lab in labels:
        a = best(all_ids, lab)
        h = best(holdout, lab)
        t = best(train, lab)
        print(f"{lab:26s} {rowstr(a)}")
        print(f"{'':26s} holdout  {rowstr(h)}")
        print(f"{'':26s} train    {rowstr(t)}")

    # §4.3 acceptance vs baseline (uniform)
    print("\n=== §4.3 acceptance vs baseline (holdout, best-config) ===")
    base_h = best(holdout, BASELINE_LABEL)
    base_h_mean = st.mean(base_h)
    base_h_med = st.median(base_h)
    base_h_max = max(base_h)
    base_all_best = {cid: (min(per_clip[cid][BASELINE_LABEL])
                          if per_clip[cid][BASELINE_LABEL] else None)
                     for cid in all_ids}
    print(f"baseline uniform: mean={base_h_mean:.2f} med={base_h_med:.2f} "
          f"max={base_h_max:.2f} (holdout best-config)")

    for lab in labels:
        if lab == BASELINE_LABEL:
            continue
        h = best(holdout, lab)
        if not h:
            print(f"{lab:26s} no holdout cells")
            continue
        mean_dn = st.mean(h) < base_h_mean
        med_dn = st.median(h) < base_h_med
        max_ok = max(h) <= base_h_max * 1.10
        # no clip <=2 in at baseline regresses past 15 in
        regressed = [cid for cid in all_ids
                     if (base_all_best[cid] is not None and base_all_best[cid] <= 2.0
                         and per_clip[cid][lab]
                         and min(per_clip[cid][lab]) > 15.0)]
        no_regress = not regressed
        ok = mean_dn and med_dn and max_ok and no_regress
        print(f"{lab:26s} mean_dn={mean_dn} med_dn={med_dn} max_ok={max_ok} "
              f"no_regress={no_regress} (regressed={regressed[:3]}{'...' if len(regressed) > 3 else ''}) "
              f"-> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
