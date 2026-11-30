"""X4 analysis — best-of-6 error per clip, A (re-admitted) vs B (control).

Reads:
  out/prebake/pareto/x4/corpus_b/results/*.json   (run just made)
  out/prebake/pareto/x4/corpus_a/results/*.json   (run just made)
  out/prebake/copies/2026-11-25T03-47-16Z/results/2026-11-25T03-47-50.json  (faithfulness check)

Writes: out/prebake/pareto/x4/metrics.json, out/prebake/pareto/x4/report.md
"""
import glob
import json
import os
import statistics

BASE = r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7"
X4 = os.path.join(BASE, "out", "prebake", "pareto", "x4")
REF = os.path.join(BASE, "out", "prebake", "copies", "2026-11-25T03-47-16Z",
                   "results", "2026-11-25T03-47-50.json")


def load(variant):
    files = sorted(glob.glob(os.path.join(X4, variant, "results", "*.json")))
    return files[-1], json.load(open(files[-1]))


fb, rb = load("corpus_b")
fa, ra = load("corpus_a")



def cells(doc):
    out = {}
    for row in doc["rows"]:
        out[row["clip_id"]] = {r["n_points"]: r for r in row["runs"]}
    return out


cb, ca = cells(rb), cells(ra)


def best(fr, key="score_error_in"):
    vals = [v[key] for v in fr.values() if v.get(key) is not None]
    return min(vals) if vals else None


rows = []
for cid in sorted(cb):
    bb, ba = best(cb[cid]), best(ca[cid])
    d = (ba - bb) if (ba is not None and bb is not None) else None
    rows.append({
        "clip": cid,
        "best_b_in": bb, "best_a_in": ba, "delta_in": d,
        "n_ok_b": sum(1 for v in cb[cid].values() if v["score"]["status"] == "ok"),
        "n_ok_a": sum(1 for v in ca[cid].values() if v["score"]["status"] == "ok"),
        "status_b": [v["score"]["status"] for v in cb[cid].values()],
        "status_a": [v["score"]["status"] for v in ca[cid].values()],
        "best_b_px": best(cb[cid], "pixel_error_px"),
        "best_a_px": best(ca[cid], "pixel_error_px"),
    })

paired = [r for r in rows if r["delta_in"] is not None]
deltas = [r["delta_in"] for r in paired]
n_lt05 = sum(1 for d in deltas if abs(d) < 0.5)
n_gt2 = sum(1 for d in deltas if abs(d) > 2.0)
n_gt05 = sum(1 for d in deltas if abs(d) >= 0.5)
only_b = [r["clip"] for r in rows if r["delta_in"] is None and r["best_b_in"] is not None]
only_a = [r["clip"] for r in rows if r["delta_in"] is None and r["best_a_in"] is not None]
never = [r["clip"] for r in rows if r["delta_in"] is None and r["best_b_in"] is None and r["best_a_in"] is None]

status_change = [r for r in rows if r["n_ok_a"] != r["n_ok_b"]]
worse = [r for r in paired if r["delta_in"] > 0]
better = [r for r in paired if r["delta_in"] < 0]

# Control integrity: corpus_b must be byte-identical to analyzed-clips for all 3 files.
import hashlib
sha_mismatch = []
for cid in cb:
    for f in ("detections.json", "manifest.json", "ground_truth.json"):
        a = hashlib.sha256(open(os.path.join(BASE, "analyzed-clips", cid, f), "rb").read()).hexdigest()
        b = hashlib.sha256(open(os.path.join(X4, "corpus_b", cid, f), "rb").read()).hexdigest()
        if a != b:
            sha_mismatch.append({"clip": cid, "file": f})
# Variant A: every row differs only in (deselected, accepted).
a_diff = {}
for cid in cb:
    orig = json.load(open(os.path.join(BASE, "analyzed-clips", cid, "detections.json")))
    va = json.load(open(os.path.join(X4, "corpus_a", cid, "detections.json")))
    if len(orig) != len(va):
        a_diff[cid] = "length changed"
        continue
    n = 0
    bad = 0
    for o, v in zip(orig, va):
        if o == v:
            continue
        n += 1
        drop = {"deselected", "accepted"}
        if {k: o[k] for k in o if k not in drop} != {k: v[k] for k in v if k not in drop}:
            bad += 1
        if not (o.get("deselected") is True and v.get("deselected") is False
                and o.get("accepted") is False and v.get("accepted") is True):
            bad += 1
    a_diff[cid] = {"rows_changed": n, "rows_changed_beyond_the_flip": bad}

lost = [{"clip": r["clip"], "best_b_in": r["best_b_in"]} for r in rows
        if r["best_b_in"] is not None and r["best_a_in"] is None]
gained = [{"clip": r["clip"], "best_a_in": r["best_a_in"]} for r in rows
          if r["best_b_in"] is None and r["best_a_in"] is not None]

# faithfulness: does corpus_b reproduce the reference run on the same 28 clips?
ref = json.load(open(REF))
rcells = cells(ref)
mismatch = []
for cid in cb:
    for n, v in cb[cid].items():
        rv = rcells.get(cid, {}).get(n)
        if rv is None:
            mismatch.append({"clip": cid, "n_points": n, "why": "missing in ref"})
            continue
        same_status = rv["score"]["status"] == v["score"]["status"]
        e1, e2 = rv.get("score_error_in"), v.get("score_error_in")
        same_err = (e1 is None and e2 is None) or (
            e1 is not None and e2 is not None and abs(e1 - e2) < 1e-9)
        if not (same_status and same_err):
            mismatch.append({"clip": cid, "n_points": n, "ref": e1, "b": e2})

verdict = ("FAIL — manual deselection is load-bearing"
           if n_gt2 >= 6 else
           ("PASS — manual workload buys nothing"
            if n_lt05 >= 24 else "PARTIAL — between the two memo thresholds"))

metrics = {
    "item": "X4",
    "run_b": os.path.relpath(fb, BASE),
    "run_a": os.path.relpath(fa, BASE),
    "reference": os.path.relpath(REF, BASE),
    "n_clips": len(rows),
    "n_paired": len(paired),
    "median_delta_in": statistics.median(deltas) if deltas else None,
    "mean_delta_in": statistics.mean(deltas) if deltas else None,
    "min_delta_in": min(deltas) if deltas else None,
    "max_delta_in": max(deltas) if deltas else None,
    "n_abs_delta_lt_0p5": n_lt05,
    "n_abs_delta_ge_0p5": n_gt05,
    "n_abs_delta_gt_2": n_gt2,
    "n_worse": len(worse),
    "n_better": len(better),
    "clips_newly_scored": only_a,
    "clips_newly_unscored": only_b,
    "clips_still_unscored": never,
    "status_changed_clips": [{"clip": r["clip"], "n_ok_b": r["n_ok_b"], "n_ok_a": r["n_ok_a"],
                             "best_b_in": r["best_b_in"], "best_a_in": r["best_a_in"]}
                            for r in status_change],
    "overall_b": rb["averages"]["overall"],
    "overall_a": ra["averages"]["overall"],
    "scores_lost": lost,
    "scores_gained": gained,
    "corpus_b_sha_mismatches": sha_mismatch,
    "variant_a_row_diff": a_diff,
    "faithfulness_mismatches_vs_reference": mismatch,
    "verdict": verdict,
    "rows": rows,
}
json.dump(metrics, open(os.path.join(X4, "metrics.json"), "w"), indent=1)

def f(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"

lines = []
lines.append("# X4 — does the manual deselection change any score?\n")
lines.append(f"Run A `{os.path.relpath(fa, BASE)}` · run B `{os.path.relpath(fb, BASE)}` "
             f"(both produced by `src/cli_run.py run-suite` this fire, scripts "
             f"`out/prebake/pareto/x4/setup_corpus.py` + `analyze_x4.py`).\n")
lines.append(f"Corpora: 28 clips × 6 windows (`traj_1_2`, selection `last_n`, n_points "
             f"4/6/8/12/20/all), 175 rows flipped in A, B byte-identical copy of "
             f"`analyzed-clips/<clip>/{{detections,manifest,ground_truth}}.json`.\n")
lines.append(f"Faithfulness: corpus B vs the standing reference run — "
             f"{len(mismatch)} cell mismatch(es) of {len(rows)*6}.\n")
lines.append("## Gate\n")
lines.append("| measure | value |\n|---|---|")
lines.append(f"| clips paired (both variants scored) | {len(paired)} / {len(rows)} |")
lines.append(f"| median Δ (A − B) error vs gt_in | **{f(metrics['median_delta_in'])} in** |")
lines.append(f"| mean Δ | **{f(metrics['mean_delta_in'])} in** |")
lines.append(f"| range of Δ | {f(metrics['min_delta_in'])} … {f(metrics['max_delta_in'])} in |")
lines.append(f"| clips \\|Δ\\| < 0.5 in | **{n_lt05}** |")
lines.append(f"| clips \\|Δ\\| ≥ 0.5 in | {n_gt05} |")
lines.append(f"| clips \\|Δ\\| > 2 in | **{n_gt2}** |")
lines.append(f"| clips worse with the rows re-admitted | {len(worse)} |")
lines.append(f"| clips better with the rows re-admitted | {len(better)} |")
lines.append("")
lines.append(f"Suite-wide mean error vs gt_in: B {f(rb['averages']['overall']['score_error_in'],3)} in "
             f"→ A {f(ra['averages']['overall']['score_error_in'],3)} in; "
             f"pixel error B {f(rb['averages']['overall']['pixel_error_px'],2)} px → "
             f"A {f(ra['averages']['overall']['pixel_error_px'],2)} px.\n")
lines.append(f"**Verdict: {verdict}.** " +
             ("6 or more clips move >2 in when the operator's removals are undone, so the "
              "manual workload changes the number; I15 is worth building."
              if n_gt2 >= 6 else
              ("24/28 move <0.5 in, so the workload buys nothing for the score."
               if n_lt05 >= 24 else
               "Neither memo threshold is met; see the per-clip table.")) + "\n")
if lost:
    lines.append("Score loss (B scored, A unscored) — with the rows re-admitted every cell goes "
                 "`ok` → `no_crossing`, so no entry is detected at all:\n")
    for l in lost:
        lines.append(f"- `{l['clip']}`: best {f(l['best_b_in'])} in (B) → no scorable cell in A")
    lines.append("")
if gained:
    for g in gained:
        lines.append(f"- `{g['clip']}` gains a scorable cell in A only: best {f(g['best_a_in'])} in")
    lines.append("")
lines.append("Direction is not one-way: " +
             f"{len(worse)} of the {len(paired)} paired clips get worse with the rows re-admitted "
             f"and {len(better)} get better, so some operator removals were themselves harmful. "
             "The gate counts movement, not improvement.\n")
lines.append(f"Control integrity: corpus B is byte-identical to `analyzed-clips/` for all "
             f"{len(rows)*3} files ({len(sha_mismatch)} sha mismatches); variant A changes "
             f"exactly {sum(v['rows_changed'] if isinstance(v, dict) else 0 for v in a_diff.values())} "
             f"rows, all of them only in `deselected`/`accepted` "
             f"({sum(v['rows_changed_beyond_the_flip'] if isinstance(v, dict) else 0 for v in a_diff.values())} "
             "rows changed beyond the flip).\n")

lines.append("## Per-clip best-of-6\n")
lines.append("| clip | B best (in) | A best (in) | Δ (in) | ok cells B→A |\n|---|---|---|---|---|")
for r in sorted(rows, key=lambda r: -(r["delta_in"] if r["delta_in"] is not None else -99)):
    lines.append(f"| {r['clip']} | {f(r['best_b_in'])} | {f(r['best_a_in'])} | "
                 f"{f(r['delta_in'])} | {r['n_ok_b']}→{r['n_ok_a']} |")
lines.append("")
lines.append("## Status changes\n")
if status_change:
    for s in metrics["status_changed_clips"]:
        lines.append(f"- `{s['clip']}`: ok cells {s['n_ok_b']} → {s['n_ok_a']}, "
                     f"best {f(s['best_b_in'])} → {f(s['best_a_in'])} in")
else:
    lines.append("- none: every clip keeps the same number of scorable windows")
lines.append("")
if only_a:
    lines.append(f"- newly scored in A (no scorable window in B): {', '.join(only_a)}")
if only_b:
    lines.append(f"- newly unscored in A: {', '.join(only_b)}")
if never:
    lines.append(f"- unscored in both: {', '.join(never)}")
open(os.path.join(X4, "report.md"), "w").write("\n".join(lines) + "\n")
print(json.dumps({k: metrics[k] for k in ("n_paired", "median_delta_in", "mean_delta_in",
                                          "n_abs_delta_lt_0p5", "n_abs_delta_gt_2",
                                          "clips_newly_scored", "clips_newly_unscored",
                                          "verdict")}, indent=1))
print("faithfulness mismatches:", len(mismatch), mismatch[:3])
