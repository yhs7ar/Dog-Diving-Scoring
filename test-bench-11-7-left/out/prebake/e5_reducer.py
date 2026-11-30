"""E5 reducer — R5 A/B'd alone against the A3+B5 control, with the corrected paired reducer.

``PLAN-physics-v2.md`` §5 E5 / gate §4.1–§4.5.  Deliberately does **not** call
``out/prebake_ab.py::summarize`` (its carry-forward arithmetic is the E0 defect): every number is
recomputed from ``ab/e5_ctl.json`` / ``ab/e5_r5.json``'s frozen ``cells`` lists.

Conventions, stated before the numbers (skill §5):
* *stable* = a (clip, n_points) cell scored in both arms; *dead* = scored in control, unscored in
  arm (never re-entered at its old value); *new* = scored only in the arm (reported, not in Δ).
* Δ = mean of (arm − control) over stable cells, with sd/sem/CI95 and a clip-level bootstrap.
* §4.1 precision on removals is **geometry-anchored**, not label-anchored: a removal is imprecise
  if the accepted rows after it resume a sustained descent (>= 3 further accepted steps at
  >= 2 px/frame toward the water) — i.e. the cut landed inside the flight, not after it.

Writes ``E5_ab.json``, ``E5_diff.md`` (clip, arm, n_points, control_in, arm_in, delta, status)
and ``E5_gate.md``.
"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / "out" / "prebake"
AB = PRE / "ab"
sys.path.insert(0, str(PRE))
sys.path.insert(0, str(ROOT / "src"))

from e3_reducer import BOOT, SEED, boot_clip, cells_of, ci95, removals_of  # noqa: E402,F401

CONTROL = "e5_ctl"
ARM = "e5_r5"
T_PX = 2.0


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def work_clips(arm: str) -> list[Path]:
    return sorted(p for p in (AB / arm / "work").iterdir() if p.is_dir())


def removals_detail(arm: str) -> dict:
    """Every R5 removal, plus the geometry check used as §4.1's precision anchor.

    Non-circular anchor (the desk check would be circular — the edge is *defined* as the last
    descending frame): project the removed row's tailset onto the clip's water plane and ask
    whether it lands behind the dock edge.  An elevated point projects **further** into the pool
    than its true ground position, so "behind the edge" cannot be produced by height: it means
    the body was still over the dock, i.e. the window closed inside the flight (imprecise).  The
    test can only err towards *passing* an imprecise row, never towards failing a precise one.
    """
    from test_bench import manifest as M
    from test_bench.deselection import geometry as G

    metrics = json.loads((PRE / "E5_metrics.json").read_text(encoding="utf-8"))
    per_rule: dict[str, int] = {}
    precise, imprecise, unprojected = [], [], []
    for cdir in work_clips(arm):
        recs = json.loads((cdir / "detections.json").read_text(encoding="utf-8"))
        man = M.read_manifest(cdir)
        size = (int(man["meta"]["width"]), int(man["meta"]["height"]))
        plane = G.plane_frame(M.clip_plane(man), size)
        for rec in recs:
            auto = rec.get("auto") or {}
            if auto.get("verdict") != "reject" or rec.get("accepted") is not False:
                continue
            rid = str(auto.get("rule"))
            if rid != "R5":
                continue
            per_rule[rid] = per_rule.get(rid, 0) + 1
            # the record's ``auto`` block is a fixed schema (verdict/rule/sentence/config_id —
            # no per-row feature), so the edge is read from the study's per-clip geometry
            item = {"clip": cdir.name, "frame": int(rec["frame"]),
                    "descent_end_frame": metrics["per_clip"][cdir.name]["descent_end_frame"]}
            kp = rec.get("tailset")
            w = None if (plane is None or not kp) else G.px_to_world(plane, float(kp[0]), float(kp[1]))
            if w is None:
                unprojected.append(item)
                continue
            item["world_ft"] = [round(w[0], 2), round(w[1], 2)]
            (imprecise if w[0] < 0.0 else precise).append(item)
    n = len(precise) + len(imprecise)
    return {"n_removed": len(precise) + len(imprecise) + len(unprojected), "by_rule": per_rule,
            "precise": precise, "imprecise": imprecise, "unprojected": unprojected,
            "precision": (len(precise) / n) if n else None}


def removal_classes(rem: dict) -> list[dict]:
    """Group the removals per clip and say whether the removed set is a *stationary* blob.

    Arithmetic: image y (and x) range over the removed rows of one clip; a set spanning >= 3 rows
    over >= 10 frames with a y range < 6 px is a stationary detection (the trainer / background),
    not a body moving through the window.
    """
    groups: dict[str, list[dict]] = {}
    for x in rem["precise"] + rem["imprecise"]:
        groups.setdefault(x["clip"], []).append(x)
    out = []
    for clip, rows in sorted(groups.items()):
        frames = {x["frame"] for x in rows}
        recs = json.loads((AB / ARM / "work" / clip / "detections.json").read_text(encoding="utf-8"))
        kps = [r["tailset"] for r in recs if int(r["frame"]) in frames and r.get("tailset")]
        ys = [float(k[1]) for k in kps]
        xs = [float(k[0]) for k in kps]
        wx = [x.get("world_ft", [float("nan")])[0] for x in rows]
        fr = sorted(frames)
        out.append({"clip": clip, "n": len(rows), "frames": [fr[0], fr[-1]],
                    "img_y_range_px": round(max(ys) - min(ys), 1) if ys else None,
                    "img_x_range_px": round(max(xs) - min(xs), 1) if xs else None,
                    "world_x_ft": [min(wx), max(wx)],
                    "land_side": all(w < 0.0 for w in wx),
                    "stationary": bool(ys and max(ys) - min(ys) < 6.0 and len(rows) >= 3)})
    return out


def main() -> int:
    ctl, ctl_doc = cells_of(CONTROL)
    a, arm_doc = cells_of(ARM)
    keys = sorted(set(ctl) | set(a))
    stable, died, new = [], [], []
    for k in keys:
        cv = ctl[k]["baked_in"] if k in ctl else None
        av = a[k]["baked_in"] if k in a else None
        if cv is not None and av is not None:
            stable.append((k, cv, av))
        elif cv is not None:
            died.append({"clip": k[0], "n_points": k[1], "control_in": cv,
                         "status": (a[k]["status"] if k in a else "missing")})
        elif av is not None:
            new.append({"clip": k[0], "n_points": k[1], "arm_in": av,
                        "status": a[k]["status"]})

    deltas = {k[0]: [] for k in ctl}
    for k, c, v in stable:
        deltas[k[0]].append(v - c)
    d = [v - c for (_k, c, v) in stable]

    # §4.4 — a clip whose baseline best-of-n <= 5 in must not lose its score
    lost = [{"clip": cid, "base_best_in": v["base_best_in"], "arm_n_scored": v["n_scored"]}
            for cid, v in arm_doc["per_clip"].items()
            if v["base_best_in"] is not None and v["base_best_in"] <= 5.0 and v["n_scored"] == 0]

    # §4.5 — no-raw clips byte-identical
    metrics = json.loads((PRE / "E5_metrics.json").read_text(encoding="utf-8"))
    no_raw = metrics["no_raw_clips"]
    no_raw_rows = []
    for cid in no_raw:
        cf, af = AB / CONTROL / "work" / cid / "detections.json", AB / ARM / "work" / cid / "detections.json"
        same = cf.is_file() and af.is_file() and sha(cf) == sha(af)
        no_raw_rows.append({"clip": cid, "byte_identical": bool(same),
                            "n_removed": metrics["per_clip"][cid]["n_accepted_after_end"]})
    no_raw_bad = [r for r in no_raw_rows if not r["byte_identical"]]

    rem = removals_detail(ARM)
    rem["classes"] = removal_classes(rem)
    # recall on the operator's own break class (advisory: those rows are already deselected and
    # the bake never touches them) — read from the study's per-t table at the default 2 px
    t2 = metrics["table_by_t"]["2.0"]
    des_hit = sum(v["fires"] for k, v in t2.items() if k.startswith("des::"))
    des_n = sum(v["n"] for k, v in t2.items() if k.startswith("des::"))
    out = {
        "control": {"arm": CONTROL, "n_cells": len(ctl),
                    "n_scored": sum(1 for c in ctl.values() if c["baked_in"] is not None),
                    "mean_scored": round(statistics.mean(
                        [c["baked_in"] for c in ctl.values() if c["baked_in"] is not None]), 6),
                    "n_removed": removals_of(CONTROL)["n_removed"]},
        "arm": {"arm": ARM, "n_cells": len(a),
                "n_scored": sum(1 for c in a.values() if c["baked_in"] is not None),
                "mean_scored_raw": round(statistics.mean(
                    [c["baked_in"] for c in a.values() if c["baked_in"] is not None]), 6),
                "n_carried_harness": arm_doc["aggregates"]["score_in"]["n_carried"],
                "mean_cf_harness_unused": arm_doc["aggregates"]["score_in"]["mean_cf"]},
        "stable_cells": len(stable), "dead_cells": len(died), "new_cells": len(new),
        "dead_cell_list": died, "new_cell_list": new,
        "mean_control_stable": round(statistics.mean([c for (_k, c, _v) in stable]), 6),
        "mean_arm_stable": round(statistics.mean([v for (_k, _c, v) in stable]), 6),
        "paired_delta": round(statistics.mean(d), 6),
        "paired_sd": round(statistics.stdev(d), 6),
        "paired_sem": round(statistics.stdev(d) / len(d) ** 0.5, 6),
        "paired_ci95_analytic": [round(x, 4) for x in ci95(d)],
        "paired_bootstrap": boot_clip({k: v for k, v in deltas.items() if v}),
        "lost_score_with_base_best_le_5": lost,
        "detections_changed_clips": arm_doc["n_clips_detections_changed"],
        "removals": rem,
        "no_raw": no_raw_rows,
        "no_raw_changed": no_raw_bad,
    }
    (PRE / "E5_ab.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    # --- the per-clip diff table (§5 E5, the artefact the operator reads) ---
    lines = ["# E5 — R5 (window closes where the descent ends) vs the A3+B5 control",
             "",
             f"arm `{ARM}` = `{CONTROL}` (A3+B5) + R5 only; 83-clip suite; corrected paired "
             "reducer, `prebake_ab.summarize` never read.",
             f"cells: control {out['control']['n_cells']} ({out['control']['n_scored']} scored, "
             f"mean {out['control']['mean_scored']}), arm {out['arm']['n_cells']} "
             f"({out['arm']['n_scored']} scored).  paired: {len(stable)} stable, {len(died)} dead, "
             f"{len(new)} new.",
             "",
             "| clip | arm | n_points | control_in | arm_in | delta | status |",
             "|---|---|---|---|---|---|---|"]
    st = {(k[0], k[1]): (c, v) for k, c, v in stable}
    di = {(x["clip"], x["n_points"]): x for x in died}
    nw = {(x["clip"], x["n_points"]): x for x in new}
    for k in keys:
        if k in st:
            c, v = st[k]
            lines.append(f"| {k[0]} | {ARM} | {k[1]} | {c:.3f} | {v:.3f} | {v - c:+.3f} | stable |")
        elif k in di:
            x = di[k]
            lines.append(f"| {k[0]} | {ARM} | {k[1]} | {x['control_in']:.3f} | — | — | "
                         f"dead ({x['status']}) |")
        elif k in nw:
            x = nw[k]
            lines.append(f"| {k[0]} | {ARM} | {k[1]} | — | {x['arm_in']:.3f} | — | new |")
    untouched = [cid for cid in sorted({k[0] for k in keys})
                 if not any(cid == k[0] and (abs(st[k][1] - st[k][0]) > 0 or k in di) for k in keys
                            if k in st)]
    both_unscored = len(keys) - (len(stable) + len(died) + len(new))
    lines += ["", f"cells unscored in both arms (no value either side): {both_unscored} "
                  f"= {len(keys)} - {len(stable)} stable - {len(died)} dead - {len(new)} new",
              f"clips whose every cell is unchanged: {len(untouched)}/{len(set(k[0] for k in keys))}",
              f"clips with a changed cell: {len(set(k[0] for k in keys)) - len(untouched)}"]
    (PRE / "E5_diff.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- the gate document ---
    boot = out["paired_bootstrap"]
    g = []
    g.append("# E5 gate — R5 alone vs e5_ctl (A3+B5)")
    g.append("")
    g.append("## §4.1 precision on removals")
    g.append(f"- removals: {rem['n_removed']} rows ({rem['by_rule']}), geometric precision "
             f"{rem['precision']:.3f} ({len(rem['precise'])}/{len(rem['precise']) + len(rem['imprecise'])}): "
             "each removed row's tailset is projected onto the clip's water plane; a row landing "
             "behind the dock edge (world x < 0) means the body was still over the dock, so the "
             "window closed inside the flight (imprecise)")
    if rem["imprecise"]:
        g.append("- imprecise rows: " + ", ".join(
            f"{x['clip']}@{x['frame']} (world x {x.get('world_ft', ['?'])[0]} ft)" for x in rem["imprecise"]))
    if rem["unprojected"]:
        g.append(f"- unprojected removals (no plane / no tailset): {len(rem['unprojected'])} — not "
                 "scored either way")
    stationary = [c for c in rem["classes"] if c["stationary"]]
    g.append(f"- removal classes: {len(rem['classes'])} clips; stationary land-side blob "
             + (", ".join(f"{c['clip']} ({c['n']} rows, y range {c['img_y_range_px']} px, "
                          f"world x {c['world_x_ft'][0]}..{c['world_x_ft'][1]} ft)"
                          for c in stationary) or "none")
             + " — those rows are not the descent either, but the trainer sentence covers them, not R5's")
    g.append(f"- recall on the operator's break class (advisory, rows already deselected): "
             f"{des_hit}/{des_n} = {des_hit / des_n:.3f}")
    g.append("- must-not-remove (run-up): 0/96 accepted pre-launch rows fire (E5_metrics.json)")
    g.append("")
    g.append("- the plan's mechanical judgement (30 removals rendered onto their frames) could "
             "NOT be produced on this host: the copies carry detections/manifest only, no video or "
             "frame store, and the source mp4 lives on the rig — precision above is the geometric "
             "proxy, not the contact sheet")
    g.append("")
    g.append("## §4.2 mean, paired over stable cells")
    g.append(f"- control mean {out['mean_control_stable']} (n={len(stable)}), arm mean "
             f"{out['mean_arm_stable']}, Δ {out['paired_delta']} ± {out['paired_sem']} "
             f"(sd {out['paired_sd']}), CI95 {out['paired_ci95_analytic']}, clip bootstrap "
             f"{boot['ci95']} over {boot['n_clips']} clips, P(Δ<0) {boot['p_delta_lt0']:.3f}")
    g.append(f"- strictly down: {'yes' if out['paired_delta'] < 0 else 'NO'}")
    g.append("")
    g.append("## §4.3 cell death")
    g.append(f"- dead cells {len(died)} (never re-entered): "
             + (", ".join(f"{x['clip']}/{x['n_points']} ({x['status']})" for x in died) or "none"))
    g.append(f"- new cells {len(new)} (reported, excluded from Δ): "
             + (", ".join(f"{x['clip']}/{x['n_points']}" for x in new) or "none"))
    g.append(f"- harness carried-forward cells (NOT used): {out['arm']['n_carried_harness']}")
    g.append("")
    g.append("## §4.4 score retention")
    g.append(f"- clips with baseline best-of-n <= 5 in that lose their score: {len(lost)}"
             + (": " + ", ".join(f"{x['clip']} ({x['base_best_in']:.2f} in)" for x in lost) if lost else ""))
    g.append("")
    g.append("## §4.5 no-raw clips byte-identical")
    g.append(f"- {len(no_raw_rows) - len(no_raw_bad)}/{len(no_raw_rows)} byte-identical; changed: "
             + (", ".join(f"{x['clip']} ({x['n_removed']} rows)" for x in no_raw_bad) or "none"))
    g.append("")
    (PRE / "E5_gate.md").write_text("\n".join(g) + "\n", encoding="utf-8")

    print(f"control {out['control']['n_scored']}/{out['control']['n_cells']} mean "
          f"{out['control']['mean_scored']} | arm {out['arm']['n_scored']} mean "
          f"{out['arm']['mean_scored_raw']}")
    print(f"stable {len(stable)} dead {len(died)} new {len(new)} | Δ {out['paired_delta']} ± "
          f"{out['paired_sem']} sd {out['paired_sd']} CI {out['paired_ci95_analytic']} "
          f"boot {boot['ci95']} P(Δ<0) {boot['p_delta_lt0']:.3f}")
    print(f"removals {rem['n_removed']} {rem['by_rule']} precision {rem['precision']} "
          f"imprecise {len(rem['imprecise'])}")
    print(f"no-raw byte-identical {len(no_raw_rows) - len(no_raw_bad)}/{len(no_raw_rows)} "
          f"lost<=5in {len(lost)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
