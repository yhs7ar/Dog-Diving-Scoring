#!/usr/bin/env python
"""D1 — (A) signature study: what the technician removes, and whether an (A) rule can say it.

Reads the feature CSVs written by ``out/prebake_features.py`` (read-only; nothing under
``analyzed-clips/`` is opened for writing) and produces

* ``out/prebake_manual_signature.csv`` — one row per manual deselection: every feature, the
  clip's camera tag, and which (A) rules fire on it (§6 D1);
* ``out/prebake/signature.json`` — the per-rule precision/recall table, the per-camera split and
  the leave-one-clip-out spread;
* ``out/prebake/signature.md`` — the same table rendered for the progress log.

Gate (§6 D1): a rule ships only if its **precision on the accepted class is ≥ 99%** and it fires
on **≥ 10** manual deselections.  A rule that only fires on one camera is camera-conditional and
ships off (§10.3).  Rules that miss the bar are recorded as measured-rejected, not retuned.

Usage::

    python out/prebake_signature.py                  # measure, write artifacts, print the gate
    python out/prebake_signature.py --check          # measure only; exit 1 if any rule fails
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from test_bench.deselection import rules as R  # noqa: E402

FEATURES = REPO / "out" / "prebake" / "features"
OUT = REPO / "out"
SIG_CSV = OUT / "prebake_manual_signature.csv"
SIG_JSON = OUT / "prebake" / "signature.json"
SIG_MD = OUT / "prebake" / "signature.md"

PRECISION_MIN = 0.99
MIN_MANUAL_FIRES = 10


def load_rows() -> list[dict]:
    """Every feature row across the 83 clip CSVs, in file order."""
    rows: list[dict] = []
    for p in sorted(FEATURES.glob("*.csv")):
        with open(p, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                r["_clip_file"] = p.name
                rows.append(r)
    return rows


def classify(row: dict) -> str:
    """``accepted`` / ``manual`` / ``raw`` — the three classes the study measures on."""
    if str(row.get("source")) == "raw":
        return "raw"
    return "manual" if str(row.get("deselected")).lower() == "true" else "accepted"


def measure(rows: list[dict]) -> dict:
    """Per-rule firing counts, precision, recall and the per-camera split."""
    cls = [classify(r) for r in rows]
    n = Counter(cls)
    fired: dict[str, list[int]] = {rid: [] for rid in R.A_RULES}
    detail: dict[str, list[dict]] = defaultdict(list)
    for i, row in enumerate(rows):
        for d in R.a_decisions(row):
            fired[d.rule].append(i)
            detail[d.rule].append({"clip": row["clip"], "frame": int(float(row["frame"])),
                                   "camera": row.get("camera") or "", "class": cls[i],
                                   "feature": d.feature})

    # leave-one-clip-out: accepted false-positive rate recomputed with one clip removed
    per_clip_acc = Counter(r["clip"] for r, c in zip(rows, cls) if c == "accepted")
    table: dict[str, dict] = {}
    for rid, idx in fired.items():
        c = Counter(cls[i] for i in idx)
        cams = Counter((rows[i].get("camera") or "") for i in idx if cls[i] != "accepted")
        fp_clip = Counter(rows[i]["clip"] for i in idx if cls[i] == "accepted")
        n_acc = sum(per_clip_acc.values())
        loco = []
        if n_acc > len(per_clip_acc) - 1:            # at least two clips with accepted rows
            for clip, k in per_clip_acc.items():
                denom = n_acc - k
                if denom <= 0:
                    continue
                loco.append(round(1.0 - (c["accepted"] - fp_clip.get(clip, 0)) / denom, 6))
        total = sum(c.values())
        prec_acc = None if total == 0 else 1.0 - c["accepted"] / total
        table[rid] = {
            "fires_total": total,
            "fires_accepted": c["accepted"],
            "fires_manual": c["manual"],
            "fires_raw": c["raw"],
            "precision_on_accepted": None if prec_acc is None else round(prec_acc, 6),
            "fp_rate_on_accepted": round(c["accepted"] / n_acc, 6) if n_acc else None,
            "recall_on_manual": round(c["manual"] / n["manual"], 4) if n["manual"] else None,
            "cameras_fired": dict(cams),
            "camera_conditional": len([k for k, v in cams.items() if v > 0]) == 1,
            "clips_with_fp": len(fp_clip),
            "loco_precision_min": None if not loco else round(min(loco), 6),
            "loco_precision_max": None if not loco else round(max(loco), 6),
            "loco_spread": None if not loco else round(max(loco) - min(loco), 6),
            "gate_precision": prec_acc is not None and prec_acc >= PRECISION_MIN,
            "gate_fires": c["manual"] >= MIN_MANUAL_FIRES,
            "ships": (prec_acc is not None and prec_acc >= PRECISION_MIN
                      and c["manual"] >= MIN_MANUAL_FIRES
                      and len([k for k, v in cams.items() if v > 0]) != 1),
        }
    return {"n_rows": len(rows), "n_classes": dict(n), "rules": table, "detail": detail}


def write_signature_csv(rows: list[dict]) -> int:
    """One row per manual deselection: all features, camera, firing rule ids."""
    keep = [r for r in rows if classify(r) == "manual"]
    fields = list(rows[0].keys()) if rows else []
    fields = [f for f in fields if f != "_clip_file"] + ["a_rules", "n_a_rules"]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(SIG_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in keep:
            ids = [d.rule for d in R.a_decisions(r)]
            w.writerow({**{k: v for k, v in r.items() if k != "_clip_file"},
                        "a_rules": "|".join(ids), "n_a_rules": len(ids)})
    return len(keep)


def render_md(res: dict) -> str:
    n = res["n_classes"]
    lines = [
        "# D1 — (A) signature study",
        "",
        f"Rows: **{res['n_rows']}** — accepted {n.get('accepted', 0)}, manual deselections "
        f"{n.get('manual', 0)}, raw-only {n.get('raw', 0)}. Gate: precision on accepted "
        f"≥ {PRECISION_MIN:.0%} **and** ≥ {MIN_MANUAL_FIRES} manual firings.",
        "",
        "| rule | fires | on accepted | on manual | on raw-only | precision(acc) | FP rate(acc) | "
        "recall(manual) | cameras | LOCO precision range | ships |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rid, t in res["rules"].items():
        loco = ("—" if t["loco_precision_min"] is None
                else f"{t['loco_precision_min']:.4f}–{t['loco_precision_max']:.4f}")
        cams = ", ".join(f"{k or '?'}:{v}" for k, v in sorted(t["cameras_fired"].items())) or "—"
        prec = "—" if t["precision_on_accepted"] is None else f"{t['precision_on_accepted']:.4f}"
        lines.append(f"| {rid} | {t['fires_total']} | {t['fires_accepted']} | {t['fires_manual']} | "
                     f"{t['fires_raw']} | {prec} | {t['fp_rate_on_accepted']} | "
                     f"{t['recall_on_manual']} | {cams} | {loco} | "
                     f"{'YES' if t['ships'] else 'no'} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="measure only; exit 1 if a rule fails")
    args = ap.parse_args(argv)

    rows = load_rows()
    if not rows:
        print(f"no feature rows under {FEATURES} — run out/prebake_features.py first")
        return 2
    res = measure(rows)
    n = res["n_classes"]
    print(f"rows {res['n_rows']}  accepted {n.get('accepted', 0)}  manual {n.get('manual', 0)}  "
          f"raw-only {n.get('raw', 0)}")
    hdr = f"{'rule':4} {'fires':>6} {'acc':>5} {'man':>5} {'raw':>5} {'prec_acc':>9} " \
          f"{'fp_rate':>8} {'rec_man':>8} {'cams':>12} {'loco_range':>20} ships"
    print(hdr)
    for rid, t in res["rules"].items():
        loco = ("-" if t["loco_precision_min"] is None
                else f"{t['loco_precision_min']:.4f}-{t['loco_precision_max']:.4f}")
        cams = ",".join(sorted(t["cameras_fired"])) or "-"
        prec = "-" if t["precision_on_accepted"] is None else f"{t['precision_on_accepted']:.4f}"
        print(f"{rid:4} {t['fires_total']:6} {t['fires_accepted']:5} {t['fires_manual']:5} "
              f"{t['fires_raw']:5} {prec:>9} {t['fp_rate_on_accepted']:>8} "
              f"{t['recall_on_manual']:>8} {cams:>12} {loco:>20} "
              f"{'YES' if t['ships'] else 'no'}")

    if not args.check:
        n_sig = write_signature_csv(rows)
        res_out = {k: v for k, v in res.items() if k != "detail"}
        res_out["gate"] = {"precision_min": PRECISION_MIN, "min_manual_fires": MIN_MANUAL_FIRES}
        res_out["signature_rows"] = n_sig
        SIG_JSON.parent.mkdir(parents=True, exist_ok=True)
        SIG_JSON.write_text(json.dumps(res_out, indent=1), encoding="utf-8")
        SIG_MD.write_text(render_md(res), encoding="utf-8")
        print(f"signature rows {n_sig} -> {SIG_CSV}")
        print(f"table -> {SIG_JSON} , {SIG_MD}")
    failed = [rid for rid, t in res["rules"].items() if not t["ships"]]
    print("gate:", "PASS" if not failed else f"FAIL ({', '.join(failed)} measured-rejected)")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
