"""Generate markdown report and print per-clip breakdown from results.json."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
d = json.loads((OUT / "results.json").read_text(encoding="utf-8"))

lines = [
    "# Closed-Loop Fallback Re-Detection Experiment (`thin_chain` clips)",
    "",
    f"- Baseline: `analyzed-clips/results/2026-11-27T20-00-32.json` (`pipeline_v2`, `traj_1_2`, `flight_run_drop`, `n_points=20`, `takeoff_prior=True`, `output_calibration='scale'`, `single_view_flags=True`)",
    f"- `thin_chain` (`n < 6`) clips identified: **{len(d['thin_chain_clips'])}** (3 cached in Drive `redetect_staging/out`, 28 re-detected on Colab Tesla T4 at `box_conf=0.03`, `kp_conf=0.30`, `imgsz=1280`)",
    "",
    "## Suite Comparison (`M1` & `jump`)",
    "",
    "| Arm | M1 `n_ok` | M1 `vs_gt` mean | M1 `vs_gt` median | M1 `<= 5 in` | jump `n_ok` | jump `vs_gt0` mean | jump `vs_gt0` median |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]

for arm, v in d["summaries"].items():
    m1, j = v["M1"], v["jump"]
    lines.append(
        f"| `{arm}` | {m1['n_ok']}/{m1['n_total']} | {m1['mean']} | {m1['median']} | "
        f"{m1['le_5_in']} ({m1['le_5_pct']}%) | {j['n_ok']}/{j['n_jumps']} | "
        f"{j['vs_gt0_mean']} | {j['vs_gt0_median']} |"
    )

for arm in ("conf003_shipped_a3b5", "conf005_shipped_a3b5", "conf003_full_ab"):
    lines.extend([
        "",
        f"## Per-Clip Breakdown (`{arm}` — recovered or `>= 6` raw detections)",
        "",
        "| Clip | Raw `acc` | Rej | After | Status | Fail | Dist (in) | GT (in) | Error (in) | Judge (in) |",
        "|---|---:|---:|---:|---|---|---:|---:|---:|---:|",
    ])
    for r in d["per_clip"][arm]:
        if r["status"] == "ok" or r["raw_acc"] >= 6 or "190832" in r["clip_id"]:
            lines.append(
                f"| `{r['clip_id']}` | {r['raw_acc']} | {r['rejected']} | {r['after_desel']} | "
                f"{r['status']} | {r['failure_code'] or '-'} | {r['distance_in'] or '-'} | "
                f"{r['gt_in'] or '-'} | {r['score_error_in'] or '-'} | {r['judge_in'] or '-'} |"
            )

report = "\n".join(lines) + "\n"
(OUT / "report.md").write_text(report, encoding="utf-8")
print(report)
