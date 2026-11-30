import json
from pathlib import Path
from test_bench.fallback_redetect import run_closed_loop_suite

baseline_rows = json.loads(
    Path("analyzed-clips/results/2026-11-27T20-00-32.json").read_text(encoding="utf-8")
)["rows"]

for bc in (0.05, 0.03):
    res = run_closed_loop_suite(
        Path("analyzed-clips"),
        baseline_rows,
        Path("out/fallback_redetect/raw"),
        box_conf=bc,
    )
    print(f"=== box_conf={bc} ===")
    print("  recovered_ids:", len(res.get("recovered_ids", [])), res.get("recovered_ids", []))
    print("  M1:", res.get("M1"))
    print("  jump:", res.get("jump"))
    for r in res.get("rows", []):
        if r.get("clip_id") == "190832_camera0":
            print("  190832_camera0:", {k: r.get(k) for k in ("m1_in", "vs_gt_in", "jump_in", "vs_gt0_in", "n_points", "status")})
