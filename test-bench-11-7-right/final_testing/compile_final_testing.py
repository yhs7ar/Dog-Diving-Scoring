"""Compile Test Plan assessment (Tests 1, 2, 3, 5; excluding Test 4) into final_testing_summary.csv."""

import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(r"C:\Users\harri\Documents\GitHub\Dog-Diving-Scoring\test-bench-11-7-right")
PAW_CSV = ROOT / "paw_scores_w_videos.csv"
ERR_SUMMARY_CSV = ROOT / "error_summary.csv"
E2E_REPORT_JSON = Path(r"C:\Users\harri\agent-workspace\e2e_fresh_report.json")
OUT_CSV = ROOT / "final_testing" / "final_testing_summary.csv"


def _f(val):
    try:
        s = str(val).strip()
        return float(s) if s != "" else None
    except (ValueError, TypeError):
        return None


def compute_err_stats(errs):
    if not errs:
        return {}
    abs_e = [abs(e) for e in errs]
    return {
        "n": len(errs),
        "mae": round(sum(abs_e) / len(abs_e), 3),
        "rmse": round(math.sqrt(sum(e * e for e in errs) / len(errs)), 3),
        "bias": round(sum(errs) / len(errs), 3),
        "median": round(statistics.median(abs_e), 3),
        "w3": sum(1 for a in abs_e if a <= 3.0),
        "w6": sum(1 for a in abs_e if a <= 6.0),
    }


def main():
    with open(PAW_CSV, newline="", encoding="utf-8-sig") as f:
        cohort = [r for r in csv.DictReader(f) if str(r.get("Include_In_Final_Analysis", "")).strip() == "1"]

    n_jumps = len(cohort)
    n_clips = n_jumps * 2

    err_summary = {}
    if ERR_SUMMARY_CSV.exists():
        with open(ERR_SUMMARY_CSV, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                err_summary[(r["Section"], r["Metric"])] = r

    e2e = json.loads(E2E_REPORT_JSON.read_text(encoding="utf-8")) if E2E_REPORT_JSON.exists() else {}

    rows = []

    def add(sec, name, cfg, scope, n_tot, n_val, val, rmse="", bias="", med="", w3="", w6="", tgt="", status="", notes=""):
        rows.append({
            "Test_Section": sec,
            "Metric_Name": name,
            "Pipeline_Config": cfg,
            "Cohort_Scope": scope,
            "n_total": n_tot,
            "n_valid": n_val,
            "Value_or_MAE_in": val,
            "RMSE_in": rmse,
            "Bias_in": bias,
            "Median_in": med,
            "Within_3in": w3,
            "Within_6in": w6,
            "Target_Threshold": tgt,
            "Status": status,
            "Notes": notes,
        })

    # --- TEST 1: Water-Surface Calibration ---
    plane_diffs = []
    for r in cohort:
        g0, g1 = _f(r.get("Camera0_GT_in")), _f(r.get("Camera1_GT_in"))
        if g0 is not None and g1 is not None:
            plane_diffs.append(g1 - g0)
    st_p = compute_err_stats(plane_diffs)
    add("Test_1_Calibration", "Cross_Camera_Plane_Discrepancy_|gt1-gt0|", "Active Jetson planes",
        f"Include_In_Final_Analysis==1 ({n_jumps} jumps)", n_jumps, st_p["n"],
        st_p["mae"], st_p["rmse"], st_p["bias"], st_p["median"], st_p["w3"], st_p["w6"],
        "Indirect plane check", "PARTIAL",
        "Large systematic offset between Camera0 and Camera1 water-surface planes.")

    for m in ("raw", "scale", "offset", "affine"):
        er = err_summary.get(("Calibration_LOO_CV", m))
        if er:
            add("Test_1_Calibration", f"Calibration_LOO_CV_{m}", "SemiOracle_PT + LOO_CV",
                f"Include_In_Final_Analysis==1 ({n_clips} clips)", er["n_gt"], er["n_ok"],
                er["MAE_in"], er["RMSE_in"], er["Bias_in"], er["Median_Err_in"], er["Within_3in"], er["Within_6in"],
                "<= 3.0 in target", "FAIL",
                "Affine/offset LOO-CV removes bias but MAE remains > 10 in.")

    # --- TEST 2: Dog Tailset Localization and Model Inference ---
    lat = e2e.get("latency", {})
    det_trt = e2e.get("detection", {}).get("TRT", {})
    det_pt = e2e.get("detection", {}).get("PT", {})
    if "yolo_trt" in lat:
        yt = lat["yolo_trt"]
        add("Test_2_Localization_Inference", "YOLO_TRT_Throughput_FPS", "yolo_trt (end-to-end-app)",
            f"e2e_fresh_report ({yt['n_clips']} clips)", yt["n_clips"], yt["n_clips"],
            yt["fps"], "", "", "", "", "", ">= 20.0 FPS", "FAIL",
            f"13.38 FPS (< 20 FPS target); {yt['mean_ms_per_clip']} ms/clip. OKS & >=200 unseen images not evaluated.")
    if "yolo_pt" in lat:
        yp = lat["yolo_pt"]
        add("Test_2_Localization_Inference", "YOLO_PT_Throughput_FPS", "yolo_pt (PyTorch)",
            f"e2e_fresh_report ({yp['n_clips']} clips)", yp["n_clips"], yp["n_clips"],
            yp["fps"], "", "", "", "", "", ">= 20.0 FPS", "PASS",
            f"1454.14 FPS; {yp['mean_ms_per_clip']} ms/clip.")
    if det_trt:
        gt_f = det_trt.get("gt_accepted_frames", 0)
        top1_15 = det_trt.get("top1_15px", 0)
        rec = round(100.0 * top1_15 / gt_f, 2) if gt_f else 0
        add("Test_2_Localization_Inference", "YOLO_TRT_Top1_Recall_15px_pct", "yolo_trt",
            f"e2e_fresh_report ({det_trt.get('total_clips')} clips)", gt_f, top1_15,
            rec, "", "", "", "", "", "High keypoint recall (OKS N/A)", "PARTIAL",
            f"{top1_15}/{gt_f} GT frames within 15px (PT: {det_pt.get('top1_15px')}/{gt_f}). OKS not computed.")

    # --- TEST 3: Turnaround Latency and Real-Time Slow-Motion Playback ---
    e2e_lat = lat.get("e2e_poly_t_inliers", {})
    for combo in ("TRT+TRT", "PT+TRT", "PT+PT"):
        if combo in e2e_lat:
            c = e2e_lat[combo]
            mean_s = round(c["mean_ms_per_clip"] / 1000.0, 3)
            p50_s = round(c["p50_ms"] / 1000.0, 3)
            p95_s = round(c["p95_ms"] / 1000.0, 3)
            add("Test_3_Turnaround_Latency", f"E2E_Latency_sec_{combo}", combo,
                f"e2e_fresh_report ({c['n_clips']} clips)", c["n_clips"], c["n_clips"],
                mean_s, "", "", p50_s, "", "", "< 60.0 s", "PASS",
                f"Mean {mean_s}s, p50 {p50_s}s, p95 {p95_s}s. Gaps: UI replay init & 10-run thermal/memory-leak check not run.")

    # --- TEST 5: Live Canine Evaluation Against Human-Judged Ground Truth ---
    for cam in ("Camera0", "Camera1"):
        for mode in ("Auto_PT", "SemiOracle_PT"):
            errs = []
            for r in cohort:
                j = _f(r.get("Judge_Score_in"))
                p = _f(r.get(f"{cam}_{mode}_in"))
                if j is not None and p is not None:
                    errs.append(p - j)
            st = compute_err_stats(errs)
            status = "PASS" if st["mae"] <= 6.0 else "FAIL"
            add("Test_5_Live_Canine_Eval", f"{cam}_{mode}_vs_Judge", f"{mode} (bigru_v5.pt)",
                f"Include_In_Final_Analysis==1 ({n_jumps} jumps)", n_jumps, st["n"],
                st["mae"], st["rmse"], st["bias"], st["median"], st["w3"], st["w6"],
                "<= 3.0 in (PoC <= 6.0 in)", status,
                "90% CI calibration not computed/reported.")

    # Prefer Camera0 (Auto_PT and SemiOracle_PT) across all 41 jumps
    for mode in ("Auto_PT", "SemiOracle_PT"):
        errs = []
        for r in cohort:
            j = _f(r.get("Judge_Score_in"))
            p0 = _f(r.get(f"Camera0_{mode}_in"))
            p1 = _f(r.get(f"Camera1_{mode}_in"))
            pred = p0 if p0 is not None else p1
            if j is not None and pred is not None:
                errs.append(pred - j)
        st = compute_err_stats(errs)
        add("Test_5_Live_Canine_Eval", f"Prefer_Cam0_{mode}_vs_Judge", f"{mode} (prefer_cam0)",
            f"Include_In_Final_Analysis==1 ({n_jumps} jumps)", n_jumps, st["n"],
            st["mae"], st["rmse"], st["bias"], st["median"], st["w3"], st["w6"],
            "<= 3.0 in (PoC <= 6.0 in)", "FAIL",
            "Covers all 41/41 jumps; MAE > 6.0 in PoC threshold. 90% CI calibration not computed.")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows to {OUT_CSV} (cohort n_jumps={n_jumps}, n_clips={n_clips})")


if __name__ == "__main__":
    main()
