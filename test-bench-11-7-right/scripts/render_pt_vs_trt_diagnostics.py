"""Render annotated PNG diagnostic frames for PT vs TRT on the 10-clip comparison set."""
from __future__ import annotations

import argparse
import copy
import sys
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TB_SRC = ROOT / "src"
E2E_ROOT = ROOT.parent / "end-to-end-app"
E2E_SRC = E2E_ROOT / "src"

if str(TB_SRC) not in sys.path:
    sys.path.insert(0, str(TB_SRC))

from dog_diving import annotate as ann_mod  # noqa: E402
from dog_diving import trajectory as traj_mod  # noqa: E402
from test_bench import manifest as man_mod  # noqa: E402
from test_bench import suite as suite_mod  # noqa: E402
from test_bench.deselection import features as _tb_feat  # noqa: E402
from test_bench import fallback_redetect as _tb_fb  # noqa: E402

_desel_pkg = types.ModuleType("dog_diving.deselection")
_desel_pkg.__path__ = [str(E2E_SRC / "dog_diving" / "deselection")]
sys.modules["dog_diving.deselection"] = _desel_pkg
sys.modules["dog_diving.deselection.features"] = _tb_feat
sys.modules["dog_diving.fallback_redetect"] = _tb_fb

from dog_diving.deselection.ml_bigru import BiGRUClassifier as _BiGRU, SequenceDeselector as _SeqDesel, load_deselector as _load_desel  # noqa: E402
_BiGRU.load = classmethod(lambda cls, p: _load_desel(p)[0])
_SeqDesel.predict_proba = lambda self, X: self.predict_clip_probs(X)
from dog_diving.deselection.v4_deselect import deselect_v4  # noqa: E402

CLIPS_10 = [
    "190321_camera0", "190321_camera1", "190347_camera1",
    "190401_camera0", "190401_camera1", "190453_camera0",
    "190453_camera1", "190623_camera0", "190623_camera1", "190746_camera0",
]


def find_video(clips_dir: Path, cid: str) -> Path | None:
    ts, cam = cid.split("_", 1)
    suffix = "_right.mp4" if cam == "camera0" else "_left.mp4"
    matches = sorted(clips_dir.glob(f"*{ts}*{suffix}"))
    return matches[0] if matches else None


def read_frame(video_path: Path, frame_idx: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idx = max(0, min(frame_idx, max(0, total - 1)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def draw_diamond(img: np.ndarray, pt: tuple[int, int], color: tuple[int, int, int], size: int = 8) -> None:
    x, y = pt
    pts = np.array([[x, y - size], [x + size, y], [x, y + size], [x - size, y]], dtype=np.int32)
    cv2.polylines(img, [pts], True, color, 2, cv2.LINE_AA)


def render_source(source: str, det_root: Path, out_dir: Path, bigru_path: Path, cfg: dict[str, Any], videos_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    clips_meta_dir = ROOT / "analyzed-clips"
    prepared, records_by_clip, raw_by_clip = [], {}, {}

    for cid in CLIPS_10:
        cdir = clips_meta_dir / cid
        man = man_mod.read_manifest(cdir)
        det_path = det_root / cid / "detections_v4.json"
        if not det_path.is_file():
            print(f"[{source}] Missing {det_path}")
            continue
        recs = copy.deepcopy(man_mod.read_json(det_path))
        w, h = int(man["meta"]["width"]), int(man["meta"]["height"])
        deselect_v4(recs, frame_size=(w, h), bigru_path=bigru_path)
        records_by_clip[cid] = recs
        raw_by_clip[cid] = man
        plane = man_mod.clip_plane(man)
        if plane is None:
            cam_prefix = "camera0_" if "camera0" in cid else "camera1_"
            matches = sorted((ROOT / "planes").glob(f"{cam_prefix}*.pool.json"))
            plane = man_mod.read_json(matches[0]) if matches else None
        gt = man_mod.read_json(cdir / "ground_truth.json") if (cdir / "ground_truth.json").is_file() else {"gt_in": None}
        prepared.append({"clip_id": cid, "points": traj_mod.assemble(recs), "plane_doc": plane, "gt": gt, "frame_size": [w, h]})

    methods = [dict(m) for m in cfg["methods"]]
    for m in methods:
        if m.get("method") == "traj_v2":
            m["method"] = "traj_1_2"
    res = suite_mod.run_suite(
        prepared, methods,
        triangulate_y=bool(cfg.get("triangulate_y", False)),
        output_calibration=str(cfg.get("output_calibration", "scale")),
        single_view_flags=bool(cfg.get("single_view_flags", True)),
        records_by_clip=records_by_clip,
    )

    for row in res["rows"]:
        cid = row["clip_id"]
        run0 = row["runs"][0]
        recs = records_by_clip[cid]
        acc_recs = [r for r in recs if r.get("accepted") and r.get("nose")]
        des_recs = [r for r in recs if not r.get("accepted") and r.get("nose")]
        acc_pts = [(int(r["nose"][0]), int(r["nose"][1])) for r in acc_recs]
        des_pts = [(int(r["nose"][0]), int(r["nose"][1])) for r in des_recs]
        mid_rec = acc_recs[len(acc_recs) // 2] if acc_recs else (recs[len(recs) // 2] if recs else {})
        mid_frame = int(mid_rec.get("frame", len(recs) // 2))
        vpath = find_video(videos_dir, cid)
        img = read_frame(vpath, mid_frame) if vpath else None
        if img is None:
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
        plane = next((p["plane_doc"] for p in prepared if p["clip_id"] == cid), None)
        if plane is not None:
            img = ann_mod.draw_pool_surface(img, plane, labels=False)

        for u, v in des_pts:
            cv2.drawMarker(img, (u, v), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 2, cv2.LINE_AA)
        for u, v in acc_pts:
            cv2.circle(img, (u, v), 5, (0, 255, 0), -1, cv2.LINE_AA)

        fit = run0.get("fit") or {}
        pts_2d = fit.get("curve_2d") or fit.get("points_2d") or []
        if len(pts_2d) >= 2:
            arr = np.array([[int(p[0]), int(p[1])] for p in pts_2d], dtype=np.int32)
            cv2.polylines(img, [arr], False, (0, 255, 255), 2, cv2.LINE_AA)
        entry_2d = (run0.get("score") or {}).get("entry_2d")
        if entry_2d and len(entry_2d) == 2:
            ep = (int(entry_2d[0]), int(entry_2d[1]))
            draw_diamond(img, ep, (255, 0, 255), 8)
            cv2.putText(img, "EST", (ep[0] + 10, ep[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2, cv2.LINE_AA)

        gt_in = row["gt"].get("gt_in")
        err_in = run0.get("score_error_in")
        status = run0.get("status") or (run0.get("score") or {}).get("status") or "fail"
        gt_str = f"gt={gt_in:.2f} in" if gt_in is not None else "gt=N/A"
        err_str = f"err={err_in:.2f} in" if err_in is not None else f"status={status}"
        header = f"{cid} [{source.upper()}] | {gt_str} | {err_str} | acc={len(acc_pts)} des={len(des_pts)}"
        cv2.putText(img, header, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / f"{cid}_annotated.png"), img)
        print(f"[{source}] {header}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "pt_vs_trt_10clips")
    ap.add_argument("--videos-dir", type=Path, default=E2E_ROOT / "data" / "clips")
    args = ap.parse_args()
    cfg = man_mod.read_json(E2E_ROOT / "configs" / "pipeline_v4.json")
    bigru = E2E_ROOT / "models" / "bigru_v4.pt"
    render_source("pt", ROOT / "data" / "clips_pytorch", args.out_dir / "pt", bigru, cfg, args.videos_dir)
    render_source("trt", ROOT / "data" / "clips_tensorrt", args.out_dir / "trt", bigru, cfg, args.videos_dir)


if __name__ == "__main__":
    main()
