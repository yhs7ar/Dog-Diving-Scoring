"""Stage the <20-detection clip set + model + dog_diving code onto Google Drive
(G:) so the Colab re-detect can read them from /content/drive/MyDrive.

Idempotent: skips a file whose destination size already matches. Renames each
video to clips/<clip_id>.mp4 so the Colab runner need not re-resolve aliases.

Run from repo root:
  ../test-bench/.venv/Scripts/python.exe out/stage_redetect.py
"""
from __future__ import annotations
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
from test_bench import manifest as M  # noqa: E402

STAGE = Path(r"G:/My Drive/School/UVA/AA_ECE_Capstone/ECE_Capstone_Group/Izzy/redetect_staging")
ROOT = REPO / "analyzed-clips"
CFG = REPO / "out" / "suite_traj_1_2.json"
MAX_DET = 20  # "less than 20 detections"


def copy(src: Path, dst: Path) -> str:
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        return "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return "copy"


def main():
    for sub in ("clips", "models", "src", "out"):
        (STAGE / sub).mkdir(parents=True, exist_ok=True)

    cfg = json.load(open(CFG))
    ids = cfg["clips"]
    todo, sizes = [], 0
    for cid in ids:
        recs = M.read_json(ROOT / cid / "detections.json")
        if sum(1 for r in recs if r.get("tailset")) >= MAX_DET:
            continue
        man = M.read_manifest(ROOT / cid)
        vp = M.clip_video_path(man, ROOT / cid)
        if not vp or not vp.is_file():
            print(f"WARN missing video {cid}")
            continue
        st = copy(vp, STAGE / "clips" / f"{cid}.mp4")
        sizes += vp.stat().st_size
        todo.append(cid)
        if st == "copy":
            pass
    print(f"clips staged: {len(todo)}  total {sizes/1e6:.1f} MB")

    model = REPO / "models" / "yolo26s-pose_dogs_inflated_clahe_720p.pt"
    print("model:", copy(model, STAGE / "models" / model.name))

    for pkg in ("dog_diving", "third_party"):
        src = REPO / "src" / pkg
        dst = STAGE / "src" / pkg
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        print("src:", pkg, "->", dst)

    # also copy the runner next to the data
    runner_src = Path(__file__).resolve().parent / "run_redetect.py"
    if runner_src.is_file():
        shutil.copy2(runner_src, STAGE / "run_redetect.py")
        print("runner copied")

    (STAGE / "clips_to_run.json").write_text(json.dumps(todo, indent=0))
    print("wrote clips_to_run.json:", len(todo), "clips")
    print("STAGE =", STAGE)


if __name__ == "__main__":
    main()
