"""Orchestrate headless Colab T4 re-detection for the 22 missing clips with guaranteed teardown."""
import json
import subprocess
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parent
SESSION = "fallback-redetect-all"
OUT_TAR = WORK / "redetect_out.tar.gz"
RAW_DIR = WORK / "raw"


def run_colab(*args: str) -> None:
    cmd = ["colab", "--auth", "oauth2", *args]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def build_bundles() -> list[Path]:
    todo_info = json.loads((WORK / "missing_raw_clips.json").read_text(encoding="utf-8"))
    gdrive_clips = Path(r"G:\My Drive\School\UVA\AA_ECE_Capstone\ECE_Capstone_Group\Izzy\redetect_staging\clips")
    valid_todo = []
    for item in todo_info:
        if not item.get("video_path"):
            cid = item["clip_id"]
            cand = gdrive_clips / f"{cid}.mp4"
            if not cand.exists():
                cand = gdrive_clips / f"live_jump_19691231_{cid}.mp4"
            if not cand.exists():
                print(f"WARNING: Missing video for {cid} in {gdrive_clips}, skipping", flush=True)
                continue
            item["video_path"] = str(cand)
        valid_todo.append(item)
    todo_info = valid_todo

    todo_ids = [x["clip_id"] for x in todo_info]
    clips_json = WORK / "clips_to_run.json"
    clips_json.write_text(json.dumps(todo_ids, indent=2), encoding="utf-8")

    bundles: list[Path] = []
    code_tar = WORK / "code_and_model.tar.gz"
    with tarfile.open(code_tar, "w:gz") as tf:
        tf.add(clips_json, arcname="clips_to_run.json")
        tf.add(REPO / "out" / "fallback_redetect" / "run_redetect_colab.py", arcname="run_redetect_colab.py")
        model = REPO / "models" / "yolo26s-pose_dogs_inflated_clahe_720p.pt"
        tf.add(model, arcname=f"models/{model.name}")
        for pkg in ("dog_diving", "third_party"):
            src = REPO / "src" / pkg
            for p in src.rglob("*"):
                if "__pycache__" in p.parts or p.suffix == ".pyc":
                    continue
                tf.add(p, arcname=f"src/{pkg}/{p.relative_to(src).as_posix()}")
    bundles.append(code_tar)
    print(f"Built {code_tar.name} ({code_tar.stat().st_size / 1e6:.1f} MB)", flush=True)

    chunk_size = 7
    for idx in range(0, len(todo_info), chunk_size):
        ctar = WORK / f"clips_{idx // chunk_size}.tar.gz"
        with tarfile.open(ctar, "w:gz") as tf:
            for item in todo_info[idx : idx + chunk_size]:
                tf.add(item["video_path"], arcname=f"clips/{item['clip_id']}.mp4")
        bundles.append(ctar)
        print(f"Built {ctar.name} ({ctar.stat().st_size / 1e6:.1f} MB)", flush=True)
    return bundles


def main() -> int:
    bundles = build_bundles()
    run_colab("new", "-s", SESSION, "--gpu", "T4")
    try:
        for b in bundles:
            run_colab("upload", "-s", SESSION, str(b), f"/content/{b.name}")
        run_colab("install", "-s", SESSION, "ultralytics")
        run_colab("exec", "-s", SESSION, "-f", str(REPO / "out" / "fallback_redetect" / "run_redetect_colab.py"))
        run_colab("download", "-s", SESSION, "/content/redetect_out.tar.gz", str(OUT_TAR))
    finally:
        subprocess.run(["colab", "--auth", "oauth2", "stop", "-s", SESSION], check=False)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(OUT_TAR, "r:gz") as tf:
        tf.extractall(RAW_DIR)
    print(f"Extracted raw files to {RAW_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
