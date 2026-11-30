"""Orchestrate headless Colab T4 high-recall re-detection for all 116 clips."""
import json
import subprocess
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parent
VID_DIR = Path(r"C:\Users\harri\Videos\Dog-Diving-Videos\11-7")
CLIPS_DIR = REPO / "analyzed-clips"
SESSION = "redetect-all-116"
OUT_TAR = WORK / "redetect_all_out.tar.gz"
RAW_DIR = WORK / "raw"


def run_colab(*args: str) -> None:
    cmd = ["colab", *args]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def build_bundles() -> list[Path]:
    clips = sorted(
        d.name for d in CLIPS_DIR.iterdir()
        if d.is_dir() and "_" in d.name and d.name.rsplit("_", 1)[1] in ("camera0", "camera1")
    )
    todo_items: list[tuple[str, Path]] = []
    for cid in clips:
        ts, cam = cid.rsplit("_", 1)
        side = "right" if cam == "camera0" else "left"
        matches = list(VID_DIR.glob(f"*_{ts}_{side}.mp4"))
        if not matches:
            raise FileNotFoundError(f"Missing video for {cid} in {VID_DIR}")
        todo_items.append((cid, matches[0]))

    clips_json = WORK / "clips_to_run.json"
    clips_json.write_text(json.dumps([c for c, _ in todo_items], indent=2), encoding="utf-8")

    bundles: list[Path] = []
    code_tar = WORK / "code_and_model.tar.gz"
    with tarfile.open(code_tar, "w:gz") as tf:
        tf.add(clips_json, arcname="clips_to_run.json")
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
    for idx in range(0, len(todo_items), chunk_size):
        ctar = WORK / f"clips_all_{idx // chunk_size}.tar.gz"
        with tarfile.open(ctar, "w:gz") as tf:
            for cid, vp in todo_items[idx : idx + chunk_size]:
                tf.add(vp, arcname=f"clips/{cid}.mp4")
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
        run_colab("exec", "-s", SESSION, "--timeout", "300", "-f", str(WORK / "run_redetect_all_colab.py"))
        run_colab("download", "-s", SESSION, "/content/redetect_all_out.tar.gz", str(OUT_TAR))
    finally:
        subprocess.run(["colab", "stop", "-s", SESSION], check=False)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(OUT_TAR, "r:gz") as tf:
        tf.extractall(RAW_DIR)
    print(f"Extracted raw files to {RAW_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
