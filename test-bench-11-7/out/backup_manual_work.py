"""Back up the technician's manual work (deselections + ground truth).

Copies, per clip, the files that hold irreversible human decisions:
  * detections.json  — deselected frames (accepted:false + deselected:true)
  * ground_truth.json — hand-placed GT pixel + gt_in + judge
  * manifest.json    — excluded_frames (the deselection bake)

Primary target (off-machine, durable):
  G:/My Drive/School/UVA/AA_ECE_Capstone/ECE_Capstone_Group/Izzy/manual-work-backups/<timestamp>/

If the G: drive (Google Drive for Desktop) is not mounted, it falls back to a LOCAL
copy so the data is still protected immediately:
  <repo>/out/manual-work-backups-local/<timestamp>\

Idempotent by timestamp. Read-only with respect to the repo — never modifies anything
under analyzed-clips. Exit 0 on a full (G:) backup, 1 on local-only fallback.
"""
import os
import shutil
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SRC = os.path.join(REPO, "analyzed-clips")
DRIVE_PARENT = r"G:\My Drive\School\UVA\AA_ECE_Capstone\ECE_Capstone_Group\Izzy"
GDRIVE_ROOT = os.path.join(DRIVE_PARENT, "manual-work-backups")
LOCAL_ROOT = os.path.join(REPO, "out", "manual-work-backups-local")

FILES = ("detections.json", "ground_truth.json", "manifest.json")


def _backup(dst: str) -> tuple[int, int]:
    n_clips = n_files = 0
    for clip in sorted(os.listdir(SRC)):
        cdir = os.path.join(SRC, clip)
        if not os.path.isdir(cdir):
            continue
        copied_any = False
        for f in FILES:
            p = os.path.join(cdir, f)
            if os.path.isfile(p):
                d = os.path.join(dst, clip)
                os.makedirs(d, exist_ok=True)
                shutil.copy2(p, os.path.join(d, f))
                n_files += 1
                copied_any = True
        if copied_any:
            n_clips += 1
    with open(os.path.join(dst, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(
            "# MANUAL-WORK BACKUP — PERMANENT\n\n"
            f"Source: {SRC}\n\n"
            f"{n_clips} clips, {n_files} files, {datetime.now().isoformat()}.\n\n"
            "These files hold the technician's irreversible human decisions:\n"
            "  * detections.json  — deselected detections (accepted:false, deselected:true)\n"
            "  * ground_truth.json — hand-placed ground-truth pixel / gt_in / judge\n"
            "  * manifest.json    — excluded_frames (the deselection bake)\n\n"
            "DO NOT DELETE. Restore by copying a clip's folder back into analyzed-clips/<clip>/.\n"
        )
    return n_clips, n_files


def main() -> int:
    if not os.path.isdir(SRC):
        print(f"FATAL: source missing: {SRC}")
        return 2

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    if os.path.isdir(DRIVE_PARENT):
        dst = os.path.join(GDRIVE_ROOT, ts)
        os.makedirs(dst, exist_ok=True)
        n_clips, n_files = _backup(dst)
        print(f"GDRIVE OK: {n_clips} clips / {n_files} files -> {dst}")
        return 0

    # G: not mounted — protect locally and flag it
    dst = os.path.join(LOCAL_ROOT, ts)
    os.makedirs(dst, exist_ok=True)
    n_clips, n_files = _backup(dst)
    print(f"GDRIVE UNAVAILABLE (not mounted) — local fallback only: "
          f"{n_clips} clips / {n_files} files -> {dst}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
