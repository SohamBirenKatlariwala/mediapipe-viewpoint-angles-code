"""Paper 2 (plan v0.7): MediaPipe (full) on MoVi round F hardware-synchronised cameras PG1/PG2.

Uses each file's container fps for timestamps (PG cameras are 30 Hz hardware cameras; logged per file).
Existing outputs are skipped. Writes results/paper2/movi_videos.csv.
Usage: python src/paper2/run_movi.py 2
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "movi" / "raw"
MODEL = ROOT / "models" / "pose_landmarker_full.task"
OUT = ROOT / "results" / "paper2" / "mediapipe_movi" / "full"
LOG = ROOT / "results" / "paper2" / "run_movi.log"
workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2

rows = []
for v in sorted(RAW.glob("F_PG[12]_Subject_*_L.avi")):
    c = cv2.VideoCapture(str(v))
    rows.append(dict(file=v.name, path=str(v), fps=c.get(cv2.CAP_PROP_FPS), frames=int(c.get(cv2.CAP_PROP_FRAME_COUNT)),
                     width=int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))))
    c.release()
tab = pd.DataFrame(rows)
(ROOT / "results" / "paper2").mkdir(parents=True, exist_ok=True)
tab.to_csv(ROOT / "results" / "paper2" / "movi_videos.csv", index=False)


def job(r):
    out = OUT / (Path(r.file).stem + ".npz")
    if out.exists():
        return f"skip {r.file}"
    t = time.time()
    p = subprocess.run([sys.executable, str(ROOT / "src" / "extract_mediapipe.py"), r.path, str(MODEL), str(out),
                        "--fps", f"{r.fps:.6f}"], capture_output=True, text=True)
    ok = [l for l in p.stdout.splitlines() if "detection rate" in l]
    msg = f"{r.file} fps={r.fps:.3f} " + (ok[0].split(": ", 1)[1] if ok else f"FAILED {p.stderr[-300:]}") + f" [{time.time() - t:.0f}s]"
    with open(LOG, "a") as f:
        f.write(msg + "\n")
    return msg


if __name__ == "__main__":
    print(tab[["file", "fps", "frames", "width", "height"]].to_string(index=False), flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for i, m in enumerate(ex.map(job, tab.itertuples()), 1):
            print(f"[{i}/{len(tab)}] {m}", flush=True)
