"""Guided Webcam Video Recorder for Weak/Low-Take Chords (A, Am, Bm, D, E).

Opens your webcam with a live preview so you can position your guitar neck + hand,
waits for you to press SPACE (or 'r') when ready, records a 15s take into
artifacts/own_videos/<Chord>/take#.mp4 + extracts frames, and automatically
re-extracts features & retrains the 9-chord visual classifier.

Usage:
    python scripts/guided_video_recorder.py
    python scripts/guided_video_recorder.py --chords A Am E --seconds 15
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_TARGETS = [
    ("A",  "A Major [x02220] — Keep neck & fretting hand clearly in frame"),
    ("Am", "A Minor [x02210] — Keep neck & fretting hand clearly in frame"),
    ("Bm", "B Minor [x24432] — Fret 2 barre, keep all fingers visible"),
    ("D",  "D Major [xx0232] — Keep neck & fretting hand clearly in frame"),
    ("E",  "E Major [022100] — Keep neck & fretting hand clearly in frame"),
]


def next_take_name(chord_dir: Path) -> str:
    existing = sorted(chord_dir.glob("take*.mp4"))
    nums = []
    for p in existing:
        s = p.stem.replace("take", "")
        if s.isdigit():
            nums.append(int(s))
    n = max(nums, default=0) + 1
    return f"take{n}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chords", nargs="+", default=None, help="Specific chords to record (default: A Am Bm D E)")
    ap.add_argument("--seconds", type=float, default=15.0, help="Recording duration per take (default 15s)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-train", action="store_true", help="Skip automatic retraining at the end")
    args = ap.parse_args()

    targets = DEFAULT_TARGETS
    if args.chords:
        desc_map = dict(DEFAULT_TARGETS)
        targets = [(c, desc_map.get(c, f"Chord {c} — Hold clearly in frame")) for c in args.chords]

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}")

    recorded = 0
    cv2.namedWindow("guided video recorder")
    try:
        for idx, (chord, desc) in enumerate(targets, 1):
            cdir = ROOT / "artifacts" / "own_videos" / chord
            fdir = cdir / "frames"
            cdir.mkdir(parents=True, exist_ok=True)
            fdir.mkdir(parents=True, exist_ok=True)
            take = next_take_name(cdir)

            # Preview / Pause loop until user presses SPACE/Enter or 's' (skip) or 'q' (quit)
            action = None
            while action is None:
                ok, bgr = cap.read()
                if not ok:
                    continue
                vis = bgr.copy()
                cv2.rectangle(vis, (0, 0), (vis.shape[1], 85), (0, 0, 0), -1)
                cv2.putText(vis, f"[{idx}/{len(targets)}] NEXT: {chord} ({take}) - {desc}", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(vis, "PAUSED: Form chord, then press SPACE to record | 's' skip | 'q' quit & train", (15, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (200, 200, 200), 1, cv2.LINE_AA)
                cv2.imshow("guided video recorder", vis)
                k = cv2.waitKey(15) & 0xFF
                if k in (ord(" "), 13, ord("r")):
                    action = "rec"
                elif k == ord("s"):
                    action = "skip"
                elif k in (ord("q"), 27):
                    action = "quit"

            if action == "quit":
                break
            if action == "skip":
                print(f"Skipped {chord}")
                continue

            # Record take#.mp4 and extract frames every 0.5s
            vid_path = cdir / f"{take}.mp4"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 17.0, (1280, 720))
            t0 = time.time()
            last_save = -1.0
            saved_f = 0
            while True:
                elapsed = time.time() - t0
                if elapsed >= args.seconds:
                    break
                ok, bgr = cap.read()
                if not ok:
                    continue
                if bgr.shape[1] != 1280 or bgr.shape[0] != 720:
                    bgr = cv2.resize(bgr, (1280, 720))
                writer.write(bgr)
                if elapsed - last_save >= 0.5:
                    fid = f"{chord}_{take}_{saved_f:03d}"
                    cv2.imwrite(str(fdir / f"{fid}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    last_save = elapsed
                    saved_f += 1

                vis = bgr.copy()
                cv2.rectangle(vis, (0, 0), (vis.shape[1], 70), (0, 0, 140), -1)
                cv2.putText(vis, f"RECORDING {chord} ({take}): {args.seconds - elapsed:.1f}s left | Slightly vary angle/tilt", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow("guided video recorder", vis)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break

            writer.release()
            recorded += 1
            print(f"Saved {vid_path} ({saved_f} frames extracted)")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"\nRecorded {recorded} new video takes.")
    if not args.no_train and recorded > 0:
        print("Re-extracting features & retraining 9-chord visual classifier...")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "train_chord_model.py"), "--refresh"], check=True)
        print("Done! Test live with: python scripts/live_multimodal.py")


if __name__ == "__main__":
    main()
