"""Interactive Guided Audio Dataset Recorder & Fine-Tuner.

Walks you chord-by-chord through all 9 chords (A, Am, Bm, C, D, Dm, E, F, G) + Room Noise,
prompting you on screen to play specific versions:
  - Version 1: Open / Standard position (steady strums)
  - Version 2: Alternate voicing / Barre / Capo / Fingerpicking (optional, press 's' to skip)

Saves WAVs to artifacts/own_audio/<Chord>/ and automatically retrains artifacts/models_audio/audio_clf.joblib.

Usage:
    python scripts/guided_audio_recorder.py
    python scripts/guided_audio_recorder.py --seconds 8 --only C Am G
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
SR = 22050

CHORD_PROMPTS = [
    ("A",  "take1_open", "A Major [x02220] — Open position (steady down/up strums, 4-6x)", False),
    ("A",  "take2_alt",  "A Major [577655] — Alternate (Barre at fret 5, or slow arpeggio)", True),
    ("Am", "take1_open", "A Minor [x02210] — Open position (steady down/up strums, 4-6x)", False),
    ("Am", "take2_alt",  "A Minor [577555] — Alternate (Barre at fret 5, or fingerpicking)", True),
    ("Bm", "take1_open", "B Minor [x24432] — Fret 2 barre (or mini-Bm xx4432)", False),
    ("Bm", "take2_alt",  "B Minor [799777] — Alternate (Fret 7 Em-shape barre, or arpeggio)", True),
    ("C",  "take1_open", "C Major [x32010] — Open position (steady down/up strums, 4-6x)", False),
    ("C",  "take2_alt",  "C Major [x35553] — Alternate (Barre at fret 3, or fingerpicking)", True),
    ("D",  "take1_open", "D Major [xx0232] — Open position (steady down/up strums, 4-6x)", False),
    ("D",  "take2_alt",  "D Major [x57775] — Alternate (Barre at fret 5, or slow arpeggio)", True),
    ("Dm", "take1_open", "D Minor [xx0231] — Open position (steady down/up strums, 4-6x)", False),
    ("Dm", "take2_alt",  "Dm Minor [x57765] — Alternate (Barre at fret 5, or fingerpicking)", True),
    ("E",  "take1_open", "E Major [022100] — Open position (steady down/up strums, 4-6x)", False),
    ("E",  "take2_alt",  "E Major [x79997] — Alternate (Barre at fret 7, or slow arpeggio)", True),
    ("F",  "take1_open", "F Major [133211] — Fret 1 barre (or mini-F xx3211)", False),
    ("F",  "take2_alt",  "F Major — Alternate (Different F voicing / slow arpeggio)", True),
    ("G",  "take1_open", "G Major [320003] — Open position (steady down/up strums, 4-6x)", False),
    ("G",  "take2_alt",  "G Major [355433] — Alternate (Fret 3 barre, or fingerpicking)", True),
    ("Noise", "take1_room", "ROOM NOISE / SILENCE — Do NOT play guitar (just room/mic noise)", False),
    ("Noise", "take2_speech", "BACKGROUND TALKING / CLATTER — Talk normally without playing guitar", True),
]


def record_clip(seconds: float, device=None) -> np.ndarray:
    for i in (3, 2, 1):
        print(f"    Starting in {i}...", flush=True)
        time.sleep(0.75)
    print(f"    >>> RECORDING ({seconds:.0f}s) — PLAY NOW! <<<", flush=True)
    audio = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32", device=device)
    sd.wait()
    pcm = np.clip(audio.ravel(), -1.0, 1.0)
    rms = float(np.sqrt(np.mean(pcm ** 2)))
    print(f"    Captured! (RMS level = {rms:.4f})")
    return pcm


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=8.0, help="Duration per version in seconds (default 8s)")
    ap.add_argument("--only", nargs="+", default=None, help="Record only specific chords, e.g. --only C Am F")
    ap.add_argument("--device", type=int, default=None, help="Audio input device index")
    ap.add_argument("--no-train", action="store_true", help="Skip automatic retraining at the end")
    args = ap.parse_args()

    print("=" * 70)
    print("GUIDED GUITAR AUDIO DATASET RECORDER")
    print("=" * 70)
    print("Tips for maximum accuracy:")
    print("  1. Strum steadily during the 8s window (don't leave long silent gaps).")
    print("  2. Version 1 = normal open chord; Version 2 = barre/capo/arpeggio (optional).")
    print("  3. Press [Enter] to record, [s] to skip a version, or [q] to finish early.\n")

    prompts = CHORD_PROMPTS
    if args.only:
        wanted = set(args.only) | {"Noise"}
        prompts = [p for p in CHORD_PROMPTS if p[0] in wanted]

    recorded = 0
    for idx, (chord, take_name, desc, optional) in enumerate(prompts, 1):
        out_dir = ROOT / "artifacts" / "own_audio" / chord
        out_path = out_dir / f"{take_name}.wav"
        exists_tag = " [ALREADY EXISTS - will overwrite]" if out_path.exists() else ""
        opt_tag = " (OPTIONAL)" if optional else " (RECOMMENDED)"

        print(f"\n[{idx}/{len(prompts)}] {desc}{opt_tag}{exists_tag}")
        ans = input("  Press [Enter] to record, 's' to skip, 'q' to stop & train: ").strip().lower()
        if ans == "q":
            break
        if ans == "s":
            print("  Skipped.")
            continue

        pcm = record_clip(args.seconds, device=args.device)
        # Re-take option if quiet
        if chord != "Noise" and float(np.sqrt(np.mean(pcm ** 2))) < 0.005:
            retry = input("  Warning: Very quiet signal! Retry? (y/N): ").strip().lower()
            if retry == "y":
                pcm = record_clip(args.seconds, device=args.device)

        out_dir.mkdir(parents=True, exist_ok=True)
        wavfile.write(str(out_path), SR, (pcm * 32767.0).astype(np.int16))
        print(f"  Saved -> {out_path.relative_to(ROOT)}")
        recorded += 1

    print(f"\nSession complete! Recorded {recorded} clips.")
    if not args.no_train and recorded > 0:
        print("\nRetraining Audio Classifier on your guitar recordings...")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "train_audio_model.py")], check=True)
        print("\nDone! Run: python scripts/live_multimodal.py")


if __name__ == "__main__":
    main()
