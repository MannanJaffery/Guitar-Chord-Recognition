"""Interactive microphone recorder for capturing your own guitar chord audio takes.

Records 15-second WAV takes (22.05 kHz mono) into artifacts/own_audio/<Chord>/take#.wav.
Also supports recording a 'Noise' take (room background without guitar) to improve rejection.

Usage:
    python scripts/record_audio_chords.py --chord C --take take1 --seconds 15
    python scripts/record_audio_chords.py --list-devices
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
SR = 22050
CHORDS = ["A", "Am", "Bm", "C", "D", "Dm", "E", "F", "G", "Noise"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chord", choices=CHORDS, help="Chord name (or Noise)")
    ap.add_argument("--take", default="take1", help="Take name, e.g. take1, take2")
    ap.add_argument("--seconds", type=float, default=15.0, help="Recording duration in seconds")
    ap.add_argument("--device", type=int, default=None, help="Input audio device index")
    ap.add_argument("--list-devices", action="store_true", help="List available microphones and exit")
    args = ap.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    if not args.chord:
        ap.error("--chord is required unless --list-devices is set")

    out_dir = ROOT / "artifacts" / "own_audio" / args.chord
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.take}.wav"

    print(f"Get ready to play '{args.chord}' for {args.seconds:.0f}s...")
    for i in (3, 2, 1):
        print(f"  {i}...", flush=True)
        time.sleep(0.8)

    print(f"RECORDING '{args.chord}' ({args.take}) NOW...", flush=True)
    audio = sd.rec(int(args.seconds * SR), samplerate=SR, channels=1, dtype="float32", device=args.device)
    sd.wait()
    print("Done recording.")

    pcm = np.clip(audio.ravel(), -1.0, 1.0)
    wavfile.write(str(out_path), SR, (pcm * 32767.0).astype(np.int16))
    rms = float(np.sqrt(np.mean(pcm ** 2)))
    print(f"Saved {out_path} (RMS={rms:.4f})")


if __name__ == "__main__":
    main()
