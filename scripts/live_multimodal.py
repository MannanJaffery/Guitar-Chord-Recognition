"""Multimodal Live Guitar Chord Recognizer (Video + Microphone Audio).

Wraps the untouched visual pipeline (scripts/live_local.py & scripts/live_pipeline.py)
and adds a non-blocking background microphone stream (sounddevice) + Audio Chord Detector.

Window Controls:
  - Click the 'MODE: AUDIO / VIDEO' button (or press 'm') to switch between:
      * VIDEO mode: your normal webcam + fretboard overlay + optional audio fusion
      * AUDIO mode: pure black interface going all-in on microphone with live 12-note chroma bars
  - Click 'strings+frets' button (or press 's') to toggle strings/frets in VIDEO mode
  - Press 'r' to reset smoothing | 'q' or ESC to quit

Usage:
    python scripts/live_multimodal.py
    python scripts/live_multimodal.py --audio-only
"""
import argparse
import collections
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import sounddevice as sd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audio_features import NOTE_NAMES, SR, WIN_SAMPLES, extract_chroma_features, is_guitar_active
from live_local import load_pipeline
from live_pipeline import button_rect, draw_overlay


class AudioChordStream:
    """Non-blocking background microphone ring buffer + chord classifier."""

    def __init__(self, model_dir: Path, device=None, smooth_k: int = 3, min_conf: float = 0.45):
        bundle = joblib.load(model_dir / "audio_clf.joblib")
        self.clf = bundle["model"]
        self.classes = list(self.clf.classes_)
        self.buf = np.zeros(WIN_SAMPLES, dtype=np.float32)
        self.lock = threading.Lock()
        self.hist = collections.deque(maxlen=smooth_k)
        self.min_conf = min_conf
        self.last_chroma = np.zeros(12, dtype=np.float32)
        self.last_rms = 0.0
        self.last_flat = 1.0
        self.active = False
        self.stream = None
        self.device = device

    def _callback(self, indata, frames, time_info, status):
        chunk = indata[:, 0].astype(np.float32)
        n = len(chunk)
        with self.lock:
            if n >= len(self.buf):
                self.buf[:] = chunk[-len(self.buf) :]
            else:
                self.buf = np.roll(self.buf, -n)
                self.buf[-n:] = chunk

    def start(self):
        self.stream = sd.InputStream(
            samplerate=SR, channels=1, dtype="float32", callback=self._callback, device=self.device, blocksize=2048
        )
        self.stream.start()

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def step(self):
        with self.lock:
            y = self.buf.copy()
        feat, chroma, rms, flat = extract_chroma_features(y, SR)
        self.last_chroma = chroma
        self.last_rms = rms
        self.last_flat = flat
        self.active = is_guitar_active(rms, flat)
        if not self.active:
            if len(self.hist) > 0:
                self.hist.clear()
            return None, None, 0.0
        probs = self.clf.predict_proba(feat[None])[0]
        self.hist.append(probs)
        avg = np.mean(self.hist, axis=0)
        top = int(np.argmax(avg))
        label = str(self.classes[top])
        conf = float(avg[top])
        if label == "Noise" or conf < self.min_conf:
            return None, None, 0.0
        return avg, label, conf


def mode_button_rect(img):
    s = max(img.shape[:2]) / 720.0
    return (img.shape[1] - int(212 * s), int(106 * s), img.shape[1] - int(8 * s), int(142 * s))


def draw_mode_button(img, audio_mode: bool):
    s = max(img.shape[:2]) / 720.0
    x0, y0, x1, y1 = mode_button_rect(img)
    col = (200, 120, 0) if audio_mode else (50, 50, 180)
    cv2.rectangle(img, (x0, y0), (x1, y1), col, -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 1)
    label = "MODE: AUDIO -> VIDEO" if audio_mode else "MODE: VIDEO -> AUDIO"
    cv2.putText(img, label, (x0 + int(8 * s), y1 - int(11 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * s, (255, 255, 255), 1, cv2.LINE_AA)


def fuse_predictions(vis_out, aud_probs, aud_classes, audio_weight: float = 0.40):
    """Combines visual and audio probability vectors cleanly when both share classes."""
    vis_probs = vis_out.get("probs")
    vis_valid = vis_probs is not None and not vis_out.get("out_of_pos") and not vis_out.get("unfamiliar")
    if vis_valid and aud_probs is not None:
        v_cls = vis_out["classes"]
        fused = np.zeros(len(v_cls), dtype=np.float32)
        for i, c in enumerate(v_cls):
            p_v = float(vis_probs[i])
            p_a = float(aud_probs[aud_classes.index(c)]) if c in aud_classes else 0.0
            fused[i] = (1.0 - audio_weight) * p_v + audio_weight * p_a
        top = int(np.argmax(fused))
        return fused, v_cls[top], float(fused[top]), "FUSED"
    if vis_valid:
        return vis_probs, vis_out["best"], vis_out["conf"], "VISUAL"
    if aud_probs is not None:
        top = int(np.argmax(aud_probs))
        return aud_probs, aud_classes[top], float(aud_probs[top]), "AUDIO"
    return None, None, 0.0, "NONE"


def render_audio_only_screen(shape_hw, aud_stream, aud_probs, aud_best, aud_conf, fps):
    H, W = shape_hw
    s = max(H, W) / 720.0
    img = np.zeros((H, W, 3), dtype=np.uint8)  # Pure black interface

    cv2.putText(img, "AUDIO MODE (MICROPHONE)", (int(20 * s), int(40 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, (0, 200, 255), 2, cv2.LINE_AA)
    if aud_best is not None:
        cv2.putText(img, f"{aud_best}   {aud_conf * 100:.0f}%", (int(W * 0.30), int(H * 0.40)), cv2.FONT_HERSHEY_SIMPLEX, 2.5 * s, (0, 255, 180), 4, cv2.LINE_AA)
    else:
        cv2.putText(img, "Listening for guitar...", (int(W * 0.22), int(H * 0.40)), cv2.FONT_HERSHEY_SIMPLEX, 1.3 * s, (140, 140, 140), 2, cv2.LINE_AA)

    # Top-3 audio chord bars
    if aud_probs is not None:
        order = np.argsort(-aud_probs)[:3]
        for r, k in enumerate(order):
            y0 = int(H * 0.50) + r * int(28 * s)
            bw = int(220 * s * float(aud_probs[k]))
            cv2.rectangle(img, (int(20 * s), y0), (int(20 * s) + bw, y0 + int(18 * s)), (0, 200, 255) if r == 0 else (90, 90, 90), -1)
            cv2.putText(img, f"{aud_stream.classes[k]} {100 * float(aud_probs[k]):.0f}%", (int(250 * s), y0 + int(15 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (255, 255, 255), 1, cv2.LINE_AA)

    # 12-note Chromagram bar visualizer at bottom
    chroma = aud_stream.last_chroma
    bar_w = max(12, int((W - 60 * s) / 12) - 6)
    base_y = int(H - 35 * s)
    max_h = int(110 * s)
    for i, note in enumerate(NOTE_NAMES):
        x0 = int(30 * s) + i * (bar_w + 6)
        bh = int(max_h * float(np.clip(chroma[i], 0.0, 1.0)))
        cv2.rectangle(img, (x0, base_y - bh), (x0 + bar_w, base_y), (0, 220, 120), -1)
        cv2.putText(img, note, (x0 + 2, base_y + int(20 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.putText(img, f"RMS: {aud_stream.last_rms:.3f} | m/click: Video mode | q: quit", (int(20 * s), int(75 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, (160, 160, 160), 1, cv2.LINE_AA)
    draw_mode_button(img, audio_mode=True)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=str(ROOT / "artifacts" / "models_local"))
    ap.add_argument("--audio-models", default=str(ROOT / "artifacts" / "models_audio"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None)
    ap.add_argument("--proc-width", type=int, default=640)
    ap.add_argument("--audio-weight", type=float, default=0.40)
    ap.add_argument("--audio-only", action="store_true", help="Start directly in black AUDIO mode")
    ap.add_argument("--no-audio", action="store_true", help="Disable microphone stream")
    ap.add_argument("--audio-device", type=int, default=None)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=None)
    a = ap.parse_args()

    pipe, _ = load_pipeline(a.models)
    aud = None
    if not a.no_audio and (Path(a.audio_models) / "audio_clf.joblib").exists():
        aud = AudioChordStream(Path(a.audio_models), device=a.audio_device)
        aud.start()
        print("Microphone audio chord stream started.")
    elif not a.no_audio:
        print(f"Note: {a.audio_models}/audio_clf.joblib not found; running visual only.")

    cap = None
    if not a.audio_only:
        cap = cv2.VideoCapture(a.video) if a.video else (
            cv2.VideoCapture(a.camera, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(a.camera)
        )
        if not a.video:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not cap.isOpened():
            print("Warning: camera not available, falling back to AUDIO mode.")
            a.audio_only = True

    state = {"structure": True, "audio_mode": bool(a.audio_only), "size": (640, 360)}

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            dummy = np.zeros((state["size"][1], state["size"][0], 3), np.uint8)
            mx0, my0, mx1, my1 = mode_button_rect(dummy)
            if mx0 <= x <= mx1 and my0 <= y <= my1:
                state["audio_mode"] = not state["audio_mode"]
                return
            if not state["audio_mode"]:
                x0, y0, x1, y1 = button_rect(dummy)
                if x0 <= x <= x1 and y0 <= y <= y1:
                    state["structure"] = not state["structure"]

    if not a.no_window:
        cv2.namedWindow("chord recognizer")
        cv2.setMouseCallback("chord recognizer", on_click)

    fps, last, n, t0 = 0.0, time.time(), 0, time.time()
    try:
        while True:
            aud_probs, aud_best, aud_conf = aud.step() if aud is not None else (None, None, 0.0)
            if state["audio_mode"] or cap is None:
                img = render_audio_only_screen((state["size"][1], state["size"][0]), aud, aud_probs, aud_best, aud_conf, fps) if aud is not None else np.zeros((360, 640, 3), dtype=np.uint8)
                time.sleep(0.03)
            else:
                ok, bgr = cap.read()
                if not ok:
                    break
                if bgr.shape[1] > a.proc_width:
                    bgr = cv2.resize(bgr, (a.proc_width, int(bgr.shape[0] * a.proc_width / bgr.shape[1])), interpolation=cv2.INTER_AREA)
                state["size"] = (bgr.shape[1], bgr.shape[0])
                out = pipe.step(bgr)
                if aud is not None:
                    f_probs, f_best, f_conf, f_src = fuse_predictions(out, aud_probs, aud.classes, a.audio_weight)
                    if f_probs is not None:
                        out = dict(out, probs=f_probs, best=f_best, answer=f_best if f_conf >= pipe.threshold else None, conf=f_conf)
                img = draw_overlay(bgr.copy(), out, fps, state["structure"], button=not a.no_window)
                if aud is not None:
                    aud_txt = f"Mic: {aud_best} ({aud_conf*100:.0f}%)" if aud_best else "Mic: silent"
                    cv2.putText(img, aud_txt, (10, img.shape[0] - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 180) if aud_best else (140, 140, 140), 1, cv2.LINE_AA)
                    draw_mode_button(img, audio_mode=False)

            n += 1
            now = time.time()
            fps = 0.85 * fps + 0.15 / max(now - last, 1e-3) if n > 1 else 0.0
            last = now

            if not a.no_window:
                cv2.imshow("chord recognizer", img)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                elif k == ord("m") and aud is not None:
                    state["audio_mode"] = not state["audio_mode"]
                elif k == ord("s"):
                    state["structure"] = not state["structure"]
                elif k == ord("r"):
                    pipe.reset()
            if a.max_seconds and time.time() - t0 > a.max_seconds:
                break
    finally:
        if aud is not None:
            aud.stop()
        if cap is not None:
            cap.release()
        if not a.no_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
