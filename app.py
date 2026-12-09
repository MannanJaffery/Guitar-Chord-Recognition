"""Streamlit Web App for Live Multimodal Guitar Chord Recognition (Video + Audio).

Supports:
  1. Live Real-Time Stream (streamlit-webrtc):
       - Continuous browser webcam + microphone streaming
       - Live mode switcher: Video+Audio Fusion | Video Only | Audio Only (Black Mic Screen)
  2. Snapshot / File Upload Fallback:
       - Camera snapshot, Photo upload, MP4 video upload, Browser mic clip, WAV upload

Local run:
    streamlit run app.py
"""
import collections
import io
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

import av
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from scipy.io import wavfile
from streamlit_webrtc import WebRtcMode, get_twilio_ice_servers, webrtc_streamer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

from audio_features import NOTE_NAMES, SR, WIN_SAMPLES, extract_chroma_features, is_guitar_active
from geometry_features import HandFinder, NeckFinder
from live_pipeline import Pipeline, draw_overlay

st.set_page_config(page_title="Guitar Chord Recognition", page_icon="🎸", layout="wide")


def _resolve_model_dirs():
    local_vis = ROOT / "artifacts" / "models_local"
    local_aud = ROOT / "artifacts" / "models_audio"
    deploy_dir = ROOT / "deploy_models"
    vis_dir = local_vis if (local_vis / "neck_v2.pt").exists() else deploy_dir
    aud_dir = local_aud if (local_aud / "audio_clf.joblib").exists() else deploy_dir
    return vis_dir, aud_dir


@st.cache_resource
def load_models():
    vis_dir, aud_dir = _resolve_model_dirs()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    neck = NeckFinder(vis_dir / "neck_v2.pt", dev)
    hand = HandFinder(vis_dir / "hand_landmarker.task")
    vis_meta = json.loads((vis_dir / "chord_meta.json").read_text(encoding="utf-8"))
    vis_bundle = joblib.load(vis_dir / "chord_clf.joblib")

    aud_bundle, aud_meta = None, None
    if (aud_dir / "audio_clf.joblib").exists():
        aud_bundle = joblib.load(aud_dir / "audio_clf.joblib")
        aud_meta = json.loads((aud_dir / "audio_meta.json").read_text(encoding="utf-8"))

    return neck, hand, vis_bundle, vis_meta, aud_bundle, aud_meta


def make_visual_pipeline(neck, hand, vis_bundle, vis_meta, threshold=0.0):
    return Pipeline(
        neck,
        hand,
        vis_bundle["model"],
        vis_meta["columns"],
        smooth_k=vis_meta.get("smooth_k", 5),
        threshold=threshold,
        novelty=vis_bundle.get("novelty"),
    )


def fuse_vis_aud(vis_out, aud_probs, aud_classes, audio_weight=0.40):
    vis_probs = vis_out.get("probs") if vis_out else None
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


class LiveProcessor:
    """Thread-safe processor for streamlit-webrtc live video + live microphone audio."""

    def __init__(self, pipe, aud_bundle):
        self.pipe = pipe
        self.aud_clf = aud_bundle["model"] if aud_bundle else None
        self.aud_classes = list(self.aud_clf.classes_) if self.aud_clf else []
        self.lock = threading.Lock()

        # Live settings (updated dynamically from Streamlit UI)
        self.mode = "Video + Audio (Fusion)"
        self.show_structure = True
        self.audio_weight = 0.40
        self.aud_min_conf = 0.25

        # Audio state
        self.resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
        self.buf = np.zeros(WIN_SAMPLES, dtype=np.float32)
        self.hist = collections.deque(maxlen=3)
        self.aud_probs = None
        self.aud_best = None
        self.aud_conf = 0.0
        self.last_chroma = np.zeros(12, dtype=np.float32)
        self.last_rms = 0.0
        self.last_aud_eval = 0.0
        self.aud_frames = 0
        self.last_aud_err = None
        self.last_vis_eval = 0.0
        self.last_vis_out = None

    @staticmethod
    def _make_silent(frame: av.AudioFrame) -> av.AudioFrame:
        silent = av.AudioFrame(format=frame.format.name, layout=frame.layout.name, samples=frame.samples)
        silent.sample_rate = frame.sample_rate
        silent.pts = frame.pts
        silent.time_base = frame.time_base
        for p in silent.planes:
            p.update(bytes(p.buffer_size))
        return silent

    def _ingest_audio_frames(self, frames: list) -> list:
        if self.aud_clf is None:
            return frames
        chunks = []
        out_frames = []
        for frame in frames:
            try:
                resampled = self.resampler.resample(frame)
                if resampled:
                    for r in resampled:
                        chunks.append(r.to_ndarray().ravel())
            except Exception as exc:
                with self.lock:
                    self.last_aud_err = str(exc)[:60]
            out_frames.append(self._make_silent(frame))

        if not chunks:
            return out_frames

        arr = np.concatenate(chunks).astype(np.float32)
        y_copy = None
        with self.lock:
            self.aud_frames += len(frames)
            n = len(arr)
            if n >= len(self.buf):
                self.buf[:] = arr[-len(self.buf) :]
            else:
                self.buf = np.roll(self.buf, -n)
                self.buf[-n:] = arr
            now = time.time()
            if (now - self.last_aud_eval) >= 0.12:
                self.last_aud_eval = now
                y_copy = self.buf.copy()

        if y_copy is not None:
            try:
                feat, chroma, rms, flat = extract_chroma_features(y_copy, SR)
                active = is_guitar_active(rms, flat, rms_thr=0.002, flat_thr=0.60)
                with self.lock:
                    self.last_chroma = chroma
                    self.last_rms = rms
                    self.last_aud_err = None
                    if not active:
                        self.hist.clear()
                        self.aud_probs, self.aud_best, self.aud_conf = None, None, 0.0
                    else:
                        pr = self.aud_clf.predict_proba(feat[None])[0]
                        self.hist.append(pr)
                        avg = np.mean(self.hist, axis=0)
                        top = int(np.argmax(avg))
                        conf = float(avg[top])
                        lbl = str(self.aud_classes[top])
                        if lbl == "Noise" or conf < self.aud_min_conf:
                            self.aud_probs, self.aud_best, self.aud_conf = None, None, 0.0
                        else:
                            self.aud_probs, self.aud_best, self.aud_conf = avg, lbl, conf
            except Exception as exc:
                with self.lock:
                    self.last_aud_err = str(exc)[:60]
        return out_frames

    def audio_callback(self, frame: av.AudioFrame) -> av.AudioFrame:
        return self._ingest_audio_frames([frame])[0]

    async def queued_audio_callback(self, frames: list[av.AudioFrame]) -> list[av.AudioFrame]:
        return self._ingest_audio_frames(frames)

    def _render_black_audio(self, H: int, W: int):
        s = max(H, W) / 720.0
        img = np.zeros((H, W, 3), dtype=np.uint8)
        with self.lock:
            a_probs, a_best, a_conf = self.aud_probs, self.aud_best, self.aud_conf
            chroma, rms = self.last_chroma.copy(), self.last_rms
            aud_frames, aud_err = self.aud_frames, self.last_aud_err

        cv2.putText(img, "AUDIO MODE (LIVE MICROPHONE)", (int(20 * s), int(42 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, (0, 200, 255), 2, cv2.LINE_AA)
        if a_best:
            cv2.putText(img, f"{a_best}   {a_conf*100:.0f}%", (int(W * 0.28), int(H * 0.42)), cv2.FONT_HERSHEY_SIMPLEX, 2.4 * s, (0, 255, 180), 4, cv2.LINE_AA)
        else:
            cv2.putText(img, "Listening for guitar...", (int(W * 0.20), int(H * 0.42)), cv2.FONT_HERSHEY_SIMPLEX, 1.2 * s, (140, 140, 140), 2, cv2.LINE_AA)

        if a_probs is not None:
            order = np.argsort(-a_probs)[:3]
            for r, k in enumerate(order):
                y0 = int(H * 0.52) + r * int(28 * s)
                bw = int(220 * s * float(a_probs[k]))
                cv2.rectangle(img, (int(20 * s), y0), (int(20 * s) + bw, y0 + int(18 * s)), (0, 200, 255) if r == 0 else (90, 90, 90), -1)
                cv2.putText(img, f"{self.aud_classes[k]} {100 * float(a_probs[k]):.0f}%", (int(250 * s), y0 + int(15 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (255, 255, 255), 1, cv2.LINE_AA)

        bar_w = max(12, int((W - 60 * s) / 12) - 6)
        base_y = int(H - 35 * s)
        max_h = int(110 * s)
        for i, note in enumerate(NOTE_NAMES):
            x0 = int(30 * s) + i * (bar_w + 6)
            bh = int(max_h * float(np.clip(chroma[i], 0.0, 1.0)))
            cv2.rectangle(img, (x0, base_y - bh), (x0 + bar_w, base_y), (0, 220, 120), -1)
            cv2.putText(img, note, (x0 + 2, base_y + int(20 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, (200, 200, 200), 1, cv2.LINE_AA)

        status_txt = f"RMS: {rms:.4f} | Frames: {aud_frames}" + (f" | Err: {aud_err}" if aud_err else "")
        cv2.putText(img, status_txt, (int(20 * s), int(75 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, (160, 160, 160), 1, cv2.LINE_AA)
        return img

    def video_callback(self, frame: av.VideoFrame) -> av.VideoFrame:
        bgr = frame.to_ndarray(format="bgr24")
        if bgr.shape[1] > 640:
            bgr = cv2.resize(bgr, (640, int(bgr.shape[0] * 640 / bgr.shape[1])), interpolation=cv2.INTER_AREA)
        H, W = bgr.shape[:2]

        with self.lock:
            mode = self.mode
            show_struct = self.show_structure
            a_weight = self.audio_weight
            a_probs, a_best, a_conf = self.aud_probs, self.aud_best, self.aud_conf
            rms, aud_frames, aud_err = self.last_rms, self.aud_frames, self.last_aud_err

        if mode == "Audio Only (Black Mic Screen)":
            img = self._render_black_audio(H, W)
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        now = time.time()
        if self.last_vis_out is None or (now - self.last_vis_eval) >= 0.12:
            self.last_vis_eval = now
            self.last_vis_out = self.pipe.step(bgr)
        out = dict(self.last_vis_out)
        if mode == "Video + Audio (Fusion)" and self.aud_clf is not None:
            f_probs, f_best, f_conf, _ = fuse_vis_aud(out, a_probs, self.aud_classes, audio_weight=a_weight)
            if f_probs is not None:
                out = dict(out, probs=f_probs, best=f_best, answer=f_best if f_conf >= self.pipe.threshold else None, conf=f_conf)

        img = draw_overlay(bgr.copy(), out, structure=show_struct)
        if mode == "Video + Audio (Fusion)":
            if aud_err:
                aud_txt = f"Mic Err: {aud_err}"
            elif a_best:
                aud_txt = f"Mic: {a_best} ({a_conf*100:.0f}%) | RMS {rms:.3f}"
            else:
                aud_txt = f"Mic: silent (RMS {rms:.4f} | F:{aud_frames})"
            cv2.putText(img, aud_txt, (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 180) if a_best else (160, 160, 160), 1, cv2.LINE_AA)
        return av.VideoFrame.from_ndarray(img, format="bgr24")


def analyze_audio_bytes(wav_bytes: bytes, aud_bundle):
    sr, data = wavfile.read(io.BytesIO(wav_bytes))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32) / float(np.iinfo(data.dtype).max)
    else:
        data = data.astype(np.float32)

    if sr != SR and len(data) > 0:
        n_new = int(round(len(data) * SR / sr))
        data = np.interp(np.linspace(0, len(data) - 1, n_new), np.arange(len(data)), data).astype(np.float32)

    clf = aud_bundle["model"]
    classes = list(clf.classes_)
    hop = int(0.25 * SR)
    wins = [np.pad(data, (0, max(0, WIN_SAMPLES - len(data))))] if len(data) < WIN_SAMPLES else [
        data[i : i + WIN_SAMPLES] for i in range(0, len(data) - WIN_SAMPLES + 1, hop)
    ]

    probs_list, chromas, rms_list, flat_list = [], [], [], []
    for w in wins:
        feat, chroma, rms, flat = extract_chroma_features(w, SR)
        rms_list.append(rms)
        flat_list.append(flat)
        chromas.append(chroma)
        if is_guitar_active(rms, flat):
            probs_list.append(clf.predict_proba(feat[None])[0])

    mean_chroma = np.mean(chromas, axis=0) if chromas else np.zeros(12, dtype=np.float32)
    max_rms = float(max(rms_list)) if rms_list else 0.0
    min_flat = float(min(flat_list)) if flat_list else 1.0

    if not probs_list:
        return None, None, 0.0, mean_chroma, max_rms, min_flat, classes

    avg_probs = np.mean(probs_list, axis=0)
    top = int(np.argmax(avg_probs))
    return avg_probs, str(classes[top]), float(avg_probs[top]), mean_chroma, max_rms, min_flat, classes


def _get_ice_servers():
    """Build WebRTC ICE servers, preferring authenticated TURN from st.secrets."""
    stun = [
        {
            "urls": [
                "stun:stun.l.google.com:19302",
                "stun:stun1.l.google.com:19302",
                "stun:stun.cloudflare.com:3478",
            ]
        }
    ]
    try:
        if "twilio" in st.secrets:
            tw = st.secrets["twilio"]
            twilio_servers = get_twilio_ice_servers(str(tw["account_sid"]), str(tw["auth_token"]))
            return stun + list(twilio_servers), True
        if "turn" in st.secrets:
            t = st.secrets["turn"]
            urls = list(t["urls"]) if isinstance(t["urls"], (list, tuple)) else [str(t["urls"])]
            return stun + [{"urls": urls, "username": str(t["username"]), "credential": str(t["credential"])}], True
    except Exception:
        pass
    return stun, False


def main():
    st.title("🎸 Multimodal Guitar Chord Recognition")
    st.caption("Geometry-First Vision (NeckNet + MediaPipe + Tab RF) & Harmonic Audio Chromagram (GuitarSet + Custom)")

    neck, hand, vis_bundle, vis_meta, aud_bundle, aud_meta = load_models()

    with st.sidebar:
        st.header("Settings")
        show_structure = st.checkbox("Show strings & numbered frets", value=True)
        vis_thr = st.slider("Visual 'Not Sure' threshold", 0.0, 0.8, 0.0, 0.05)
        aud_min_conf = st.slider("Audio Confidence threshold", 0.1, 0.8, 0.25, 0.05)
        aud_weight = st.slider("Audio Fusion Weight", 0.0, 1.0, 0.40, 0.05)
        st.divider()
        st.markdown(f"**Chords ({len(vis_meta['classes'])}):** `{', '.join(vis_meta['classes'])}`")
        if aud_meta:
            st.markdown(f"**Audio Model:** `{aud_meta['model']}` ({aud_meta.get('total_windows', 0):,} windows)")

    tab_live, tab_upload = st.tabs(["🎥 Live Real-Time Stream (Webcam + Mic)", "📁 Snapshot & File Upload"])

    with tab_live:
        live_mode = st.radio(
            "Select Live Mode",
            ["Video + Audio (Fusion)", "Video Only", "Audio Only (Black Mic Screen)"],
            horizontal=True,
        )
        if "live_proc" not in st.session_state:
            st.session_state["live_proc"] = LiveProcessor(
                make_visual_pipeline(neck, hand, vis_bundle, vis_meta, threshold=vis_thr),
                aud_bundle,
            )
        proc = st.session_state["live_proc"]
        with proc.lock:
            proc.mode = live_mode
            proc.show_structure = show_structure
            proc.audio_weight = aud_weight
            proc.aud_min_conf = aud_min_conf
            proc.pipe.threshold = vis_thr

        ice_servers, has_custom_turn = _get_ice_servers()
        if not has_custom_turn:
            st.warning(
                "No TURN relay configured in Streamlit Secrets. Live WebRTC works on `localhost`, "
                "but on Streamlit Cloud (behind cloud NAT/firewalls) you either need free Metered/Twilio TURN credentials "
                "in **Manage app -> Settings -> Secrets** (`[turn]` or `[twilio]`), or you can use the "
                "**Snapshot & File Upload** tab (works 100% over HTTPS without WebRTC)."
            )

        webrtc_streamer(
            key="guitar-chord-live",
            mode=WebRtcMode.SENDRECV,
            video_frame_callback=proc.video_callback,
            queued_audio_frames_callback=proc.queued_audio_callback,
            audio_html_attrs={"autoPlay": True, "muted": True},
            media_stream_constraints={
                "video": {
                    "width": {"ideal": 640},
                    "height": {"ideal": 480},
                    "frameRate": {"ideal": 15, "max": 20},
                },
                "audio": True,
            },
            async_processing=True,
            rtc_configuration={"iceServers": ice_servers},
        )

        if live_mode == "Audio Only (Black Mic Screen)" and aud_bundle is not None:
            st.divider()
            st.caption("Cloud Backup (HTTPS — no WebRTC required): record a quick strum below if WebRTC mic frames stay at 0.")
            quick_mic = st.audio_input("Record guitar strum", key="live_tab_quick_mic")
            if quick_mic is not None:
                _, q_best, q_conf, q_chroma, q_rms, _, q_cls = analyze_audio_bytes(quick_mic.getvalue(), aud_bundle)
                if q_best:
                    st.success(f"Detected Chord: **{q_best}** ({q_conf * 100:.0f}%) — RMS `{q_rms:.4f}`")
                else:
                    st.info(f"Silence or non-guitar noise detected (RMS `{q_rms:.4f}`).")
                st.bar_chart(pd.DataFrame({"Energy": q_chroma}, index=NOTE_NAMES))

    with tab_upload:
        vis_out = None
        aud_res = None
        col_v, col_a = st.columns(2)

        with col_v:
            st.subheader("Visual Input")
            v_src = st.radio("Source", ["Camera Snapshot", "Upload Photo", "Upload Video (.mp4)"], horizontal=True)
            bgr = None
            if v_src == "Camera Snapshot":
                cam_file = st.camera_input("Take a photo holding a chord")
                if cam_file is not None:
                    bgr = cv2.imdecode(np.frombuffer(cam_file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            elif v_src == "Upload Photo":
                img_file = st.file_uploader("Upload a guitar photo", type=["jpg", "jpeg", "png"])
                if img_file is not None:
                    bgr = cv2.imdecode(np.frombuffer(img_file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            else:
                vid_file = st.file_uploader("Upload a guitar video (.mp4)", type=["mp4", "mov", "avi"])
                if vid_file is not None:
                    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
                        tf.write(vid_file.getvalue())
                        tpath = tf.name
                    cap = cv2.VideoCapture(tpath)
                    pipe = make_visual_pipeline(neck, hand, vis_bundle, vis_meta, threshold=vis_thr)
                    preds, best_img, idx = [], None, 0
                    with st.spinner("Processing video frames..."):
                        while True:
                            ok, frame = cap.read()
                            if not ok:
                                break
                            if idx % 3 == 0:
                                if frame.shape[1] > 640:
                                    frame = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
                                out = pipe.step(frame)
                                if out["answer"]:
                                    preds.append(out["answer"])
                                if best_img is None or out["answer"]:
                                    best_img = draw_overlay(frame.copy(), out, structure=show_structure)
                                    vis_out = out
                            idx += 1
                    cap.release()
                    if best_img is not None:
                        st.image(cv2.cvtColor(best_img, cv2.COLOR_BGR2RGB), use_container_width=True)
                    if preds:
                        vc = pd.Series(preds).value_counts()
                        st.success(f"Dominant Chord: **{vc.index[0]}** ({vc.iloc[0]}/{len(preds)} frames)")

            if bgr is not None:
                if bgr.shape[1] > 800:
                    bgr = cv2.resize(bgr, (800, int(bgr.shape[0] * 800 / bgr.shape[1])))
                pipe = make_visual_pipeline(neck, hand, vis_bundle, vis_meta, threshold=vis_thr)
                vis_out = pipe.step(bgr)
                st.image(cv2.cvtColor(draw_overlay(bgr.copy(), vis_out, structure=show_structure), cv2.COLOR_BGR2RGB), use_container_width=True)
                if vis_out["out_of_pos"]:
                    st.warning(f"Out of open position (fret ~{vis_out['fret']:.1f})")
                elif vis_out["unfamiliar"]:
                    st.warning("Unfamiliar hand shape — no chord")
                elif vis_out["answer"]:
                    st.success(f"Visual Chord: **{vis_out['answer']}** ({vis_out['conf']*100:.1f}%)")
                else:
                    st.info("No hand / neck detected or uncertain")
                if vis_out["tips"]:
                    finger_names = ["Index", "Middle", "Ring", "Little"]
                    tab_df = pd.DataFrame([
                        {"Finger": finger_names[i], "String": t["string"], "Fret": t["slot"]}
                        for i, t in enumerate(vis_out["tips"])
                    ])
                    st.dataframe(tab_df, hide_index=True, use_container_width=True)

        with col_a:
            if aud_bundle is not None:
                st.subheader("Audio Input")
                a_src = st.radio("Source", ["Record Mic Clip", "Upload WAV"], horizontal=True)
                wav_bytes = None
                if a_src == "Record Mic Clip":
                    mic_audio = st.audio_input("Strum a chord (2-5s)")
                    if mic_audio is not None:
                        wav_bytes = mic_audio.getvalue()
                else:
                    wav_file = st.file_uploader("Upload .wav", type=["wav"])
                    if wav_file is not None:
                        wav_bytes = wav_file.getvalue()

                if wav_bytes is not None:
                    aud_res = analyze_audio_bytes(wav_bytes, aud_bundle)
                    a_probs, a_best, a_conf, chroma, max_rms, min_flat, a_classes = aud_res
                    if a_best:
                        st.success(f"Audio Chord: **{a_best}** ({a_conf*100:.1f}%)")
                    else:
                        st.warning(f"Silent/noise (RMS={max_rms:.4f}, Flatness={min_flat:.2f})")
                    if a_probs is not None:
                        prob_df = pd.DataFrame({"Chord": a_classes, "Probability": a_probs}).sort_values("Probability", ascending=False).head(5)
                        st.dataframe(prob_df, hide_index=True, use_container_width=True)
                    st.bar_chart(pd.DataFrame({"Energy": chroma}, index=NOTE_NAMES))

        if vis_out is not None or aud_res is not None:
            st.divider()
            st.subheader("3. Multimodal Fusion Result")
            a_probs = aud_res[0] if aud_res is not None else None
            a_classes = aud_res[6] if aud_res is not None else []
            _, f_best, f_conf, f_src = fuse_vis_aud(vis_out, a_probs, a_classes, audio_weight=aud_weight)
            if f_best:
                st.metric(f"Final Predicted Chord ({f_src})", f_best, f"{f_conf*100:.1f}% confidence")
            else:
                st.info("Provide a guitar photo/video or audio strum above to see the fused prediction.")


if __name__ == "__main__":
    main()
