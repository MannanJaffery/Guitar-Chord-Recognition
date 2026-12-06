"""Streamlit Web App for Multimodal Guitar Chord Recognition (Visual + Audio).

Supports:
  - Visual Mode: Webcam snapshot (st.camera_input), image upload, or MP4 video upload
  - Audio Mode: Live browser microphone recording (st.audio_input) or WAV upload with 12-note Chromagram
  - Multimodal Fusion Mode: Combines Visual Tab + Audio Chromagram probabilities

Local run:
    streamlit run app.py
"""
import io
import json
import sys
import tempfile
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from scipy.io import wavfile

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

    # Slice into 0.75s active windows and average active predictions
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
        return fused, v_cls[top], float(fused[top]), "FUSED (Visual + Audio)"
    if vis_valid:
        return vis_probs, vis_out["best"], vis_out["conf"], "VISUAL ONLY"
    if aud_probs is not None:
        top = int(np.argmax(aud_probs))
        return aud_probs, aud_classes[top], float(aud_probs[top]), "AUDIO ONLY"
    return None, None, 0.0, "NO DETECTION"


def main():
    st.title("🎸 Multimodal Guitar Chord Recognition")
    st.caption("Geometry-First Vision (NeckNet + MediaPipe + Tab RF) & Harmonic Audio Chromagram (GuitarSet + Custom)")

    neck, hand, vis_bundle, vis_meta, aud_bundle, aud_meta = load_models()

    with st.sidebar:
        st.header("Settings")
        mode = st.radio("Mode", ["Multimodal (Video + Audio)", "Visual Only", "Audio Only (Microphone)"])
        show_structure = st.checkbox("Show strings & numbered frets", value=True)
        vis_thr = st.slider("Visual 'Not Sure' threshold", 0.0, 0.8, 0.0, 0.05)
        aud_weight = st.slider("Audio Fusion Weight", 0.0, 1.0, 0.40, 0.05)
        st.divider()
        st.markdown(f"**Chords ({len(vis_meta['classes'])}):** `{', '.join(vis_meta['classes'])}`")
        if aud_meta:
            st.markdown(f"**Audio Model:** `{aud_meta['model']}` ({aud_meta.get('total_windows', 0):,} windows)")

    vis_out = None
    aud_res = None

    # ---------------- VISUAL SECTION ----------------
    if mode in ("Multimodal (Video + Audio)", "Visual Only"):
        st.subheader("1. Visual Fretboard & Hand Recognition")
        v_src = st.radio("Visual Input", ["Camera Snapshot", "Upload Photo", "Upload Video (.mp4)"], horizontal=True)
        bgr = None

        if v_src == "Camera Snapshot":
            cam_file = st.camera_input("Take a photo holding a chord")
            if cam_file is not None:
                arr = np.frombuffer(cam_file.getvalue(), np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        elif v_src == "Upload Photo":
            img_file = st.file_uploader("Upload a guitar photo", type=["jpg", "jpeg", "png"])
            if img_file is not None:
                arr = np.frombuffer(img_file.getvalue(), np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        else:
            vid_file = st.file_uploader("Upload a guitar video (.mp4)", type=["mp4", "mov", "avi"])
            if vid_file is not None:
                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
                    tf.write(vid_file.getvalue())
                    tpath = tf.name
                cap = cv2.VideoCapture(tpath)
                pipe = make_visual_pipeline(neck, hand, vis_bundle, vis_meta, threshold=vis_thr)
                preds, best_img = [], None
                idx = 0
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
                    st.image(cv2.cvtColor(best_img, cv2.COLOR_BGR2RGB), caption="Annotated Frame", use_container_width=True)
                if preds:
                    vc = pd.Series(preds).value_counts()
                    st.success(f"Video Dominant Chord: **{vc.index[0]}** ({vc.iloc[0]}/{len(preds)} active frames)")
                    st.bar_chart(vc)

        if bgr is not None:
            if bgr.shape[1] > 800:
                bgr = cv2.resize(bgr, (800, int(bgr.shape[0] * 800 / bgr.shape[1])))
            pipe = make_visual_pipeline(neck, hand, vis_bundle, vis_meta, threshold=vis_thr)
            vis_out = pipe.step(bgr)
            annotated = draw_overlay(bgr.copy(), vis_out, structure=show_structure)

            c1, c2 = st.columns([3, 2])
            with c1:
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Fretboard & Fingertip Overlay", use_container_width=True)
            with c2:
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

    # ---------------- AUDIO SECTION ----------------
    if mode in ("Multimodal (Video + Audio)", "Audio Only (Microphone)") and aud_bundle is not None:
        st.subheader("2. Audio Harmonic Chromagram Recognition")
        a_src = st.radio("Audio Input", ["Record Microphone", "Upload WAV File"], horizontal=True)
        wav_bytes = None

        if a_src == "Record Microphone":
            mic_audio = st.audio_input("Strum a guitar chord (2-5 seconds)")
            if mic_audio is not None:
                wav_bytes = mic_audio.getvalue()
        else:
            wav_file = st.file_uploader("Upload a .wav guitar recording", type=["wav"])
            if wav_file is not None:
                wav_bytes = wav_file.getvalue()

        if wav_bytes is not None:
            aud_res = analyze_audio_bytes(wav_bytes, aud_bundle)
            a_probs, a_best, a_conf, chroma, max_rms, min_flat, a_classes = aud_res

            c1, c2 = st.columns([2, 3])
            with c1:
                if a_best:
                    st.success(f"Audio Chord: **{a_best}** ({a_conf*100:.1f}%)")
                else:
                    st.warning(f"Silent or non-guitar noise (RMS={max_rms:.4f}, Flatness={min_flat:.2f})")
                if a_probs is not None:
                    prob_df = pd.DataFrame({"Chord": a_classes, "Probability": a_probs}).sort_values("Probability", ascending=False).head(5)
                    st.dataframe(prob_df, hide_index=True, use_container_width=True)
            with c2:
                chroma_df = pd.DataFrame({"Energy": chroma}, index=NOTE_NAMES)
                st.bar_chart(chroma_df)

    # ---------------- MULTIMODAL FUSION ----------------
    if mode == "Multimodal (Video + Audio)" and (vis_out is not None or aud_res is not None):
        st.divider()
        st.subheader("3. Multimodal Fusion Result")
        a_probs = aud_res[0] if aud_res is not None else None
        a_classes = aud_res[6] if aud_res is not None else []
        f_probs, f_best, f_conf, f_src = fuse_vis_aud(vis_out, a_probs, a_classes, audio_weight=aud_weight)
        if f_best:
            st.metric(label=f"Final Predicted Chord ({f_src})", value=f_best, delta=f"{f_conf*100:.1f}% confidence")
        else:
            st.info("Provide a guitar photo/video or audio strum above to see the fused prediction.")


if __name__ == "__main__":
    main()
