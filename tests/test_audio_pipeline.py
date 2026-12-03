"""Unit tests for Stage 2 Audio Chord Recognition & Multimodal Fusion."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audio_features import (
    CHORD_PCS,
    SR,
    extract_chroma_features,
    is_guitar_active,
    synthesize_chord_audio,
)
from live_multimodal import fuse_predictions


def test_chroma_pitch_classes():
    for chord, expected_pcs in CHORD_PCS.items():
        y = synthesize_chord_audio(chord, seed=42)
        feat, chroma, rms, flat = extract_chroma_features(y, SR)
        assert feat.shape == (50,)
        assert is_guitar_active(rms, flat) is True
        # Top 3 pitch classes in chroma should overlap strongly with expected chord tones
        top3 = set(np.argsort(-chroma)[:3].tolist())
        assert len(top3 & set(expected_pcs)) >= 2, f"{chord}: got {top3}, expected {expected_pcs}"


def test_silence_and_noise_rejected():
    silence = np.zeros(int(SR * 0.75), dtype=np.float32)
    _, _, rms_s, flat_s = extract_chroma_features(silence, SR)
    assert is_guitar_active(rms_s, flat_s) is False

    rng = np.random.default_rng(0)
    white_noise = rng.normal(0, 0.05, int(SR * 0.75)).astype(np.float32)
    _, _, rms_n, flat_n = extract_chroma_features(white_noise, SR)
    assert is_guitar_active(rms_n, flat_n) is False


def test_multimodal_fusion_cases():
    classes = ["A", "Am", "Bm", "C", "D", "Dm", "E", "F", "G"]
    p_vis = np.array([0.05, 0.05, 0.05, 0.60, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float32)
    p_aud = np.array([0.02, 0.02, 0.02, 0.80, 0.02, 0.02, 0.02, 0.04, 0.04], dtype=np.float32)

    # Both active -> FUSED
    vis_out = {"probs": p_vis, "best": "C", "conf": 0.60, "classes": classes, "out_of_pos": False, "unfamiliar": False}
    f_p, f_b, f_c, src = fuse_predictions(vis_out, p_aud, classes, audio_weight=0.4)
    assert src == "FUSED" and f_b == "C" and f_c > 0.60

    # Hand hidden + guitar ringing -> AUDIO
    vis_none = {"probs": None, "best": None, "conf": 0.0, "classes": classes, "out_of_pos": False, "unfamiliar": False}
    _, f_b2, _, src2 = fuse_predictions(vis_none, p_aud, classes)
    assert src2 == "AUDIO" and f_b2 == "C"

    # Guitar silent + hand holding chord -> VISUAL
    _, f_b3, _, src3 = fuse_predictions(vis_out, None, classes)
    assert src3 == "VISUAL" and f_b3 == "C"
