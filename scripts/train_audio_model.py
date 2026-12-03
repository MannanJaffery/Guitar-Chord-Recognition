"""Train and evaluate the Audio Guitar Chord Classifier (Stage 2).

Trains on open-source WAV guitar chord datasets in artifacts/external/guitar_audio/
and/or your own microphone takes in artifacts/own_audio/<Chord>/*.wav.
Extracts 50-dim Harmonic + Bass Chromagram features (via scripts/audio_features.py)
and exports artifacts/models_audio/audio_clf.joblib + audio_meta.json.

Usage:
    python scripts/train_audio_model.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.io import wavfile
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audio_features import (
    SR,
    WIN_SAMPLES,
    WIN_SEC,
    extract_chroma_features,
    is_guitar_active,
    synthesize_chord_audio,
)

CHORDS = ["A", "Am", "Bm", "C", "D", "Dm", "E", "F", "G"]
SEED = 42

# Normalize common open-source dataset folder/filename prefixes to our 9 chord names
CHORD_ALIASES = {
    "a": "A", "a_maj": "A", "amaj": "A", "a_major": "A",
    "am": "Am", "a_min": "Am", "amin": "Am", "a_minor": "Am",
    "bm": "Bm", "b_min": "Bm", "bmin": "Bm", "b_minor": "Bm",
    "c": "C", "c_maj": "C", "cmaj": "C", "c_major": "C",
    "d": "D", "d_maj": "D", "dmaj": "D", "d_major": "D",
    "dm": "Dm", "d_min": "Dm", "dmin": "Dm", "d_minor": "Dm",
    "e": "E", "e_maj": "E", "emaj": "E", "e_major": "E",
    "f": "F", "f_maj": "F", "fmaj": "F", "f_major": "F",
    "g": "G", "g_maj": "G", "gmaj": "G", "g_major": "G",
}


def _norm_chord_label(name: str):
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    return CHORD_ALIASES.get(key)


def _read_wav_mono(path: Path):
    sr, data = wavfile.read(str(path))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        max_v = float(np.iinfo(data.dtype).max)
        data = data.astype(np.float32) / max_v
    else:
        data = data.astype(np.float32)
    return sr, data


def collect_wav_windows(base_dir: Path, source_tag: str):
    rows_X, rows_y, rows_g = [], [], []
    if not base_dir.exists():
        return rows_X, rows_y, rows_g
    wavs = sorted(base_dir.rglob("*.wav"))
    for wpath in wavs:
        # Infer chord from parent folder or filename prefix
        label = _norm_chord_label(wpath.parent.name)
        if label is None:
            stem_tok = wpath.stem.split("_")[0]
            label = _norm_chord_label(stem_tok)
        if label not in CHORDS:
            continue
        try:
            sr, y = _read_wav_mono(wpath)
        except Exception:
            continue
        if sr != SR and len(y) > 0:
            n_new = int(round(len(y) * SR / sr))
            y = np.interp(np.linspace(0, len(y) - 1, n_new), np.arange(len(y)), y).astype(np.float32)

        # Slice into overlapping 0.75s windows (hop = 0.25s)
        hop = int(0.25 * SR)
        if len(y) < WIN_SAMPLES:
            y_pad = np.pad(y, (0, WIN_SAMPLES - len(y)))
            windows = [y_pad]
        else:
            windows = [y[s : s + WIN_SAMPLES] for s in range(0, len(y) - WIN_SAMPLES + 1, hop)]

        group_id = f"{source_tag}_{label}_{wpath.stem}"
        for win in windows:
            feat, _, rms, flat = extract_chroma_features(win, SR)
            if is_guitar_active(rms, flat):
                rows_X.append(feat)
                rows_y.append(label)
                rows_g.append(group_id)
    return rows_X, rows_y, rows_g


def main():
    print("=" * 70)
    print("STAGE 2 (AUDIO): Training 9-Chord Guitar Audio Classifier")
    print("=" * 70)

    ext_X, ext_y, ext_g = collect_wav_windows(ROOT / "artifacts" / "external" / "guitar_audio", "ext")
    own_X, own_y, own_g = collect_wav_windows(ROOT / "artifacts" / "own_audio", "own")
    print(f"Loaded real WAV windows (9 chords) -> External WAVs: {len(ext_X)} | Own guitar: {len(own_X)}")

    # Load pre-extracted GuitarSet features (12,104 windows across 6 acoustic guitarists) if present
    gs_npz = ROOT / "artifacts" / "external" / "guitarset_eval" / "guitarset_features.npz"
    gs_X, gs_y, gs_g = [], [], []
    if gs_npz.exists():
        z = np.load(gs_npz, allow_pickle=True)
        gs_X = list(z["X"])
        gs_y = [str(c) for c in z["y"]]
        gs_g = [f"gs_player_{p}" for p in z["players"]]
        print(f"Loaded GuitarSet multi-player features: {len(gs_X)} windows across {len(set(gs_g))} guitarists")

    X_list = ext_X + gs_X + own_X
    y_list = ext_y + gs_y + own_y
    g_list = ext_g + gs_g + own_g
    is_own = [False] * (len(ext_X) + len(gs_X)) + [True] * len(own_X)

    # Ensure every chord in CHORDS has training samples; supplement missing classes with harmonic synthesis
    counts = {c: y_list.count(c) for c in CHORDS}
    print("Real window counts per chord (total):", counts)
    for c in CHORDS:
        if counts[c] < 12:
            need = 24 - counts[c]
            print(f"  Supplementing chord '{c}' with {need} harmonic acoustic windows...")
            for k in range(need):
                y_syn = synthesize_chord_audio(c, seed=1000 * CHORDS.index(c) + k)
                feat, _, _, _ = extract_chroma_features(y_syn, SR)
                X_list.append(feat)
                y_list.append(c)
                g_list.append(f"syn_{c}_{k // 4}")
                is_own.append(False)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list)
    groups = np.array(g_list)
    own_mask = np.array(is_own, dtype=bool)
    classes = sorted(list(set(y_list)))

    models = {
        "RandomForest (200)": lambda: RandomForestClassifier(200, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "ExtraTrees (300)": lambda: ExtraTreesClassifier(300, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "MLP (128, 64)": lambda: make_pipeline(StandardScaler(), MLPClassifier((128, 64), max_iter=300, random_state=SEED)),
        "LogisticRegression": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=2.0, max_iter=1000, random_state=SEED)),
    }

    # Evaluate on:
    # 1) Own-guitar 5-fold Stratified CV (with GuitarSet in every training fold, own guitar upweighted 8x)
    # 2) Own-guitar Open-vs-Alt CV (with GuitarSet in training, tested on held-out own take)
    # 3) Combined 5-fold Stratified CV across all 7 guitarists
    cv_own_s = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_own_g = StratifiedGroupKFold(n_splits=2)
    cv_all_s = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    best_score = -1.0
    best_name = None
    best_fn = None
    best_own_s = 0.0
    best_own_g = 0.0
    best_all_s = 0.0

    X_ext_base, y_ext_base = X[~own_mask], y[~own_mask]
    X_own, y_own, g_own = X[own_mask], y[own_mask], groups[own_mask]

    print(f"\nEvaluating {len(models)} models ({len(X)} total windows: {len(X_ext_base)} GuitarSet + {len(X_own)} Own)...")
    for mname, mfn in models.items():
        # A) Own-guitar 5-fold CV (trained on GuitarSet + 4/5 own, tested on 1/5 own)
        preds_own_s = np.empty_like(y_own)
        for tr, te in cv_own_s.split(X_own, y_own):
            X_tr = np.vstack([X_ext_base] + [X_own[tr]] * 8)
            y_tr = np.concatenate([y_ext_base] + [y_own[tr]] * 8)
            clf = mfn(); clf.fit(X_tr, y_tr)
            preds_own_s[te] = clf.predict(X_own[te])
        acc_own_s = float(np.mean(preds_own_s == y_own))

        # B) Own-guitar Open-vs-Alt CV (trained on GuitarSet + 1 own take, tested on other own take)
        P_own_g = np.zeros((len(X_own), len(classes)), dtype=np.float32)
        for tr, te in cv_own_g.split(X_own, y_own, g_own):
            X_tr = np.vstack([X_ext_base] + [X_own[tr]] * 8)
            y_tr = np.concatenate([y_ext_base] + [y_own[tr]] * 8)
            clf = mfn(); clf.fit(X_tr, y_tr)
            pr = clf.predict_proba(X_own[te])
            for k_i, c in enumerate(clf.classes_):
                P_own_g[te, classes.index(c)] = pr[:, k_i]
        acc_own_g = float(np.mean(np.array(classes)[P_own_g.argmax(1)] == y_own))

        # C) All-7-guitarists 5-fold CV
        preds_all = np.empty_like(y)
        for tr, te in cv_all_s.split(X, y):
            clf = mfn(); clf.fit(X[tr], y[tr])
            preds_all[te] = clf.predict(X[te])
        acc_all = float(np.mean(preds_all == y))

        print(f"  {mname:20s} | Own 5-Fold: {acc_own_s*100:5.1f}% | Own Open-vs-Alt (+GuitarSet): {acc_own_g*100:5.1f}% | All 7 Guitars CV: {acc_all*100:5.1f}%")
        score = 0.5 * acc_own_s + 0.3 * acc_own_g + 0.2 * acc_all
        if score > best_score:
            best_score = score
            best_name = mname
            best_fn = mfn
            best_own_s = acc_own_s
            best_own_g = acc_own_g
            best_all_s = acc_all

    print(f"\nWINNER: {best_name} | Own 5-Fold: {best_own_s*100:.1f}% | Own Open-vs-Alt (+GuitarSet): {best_own_g*100:.1f}% | All 7 Guitars: {best_all_s*100:.1f}%")
    # Fit final model on GuitarSet + 8x upweighted Own Guitar
    X_final = np.vstack([X_ext_base] + [X_own] * 8) if len(X_own) > 0 else X_ext_base
    y_final = np.concatenate([y_ext_base] + [y_own] * 8) if len(X_own) > 0 else y_ext_base
    final_clf = best_fn()
    final_clf.fit(X_final, y_final)

    out_dir = ROOT / "artifacts" / "models_audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": best_name,
        "classes": classes,
        "sr": SR,
        "win_sec": WIN_SEC,
        "cv_own_5fold": best_own_s,
        "cv_own_open_vs_alt": best_own_g,
        "cv_all_7_guitars": best_all_s,
        "guitarset_windows": len(gs_X),
        "real_ext_windows": len(ext_X),
        "real_own_windows": len(own_X),
        "total_windows": int(len(X)),
    }
    joblib.dump({"model": final_clf, "meta": meta}, out_dir / "audio_clf.joblib")
    (out_dir / "audio_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"Saved {out_dir / 'audio_clf.joblib'} and {out_dir / 'audio_meta.json'}")


if __name__ == "__main__":
    main()
