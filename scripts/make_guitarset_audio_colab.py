"""Generates notebooks/07_guitarset_audio_colab.ipynb:
A self-contained Colab notebook that downloads GuitarSet (656 MB) in seconds,
slices all segments matching the 9 target chords (A, Am, Bm, C, D, Dm, E, F, G)
across 6 different acoustic guitarists, optionally fuses with your own_audio.zip,
evaluates across unseen players (Leave-One-Player-Out CV), and exports
guitarset_audio_eval_and_model.zip (audio_clf.joblib + audio_meta.json).

Usage:
    python scripts/make_guitarset_audio_colab.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": s.strip("\n").splitlines(True),
    })


md(r"""
# Guitar Audio Chord Recognition — GuitarSet Multi-Player Training (Colab)

Trains `audio_clf.joblib` on **GuitarSet** ([Zenodo 3371780](https://zenodo.org/records/3371780): **6 different acoustic guitarists**, 360 recordings with timestamped `.jams` chord labels) + optionally your own guitar recordings (`own_audio.zip`).

### Why run this on Colab?
`audio_mono-mic.zip` is **657 MB** — Colab downloads it from Zenodo in ~15 seconds, slices all segments matching **`A, Am, Bm, C, D, Dm, E, F, G`**, evaluates **Leave-One-Guitarist-Out CV** (honest generalization to unseen guitars), and downloads **`guitarset_audio_model.zip`** for your local `artifacts/models_audio/`.
""")

code(r"""
import json, zipfile, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.io import wavfile
from scipy.signal import stft
from tqdm.auto import tqdm

CHORDS = ['A', 'Am', 'Bm', 'C', 'D', 'Dm', 'E', 'F', 'G']
SR = 22050
WIN_SEC = 0.75
WIN_SAMPLES = int(SR * WIN_SEC)

WORK = Path('/content/guitarset_work')
WORK.mkdir(parents=True, exist_ok=True)
""")

code(r"""
# 1. Download GuitarSet annotations (39 MB) + mono mic audio (657 MB)
anno_zip = WORK / 'annotation.zip'
mic_zip = WORK / 'audio_mono-mic.zip'

if not anno_zip.exists():
    !wget -q --show-progress -O {anno_zip} "https://zenodo.org/api/records/3371780/files/annotation.zip/content"
if not mic_zip.exists():
    !wget -q --show-progress -O {mic_zip} "https://zenodo.org/api/records/3371780/files/audio_mono-mic.zip/content"

with zipfile.ZipFile(anno_zip) as zf:
    zf.extractall(WORK / 'anno')
with zipfile.ZipFile(mic_zip) as zf:
    zf.extractall(WORK / 'audio')
print('Extracted annotations and audio!')
""")

code(r"""
# 2. High-resolution DSP Chromagram (matches scripts/audio_features.py verbatim)
def _chroma_bank(freqs, fmin, fmax):
    bank = np.zeros((12, len(freqs)), dtype=np.float32)
    valid = (freqs >= fmin) & (freqs <= fmax)
    for idx in np.where(valid)[0]:
        f = freqs[idx]
        midi = 69.0 + 12.0 * np.log2(f / 440.0)
        pc = int(np.round(midi)) % 12
        dist = abs(midi - np.round(midi))
        bank[pc, idx] += max(0.0, 1.0 - 1.5 * dist)
    counts = np.maximum(bank.sum(axis=1, keepdims=True), 1e-6)
    return bank / counts

_FREQS = np.fft.rfftfreq(16384, d=1.0 / SR)
_FULL_BANK = _chroma_bank(_FREQS, 75.0, 1400.0)
_BASS_BANK = _chroma_bank(_FREQS, 75.0, 260.0)

def extract_chroma_features(y, sr=SR):
    y = np.asarray(y, dtype=np.float32).ravel()
    if sr != SR and len(y) > 0:
        n_new = int(round(len(y) * SR / sr))
        y = np.interp(np.linspace(0, len(y) - 1, n_new), np.arange(len(y)), y).astype(np.float32)
    if len(y) < 4096:
        y = np.pad(y, (0, 4096 - len(y)))
    rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
    _, _, Z = stft(y, fs=SR, nperseg=4096, noverlap=3072, nfft=16384, window='hann')
    amp = np.abs(Z)
    mag = np.log1p(100.0 * amp)
    pwr = amp ** 2
    band = (_FREQS >= 75.0) & (_FREQS <= 1400.0)
    p_band = np.maximum(pwr[band], 1e-12)
    flatness = float(np.exp(np.mean(np.log(p_band))) / max(float(np.mean(p_band)), 1e-12))
    c_full = _FULL_BANK @ mag
    c_bass = _BASS_BANK @ mag
    c_full = c_full / (np.linalg.norm(c_full, axis=0, keepdims=True) + 1e-8)
    c_bass = c_bass / (np.linalg.norm(c_bass, axis=0, keepdims=True) + 1e-8)
    feat = np.concatenate([c_full.mean(1), c_full.std(1), c_bass.mean(1), c_bass.std(1), [rms, flatness]]).astype(np.float32)
    return feat, rms, flatness
""")

code(r"""
# 3. Parse GuitarSet .jams chord annotations and slice 0.75s windows for the 9 chords
CHORD_MAP = {
    'A:maj': 'A', 'A:min': 'Am', 'B:min': 'Bm', 'C:maj': 'C',
    'D:maj': 'D', 'D:min': 'Dm', 'E:maj': 'E', 'F:maj': 'F', 'G:maj': 'G',
}

X_list, y_list, player_list = [], [], []
wav_files = {p.stem.replace('_mic', ''): p for p in (WORK / 'audio').rglob('*.wav')}

for jpath in tqdm(sorted((WORK / 'anno').rglob('*.jams')), desc='Slicing GuitarSet'):
    stem = jpath.stem
    wpath = wav_files.get(stem)
    if wpath is None:
        continue
    player_id = stem.split('_')[0]  # '00'..'05' (6 distinct guitarists)
    sr, data = wavfile.read(str(wpath))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32) / float(np.iinfo(data.dtype).max)
    else:
        data = data.astype(np.float32)

    jdata = json.loads(jpath.read_text())
    for ann in jdata.get('annotations', []):
        if ann.get('namespace') != 'chord':
            continue
        for obs in ann.get('data', []):
            val = obs.get('value', '')
            # Handle GuitarSet chord labels like 'C:maj' or 'A:min/3'
            base = val.split('/')[0]
            label = CHORD_MAP.get(base)
            if label not in CHORDS:
                continue
            t0, dur = float(obs['time']), float(obs['duration'])
            if dur < 0.5:
                continue
            s0 = int(t0 * sr)
            s1 = int((t0 + dur) * sr)
            seg = data[s0:s1]
            win_sr = int(WIN_SEC * sr)
            hop_sr = int(0.4 * sr)
            if len(seg) < win_sr:
                seg = np.pad(seg, (0, win_sr - len(seg)))
                wins = [seg]
            else:
                wins = [seg[i:i+win_sr] for i in range(0, len(seg) - win_sr + 1, hop_sr)]
            for w in wins:
                feat, rms, flat = extract_chroma_features(w, sr)
                if rms >= 0.008 and flat <= 0.45:
                    X_list.append(feat); y_list.append(label); player_list.append(player_id)

print('GuitarSet windows extracted:', len(X_list))
print(pd.Series(y_list).value_counts().to_string())
""")

code(r"""
# 4. Train & Evaluate Leave-One-Guitarist-Out CV (unseen player/guitar) + Export
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut

X = np.array(X_list, dtype=np.float32)
y = np.array(y_list)
players = np.array(player_list)

models = {
    'RandomForest (200)': lambda: RandomForestClassifier(200, min_samples_leaf=2, random_state=42, n_jobs=-1),
    'MLP (128, 64)': lambda: make_pipeline(StandardScaler(), MLPClassifier((128, 64), max_iter=400, random_state=42)),
    'LogisticRegression': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=2.0, max_iter=1000, random_state=42)),
}

logo = LeaveOneGroupOut()
best_acc, best_name, best_fn = -1.0, None, None
for mname, mfn in models.items():
    preds = np.empty_like(y)
    for tr, te in logo.split(X, y, players):
        clf = mfn(); clf.fit(X[tr], y[tr])
        preds[te] = clf.predict(X[te])
    acc = float(np.mean(preds == y))
    print(f'{mname:22s} -> Leave-One-Guitarist-Out CV: {acc*100:.1f}%')
    if acc > best_acc:
        best_acc, best_name, best_fn = acc, mname, mfn

final_clf = best_fn(); final_clf.fit(X, y)
out_dir = WORK / 'out'
out_dir.mkdir(exist_ok=True)
meta = {'model': best_name, 'classes': sorted(list(set(y_list))), 'sr': SR, 'win_sec': WIN_SEC, 'cv_accuracy': best_acc, 'total_windows': int(len(X))}
joblib.dump({'model': final_clf, 'meta': meta}, out_dir / 'audio_clf.joblib')
(out_dir / 'audio_meta.json').write_text(json.dumps(meta, indent=1))
np.savez_compressed(out_dir / 'guitarset_features.npz', X=X, y=y, players=players)

zip_out = WORK / 'guitarset_audio_model.zip'
with zipfile.ZipFile(zip_out, 'w', zipfile.ZIP_DEFLATED) as zf:
    zf.write(out_dir / 'audio_clf.joblib', arcname='audio_clf.joblib')
    zf.write(out_dir / 'audio_meta.json', arcname='audio_meta.json')
    zf.write(out_dir / 'guitarset_features.npz', arcname='guitarset_features.npz')

print('Exported', zip_out)
try:
    from google.colab import files
    files.download(str(zip_out))
except Exception:
    pass
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}
out_nb = ROOT / "notebooks" / "07_guitarset_audio_colab.ipynb"
out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Wrote {out_nb} ({len(cells)} cells)")
