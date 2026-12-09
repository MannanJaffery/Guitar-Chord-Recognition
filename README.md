# Guitar Chord Recognition — Geometry-First Vision + Harmonic Audio

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-ee4c2c.svg)](https://pytorch.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-HandLandmarker-00a8e8.svg)](https://developers.google.com/mediapipe)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5c3ee8.svg)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-f7931e.svg)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Tests-9%20Passing-brightgreen.svg)](tests/)

Real-time **multimodal guitar chord recognition** from webcam video and microphone audio across **9 core chords (`A`, `Am`, `Bm`, `C`, `D`, `Dm`, `E`, `F`, `G`)**.

Instead of feeding raw room pixels into an end-to-end CNN (which memorizes wall colors, shirts, and lighting), this project **decouples perception from musical classification**:
1. **Vision** locates the fretboard, maps fingertips into **guitar-neck coordinates** (`string 1–6`, `fret 0–4`), and classifies the physical fingering tab.
2. **Audio** computes a high-resolution **log-compressed Harmonic Chromagram** (`75–1400 Hz` + bass `75–260 Hz`) from the microphone and fuses predictions in real time.

> **Live Web App (Streamlit Cloud):** https://guitar-chord-recognition-wh6zytee5xy6j6pqgneznb.streamlit.app/

---

## Live Recognition Showcase

| Visual Pipeline (Geometry + Strings/Frets + Tab) | Audio Mode (50-Dim Harmonic Chromagram) |
|---|---|
| ![Visual Chord Recognition](docs/images/demo_vision_chord.png) | ![Audio Chromagram Mode](docs/images/demo_audio_mode.png) |
| *Detected fretboard corners (`NeckNet`), 6 strings (`StringNet`), numbered frets (`FretNet`), fingertip coordinates (`S6 F2`, `S3 F3`, `S1 F4`), and **`G 100%`** chord classification.* | *Pure-black Microphone Audio Mode showing live RMS gate, Top-3 chord probabilities, and 12-note Chromagram pitch-class energy (`C`, `E`, `G`) classifying **`C 100%`**.* |

---

## Why Geometry-First? (The "Shortcut Learning" Discovery)

| Approach | Public Test Set (`j-asra-j/guitar-chords`) | Real-World Webcam | Why |
|---|---|---|---|
| **Whole-Image CNN (`EfficientNet-B0`)** | 93.7% *(optimistic)* | **0% (0 / 4)** | Learned room/background shortcuts instead of finger positions |
| **Geometry-First Tab Pipeline** | — | **79.1%–89.2%** *(unseen takes)* | Invariant to room, shirt, and lighting; explains every fingertip (`S2 F1`, etc.) |
| **Audio Chromagram (`RandomForest`)** | — | **86.3%** *(own)* / **85.9%** *(7 guitars)* | Acoustic pitch-class profile directly separates major/minor (`A`/`Am`, `E`/`C`) |

---

## System Architecture

```mermaid
flowchart TD
    subgraph Vision["Visual Pipeline (Stages 1-5)"]
        CAM["Webcam / Video Frame"] --> NECK["Stage 1: NeckNet (ResNet-18 Heatmap + Soft-Argmax)"]
        NECK --> EMA["Temporal EMA Corner Smoothing + Geometry Sanity"]
        EMA --> HOMO["Perspective Homography (s = along, v = across)"]

        CAM --> MP["Stage 4: MediaPipe HandLandmarker + Fretting-Hand Selector"]
        MP --> TRK["LandmarkTracker (1-3 Frame Velocity Persistence)"]

        HOMO --> STR["Stage 2: StringNet / String Mapping (Strings 6..1)"]
        HOMO --> FRT["Stage 3: FretNet / Equal-Temperament Spacing 2^-1/12"]
        TRK & STR & FRT --> TAB["Fingertip Tab Extraction (str0-3, fr0-3)"]

        TAB --> GATES{"Safety Gates: Open Position (<=3.5) & kNN Novelty"}
        GATES -- Pass --> VCLF["Stage 5: Visual Chord Classifier (RF + HistGradientBoosting)"]
        VCLF --> VSMOOTH["5-Frame Moving Average"]
    end

    subgraph Audio["Audio Pipeline (Stage 2)"]
        MIC["Laptop Mic (22.05 kHz, 0.75s Ring Buffer)"] --> AGATE{"RMS & Spectral Flatness Gate"}
        AGATE -- Active --> CHROMA["50-Dim Log-Chroma (nfft=16384: Full + Bass 75-260 Hz)"]
        CHROMA --> ACLF["Audio Classifier (RandomForest, 7 Guitarists)"]
    end

    VSMOOTH --> FUSE["Smart Late Fusion (live_multimodal.py)"]
    ACLF --> FUSE
    FUSE --> UI["Live UI: Chord + Top-3 Bars | Toggleable VIDEO / Black AUDIO Mode"]
```

---

## Key Features

- **5 Individually Trained Perception & Classification Stages:**
  - **Stage 1 — `NeckNet` (`ResNet-18` FPN + Soft-Argmax):** Predicts 4 fretboard corners (`[nut_upper, nut_lower, body_lower, body_upper]`) with EMA smoothing and convexity/aspect sanity checks.
  - **Stage 2 — `StringNet` (ConvNet):** Trained on **146 rectified neck crops** (`160×640`) to locate all 6 strings with 100% valid monotonic ordering (`4.66 px` mean error).
  - **Stage 3 — `FretNet` (ConvNet + Acoustic Physics):** Trained on **137 fretboard crops** (including 27 hand-labeled nut/fret trajectories) using equal-temperament spacing ($r = 2^{-1/12}$), achieving **99.1% within ±1 fret**.
  - **Stage 4 — `LandmarkTracker`:** Bridges 1–3 frame MediaPipe occlusion dropouts using velocity-decay extrapolation, plus `pick_fretting_hand()` to reject the strumming hand.
  - **Stage 5 — `ChordNet` (`RF + HistGradientBoosting`):** Classifies chords strictly from fingertip `(string, fret)` tab coordinates, protected by an **open-position gate** (`fret <= 3.5`) and a **kNN novelty filter** that refuses non-chord hand shapes (`"unfamiliar hand shape - no chord"`).
- **Real-Time Audio + Multimodal Late Fusion (`live_multimodal.py`):**
  - Background `sounddevice` microphone stream with zero impact on video FPS (~13–15 FPS on CPU).
  - **Clickable UI Mode Switch (`MODE: VIDEO / AUDIO` or `m` key):** Switch between the webcam + fretboard overlay (with `strings+frets` toggle via `s` key) and a **pure-black Microphone Audio Mode** featuring live 12-note Chromagram bars (`C..B`), top-3 probabilities, and RMS/flatness silence rejection.
- **Interactive Data Collection & Annotation Tools:**
  - `guided_video_recorder.py` & `guided_audio_recorder.py` — on-screen chord prompts, fingering tabs, pause controls, and automatic retraining.
  - `label_neck.py` & `label_frets.py` — local click-annotation tools for neck corners and fret wires.

---

## Datasets & Measured Benchmarks

### Datasets Used

| Dataset | Scope | How It Is Used |
|---|---|---|
| **Custom Multi-Take Video Dataset** | **28 video takes**, **925 frames** (`530` usable) across 9 chords (`A, Am, Bm, D, Dm, F, G, C`: 3 takes each; `E`: 4 takes) | Primary training & **Leave-One-Take-Out CV** for Stage 5 Visual Classifier + Stage 1/2/3 fine-tuning |
| **Custom Guitar Audio Dataset** | **20 WAV takes**, **423 active guitar windows** + `Noise` (room silence & background speech) | Fine-tunes Stage 2 Audio Classifier on real acoustic strumming, barre voicings, and room noise |
| **[GuitarSet](https://zenodo.org/records/3371780)** *(Zenodo 3371780)* | **12,104 real acoustic guitar windows** across **6 guitarists** with `.jams` chord timestamps | Multi-guitarist audio training (`notebooks/07_guitarset_audio_colab.ipynb`) — boosts unseen-voicing generalization |
| **[GuiFiR](https://github.com/kmu-ee-ailab/guifir_dataset)** *(IEEE Access 2026)* | **2,530 real frames** with exact 4-corner fretboard + 5-fingertip GT (`frame_gt_pose`) | Cross-domain neck & fingertip training on Google Colab (`notebooks/06_guifir_training_colab.ipynb`) |
| **[j-asra-j/guitar-chords](https://huggingface.co/datasets/j-asra-j/guitar-chords)** | 3,151 images, 14 classes | Initial CNN baseline used to identify and prove background shortcut learning |

### Benchmark Summary

| Component | Metric | Result |
|---|---|---|
| **Stage 1: `NeckNet`** | Held-out Take 3 (`own_videos/C`) | **85.8%–87.5% IoU**, **8.4–15.8 px** median corner error |
| **Stage 1: `NeckNet` (GuiFiR)** | Held-out GuiFiR clips (`2,530` frames) | **92.2% IoU** |
| **Stage 2: `StringNet`** | Held-out rectified crops (`146` total) | **4.66 px** mean error, **100% valid string order** |
| **Stage 3: `FretNet`** | Held-out fretboard crops (`137` total) | **99.1% within ±1 fret** |
| **Stage 5: Visual 9-Chord Classifier** | Leave-One-Take-Out CV (`28` takes, `530` usable frames) | **79.1%** 5-frame smoothed (**65.8%** raw per-frame; up to **89.2%** on 23-take core) |
| **Stage 2: Audio 9-Chord Classifier** | Combined GuitarSet (`12,104`) + Own (`423`) | **86.3%** own-guitar 5-fold CV \| **85.9%** across all 7 guitarists \| **64.5%** zero-shot unseen player |

---

## Quickstart (Local Setup)

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run Live Recognition
- **Multimodal (Webcam + Microphone, with clickable Video / Black Audio Mode switch):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/live_multimodal.py
  ```
- **Audio-Only Mode (Pure Black Microphone Interface):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/live_multimodal.py --audio-only
  ```
- **Visual-Only Mode (Webcam / Video File):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/live_local.py
  .\.venv\Scripts\python.exe scripts/live_local.py --video path\to\video.mp4
  ```

**Window Controls:** `m` (or click **MODE** button) switches between Video & Black Audio mode · `s` (or click **strings+frets** button) toggles fretboard overlay · `r` resets smoothing · `q` quits.

---

## Training & Data Collection Guide

### Record Your Own Data & Retrain Locally
```powershell
# 1. Guided webcam recorder (pauses before each chord, shows fingering tab, auto-retrains)
.\.venv\Scripts\python.exe scripts/guided_video_recorder.py

# 2. Guided microphone recorder (open + barre/arpeggio + room noise, auto-retrains)
.\.venv\Scripts\python.exe scripts/guided_audio_recorder.py

# 3. Train individual stages directly
.\.venv\Scripts\python.exe scripts/train_neck_detector.py --frames <dir> --labels <neck_labels.json> --out artifacts/models_local/neck_v2.pt
.\.venv\Scripts\python.exe scripts/train_string_detector.py --epochs 45
.\.venv\Scripts\python.exe scripts/train_fret_detector.py --epochs 30
.\.venv\Scripts\python.exe scripts/train_chord_model.py --refresh
.\.venv\Scripts\python.exe scripts/train_audio_model.py
```

### Train on Google Colab (T4 GPU)
- [notebooks/05_chord_recognizer_colab.ipynb](notebooks/05_chord_recognizer_colab.ipynb) — End-to-end visual pipeline on your own videos (`Drive` + zip fallback).
- [notebooks/06_guifir_training_colab.ipynb](notebooks/06_guifir_training_colab.ipynb) — Co-trains `NeckNet` and `FingertipNet` on **GuiFiR** (`2,530` frames).
- [notebooks/07_guitarset_audio_colab.ipynb](notebooks/07_guitarset_audio_colab.ipynb) — Extracts and trains on **GuitarSet** (`6` acoustic guitarists, `12,104` windows).

### Run Unit Tests
```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

---

## Repository Layout

```text
Guitar-Chord-Recognition/
├── configs/dataset.yaml                   # Dataset configuration
├── notebooks/                             # Colab notebooks (01..07, generated from scripts/make_*.py)
├── scripts/
│   ├── geometry_features.py               # Homography, string/fret math, 64-dim tab features
│   ├── live_pipeline.py                   # Real-time visual Pipeline + LandmarkTracker + overlay
│   ├── live_local.py                      # Local visual webcam/video runner
│   ├── audio_features.py                  # 50-dim log-chroma DSP (nfft=16384) + silence/noise gate
│   ├── live_multimodal.py                 # Video + Mic fusion runner & black Audio Mode UI
│   ├── train_neck_detector.py             # Stage 1: ResNet-18 NeckNet
│   ├── train_string_detector.py           # Stage 2: StringNet CNN
│   ├── train_fret_detector.py             # Stage 3: FretNet CNN
│   ├── train_chord_model.py               # Stage 5: Visual 9-chord classifier + kNN novelty filter
│   ├── train_audio_model.py               # Stage 2 Audio: 9-chord classifier (GuitarSet + Own)
│   ├── guided_video_recorder.py           # Interactive webcam dataset recorder
│   ├── guided_audio_recorder.py           # Interactive microphone dataset recorder
│   ├── label_neck.py / label_frets.py     # Manual corner & fret-line click annotation tools
│   └── make_*_notebook.py                 # Reproducible notebook generators
├── src/gcr/data.py                        # Hugging Face dataset loader
├── tests/
│   ├── test_pipeline.py                   # Visual geometry, tracker & model tests
│   └── test_audio_pipeline.py             # Audio chromagram, noise gate & fusion tests
└── requirements.txt                       # Complete Python dependencies
```

---

## Author
**MannanJaffery** — [GitHub](https://github.com/MannanJaffery)
