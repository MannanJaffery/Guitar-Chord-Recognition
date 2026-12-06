# Evidence of Evaluation (Path A)

**Project:** Multimodal Guitar Chord Recognition (Geometry-First Vision + Harmonic Audio)  
**Team Members (Equal Contribution — 33.3% each):**
- **Mannan** (`i243038`)
- **Zain** (`i243115`)
- **Sajawal** (`k243068`)

**Live Streamlit App:** https://guitar-chord-recognition-wh6zytee5xy6j6pqgneznb.streamlit.app/  
**Demo Video (Google Drive):** https://drive.google.com/file/d/1sDzq6C2h2Et0_If0W69HC6rJVeHsw5Yh/view?usp=drivesdk  

---

## 1. Automated Test Suite (`pytest_results.txt`)
All **9 unit and integration tests** pass (`9 passed` in `pytest -v`), covering:
- `tests/test_audio_pipeline.py`: 50-dim log-chroma pitch-class separation, RMS & spectral flatness silence/noise rejection, multimodal late-fusion cases.
- `tests/test_pipeline.py`: Fret/string geometry math, feature vector shapes, neck convexity/aspect validation, `LandmarkTracker` occlusion persistence, trained model loading (`deploy_models/`), and invalid EMA edge-case handling.

## 2. Quantitative Benchmarks (`chord_meta.json`, `audio_meta.json`, `eval_report.json`, `p4_eval.json`)

| Component | Evaluation Protocol | Metric | Result |
|---|---|---|---|
| **Baseline Whole-Image CNN (`A1`)** | Public `j-asra-j/guitar-chords` test (`n=351`) | Accuracy / Top-3 | **93.7%** / **99.1%** |
| **Baseline Whole-Image CNN (`A1`)** | Real-world webcam test (`4` chords) | Accuracy | **0.0% (0/4)** *(shortcut learning)* |
| **Stage 1: `NeckNet` (`ResNet-18`)** | Held-out Take 3 (`own_videos/C`) | IoU / Median Error | **85.8%–87.5%** / **8.4–15.8 px** |
| **Stage 1: `NeckNet` (GuiFiR)** | Held-out GuiFiR clips (`2,530` frames) | Best IoU | **92.16%** (`eval_report.json`) |
| **Stage 2: `StringNet`** | Held-out rectified crops (`146` total) | Mean Error / Valid Order | **4.66 px** / **100.0%** |
| **Stage 3: `FretNet`** | Held-out fretboard crops (`137` total) | Within ±1 Fret | **99.1%** |
| **Stage 5: Visual Tab Classifier (`RF + HGB`)** | Leave-One-Take-Out CV (`28` takes, `530` frames) | Raw / 5-Frame Smoothed | **65.85%** / **79.06%** (`89.2%` on 23-take core) |
| **Visual kNN Novelty Gate** | Valid chord keep rate | Keep Rate / Threshold | **97.0%** / `2.589` |
| **Stage 2: Audio Classifier (`RF 200`)** | Own-guitar 5-fold CV (`423` windows) | Accuracy | **86.29%** (`audio_meta.json`) |
| **Stage 2: Audio Classifier (`RF 200`)** | Combined GuitarSet + Own (`12,527` windows, `7` guitarists) | Accuracy | **85.91%** (`audio_meta.json`) |
| **Stage 2: Audio Classifier (`RF 200`)** | Zero-shot unseen player | Accuracy | **64.5%** |

## 3. Included Evidence Files
- `pipeline_diagram.png` — End-to-end multimodal architecture diagram.
- `benchmark_comparison.png` — Comparative accuracy & per-stage perception metrics chart.
- `dataset_distribution.png` — Multi-source dataset scale chart.
- `eval_report.json` — GuiFiR neck & fingertip evaluation report.
- `chord_meta.json` — Visual 9-chord classifier CV & novelty gate metrics.
- `audio_meta.json` — Audio 9-chord classifier CV & dataset window counts.
- `p4_eval.json` & `test_report.csv` — Phase 4 whole-image/crop CNN baseline evaluation.
- `pytest_results.txt` — Captured automated test suite execution log.
