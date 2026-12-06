# AI Project Submission (Path A) — Multimodal Guitar Chord Recognition

## Team Members (Equal Contribution — 33.3% Each)

| Name | Roll Number | Contribution | Responsibilities |
|---|---|---|---|
| **Mannan** | `i243038` | **33.3% (Equal)** | `NeckNet` & Homography geometry pipeline, `app.py` Streamlit Cloud deployment, WebRTC STUN/TURN setup |
| **Zain** | `i243115` | **33.3% (Equal)** | `StringNet` & `FretNet` CNNs, MediaPipe `HandLandmarker` & `LandmarkTracker`, custom video dataset & labeling |
| **Sajawal** | `k243068` | **33.3% (Equal)** | 50-dim Harmonic Log-Chroma audio DSP, GuitarSet + custom audio training, multimodal late fusion & `pytest` suite |

---

## Live Links
- **Working Streamlit App:** https://guitar-chord-recognition-wh6zytee5xy6j6pqgneznb.streamlit.app/
- **Demo Video (Google Drive):** https://drive.google.com/file/d/1sDzq6C2h2Et0_If0W69HC6rJVeHsw5Yh/view?usp=drivesdk
- **GitHub Repository:** https://github.com/MannanJaffery/Guitar-Chord-Recognition

---

## Deliverable Checklist (`AI_Project_Statement.pdf p. 3`)
1. **Source Code:** `app.py`, `scripts/`, `src/`, `tests/`, `configs/`, `notebooks/`, `deploy_models/`, `requirements.txt`, `packages.txt`
2. **Project Report:** `Project_Report.pdf`
3. **Working Streamlit App:** `app.py` (and live at the URL above)
4. **Presentation Slides:** `Presentation_Slides.pptx`
5. **Evidence of Evaluation (Path A):** `evidence_of_evaluation/` (`EVALUATION_SUMMARY.md`, `pipeline_diagram.png`, `benchmark_comparison.png`, `dataset_distribution.png`, `eval_report.json`, `chord_meta.json`, `audio_meta.json`, `p4_eval.json`, `test_report.csv`, `pytest_results.txt`)
6. **Video Link:** Provided above

---

## Quickstart (Run Locally)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run Streamlit App
.\.venv\Scripts\python.exe -m streamlit run app.py

# Or Run Local OpenCV Multimodal Runner
.\.venv\Scripts\python.exe scripts/live_multimodal.py

# Run Automated Tests (9/9 Passing)
.\.venv\Scripts\python.exe -m pytest tests -v
```
