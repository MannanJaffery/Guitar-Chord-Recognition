"""Audio DSP & Harmonic Chromagram feature extraction for guitar chord recognition.

Uses pure numpy + scipy.signal (no heavy external audio dependencies).
Extracts a 50-element feature vector per 0.75s audio window:
  - 12-bin full-band chroma mean + std (75 - 1400 Hz)
  - 12-bin bass-band chroma mean + std (75 - 260 Hz, captures root note)
  - RMS energy + spectral flatness (used to gate silence/noise)
"""
import numpy as np
from scipy.signal import stft

SR = 22050
WIN_SEC = 0.75
WIN_SAMPLES = int(SR * WIN_SEC)
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Standard guitar chord pitch classes (for reference / synthetic verification)
CHORD_PCS = {
    "A":  [9, 1, 4],       # A, C#, E
    "Am": [9, 0, 4],       # A, C, E
    "Bm": [11, 2, 6],      # B, D, F#
    "C":  [0, 4, 7],       # C, E, G
    "D":  [2, 6, 9],       # D, F#, A
    "Dm": [2, 5, 9],       # D, F, A
    "E":  [4, 8, 11],      # E, G#, B
    "F":  [5, 9, 0],       # F, A, C
    "G":  [7, 11, 2],      # G, B, D
}


def _chroma_bank(freqs: np.ndarray, fmin: float, fmax: float) -> np.ndarray:
    """Builds a (12, n_freqs) linear-to-chroma projection matrix."""
    bank = np.zeros((12, len(freqs)), dtype=np.float32)
    valid = (freqs >= fmin) & (freqs <= fmax)
    for idx in np.where(valid)[0]:
        f = freqs[idx]
        midi = 69.0 + 12.0 * np.log2(f / 440.0)
        pc = int(np.round(midi)) % 12
        # Soft weight around semitone center
        dist = abs(midi - np.round(midi))
        w = max(0.0, 1.0 - 1.5 * dist)
        bank[pc, idx] += w
    # Normalize each pitch class row by bin count so higher octaves don't dominate
    counts = np.maximum(bank.sum(axis=1, keepdims=True), 1e-6)
    return bank / counts


_FULL_BANK = None
_BASS_BANK = None
_FREQS = None


def _ensure_banks():
    global _FULL_BANK, _BASS_BANK, _FREQS
    if _FULL_BANK is None:
        _FREQS = np.fft.rfftfreq(16384, d=1.0 / SR)  # 1.34 Hz/bin resolution
        _FULL_BANK = _chroma_bank(_FREQS, 75.0, 1400.0)
        _BASS_BANK = _chroma_bank(_FREQS, 75.0, 260.0)


def extract_chroma_features(y: np.ndarray, sr: int = SR):
    """Returns (50-dim feature vector, 12-bin mean chroma, rms, flatness)."""
    y = np.asarray(y, dtype=np.float32).ravel()
    if sr != SR and len(y) > 0:
        # Simple linear resample if needed
        n_new = int(round(len(y) * SR / sr))
        y = np.interp(np.linspace(0, len(y) - 1, n_new), np.arange(len(y)), y).astype(np.float32)

    if len(y) < 4096:
        y = np.pad(y, (0, 4096 - len(y)))

    rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
    _ensure_banks()

    _, _, Z = stft(y, fs=SR, nperseg=4096, noverlap=3072, nfft=16384, window="hann")
    amp = np.abs(Z)
    mag = np.log1p(100.0 * amp)  # Log-compressed magnitude so 3rd/5th harmonics aren't drowned by bass
    pwr = amp ** 2

    # Spectral flatness in guitar band (75 - 1400 Hz)
    band = (_FREQS >= 75.0) & (_FREQS <= 1400.0)
    p_band = np.maximum(pwr[band], 1e-12)
    geom = np.exp(np.mean(np.log(p_band)))
    arith = float(np.mean(p_band))
    flatness = float(geom / max(arith, 1e-12))

    c_full = _FULL_BANK @ mag  # (12, T)
    c_bass = _BASS_BANK @ mag  # (12, T)

    # Per-frame L2 normalize
    c_full = c_full / (np.linalg.norm(c_full, axis=0, keepdims=True) + 1e-8)
    c_bass = c_bass / (np.linalg.norm(c_bass, axis=0, keepdims=True) + 1e-8)

    f_mean = c_full.mean(axis=1)
    f_std = c_full.std(axis=1)
    b_mean = c_bass.mean(axis=1)
    b_std = c_bass.std(axis=1)

    feat = np.concatenate([f_mean, f_std, b_mean, b_std, [rms, flatness]]).astype(np.float32)
    return feat, f_mean.astype(np.float32), rms, flatness


def is_guitar_active(rms: float, flatness: float, rms_thr: float = 0.008, flat_thr: float = 0.45) -> bool:
    """True when the signal has enough energy and harmonic structure (not silence/hiss)."""
    return bool(rms >= rms_thr and flatness <= flat_thr)


def synthesize_chord_audio(chord: str, duration: float = WIN_SEC, sr: int = SR, seed: int = 0) -> np.ndarray:
    """Generates a realistic harmonic guitar-like chord waveform for testing/bootstrapping."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    pcs = CHORD_PCS[chord]
    # Root note in octave 2/3 (MIDI 40..52), other chord tones in octaves 3/4
    root_pc = pcs[0]
    root_midi = 36 + root_pc + (12 if root_pc < 4 else 0)  # E2=40..D#3=51
    notes = [root_midi] + [48 + pc for pc in pcs] + [60 + pc for pc in pcs[:2]]

    y = np.zeros_like(t)
    for i, m in enumerate(notes):
        f0 = 440.0 * (2.0 ** ((m - 69) / 12.0)) * (1.0 + rng.uniform(-0.002, 0.002))
        env = np.exp(-t * rng.uniform(1.5, 3.0))
        # Plucked string harmonics (1..4)
        for h, amp in [(1, 1.0), (2, 0.55), (3, 0.25), (4, 0.12)]:
            y += amp * env * np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 2 * np.pi))
    y = y / (np.max(np.abs(y)) + 1e-6) * 0.25
    y += rng.normal(0, 0.002, len(y)).astype(np.float32)
    return y
