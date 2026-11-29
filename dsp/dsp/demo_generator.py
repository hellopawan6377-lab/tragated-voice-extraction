"""Realistic multi-speaker 3D tetrahedral array demo generator.

Generates spoken multi-speaker audio (using Windows SAPI TTS when available,
with a pure-Python formant speech synthesizer fallback) and renders a physical
4-channel A-format tetrahedral recording with configurable speaker positions,
ambient noise, and room reverberation.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

from .tetra_geometry import simulate_tetrahedral_array

DEMO_SCRIPTS = [
    {
        "voice_pref": "David",
        "rate": 0,
        "pitch_factor": 1.0,
        "default_az": 45.0,
        "default_el": 10.0,
        "label": "Speaker A (Male)",
        "text": "Good morning everyone, let us review the acoustic array measurements from the conference room test. The tetrahedral capsule spacing gives us clean directional resolution across the speech band.",
    },
    {
        "voice_pref": "Zira",
        "rate": 0,
        "pitch_factor": 1.0,
        "default_az": -55.0,
        "default_el": 5.0,
        "label": "Speaker B (Female)",
        "text": "I can confirm the background ventilation noise was quite loud near the window. Once we steer spatial nulls toward the other participants, each person's voice should come through clearly.",
    },
    {
        "voice_pref": "David",
        "rate": 1,
        "pitch_factor": 1.18,
        "default_az": 145.0,
        "default_el": -12.0,
        "label": "Speaker C (Tenor)",
        "text": "Also check the third corner near the whiteboard, because we had overlapping conversation there during the entire five second recording window.",
    },
    {
        "voice_pref": "Zira",
        "rate": -1,
        "pitch_factor": 0.87,
        "default_az": -135.0,
        "default_el": 18.0,
        "label": "Speaker D (Alto)",
        "text": "Sounds great, please export all four isolated tracks after denoising so we can verify intelligibility and signal quality.",
    },
]


def _resample_to_sr(sig: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return sig
    from math import gcd

    g = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return resample_poly(sig, up, down)


def _pitch_shift_simple(sig: np.ndarray, factor: float) -> np.ndarray:
    """Lightweight resampling-based timbre/pitch variation preserving duration via overlap-add."""
    if abs(factor - 1.0) < 0.02:
        return sig
    n = len(sig)
    # Resample to shift pitch, then time-stretch back with simple OLA
    n_shifted = max(64, int(round(n / factor)))
    idx = np.linspace(0, n - 1, n_shifted)
    shifted = np.interp(idx, np.arange(n), sig)

    # Simple WSOLA-free OLA time-scale back to n
    win_len = 1024
    hop_out = 256
    hop_in = max(32, int(round(hop_out / factor)))
    win = np.hanning(win_len)
    out = np.zeros(n + win_len, dtype=np.float64)
    norm = np.zeros(n + win_len, dtype=np.float64)

    pos_in = 0
    pos_out = 0
    while pos_out < n and pos_in + win_len < len(shifted):
        chunk = shifted[pos_in : pos_in + win_len] * win
        out[pos_out : pos_out + win_len] += chunk
        norm[pos_out : pos_out + win_len] += win
        pos_in += hop_in
        pos_out += hop_out

    valid = norm > 1e-6
    out[valid] /= norm[valid]
    return out[:n]


def _synthesize_formant_speech(
    duration_sec: float,
    sr: int,
    f0_base: float = 135.0,
    seed: int = 0,
) -> np.ndarray:
    """Pure-Python formant/syllabic speech-like fallback if OS TTS is unavailable."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * sr))
    t = np.arange(n_samples) / sr

    # Pitch contour with natural intonation
    f0 = f0_base * (1.0 + 0.14 * np.sin(2.0 * np.pi * 0.45 * t + seed) + 0.06 * np.sin(2.0 * np.pi * 1.7 * t))
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    # Pulse-train-like glottal excitation
    glottal = np.zeros(n_samples, dtype=np.float64)
    for h in range(1, 14):
        glottal += (1.0 / (h ** 1.15)) * np.sin(h * phase)

    # Syllabic amplitude envelope (~4 Hz syllables + pauses)
    syl_rate = rng.uniform(3.2, 4.6)
    env = np.maximum(0.0, np.sin(2.0 * np.pi * syl_rate * t + rng.uniform(0, 6.28))) ** 1.4
    phrase_gate = (np.sin(2.0 * np.pi * 0.38 * t + seed * 1.3) > -0.35).astype(np.float64)
    env = env * phrase_gate

    # Modulate through 3 time-varying vocal tract formants (vowel-like resonances)
    out = np.zeros(n_samples, dtype=np.float64)
    chunk_len = int(0.08 * sr)
    vowels = [(700, 1200, 2500), (350, 2100, 2800), (500, 900, 2300), (450, 1650, 2600)]
    for start in range(0, n_samples, chunk_len):
        end = min(n_samples, start + chunk_len)
        seg = glottal[start:end]
        f1, f2, f3 = vowels[rng.integers(0, len(vowels))]
        seg_sum = np.zeros_like(seg)
        for fc, bw, g in [(f1, 110, 1.0), (f2, 160, 0.55), (f3, 240, 0.28)]:
            lo = max(60.0, fc - bw)
            hi = min(0.45 * sr, fc + bw)
            if hi > lo + 20:
                sos = butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
                seg_sum += g * sosfilt(sos, seg)
        # Add brief consonant fricative bursts
        if rng.random() < 0.28:
            burst = rng.normal(0, 0.12, size=len(seg))
            sos_hp = butter(2, min(2500.0, 0.35 * sr), btype="highpass", fs=sr, output="sos")
            seg_sum += sosfilt(sos_hp, burst)
        out[start:end] = seg_sum

    out *= env
    rms = np.sqrt(np.mean(out ** 2)) + 1e-12
    return out / rms * 0.16


def _render_tts_clip(
    text: str,
    voice_pref: str,
    rate: int,
    sr: int,
    cache_dir: Path,
) -> np.ndarray | None:
    """Render a spoken sentence using Windows System.Speech TTS, cached on disk."""
    if os.name != "nt":
        return None

    key = hashlib.sha256(f"{voice_pref}|{rate}|{text}|{sr}".encode("utf-8")).hexdigest()[:16]
    cached_wav = cache_dir / f"tts_{key}.wav"
    if cached_wav.exists():
        try:
            sig, file_sr = sf.read(cached_wav, dtype="float64")
            if sig.ndim > 1:
                sig = np.mean(sig, axis=1)
            return _resample_to_sr(sig, file_sr, sr)
        except Exception:
            pass

    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_path = tf.name

    ps_script = f"""
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = $synth.GetInstalledVoices() | ForEach-Object {{ $_.VoiceInfo.Name }}
$chosen = $voices | Where-Object {{ $_ -like '*{voice_pref}*' }} | Select-Object -First 1
if ($chosen) {{ $synth.SelectVoice($chosen) }}
$synth.Rate = {int(rate)}
$synth.SetOutputToWaveFile('{tmp_path.replace("'", "''")}')
$synth.Speak('{text.replace("'", "''")}')
$synth.Dispose()
"""
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if res.returncode == 0 and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 1000:
            sig, file_sr = sf.read(tmp_path, dtype="float64")
            if sig.ndim > 1:
                sig = np.mean(sig, axis=1)
            sig = _resample_to_sr(sig, file_sr, sr)
            sf.write(cached_wav, sig, sr)
            return sig
    except Exception:
        return None
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return None


def generate_demo_scene(
    num_speakers: int = 3,
    duration_sec: float = 6.5,
    sr: int = 16000,
    noise_snr_db: float = 10.0,
    noise_type: str = "cafe_fan",
    reverb_rt60: float = 0.16,
    custom_angles: list[tuple[float, float]] | None = None,
    cache_dir: Path | None = None,
    use_tts: bool = True,
) -> tuple[np.ndarray, int, list[dict], dict]:
    """Generate a 4-channel A-format tetrahedral demo recording with multiple speakers + noise."""
    num_speakers = int(np.clip(num_speakers, 1, 4))
    n_samples = int(round(duration_sec * sr))
    if cache_dir is None:
        cache_dir = Path(__file__).resolve().parent.parent / "cache"

    sources = []
    for i in range(num_speakers):
        cfg = DEMO_SCRIPTS[i]
        sig = None
        if use_tts:
            sig = _render_tts_clip(cfg["text"], cfg["voice_pref"], cfg["rate"], sr, cache_dir)
        if sig is None:
            f0_map = [122.0, 215.0, 148.0, 188.0]
            sig = _synthesize_formant_speech(duration_sec, sr, f0_base=f0_map[i % 4], seed=100 + i)
        else:
            if abs(cfg["pitch_factor"] - 1.0) > 0.02:
                sig = _pitch_shift_simple(sig, cfg["pitch_factor"])

        # Trim leading/trailing silence, stagger onset slightly (0.0s, 0.25s, 0.5s, 0.15s)
        nz = np.where(np.abs(sig) > 0.01 * np.max(np.abs(sig)))[0]
        if len(nz) > 0:
            sig = sig[nz[0] : nz[-1] + 1]

        onset_sec = [0.05, 0.30, 0.55, 0.20][i]
        onset_samp = int(onset_sec * sr)
        padded = np.zeros(n_samples, dtype=np.float64)
        avail = min(len(sig), max(0, n_samples - onset_samp))
        if avail > 0:
            padded[onset_samp : onset_samp + avail] = sig[:avail]

        # Match RMS across speakers so all are clearly audible in the mix
        rms = float(np.sqrt(np.mean(padded ** 2))) + 1e-12
        padded = padded / rms * 0.15

        if custom_angles and i < len(custom_angles):
            az, el = float(custom_angles[i][0]), float(custom_angles[i][1])
        else:
            az, el = cfg["default_az"], cfg["default_el"]

        sources.append(
            {
                "signal": padded,
                "azimuth_deg": az,
                "elevation_deg": el,
                "gain": 1.0,
                "label": cfg["label"],
            }
        )

    a_format, sim_meta = simulate_tetrahedral_array(
        sources=sources,
        sr=sr,
        duration_sec=duration_sec,
        capsule_radius_m=0.015,
        capsule_directivity=0.5,
        diffuse_noise_snr_db=noise_snr_db,
        noise_type=noise_type,
        reverb_rt60=reverb_rt60,
        seed=42,
    )

    speaker_truth = [
        {
            "id": i + 1,
            "label": sources[i]["label"],
            "azimuth_deg": sources[i]["azimuth_deg"],
            "elevation_deg": sources[i]["elevation_deg"],
        }
        for i in range(num_speakers)
    ]
    return a_format, sr, speaker_truth, sim_meta
